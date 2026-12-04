"""Offline tokenization of a corpus: text and VLM rows to input_ids, attention_mask and baked labels."""

import functools
import logging
import multiprocessing as mp
import os
import tempfile
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import datasets
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as pa_ipc
import torch
from datasets import Dataset, Features
from jinja2 import TemplateError
from PIL import UnidentifiedImageError
from PIL.Image import DecompressionBombError
from transformers import AutoConfig, PreTrainedTokenizer

from halo.data.completion_spans import (
    PACKED_SPAN_POLICY,
    PADDED_SPAN_POLICY,
    SpanBounds,
    build_training_labels,
    mask_batch_to_completion_spans,
    resolve_span_bounds,
)
from halo.data.conversation import TEMPLATE_COLUMN_KNOBS, reject_unsupported_media_parts, resolve_json_value
from halo.data.pipeline.coordinated_map import (
    coordinated_filter,
    coordinated_map,
    resolve_map_num_proc,
    run_load_rank_first,
)
from halo.data.pipeline.rejected_rows import is_valid_example, report_rejected_rows
from halo.data.pipeline.text_rows import build_chat_row_processor, build_text_row_processor, text_render_kwargs
from halo.data.pipeline.vlm_rows import build_vlm_history
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template
from halo.data.vlm_render import (
    VLM_GRID_COLUMNS,
    VLM_OUTPUT_FEATURES,
    render_vlm_training_text,
    resolve_image_token_ids,
    run_vlm_processor,
)
from halo.env import env_flag, env_pinned
from halo.hardware import available_cpu_count
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.model_preparation import find_generation_config
from halo.model_loading.tokenizer_backend import install_processor_backend, resolve_tokenizer_backend
from halo.model_loading.tokenizer_setup import (
    record_special_token_id,
    reject_unrendered_reasoning_effort,
    resolve_tokenizer,
)

logger = logging.getLogger(__name__)

# Per-row data failures, dropped with a warning. Image errors are named rather than ``OSError``, so a full disk aborts.
_VLM_ROW_DATA_ERRORS = (
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    FileNotFoundError,
    UnidentifiedImageError,
    DecompressionBombError,
    TemplateError,
)

# Rows the fully-masked-labels refusal probes at each end of a baked split.
_LABEL_PROBE_ROWS = 64
# Documents per Rust ``encode_batch_fast`` call on the in-process raw-text fast path.
_FAST_TEXT_CHUNK_ROWS = 1024
_FORK_TEXT_MIN_ROWS = 4096
_IPC_SHM_MIN_FREE_BYTES = 2 << 30
_INT32_MAX = (1 << 31) - 1
# Read-only fork payload populated around ``mp.get_context("fork").Pool`` and cleared in ``finally``.
_fork_tokenize_state: dict[str, Any] | None = None


def _completion_only_labels(
    input_ids: list[int],
    tokenizer: PreTrainedTokenizer,
    assistant_template: str,
    response_token_ids: list[int],
    eos_token_ids: frozenset[int],
    extra_ignore_token_ids: tuple[int, ...] = (),
    span_policy: dict[str, bool] = PADDED_SPAN_POLICY,
    span_bounds: SpanBounds | None = None,
) -> list[int]:
    """By the span rule every runtime collator labels through, so a baked row masks exactly like an untouched one;
    ``span_policy`` is that collator's, ``extra_ignore_token_ids`` (image tokens) are masked on top."""
    ids = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0)
    batch = {"input_ids": ids, "labels": ids.clone()}
    batch = mask_batch_to_completion_spans(
        batch,
        response_token_ids,
        eos_token_ids,
        train_on_last_assistant_only=False,
        response_prompt_template=assistant_template,
        tokenizer=tokenizer,
        span_policy=span_policy,
        extra_ignore_token_ids=extra_ignore_token_ids,
        span_bounds=span_bounds,
    )
    return batch["labels"][0].tolist()


def resolve_label_eos_token_ids(config: PreprocessingConfig, tokenizer: PreTrainedTokenizer) -> frozenset[int]:
    """The bake's turn terminators, which close a row's last assistant turn and end a completion span: what
    :func:`~halo.data.turn_markers.resolve_eos_token_ids` reads off the checkpoint's model and generation configs, as
    a run reads them off its model once it has recorded an ``eos_token`` override on both. An unreadable model config
    raises: GLM-4's turn terminators are listed only there."""
    hf_config = AutoConfig.from_pretrained(config.model_name_or_path, trust_remote_code=config.trust_remote_code)
    generation_config = find_generation_config(config.model_name_or_path)
    if config.eos_token:
        for level in (hf_config, generation_config):
            if level is not None:
                record_special_token_id(level, "eos_token_id", tokenizer.eos_token_id)
    return resolve_eos_token_ids(tokenizer, hf_config, generation_config)


def _drop_rejected_rows(
    tokenized: Dataset,
    config: PreprocessingConfig,
    split_name: str,
    *,
    stage: str,
    cause: str,
    context: str,
) -> Dataset:
    """Refuses a split that lost every row: a config error, and ``cause`` names the ones that apply to ``stage``."""
    original_len = len(tokenized)
    tokenized = coordinated_filter(
        tokenized,
        is_valid_example,
        desc=f"filtering {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
    )
    filtered_len = len(tokenized)

    if original_len > 0 and filtered_len == 0:
        raise ValueError(
            f"Every example in the '{split_name}' split was dropped during {stage} "
            f"({original_len} → 0). The usual cause is {cause}, not max_length={config.max_length}. "
            f"Inspect one raw example against the config."
        )

    report_rejected_rows(original_len, filtered_len, context)
    return tokenized


def _reject_fully_masked_labels(tokenized: Dataset, split_name: str) -> None:
    """A mistyped assistant template masks everything without tripping the ``input_ids`` filters. Head and tail are
    probed, since an ordered dataset may open with legitimately masked rows."""
    total = len(tokenized)
    if total == 0 or "labels" not in tokenized.column_names:
        return
    indices = list(range(min(total, _LABEL_PROBE_ROWS)))
    if total > _LABEL_PROBE_ROWS:
        indices += list(range(max(total - _LABEL_PROBE_ROWS, _LABEL_PROBE_ROWS), total))
    probe = tokenized.select(indices)
    if all(all(v == LABEL_IGNORE_INDEX for v in row) for row in probe["labels"]):
        raise ValueError(
            f"Every probed label in '{split_name}' ({len(probe)} rows from head and tail) is "
            f"the ignore index ({LABEL_IGNORE_INDEX}): the assistant_message_template never "
            f"matched a rendered assistant turn, so this dataset would train ZERO tokens. "
            f"Check the template against the tokenizer's chat template before re-preprocessing."
        )


def _row_processor(
    config: PreprocessingConfig, tokenizer: PreTrainedTokenizer, eos_token_ids: frozenset[int] | None
) -> Callable:
    """A packed raw-text artifact leaves the overflow to the strategy."""
    if config.mode == "text":
        return build_text_row_processor(
            tokenizer=tokenizer,
            max_length=config.max_length,
            text_field=config.text_field,
            append_eos=config.append_eos,
            truncate=not config.pack_sequences,
        )
    return build_chat_row_processor(
        tokenizer=tokenizer,
        max_length=config.max_length,
        add_generation_prompt=False,
        eos_token_ids=eos_token_ids,
        **text_render_kwargs(config),
    )


def _bake_labels(
    tokenized: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str,
    eos_token_ids: frozenset[int] | None,
) -> Dataset:
    """Baked for good (the artifact's collators only pad): completion-only under the span policy of the collator that
    would have masked them, else none. Stored at ``input_ids``' integer width, which inference would widen."""
    if not config.train_on_completions_only:
        return tokenized
    marker = config.assistant_message_template
    response_token_ids = tokenize_response_template(marker, tokenizer)
    span_bounds = resolve_span_bounds(tokenizer, marker, eos_token_ids)
    span_policy = PACKED_SPAN_POLICY if config.pack_sequences else PADDED_SPAN_POLICY
    return coordinated_map(
        tokenized,
        lambda x: {
            "labels": _completion_only_labels(
                x["input_ids"],
                tokenizer,
                marker,
                response_token_ids,
                eos_token_ids=eos_token_ids,
                span_bounds=span_bounds,
                span_policy=span_policy,
            )
        },
        desc=f"masking completions in {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
        features=Features({**tokenized.features, "labels": tokenized.features["input_ids"]}),
        # Two artifacts of one corpus can differ by the span policy alone.
        cache_key_extras={
            "completion_only": True,
            "assistant_template": marker,
            "eos_token_ids": sorted(eos_token_ids),
            "span_policy": span_policy,
        },
    )


def _can_fast_text_tokenize(tokenizer: PreTrainedTokenizer, config: PreprocessingConfig) -> bool:
    """Whether raw-text tokenization can run through the in-process Rust batch encoder without disk caches."""
    if not env_flag("HALO_FAST_TEXT_TOKENIZE", True):
        return False
    if config.mode != "text" or config.tokenizer_backend != "hf" or datasets.is_caching_enabled():
        return False
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or not callable(getattr(backend, "encode_batch_fast", None)):
        return False
    return not (getattr(tokenizer, "split_special_tokens", False) or getattr(backend, "encode_special_tokens", False))


def _extract_valid_text_column(dataset: Dataset, text_field: str) -> pa.ChunkedArray | pa.Array | list[str]:
    """Non-null, non-empty string entries of ``text_field`` in row order without single-threaded Python boxing."""
    if text_field not in dataset.column_names or len(dataset) == 0:
        return []
    column = dataset.data.column(text_field) if dataset._indices is None else dataset.with_format("arrow")[text_field]
    if pa.types.is_string(column.type) or pa.types.is_large_string(column.type):
        valid = pc.and_kleene(pc.is_valid(column), pc.greater(pc.binary_length(column), 0))
        if pc.all(valid).as_py() is not True:
            column = pc.filter(column, valid)
        return column
    return [value for value in column.to_pylist() if isinstance(value, str) and value]


def _can_fork_text_workers(workers: int, num_rows: int) -> bool:
    """Whether POSIX ``fork`` workers can tokenize in parallel across independent Python GILs."""
    if os.name != "posix" or workers <= 1 or num_rows < _FORK_TEXT_MIN_ROWS:
        return False
    if mp.current_process().daemon:
        return False
    return not torch.cuda.is_initialized()


def _pick_ipc_root() -> str | None:
    """Prefer ``/dev/shm`` when it has at least ``_IPC_SHM_MIN_FREE_BYTES`` free, else the system temp directory."""
    if os.path.isdir("/dev/shm"):
        try:
            stat = os.statvfs("/dev/shm")
            if stat.f_bavail * stat.f_frsize >= _IPC_SHM_MIN_FREE_BYTES:
                return "/dev/shm"
        except OSError:
            pass
    return None


def _encode_text_chunk(
    chunk: list[str],
    *,
    backend: Any,
    truncate: bool,
    cap: int,
    add_eos: bool,
    eos_id: int | None,
    list_type: pa.DataType,
    include_mask: bool,
) -> tuple[pa.Array, pa.Array | None]:
    """Encode one chunk of non-empty strings via Rust ``encode_batch_fast`` into Arrow list arrays."""
    encodings = backend.encode_batch_fast(chunk, add_special_tokens=False)
    chunk_ids: list[list[int]] = []
    for enc in encodings:
        ids = enc.ids
        if truncate and len(ids) > cap:
            del ids[cap:]
        if add_eos:
            ids.append(eos_id)
        if ids:
            chunk_ids.append(ids)
    ids_array = pa.array(chunk_ids, type=list_type)
    if not include_mask:
        return ids_array, None
    offsets = ids_array.offsets
    total_tokens = int(offsets[-1].as_py()) if len(ids_array) else 0
    mask_array = pa.ListArray.from_arrays(offsets, pa.array(np.ones(total_tokens, dtype=np.int8), type=pa.int8()))
    return ids_array, mask_array


def _fork_encode_text_slice(job: tuple[int, int, str]) -> tuple[int, str]:
    """Fork worker: slice CoW text source, encode in Rust, box Arrow arrays under its own GIL, write IPC file."""
    start, length, out_path = job
    state = _fork_tokenize_state
    if state is None:
        raise RuntimeError("_fork_tokenize_state was not populated before fork")
    source = state["source"]
    chunk = source[start : start + length] if isinstance(source, list) else source.slice(start, length).to_pylist()
    ids_arr, mask_arr = _encode_text_chunk(
        chunk,
        backend=state["backend"],
        truncate=state["truncate"],
        cap=state["cap"],
        add_eos=state["add_eos"],
        eos_id=state["eos_id"],
        list_type=state["list_type"],
        include_mask=state["include_mask"],
    )
    if len(ids_arr) == 0:
        return 0, ""
    cols: dict[str, pa.Array] = {"input_ids": ids_arr}
    if mask_arr is not None:
        cols["attention_mask"] = mask_arr
    table = pa.table(cols)
    with pa.OSFile(out_path, "wb") as sink, pa_ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)
    return len(ids_arr), out_path


def _tokenize_text_fast(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str,
) -> Dataset:
    """In-process or forked multi-worker Rust batch text tokenization returning an in-memory Dataset."""
    original_len = len(dataset)
    eos_id = tokenizer.eos_token_id
    add_eos = config.append_eos and eos_id is not None
    truncate = not config.pack_sequences
    cap = max(0, config.max_length - 1) if add_eos else config.max_length
    vocab_bound = max(len(tokenizer), (eos_id + 1) if eos_id is not None else 0)
    id_type = pa.int32() if vocab_bound <= _INT32_MAX else pa.int64()
    list_type = pa.list_(id_type)
    include_mask = not config.pack_sequences
    num_proc = max(1, min(resolve_map_num_proc(config.num_proc), available_cpu_count()))
    backend = tokenizer.backend_tokenizer

    def run() -> Dataset:
        global _fork_tokenize_state
        if original_len == 0:
            empty_cols: dict[str, pa.Array] = {"input_ids": pa.array([], type=list_type)}
            if include_mask:
                empty_cols["attention_mask"] = pa.array([], type=pa.list_(pa.int8()))
            return Dataset(pa.table(empty_cols), fingerprint=uuid.uuid4().hex[:16])

        source = _extract_valid_text_column(dataset, config.text_field)
        valid_len = len(source)
        saved_padding = backend.padding
        saved_truncation = backend.truncation
        backend.no_padding()
        if truncate and cap > 0:
            backend.enable_truncation(max_length=cap, strategy="longest_first", direction="right")
        else:
            backend.no_truncation()
        id_chunks: list[pa.Array] = []
        mask_chunks: list[pa.Array] = []
        try:
            with env_pinned("TOKENIZERS_PARALLELISM", "false"):
                if valid_len == 0:
                    pass
                elif _can_fork_text_workers(num_proc, valid_len):
                    workers = min(num_proc, max(1, valid_len // _FAST_TEXT_CHUNK_ROWS))
                    num_chunks = min(
                        valid_len, max(workers * 4, (valid_len + _FAST_TEXT_CHUNK_ROWS - 1) // _FAST_TEXT_CHUNK_ROWS)
                    )
                    chunk_rows = (valid_len + num_chunks - 1) // num_chunks
                    _fork_tokenize_state = {
                        "source": source,
                        "backend": backend,
                        "truncate": truncate,
                        "cap": cap,
                        "add_eos": add_eos,
                        "eos_id": eos_id,
                        "list_type": list_type,
                        "include_mask": include_mask,
                    }
                    try:
                        with tempfile.TemporaryDirectory(prefix="halo-tok-ipc-", dir=_pick_ipc_root()) as ipc_dir:
                            jobs = [
                                (start, min(chunk_rows, valid_len - start), os.path.join(ipc_dir, f"c{idx:05d}.arrow"))
                                for idx, start in enumerate(range(0, valid_len, chunk_rows))
                            ]
                            ctx = mp.get_context("fork")
                            with ctx.Pool(processes=workers) as pool:
                                written = pool.map(_fork_encode_text_slice, jobs, chunksize=1)
                            for count, path in written:
                                if not count:
                                    continue
                                with pa.OSFile(path, "rb") as src:
                                    tbl = pa_ipc.open_file(src).read_all()
                                id_chunks.extend(tbl.column("input_ids").chunks)
                                if include_mask:
                                    mask_chunks.extend(tbl.column("attention_mask").chunks)
                    finally:
                        _fork_tokenize_state = None
                else:
                    texts = source if isinstance(source, list) else source.to_pylist()
                    chunks = [
                        texts[start : start + _FAST_TEXT_CHUNK_ROWS]
                        for start in range(0, len(texts), _FAST_TEXT_CHUNK_ROWS)
                    ]
                    encode = functools.partial(
                        _encode_text_chunk,
                        backend=backend,
                        truncate=truncate,
                        cap=cap,
                        add_eos=add_eos,
                        eos_id=eos_id,
                        list_type=list_type,
                        include_mask=include_mask,
                    )
                    if num_proc == 1 or len(chunks) == 1:
                        results = [encode(chunk) for chunk in chunks]
                    else:
                        workers = min(num_proc, len(chunks))
                        with ThreadPoolExecutor(max_workers=workers) as pool:
                            results = list(pool.map(encode, chunks))
                    for ids_arr, mask_arr in results:
                        if len(ids_arr):
                            id_chunks.append(ids_arr)
                            if include_mask and mask_arr is not None:
                                mask_chunks.append(mask_arr)
        finally:
            if saved_padding is not None:
                backend.enable_padding(**saved_padding)
            else:
                backend.no_padding()
            if saved_truncation is not None:
                backend.enable_truncation(**saved_truncation)
            else:
                backend.no_truncation()

        kept_len = sum(len(chunk) for chunk in id_chunks)
        if kept_len == 0:
            raise ValueError(
                f"Every example in the '{split_name}' split was dropped during tokenization "
                f"({original_len} → 0). The usual cause is a wrong field name (check conversation_field / "
                f"text_field) or an assistant_message_template that does not match the rendered assistant turn, "
                f"not max_length={config.max_length}. Inspect one raw example against the config."
            )

        report_rejected_rows(
            original_len,
            kept_len,
            f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
        )
        columns: dict[str, pa.ChunkedArray] = {"input_ids": pa.chunked_array(id_chunks, type=list_type)}
        if include_mask:
            columns["attention_mask"] = pa.chunked_array(mask_chunks, type=pa.list_(pa.int8()))
        return Dataset(pa.table(columns), fingerprint=uuid.uuid4().hex[:16])

    return run_load_rank_first(run, f"map operation (tokenizing {split_name})")


def tokenize_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str = "train",
    *,
    eos_token_ids: frozenset[int] | None = None,
) -> Dataset:
    """Input_ids and attention_mask, plus labels under ``train_on_completions_only``; resolves unset terminators.
    Refuses ``reasoning_effort_field`` under a template that renders no level, as run setup does, since a run training
    the baked rows renders none of them."""
    reject_unrendered_reasoning_effort(tokenizer, config.reasoning_effort_field)
    tokenizer = resolve_tokenizer_backend(tokenizer, config.tokenizer_backend)
    if config.mode != "text" and eos_token_ids is None:
        eos_token_ids = resolve_label_eos_token_ids(config, tokenizer)

    logger.info(f"Tokenizing {split_name} split ({len(dataset)} examples)...")
    if _can_fast_text_tokenize(tokenizer, config):
        return _tokenize_text_fast(dataset, tokenizer, config, split_name)
    tokenized = coordinated_map(
        dataset,
        _row_processor(config, tokenizer, eos_token_ids),
        desc=f"tokenizing {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
        # Every source column goes, as at runtime: a source `labels` column would otherwise be baked as targets.
        remove_columns=list(dataset.column_names),
    )
    tokenized = _drop_rejected_rows(
        tokenized,
        config,
        split_name,
        stage="tokenization",
        cause=(
            "a wrong field name (check conversation_field / text_field) or an "
            "assistant_message_template that does not match the rendered assistant turn"
        ),
        context=f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
    )
    tokenized = _bake_labels(tokenized, tokenizer, config, split_name, eos_token_ids)
    _reject_fully_masked_labels(tokenized, split_name)
    return tokenized


def _vision_columns(result: Any) -> dict[str, Any]:
    """Stored form: float16 ``pixel_values`` bytes with their shape, the patch grid as a list."""
    columns = {}
    if "pixel_values" in result:
        pixel_values = result["pixel_values"]
        if hasattr(pixel_values, "numpy"):
            pixel_values = pixel_values.numpy()
        columns["pixel_values"] = pixel_values.astype("float16").tobytes()
        columns["pixel_values_shape"] = list(pixel_values.shape)
    for column in VLM_GRID_COLUMNS:
        if column in result:
            grid = result[column]
            if hasattr(grid, "numpy"):
                grid = grid.numpy()
            columns[column] = grid.tolist() if hasattr(grid, "tolist") else grid
    return columns


def _vlm_labels(
    input_ids: list[int],
    attention_mask: list[int],
    *,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    response_token_ids: list[int] | None,
    image_token_ids: tuple[int, ...],
    eos_token_ids: frozenset[int],
    span_bounds: SpanBounds | None,
) -> list[int]:
    if config.train_on_completions_only:
        return _completion_only_labels(
            input_ids,
            tokenizer,
            config.assistant_message_template,
            response_token_ids,
            extra_ignore_token_ids=image_token_ids,
            eos_token_ids=eos_token_ids,
            span_bounds=span_bounds,
        )
    # The runtime builder, given the row's all-ones mask so its pad-value fallback cannot erase a real EOS at pad==eos.
    return build_training_labels(
        torch.tensor(input_ids, dtype=torch.long),
        tokenizer,
        None,
        False,
        extra_ignore_token_ids=image_token_ids,
        attention_mask=torch.tensor(attention_mask, dtype=torch.long),
    ).tolist()


def tokenize_vlm_row(
    example: dict[str, Any],
    *,
    config: PreprocessingConfig,
    processor: Any,
    tokenizer: PreTrainedTokenizer,
    response_token_ids: list[int] | None,
    image_token_ids: tuple[int, ...],
    eos_token_ids: frozenset[int],
    span_bounds: SpanBounds | None,
) -> dict[str, Any]:
    """Through the runtime VLM path's own builder and renderer, so it tokenizes as an untouched run renders it, its
    last assistant turn closed against ``eos_token_ids`` alike. An empty, over-length or bad-data row becomes the
    all-None row, Arrow-safe because the map pins ``VLM_OUTPUT_FEATURES``. A media part no collator feeds raises
    instead: dropping it would leave an artifact looking whole with those rows gone."""
    reject_unsupported_media_parts(example.get(config.conversation_field), "A row of this VLM bake")
    try:
        raw_conversation = resolve_json_value(example.get(config.conversation_field))
        if not raw_conversation:
            return dict.fromkeys(VLM_OUTPUT_FEATURES)
        history, images = build_vlm_history(
            raw_conversation,
            example.get(config.images_field) if config.images_field else None,
            system_prompt=config.system_prompt,
            model_supports_system_role=config.model_supports_system_role,
        )
        # No truncation: cutting expanded image placeholders desyncs text from vision.
        text = render_vlm_training_text(processor, tokenizer, history, eos_token_ids)
        result = run_vlm_processor(processor, [text], [images], padding=False, truncation=False)
        # Text-only rows may drop such extras, being derivable from input_ids alone.
        unsupported = set(result) - set(VLM_OUTPUT_FEATURES)
        if unsupported and images:
            raise NotImplementedError(
                f"Processor emitted vision keys {sorted(unsupported)} the preprocessed VLM schema "
                "cannot store — train this model family through the runtime VLM path instead."
            )
        input_ids, attention_mask = result["input_ids"], result["attention_mask"]
        input_ids = input_ids[0] if input_ids.dim() == 2 else input_ids
        attention_mask = attention_mask[0] if attention_mask.dim() == 2 else attention_mask
        if input_ids.shape[0] > config.max_length:
            return dict.fromkeys(VLM_OUTPUT_FEATURES)
        output = {
            **dict.fromkeys(VLM_OUTPUT_FEATURES),
            **_vision_columns(result),
            "input_ids": input_ids.tolist(),
            "attention_mask": attention_mask.tolist(),
        }
        output["labels"] = _vlm_labels(
            output["input_ids"],
            output["attention_mask"],
            tokenizer=tokenizer,
            config=config,
            response_token_ids=response_token_ids,
            image_token_ids=image_token_ids,
            eos_token_ids=eos_token_ids,
            span_bounds=span_bounds,
        )
        return output
    except _VLM_ROW_DATA_ERRORS as e:
        logger.warning(f"Dropping VLM example ({type(e).__name__}: {e})")
        return dict.fromkeys(VLM_OUTPUT_FEATURES)


def tokenize_vlm_dataset(
    dataset: Dataset,
    processor: Any,
    config: PreprocessingConfig,
    split_name: str = "train",
    *,
    eos_token_ids: frozenset[int] | None = None,
) -> Dataset:
    """Input_ids with expanded placeholders, attention_mask, labels, fp16 ``pixel_values`` and their patch grid;
    resolves unset terminators."""
    unrendered = [knob for knob in (*TEMPLATE_COLUMN_KNOBS, "interleaved_thinking") if getattr(config, knob)]
    if unrendered:
        raise NotImplementedError(
            f"VLM offline preprocessing does not render {unrendered} — the preprocessed tokenization would silently "
            f"diverge from the runtime render. Train these datasets through the runtime VLM path instead."
        )
    logger.info(f"Tokenizing VLM {split_name} split ({len(dataset)} examples)...")

    processor = install_processor_backend(processor, config.tokenizer_backend)
    tokenizer = resolve_tokenizer(processor)
    if eos_token_ids is None:
        eos_token_ids = resolve_label_eos_token_ids(config, tokenizer)
    tokenize_row = functools.partial(
        tokenize_vlm_row,
        config=config,
        processor=processor,
        tokenizer=tokenizer,
        response_token_ids=(
            tokenize_response_template(config.assistant_message_template, tokenizer)
            if config.train_on_completions_only
            else None
        ),
        # Read once from the full vocab; sorted so the key does not depend on set order.
        image_token_ids=tuple(sorted(resolve_image_token_ids(tokenizer, processor))),
        eos_token_ids=eos_token_ids,
        span_bounds=(
            resolve_span_bounds(tokenizer, config.assistant_message_template, eos_token_ids, template_owner=processor)
            if config.train_on_completions_only
            else None
        ),
    )
    tokenized = coordinated_map(
        dataset,
        tokenize_row,
        desc=f"tokenizing VLM {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
        remove_columns=[col for col in dataset.column_names if col not in VLM_OUTPUT_FEATURES],
        features=VLM_OUTPUT_FEATURES,
        # The key reads ``config`` by type alone, so every field the row reads rides here; the pixel budget lives on
        # the image processor.
        cache_key_extras={
            "max_length": config.max_length,
            "conversation_field": config.conversation_field,
            "system_prompt": config.system_prompt,
            "model_supports_system_role": config.model_supports_system_role,
            "images_field": config.images_field,
            "train_on_completions_only": config.train_on_completions_only,
            "assistant_template": config.assistant_message_template,
            "eos_token_ids": sorted(eos_token_ids),
            "min_pixels": config.min_pixels,
            "max_pixels": config.max_pixels,
        },
    )
    tokenized = _drop_rejected_rows(
        tokenized,
        config,
        split_name,
        stage="VLM tokenization",
        cause=(
            "a wrong field name (check conversation_field), a processor that cannot render the "
            "conversations, or an assistant_message_template that does not match the rendered "
            "assistant turn"
        ),
        context=f"VLM tokenization of '{split_name}'",
    )
    _reject_fully_masked_labels(tokenized, split_name)
    return tokenized
