#!/usr/bin/env python
"""Fast CPU data-preparation paths: local Parquet read, in-process Rust batch text tokenization, and zero-copy BFD
packing match the baseline paths bit-for-bit."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, Features, Sequence, Value, load_dataset
from trl.data_utils import _pack_bfd, pack_dataset

from halo.data.pipeline.coordinated_map import (
    _pack_bfd_table_fast,
    coordinated_pack,
    scratch_dataset_maps,
)
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources.loading import load_dataset_from_source
from tests.common.tiny_models import word_level_tokenizer

_WORDS = tuple(f"w{i}" for i in range(64))


def _random_id_rows(seed: int, count: int, seq_length: int) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    rows: list[list[int]] = []
    for _ in range(count):
        bucket = rng.random()
        if bucket < 0.05:
            length = 0
        elif bucket < 0.15:
            length = int(rng.integers(seq_length, seq_length * 2 + 5))
        elif bucket < 0.30:
            length = int(rng.choice([1, 2, 4, 8, seq_length]))
        else:
            length = int(rng.integers(1, seq_length))
        rows.append(rng.integers(1, 5000, size=length).tolist())
    return rows


@pytest.mark.parametrize("dtype", [pa.int32(), pa.int64()])
@pytest.mark.parametrize("large_list", [False, True])
@pytest.mark.parametrize("seq_length", [16, 32, 64])
def test_fast_bfd_table_matches_trl_bit_for_bit(dtype, large_list, seq_length):
    """Random + tie-heavy + overflow + empty rows produce identical input_ids, seq_lengths and schema to TRL."""
    rows = _random_id_rows(seed=seq_length, count=350, seq_length=seq_length)
    list_type = pa.large_list(dtype) if large_list else pa.list_(dtype)
    table = pa.table({"input_ids": pa.array(rows, type=list_type)})

    expected = _pack_bfd(table, seq_length, on_seq_length_overflow="truncate")
    actual = _pack_bfd_table_fast(table, seq_length)

    assert actual.column_names == expected.column_names
    assert actual.schema == expected.schema
    assert actual.to_pydict() == expected.to_pydict()


def test_fast_bfd_handles_all_empty_and_exact_ties():
    """All-empty batches return an empty table with the right schema; tie order matches TRL."""
    empty_table = pa.table({"input_ids": pa.array([[], [], []], type=pa.list_(pa.int32()))})
    assert _pack_bfd_table_fast(empty_table, 16).to_pydict() == _pack_bfd(empty_table, 16).to_pydict()

    tied_rows = [[i, i + 100] for i in range(25)] + [[i] for i in range(25)] + [[i] * 20 for i in range(5)]
    tied_table = pa.table({"input_ids": pa.array(tied_rows, type=pa.list_(pa.int32()))})
    expected = _pack_bfd(tied_table, 8, on_seq_length_overflow="truncate")
    actual = _pack_bfd_table_fast(tied_table, 8)
    assert actual.to_pydict() == expected.to_pydict()


@pytest.mark.parametrize("num_proc", [1, 2, 4])
def test_in_memory_coordinated_pack_matches_trl_across_worker_counts(tmp_path, num_proc):
    """Inside scratch_dataset_maps, multi-threaded in-memory BFD packing matches TRL's single-process pack."""
    rows = _random_id_rows(seed=7, count=2_305, seq_length=64)
    features = Features({"input_ids": Sequence(Value("int32"))})
    ds = Dataset.from_dict({"input_ids": rows}, features=features)
    reference = pack_dataset(ds, 64, "bfd", map_kwargs={"keep_in_memory": True})

    with scratch_dataset_maps(str(tmp_path / f"stage-{num_proc}")):
        packed = coordinated_pack(ds, 64, "bfd", split="train", num_proc=num_proc)

    assert packed.column_names == reference.column_names
    assert packed["input_ids"] == reference["input_ids"]
    assert packed["seq_lengths"] == reference["seq_lengths"]


def test_in_memory_coordinated_pack_respects_selected_indices_and_falls_back_for_extra_columns(tmp_path):
    """An indexed slice packs its selected rows only, and extra columns fall back cleanly to TRL."""
    rows = _random_id_rows(seed=11, count=120, seq_length=32)
    ds = Dataset.from_dict({"input_ids": rows})
    selected = ds.select(list(range(119, -1, -2)))
    reference = pack_dataset(selected, 32, "bfd", map_kwargs={"keep_in_memory": True})

    with scratch_dataset_maps(str(tmp_path / "stage-sel")):
        packed = coordinated_pack(selected, 32, "bfd", num_proc=2)
    assert packed[:] == reference[:]

    with_labels = Dataset.from_dict({"input_ids": rows[:30], "labels": rows[:30]})
    ref_labels = pack_dataset(with_labels, 32, "bfd", map_kwargs={"keep_in_memory": True})
    with scratch_dataset_maps(str(tmp_path / "stage-labels")):
        packed_labels = coordinated_pack(with_labels, 32, "bfd", num_proc=2)
    assert packed_labels[:] == ref_labels[:]


@pytest.mark.parametrize("pack_sequences", [False, True])
@pytest.mark.parametrize("append_eos", [False, True])
@pytest.mark.parametrize("num_proc", [1, 4])
def test_fast_text_tokenize_matches_baseline_bit_for_bit(tmp_path, monkeypatch, pack_sequences, append_eos, num_proc):
    """Fast in-process Rust text tokenization matches the coordinated_map baseline on every row and edge case."""
    tokenizer = word_level_tokenizer(_WORDS)
    rng = np.random.default_rng(42)
    texts: list[str | None] = []
    for i in range(1_250):
        if i % 97 == 0:
            texts.append("")
        elif i % 131 == 0:
            texts.append(None)
        else:
            n_words = int(rng.integers(1, 40))
            texts.append(" ".join(_WORDS[int(w)] for w in rng.integers(0, len(_WORDS), size=n_words)))
    dataset = Dataset.from_dict({"text": texts})
    config = PreprocessingConfig(
        model_name_or_path="dummy",
        mode="text",
        text_field="text",
        max_length=16,
        append_eos=append_eos,
        pack_sequences=pack_sequences,
        num_proc=num_proc,
    )

    monkeypatch.setenv("HALO_FAST_TEXT_TOKENIZE", "0")
    with scratch_dataset_maps(str(tmp_path / "base")):
        baseline = tokenize_dataset(dataset, tokenizer, config, "train")

    monkeypatch.setenv("HALO_FAST_TEXT_TOKENIZE", "1")
    with scratch_dataset_maps(str(tmp_path / "fast")):
        fast = tokenize_dataset(dataset, tokenizer, config, "train")

    assert fast["input_ids"] == baseline["input_ids"]
    if not pack_sequences:
        assert fast["attention_mask"] == baseline["attention_mask"]
    else:
        assert "attention_mask" not in fast.column_names


def test_fast_text_tokenize_restores_backend_state_and_rejects_all_empty(tmp_path, monkeypatch):
    """Padding/truncation on backend_tokenizer are restored in finally, and all-empty input fails loud."""
    tokenizer = word_level_tokenizer(_WORDS)
    tokenizer.backend_tokenizer.enable_padding(length=12, pad_id=tokenizer.pad_token_id)
    tokenizer.backend_tokenizer.enable_truncation(max_length=10)
    saved_padding = dict(tokenizer.backend_tokenizer.padding)
    saved_truncation = dict(tokenizer.backend_tokenizer.truncation)

    config = PreprocessingConfig(
        model_name_or_path="dummy",
        mode="text",
        text_field="text",
        max_length=64,
        pack_sequences=True,
        num_proc=2,
    )
    monkeypatch.setenv("HALO_FAST_TEXT_TOKENIZE", "1")

    with scratch_dataset_maps(str(tmp_path / "ok")):
        tokenized = tokenize_dataset(Dataset.from_dict({"text": ["w0 w1 w2"] * 4}), tokenizer, config, "train")
    assert len(tokenized) == 4
    assert len(tokenized[0]["input_ids"]) == 4  # 3 tokens + EOS, not padded to 12
    assert tokenizer.backend_tokenizer.padding == saved_padding
    assert tokenizer.backend_tokenizer.truncation == saved_truncation

    with (
        scratch_dataset_maps(str(tmp_path / "empty")),
        pytest.raises(ValueError, match="Every example in the 'train' split was dropped"),
    ):
        tokenize_dataset(Dataset.from_dict({"text": ["", None, ""]}), tokenizer, config, "train")
    assert tokenizer.backend_tokenizer.padding == saved_padding
    assert tokenizer.backend_tokenizer.truncation == saved_truncation


def test_fast_local_parquet_matches_hf_loader_and_updates_fingerprint(tmp_path):
    """Direct PyArrow Parquet load matches HF load_dataset row-for-row and re-fingerprints on file change."""
    parquet_path = tmp_path / "sample.parquet"
    table = pa.table({"id": [f"doc-{i}" for i in range(64)], "text": [f"row {i} payload" for i in range(64)]})
    pq.write_table(table, parquet_path)

    expected = load_dataset("parquet", data_files=str(parquet_path), keep_in_memory=True)
    actual = load_dataset_from_source(str(parquet_path))

    assert list(actual.keys()) == ["train"]
    assert actual["train"].to_dict() == expected["train"].to_dict()
    fp_first = actual["train"]._fingerprint

    pq.write_table(pa.table({"id": ["doc-0"], "text": ["updated"]}), parquet_path)
    actual_updated = load_dataset_from_source(str(parquet_path))
    assert actual_updated["train"]["text"] == ["updated"]
    assert actual_updated["train"]._fingerprint != fp_first

    with pytest.raises(FileNotFoundError, match="save_to_disk"):
        load_dataset_from_source(str(tmp_path / "missing.parquet"))


def test_fork_fast_text_tokenize_and_bfd_pack_match_baseline(tmp_path, monkeypatch):
    """Forked multi-worker text tokenization and BFD packing match single-process baseline bit-for-bit."""
    tokenizer = word_level_tokenizer(_WORDS)
    rng = np.random.default_rng(123)
    texts = [
        ""
        if i % 199 == 0
        else " ".join(_WORDS[int(w)] for w in rng.integers(0, len(_WORDS), size=int(rng.integers(1, 20))))
        for i in range(4_500)
    ]
    dataset = Dataset.from_dict({"text": texts})
    config = PreprocessingConfig(
        model_name_or_path="dummy",
        mode="text",
        text_field="text",
        max_length=32,
        append_eos=True,
        pack_sequences=True,
        num_proc=4,
    )
    monkeypatch.setenv("HALO_FAST_TEXT_TOKENIZE", "0")
    with scratch_dataset_maps(str(tmp_path / "base-tok")):
        base_tok = tokenize_dataset(dataset, tokenizer, config, "train")
    monkeypatch.setenv("HALO_FAST_TEXT_TOKENIZE", "1")
    with scratch_dataset_maps(str(tmp_path / "fork-tok")):
        fork_tok = tokenize_dataset(dataset, tokenizer, config, "train")
    assert fork_tok["input_ids"] == base_tok["input_ids"]

    rows = _random_id_rows(seed=99, count=8_500, seq_length=32)
    pack_ds = Dataset.from_dict({"input_ids": rows}, features=Features({"input_ids": Sequence(Value("int32"))}))
    ref_pack = pack_dataset(pack_ds, 32, "bfd", map_kwargs={"keep_in_memory": True})
    with scratch_dataset_maps(str(tmp_path / "fork-pack")):
        fork_pack = coordinated_pack(pack_ds, 32, "bfd", split="train", num_proc=4)
    assert fork_pack["input_ids"] == ref_pack["input_ids"]
    assert fork_pack["seq_lengths"] == ref_pack["seq_lengths"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
