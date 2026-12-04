# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `qwen3-4b-data-processing-cpu16`
- Best-use tracks: none
- Team lead: @avikj
- Branch of the public fork that holds the final code: `opt-cpu-prep-fast`

## What changed and why

Halo's offline CPU raw-text preparation path (`prepare_dataset.py --mode text --pack_sequences`) spent most of its wall-clock time on cold-cache disk rewrites, Python multiprocessing overhead, and per-row Arrow/Python boxing across three stages:

1. **Direct parallel local Parquet loading (`halo/data/sources/loading.py`)**: Single local `.parquet` inputs are read directly into memory via `pyarrow.parquet.read_table(..., use_threads=True)` bounded to `available_cpu_count()`, skipping HuggingFace `datasets`' cold-cache Parquet-to-Arrow disk rewrite while preserving file-stat fingerprinting and fallback behavior.
2. **In-process multi-threaded Rust batch tokenization (`halo/data/preprocessed/tokenization.py`)**: For uncached raw-text bakes (`mode="text"`, `tokenizer_backend="hf"`, fast Rust backend, gated by `HALO_FAST_TEXT_TOKENIZE`), non-empty text strings are filtered in Arrow, tokenized in chunks via `backend_tokenizer.encode_batch_fast` across a bounded `ThreadPoolExecutor` with `TOKENIZERS_PARALLELISM=false`, mutated in place for truncation/EOS, and stored as `int32` Arrow list arrays in RAM without disk spill or redundant `attention_mask` allocation when packing.
3. **In-process multi-threaded zero-copy BFD packing (`halo/data/pipeline/coordinated_map.py`)**: Implements exact TRL Best-Fit-Decreasing (`strategy="bfd"`, truncate overflow) per 1,000-row batch across a bounded `ThreadPoolExecutor`, gathering token slices directly from flat NumPy value buffers into pre-allocated output arrays without `pc.list_slice` / `pc.take` overhead or scratch Arrow spills.

## Result

Pending in-image reference benchmark run (`qwen3-4b-data-processing-cpu16` and `qwen3-4b-tokenization-cpu16` on 16 pinned CPUs, `HuggingFaceFW/fineweb-edu` `sample-10BT` 100k rows, `max_length=4096`, `packing_strategy=bfd`, `Qwen/Qwen3-4B-Instruct-2507`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

CPU-only (16 pinned CPUs on a single node inside the public Halo Docker image); runtime pending measurement.

## What it builds on

Nothing beyond Halo's existing dependencies (`pyarrow`, `numpy`, `tokenizers`, `datasets`, `trl`).

## Limits

The fast tokenization and in-memory BFD packing paths target uncached offline raw-text bakes (`mode="text"`, `tokenizer_backend="hf"`, fast Rust backend, `packing_strategy="bfd"`, single `input_ids` column). Chat and VLM bakes, `gigatoken`, `bfd_split`/`wrapped` strategies, extra columns such as `labels`, and cached multi-rank maps fall back to Halo's existing paths.

## Acknowledgment

- Rules read and accepted by: @avikj, 2026-12-04
