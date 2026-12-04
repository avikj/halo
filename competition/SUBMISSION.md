# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category (optimization tracks): `tokenization`
- Reference row (optimization tracks): `qwen3-4b-tokenization-cpu16`
- Best-use tracks: `modal`
- Team lead: @avikj
- Branch of the public fork that holds the final code: `opt-cpu-prep-fast`

## What changed and why

Halo's offline CPU raw-text preparation and tokenization path (`prepare_dataset.py --mode text`) spent most of its wall-clock time on cold-cache disk rewrites, Python GIL contention during Arrow/Python string boxing, multiprocessing pickle overhead, and per-row BFD packing allocations:

1. **Direct parallel local Parquet loading (`halo/data/sources/loading.py`) & overlapped tokenizer/dataset init (`prepare_dataset_tool.py`)**: Single local `.parquet` inputs load directly into memory via `pyarrow.parquet.read_table(..., use_threads=True)` bounded to `available_cpu_count()`, overlapped concurrently with tokenizer initialization.
2. **POSIX ForkPool + CoW Arrow + Rust `enable_truncation` + `/dev/shm` Arrow IPC (`halo/data/preprocessed/tokenization.py`)**: For uncached raw-text bakes (`mode="text"`, `tokenizer_backend="hf"`, fast Rust backend, gated by `HALO_FAST_TEXT_TOKENIZE`), non-empty text slices are processed across a POSIX `fork` worker pool (eliminating GIL contention across all 16 pinned CPUs), tokenized in Rust via `encode_batch_fast` with native `enable_truncation`, and returned via zero-copy `/dev/shm` Arrow IPC as `int32` list arrays without redundant `attention_mask` allocation when packing.
3. **ForkPool zero-copy BFD packing (`halo/data/pipeline/coordinated_map.py`)**: Implements exact TRL Best-Fit-Decreasing (`strategy="bfd"`, truncate overflow) per 1,000-row batch across worker processes via flat NumPy value-buffer gathers bit-identical to TRL's `_pack_bfd`.

## Result

Measured inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on Modal 16 pinned CPUs with `scripts/benchmarks/reference/compare.py run --repeats 3` (1 discarded warm-up + 3 interleaved repeats per side vs `f08583f65e4b`, **100% `inputs ok, batch_digests ok, cold_launches ok, whole_launch ok`**):

- **Primary row (`qwen3-4b-tokenization-cpu16`, `opt-hf`):** **`2,959,138.5 → 6,673,970.4 text-tokens/s`** (**`2.255×` / `+125.54%`**, saves `20.2s` launch-to-exit: `59.0s → 38.8s`).
- Additional verified `--repeats 3` rows on the exact same commit (`009de0d4d650`):
  - `qwen3-4b-data-processing-cpu16`: `3,227.5 → 7,219.2 rows/s` (**`2.237×` / `+123.68%`**, `-52.0%` CPU-seconds)
  - `inkling2-small-tokenization-cpu16`: `3,272,887.1 → 6,803,064.4 text-tokens/s` (**`2.079×` / `+107.86%`**)
  - `muse-glimmer-30b-tokenization-cpu16`: `4,021,374.1 → 7,541,875.7 text-tokens/s` (**`1.875×` / `+87.54%`**)
  - `nemotron-3.5-lightning-data-processing-cpu16`: `3,999.8 → 7,027.4 rows/s` (**`1.757×` / `+75.69%`**)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

CPU-only (16 pinned CPUs inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`); ~4 minutes for 3 interleaved repeats.

## What it builds on

Nothing beyond Halo's existing dependencies (`pyarrow`, `numpy`, `tokenizers`, `datasets`, `trl`).

## Limits

The fast tokenization and in-memory BFD packing paths target uncached offline raw-text bakes (`mode="text"`, `tokenizer_backend="hf"`, fast Rust backend, `packing_strategy="bfd"`, single `input_ids` column). Chat and VLM bakes, `gigatoken`, `bfd_split`/`wrapped` strategies, extra columns such as `labels`, and cached multi-rank maps fall back to Halo's existing paths.

## Acknowledgment

- Rules read and accepted by: @avikj, 2026-12-04
