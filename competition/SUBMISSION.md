# Submission

## Track

- Track: `opt-mistral`
- Model: `mistralai/Mistral-Small-4-119B-2603`
- Category (optimization tracks): `tokenization`
- Reference row (optimization tracks): `mistral-small-4-tokenization-cpu16`
- Best-use tracks: `modal`
- Team lead: @avikj
- Branch of the public fork that holds the final code: `submit-opt-mistral`

## What changed and why

Accelerates Halo's offline CPU raw-text preparation and tokenization path (`prepare_dataset.py --mode text`) bit-exactly across 4 modular files: direct parallel PyArrow Parquet reads (`halo/data/sources/loading.py`), overlapped tokenizer/dataset initialization (`halo/data/preprocessed/prepare_dataset_tool.py`), POSIX ForkPool + CoW Arrow + Rust `encode_batch_fast` with native `enable_truncation` and `/dev/shm` Arrow IPC (`halo/data/preprocessed/tokenization.py`), and ForkPool zero-copy flat-NumPy Best-Fit-Decreasing packing bit-identical to TRL (`halo/data/pipeline/coordinated_map.py`).

## Result

Measured inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on Modal (16 pinned CPUs (CPU-only)) with `scripts/benchmarks/reference/compare.py run --repeats 3` vs `f08583f65e4b` (**100% checks passed on every repeat**):

- **Reference row (`mistral-small-4-tokenization-cpu16`):** **`3513046.7 → 6876345.3 text-tokens/s`** (**`1.957× (+95.74%)`**)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

Runs on 16 pinned CPUs (CPU-only) inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` (~4 minutes).

## Platforms used

- **Modal:** Executed all clean-checkout 3-repeat interleaved `compare.py run` reference benchmarks inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on 16 pinned CPUs (CPU-only).

## What it builds on

Nothing beyond Halo's existing dependencies.

## Limits

See `limitations` in `competition/submission.yaml`.
