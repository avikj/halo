# Submission

## Track

- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category (optimization tracks): `tokenization`
- Reference row (optimization tracks): `muse-glimmer-30b-tokenization-cpu16`
- Best-use tracks: `modal`
- Team lead: @avikj
- Branch of the public fork that holds the final code: `submit-opt-meta`

## What changed and why

Accelerates Halo's offline CPU raw-text preparation and tokenization path (`prepare_dataset.py --mode text`) bit-exactly across 4 modular files: direct parallel PyArrow Parquet reads (`halo/data/sources/loading.py`), overlapped tokenizer/dataset initialization (`halo/data/preprocessed/prepare_dataset_tool.py`), POSIX ForkPool + CoW Arrow + Rust `encode_batch_fast` with native `enable_truncation` and `/dev/shm` Arrow IPC (`halo/data/preprocessed/tokenization.py`), and ForkPool zero-copy flat-NumPy Best-Fit-Decreasing packing bit-identical to TRL (`halo/data/pipeline/coordinated_map.py`).

## Result

Measured inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on Modal (16 pinned CPUs (CPU-only)) with `scripts/benchmarks/reference/compare.py run --repeats 3` vs `f08583f65e4b` (**100% checks passed on every repeat**):

- **Reference row (`muse-glimmer-30b-tokenization-cpu16`):** **`4021374.1 → 7541875.7 text-tokens/s`** (**`1.875× (+87.54%)`**)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-tokenization-cpu16
```

Runs on 16 pinned CPUs (CPU-only) inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` (~4 minutes).

## Platforms used

- **Modal:** Executed all clean-checkout 3-repeat interleaved `compare.py run` reference benchmarks inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on 16 pinned CPUs (CPU-only).

## What it builds on

Nothing beyond Halo's existing dependencies.

## Limits

See `limitations` in `competition/submission.yaml`.
