# GQA page packing experiment

Branch `experiment/gqa-pack` changes only the preparation of K and V inside the
custom backend. The TileOPs paged attention reader, native cache writes and
vLLM model are unchanged. This is a prototype for 4 KV heads of width 256.

A single Triton kernel gathers the referenced physical pages into two contiguous
tensors and zeros unused tokens. It replaces an index-select of whole pages
followed by two separate layout copies. The intermediate tensors still scale
with the block table width. Direct support for native strides could eliminate
them.

## Paired H200 rerun

A separate H200 was used for this experiment. Compare rows within each table.
Replays used `FULL_DECODE_ONLY` and 128 input plus 32 generated tokens.
[Per-trial numbers](bench/page_pack.json) include the prefill sample and capture counters.

| Model configuration | B1 output tokens/s | B4 aggregate output tokens/s |
| --- | ---: | ---: |
| Native | 62.67 | 241.84 |
| Original GQA adapter | 59.31 | 204.55 |
| Single-pass GQA adapter | 57.74 | 236.14 |

The GQA-only experiment improved B4 by 15.4% over the original adapter and
remained 2.4% below native. B1 fell by 2.6% relative to the original adapter.
Each measurement is a median over five timed requests after two warmups.
Both adapters matched native on all 126 chat tokens and 160 fixed-length tokens.
The GPU unit test compares every packed value with a reference on ragged,
remapped pages, including an empty request and a padded page stride.

| CUPTI region | Original µs per layer | Single-pass µs per layer |
| --- | ---: | ---: |
| GQA read B1 | 61.60 | 14.35 |
| GQA read B4 | 193.58 | 24.64 |

The separate [CUPTI experiment](PROFILE.md) profiles GQA with GDN decode
enabled identically on both sides. The table isolates only the GQA region.
The fused staging kernel itself took 3.22 µs at B1 and 8.01 µs at B4.
These timings exclude the cache write and do not predict full-request gains
by themselves.

## Reproduce

Run `bash bench/container.sh results/gqa gqa --graph --gqa` in separate
checkouts of the original commit `d79b6c5` and this branch. Generate the
reference with `bash bench/container.sh results/native native --graph` on the
same GPU. Use `bench/compare.py` to compare each run against it.
Run `python -m unittest discover -s tests -p test_pack.py` in a CUDA environment
with PyTorch and Triton.
