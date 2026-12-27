# Speed on Linux, without a GPU

Measured on 27 December 2026 on a rented server (AMD EPYC 9575F, limited to 6 cores) with
[`tools/bench.py`](../../tools/bench.py): 5 rounds in which the builds take turns, on 12 photos of 2 to 4 megapixels.
Runs disturbed by other programs were repeated. All commands ran with `--threads 6`.

## Compared with beaker 0.6

Seconds for a whole run, from start to exit. The ratio is new to old, with its 95% interval, so below 1 is faster.

| Command | Photos | 0.6 | 0.7 | Ratio | Memory, 0.6 | Memory, 0.7 |
|---|---|---|---|---|---|---|
| `crop` | 1 | 0.60 | 0.47 | 0.79 (0.75 to 0.83) | 0.2 GB | 0.5 GB |
| `crop` | 12 | 3.41 | 1.74 | 0.50 (0.47 to 0.53) | 0.3 GB | 0.6 GB |
| `quality` | 1 | 0.18 | 0.08 | 0.44 (0.41 to 0.48) | 0.09 GB | 0.06 GB |
| `quality` | 12 | 1.15 | 0.24 | 0.21 (0.19 to 0.23) | 0.10 GB | 0.15 GB |
| `cutout` | 1 | 1.27 | 1.76 | 1.37 (1.36 to 1.51) | 0.8 GB | 1.6 GB |
| `cutout` | 12 | 6.04 | 13.35 | 2.21 (2.12 to 2.28) | 1.0 GB | 2.3 GB |

In 0.6, `crop` was `detect --crop=bird`.

**`cutout` is slower than in 0.6,** mostly because its model is slower. It also runs the detector first, and runs the
model once for each bird (14 in these photos) instead of once for each photo. We keep it because the cutouts are better:
with the old model, or with a single pass over the photo, more of them are unusable ([results](../cutout/RESULTS.md)).

## The memory arena of ONNX Runtime

With its arena, ONNX Runtime keeps the memory of one inference for the next one instead of returning it to the system.
The table above was measured without it. "Released" returns the memory after each inference.

| Command | Photos | Without | Arena | Ratio | Released | Ratio |
|---|---|---|---|---|---|---|
| `detect` | 1 | 0.41 | 0.41 | 1.00 (0.98 to 1.04) | 0.43 | 1.02 (0.98 to 1.08) |
| `detect` | 12 | 1.69 | 1.63 | 0.97 (0.94 to 1.07) | 1.67 | 1.02 (0.94 to 1.08) |
| `identify` | 1 | 0.61 | 0.61 | 1.00 (0.96 to 1.04) | 0.61 | 1.01 (0.99 to 1.03) |
| `identify` | 12 | 2.53 | 2.26 | 0.92 (0.87 to 0.95) | 2.45 | 1.00 (0.86 to 1.04) |
| `cutout` | 1 | 1.81 | 1.49 | 0.85 (0.82 to 0.88) | 1.49 | 0.82 (0.81 to 0.86) |
| `cutout` | 12 | 12.72 | 10.28 | 0.82 (0.77 to 0.85) | 12.21 | 0.99 (0.94 to 1.04) |

Beaker uses the arena, because it makes `cutout` 18% faster and slows nothing down. The price is memory: `cutout` peaks
at 2.7 instead of 2.2 GB on 12 photos, and `detect` at 0.67 instead of 0.58 GB.
