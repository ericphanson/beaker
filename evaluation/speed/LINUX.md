# Speed on Linux, without a GPU

This report has timings for Linux servers without a GPU. We measured them with [`tools/bench.py`](../../tools/bench.py) on
rented servers with an AMD EPYC 9575F, of which we used 6 cores. The photos have 2 to 4 megapixels, and all commands ran
with `--threads 6`. The builds took turns, and we repeated a run if other programs were too busy.

## Compared with beaker 0.6

The table shows the total time in seconds for a run, from start to exit, as the median of 7 rounds on 29 December 2026. The
ratio is the time of 0.7 divided by that of 0.6, with a 95% confidence interval, so values below 1 mean that 0.7 is faster.

| Command | Photos | Time, 0.6 | Time, 0.7 | Ratio | Memory, 0.6 | Memory, 0.7 |
|---|---|---|---|---|---|---|
| `crop` | 1 | 0.63 | 0.52 | 0.82 (0.79 to 0.85) | 0.2 GB | 0.5 GB |
| `crop` | 12 | 3.68 | 2.40 | 0.65 (0.58 to 0.67) | 0.3 GB | 0.6 GB |
| `cutout` | 1 | 1.47 | 0.53 | 0.37 (0.35 to 0.40) | 0.8 GB | 0.5 GB |
| `cutout` | 12 | 6.60 | 2.94 | 0.44 (0.42 to 0.47) | 1.0 GB | 0.7 GB |
| `quality` | 1 | 0.18 | 0.07 | 0.43 (0.41 to 0.43) | 0.09 GB | 0.06 GB |
| `quality` | 12 | 1.20 | 0.30 | 0.25 (0.24 to 0.26) | 0.10 GB | 0.15 GB |

For 0.6, `crop` stands for the equivalent `detect --crop=bird`.

**Beaker 0.7 needs more memory for `crop`**, probably because its detector calculates with 32-bit numbers, whereas the one of
0.6 used 8-bit integers. `cutout` needs less memory than in 0.6, although it now runs the detector first, because its new
model is much smaller.

**The times depend on the load of the server.** Other customers used 16 to 43 of its 128 threads during these runs. On a quiet
server on 27 December, `crop` on 12 photos took 3.41 seconds with 0.6 and 1.74 seconds with 0.7, which is a ratio of 0.50
(0.47 to 0.53). To find out whether a change since then has made beaker slower, we compared the two versions of 0.7 directly, in 11
rounds on one server. We found no clear difference: both used the same CPU time per photo, and the ratios of the total time were 0.97 (0.93 to 1.00) for `crop`,
1.10 (0.94 to 1.13) for `detect` and 1.07 (0.98 to 1.11) for `identify` on 12 photos.

## The memory arena of ONNX Runtime

If its memory arena is turned on, ONNX Runtime keeps the memory of one prediction for the next one instead of returning it
to the system. The table above was measured without the arena. On 27 December 2026, on a quiet server, we compared the time in seconds without it, with it,
and with an arena that is released after each prediction. The ratios are relative to the time without the arena.

| Command | Photos | Without arena | With arena | Ratio | Arena released | Ratio |
|---|---|---|---|---|---|---|
| `detect` | 1 | 0.41 | 0.41 | 1.00 (0.98 to 1.04) | 0.43 | 1.02 (0.98 to 1.08) |
| `detect` | 12 | 1.69 | 1.63 | 0.97 (0.94 to 1.07) | 1.67 | 1.02 (0.94 to 1.08) |
| `identify` | 1 | 0.61 | 0.61 | 1.00 (0.96 to 1.04) | 0.61 | 1.01 (0.99 to 1.03) |
| `identify` | 12 | 2.53 | 2.26 | 0.92 (0.87 to 0.95) | 2.45 | 1.00 (0.86 to 1.04) |
| `cutout` | 1 | 1.81 | 1.49 | 0.85 (0.82 to 0.88) | 1.49 | 0.82 (0.81 to 0.86) |
| `cutout` | 12 | 12.72 | 10.28 | 0.82 (0.77 to 0.85) | 12.21 | 0.99 (0.94 to 1.04) |

Beaker used the arena for a day, because `cutout` took 18% less time with it. In exchange, it needed more memory: on 12
photos, the peak went up from 2.2 to 2.7 GB for `cutout`, and from 0.58 to 0.67 GB for `detect`.

**Beaker no longer uses the arena**, since the small model for cutouts gains less from it. On 28 December 2026, in 9 rounds
with the small model, these were the ratios of the time without the arena to the time with it:

| Command | Photos | Time without the arena, relative | Memory with arena | Memory without |
|---|---|---|---|---|
| `detect` | 1 | 1.03 (0.94 to 1.14) | 0.46 GB | 0.46 GB |
| `detect` | 12 | 1.03 (0.94 to 1.14) | 0.66 GB | 0.60 GB |
| `identify` | 1 | 1.01 (0.92 to 1.06) | 0.59 GB | 0.57 GB |
| `identify` | 12 | 1.07 (0.98 to 1.08) | 0.85 GB | 0.82 GB |
| `cutout` | 1 | 1.02 (0.98 to 1.07) | 0.56 GB | 0.47 GB |
| `cutout` | 12 | 1.06 (0.98 to 1.09) | 0.83 GB | 0.65 GB |

The server was busy, so a difference of a few percent is possible.
