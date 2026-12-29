# The small quality model

`beaker quality` and the GUI show a score for the technical quality of a photo, which comes from PaQ-2-PiQ. We trained [a small network](../../quality_model/small/README.md)
to copy this score, because browsers download the model by default. Can it replace PaQ-2-PiQ?

**Yes.** It passed all criteria. The file is a sixth of the size, and the model is about four times as fast in browsers and six times as fast natively. In browsers, it needs 35 MB
of memory instead of 231 MB. Its scores differ from the present ones by 0.6 points on average. On 10,794 photos taken with phones, they agree slightly better with
people's ratings than the present scores.

The [plan](../PLAN-smaller-models.md#quality-model) set the criteria before the test, and each test ran once ([log](OPENED.md)). Both models ran in beaker 0.7.0 on the CPU.
95% confidence intervals are in brackets. They come from resampling photographers, or groups of ten neighboring photos for SPAQ.

| | Question | Criterion | Result | |
|---|---|---|---|---|
| Q1 | Rank correlation with the present score, 2,921 photos of `detector/` | at least 0.97, interval above 0.96 | **0.978** [0.975, 0.980] | passed |
| | Mean difference | at most 1 point, interval below 1.1 | **0.59 points** [0.57, 0.60] | passed |
| Q2 | Same order of two shots in a series that differ by 1 point or more, 2,652 pairs | at least 90%, interval above 87% | **95.5%** [94.1, 96.6] | passed |
| Q3 | Change of the rank correlation with people, 10,794 photos of SPAQ | at most 0.01 lower, interval above −0.02 | **0.005 higher** [0.002, 0.007] | passed |
| Q4 | File | at most 3 MB | **2.0 MB** instead of 11.8 MB | passed |
| | WebAssembly, 1 and 2 threads | at least 3 times as fast | **4.7 and 3.8 times** (35 and 25 ms instead of 165 and 97 ms) | passed |
| | ONNX Runtime, 1 and 4 threads | at least 3 times as fast | **6.6 and 6.4 times** (10 ms instead of 65 ms) | passed |
| | WebAssembly memory | at most half | **15%** (35 MB instead of 231 MB) | passed |

After compression by the server, browsers download 1.7 MB instead of 7.8 MB. We measured the speed with the trained file on an AMD EPYC 7702, in Node.js with ONNX Runtime
Web 1.31.1.

## How close is the copy?

Beaker rounds the score to whole points when it shows it. For 50% of the photos of `detector/`, this number stays the same, and for 93% it changes by at most one. 1.5% of the scores
change by more than 2 points, and the largest change is 5.7 points. For comparison, the score of PaQ-2-PiQ itself changes by 1.1 points on average if the photo is mirrored, and
the rank correlation is only 0.91 (1,648 validation photos).

| Photos | Number | Rank correlation with the present score | Mean difference |
|---|---|---|---|
| Birdsnap | 607 | 0.968 [0.961, 0.974] | 0.60 |
| Open Images, no birds | 608 | 0.970 [0.964, 0.975] | 0.58 |
| Open Images | 443 | 0.976 [0.968, 0.981] | 0.56 |
| Camera traps (Doñana) | 315 | 0.972 [0.957, 0.982] | 0.61 |
| PASCAL VOC 2012 | 309 | 0.969 [0.959, 0.976] | 0.57 |
| PASCAL VOC 2007 | 256 | 0.959 [0.939, 0.971] | 0.58 |
| Wikimedia Commons | 227 | 0.967 [0.952, 0.976] | 0.61 |
| IBERBIRDS | 156 | 0.984 [0.975, 0.988] | 0.55 |

Within series, 92.2% [90.4, 93.6] of the pairs that differ by at least 0.5 points keep their order, and 98.5% [97.7, 99.4] of those that differ by at least 2 points.

## Agreement with people

| Photos | Rank correlation with people, PaQ-2-PiQ | Change with the small model |
|---|---|---|
| SPAQ, 10,794 photos (test) | 0.763 [0.755, 0.771] | +0.005 [+0.002, +0.007] |
| KonIQ-10k, 10,073 photos (validation) | 0.527 | +0.001 [−0.003, +0.004] |
| LIVE in the Wild, 1,169 photos (validation) | 0.590 | −0.006 [−0.017, +0.003] |

On SPAQ, the scores of the two models have a rank correlation of 0.985 [0.985, 0.986] and differ by 0.78 points on average [0.76, 0.79]. The photos were taken with phones and vary
more in quality than those of `detector/`: the standard deviation of the present score is 7.3 points instead of 4.4.

## Limitations

- **The score itself is no better than before.** This test only shows that the copy is as good as PaQ-2-PiQ. How well either of them rates photos of birds is still unknown.
- **WebGPU.** The small model is no faster than the present one if the browser has a fast GPU. On an RTX 5080 in Chromium, it takes 4.3 ms, and the browser version of PaQ-2-PiQ 3.4 ms
  (4.6 and 4.0 ms without graph capture). The scores of 50 photos are the same as with WebAssembly, to 0.00002 points.
- **Macs.** We didn't run the trained file on a Mac. On Macs, beaker runs the quality model on the CPU with ONNX Runtime, as on Linux.
- **Photographers.** 43 photographers of the validation set of `series/` and four of `detector/` also took training photos. Their photos are left out
  ([list](left-out.csv)). VOC 2012 and Birdsnap don't name photographers, so some of them may remain.
- **Quantization.** Storing the weights in 8 bits changes the score by 0.08 points on average and by up to 0.37 points (100 photos).

## Using it in beaker

We recommend the small model everywhere, natively and in browsers. PaQ-2-PiQ needs a separate file for each, while the new model is one file for both. This would have to change:

- **Release:** publish `quality-model-v2.onnx` (1,982,558 bytes, MD5 `b32cb822362984afa60a2b42c072dc73`).
- **`beaker/src/models.rs`:** the entries for `Role::Quality` in both lists of models, with the same file.
- **`tools/web_models.py`:** `quality()` and its entry in `MODELS` can go, since the file works in browsers as it is. It already has the scores of the two check photos in
  `beaker.check`, which `is_right` in `beaker/src/session_web.rs` compares before it uses a GPU.
- **`beaker/src/quality.rs`:** no change to `Scorer`. The comments and the expected score in `agrees_with_the_python_reference` change (75.1 instead of 74.6 for `example.jpg`).
- **Documentation:** the README, `docs/models.md`, `docs/web.md` (sizes and times), `NOTICE` and `beaker-gui/src/sheets/licenses.rs`.

The GUI computes saved scores again, because `beaker-gui/src/work.rs` stores the name of the model with them.

We tried the file with beaker 0.7.0 and in ONNX Runtime Web on
the CPU, where the scores of 100 photos were the same as natively (to 0.00001 points), and with WebGPU in Chromium ([limitations](#limitations)).

## Files

```sh
beaker quality --recursive --json PHOTOS > present.jsonl
beaker quality --recursive --json --model-path quality-model-v2.onnx PHOTOS > new.jsonl
uv run evaluation/quality/score.py photos present.jsonl new.jsonl
```

`fetch.py` downloads the photos of SPAQ and their ratings. The other photos come from `evaluation/detector/fetch.py` and `evaluation/series/fetch.py`. `results/` has the scores of
both models for all photos. The ratings of SPAQ are for research and education only, so they are not in this repository.
