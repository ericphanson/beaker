# How fast is beaker on a Mac: results

Measured on 27 December 2026 by the [plan](PLAN.md), on a MacBook Pro with an M5 Max (18 processor cores, 40 GPU
cores), macOS 26.6, on mains power. "Before" is `eph/ultra` at dc7815b, where every model runs on the processor,
one photo at a time. "Now" is the same with the models on the GPU and up to 8 photos under way.

## How long it takes

Seconds for a whole run, from start to exit. The photos have 11 to 22 megapixels.

| Command | 1 photo, before | now | 24 photos, before | now | 192 photos, before | now |
|---|---|---|---|---|---|---|
| `detect` | 0.25 | 0.22 | 1.97 | 0.39 | 20.0 | 2.0 |
| `cull` | 0.25 | 0.22 | 1.99 | 0.39 | 19.3 | 1.9 |
| `identify` | 0.37 | 0.23 | 3.44 | 0.46 | 33.4 | 4.2 |
| `cutout` | 1.02 | 0.38 | 21.6 | 1.5 | not measured | 19.7 |
| `quality` | 0.062 | 0.066 | 0.43 | 0.37 | | |

How many times faster, with the 95% interval:

| Command | 1 photo | 24 photos | 192 photos |
|---|---|---|---|
| `detect` | 1.1 | 5.1 (5.1 to 5.2) | 9.8 (8.6 to 10.0) |
| `cull` | 1.1 | 5.2 (5.1 to 5.2) | 10.1 (10.1 to 10.1) |
| `identify` | 1.6 | 7.5 (7.4 to 7.7) | 8.3 (8.0 to 8.4) |
| `cutout` | 2.7 | 14.1 (11.8 to 14.5) | |
| `quality` | 0.94 | 1.2 | |

- **Differences below 3% mean nothing here.** The same program under a second name came out up to 2.7% faster, though
  the interval of that excluded zero.
- `quality` runs on the processor in both. For one photo it is 4 ms slower than before.
- `cutout` slows down in a long run: 63 ms for each of 24 photos, 102 ms for each of 192. The GPU lowers its speed as
  it warms up. The old program would have needed several minutes for each run on 192 photos, so there is none.
- The old `detect` took a quarter longer per photo in the long run than in the one on 24, probably because the processor
  warms up too. The new one took a third less, because starting counts for less. So it gains more there.
- Processor time per photo in the runs on 24: `detect` 0.51 before and 0.07 s now, `identify` 0.85 and 0.11 s, `cutout`
  5.8 and 0.36 s.
- Most memory in the runs on 24: `detect` 1.15 and 0.77 GB, `identify` 1.39 and 1.18 GB, `cutout` 4.2 and 1.7 GB.

**The first run** of each model takes longer, because Core ML prepares it: 0.8 s for `detect`, 1.3 s for `identify` and
2.4 s for `cutout`, against 0.25, 0.37 and 1.0 s before. That is with empty caches of beaker and Core ML. On a Mac that
had never run the model at all, we have seen up to 15 seconds.

**One prediction**, after a second of work, called from Python on the same picture:

| Model | Processor, ms | GPU, ms |
|---|---|---|
| Detector | 69 | 9.2 |
| Species | 25 | 3.1 |
| Cutout | 380 | 29, and 41 when warm |

What limits `detect` now is the GPU. In a run on 600 small photos it was predicting 99.9% of the time, while the 8 threads
spent about 73% of theirs waiting for it.

Six of the main runs were thrown away and repeated because other programs were too busy. The timings of `quality` are from a later
build, with a fix that the first timings led to: beaker reached for the GPU, which takes 25 ms, also when the
model had no use for it.

## Processor time of the resizing

Each photo is made smaller for the models. The library for that shares out even a small photo among all threads, which then
go on looking for work. Since 27 December 2026 beaker does it on one thread for photos under 8 megapixels. The answers are
the same to the last byte. Medians per photo of `detect` on the GPU:

| Photos | Seconds, many threads | one | Processor cycles, many threads | one |
|---|---|---|---|---|
| 600 small ones | 0.0065 | 0.0066 | 0.094 billion | 0.059 billion |
| 24 of 2 megapixels | 0.014 | 0.014 | 0.106 billion | 0.079 billion |
| 24 of 6 megapixels | 0.015 | 0.015 | 0.170 billion | 0.121 billion |
| 24 of 12 megapixels | 0.016 | 0.016 | 0.258 billion | 0.179 billion |

In runs that took turns, the program with this change was 1.4% faster on 150 small photos (0.9 to 2.1%) and 3.6% on 600 (3.0 to 4.1%).

Larger photos would also take a third less, but one large photo alone would take longer with `--device cpu`: 3.7 ms of 267 for
12 megapixels, 4.9 ms of 294 for 20, and 10.6 ms of 311 for 45. For 6 megapixels it is 2.4 ms of 263. On the GPU
there is no such difference, because the model is still being opened meanwhile. We did not measure the power itself.

## Does it say the same?

Development photos, on a MacBook Pro with an M5 Max and macOS 26.6. The processor is ONNX Runtime
(`--device cpu`), the GPU is Core ML.

- **Repeats.** `detect` and `identify` on 2,925 photos, twice each on the GPU: the same to the last byte.
- **Cutouts**, 1,200 photos: the same 84 of 722 photos with birds are spoiled on both (difference 0.0
  percentage points, 95% interval -0.6 to +0.6).
- **Finding birds**, 2,925 photos: both miss the same 11.3% of 2,647 birds. In 4 photos the GPU reports 1 or 2 birds
  more, all with a confidence of 0.50 to 0.52, where 0.5 is the limit.

**One run on each device fails the plan's strict rule** (no score worse by more than 0.2 points or with an interval that
excludes zero on the bad side) in these places:

| Score | Processor | GPU | Difference, 95% interval |
|---|---|---|---|
| Photos without birds in which `cutout` shows something | 11 of 406 | 12 of 406 | +0.2 (0.0 to +0.7) |
| Birds, F1 | 81.8 | 81.7 | -0.1 (-0.2 to -0.0) |
| Birds, F1, with close-ups (`--crop=all`) | 81.8 | 81.5 | -0.3 (-0.5 to -0.1) |
| False birds per 100 photos, with close-ups | 22.0 | 22.4 | +0.4 (+0.1 to +0.7) |

**Over 8 versions of each photo the GPU passes the same rule.** In each version every colour value is changed by -1, 0 or +1 at
random ([plan](PLAN.md#chance-or-bias), `chance.py`). The scores are means over the versions:

| Score | Processor | GPU | Difference, 95% interval | In single versions |
|---|---|---|---|---|
| Birds missed, % | 11.30 | 11.30 | +0.01 (-0.02 to +0.03) | -0.04 to +0.11 |
| False birds per 100 photos | 22.06 | 21.98 | -0.08 (-0.17 to -0.02) | -0.46 to +0.05 |
| Birds, F1 | 81.71 | 81.74 | +0.03 (0.00 to +0.07) | -0.06 to +0.22 |
| Photos without birds that get one, % | 21.15 | 21.00 | -0.15 (-0.32 to -0.02) | -0.50 to 0.00 |
| With close-ups: birds missed, % | 11.40 | 11.40 | +0.01 (-0.02 to +0.05) | -0.04 to +0.11 |
| False birds per 100 photos | 22.17 | 22.09 | -0.08 (-0.16 to 0.00) | -0.46 to +0.10 |
| Birds, F1 | 81.64 | 81.66 | +0.03 (-0.02 to +0.07) | -0.07 to +0.22 |
| Photos without birds that get one, % | 21.15 | 21.00 | -0.15 (-0.32 to -0.02) | -0.50 to 0.00 |

The changed photos move the scores of the processor alone by more than that: its F1 is between 81.6 and 81.8. We do
not conclude that the GPU is better. The differences in its favour are as small, and mostly from one of the versions.

**Why the original photos say otherwise.** With close-ups, -0.3 is more than in any of the 8 versions. All of it comes
from 8 of the 2,925 photos, and one build gives the same on both devices as the two used first:

- In 7 of them the processor also gives the GPU's answer in some of the versions, and the GPU the processor's, about
  equally often. An example is a photo without birds where the processor reports none in the original. In the versions
  each device reports one in 6 of 8.
- In the last one the boxes are the same to 0.1 pixels. They overlap the label by almost exactly 0.5, the least that
  counts as found.

So a few birds are near a limit, and in the original photos they fell the processor's way. What this does not show:

- The cutouts were not repeated. Their one photo more comes from the detector, too.
- The processor looked only at the 281 photos with unsettled answers. Of the others, 150 were checked in 2 versions, and all of them
  in the original photos: none scored differently.
- With close-ups the outcome depended on small changes more than it had to, on both devices: any box that overlapped the bird
  could replace its box. Since then the two must share more than half (IoU).

**Names of birds**, the same 2,925 photos with 3,707 birds that both find; the place is known for 23 photos:

- 15 birds get another name. In each case one of the two names is a broader group that contains the other, such
  as *Sterna* and Laridae, or just "bird". No bird gets two names that exclude each other.
- For half of the birds, the probability of the likeliest species differs by less than 0.0003. For 227 birds it
  differs by more than 0.01, and for one by 0.41.

The large differences come from the crop, not from the GPU. The species model gets a square cut at whole
pixels. The GPU's box can be a few hundredths of a pixel elsewhere, which sometimes moves the square, or changes
its size, by one pixel. For the 17 birds in 10 of the photos that differed most:

| | Birds | Largest difference in the probability of the likeliest species |
|---|---|---|
| GPU and processor, given the same square | 17 | 0.004 |
| Processor alone, square of the one run and of the other, where they are not the same | 9 | 0.42 |

So the species model itself is sensitive to one pixel, for some birds that it is not sure of. The same happens
when a photo is cropped a little differently.

## The detector's own engine on an M5

Measured on 27 December 2026 on the same Mac by the [plan](METAL-PLAN.md). "Before" is `eph/ultra` at ccaeb7e, with the
detector in Core ML. "Now" has the engine in `beaker/src/engines/metal_detect`. The builds took turns: 25 rounds for `detect` on
one photo, 11 to 15 for the other commands on one photo, 5 to 9 on 24 and 192, 7 on 600, and 3 for `cutout` on 192.
The desktop was in use. A run was repeated if other programs used more than 25% of the GPU or 3 processor cores (4 for `identify` on
1 and 192 photos), which is more than the 10% and 2 cores allowed above.

Seconds for a whole run:

| Command | Photos | Before | Now | Now / before, 95% interval |
|---|---|---|---|---|
| `detect` | 1 large | 0.228 | 0.100 | 0.44 (0.43 to 0.45) |
| `detect` | 24 large | 0.40 | 0.22 | 0.55 (0.54 to 0.57) |
| `detect` | 192 large | 1.64 | 1.16 | 0.68 (0.65 to 0.74) |
| `detect` | 600 small | 5.30 | 2.43 | 0.47 (0.44 to 0.48) |
| `cull` | 1 large | 0.207 | 0.091 | 0.44 (0.42 to 0.45) |
| `cull` | 24 large | 0.40 | 0.22 | 0.57 (0.47 to 0.61) |
| `cull` | 192 large | 1.88 | 1.23 | 0.70 (0.60 to 0.73) |
| `identify` | 1 large | 0.230 | 0.162 | 0.70 (0.69 to 0.71) |
| `identify` | 24 large | 0.49 | 0.38 | 0.80 (0.77 to 0.81) |
| `identify` | 192 large | 2.50 | 2.20 | 0.86 (0.84 to 0.89) |
| `cutout` | 1 large | 0.387 | 0.374 | 0.97 (0.96 to 0.98) |
| `cutout` | 24 large | 1.52 | 1.49 | 0.99 (0.97 to 1.01) |
| `cutout` | 192 large | 18.3 | 17.7 | 0.96 (0.94 to 1.02) |

Large photos have 11 to 22 megapixels, small ones 1.6 in the median. With large photos, reading them now takes most of the time.

- **One photo gains most of all**, because the engine opens in 0.05 s and Core ML needs longer to get ready.
- **`cutout` and `identify` now open their own model before the detector.** At first `cutout` on one photo took 8% longer, because the
  engine opens before anything else goes on, and the slower model had to wait for it.
- **The same program under a second name** came out within 2% of the first, for `detect`, `cull` and `identify` on one photo
  and `identify` on 192.
- **The first run** takes 0.9 s, as before. macOS then compiles the shaders, and beaker compares the answers with ONNX Runtime's.
- **Memory** at its highest is up to 80 MB more: 757 instead of 680 MB for the 600 small photos.
- The plan's limits were 25% less time for 600 small photos, and one photo not slower. Both are met.
- The number of photos at once on the GPU is three: two took 5% longer, and four were no faster.
- **Known only for an M5 Max with 40 GPU cores.** On an M5 with fewer cores the gain may differ. The engine is never used on older
  Macs. It is used on later ones, if its answers there are right.

**Its answers**, compared with the processor (`--device cpu`):

- **It passes the strict rule** over the 8 versions of 2,925 photos. No interval excludes zero, and no difference is
  above 0.07 points, where 0.2 are allowed:

| Score | Processor | Engine | Difference, 95% interval |
|---|---|---|---|
| Birds missed, % | 11.30 | 11.31 | +0.02 (-0.01 to +0.06) |
| False birds per 100 photos | 22.06 | 22.01 | -0.05 (-0.13 to +0.03) |
| Birds, F1 | 81.71 | 81.71 | 0.00 (-0.04 to +0.04) |
| Photos without birds that get one, % | 21.15 | 21.08 | -0.06 (-0.19 to +0.02) |
| With close-ups: birds missed, % | 11.30 | 11.30 | +0.01 (-0.03 to +0.04) |
| False birds per 100 photos | 22.01 | 21.94 | -0.06 (-0.15 to +0.01) |
| Birds, F1 | 81.79 | 81.81 | +0.02 (-0.02 to +0.06) |
| Photos without birds that get one, % | 21.15 | 21.08 | -0.06 (-0.19 to +0.02) |

- **The original photos**, once on each device, with and without close-ups: the same 11.3% of birds are missed. One photo more
  without birds gets one, false birds per 100 photos are 22.2 instead of 22.0, and F1 is 81.7 instead of 81.8 (-0.2 to 0.0). As with Core
  ML above, that is chance: over the 8 versions the differences vanish.
- **Repeats.** `detect` on the 2,925 photos four times, two of them at the same time and one with `--threads 1`: the same to the last
  byte. So are the outputs of 18 programs that start together on a Mac that has never run the engine.
- **The same as the experiment**: all 106 passes with their 561 ranges of memory, and the answers for 238 photos, bit for
  bit, also with 8 threads that ask at once.
- **It falls back.** With shaders that do not compile, another order of the registers, or boxes that are 10% too large, beaker warns once
  and gives Core ML's answers to the last byte. Later runs are silent.
- **Long runs.** 10,000 predictions from 8 threads: memory stays at 214 MB, with 8 open files.
- **Others are not touched.** With `--device cpu` and `--device coreml`, all eight commands that take photos write the same bytes as before.
- **It can be deleted** by the instructions in its folder: three lines elsewhere, and all remaining tests pass.

## The processor of the same Mac, and its memory arena

Measured on 27 December 2026 with `--device cpu`, on 24 large photos in 4 rounds, with the arena of ONNX Runtime on and off
([why](LINUX.md#the-memory-arena-of-onnx-runtime)). Seconds for a whole run, and most memory:

| Command | GPU | Processor, arena on | Off | Memory, arena on | Off |
|---|---|---|---|---|---|
| `detect` | 0.21 | 2.08 | 2.04 | 1.47 GB | 1.40 GB |
| `cull` | 0.21 | 2.08 | 2.09 | 1.47 GB | 1.39 GB |
| `identify` | 0.36 | 3.58 | 3.52 | 1.94 GB | 1.72 GB |
| `cutout` | 2.56 | 25.8 | 25.9 | 9.3 GB | 8.9 GB |

- **The arena does not change the time on this Mac**, and takes 4 to 13% more memory. On Linux it makes `cutout` 18% faster.
- The processor takes about 10 times as long as the GPU. `cutout` took longer here on both than in the tables above, probably because
  the runs on the processor heat the Mac up.
