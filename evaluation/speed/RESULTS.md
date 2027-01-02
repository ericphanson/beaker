# Speed evaluation on a Mac

This report measures how much faster beaker is when its models run on the GPU of a Mac, and whether the GPU gives the
same results as the CPU. The [plan](PLAN.md) was written before the final measurements, which are from 27 December 2026.

## Summary

The table shows the total time in seconds for a run on photos of 11 to 22 megapixels, from start to exit. In the "before"
version, all models run on the CPU and beaker processes one photo at a time. In the "after" version, the models run on
the GPU through Core ML, and beaker processes up to 8 photos in parallel.

| Command | 1 photo, before | 1 photo, after | 24 photos, before | 24 photos, after | 192 photos, before | 192 photos, after |
|---|---|---|---|---|---|---|
| `detect` | 0.25 | 0.22 | 1.97 | 0.39 | 20.0 | 2.0 |
| `cull` | 0.25 | 0.22 | 1.99 | 0.39 | 19.3 | 1.9 |
| `identify` | 0.37 | 0.23 | 3.44 | 0.46 | 33.4 | 4.2 |
| `cutout` | 1.02 | 0.38 | 21.6 | 1.5 | not measured | 19.7 |
| `quality` (CPU only) | 0.062 | 0.066 | 0.43 | 0.37 | | |

- **For 24 photos, beaker is 5 to 14 times faster**, depending on the command. For a single photo, the difference is
  much smaller, and `quality` does not use the GPU at all.
- **On an M5, the detector is faster still.** After these measurements, we added
  [an engine for this GPU](#the-detectors-own-engine-on-an-m5), which reduced the time of `detect` by another 32 to 56%.
- **The first run of each model takes longer**, because Core ML has to prepare it. A first run on one photo takes 0.8 to
  2.4 seconds, depending on the command, but we have seen up to 15.
- **The GPU finds the same birds as the CPU, apart from a few borderline cases.** The accuracy of `detect` and `cutout`
  is practically the same. However, a single run on the original photos failed our strict criterion. We then added a
  second test, which averages over small random changes to the photos, and the GPU passed that one.
- **Species names rarely differ.** For 15 of 3,707 birds, one device gives a broader group than the other. They never
  give contradictory names.

## Setup

- **Computer:** a MacBook Pro with an M5 Max (18 CPU cores, 40 GPU cores) and macOS 26.6, on mains power.
- **Versions:** "before" is commit dc7815b of the branch `eph/ultra`, and "after" is the same with GPU support and
  parallel processing.
- **Photos:** the 24 largest validation photos of the [detector evaluation](../../models/detector/evaluation/RESULTS.md#data-and-labels). The
  runs on 192 photos use each of them eight times. The times depend on the size of the photos and the number of birds.
- **Method:** `tools/bench.py` runs the versions in random order, with a pause before each run, and repeats a run if
  other programs were too busy. It reports the median, and a 95% confidence interval from a bootstrap over the rounds.
- **Repeated runs:** six of the main runs were discarded and repeated because other programs were too busy.
- **Measurement error:** we also measured the same program under two names. One came out up to 2.7% faster, with a
  confidence interval that excluded zero, so differences below 3% are not meaningful here.

## Speed

Speedup from before to after, with 95% confidence intervals:

| Command | 1 photo | 24 photos | 192 photos |
|---|---|---|---|
| `detect` | 1.1 | 5.1 (5.1 to 5.2) | 9.8 (8.6 to 10.0) |
| `cull` | 1.1 | 5.2 (5.1 to 5.2) | 10.1 (10.1 to 10.1) |
| `identify` | 1.6 | 7.5 (7.4 to 7.7) | 8.3 (8.0 to 8.4) |
| `cutout` | 2.7 | 14.1 (11.8 to 14.5) | |
| `quality` | 0.94 | 1.2 | |

- `quality` runs on the CPU in both versions. For one photo, it is 4 ms slower than before.
- `cutout` slows down in long runs, from 63 ms per photo with 24 photos to 102 ms with 192, because of thermal
  throttling: the GPU reduces its clock speed as it heats up. We did not measure the old version on 192 photos, since each run would have taken several
  minutes.
- `detect` gains more on 192 photos than on 24. The old version took a quarter longer per photo in the long run,
  probably because the CPU warms up as well. The new one took a third less, because the startup time is spread over more
  photos.

CPU time and memory also went down. For the runs on 24 photos:

| Command | CPU time per photo, before | CPU time per photo, after | Peak memory, before | Peak memory, after |
|---|---|---|---|---|
| `detect` | 0.51 s | 0.07 s | 1.15 GB | 0.77 GB |
| `identify` | 0.85 s | 0.11 s | 1.39 GB | 1.18 GB |
| `cutout` | 5.8 s | 0.36 s | 4.2 GB | 1.7 GB |

### The first run

If the caches of beaker and Core ML are empty, a run on one photo takes 0.8 s for `detect`, 1.3 s for `identify` and
2.4 s for `cutout`, compared to 0.25, 0.37 and 1.0 s before. On a Mac that had never run the model at all, we have seen
up to 15 seconds.

### Single predictions

The time for one image through each model, called from Python on the same image after a second of warm-up:

| Model | CPU | GPU |
|---|---|---|
| Detector | 69 ms | 9.2 ms |
| Species | 25 ms | 3.1 ms |
| Cutout | 380 ms | 29 ms, or 41 ms once the GPU is warm |

The GPU is now the bottleneck for `detect`. In a run on 600 small photos, it was running predictions 99.9% of the time,
while the 8 threads spent about 73% of their time waiting for it.

### Resizing small photos on one thread

Every photo has to be resized before it is passed to a model. The resizing library uses all threads even for small photos.
When the threads run out of work, they keep spinning for a while, which wastes CPU time. Beaker therefore uses a single
thread for photos under 8 megapixels now. The output is byte-for-byte the same. The table shows the medians per photo for
`detect` on the GPU:

| Photos | Time, all threads | Time, one thread | CPU cycles, all threads | CPU cycles, one thread |
|---|---|---|---|---|
| 600 small ones | 0.0065 s | 0.0066 s | 0.094 billion | 0.059 billion |
| 24 of 2 megapixels | 0.014 s | 0.014 s | 0.106 billion | 0.079 billion |
| 24 of 6 megapixels | 0.015 s | 0.015 s | 0.170 billion | 0.121 billion |
| 24 of 12 megapixels | 0.016 s | 0.016 s | 0.258 billion | 0.179 billion |

When we alternated between the two versions, the one with this change was 1.4% faster on 150 small photos (0.9 to 2.1%)
and 3.6% faster on 600 (3.0 to 4.1%).

We still use all threads for larger photos. A single thread would need about a third fewer CPU cycles there as well, but
it would make a run on a single photo slightly slower with `--device cpu`: by 4 ms for 12 megapixels, 5 ms for 20 and
11 ms for 45, out of a total of 270 to 310 ms. Below the limit, the difference is smaller (2.4 ms for 6 megapixels). On
the GPU there is no difference, because the photo is resized while the model is still loading.

## Accuracy on the GPU compared to the CPU

We compared Core ML on the GPU with ONNX Runtime on the CPU (`--device cpu`), on the same MacBook Pro and with the
validation photos of the detector and cutout evaluations. The held-out test sets were not used, since no rule changes
here. The confidence intervals resample photographers, as in those evaluations.

Under the plan, the GPU fails if any metric is worse by more than 0.2 percentage points, or if it is significantly
worse, meaning that the 95% confidence interval of the difference excludes zero.

- **Repeated runs:** running `detect` and `identify` twice on the GPU, on 2,925 photos, gives output that is
  byte-for-byte the same.
- **Cutouts, 1,200 photos:** the same 84 of the 722 photos with birds fail on both devices
  (a difference of 0.0 percentage points, -0.6 to +0.6).
- **Detection, 2,925 photos:** both devices miss the same 11.3% of 2,647 birds. In 4 photos, the GPU reports 1 or 2 more
  birds. All of these have a confidence of 0.50 to 0.52, just above the threshold of 0.5.

### Original photos: failed

With one run on each device, four metrics **fail the criterion**:

| Metric | CPU | GPU | Difference, 95% CI |
|---|---|---|---|
| Photos without birds for which `cutout` produces a cutout | 11 of 406 | 12 of 406 | +0.2 (0.0 to +0.7) |
| F1, birds | 81.8 | 81.7 | -0.1 (-0.2 to -0.0) |
| F1, birds, with `--close-ups` | 81.8 | 81.5 | -0.3 (-0.5 to -0.1) |
| False positives per 100 photos, with `--close-ups` | 22.0 | 22.4 | +0.4 (+0.1 to +0.7) |

### Average over 8 modified versions: passed

The failure came from a few birds close to a threshold. One run on each device cannot show whether the GPU is really
worse, or whether such birds fall on either side of the threshold by chance. We therefore added a second test to the
[plan](PLAN.md#chance-or-bias). This was after the first results, but before collecting the data for it.

For this test, we made 8 versions of each photo in which every color value is randomly changed by -1, 0 or +1, which is
not visible. The metrics are averages over these versions:

| Metric | CPU | GPU | Difference, 95% CI | Range over the versions |
|---|---|---|---|---|
| Birds missed (%) | 11.30 | 11.30 | +0.01 (-0.02 to +0.03) | -0.04 to +0.11 |
| False positives per 100 photos | 22.06 | 21.98 | -0.08 (-0.17 to -0.02) | -0.46 to +0.05 |
| F1, birds | 81.71 | 81.74 | +0.03 (0.00 to +0.07) | -0.06 to +0.22 |
| Photos without birds that have a false positive (%) | 21.15 | 21.00 | -0.15 (-0.32 to -0.02) | -0.50 to 0.00 |
| Birds missed (%), with `--close-ups` | 11.40 | 11.40 | +0.01 (-0.02 to +0.05) | -0.04 to +0.11 |
| False positives per 100 photos, with `--close-ups` | 22.17 | 22.09 | -0.08 (-0.16 to 0.00) | -0.46 to +0.10 |
| F1, birds, with `--close-ups` | 81.64 | 81.66 | +0.03 (-0.02 to +0.07) | -0.07 to +0.22 |
| Photos without birds that have a false positive (%), with `--close-ups` | 21.15 | 21.00 | -0.15 (-0.32 to -0.02) | -0.50 to 0.00 |

The GPU meets the criterion for all of these. We do not conclude that it is better than the CPU, although some of the
differences are in its favor. They mostly come from a single version, and the random changes have a larger effect than
the choice of device: on the CPU alone, F1 varies between 81.6 and 81.8.

### Why the original photos gave a different result

With `--close-ups`, F1 is 0.3 points lower on the GPU for the original photos, which is more than in any of the 8
versions. The entire difference comes from 8 of the 2,925 photos. It is not caused by a difference between builds, since
a single build run on both devices reproduces it.

- In 7 of these photos, the result is unstable on both devices. In some of the versions the CPU gives the answer that
  the GPU gave for the original, and the other way around, about equally often. For example, the CPU reports no bird in
  the original of one photo without birds, but each device reports one in 6 of the 8 versions.
- In the last photo, the boxes agree to within 0.1 pixels. Their IoU with the label is almost exactly 0.5, which is the
  minimum for a detection to count as correct.

So a few birds are very close to a threshold, and in the original photos they happened to come out in favor of the CPU.

### Species names

We compared the names from `identify` on the same 2,925 photos, for the 3,707 birds that both devices find. The location
is known for 23 of the photos.

- 15 birds get a different name. In each case, one name is a broader group that contains the other, such as *Sterna* and
  Laridae, or just "bird". No bird gets two names that contradict each other.
- For half of the birds, the probability of the most likely species differs by less than 0.0003. For 227 birds it
  differs by more than 0.01, and for one by 0.41.

The large differences come from the crop and not from the GPU. The species model receives a square crop that is rounded
to whole pixels. The box from the GPU can be off by a few hundredths of a pixel, and this sometimes shifts the crop or
changes its size by one pixel. We checked this for the 17 birds in 10 of the photos with the largest differences:

| Comparison | Birds | Largest difference in the probability of the most likely species |
|---|---|---|
| GPU and CPU on the same crop | 17 | 0.004 |
| CPU on both crops, where they are not the same | 9 | 0.42 |

So if the species is uncertain, a shift of one pixel can change the probabilities noticeably. The same happens if you
crop a photo slightly differently.

## The detector's own engine on an M5

**Historic.** This engine was part of beaker 0.7. It only supported version 2 of the detector, so we removed it when version 3
replaced that model. All other results above and below that involve the detector are also from version 2, unless they say otherwise.

On Macs with an M5 or newer and macOS 26 or newer, the detector of beaker 0.7 ran in `beaker/src/engines/metal_detect` instead of
Core ML. This engine was written for this one model and for the GPU of the M5. We measured it on 27 December 2026 on the
same Mac, following a [separate plan](METAL-PLAN.md). "Before" is commit ccaeb7e of `eph/ultra`, which runs the detector
in Core ML, and "after" is the version with the new engine.

As above, the versions ran in random order. There were 25 rounds for `detect` on one photo, 11 to 15 for the other
commands on one photo, 5 to 9 for 24 and 192 photos, 7 for 600, and 3 for `cutout` on 192. The computer was in use at the
time, so we had to be less strict about other programs: we repeated a run if they used more than 25% of the GPU or
3 CPU cores (4 for `identify` on 1 and 192 photos). The default limits of `tools/bench.py` are 10% and 2 cores.

### Speed of the engine

Total time in seconds for a run:

| Command | Photos | Before | After | Ratio, 95% CI |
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

Large photos have 11 to 22 megapixels, and small ones have a median of 1.6. With large photos, most of the time is now
spent on reading them.

- **A single photo gains the most**, because the engine loads the model in 0.05 s, while Core ML takes longer.
- **`cutout` and `identify` now load their own model before the detector.** At first, `cutout` on one photo took 8%
  longer than before. Loading the detector in the new engine blocks everything else, so the slower model had to wait.
- **Measurement error:** the same program under a second name was within 2% of the first, for `detect`, `cull` and
  `identify` on one photo and for `identify` on 192.
- **The first run** takes 0.9 s, as before. During this run, macOS compiles the shaders, and beaker compares the output
  with that of ONNX Runtime.
- **Peak memory** is up to 80 MB higher. For the 600 small photos, it went up from 680 to 757 MB.
- **The engine meets the criteria in the plan**, which were at least 25% less time for 600 small photos and no slowdown
  for a single photo.
- **Beaker runs three photos on the GPU at once.** With two, it took 5% longer, and four were no faster.
- **We only tested an M5 Max with 40 GPU cores.** The gain may be different on an M5 with fewer cores. Older Macs never
  use the engine, and newer ones use it if its output passes the check.

### Accuracy of the engine

Compared with the CPU (`--device cpu`), the engine meets the criterion over the 8 modified versions of the 2,925 photos.
No confidence interval excludes zero, and no difference is above 0.07 points, where 0.2 are allowed:

| Metric | CPU | Engine | Difference, 95% CI |
|---|---|---|---|
| Birds missed (%) | 11.30 | 11.31 | +0.02 (-0.01 to +0.06) |
| False positives per 100 photos | 22.06 | 22.01 | -0.05 (-0.13 to +0.03) |
| F1, birds | 81.71 | 81.71 | 0.00 (-0.04 to +0.04) |
| Photos without birds that have a false positive (%) | 21.15 | 21.08 | -0.06 (-0.19 to +0.02) |
| Birds missed (%), with `--close-ups` | 11.30 | 11.30 | +0.01 (-0.03 to +0.04) |
| False positives per 100 photos, with `--close-ups` | 22.01 | 21.94 | -0.06 (-0.15 to +0.01) |
| F1, birds, with `--close-ups` | 81.79 | 81.81 | +0.02 (-0.02 to +0.06) |
| Photos without birds that have a false positive (%), with `--close-ups` | 21.15 | 21.08 | -0.06 (-0.19 to +0.02) |

We also ran the original photos once on each device, with and without close-ups. The same 11.3% of birds are missed, and
one more photo without birds has a false positive. There are 22.2 false positives per 100 photos on the GPU and 22.0 on
the CPU, and F1 is 81.7 compared to 81.8 (-0.2 to 0.0). As with Core ML, this is due to chance, since the differences
disappear over the 8 versions.

### Reliability of the engine

- **Repeated runs:** we ran `detect` on the 2,925 photos four times, two of them at the same time and one with
  `--threads 1`. The output is byte-for-byte the same. So is the output of 18 programs that start at the same time on a
  Mac that has never run the engine.
- **Same as the original experiment:** we first developed the engine as an experiment with a host program in C++. All 106
  passes and their 561 memory ranges are identical in beaker. So are the results for 238 photos, bit for bit, even with 8
  threads running predictions at once.
- **Fallback:** we tried shaders that don't compile, a different order of the registers, and boxes that are 10% too
  large. In each case, beaker prints one warning and returns exactly the results of Core ML. Later runs don't print a
  warning.
- **Long runs:** over 10,000 predictions from 8 threads, memory stays at 214 MB, with 8 open files.
- **Other devices:** with `--device cpu` and `--device coreml`, the output of all eight commands that process photos is
  byte-for-byte the same as before.
- **Removal:** the engine can be removed by following the instructions in its directory. This changes three lines
  elsewhere, and all remaining tests pass.

### Pose and habitat

Version 2.1.0 of the detector also predicts the pose of each bird and the habitat. The engine computes them in three
additional passes, and there is a new Core ML plan. We compared both with the old version and with the CPU:

- **Everything else is unchanged.** On 238 photos, the boxes, logits and directions of the engine are byte-for-byte the
  same as with version 2.0.0. The same is true for Core ML, so the results above still apply.
- **The time is unchanged, too.** Compared to the engine for version 2.0.0, the ratio is 1.00 (0.99 to 1.03) for
  one large photo and 1.01 (0.94 to 1.05) for 600 photos.
- **The probabilities are close to those of the CPU.** The table shows the largest difference in any class, for the 512
  birds with a confidence above 0.25 in the 238 photos, and for the habitat of each photo. The pose differs by 0.025 for
  one bird at the lower edge of its photo. There is almost no space below it, so a tiny change of the box matters.

  | Difference from the CPU | Median | 99th percentile | Maximum |
  |---|---|---|---|
  | Pose, engine | 0.0001 | 0.005 | 0.025 |
  | Pose, Core ML | 0.0002 | 0.004 | 0.007 |
  | Habitat, engine | 0.0002 | 0.002 | 0.003 |
  | Habitat, Core ML | 0.0004 | 0.002 | 0.004 |

- **The reported labels are the same.** On 975 photos, beaker reports 997 poses and 494 habitats on the CPU. None of them
  is different on the GPU, neither with the engine nor with Core ML.
- **The output is reproducible.** Four runs of `detect` on 975 photos gave byte-for-byte the same output, two of them at
  the same time and one with `--threads 1`.
- **Wrong poses are detected.** We built a version with the patches in the wrong order, which only affects the pose.
  Beaker printed one warning and used Core ML.

## The small cutout model

On 29 December 2026, we compared the [cutout model for birds](../../models/cutout/training/README.md) on the GPU, through Core ML,
with the same model in ONNX Runtime on the CPU. Both versions are builds of commit 2635cfb of `eph/ultra-window`, one of
them with a plan for this model, and both find the birds with the engine for the M5. The other tables of this report are
about BiRefNet_lite, which `cutout` used before.

Total time in seconds for a run on the large photos, as the median of 9 rounds:

| Command | Photos | CPU | GPU | Ratio, 95% CI | CPU time per photo, CPU | CPU time per photo, GPU |
|---|---|---|---|---|---|---|
| `cutout` | 1 | 0.192 | 0.167 | 0.88 (0.85 to 0.91) | 0.46 | 0.38 |
| `cutout` | 24 | 1.04 | 0.53 | 0.51 (0.48 to 0.53) | 0.38 | 0.22 |
| `cutout` | 192 | 9.25 | 4.43 | 0.48 (0.35 to 0.56) | 0.50 | 0.28 |

- **Method:** macOS was analyzing the photo library at the time, so we repeated a run if other programs used more than 25%
  of the GPU or 3 CPU cores. The CPU version under a second name had a ratio of 1.00 for each number of photos.
- **A single prediction** takes 13 ms on the GPU and 16 ms on the CPU, called from Python on 40 birds. The difference is
  larger in a run on many photos, probably because the CPU then only has to read, resize and write the photos.
- **The first run** on one photo takes 0.59 s instead of 0.40 s, because Core ML has to prepare the model.
- **The cutouts are practically the same.** On the 3,915 validation photos, both versions cut out the same birds, and the
  same 272 of 2,450 photos with birds have a serious error. Of all pixels, 0.003% are on the other side of an opacity of
  one half. The largest difference in opacity is 65 of 255, and the median of the largest difference per photo is 5.
- **The output is reproducible.** Two runs on these photos gave the same masks, byte for byte.

## The small detector

Version 3 of the detector is a D-FINE-S with an input of 640 x 640 pixels. On 29 December 2026, we converted the released
file (MD5 66be2e328a101abbcda009b87d947df4) to Core ML, which runs all operations on the GPU, and compared commit 40c52f8
with commit 47c2a64, which has version 2. Both have the small species model and the small cutout model.

Median of the total time in seconds on the large photos, from 11 rounds for 1 and 24 photos and 5 for 192. The ratio is
version 3 to version 2, both with Core ML:

| Command | Photos | Version 2, Core ML | Version 3, Core ML | Ratio, 95% CI | Version 2, own engine | Version 3, CPU |
|---|---|---|---|---|---|---|
| `detect` | 1 | 0.226 | 0.202 | 0.88 (0.86 to 0.92) | 0.096 | 0.190 |
| `detect` | 24 | 0.402 | 0.337 | 0.85 (0.80 to 0.88) | 0.205 | 1.14 |
| `detect` | 192 | 2.07 | 1.63 | 0.74 (0.67 to 0.89) | 1.21 | 10.2 |
| `cull` | 1 | 0.225 | 0.198 | 0.90 (0.87 to 0.92) | 0.096 | 0.189 |
| `cull` | 24 | 0.399 | 0.336 | 0.85 (0.84 to 0.86) | 0.206 | 1.13 |
| `cull` | 192 | 2.50 | 2.09 | 0.83 (0.80 to 0.85) | 1.42 | 13.0 |
| `identify` | 1 | 0.235 | 0.207 | 0.89 (0.88 to 0.91) | 0.142 | 0.275 |
| `identify` | 24 | 0.446 | 0.401 | 0.90 (0.88 to 0.91) | 0.321 | 1.81 |
| `identify` | 192 | 3.29 | 2.89 | 0.96 (0.73 to 1.30) | 2.88 | 16.2 |
| `cutout` | 1 | 0.269 | 0.244 | 0.90 (0.89 to 0.91) | 0.168 | 0.272 |
| `cutout` | 24 | 0.636 | 0.601 | 0.95 (0.93 to 0.97) | 0.559 | 2.07 |
| `cutout` | 192 | 7.30 | 5.48 | 0.90 (0.75 to 0.91) | 6.31 | 22.8 |

- **On an M5 with macOS 26, `detect` is slower than in beaker 0.7**, which had its own engine for version 2: it takes 2.1
  times as long for 1 photo and 1.6 times as long for 24.
- **For a single photo, the CPU is as fast as the GPU.** Opening the model in Core ML takes longer than a prediction.
- **A single prediction** takes 4.6 ms instead of 7.5 ms, as the median of 11 rounds.
- **The first run** on one photo takes 0.63 s instead of 0.83 s, as the median of 5 rounds.
- **Measurement error:** version 2 under a second name had ratios of 1.00 to 1.02 for 1 and 24 photos, but 0.96 to 1.17
  for 192. Other programs were using the computer, so we repeated runs as for the cutout model.

### Accuracy of the small detector

We compared Core ML with ONNX Runtime on the CPU, on 7,090 development photos with 8,941 birds on each device. Box differences
are in pixels of the input:

| Birds | Pairs | Only on one device | Box, median | Box, 99% | Score, 99% | Angle, 99% | Other pose |
|---|---|---|---|---|---|---|---|
| All | 8,938 | 6 | 0.009 | 0.43 | 0.008 | 0.67° | 11 |
| In photos with 5 birds or more | 2,967 | 3 | 0.006 | 0.15 | 0.008 | 0.72° | 2 |
| In photos with 10 birds or more | 1,886 | 2 | 0.005 | 0.14 | 0.010 | 0.70° | 2 |
| Narrower than 5% of the photo | 1,967 | not counted | 0.004 | 0.06 | 0.009 | 0.58° | 2 |

- **The two devices agree better than with version 2.** On the 4,165 of these photos that we also gave to version 2, 16 birds
  were only found on one device, and now 3.
- **What differs is close to a threshold.** The 6 birds have scores of 0.501 to 0.508, with a threshold of 0.5, and the 11
  poses have scores of 0.502 to 0.506, with a threshold of 0.502. The habitat differs in 4 photos.
- **Parts of the birds:** the CPU finds 7,033 heads, 4,864 eyes and 3,949 beaks, and Core ML 7,036, 4,861 and 3,947.
- **One box differs by 130 pixels.** The model has two boxes for that bird, with scores of 0.63 and 0.55 on our own resized
  copy of the photo, and beaker reports another one of them on each device. The next largest difference is 6 pixels.
- **The output is reproducible.** Two runs on these photos gave the same output, byte for byte.

### Precision of the small detector

We chose the precision with a preview of this model, which had an input of 672 x 672 pixels (MD5
61345b128df7d422c80fa78f9ea4efd7). With 16 bits everywhere, some boxes moved more than with version 2. We compared Core
ML with ONNX Runtime on the CPU, on 400 development photos with 1,911 detections above a score of 0.3 (birds, heads, eyes
and beaks), and with the 32-bit file. The box differences are in pixels of the input:

| Operations with 32 bits | Time of a prediction | Box, median | Box, 95% | Box, 99% |
|---|---|---|---|---|
| Coordinates only | 4.8 ms | 0.021 | 0.24 | 0.76 |
| Decoder and attention | 5.0 ms | 0.020 | 0.22 | 0.78 |
| Also the first layers, up to 1/4 of the resolution | 5.2 ms | 0.008 | 0.10 | 0.32 |
| Also the rest of the backbone | 5.8 ms | 0.005 | 0.05 | 0.15 |
| All | 7.8 ms | 0.00004 | 0.0002 | 0.0004 |

- **We chose the third version.** Most of the difference comes from the first layers, whose rounding errors affect all
  others. More precision has little use, because storing the weights in 8 bits or fewer moves the boxes much more: by
  0.4 pixels (median) and 24 pixels (99%) between the 32-bit file and the preview.
- **The attention needs 32 bits for another reason.** Its scores were up to 20,000 in the encoder on other photos, and
  16-bit floats are 16 apart there. In the last layer of the decoder they came close to 65,504, the largest 16-bit float.
  That was due to the bias of the keys, which adds the same number to all scores of a row and therefore has no effect after
  the softmax. The export now removes it.
- **In the released file, no value comes near the limit.** On 203 development photos, among them those with the most birds,
  the largest value in an operation with 16 bits is 914. The scores of the attention reach 15,795 and a division in the
  decoder reaches 100,000, but both have 32 bits.

## The small species model

On 29 December 2026, we compared version 2.0.0 of the species model on the GPU, through Core ML, with version 1.0.0. It has
8 blocks instead of 12, and an input of 280 x 280 pixels instead of 336 x 336. Both versions find the birds with the engine
for the M5. Total time in seconds for `identify` on the large photos, as the median of 11 rounds, and of 5 for the first run:

| Photos | Version 1 | Version 2 | Ratio, 95% CI |
|---|---|---|---|
| 1 | 0.157 | 0.144 | 0.91 (0.87 to 0.97) |
| 24 | 0.419 | 0.344 | 0.84 (0.76 to 0.88) |
| 1, first run | 0.950 | 0.782 | 0.82 (0.80 to 0.88) |

- **Measurement error:** version 1 under a second name had a ratio of 1.02 (0.99 to 1.14) for 1 photo and 0.97 (0.89 to
  1.10) for 24. Other programs were using the computer, so we repeated runs as for the cutout model.
- **A single prediction** takes 1.4 ms instead of 2.3 ms.
- **The names are the same as on the CPU.** We compared both devices on the 504 birds in 400 development photos, with the
  same boxes. The most likely species and the reported name were the same for all of them, and the probabilities differed by
  at most 0.005.

## The smaller files of 31 December 2026

The detector, species and cutout models have [new files](../../models/smaller-files/README.md), and so new plans for Core ML. We compared beaker with the
new files (commit 96577a62) with version 0.8.0, on the Mac with the M5 Max. Total time in seconds and peak memory, as the median of 13 to 15 rounds, and of 7
for the first run:

| Command | Photos | 0.8.0 | New files | Ratio, 95% CI | Memory, 0.8.0 | Memory, new files |
|---|---|---|---|---|---|---|
| `detect` | 1 | 0.212 | 0.209 | 0.99 (0.97 to 1.01) | 190 MB | 191 MB |
| `detect` | 24 | 0.344 | 0.342 | 1.00 (0.99 to 1.02) | 752 MB | 749 MB |
| `cull` | 1 | 0.210 | 0.208 | 0.99 (0.98 to 1.01) | 190 MB | 191 MB |
| `cull` | 24 | 0.345 | 0.343 | 1.00 (0.98 to 1.00) | 752 MB | 749 MB |
| `identify` | 1 | 0.210 | 0.215 | 1.02 (0.98 to 1.05) | 280 MB | 281 MB |
| `identify` | 24 | 0.417 | 0.409 | 0.99 (0.97 to 1.02) | 1139 MB | 1142 MB |
| `identify` | 1, with 35 birds | 0.310 | 0.318 | 1.03 (1.02 to 1.06) | 287 MB | 288 MB |
| `cutout` | 1 | 0.251 | 0.257 | 1.05 (1.01 to 1.06) | 321 MB | 324 MB |
| `cutout` | 24 | 0.642 | 0.640 | 1.00 (0.99 to 1.02) | 1591 MB | 1635 MB |
| `cutout` | 1, with 35 birds | 0.645 | 0.625 | 0.98 (0.97 to 1.00) | 304 MB | 302 MB |
| `quality` (CPU only) | 1 | 0.058 | 0.060 | 1.04 (1.03 to 1.07) | 115 MB | 125 MB |
| `quality` (CPU only) | 24 | 0.252 | 0.253 | 1.00 (1.00 to 1.02) | 739 MB | 747 MB |
| `detect` | 1, first run | 0.647 | 0.647 | 0.99 (0.97 to 1.04) | 467 MB | 502 MB |
| `identify` | 1, first run | 1.082 | 1.068 | 0.99 (0.96 to 1.00) | 601 MB | 619 MB |
| `cutout` | 1, first run | 0.905 | 0.929 | 1.03 (1.00 to 1.03) | 658 MB | 680 MB |

- **The new files are about as fast as the old ones.** After the first run, a single photo takes up to 8 ms longer, and 24 photos take the same time.
- **The Mac ran on battery**, at 72 to 58% charge. The versions took turns, so this affects both, but the times in seconds may be different when it is plugged in.
- **Measurement error:** version 0.8.0 under a second name had ratios of 0.98 to 1.05 for one photo, and 0.99 to 1.01 for 24.
- **Two versions of the cutout model slow each other down.** If another program has used the other version since the last run, Core ML takes 0.25 seconds to open
  the model instead of 0.02. Programs with the same version don't affect each other. `tools/bench.py` now does a run right before each measured one, and the
  results for `identify` and `cutout` include this. We measured the other commands without it.

We also compared Core ML on the GPU with ONNX Runtime on the CPU, both with the new files. `identify` ran on 7,090 development photos and found about 9,000
birds:

- **The boxes differ by 0.008 pixels** in the median, and by 0.26 pixels at the 99th percentile. 8 birds were only found on one of the devices.
- **21 birds have a different reported name.** One of the two names is always a more general group that contains the other. For 14 birds the pose differs, and
  for 7 the habitat.
- **The cutouts are nearly the same.** In 833 photos, 0.004% of the pixels are on the other side of an opacity of one half.

## CPU and memory arena on the same Mac

We measured `--device cpu` on 27 December 2026, on 24 large photos in 4 rounds, with the memory arena of ONNX Runtime
turned on and off ([explanation](LINUX.md#the-memory-arena-of-onnx-runtime)). The table shows the total time in seconds
and the peak memory:

| Command | GPU | CPU, arena on | CPU, arena off | Memory, arena on | Memory, arena off |
|---|---|---|---|---|---|
| `detect` | 0.21 | 2.08 | 2.04 | 1.47 GB | 1.40 GB |
| `cull` | 0.21 | 2.08 | 2.09 | 1.47 GB | 1.39 GB |
| `identify` | 0.36 | 3.58 | 3.52 | 1.94 GB | 1.72 GB |
| `cutout` | 2.56 | 25.8 | 25.9 | 9.3 GB | 8.9 GB |

- **The arena doesn't change the time on this Mac**, and uses 4 to 13% more memory. On Linux, it made `cutout` 18%
  faster with the model that these tables are about. Beaker no longer uses the arena.
- **The CPU takes about 10 times as long as the GPU.** `cutout` took longer here on both devices than in the tables
  above, probably because the runs on the CPU heat up the computer.

## Limitations

- **We only measured one Mac**, a high-end laptop, and only photos of 11 to 22 megapixels for the main results.
  [LINUX.md](LINUX.md) has some measurements without a GPU.
- **We added the test with 8 modified versions after the first test had failed.** We did not change the criterion, but we
  now apply it to the average over the modified versions instead of the original photos, on which Core ML still fails.
- **We did not repeat the cutouts with modified photos.** The one additional photo that failed there also comes from the
  detector.
- **The CPU did not process all modified photos**, because that would have taken hours. It only processed the 281 photos
  whose result was unstable on the GPU. For the others, we assumed that the CPU gives the same result as the GPU. We
  checked this on 150 of them in 2 versions, and on all of them for the original photos, and found no difference in the
  metrics.
- **Close-ups were less stable than they are now.** At the time, any box from a close-up that overlapped the bird could
  replace the original box, on both devices. The two must now have an IoU above 0.5.
- The times for `quality` are from a later build. The first measurements had shown that beaker initialized the GPU,
  which takes 25 ms, even if the model did not use it, and we fixed that.
- We counted CPU cycles, but did not measure power consumption.

## Reproducing the results

```sh
# Time one or more builds on your own photos. Add --first to measure the first run
tools/bench.py --photos FOLDER AFTER=target/release/beaker BEFORE=/path/to/other/beaker
tools/bench.py --photos FOLDER GPU=target/release/beaker "CPU=target/release/beaker --device cpu"

# Compare the accuracy on both devices over 8 modified versions of each photo.
# DIR is the output directory of models/detector/evaluation/fetch.py. Use a new FOLDER for each build of beaker.
# This tests Core ML. On an M5, add --device auto to test the detector's own engine
uv run evaluation/speed/chance.py --data DIR --program BEAKER --work FOLDER
```

By default, `tools/bench.py` measures runs on 1 and 24 photos. Use `--counts 1 24 192` for the numbers of photos in this
report.
