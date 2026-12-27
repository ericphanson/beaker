# Speed evaluation on a Mac

This report measures how much faster beaker is when its models run on the GPU of a Mac, and whether the GPU gives the
same results as the CPU. The [plan](PLAN.md) was written before the final measurements, which are from 27 December 2026.

## Summary

Total time in seconds for a run on photos of 11 to 22 megapixels, from start to exit. "Before", every model runs on the
CPU and beaker processes one photo at a time. "After", the models run on the GPU through Core ML, and beaker processes
up to 8 photos in parallel.

| Command | 1 photo: before | after | 24 photos: before | after | 192 photos: before | after |
|---|---|---|---|---|---|---|
| `detect` | 0.25 | 0.22 | 1.97 | 0.39 | 20.0 | 2.0 |
| `cull` | 0.25 | 0.22 | 1.99 | 0.39 | 19.3 | 1.9 |
| `identify` | 0.37 | 0.23 | 3.44 | 0.46 | 33.4 | 4.2 |
| `cutout` | 1.02 | 0.38 | 21.6 | 1.5 | not measured | 19.7 |
| `quality` (CPU only) | 0.062 | 0.066 | 0.43 | 0.37 | | |

- **For 24 photos, beaker is 5 to 14 times faster**, depending on the command. For a single photo, the difference is
  much smaller, and `quality` does not use the GPU at all.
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
- **Photos:** the 24 largest validation photos of the [detector evaluation](../detector/RESULTS.md#data-and-labels). The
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
- `cutout` slows down in long runs, from 63 ms per photo with 24 photos to 102 ms with 192, because the GPU reduces its
  clock speed as it warms up. We did not measure the old version on 192 photos, since each run would have taken several
  minutes.
- `detect` gains more on 192 photos than on 24. The old version took a quarter longer per photo in the long run,
  probably because the CPU warms up as well. The new one took a third less, because the startup time is spread over more
  photos.

CPU time and memory also went down. For the runs on 24 photos:

| Command | CPU time per photo: before | after | Peak memory: before | after |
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

Every photo has to be resized for the models. The library that does this splits up even a small photo among all threads,
and these then keep looking for more work, which wastes CPU time. Beaker now uses a single thread for photos under
8 megapixels. The output is byte-for-byte the same. Medians per photo for `detect` on the GPU:

| Photos | Time: all threads | one thread | CPU cycles: all threads | one thread |
|---|---|---|---|---|
| 600 small ones | 0.0065 s | 0.0066 s | 0.094 billion | 0.059 billion |
| 24 of 2 megapixels | 0.014 s | 0.014 s | 0.106 billion | 0.079 billion |
| 24 of 6 megapixels | 0.015 s | 0.015 s | 0.170 billion | 0.121 billion |
| 24 of 12 megapixels | 0.016 s | 0.016 s | 0.258 billion | 0.179 billion |

When we alternated between the two versions, the one with this change was 1.4% faster on 150 small photos (0.9 to 2.1%)
and 3.6% faster on 600 (3.0 to 4.1%).

Larger photos would also need a third fewer CPU cycles. However, a single large photo would then take longer with
`--device cpu`: 3.7 ms of 267 for 12 megapixels, 4.9 ms of 294 for 20, and 10.6 ms of 311 for 45. For 6 megapixels, it
is 2.4 ms of 263. There is no such difference on the GPU, because the model is still loading in the meantime.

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
| False birds per 100 photos, with `--close-ups` | 22.0 | 22.4 | +0.4 (+0.1 to +0.7) |

### Average over 8 modified versions: passed

The failure came from a few birds close to a threshold. One run on each device cannot show whether the GPU is really
worse, or whether such birds fall on either side of the threshold by chance. We therefore added a second test to the
[plan](PLAN.md#chance-or-bias). This was after the first results, but before collecting the data for it.

For this test, we made 8 versions of each photo in which every color value is randomly changed by -1, 0 or +1, which is
not visible. The metrics are averages over these versions:

| Metric | CPU | GPU | Difference, 95% CI | Range over the versions |
|---|---|---|---|---|
| Birds missed, % | 11.30 | 11.30 | +0.01 (-0.02 to +0.03) | -0.04 to +0.11 |
| False birds per 100 photos | 22.06 | 21.98 | -0.08 (-0.17 to -0.02) | -0.46 to +0.05 |
| F1, birds | 81.71 | 81.74 | +0.03 (0.00 to +0.07) | -0.06 to +0.22 |
| Photos without birds that get a false bird, % | 21.15 | 21.00 | -0.15 (-0.32 to -0.02) | -0.50 to 0.00 |
| Birds missed, %, with `--close-ups` | 11.40 | 11.40 | +0.01 (-0.02 to +0.05) | -0.04 to +0.11 |
| False birds per 100 photos, with `--close-ups` | 22.17 | 22.09 | -0.08 (-0.16 to 0.00) | -0.46 to +0.10 |
| F1, birds, with `--close-ups` | 81.64 | 81.66 | +0.03 (-0.02 to +0.07) | -0.07 to +0.22 |
| Photos without birds that get a false bird, %, with `--close-ups` | 21.15 | 21.00 | -0.15 (-0.32 to -0.02) | -0.50 to 0.00 |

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

| | Birds | Largest difference in the probability of the most likely species |
|---|---|---|
| GPU and CPU on the same crop | 17 | 0.004 |
| CPU on both crops, where they are not the same | 9 | 0.42 |

So for some birds that it is not sure about, the species model is sensitive to a shift of one pixel. The same happens if
you crop a photo slightly differently.

## Limitations

- **We only measured one computer**, a high-end laptop, and only photos of 11 to 22 megapixels for the main results.
- **The test over 8 versions was added after the first one had failed.** The criterion did not change, but the original
  photos no longer count in it.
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
# DIR is the output directory of evaluation/detector/fetch.py
uv run evaluation/speed/chance.py --data DIR --program BEAKER --work FOLDER
```

By default, `tools/bench.py` measures runs on 1 and 24 photos. Use `--counts 1 24 192` for the numbers of photos in this
report.
