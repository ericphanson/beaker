# Smaller models for 0.8: plan

The cutout model shrank from 46 to 2.6 MB. Can the others shrink as well? This plan covers the species model, the quality model, and how the weights of all models are
stored. The smaller detector has a plan of its own. Written on 29 December 2026, before anything was trained. The [protocol](../../evaluation/README.md) applies.

| Model | Now | Decision | Goal |
|---|---|---|---|
| Species | 29.7 MB, 428 ms per bird, 352 MB of memory | store the weights more coarsely, and **train** a smaller network | 15 MB to download without training; about 8 MB, 80 ms and 200 MB with it |
| Quality | 11.8 MB, 55 ms, 192 MB of memory | **train** a small network that copies its scores | 1.3 MB, 9 ms, 29 MB |
| Detector | 31.4 MB | store the weights more coarsely, unless a smaller detector replaces it | 20 MB to download |
| Cutout | 2.6 MB | leave | |

Times are for ONNX Runtime Web 1.31.1 with two threads, as in Safari, on an EPYC 9655P in Node.js. WebGPU was measured in Chromium on an RTX 4070 Ti.

## Coarser weights, without training

The files store each weight in 8 bits. GitHub Pages compresses ONNX files with gzip (checked on another site), so browsers download only 28.4 MB for the detector, 26.6 MB
for the species model and 7.8 MB for the quality model. If we round the weights to fewer different values, but still store each one in a byte, **the format stays the same,
and gzip makes the download smaller**. Each tensor has its own step size, which is finer where rounding changes the answers most. For the species model, correcting for the
rounding errors (GPTQ, with 768 photos and without training) allows coarser steps.

| Species model, right answers | Download | natural | with location | balanced | with location |
|---|---|---|---|---|---|
| Now | 26.6 MB | 87.40% | 93.51% | 87.30% | 93.02% |
| Coarser | 16.5 MB | −0.27 [−0.46, −0.08] | −0.06 [−0.19, +0.06] | −0.24 [−0.44, −0.04] | −0.17 [−0.35, −0.02] |
| **Coarser and corrected** | **14.9 MB** | −0.44 [−0.67, −0.20] | −0.29 [−0.45, −0.14] | −0.36 [−0.59, −0.14] | −0.21 [−0.38, −0.03] |

These are 19,375 natural and 15,000 balanced validation photos, with 95% intervals over observers. The step sizes were chosen on some of them. "Sure" answers are wrong
about as often as before (2.04% instead of 1.97%, with location 1.77% as before). On 1,675 photos of species with fewer than 100 observations, the last row loses 0.2 ± 0.8
points, and 1.0 ± 0.7 with location.

| Detector, `beaker detect` on all 2,925 `dev` photos | Download | Birds missed | Photos without birds that get one | Right head | Right eye |
|---|---|---|---|---|---|
| Now | 28.4 MB | 11.3% | 20.8% | 92.8% | 91.8% |
| **Coarser** | **20.1 MB** | +0.2 [−0.2, +0.5] | −0.2 [−1.7, +1.5] | −0.4 [−1.0, +0.0] | +0.1 [−0.5, +0.8] |

- **The coarser detector** also reports 1.4 fewer false birds per 100 photos, but misses 1.0 point more beaks [+0.2, +1.9]. We chose it on these photos.
- **All models together** are a download of 65 MB in a browser now, and 44 MB without training (20.1 + 14.9 + 6.4 for quality + 2.2 for cutouts).
- **Speed, memory and the time to open a file don't change** in WebAssembly (measured with a coarser detector). Native ONNX Runtime runs the files. We tried neither the
  species model in WebAssembly nor any of them with WebGPU, but the graphs are the same.
- **Fewer bits per weight** (three weights in 16 bits, as `tools/shrink.py --most` at commit da7e411 can do) are not better. The detector's file is as small to download (20.3 MB), but
  WebAssembly memory grows from 440 to 678 MB, and from 352 to 669 MB for the species model, because it doesn't shrink after the weights are unpacked. With 4 bits, the
  species model loses 3 to 4 points. The engines for Macs can't read either format.
- **What has to change:** nothing in the browser. GitHub releases aren't compressed, so to save anything, the command would have to download a `.gz` file and unpack it,
  which is a small change in `models.rs`. On a Mac, the tensors are where they were, in the same format. But the Core ML plans contain a checksum of the weights, and the
  Metal engine only accepts files that it knows, so both need an update and a comparison on a Mac.

**Test:** the species file is compared with the present one on the test photos [below](#test), and passes if it loses at most 1 point, including the interval. The detector
file runs in the same opening of `test2` as the smaller detector. It passes if it misses at most 1 point more birds, heads and eyes (no interval above 2), and has no more
false birds.

## Quality model

**Result:** the small model passed all criteria ([results](../quality/evaluation/RESULTS.md)). It uses HGNetV2 b0 instead of MobileNetV4 small.

**Only the number itself needs it:** `beaker quality`, one line and one sort order in the GUI. `cull`, collages and series use the sharpness of the head instead. Adding the
score doesn't measurably improve the choice of the best shot. In 389 `dev` series of `evaluation/series/` for which the judges agree on it, sharpness ranks this shot first in 52%, the
score in 58%, and both combined in 53 to 56%, depending on the weight (largest gain: +3.1 points [−2.3, +8.5]). Some of these series were selected because two measures of
sharpness disagree.

But the score is on by default in browsers, so every visitor downloads the model. A small copy costs less than a dollar and keeps the feature. If it fails, we recommend
switching the score off by default. Coarser weights only save 1.4 MB here, at a rank correlation of 0.983 (655 photos).

| Network, weights in 8 bits | File | wasm, 1 / 2 / 4 threads | Memory | WebGPU |
|---|---|---|---|---|
| Present (ResNet-18) | 11.8 MB | 97 / 55 / 44 ms | 192 MB | 6 ms |
| **MobileNetV4 small** | 1.3 MB | 13 / 9 / 7 ms | 29 MB | 5 ms |
| HGNetV2 b0 | 1.9 MB | 20 / 12 / 10 ms | 35 MB | 5 ms |

- **Training:** 3 million samples at 224 pixels from 142,000 whole photos of the detector's training data, scored by the present model. Half of them are made worse at
  random (blur, noise, JPEG, exposure, crops), because good photos have similar scores (standard deviation 3.5).
- **Test:** (Q1) On the `dev` photos of `models/detector/evaluation/`, the rank correlation with the present score is at least 0.97, and the mean difference at most 1 point. (Q2) Within
  series, two shots that differ by 1 point or more are in the same order in at least 90% of the pairs. (Q3) On the photos of SPAQ that `evaluation/sharpness/` doesn't use (about
  10,800 with ratings by people, new to beaker), the rank correlation with people is at most 0.01 lower, with no interval below −0.02. (Q4) The file has at most 3 MB, and
  is at least 3 times as fast. Choices use the training photos of other photographers, so each test runs once.
- **Cost:** $0.50, at most $1.00. If Q1 fails, HGNetV2 b0 gets one attempt. Layers on the detector's features would need a new training for each new detector.

### Corrections before the training

We checked this part of the plan on 29 December 2026, before the training and before anyone compared the new network with the present one:

- **Training photos.** The 142,000 photos included some by photographers of the evaluation sets, and photos from COCO and CUB-200-2011, which don't
  name their photographers. The new list leaves them out. It has 80,126 photos from Open Images that the detector wasn't trained on, and 61,874 from
  the detector's training set (iNaturalist and Open Images). As before, the total is 142,000.
- **Validation photos.** iNaturalist 2017 and the older photos from Open Images aren't split by photographer. We use the 1,648 photos of the small
  detector's second validation set instead, whose photographers have no other photo in the list.
- **HGNetV2 b0** can only replace MobileNetV4 because of the validation photos. If we tried it after a failed test, the test would run twice.
- **The present score** is what `beaker quality` prints with the released model, and the test runs the same program with the new file. "Mean
  difference" means the mean absolute difference.
- **Intervals.** Q1 and Q2 had none. In addition to the criteria above, the 95% interval over photographers must stay above 0.96 for the rank
  correlation, below 1.1 points for the mean difference, and above 87% for the order of the pairs. For SPAQ, which names no photographers, we resample
  groups of ten photos with consecutive numbers.
- **Speed** was measured with untrained weights. Q4 uses the trained file: at least 3 times as fast as the present web file in WebAssembly with one and
  two threads, and as the present file in ONNX Runtime with one and four threads. WebAssembly memory must be at most half.
- **On the validation photos** we compute the same measures: rank correlation and mean difference; the order of two crops of the same photo that differ
  by 1 point or more; and the rank correlation with people on the validation photos of `evaluation/sharpness/` from BID and SPAQ. If the best of two training runs
  has a rank correlation below 0.965, we stop without the test.

**Second training run,** decided on the validation photos and before the test:

- **What the first run showed.** With 3 million samples, MobileNetV4 small reached a rank correlation of 0.967 and a mean difference of 0.64 points on the
  validation photos, and was still improving. The present model itself doesn't do better if the photo is mirrored: the rank correlation of the two scores
  is 0.910, and they differ by 1.1 points on average. So a part of what Q1 asks for is copying arbitrary details of the present model.
- **Agreement with people** (Q3) can be measured on more validation photos than planned: 10,073 from KonIQ-10k and 1,169 from LIVE in the Wild, which
  have ratings by people. The first run changed the rank correlation with people by −0.002 [−0.006, +0.002] and −0.020 [−0.031, −0.007].
- **HGNetV2 b0 instead of MobileNetV4 small.** In short runs of 512,000 samples, both copied the scores equally well (0.960 and 0.959), but HGNetV2 b0 agreed
  better with people: +0.014 [+0.009, +0.018] and +0.003 [−0.010, +0.017], compared to +0.004 [−0.000, +0.010] and −0.013 [−0.026, +0.000].
- **Three times as many samples** (9 million).
- **Photos with permissive licenses.** This has nothing to do with validation. The present model has an MIT license, but 56,167 of the training photos were from
  iNaturalist collections that include photos for non-commercial use, and a model trained on them would have to carry this restriction. The new list only
  has photos under CC BY or CC0: 103,941 from Open Images and 17,513 from iNaturalist, again without the photographers in `evaluation/`.

The criteria stay as they are.

**Leaks,** found before the test: our list of excluded photographers didn't cover all of the validation set of `evaluation/series/`. 43 of its photographers also have photos
in Open Images that we train on, and 6 photos are the same. Q2 leaves out all their series, 73 of 893, along with 4 photos of Q1 for the same reason
([list](../quality/evaluation/left-out.csv)). We compared the names and photo numbers on Flickr and Wikimedia Commons, and small gray versions of all test photos,
including those of SPAQ, with the training photos.

**The file to test** is `quality-model-v2.onnx`, 1.98 MB, MD5 `b32cb822362984afa60a2b42c072dc73`. On the validation photos:

| Measure | Result |
|---|---|
| Rank correlation with the present score, 1,648 photos | 0.976 |
| Mean difference | 0.56 points |
| Same order of two crops that differ by 1 point or more, 764 pairs | 94.6% |
| Rank correlation with people, KonIQ-10k (present model: 0.527) | +0.001 [−0.003, +0.004] |
| LIVE in the Wild (present: 0.590) | −0.006 [−0.017, +0.003] |
| BID and SPAQ, only 158 and 82 photos of `evaluation/sharpness/` (present: 0.498 and 0.705) | −0.023 [−0.058, +0.010] and −0.011 [−0.050, +0.025] |
| WebAssembly with one and two threads | 35 and 25 ms instead of 165 and 97 ms |
| ONNX Runtime with one and four threads | 10 and 10 ms instead of 65 and 64 ms |
| WebAssembly memory | 35 MB instead of 231 MB |

The speed was measured on an AMD EPYC 7702. Q4 is met, and the other questions have a fair chance, so we run the test.

## Species model

**Why train, if coarser weights halve the download already?** They change neither the time nor the memory. Networks with convolutions are 3 to 8 times as fast with one
thread as the present vision transformer, and the smaller ones need about 60% of the memory:

| Network, input | File¹ | wasm, 1 / 2 / 4 threads | Memory | Native, 4 | WebGPU |
|---|---|---|---|---|---|
| Present: DINOv2 ViT-S/14, 336 | 29.7 MB | 842 / 427 / 247 ms | 352 MB | 75 ms | 13 ms |
| **8 of its 12 blocks, 280** | 20 MB | 365 / 187 / 147 ms | 276 MB | 31 ms | 8 ms |
| **TinyViT 11M, 224** | 17 MB | 148 / 77 / 61 ms | 213 MB | 13 ms | 11 ms |
| **MobileNetV4 medium, 320** | 15 MB | 106 / 61 / 44 ms | 196 MB | 7 ms | 7 ms |
| HGNetV2 b2 / b4, 288 | 16 / 24 MB | 104 / 60 / 44, 243 / 126 / 101 ms | 203 / 312 MB | 9 / 18 ms | 7 / 8 ms |

¹ In 8 bits. File and memory include the location network (4 and 43 MB). Coarser weights halve the download. The new networks have a classifier with 192 or 256 values
before the 7,306 species. ConvNeXt nano and ViT-Tiny are slower. EfficientViT b1 and RepViT were only trained on ImageNet-1k. FastViT's weights are under Apple's license.

**Changes without training lose too much.** Without and with location, 280 pixels (1.5 times as fast) lose 1.0 and 0.3 points, 252 pixels 1.3 and 0.5, a single block less 2 to 3 and 1, a
classifier with 256 values 0.6 to 1.1 and 0.2 to 0.8, and arithmetic in 8 bits 1.5 and 0.8 (simulated).

- **Teacher:** the present model, for the same view of each bird (3/4 of the loss; the label is the rest). Without training, BioCLIP 2 is worse on our photos (84.6%).
- **Data:** the 804,839 training photos of the present model, 30 to 130 of each species, split by observer as before. The crops have to be made again (27 GB).
- **Pilot:** the three networks in bold, 1.5 million samples each. In a similar training, the gap to the teacher shrank with the number of samples to the power of −0.43,
  and more slowly after some millions. That is a factor of 0.41 from 1.5 to 12 million. We continue with the fastest network that is at most **3 points** behind the teacher
  on balanced validation photos without location. If there is none, we stop, and 0.8 has the present network with coarser weights.
- **Training:** 12 million samples (15 per photo), then coarser weights, and a new temperature and thresholds from the validation photos. An RTX 4070 Ti labels 1,500 photos
  per second and trains MobileNetV4 on 970, so together 590: 5.7 hours at $0.19.
- **Expected:** 1 to 2.5 points fewer right answers without location, 0.5 to 1.3 with it. This is a guess until the pilot.
- **Cost:** data $0.30, pilots $0.40, training $1.00, tests $0.40: about $2.10, at most $4.00.

### Corrections before the training of the species model

We checked this part of the plan on 29 December 2026, before the training:

- **Test photos of `unlisted`** aren't all by new photographers, as claimed below and in [models/species/training/](../species/training/README.md#data). 7,530 of the 9,335 photos are by
  photographers who also have photos in the training set, of other species. In `natural` and `balanced`, there are none. S4 is still a fair comparison, since both
  networks were trained on photos by the same people. We also report it for the other 1,805 photos.
- **The pilot's limit of 3 points** is too high. After the longer training, a gap of 3 points would shrink to 1.2, and coarser weights add another 0.3 to 0.4, so the
  network would just miss S1. We continue with the fastest network that is at most 2.5 points behind. If there is none, we take the best one, but only if it is at most
  3 points behind.
- **More photos.** The present model has seen its training photos so often that it knows 93% of the labels, so there is less to learn from its answers than for new
  photos. In another project of ours, a student with twice as many different photos was 0.4 points better after the same number of samples. So the long run gets up to
  300 photos per species instead of 130, about 1.5 million in all. The new ones are by photographers of the training set, except those who have photos in `unlisted`.
  The pilots use the 804,839 photos as planned.
- **The classifier** has 384 inputs instead of 192 or 256, and starts as a copy of the teacher's. The student learns to predict the teacher's last layer of features as
  well, if a short run confirms that this helps. This adds about 1 MB to the 8-bit file.
- **What the test runs:** the ONNX files that a browser would download, in 8 bits and including the location network, for the present network as well. Speed and memory
  are measured with the trained file, not with an untrained one as in the table above.
- **S2** uses `balanced`, with 8,167 photos of these species. `natural` has only 51.
- **S3** applies to `natural` and `balanced`, without and with location. "Wrong" means the fraction of the species names that are wrong.

### Pilots

None of the test photos have been looked at. "Behind" means the difference to the teacher in right answers on the balanced validation photos, for the image network alone (teacher: 88.4%).

| Network, input | Samples | Behind | WebAssembly, 2 threads | Memory |
|---|---|---|---|---|
| Present network | | | 643 ms | 352 MB |
| MobileNetV4 medium, 320 | 1,500,000 | 6.8 points | 81 ms | 236 MB |
| TinyViT 11M, 224 | 512,000 (from 256,000 views) | 11.2 points | not measured | not measured |
| 8 of the 12 present blocks, 280 | 390,000 | **4.2 points** | 278 ms | 275 MB |

- **MobileNetV4** fails, because it is more than 3 points behind. A longer training would probably end about 2.8 points behind. Its pilot had only 680,000 of the
  804,839 photos, because we started it while the others were being downloaded.
- **TinyViT** was so far behind MobileNetV4 and the 8 blocks after a third of the samples that we didn't run the full pilot.
- **The 8 blocks** are the only candidate left. We skipped the rest of their pilot as well: 4.2 points after 390,000 samples correspond to 2.4 after 1.5 million, which
  is within the limit of 2.5, and to about 1.0 after 12 million. So S1 is within reach, but not by much. The long run started on 29 December at 7:30 UTC.
- **Which blocks to keep matters a lot.** We removed them one by one, each time the one that changed the answers least. Without any training, blocks 1, 3, 4, 6, 7, 9,
  10 and 12 get 73.7% of 6,000 validation photos right, and the first 8 blocks 0.5%.
- **The classifier has 192 inputs**, not 384 as we wrote above. With 384, the file needs 288 MB of memory (82%), so it would have failed S5. The 192 directions are the
  ones that matter most for the teacher's classifier.
- **Learning the teacher's features** helped, in short runs of MobileNetV4 with 150,000 samples: 57.3% right with it and 54.6% without. Starting the new layer with a
  linear fit added another 3.9 points. Using each view twice, to save time for the teacher, didn't help.

The times are from the rented machine on which we also trained, so only their ratios mean something.

### Choice of the files for the test

The training ended on 29 December at 12:10 UTC, after 12 million samples. We chose everything in this section with the validation photos, before opening the test photos.

- **The image network alone** gets 88.6% of the balanced validation photos right, and the present one 88.4%. The gap that we expected to be 1.0 point is gone.
- **A correction for rare species.** The first version of the file would probably have failed S2: for species with fewer than 100 observations, it lost 2.0 points
  without location [−2.8, −1.2] and 1.0 with it [−1.6, −0.4]. We had raised the limit from 130 to 300 photos per species, but there are no more photos of
  rare species. So common species were up to 2.3 times as frequent as in the training of the present network, and the new network preferred them. We
  subtract the logarithm of this ratio from the bias of each species ([`rebalance.py`](../species/training/rebalance.py)). This undoes the change of the
  frequencies and has no parameter to choose. Half of the correction helped half as much, and one and a half times as much would have helped rare species a little more,
  but we kept the exact one.
- **Coarser weights:** 4 levels (the root mean square of the weights in rounding steps), with `species_model/coarsen.py` (at commit da7e411). This is the finest rounding
  below the limit of 13 MB. With 3 levels (11.9 MB), the results are almost the same. The present network has 2 levels, as decided
  [above](#coarser-weights-without-training).
- **The temperature and the thresholds** of the small network are fitted again after rounding, as in `evaluate.py`. The present network with coarser weights keeps its old ones.

| Validation photos, species right | Download | natural | with location | balanced | with location | rare | with location |
|---|---|---|---|---|---|---|---|
| Present file | 26.6 MB | 87.5% | 93.7% | 87.5% | 93.1% | 83.8% | 89.4% |
| Present, coarser weights | 14.9 MB | −0.5 | −0.3 | −0.6 | −0.2 | −0.7 | −0.6 |
| Small, without the correction | 12.7 MB | +0.7 | +0.4 | −0.2 | −0.1 | **−2.0** | −1.0 |
| **Small** | **12.7 MB** | +0.8 [+0.4, +1.1] | +0.5 [+0.2, +0.7] | +0.1 [−0.1, +0.3] | +0.4 [+0.2, +0.6] | +0.2 [−0.6, +0.8] | +0.9 [+0.2, +1.7] |

These are 19,350 natural and 36,404 balanced photos, 4,027 of them of species with fewer than 100 observations. The small network's "sure" answers are wrong in 1.8 to 2.0% of the
cases, as before (at most +0.12 points), and 0.8 to 3.6 points more birds get a species.

The small network is 2.3 times as fast as the present one with one and two threads in WebAssembly and natively, needs 78% of the memory (275 instead of 352 MB), and takes 5.5 instead of 6.7 ms with WebGPU.
So it meets S1, S2, S3 and S5 on the validation photos, and we open the test photos.

**Files of the test**, run by `compare.py` in ONNX Runtime on a GPU:

| | File | MD5 |
|---|---|---|
| Present | `bird-species-model-v1.0.0-web.onnx` | `5dc3c508016858c61633f890ac523579` |
| Small | `balanced-c4-web.onnx` | `ff106e5db84fa35fa48a44fc0b0be5a4` |
| Present, coarser weights | `species-c2-336.onnx` | `0090b73996f482e16c26a05e0b7355bb` |

### Test

The test photos of [models/species/training/](../species/training/README.md#data) are `natural` (19,344), `balanced` (63,391) and `unlisted` (8,956), by observers who are in no other set. They
were used once, for the results of the present model, and not for choices. We open them once more, for the present model with coarser weights and the new network together.
All comparisons are photo by photo with the present model, with 95% intervals over observers.

| | Criterion |
|---|---|
| S1 | Right species on `natural` and `balanced`, without and with location: at most 1.5 points fewer, and no interval below −2.0 |
| S2 | The same for species with fewer than 100 observations: at most 1.5 points fewer, and no interval below −2.5 |
| S3 | "Sure" answers (98%, the default) that are wrong: at most 0.3 points more. At most 5 points fewer birds get a species |
| S4 | Birds of `unlisted` species that get a name: at most 2 points more |
| S5 | Download at most 13 MB, at least twice as fast with one and two threads and natively, at most 80% of the memory, not slower with WebGPU |

We leave out 36 test photos in all comparisons, because a training photo with the same label shows almost the same picture (the correlation of their thumbnails with
16 x 16 gray pixels is at least 0.985). They are listed in [left-out.csv](../species/evaluation/left-out.csv). We also report the results with them. This was decided on 29 December,
during the training, and without looking at any answers for these photos.

If S1, S2, S3 or S5 fails, beaker doesn't use the network. If only S4 fails, we raise the thresholds on the validation photos and document it. Macs keep the present network
until their engines support the new one. (Added afterwards: Core ML has supported it since the same day, so all devices use the small network.)

### After the test: higher thresholds

The test ran on 29 December ([log](../species/evaluation/OPENED.md), [results](../species/evaluation/RESULTS.md)). The small model passed all criteria except S4, so we raise its thresholds, as planned above.
We wrote this section before applying the new thresholds to the test photos.

- **Rule:** the validation photos have hardly any species that the model doesn't cover, so we simulate them. For each photo, we remove the correct species
  from the list of answers, so that every species name is wrong. We raise the threshold for the species until this happens at most as often as with the present model, for the natural and
  for the balanced photos. The thresholds for the genus and the family are chosen again for the remaining photos, as before
  ([`unknown.py`](../species/training/unknown.py)). This only uses validation photos, and the same rule applies to all six settings.
- **On the validation photos**, the simulation shows the same weakness as the test: at the default setting, the small model named 8.0% of the simulated unknown species instead of 5.8% (balanced,
  without location), and 10.4% instead of 7.0% with location. We could have found this before the test. With the new thresholds, it names 5.8% and 7.0%. The species
  names that it gives for known species are wrong in 1.6% of the cases instead of 2.0%, and 63.4% of the balanced photos get a species instead of 66.4% with the present model
  (with location, 81.8% instead of 82.1%).
- **This is not a second test.** The weights and the most likely species don't change, so S1, S2 and S5 stay as they are. We apply the thresholds once to the
  answers from the test and report the result, but S4 counts as failed. A real test would need new photos of species that the model doesn't cover.

### Confirmation with new photos

Written on 29 December 2026, before anyone looked at these photos or ran a model on them. The higher thresholds were only checked on the photos of the test that had made them necessary, so we
check them on new ones. S4 still counts as failed, whatever the result is.

**Photos:** 3,222 photos of 1,266 species that the models don't cover, by 2,165 people ([list](../species/evaluation/new-photos.csv)). [`new_photos.py`](../species/evaluation/new_photos.py) chose them at random from
all research-grade observations of these species on iNaturalist with a location and a license of CC0, CC BY or CC BY-NC. It takes the first photo of an observation, at most 3 photos per person,
and at most 10 per species.

- **Photographers.** None of them has a photo in the validation or test sets, including `unlisted`. We wanted people without photos in the training sets as well, but there are only 235 of
  them with 259 usable photos, because nearly everyone who photographs rare birds is in the training sets. These photos are all included. The other 1,930 people have training photos of other
  species, like 81% of the `unlisted` photos in the test.
- **No photos from 2026,** because the sealed test sets of the detector have photos from that year.
- **Crops** are made by `pack.py` with the same detector as before, but on a CPU. Photos in which it finds no bird are left out.

**Models:** `bird-species-model-v1.0.0-web.onnx` (MD5 `5dc3c508016858c61633f890ac523579`) and `bird-species-model-v2.0.0-web.onnx` (`becfc1af0286b0212b44b2c77a2e11fa`), the file that we want
to release. `compare.py` runs each once.

**Numbers:** how many of these birds get a species name, which is always wrong, with each model, without and with location, at all three settings. We also report how many get a wrong name of
any rank, and all numbers for the 259 photos separately. The 95% intervals come from resampling photographers.

**Expectation:** at the default setting (98%), the small model gives a species name to at most 2 points more of these birds than the present model, both without and with location.

- If both differences and the upper ends of their intervals are at most 2 points, the thresholds are confirmed.
- If only an interval reaches above 2 points, the result is undecided. If a difference is above 2 points, they aren't confirmed. In both cases, we report it and still use the model in
  beaker 0.8, because S4 alone doesn't keep it out: the plan was to raise the thresholds and document it.
- If a difference is above 4 points, we don't build the model into beaker for now.
- The 259 photos are too few for a conclusion of their own. We expect an interval of about ±3 points.

**Result** (added afterwards): the thresholds are confirmed. The differences are −1.1 points [−1.9, −0.2] without and +0.3 [−0.6, +1.1] with location ([results](../species/evaluation/RESULTS.md#new-photos)).
