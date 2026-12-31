# Detector, version 3

This directory contains the training code for the model behind `beaker detect` since version 0.8. It replaces a detector of 31 MB ([version 2](../archive/detector_v2/README.md)) with one of 10 MB, so that beaker runs faster on phones and in browsers. The
[plan](../evaluation/detector/PLAN-small.md) has the criteria, and [docs/training/small-detector.md](../docs/training/small-detector.md) tells the story of the training.

**The second attempt finds about as many birds as version 2, and more in flocks, on photos that neither of them had seen. It is 2.9 times as fast in WebAssembly.** It passes 9 of the 14 criteria that we had fixed before the training, and is worse at beaks, false positives and culling
and with WebGPU. The first attempt wasn't good enough, so we never used it. On this page, "the present detector" is version 2.1.0, as in the plan.

| | Present detector | Small detector |
|---|---|---|
| File | `bird-orientation-detector-v2.1.0` | `bird-orientation-detector-v3.0.0` (beaker now uses v3.1.0, [see below](#second-attempt)) |
| MD5 | `1320f5f27b3682a1837531ac303c54ea` | `66be2e328a101abbcda009b87d947df4` |
| Input | 576 × 576 pixels | 640 × 640 pixels |
| Size, with gzip | 31.6 MB, 28.4 MB | 9.83 MB, 8.51 MB |
| WebAssembly with 2 threads | 1,022 ms, 440 MB of memory | 358 ms, 181 MB of memory |
| Birds found in `test2` | 89.1% | 89.7% (+0.6 [−1.0, +2.5]) |
| Birds found per photo in 589 photos of flocks | 82.5% | 85.2% (+2.7 [+1.5, +4.0]) |
| Photos without birds with a false positive, `test2` | 23.5% | 17.2% (−6.3 [−11.1, −1.4]) |

| File | Purpose |
|---|---|
| `pack.py` | Pack the photos and bounding boxes of the datasets, as for [version 2](../archive/detector_v2/README.md#data) |
| `label.py` | Pack more photos, and label them with two larger detectors |
| `data.py` | Load, crop and change the photos |
| `kinds.py`, `network.py` | The network and its loss |
| `train.py`, `dev.py`, `metrics.py` | Training, and evaluation on dev |
| `follow.py` | Evaluation on both validation sets during the training, which it ends if the results fall |
| `pod/supervise.sh` | A training on a rented machine that nobody watches: restarts, status, final evaluation |
| `export.py` | Export to ONNX, with the inputs, outputs and metadata of the present detector |
| `choose.py` | Choose the thresholds of the exported file, by the rules of the plan |
| `plots.py` | Plot the losses and the recall of all trainings from the logs in `results/` |
| `candidates.py`, `speed.mjs`, `speed.py`, `webgpu.mjs` | Speed of possible networks, measured before the training |

## Network

[D-FINE-S](https://github.com/Peterande/D-FINE) (Apache 2.0) with 10.2 million weights, starting from its Objects365 and COCO weights. We added
the directions of head and body, and the pose for each query, and the habitat for the whole photo. Besides birds, heads, eyes and beaks, the
network detects people, other animals and things. These three classes only teach it what is not a bird. The ONNX file does not output them, but
lowers the score of a bird by half of its highest score in these classes, and maps the scores so that 0.5 and 0.7 mean roughly the same as in
the present detector.

That was the first attempt. The second network has learned this difference by itself, so its file ignores the three classes (`--others 0`).

## Second attempt

This is the detector that we tested. It has the same network as the first one, and was trained on 410,197 photos ([DATA.md](DATA.md)) for much longer.

**Training.** We trained on an RTX 5090 with batches of 56, starting from the experiment that trained the first detector with the same recipe for [300,000 more samples](#what-limited-the-first-attempt). The soft labels of the present detector are part of the loss, except in photos without birds or with more than four.

1. 8.1 of 8.5 million planned samples. After 7.1 million, the attention scores in the last layer of the decoder exceeded the range of 16-bit floats, and the network stopped learning ([details](../docs/training/small-detector.md#the-overflow)).
2. 800,000 more samples from the average of the weights after 6.8 million, with the attention in 32 bits and the rest of the same learning rate schedule. So 7.6 million samples count.

![Losses and recall of all trainings. In the second attempt, the losses fall slowly until 7.1 million samples, where all of them jump. The new end from 6.8 million samples continues the old curves. Recall on the second validation set exceeds that of the present detector after 2 million samples, and recall on the evaluation photos stays 1.2 points below.](../docs/models/small-detector-training.svg)

Mean recall at eight rates of false positives, in percent. The present detector has 88.8 on dev, 85.2 in flocks and 97.2 on the second validation set:

| Weights | Dev | Flocks | Second validation set |
|---|---|---|---|
| At the end, 32 bits | 87.6 | 88.3 | 97.9 |
| **The file, 5 or 8 bits** | 86.7 | 88.5 | 97.9 |
| 8 bits everywhere (10.77 MB) | 87.0 | 88.1 | 97.8 |

**Export.** Most weights have 8 bits, and the 33 tensors that are least affected have about 5 (`tools/shrink.py --most 9.9` at commit da7e411), in the same format as the file of the first attempt, with three weights in two bytes. We chose this file and not the one with 8 bits everywhere, because
that one isn't better on the second validation set. On dev, both are 0.7 to 0.9 points worse than the 32-bit weights, or about 0.5 points if false positives in the flocks and the training sources don't count. The rule for the choice doesn't look at dev, and we haven't found the reason. On 60 dev photos, the 32-bit file finds
the same 92 birds as PyTorch with the same scores. The small file finds 90 of them and one other, with a mean IoU of 0.99 and a mean difference of 0.010 in the score.

**The released file.** The tested file (MD5 `804e33ce62c2341e55e71f6f4e4fd770`) stored the two bytes as one 16-bit integer. ONNX Runtime Web 1.31.1 can't open it with WebGPU, because this engine has no conversion from UINT16 to INT32. `tools/shrink.py` then wrote two tensors of 8-bit
integers instead. `release.py` (both at commit da7e411) added the thresholds for poses and habitats and the check of a GPU to the metadata. The result has the same weights, gives identical outputs on the CPU, and runs everywhere, so there is only one file for native programs and browsers. With beaker's code for browsers and an emulated
GPU (SwiftShader), the boxes of 20 detections in four photos were the same as on the CPU to within 0.0001 of the photo's size. This was version 3.0.

**Version 3.1** has the same 32-bit weights, but [each one has as many bits as it needs](../docs/training/smaller-files.md). With gzip, as the website sends it, the file has 6.3 MB instead of 8.5 MB. It finds about as many birds on 4,473 test photos (+0.40 points of recall, −0.19 to 0.86), but slightly fewer in flocks (−0.68, −1.49 to 0.06). The commands:

```bash
NAME=bird-orientation-detector-v3.1.0
python export.py --checkpoint final.pth --dfine D-FINE --side 640 --out DIR --name $NAME --others 0 --birds 0.526 0.635 \
    --thresholds 0.5 0.38 0.44 0.48 --scene-thresholds 0.502 0.72 0.322
# Then round the weights (../tools/fewer_bits/README.md) and make the file for beaker
../tools/finish.py detect ROUNDED.onnx --name $NAME --out DIR
```

**Thresholds for poses and habitats.** The tested file still had those of version 2. We [chose new ones](../evaluation/detector/PLAN-small.md#thresholds-for-poses-and-habitats) on 1,475 validation photos of [evaluation/pose](../evaluation/pose/PLAN.md) with the rule of version 2.

**Range of the values.** The largest attention score in the decoder is now 574 on 300 photos. But one layer of the encoder reaches 19,654, and an intermediate value of the decoder reaches 100,000, because it divides by a number that is at least 0.00001. That is more than a
16-bit float can store. We haven't tested an engine that computes with 16 bits.

### Speed

On an EPYC 9575F, medians of three runs in turn, and on an RTX 3090 for WebGPU (Chromium, with graph capture):

| | Present, 576 px | Small, 640 px | |
|---|---|---|---|
| WebAssembly, 1 thread | 1,990 ms | 665 ms | 3.0 times as fast |
| WebAssembly, 2 threads | 1,022 ms | 358 ms | 2.9 times as fast |
| WebAssembly, 4 threads | 608 ms | 258 ms | 2.4 times as fast |
| WebAssembly, memory with 2 or 4 threads | 440 or 444 MB | 181 or 217 MB | |
| Native, 4 threads | 126.6 ms, 544 MB | 79.6 ms, 332 MB | 1.6 times as fast |
| WebGPU | 28.9 ms | 30.2 ms | 4% slower |

So the small detector helps on devices without a usable GPU, and makes the download smaller, but it isn't faster with WebGPU.

### Test

We ran both detectors once on the test photos, with `beaker detect` and the other commands of beaker 0.7. Nobody had used `test2`, the flocks and the photos of one bird for beaker before. The photos of other animals and COCO had already tested the present detector, and those of D1 to D3 are from the evaluations of these commands. The [plan](../evaluation/detector/PLAN-small.md) has the definitions and all rows. The differences have 95% intervals.

| | Criterion | Present | Small | Difference | |
|---|---|---|---|---|---|
| S | File, speed and memory in WebAssembly; WebGPU | | | see above | **fails** (WebGPU) |
| B1 | Birds found, `test2` (%) | 89.1 | 89.7 | +0.6 [−1.0, +2.5] | passes |
| B2 | Birds found per photo, flocks (%) | 82.5 | 85.2 | +2.7 [+1.5, +4.0] | passes |
| B3 | Birds under 10% of the photo found, `test2` / flocks (%) | 68.8 / 65.1 | 72.8 / 75.7 | +3.9 [−0.6, +9.7] / +10.6 [+8.2, +13.1] | passes |
| F1 | Photos without birds with a false positive, `test2` / other animals / COCO (%) | 23.5 / 1.65 / 0.47 | 17.2 / 1.45 / 0.83 | −6.3 [−11.1, −1.4] / −0.20 [−0.80, +0.40] / +0.37 [0.00, +0.77] | passes |
| F2 | False and double birds per 100 photos, `test2` / one bird | 22.4 / 3.8 | 23.7 / 3.5 | +1.3 [−6.1, +10.5] / −0.3 [−2.0, +1.5] | **fails** (limit +1) |
| P1 | Heads right / box size within 20% (%) | 91.5 / 78.5 | 93.7 / 77.6 | +2.2 [+0.2, +4.4] / −0.9 [−2.7, +0.6] | passes |
| P2 | Eyes right / beaks right (%) | 92.4 / 90.0 | 94.5 / 86.5 | +2.1 [0.0, +4.2] / −3.5 [−6.0, −0.9] | **fails** (beaks) |
| P3 | Median error of the direction, head / body (°) | 2.9 / 2.3 | 2.8 / 2.8 | limits 4 / 3 | passes |
| P4 | Pose / habitat shown and right (%) | 84.5 / 65.5 | 85.0 / 62.1 | +0.5 [−0.9, +2.0] / −3.4 [−5.4, −1.4] | **fails** (habitat) |
| D1 | `cull`: marked shots above others (%) | 61.5 | 59.7 | −1.8 [−4.1, +0.5] | **fails** (limit −1) |
| D2 | `collage`: birds left out or kept as people did (%) | 86.6 | 86.2 | −0.4 [−1.9, +1.1] | passes |
| D3 | Spoiled cutouts (%) | 11.1 | 10.7 | −0.5 [−1.5, +0.4] | passes |
| D4 | `identify`: same species as with the labeled box (%) | 94.1 | 93.9 | −0.2 [−1.5, +1.0] | passes |

By the plan, a detector that fails F2 isn't used. Before the test, however, the author of beaker had seen the validation results and decided that a difference of that size (87.6% and 88.9% of the birds on dev) doesn't keep the small detector out, unless the test
shows something clearly worse, or clearly more false positives. It shows neither.

### Limitations

- **Beaks.** It misses more beaks (13.5% instead of 10.0%). On dev, the difference was the same (−4.0 [−5.7, −2.3]).
- **Boxes.** On dev, slightly fewer boxes are close to the size of the label (−1.2 [−2.4, −0.1]). In the test, the difference is −0.9 [−2.7, +0.6].
- **Habitats.** In the test, it reported a habitat in 70% of the photos instead of 74%, and was right as often when it did (88.6% and 88.0%). With the thresholds of the released file, it reports one in 80% of the same photos, and 85.3% of them are right. That was a second look at these photos, so it isn't a passed test.
- **Birds right in front of a camera trap.** Of 77 birds that are 20% of the photo or larger in the photos from Doñana, it finds 56 and the present detector 69 (−17 points [−28, −10], dev and `test2` together). Most of those that it misses are blurred by motion or cut off by the edge of the photo. In the other photos, large birds are found equally often. We only noticed this after the test.
- **Confidence.** Its scores are higher, also when it is wrong. In the 5,000 photos of other animals and COCO, 24 have a box with a score of 0.7 or more, which beaker doesn't mark as doubtful. With the present detector, there are 7.
- **Second boxes.** Of 100 birds that are 20% of the photo or larger, 2.2 get another box, usually around a part of the bird, instead of 1.0 (+1.1 [+0.3, +2.2]). On dev, the difference was similar (+1.0 [+0.3, +1.8]).
- **Animals in groups** still look like birds to both detectors. In a photo of a beach with dozens of seals, the small one reports 44 birds, and the present one 16. This single photo is the reason why F2 fails: without it, the difference is −1.8 [−7.2, +3.2].
- **Large birds.** Of the birds that are 10% of the photo or larger, it finds 96.3% instead of 97.0% (−0.7 [−1.9, +0.4]). Its advantage comes from small birds and flocks.
- **The labels of the flock photos** were made by models, one of which is similar to the small detector, so they may favor it a little.
- **Shared photographers.** 451 of the 1,525 photos of P4 are by photographers who also took training photos, and 7 of the 2,450 photos of D3 are training photos themselves. Without them, the results are nearly the same ([details](../evaluation/detector/PLAN-small.md#second-check-of-the-test)).
- **One judge** decided the 148 disputed boxes of `test2`, twice and in different orders. Both times, the judge gave the same kind of object for 144 of them.
- **Not tested:** phones, WebGPU with real photos, and engines that compute with 16 bits.

## First attempt

**Export.** The file has 9.8 MB: most weights have 8 bits, and 34 tensors that are least affected have about 5 (`tools/shrink.py --most 9.9` at commit da7e411). On 100 dev
photos, the 32-bit file finds the same 176 birds as PyTorch. The small file finds 174 of them, with a mean IoU of 0.98, a mean difference of
0.015 in the score, and the same pose for 166.

### Data

| Source | Photos | Share of the samples |
|---|---|---|
| Training set of the present detector ([sources](../archive/detector_v2/README.md#data)), without photographers of the collage evaluation | 113,650 | 75% |
| More iNaturalist photos of flocks | 11,992 | 15% |
| Open Images: photos in which people looked for a bird and found none, at most two per photographer | 28,404 | 10% |

- Birds: labels by people stay. In flocks and Open Images, we added birds with a mean score of 0.7 from the present detector and D-FINE-X. The
  loss ignores less certain ones.
- Heads, eyes, beaks and directions: by the present detector, in close-ups of 271,515 birds. Poses and habitats: by the present detector.
- People, animals and things: by D-FINE-X.
- No photographer of an Open Images photo in `evaluation/detector` is among those of the 28,404 new photos.

### Training

On an RTX 3090 with 130 photos per second (inputs of 512 to 768 pixels, 16-bit floats, compiled backbone and encoder). The GPU was the
limit, not reading the photos.

1. 600,000 samples without the three additional classes and the 28,404 photos. After 250,000 samples, the network found 80.5% of the birds at
   the present detector's rate of false boxes, more than the 78% that the plan requires to continue. After 500,000 it was 82.4%. Most false birds
   were people, other animals and things, so we stopped there and made one change: the classes and photos above.
2. 1.5 million samples with the change, starting from the weights of the first training. The result rose from 82.8% after 125,000 samples to
   85.1% after 375,000 and 86.1% at the end.

### Results on dev

Speed on an EPYC 9575F, median of 3 to 10 runs in turn with the present detector:

| | Present, 576 px | Small, 672 px | |
|---|---|---|---|
| File | 31.4 MB | 9.8 MB | |
| WebAssembly, 1 / 2 / 4 threads | 1956 / 1075 / 812 ms | 766 / 419 / 291 ms | 2.6 / 2.6 / 2.8 times as fast |
| WebAssembly memory | 444 MB | 217 MB | |
| Native, 4 threads | 196 ms | 92 ms | 2.1 times as fast |

At 704 pixels, the network is a little better, but only 2.46 times as fast; the plan requires 2.5. We could not measure WebGPU with the trained
file, because the browser found no graphics card on the rented machine. Before the training, D-FINE-S at 640 pixels took 21 ms and the present detector 30 ms.

`beaker detect` with both models, on 2,925 photos (`evaluation/detector/score.py`), with 95% intervals of the difference. We chose the input size, the
thresholds and the effect of the three classes on these photos, so the results of the small detector are, if anything, too good:

| | Criterion | Present | Small | Difference | |
|---|---|---|---|---|---|
| B1 | Birds found (%) | 88.7 | 85.8 | −3.0 [−4.0, −2.0] | fails (≥ −2, above −4) |
| | of these, 10% of the photo or larger | 95.9 | 92.8 | −3.1 [−4.1, −2.1] | |
| F1 | Photos without birds with a box (%) | 20.8 | 16.8 | −4.0 [−7.7, −0.3] | passes |
| F2 | False birds per 100 photos | 22.0 | 26.9 | +4.9 [−2.9, +15.4] | fails (≤ +1, below +4) |
| P1 | Birds with the right head (%) | 92.8 | 92.3 | −0.5 [−2.0, +1.0] | passes |
| P2 | Birds with a right eye (%) | 91.8 | 93.4 | +1.6 [−0.1, +3.3] | passes |
| P2 | Beaks found (%) | 90.7 | 93.1 | +2.4 [+0.6, +4.3] | passes |

- **Flocks**: the small detector finds 89.6% of the birds, the present one 85.7% (PyTorch weights, without beaker's rules and without intervals).
- **False birds**: 522 in 177 photos, instead of 427 in 190. One photo of a sumac, whose dark fruits look like birds in a bare tree, has 83 of them.
- **Directions** on CUB-200-2011: median errors of 3.3° for heads and 3.2° for bodies (present: 2.9° and 2.4°; the plan allows 4° and 3°).
- **Poses**: when both models report a pose, it is the same for 97% of the birds. Habitats: 93%.
- **Not measured**: `beaker detect` with tiles and close-ups (stopped to save money, as the result was clear), box sizes (P1), poses and habitats
  against labels by people (P4), and the effects on culling, collages, cutouts and identification (D1 to D4).

We looked at 60 photos in which the detectors differ. The small one misses birds behind branches, leaves or a fence, a bird on its nest, a chicken, and
distant birds in photos from camera traps. Sometimes it leaves out a long tail. It finds more of the birds that cover each other in flocks. Among its
false birds are a monkey, a sea slug, a reflection, statues and people swimming.

### What limited the first attempt

All results are on dev, at the present detector's rate of false positives (0.142 per photo at a score of 0.5), with 95% intervals from resampling
photographers. Five photos of flowers have half of all false positives, which makes a single threshold a noisy measure. To compare trainings, we therefore
use the **mean recall** (`compare.py`) at eight rates from 0.05 to 0.3, counting at most five false positives per photo.

**The comparison was fair.** We judged 226 boxes and photos on which the detectors disagreed and that nobody had judged before, without showing which
detector a box came from (`evaluation/detector/disagree.py`, which also works for test2). F2 falls from 22.0 to 20.0 for the present detector and from 26.9 to
24.9 for the small one, F1 from 20.8 to 20.4 and from 16.8 to 16.3; the differences in F2 (+4.9) and recall (B1, −3.0) stay. There was one judge, not the two and a
third for disputes that [PLAN.md](../evaluation/detector/PLAN.md) requires. All 11 control questions were right and all 24 repeats the same, but the judge recognized some repeats.

**The small detector finds the birds, but its scores are too low** (`lost.py`, 672 pixels):

| | Birds | Present (%) | Small (%) |
|---|---|---|---|
| Naturalists' photos / everyday photos (Open Images, VOC) | 5,350 / 2,131 | 92.9 / 89.1 | 90.2 / 85.1 |
| Camera traps (Doñana) / flocks | 475 / 3,954 | 60.8 / 85.7 | 53.9 / 85.7 |
| Under 5% of the photo / 10% or larger | 2,749 / 5,929 | 71.3 / 95.1 | 71.7 / 92.0 |

- It has a box for 95% of the 582 birds that only the present detector finds. For 67%, the score is within one logit of the threshold.
- It underfits on birds: recall is 89.2% on its training photos from iNaturalist 2017 and 87.8% on dev photos from the same source (CUB: 99.3% and 99.5%).
- It overfits on photos without birds: 4.5% of the Open Images photos of this kind in the training set have a false positive, but 14.6% of those in dev. If half
  of these dev photos had none, recall at the same rate would be 1.1 points higher.
- 91% of its false positives are in photos without birds or away from the labeled birds. Second boxes and parts of birds are rare.

**Experiments.** Each training starts from the weights of the first attempt (640 pixels) and follows the same schedule for 300,000 samples; the ones marked with * were
stopped at 200,000. The table shows the change in mean recall in points. "Evaluation photos" leaves out the training sources and the flocks.

| | Evaluation photos | Flocks |
|---|---|---|
| For comparison: the present detector | +3.8 [+2.6, +5.1] | 0.0 [−1.6, +1.6] |
| Same recipe, 300,000 more samples | +0.1 [−0.1, +0.5] | +0.3 [−0.1, +0.7] |
| Same recipe, 500,000 more samples (second schedule of 200,000) | +0.3 [0.0, +0.6] | +0.1 [−0.4, +0.4] |
| Distillation: soft labels and backbone features of the present detector (`--teacher`) | +0.7 [+0.2, +1.1] | −2.7 [−3.8, −1.8] |
| * The same, without soft labels in photos with more than four birds (`--crowd 4`) | +0.2 [0.0, +0.6] | −0.6 [−1.2, −0.1] |
| * Features only, and the matchability-aware loss of DEIM | +0.2 [0.0, +0.5] | −0.7 [−1.1, −0.2] |
| Matchability-aware loss (`--matchability`) | +0.2 [0.0, +0.6] | −0.4 [−0.8, 0.0] |
| * More everyday photos and photos without birds, fewer from CUB (`--shares`) | +0.2 [−0.1, +0.5] | −0.2 [−0.6, +0.2] |
| * `--shares`, `--teacher` and `--crowd 4` | +0.4 [0.0, +0.8] | −0.7 [−1.3, −0.1] |
| Average of the weights of five trainings | +0.1 [−0.1, +0.4] | −0.1 [−0.5, +0.2] |

- **No mosaics** (`--mosaic 0`) made no difference after 100,000 samples (86.0% and 85.9%), so we stopped.
- **Second look** (`second.py`): an HGNetV2-B0 on close-ups of uncertain birds lowers recall on the evaluation photos by 1.7 points [0.5, 3.0]. Averaged with the
  detector's score, the change is −0.2 [−1.0, +0.6], and +2.3 in flocks.
- **Rescoring** with 14 numbers that the detector already reports, cross-validated on dev: +1.1 [0.0, +2.1], but +0.2 [−0.8, +1.0] when at most five false
  positives per photo count.

**Speed of training**: an RTX 3090 ($0.22 per hour) processed 130 photos per second in the first attempt, 95 to 100 on a slow Xeon Gold 6138, where the CPU is the
limit, and 73 with the teacher. An RTX 4090 ($0.34) reached 151, and 116 with the teacher; memory bandwidth is its limit. The 3090 with a fast CPU is therefore the
cheapest: 2.1 million samples per dollar, 6.6 million in 14 hours. We found no free machine with an RTX 5090 or two GPUs that worked.

**Next step.** No recipe above comes close to the 2 points that are missing. Two things were untested at that point: one long schedule, and more varied photos of everyday scenes and
of places without birds. We planned to train on such photos with `--shares`, `--teacher` and `--crowd 4` for 2 million samples first (about $1.50), and to continue
only if mean recall on the evaluation photos rose by at least 1.5 points while flocks lost at most 1. We expected 1 to 2 points in total, and put the chance of 2 or more at about one in five.

**Decision.** We trained once more, with 8.5 million planned samples and 410,000 photos ([DATA.md](DATA.md)), and checked the result after 40% instead of 2 million samples,
because the learning rate is still high at that point. The [plan](../evaluation/detector/PLAN-small.md#second-attempt) has the details. An RTX 5090 ($0.69 per
hour) processes 207 photos per second without compiling, with soft labels from the present detector and batches of 56. Batches of 40 reach 187. On an RTX 4090 in a machine whose
processor was busy with the work of others, it was 50 to 97.
