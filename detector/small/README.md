# Small detector

An experiment: can a 10 MB network replace the 31 MB detector of `beaker detect`, mainly so that beaker runs faster on phones and in
browsers? The [plan](../../evaluation/detector/PLAN-small.md) has the criteria. **The model trained here is 2.6 times as fast, but does not
meet them on the validation photos ("dev"), so beaker does not use it.** The sealed test sets were not opened.

| File | Purpose |
|---|---|
| `label.py` | Pack the photos, and label them with two larger detectors |
| `kinds.py`, `network.py` | The network and its loss |
| `train.py`, `dev.py` | Training, and evaluation on dev |
| `follow.py` | Evaluation on both validation sets during the training, which it ends if the results fall |
| `pod/supervise.sh` | A training on a rented machine that nobody watches: restarts, status, final evaluation |
| `export.py` | Export to ONNX, with the inputs, outputs and metadata of the present detector |
| `candidates.py`, `speed.mjs`, `speed.py`, `webgpu.mjs` | Speed of possible networks, measured before the training |

## Network

[D-FINE-S](https://github.com/Peterande/D-FINE) (Apache 2.0) with 10.2 million weights, starting from its Objects365 and COCO weights. We added
the directions of head and body, and the pose for each query, and the habitat for the whole photo. Besides birds, heads, eyes and beaks, the
network detects people, other animals and things. These three classes only teach it what is not a bird. The ONNX file does not output them, but
lowers the score of a bird by half of its highest score in these classes, and maps the scores so that 0.5 and 0.7 mean roughly the same as in
the present detector.

The file has 9.8 MB: most weights have 8 bits, and 34 tensors that are least affected have about 5 (`tools/shrink.py --most 9.9`). On 100 dev
photos, the 32-bit file finds the same 176 birds as PyTorch. The small file finds 174 of them, with a mean IoU of 0.98, a mean difference of
0.015 in the score, and the same pose for 166.

## Data

| Source | Photos | Share of the samples |
|---|---|---|
| Training set of the present detector ([sources](../README.md#data)), without photographers of the collage evaluation | 113,650 | 75% |
| More iNaturalist photos of flocks | 11,992 | 15% |
| Open Images: photos in which people looked for a bird and found none, at most two per photographer | 28,404 | 10% |

- Birds: labels by people stay. In flocks and Open Images, we added birds with a mean score of 0.7 from the present detector and D-FINE-X. The
  loss ignores less certain ones.
- Heads, eyes, beaks and directions: by the present detector, in close-ups of 271,515 birds. Poses and habitats: by the present detector.
- People, animals and things: by D-FINE-X.
- No photographer of an Open Images photo in `evaluation/detector` is among those of the 28,404 new photos.

## Training

On an RTX 3090 with 130 photos per second (inputs of 512 to 768 pixels, 16-bit floats, compiled backbone and encoder). The GPU was the
limit, not reading the photos.

1. 600,000 samples without the three additional classes and the 28,404 photos. After 250,000 samples, the network found 80.5% of the birds at
   the present detector's rate of false boxes, more than the 78% that the plan requires to continue. After 500,000 it was 82.4%. Most false birds
   were people, other animals and things, so we stopped there and made one change: the classes and photos above.
2. 1.5 million samples with the change, starting from the weights of the first training. The result rose from 82.8% after 125,000 samples to
   85.1% after 375,000 and 86.1% at the end.

## Results on dev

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

## Second attempt: what limits the detector

All results are on dev, at the present detector's rate of false positives (0.142 per photo at a score of 0.5), with 95% intervals from resampling
photographers. Five photos of flowers have half of all false positives, which makes a single threshold a noisy measure. To compare trainings, we therefore
use the **mean recall** (`compare.py`) at eight rates from 0.05 to 0.3, counting at most five false positives per photo.

**The comparison was fair.** We judged 226 boxes and photos on which the detectors disagreed and that nobody had judged before, without showing which
detector a box came from (`evaluation/detector/disagree.py`, which also works for test2). F2 falls from 22.0 to 20.0 for the present detector and from 26.9 to
24.9 for the small one, F1 from 20.8 to 20.4 and from 16.8 to 16.3; the differences in F2 (+4.9) and recall (B1, −3.0) stay. There was one judge, not the two and a
third for disputes that [PLAN.md](../../evaluation/detector/PLAN.md) requires. All 11 control questions were right and all 24 repeats the same, but the judge recognized some repeats.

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

**Next step.** No recipe above comes close to the 2 points that are missing. Two things are untested: one long schedule, and more varied photos of everyday scenes and
of places without birds. We would train on such photos with `--shares`, `--teacher` and `--crowd 4` for 2 million samples first (about $1.50), and continue
only if mean recall on the evaluation photos rises by at least 1.5 points while flocks lose at most 1. We expect 1 to 2 points in total, and put the chance of 2 or more at about one in five.

**Decision.** We train once more, for 8.5 million samples and on 410,000 photos ([DATA.md](DATA.md)), and check the result after 40% instead of 2 million samples,
because the learning rate is still high at that point. The [plan](../../evaluation/detector/PLAN-small.md#second-attempt) has the details. An RTX 5090 ($0.69 per
hour) processes 207 photos per second without compiling, with soft labels from the present detector and batches of 56. Batches of 40 reach 187. On an RTX 4090 in a machine whose
processor was busy with the work of others, it was 50 to 97.
