# A smaller detector: plan

The detector is an RF-DETR Medium: 31 MB, 440 MB of WebAssembly memory, and 0.75 s or more per photo in a browser without a GPU, which is most of
the time a photo takes on a phone. **Can a network of at most 10 MB replace it, at least 2.5 times as fast and about as good?** This was written on
28 December 2026, before anything was trained. The [protocol](../../../evaluation/README.md) applies.

**Decision: go on.** Networks of 4 to 9 MB are 3 to 5 times as fast. Whether they can be as good is open, so a pilot decides early.

## Speed

Untrained networks are as fast as trained ones, so we exported candidates with 8-bit weights and timed them (`models/detector/training/candidates.py`,
`speed.mjs`, `speed.py`, `webgpu.mjs`): onnxruntime-web 1.31.1 on an EPYC 9575F, WebGPU with graph capture in Chromium on an RTX A4500, in ms.
[speed.csv](small/speed.csv) has all files. The last column shows how many birds the published COCO weights find ([below](#the-teacher)).

| Network, input | File | wasm 1 / 2 / 4 threads | Memory | Native, 4 | WebGPU | Faster (2 threads) | Birds, COCO weights |
|---|---|---|---|---|---|---|---|
| **Present, 576** | 31.4 MB | 2064 / 1108 / 755 | 440 MB | 132 | 30 | | 76% (trained: 89%) |
| RF-DETR Nano, 384 | 27.8 MB | 781 / 442 / 315 | 335 MB | 81 | 21 | 2.5 | 70% |
| **D-FINE-S, 640** | 8.6 MB | 641 / 351 / 258 | 151 MB | 49 | 21 | **3.2** | 67% |
| D-FINE-S, 768 | 8.8 MB | 865 / 487 / 343 | 181 MB | 105 | 24 | 2.3 | 68% |
| D-FINE-N, 640 | 3.8 MB | 204 / 131 / 95 | 87 MB | 29 | 22 | 8.5 | 60% |
| **D-FINE-N with a stride of 8, 768** | 4.3 MB | 404 / 233 / 167 | 105 MB | 55 | 24 | **4.8** | no weights |
| LW-DETR tiny, 640 | 11.2 MB | 656 / 366 / 286 | 248 MB | 74 | 20 | 3.0 | not measured |
| Dense head on HGNetV2 b1, 768 | 2.8 MB | 346 / 216 / 111 | 108 MB | 44 | 23 | 5.1 | no weights |
| Dense head on HGNetV2 b1, 1024 | 2.8 MB | 608 / 385 / 263 | 178 MB | 84 | 31 | 2.9 | no weights |
| One bird's close-up: HGNetV2 b0, 256 | 2.2 MB | 30 / 21 / 17 | 42 MB | 10 | 11 | | |

- **D-FINE-M** is only 1.4 times as fast. **ECDet-S** (10 million weights) finds more birds with its COCO weights (72% at 512 px), but is 2.4 times
  as fast at 512 px and 1.2 times at 640, because it is a transformer. Its license, like those of DEIMv2 and H2-DETR, excludes commercial use, while
  D-FINE is under Apache 2.0.
- **A dense head** is no faster than D-FINE-N at the same input size. It has no weights from a detection dataset, and in another project such a head
  scored large birds too low.
- **WebGPU** runs everything except `Tile` and `Unsqueeze` of 64-bit integers in D-FINE's decoder. `tools/web_models.py` (at commit da7e411) already replaces such steps
  in the present model. `GridSample` runs on the GPU in opset 17.
- **No change in Rust:** beaker accepts any number of candidate boxes, removes duplicates itself, and reads input size, classes and thresholds from
  the file. The Metal and Core ML engines only know the present network, so Macs keep it until they are ported.

## What beaker needs

| Output | Used by | Must stay as good |
|---|---|---|
| Birds | everything; more than half of the failed cutouts are missed birds | yes: found, false and double birds, and box edges. `identify` and `cutout` only need the box |
| Heads | `cull` measures sharpness and detail in the inner 60% of the box; `crop`; a collage leaves out birds without a head | yes, including the size of the box |
| Eyes, beaks | `crop`; a collage uses them to see where a bird looks and whether it looks at us | nearly |
| Direction of the head, of the body | a collage turns birds by it; series can be split by posture | nearly: 5° do not matter, 30° do |
| Pose, habitat | filters in the GUI; how far a collage may turn a flying bird | pose nearly, habitat is nice to have |
| Confidence | order of birds, "doubtful" below 0.7, `--small-birds`, `--close-ups` | thresholds are chosen again on dev |

## The teacher

`small/teachers.py` compared detectors on 5,374 development photos: `dev` of this directory without Commons, the validation split of the training
set, and 396 flock photos of a private project, whose boxes were proposed by D-FINE-X and RF-DETR Large and checked by other models. The threshold
of each gives 0.158 false boxes per photo, which is what the present detector has at 0.5.


| Birds found (%) | all | size < 5% | 5–10% | 10–20% | > 20% | in groups of 5+ | animals with a "bird" | hard photos without birds |
|---|---|---|---|---|---|---|---|---|
| Present, 576 | 88.6 | 71.3 | 91.3 | 94.1 | 95.8 | 85.8 | 2.9 | 21.5 |
| Present, 704 | 89.9 | 75.2 | 92.1 | 94.7 | 96.1 | 87.7 | 2.9 | 22.9 |
| Present, 576 and quarters | 89.7 | 76.9 | 92.2 | 93.7 | 94.8 | 87.8 | 1.6 | 19.4 |
| D-FINE-X, 640 | 82.3 | 57.9 | 80.0 | 92.4 | 97.0 | 74.9 | 8.3 | 20.4 |
| D-FINE-X, 640 and quarters | 86.7 | 67.8 | 86.9 | 93.7 | 96.5 | 81.9 | 6.7 | 22.4 |
| RF-DETR Large, 704 | 77.6 | 51.4 | 73.1 | 88.7 | 95.3 | 69.0 | 15.9 | 22.7 |
| RF-DETR Medium tuned on flocks (private project) | 85.5 | 64.2 | 87.3 | 92.6 | 96.0 | 80.4 | 12.8 | 36.5 |
| **Present with quarters, and D-FINE-X** | **91.0** | **77.4** | **92.7** | **95.5** | **97.2** | **88.7** | 3.1 | 20.2 |

**No public detector is a better teacher than the present one. The mean of its scores (whole photo and quarters) with those of D-FINE-X is**,
because D-FINE-X finds more large birds and the present one more small ones. This is our teacher for birds.

For parts, `small/parts.py` compared the whole photo with a close-up of each bird, both seen by the present detector (1,002 birds):

| Right (%), whole photo → close-up | heads | eyes | beaks | direction of the head (median error) |
|---|---|---|---|---|
| CUB and Birdsnap as they are | 100 → 100 | 95 → 97 | 97 → 98 | 2.9° → 2.8° |
| the same birds, shrunk to 8% of the photo | 77 → 99 | 6 → 92 | 29 → 96 | 10° → 3.5° |

So we label parts and directions in close-ups. A second small network for close-ups would also see more of small birds than the present detector.

## Data

| Photos | Number | Labels |
|---|---|---|
| Training set of the present detector (`archive/detector_v2/README.md`), 24.6 GB, already packed | 114,728 | birds by people for most, parts by the first teacher |
| More flock photos from iNaturalist, up to 1,600 pixels | 12,564 | all by the new teacher |

- Validation photos stay out, and so do 57 old and 163 new flock photos by their photographers. The photographers of Open Images in `evaluation/`
  were already left out. iNaturalist 2017 was not split by photographer, so its validation photos are watched but not used to choose.
- Labels by people stay. A box of the teacher without a label is ignored by the loss where people labeled every bird. In flocks and Open Images it
  counts as a bird from a score of 0.7 and is ignored from 0.2 to 0.7. `pack.py`'s ignored regions stay.
- The teacher's score is the target for its own boxes. Directions of body and head come from close-ups, poses and habitats from version 2.1.0, as
  probabilities.

## Training

**D-FINE-S** starts from weights trained on Objects365 and COCO, with layers for direction, pose and habitat added, and learns at 512 to 768 px.
Mosaics and shrunken photos give more small birds, as before. **D-FINE-N with a stride of 8** (768 px) is the alternative. We measured 52 photos/s
for D-FINE-S at 640 px and 59 for D-FINE-N at 768 on an RTX A4500 ($0.19/h). The network takes about 85% of a step and the loss 15%. Decoding takes
8 ms per photo and core on average, so 8 cores read far more than the GPU can use, and the GPU is the limit. Check that on the machine before the
pilot, and use a faster GPU if it costs less per photo.

| Step | Work | Cost |
|---|---|---|
| Pack and label | 290,000 views and 360,000 close-ups | $0.35 |
| Pilots | 250,000 samples each | $0.50 |
| Final training of the better one | 1.5 million samples, 12 times through the data, 8 hours | $1.55 |
| Network for close-ups, only if needed (see below) | 600,000 close-ups of 256 px | $0.20 |
| Export, validation, test | | $0.30 |
| **Sum** (limit: $3.00) | | **$2.90** |

- **Gate after the pilots:** the better one must find at least 78% of the birds at 0.158 false boxes per photo, half the way from its COCO weights
  (67%) to the present detector. If not, we stop and report. D-FINE-N is chosen if it is within 1 point of D-FINE-S.
- **Choice on dev:** the mean of the birds found, at 0.158 false boxes per photo, of three groups: birds in `dev` below and above 10% of the photo,
  and the private flocks. Input size (576, 640 or 704), checkpoint and the four thresholds are chosen there.
- **Close-ups:** if heads, eyes, beaks or directions miss their criterion on dev, we train an HGNetV2 b0 for close-ups of at most eight birds per
  photo. Its time counts: 21 ms per bird with two threads.

## Test

The present and the small detector run once on the same photos, through `beaker detect`, with the thresholds of their files. Everything is paired by
photo, with 95% intervals from drawing groups (photographers, places) again. **`test2` is opened, `test3` stays sealed.** The second test is three
sets of iNaturalist photos from 2026 of a private project: 597 flock photos (about 9,600 birds) and 400 of one bird. Beaker has never used them, and
none of their photographers took any of our training photos of iNaturalist birds, by login and name. (Check the photos of other animals first.) The
labels were made by models, partly from boxes of D-FINE-X, which may favor the small detector a little. The sets have been used to choose models of
the other project, but none of ours. We expect intervals of ±2 points for all birds, ±4.5 for small ones in `test2` and ±2 for flocks.

| | Question | Photos | Passes if the difference to the present detector is |
|---|---|---|---|
| S | Speed | the machine above, three runs in turn | file ≤ 10 MB; ≥ 2.5 times as fast with 2 threads; not slower on WebGPU; memory ≤ 220 MB |
| B1 | Birds found | `test2` | ≥ −2 points, interval above −4 |
| B2 | Birds found, per photo | 597 flock photos | ≥ −2, above −4 |
| B3 | Birds under 10% of the photo found | `test2` and flocks | ≥ −2, above −5 |
| F1 | Photos without birds with a box | `test2`; 2,000 of other animals and 3,000 of COCO (used before for v2) | ≤ +1, below +5 in `test2`; ≤ +0.5, below +1 in the others |
| F2 | False and double birds per 100 photos | `test2`; 400 photos of one bird | ≤ +1, below +4 |
| P1 | Heads right; box size within 20% | `test2` | ≥ −1, above −3 |
| P2 | Eyes right; beaks right | `test2` | ≥ −2, above −5 |
| P3 | Directions of head and body | CUB (test) | medians ≤ 4° and ≤ 3°; over 30° off: ≤ +1 point |
| P4 | Poses and habitats that are shown and right | test photos of `pose/` | ≥ −3, above −6 |
| D1 | `cull`: pairs of shots ranked as people did | opened parts of `evaluation/series/` and `evaluation/cull/` | ≥ −1, above −3 |
| D2 | `collage`: birds left out or kept as people did | dev and test of `evaluation/collage/` | ≥ −2, above −5 |
| D3 | Failed cutouts, with the boxes of each detector | validation photos of `models/cutout/evaluation/` | ≤ +1, below +2.5 |
| D4 | `identify`: same species as with the labeled box | `test2`, birds found by both | ≥ −1, above −3 |

The photos of D1 to D3 have been opened for other questions, but not for a detector. If only the estimate passes, a criterion is undecided.

| Outcome | What we do |
|---|---|
| All pass, at most B3 and P2 undecided | The small detector is the default, except on Macs until their engines are ported. The present one stays available with `--model-path` |
| S, F1, F2 and D1 to D3 pass, B1 ≥ −4, but small birds or flocks fail | Default on phones and in browsers without WebGPU only, where time and memory matter most; the GUI says that small birds may be missed |
| Birds pass, but parts or decisions fail | With the network for close-ups, if it was not part of the test: validate on dev, then test on `test3`. Otherwise the row above |
| F1, F2, or B1 below −4 | Not used. We report the numbers and keep the present detector |

## Corrected before the training

We checked the plan on 28 December 2026, before anything was trained, and changed this:

- **Photographers of the collage photos.** D2 uses photos from iNaturalist, and 838 flock photos and 757 photos of other animals in the training
  data are by their photographers. We left out those, 163 new and 57 old flock photos by photographers of validation flocks, and 72 photos of
  other animals by photographers of the private development flocks: 1,870 in all. 11,992 new flock photos remain, so the data has 125,600 photos.
- **The second test shares no photographer with the photos of other animals,** as far as we know. For 5,206 of those 21,143 photos, the
  photographer is unknown.
- **Speed was measured on files that could not work.** `tools/shrink.py` (at commit da7e411) turned the anchors of D-FINE, some of which are infinite, into 8-bit
  numbers, and every box became NaN. The files also had no directions, poses or habitats. `export.py` now keeps the anchors at 32 bits. S is
  decided with the trained file only.
- **D4 could not pass for a good reason to fail.** Two good boxes of the same bird can lead to different species, so "the same as with the present
  box" also counts improvements as errors. The criterion now compares both detectors with the labeled box.
- **No pilot for D-FINE-N.** With COCO weights it finds 60% of the birds, D-FINE-S 67%, and its new level would start without weights. It would
  be chosen only within 1 point of D-FINE-S, which has to improve by 19 points itself. The first 250,000 samples of the long run are the
  pilot of D-FINE-S, with the same gate of 78%.
- **New flock photos keep their boxes.** The private project had labeled them with five views of its detector and checked a sample: 0.6% of the
  boxes are not birds, and 1.5% of the birds are neither labeled nor ignored. Our teachers only add to them, as in the old flock photos.
- **Close-ups are 448 pixels wide,** not 576, for at most 12 birds per photo that are at least 24 pixels long. Parts of all other birds are ignored.
  Quarters are only used for flocks and Open Images, because people labeled the birds in the other sources.

# Second attempt

Written on 29 December 2026, before the long training started. The first detector failed B1 and F2 on dev ([results](../training/README.md)).
**The criteria above, the table of outcomes and the use of the sealed photos stay as they are:** `test2` and the three sets of 2026 are opened once,
if dev allows it, and `test3` stays sealed.

**What changes.** The first detector finds the birds, but gives them scores that are too low, and it takes other things for birds. Nine short
trainings with other losses, shares or a teacher changed the mean recall by at most 0.7 points, and only that one, with the present detector as
teacher, by more than its interval. So we change what these short trainings could not test:

- **Photos:** 410,000 instead of 148,000 ([DATA.md](../training/DATA.md)). 28.5% of the samples have no bird, and 40% come from photos on
  which the first detector made a mistake. Fewer samples come from flocks, where it was already better than the present detector.
- **Length:** 8.5 million samples in one schedule instead of 1.5 million, 21 passes.
- **Teacher:** the present detector gives soft labels during the training (`--teacher --learn scores --crowd 4`), but none for birds in photos without
  birds or with more than four, because that cost 2.7 points in flocks. We leave out its features, which gained nothing. This combination is untested.

## Checked before the training

- **Copies.** We compared small gray pictures of all training photos with 4,387 photos of `dev` and `test1`, 1,242 of the collages, and all three
  validation sets, mirrored ones included. 26 photos of the old training set are copies of its own validation photos (25) and of a validation flock.
  There are no others. For `test2` and `test3` we rely on the comparison in DATA.md.
- **Photographers.** All authors of the Open Images photos are known now. 14 training photos were by authors of photos in `dev` (12) and `test2` (2).
  No training photo is known to be by a photographer of the second validation set, the collages or the sets of 2026. COCO names no authors.
- **These 40 photos are left out** (`models/detector/training/without.txt`). They are too few to change the earlier results.
- **Labels.** In 40 random training samples with about 150 birds, after cropping and mosaics, every labeled bird was one, except for a drawing. In 20
  photos without a bird in which the teachers are sure of one, one had a bird, a tiny one in the sky.
- **Fairness.** We judged 30 of the 226 new judgments of `judged.csv` again without seeing the answers. 28 agree.

## Training

D-FINE-S at 512 to 768 pixels, from `control-300k.pth` (first attempt and 300,000 more samples). A batch has 56 photos (576 pixels) instead of 40. One
RTX 5090 processes about 205 photos per second. Compiling the network would add 5% and take 5 minutes at every start, so we leave it out. At $0.69 per
hour, this is what 9 dollars allow, with the setup and the evaluation. The learning rate is 3e-4, 1.5e-4 for the backbone, and falls along a cosine to
2%. The weights are averaged as before (0.9998). Every 400,000 samples, we measure on both validation sets the mean recall at eight rates from 0.05 to
0.3 false boxes per photo (`dev.levels`): on the evaluation photos of `dev`, on the flocks, and on the second validation set (mean of everyday photos
and nature).

It ends early if the loss is not a number, if two results in a row are 3 points below the best one, or if after 40% of the samples the mean of `dev`
and the second set is no better than at the start. The first attempt gained 0.7 points in the second half of its schedule, which would not be enough
then.

| | dev | Flocks | Second set |
|---|---|---|---|
| Present detector, 576 pixels | 88.9 | 85.2 | 97.2 |
| First small detector, 672 pixels | 85.2 | 85.9 | 94.1 |
| Weights at the start, 640 pixels | 85.2 | 85.6 | 94.2 |

## Choices

- **Weights:** the average at the end of the schedule, or the one with the best second set if the training ended early.
- **Input size:** 576, 640 or 672 pixels, by the second validation set. A larger one has to be at least 0.3 points better. 704 is too slow for S.
- **Threshold for birds:** the one with as many false boxes on the second validation set as the present detector at its threshold, at most five per
  photo. This set has no parts, so the thresholds for heads, eyes and beaks and the effect of the three extra classes are chosen on `dev`, as before.
- **`dev` is only reported,** through `beaker detect` with both files. Before that, all photos in which only one of the two detectors has an unlabeled
  bird and that nobody has judged are judged as for the first attempt (`disagree.py`), without showing which detector it was. The same happens after
  the test on `test2`, by two judges, with a third for disputes.
- **Test:** if B1, F1 and F2 pass on `dev`, or are undecided, and S passes, we open `test2` and the sets of 2026. Otherwise we report the numbers and
  do not open them.

**Expectation:** 1 to 2 points more recall on `dev` at the same false boxes. We put the chance that B1 and F2 both pass at one in four.

## The end of the second training (29 December 2026, 14:40 UTC, before any result of the new part)

The training went wrong after 7.1 million of 8.5 million samples, and we stopped it at 8.13 million. The scores of the self-attention in the decoder's last layer are computed in 16 bits, where the largest number is 65,504. They were
at 61,748 in the first small detector, at 63,858 after 6.8 million samples, and at 65,612 in the damaged weights. A step whose loss isn't a number is skipped, but it also halves the factor that keeps small gradients above 0 in 16
bits. At the end, that factor was 5e-29, all gradients were 0, and the weights drifted. The average after 7.2 million samples already contains some of these steps.

- **New end:** 800,000 samples from the average after 6.8 million, with the learning rate that the schedule had there (3.41e-5, and 1.705e-5 for the backbone), falling to 2% of it. Everything else stays the same, except for another
  order of the photos and the self-attention, which is now computed in 32 bits.
- **Weights:** the average at the end of these 800,000 samples, or the average after 6.8 million if that has the better second validation set. The average after 7.2 million is out, although its second set is the best so far (97.87 and 97.78).
- **Unchanged:** the choices of the input size and thresholds, the criteria, and the use of the sealed photos.

**Expectation:** at most 0.3 points more on both validation sets. The results had almost stopped rising, but the last part of a schedule usually helps a little.

**Two changes of the export** (14:55 UTC, also before any result):

- **No bias for the keys of the self-attention.** It adds the same number to all scores of a query, which the softmax cancels. Without it, the largest score in the decoder's last layer is 312 instead of 60,200, so that engines with 16
  bits are safe. On 160 photos, the exported file with 32-bit weights finds the same 393 birds, and no box moves by more than 0.0004 pixels.
- **5 or 8 bits.** To stay below 10 MB, some tensors get 5 bits. With the weights after 6.8 million samples, this file (9.8 MB) finds 382 birds in these photos, and a file with 8 bits everywhere (10.8 MB) finds 394, at the same threshold.
  These photos are from the training, and the comparison is with the 32-bit file, not with labels. So we compare both files on `dev` and the second validation set, each with its own threshold. We take the larger one if it finds at least 0.3
  points more on the second validation set. It would miss the limit of 10 MB, and we would report that.

**Choices** (29 December 2026, 16:00 UTC, by the rules above, before the test):

| Weights, at 640 px | Second validation set | `dev` | Flocks |
|---|---|---|---|
| Average after 6.8 million samples | 97.78 | 87.58 | 88.46 |
| **End of the 800,000 samples** | **97.87** | 87.64 | 88.33 |
| Present detector | 97.19 | 88.84 | 85.19 |

- **Weights:** the end of the new part. The gain of 0.09 points is noise, but the rule decides.
- **Input size:** 640 pixels. The second validation set has 97.47 for 576, 97.87 for 640 and 97.82 for 672 (and 98.12 for 704, which is too slow).
- The run had no overflow. The numbers are the average recall over eight rates of false boxes, from the 32-bit weights.
- `finish.py` also printed a comparison with intervals (`compare.py`) and a table at one threshold that are wrong: they used stored boxes of older weights. We fixed the script, and the comparison has to be computed again.

# How the test is run

Written on 29 December 2026, 16:20 UTC, before we saw any result of the exported files and before any sealed photo was opened.

**Change: when we open the sealed photos.** At 13:45 UTC, the author saw the validation results after 7.4 million samples (birds found on `dev` 87.6% and 88.9% for the present detector, flocks 88.4% and 85.2%, second validation
set 97.9% and 97.2%) and decided that a difference of this size doesn't keep the small detector out of beaker. The criteria stay, and each one is reported as passed or failed. But we now also open `test2` and the sets of 2026 if a
criterion fails on `dev`, unless the result there is clearly worse than those numbers: if B1 is below −3 points, or if the whole interval of F1 or F2 is above +1. A failure of S doesn't stop the test, either. `test3` stays sealed.

**One run.** Both detectors run on all photos with the released program (beaker 0.7.0, `beaker detect --json --model-path`), on the same machine and before anybody looks at a result of the test. The other commands get these records.
Then the disputed boxes of `dev` are judged and `dev` is scored. Only after that do we open the test. The disputed boxes of `test2` are judged twice in different random orders by the same judge (Claude), without showing which detector
drew a box, and a third time where the answers differ. This is weaker than the two judges of the plan.

**Exact definitions.** Where the plan allows two readings, the one that is less favorable for the small detector decides. A row with several numbers passes only if all of them pass. All intervals are 95% intervals from 2,000 resamples of
photographers (or of places, series or photos, where the photographer is unknown), with the same draws for both detectors.

| | Definition |
|---|---|
| B1, B3 on `test2` | `score.py`: a bird is found if a reported box has an IoU of at least 0.5 with it. Size is the square root of the area as a share of the photo |
| B2, B3 on flocks | Labels: `bird` and `context_bird` of at least 24 pixels. B2 is the mean over photos of the share that is found, B3 the share of all birds below 10% |
| F1 | `test2`: `score.py`. The others: photos with at least one reported box, each set for itself. We don't judge these boxes, so an unlabeled bird counts against both |
| F2 | `test2`: false birds, doubles and pieces per 100 photos (`score.py`). Photos of one bird: boxes without a labeled bird, except those that are mostly in a region marked as uncertain, as a group or as a part of a bird |
| P1 | Heads: `score.py`, "birds that get their right head". Box size: birds whose box has both the width and the height within 20% of the label; a missed bird counts as wrong. We also report this for the birds that both detectors find |
| P2 | `score.py`: birds with a visible eye that get a right one; beaks found |
| P3 | Most confident bird of each photo. Medians over the reported directions. "Over 30° off" includes birds without a reported direction; we also report it without them |
| P4 | Part R of the test photos, most confident bird: the reported pose or habitat is right; one that is missing counts as wrong. Each for itself |
| D1 | The 0.7 order of `cull` in each known series of Commons and archive photos (`dev`, `test-1`, `test-2`, `test-3`): how often a shot that people marked or finished stands above another one. The mean over series |
| D2 | The 618 judged birds. A bird is left out if the detector misses it (IoU below 0.5) or if the collage "ring" leaves it out. 100% minus the corrections of `evaluation/collage/score.py`. The other birds of the collage are the same for both detectors |
| D3 | `models/cutout/evaluation/score.py`: "spoiled" cutouts on `dev`, each detector with its own boxes |
| D4 | The best guess of `identify` for the box of each detector and for the labeled box is the same species. Birds of `test2` that both detectors find, at most five per photo |

- **D1 leaves out** the series of photographers who also have photos in our training data, found by name, and those of `models/quality/evaluation/left-out.csv`.
- **The labels of D2** were made on cutouts with the boxes of the present detector, which favors it a little.
- **Thresholds.** The effect of the three extra classes (`--others`) is the one of 0, 0.25, 0.5, 0.75 and 1 that finds the most birds on `dev` (mean of birds below 10% in the evaluation photos, of larger ones, and of flocks) at the
  present detector's number of false boxes, at most five per photo. The bird thresholds, which become 0.5 and 0.7, follow from the second validation set as planned. Heads, eyes and beaks get the threshold with the best F1 on the validation
  photos of CUB, as for the present detector.
- **A third file.** The present detector with coarser weights (20 MB, `models/smaller-files/PLAN-smaller-models.md`) also runs on `test2`, because the photos are opened only once. It isn't part of these criteria.

**Choice of the file and the thresholds** (29 December 2026, 16:35 UTC, before `beaker detect` ran with the small detector):

| At 640 pixels | Size | Second validation set | `dev` | Flocks | Second set at the present detector's threshold |
|---|---|---|---|---|---|
| 32-bit weights, PyTorch | | 97.87 | 87.64 | 88.33 | |
| **Some tensors with 5 bits** (`--most 9.9`) | 9.80 MB | 97.86 | 86.72 | 88.47 | 93.62 |
| 8 bits everywhere (`--most 12`) | 10.77 MB | 97.84 | 86.95 | 88.07 | 93.64 |
| Present detector | 31.60 MB | 97.19 | 88.84 | 85.19 | 92.85 |

- **File:** the smaller one. The larger one is not 0.3 points better on the second validation set.
- **The packed files lose about 0.8 points on `dev`** compared to the PyTorch weights, although the second validation set shows no loss. The rule doesn't look at `dev`, so the choice stays, and we look for the reason after the test.
- **Thresholds:** `--others 0 --birds 0.526 0.635 --thresholds 0.5 0.38 0.44 0.48`, from `models/detector/training/choose.py`. So the three extra classes no longer lower the score of a bird: the network has learned this difference by itself.
- **Expected problem:** on `dev`, the raw threshold for the present detector's number of false boxes is 0.634, not 0.526. With the threshold that the plan prescribes, the small detector will therefore have more false boxes on `dev` than the
  present one, and find more birds.

**Results on `dev`, and the decision to open the test** (29 December 2026, 16:55 UTC). [small/dev.csv](small/dev.csv) has all numbers:

| | Criterion on `dev` | Present | Small | Difference | |
|---|---|---|---|---|---|
| B1 | Birds found (%) | 88.8 | 89.1 | +0.3 [−0.7, +1.2] | passes |
| B3 | Birds under 10% of the photo found (%) | 68.5 | 69.5 | +1.1 [−1.9, +3.8] | passes |
| F1 | Photos without birds with a box (%) | 20.4 | 20.2 | −0.2 [−3.8, +3.3] | passes |
| F2 | False and double birds per 100 photos | 20.1 | 16.7 | −3.4 [−17.0, +5.1] | undecided |
| P1 | Heads right (%) | 92.8 | 94.3 | +1.5 [+0.4, +2.6] | passes |
| P1 | Box within 20% of the label's width and height (%) | 79.4 | 78.1 | −1.2 [−2.4, −0.1] | fails |
| P2 | Eyes right (%) | 91.8 | 94.3 | +2.6 [+1.3, +4.0] | passes |
| P2 | Beaks right (%) | 90.7 | 86.7 | −4.0 [−5.7, −2.3] | fails |

- Before that, we judged 55 disputed boxes and photos without showing which detector they came from. 11 of 12 controls were right, and all 6 repeats got the same answers.
- B1 is above −3 points, and neither the interval of F1 nor that of F2 is completely above +1. So **we open the test**, with the file and the thresholds above. All records were made by the same program on the same machine.
- Speed passes on the CPU: 2.9 times as fast with 2 threads (1,022 and 358 ms), with 181 instead of 440 MB of memory.

**Results of the test** (29 December 2026, 17:35 UTC). All numbers of the sealed photos are in [small/test.csv](small/test.csv), and speed is measured in [models/detector/training/results/speed-640.jsonl](../training/results/speed-640.jsonl).
Differences are small minus present, with 95% intervals.

| | Criterion | n | Present | Small | Difference | |
|---|---|---|---|---|---|---|
| S | File (MB) | | 31.6 | 9.8 | limit 10 | passes |
| S | WebAssembly, 2 threads (ms) | 3 runs | 1,022 | 358 | 2.9 times as fast, limit 2.5 | passes |
| S | WebAssembly, memory with 2 threads (MB) | 3 runs | 440 | 181 | limit 220 | passes |
| S | WebGPU | | 28.9 ms | **cannot be opened** | not slower | **fails** |
| B1 | Birds found, `test2` (%) | 1,277 | 89.1 | 89.7 | +0.6 [−1.0, +2.5] | passes |
| B2 | Birds found per photo, flocks (%) | 589 photos | 82.5 | 85.2 | +2.7 [+1.5, +4.0] | passes |
| B3 | Birds under 10% of the photo found, `test2` (%) | 356 | 68.8 | 72.8 | +3.9 [−0.6, +9.7] | passes |
| B3 | The same, flocks (%) | 8,738 | 65.1 | 75.7 | +10.6 [+8.2, +13.1] | passes |
| F1 | Photos without birds with a box, `test2` (%) | 285 | 23.5 | 17.2 | −6.3 [−11.1, −1.4] | passes |
| F1 | The same, other animals (%) | 2,000 | 1.65 | 1.45 | −0.20 [−0.80, +0.40] | passes |
| F1 | The same, COCO (%) | 3,000 | 0.47 | 0.83 | +0.37 [0.00, +0.77] | passes |
| F2 | False and double birds per 100 photos, `test2` | 906 | 22.4 | 23.7 | +1.3 [−6.1, +10.5] | **fails** |
| F2 | The same, photos of one bird | 400 | 3.8 | 3.5 | −0.3 [−2.0, +1.5] | passes |
| P1 | Heads right (%) | 459 | 91.5 | 93.7 | +2.2 [+0.2, +4.4] | passes |
| P1 | Box within 20% of the label's width and height (%) | 1,277 | 78.5 | 77.6 | −0.9 [−2.7, +0.6] | passes |
| P2 | Eyes right (%) | 384 | 92.4 | 94.5 | +2.1 [0.0, +4.2] | passes |
| P2 | Beaks right (%) | 429 | 90.0 | 86.5 | −3.5 [−6.0, −0.9] | **fails** |
| P3 | Head direction, median error (°) | 5,611 | 2.9 | 2.8 | limit 4 | passes |
| P3 | Head over 30° off or missing (%) | 5,611 | 1.8 | 1.7 | −0.1 [−0.4, +0.1] | passes |
| P3 | Body direction, median error (°) | 5,301 | 2.3 | 2.8 | limit 3 | passes |
| P3 | Body over 30° off or missing (%) | 5,301 | 1.1 | 1.4 | +0.2 [−0.1, +0.5] | passes |
| P4 | Pose shown and right (%) | 1,525 | 84.5 | 85.0 | +0.5 [−0.9, +2.0] | passes |
| P4 | Habitat shown and right (%) | 1,525 | 65.5 | 62.1 | −3.4 [−5.4, −1.4] | **fails** |
| D1 | `cull`: marked shots above others (%) | 494 series | 61.5 | 59.7 | −1.8 [−4.1, +0.5] | **fails** |
| D2 | `collage`: birds left out or kept as people did (%) | 618 | 86.6 | 86.2 | −0.4 [−1.9, +1.1] | passes |
| D3 | Spoiled cutouts (%) | 2,450 | 11.1 | 10.7 | −0.5 [−1.5, +0.4] | passes |
| D4 | `identify`: same species as with the labeled box (%) | 1,062 | 94.1 | 93.9 | −0.2 [−1.5, +1.0] | passes |

A criterion with several rows passes only if all of them pass, so **S, F2, P2, P4 and D1 fail, and B1, B2, B3, F1, P1, P3, D2, D3 and D4 pass.** By the table of outcomes above, a detector that fails F2 isn't used. The author's decision
of 13:45 UTC replaces this: the small detector is used unless the test shows something clearly worse than the validation results, or clearly more false birds. It shows neither. Compared to the present detector, recall is about the same as on the
validation photos, fewer photos without birds get a box, and the interval of F2 includes zero. But the file has to be stored differently before a browser can use it with WebGPU.

- **F2.** The small detector has 215 false or double birds in 906 photos, and the present one 203. They are in 84 and 87 photos. One photo of a beach with dozens of seals accounts for 28 more boxes (44 instead of 16), and one of swimmers for 10 more;
  another photo has 14 fewer. We found this after the test, and it doesn't change the verdict.
- **Habitat.** The small detector is right as often as the present one when it reports a habitat (88.6% and 88.0%), but it reports one less often (70% and 74% of the photos), because its score is more often below the
  threshold in the file. That is still the threshold of the present detector: we didn't choose a new one for the small detector.
- **Cull.** The rules of `cull` were developed on some of these series with the heads of the present detector, which may favor it. The interval is also compatible with no difference.
- **WebGPU.** ONNX Runtime Web 1.31.1 can't open files with weights in our 5-bit format, because the WebGPU engine has no conversion from 16-bit to 32-bit integers. If the same weights are stored as single bytes, the file opens, has 9.80 MB and
  gives identical results on the CPU. It takes 30.2 ms on an RTX 3090, and the present detector 28.9 ms (medians of 4 and 6 runs), so it would still fail this criterion, by 4%.
- **Judging.** The same judge answered the 148 disputed boxes and photos twice, in different random orders and without seeing the detector: the kind of object was the same for 144 (97%), and the complete answer for 141. The 7 others
  got a third look. All 10 controls were right in both rounds, and so were all 16 repeats. A second judge would be independent, and this one isn't.

**What we changed in `test.py` after the test was opened.** The records of both detectors stayed the same, and we saw the results of the first part (`test2`) before these corrections:

- It stopped in B2 because an array was read-only, in D1 because `cull` needs the photo files, and in D2 because a package was missing. None of this changes a definition.
- P3 for bodies had the wrong sign. Our labels point from the head to the tail, and beaker reports the opposite, so both detectors were about 177° off. Now 180° are added for both.
- D1 assumed that `cull` keeps each known series together, but it starts another one when the focal length changes. We now count the series that `cull` makes, as `evaluation/series/score.py` does. They are the same for both detectors. If the focal
  length is ignored instead, the difference is −1.5 [−3.7, +0.9], which also fails.

## Second check of the test

Another Claude agent checked the test on 29 December 2026, after the results above. It computed all rows except S again from the stored boxes and labels with its own scripts. It wrote the one for D1 to D3 after it had
read `test.py`, and the other one before. All values and verdicts agree. The thresholds and the file were committed before the small detector ran on a sealed photo, and no criterion was changed afterwards. Forty photos of `test2` gave identical results when it ran both files again.

- **Disputed boxes.** It judged 80 of the 148 disputed boxes and photos again, without seeing the detector or our answers. The kind of object was the same for 73, and whether it is a living bird for 75. With its answers, the difference is
  +1.4 [−5.8, +10.2] for F2 and −6.0 [−10.6, −1.4] for F1, so both verdicts stay.
- **Training photos.** No photo of `test2`, the sets of 2026, CUB (test), the other animals, COCO or the collages is a training photo, and no known photographer of `test2`, the sets of 2026 or the collages took one. But P4 and D3 aren't completely
  separate, which we had overlooked. 451 of the 1,525 photos of P4 are by photographers who also took training photos. Without them, the difference is +0.4 [−1.3, +2.2] for poses and −3.7 [−5.9, −1.6] for habitats. 7 of the 2,450 photos of D3
  are training photos of the small detector. Without them, the difference is still −0.5 [−1.5, +0.5].
- **F2 depends on a few photos.** Without the photo of the seals, the difference in `test2` is −1.8 [−7.2, +3.2], and F2 would pass there. The photos of one bird have regions that are marked as uncertain, although no labeler called them a bird. If
  boxes in these regions counted as false, the difference would be +1.5 [−1.3, +5.0] instead of −0.3, and F2 would fail there.
- **Beaks.** `score.py` accepts a beak that was assigned to the wrong bird. If it has to belong to the right one, the difference is −4.2 [−6.7, −1.9] instead of −3.5.

It also looked for kinds of photos in which the small detector is worse, on `dev` and `test2`. These comparisons were chosen after the test, so they aren't part of the criteria:

| | Photos | n | Present | Small | Difference |
|---|---|---|---|---|---|
| Birds of 20% of the photo or larger found, camera traps of Doñana (%) | `dev` | 53 | 86.8 | 71.7 | −15.1 [−30.3, −6.5] |
| | `test2` | 24 | 95.8 | 75.0 | −20.8 [−38.9, −7.7] |
| The same, all other sources (%) | `dev` | 1,348 | 97.4 | 97.7 | +0.3 [−0.4, +1.0] |
| | `test2` | 672 | 97.5 | 97.5 | 0.0 [−1.2, +1.2] |
| Second boxes and boxes around parts, per 100 birds of 20% or larger | `dev` | 1,462 | 1.2 | 2.3 | +1.0 [+0.3, +1.8] |
| | `test2` | 696 | 1.0 | 2.2 | +1.1 [+0.3, +2.2] |
| False and double birds with a score of 0.7 or more, per 100 photos | `dev` | 1,905 | 6.5 | 8.9 | +2.4 [+0.5, +4.3] |
| | `test2` | 906 | 10.5 | 14.9 | +4.4 [−2.0, +13.0] |
| Photos without a labeled bird that get a box with 0.7 or more (%) | other animals | 2,000 | 0.30 | 0.80 | +0.50 [+0.10, +0.95] |
| | COCO | 3,000 | 0.03 | 0.27 | +0.23 [+0.07, +0.40] |

- **Camera traps.** Large birds in these photos are close to the camera. The 14 that only the present detector finds are blurred by motion, cut off by the edge of the photo, in fog, or lit by infrared light. The small detector has a box for nearly
  all of them, but with a score that is too low. A later check found the same for birds of 5 to 10% of the photo in Doñana: 84.3% and 74.8% of 115 in `dev`
  (−9.6 [−15.9, −4.7]), and 91.2% and 82.5% of 57 in `test2` (−8.8 [−22.2, −3.1]). In the other sources together, it finds more birds of this size. Over all sizes, it finds as many birds in Doñana as the present one, 62.5% instead of 62.9% of 765,
  because it finds more of those below 5%.
- **Scores.** The small detector is more confident than the present one, for birds and for its mistakes. Beaker marks birds below 0.7 as doubtful, so users will see fewer of its false positives marked.

**Coarser weights of the present detector.** It ran on the same photos and isn't part of the criteria. This isn't exactly the file from `PLAN-smaller-models.md`, whose step sizes were lost: we made it with `coarsen.py --levels 6`, and it has
20.25 MB with gzip instead of 20.1. Differences to the present detector:

| | `dev` | `test2` |
|---|---|---|
| Birds found (%) | −0.4 [−0.8, +0.1] | −0.7 [−1.3, −0.1] |
| Birds under 10% of the photo found (%) | −0.3 [−1.4, +0.9] | −2.0 [−3.8, −0.4] |
| Photos without birds with a box (%) | −0.5 [−2.2, +1.2] | +0.7 [−1.1, +2.7] |
| False and double birds per 100 photos | −0.6 [−1.8, +0.5] | +1.3 [−0.9, +4.3] |
| Heads right (%) | −0.3 [−0.9, +0.2] | −0.2 [−1.2, +0.7] |
| Eyes right (%) | −1.1 [−2.1, −0.2] | +0.3 [−0.8, +1.5] |
| Beaks right (%) | −0.3 [−1.2, +0.4] | −0.7 [−1.7, +0.2] |

# Thresholds for poses and habitats

Written on 29 December 2026, 18:10 UTC, after the test and before the small detector ran on any of the photos below. The thresholds in the tested file (0.589 for a pose, 0.61 for `flying`, 0.464 for a habitat) were chosen for the present detector. The test
showed that the small detector is as often right as the present one when it reports a habitat, but reports one less often. So we choose the thresholds again, for the small detector.

- **Rule:** the one of version 2.1.0 ([pose/PLAN.md](pose/PLAN.md#what-is-compared)). Each threshold is the lowest probability at which the answers above it are right often enough: 94% for poses, 96% for `flying`, and 87% for habitats. A hidden class counts as
  no answer, and the threshold for `flying` is at least the one for poses. We round to three decimals.
- **Photos:** part R of the development half of [pose/](pose/PLAN.md#data), 1,475 photos. None of them is a training photo of the small detector, but 605 are by photographers who also took training photos. They share no photographer with the test half.
- **Answers:** `beaker detect` 0.7.0 with a copy of the file in which all three thresholds are 0, so that it reports the most likely class with its probability, or nothing if this class is hidden. We use the most confident bird of each photo, if there is one.
- **Difference to version 2.1.0:** its probabilities came from cross-validation, because its two classifiers had learned from these photos. The small detector hasn't seen them. But its labels for poses and habitats were the answers of version 2.1.0,
  so it may do a little better on them than on other photos.
- **Report:** the three thresholds, and how often answers are shown and right, with the old and the new ones, also without the 605 photos. The new thresholds go into the file, whatever they are. Nothing else in it changes, except for the version in its name.
- **P4 again:** then we compute P4 once more on the same 1,525 test photos. This is a second look at photos that we have already used, so P4 stays failed.

**Expectation:** a lower threshold for habitats, between 0.40 and 0.45, and shown habitats in about 74% of the test photos. The thresholds for poses change by less than 0.05.

**Thresholds** (29 December 2026, 18:19 UTC, computed by [small/scenes.py](small/scenes.py)): 0.502 for poses, 0.72 for `flying` and 0.322 for habitats. The expectation was wrong in two of three cases: the threshold for habitats is lower than 0.40, and the one for
`flying` changes by 0.11. On the 1,475 photos on which they were chosen:

| | | Shown (%) | Right, of those shown (%) | Shown and right (%) |
|---|---|---|---|---|
| Pose | old thresholds | 89.2 | 94.8 | 84.5 |
| | **new** | 92.0 | 94.0 | 86.5 |
| `flying` | old | 9.4 | 94.2 | 8.9 |
| | **new** | 9.2 | 96.3 | 8.8 |
| Habitat | old | 68.5 | 90.7 | 62.2 |
| | **new** | 78.2 | 87.1 | 68.1 |

Without the 605 photos of people who also took training photos, the new thresholds show 92.0, 9.0 and 77.4%, of which 94.9, 96.2 and 86.5% are right.

**P4 again, a second look** (29 December 2026, 18:32 UTC). `beaker detect` 0.7.0 with the released file (`bird-orientation-detector-v3.0.0.onnx`, MD5 66be2e328a101abbcda009b87d947df4), on the same 1,525 test photos. The records of the present detector are those of the test.
We had already used these photos, so this isn't a passed test, and P4 stays failed:

| | Present | Small, tested file | Small, released file | Released − present |
|---|---|---|---|---|
| Pose shown and right (%) | 84.5 | 85.0 | 87.1 | +2.7 [+1.2, +4.1] |
| Right, of the poses shown (%) | 93.6 | 94.5 | 93.4 | −0.2 [−1.4, +1.0] |
| Habitat shown and right (%) | 65.5 | 62.1 | 68.0 | +2.5 [+0.7, +4.3] |
| Right, of the habitats shown (%) | 88.0 | 88.6 | 85.3 | −2.7 [−4.5, −0.7] |

- **Poses:** shown for 93.3% of the photos instead of 90.2%, and as often right. All 149 birds that are reported as flying really are.
- **Habitats:** shown for 79.7% of the photos instead of 74.4%, more than the 74% that we expected, but wrong more often. The threshold should give 87% right answers, as it does on the photos on which it was chosen. On the test photos it is 85.3% [83.3, 87.3].
