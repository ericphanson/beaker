# Detector, version 2

This directory contains the training code for version 2 of the model behind `beaker detect`, which beaker 0.7 used, from data preparation to evaluation and ONNX export. Beaker now uses [version 3](../../models/detector/training/README.md), a smaller network that learned from this one. Version 2 is an RF-DETR Medium with four classes (bird, head, eye and beak) that also predicts the orientation of birds and heads. [models/README.md](../../models/README.md) has a summary, along with those of beaker's other models. Training needs a GPU with 24 GB of memory. [`tools/pod.py`](../../tools/pod.py) can rent one.

| File | Purpose |
|---|---|
| [`pack.py`](../../models/detector/training/pack.py) | Pack the photos and bounding boxes from all sources into two files per split |
| `teacher.py` | Fill gaps in the original labels: add heads, eyes and beaks, and mark unlabeled birds so that the loss ignores them |
| [`data.py`](../../models/detector/training/data.py) | Augmentation and batches |
| `model.py` | The model, and a loss that ignores missing labels |
| `train.py` | Training loop |
| [`metrics.py`](../../models/detector/training/metrics.py), `evaluate.py` | Metrics on the test set |
| `export.py` | Export to ONNX. `tools/shrink.py` (at commit da7e411) then quantizes the weights to 8 bits |
| `results/` | Training logs and test results of this version, which [`tools/plots.py`](../../tools/plots.py) uses for the plots on this page |

## Data

`pack.py --data DIR` expects these subdirectories:

| Directory | Source | Bird boxes |
|---|---|---|
| `cub/CUB_200_2011` | [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/) | by people, along with 15 keypoints |
| `inat17` | [iNaturalist 2017](https://github.com/visipedia/inat_comp/tree/master/2017): photos with small or several birds, and a sample of the others | by people |
| `openimages` | [Open Images V7](https://storage.googleapis.com/openimages/web/index.html): photos with several birds | by people |
| `inat-flocks`, `flocks-test` | iNaturalist open data: photos with several birds | proposed by two large detectors trained on COCO. For the training photos, a classifier based on BioCLIP 2 confirmed them (in a sample of 400 photos, 0.4% of the boxes weren't birds). For the test photos, an AI agent (Claude) checked each box |
| `coco` | [COCO 2017](https://cocodataset.org) | by people |
| `nonbirds-train`, `nonbirds-test` | iNaturalist open data: photos of other organisms | none, since there are no birds |

The photos remain under their own licenses. Several sources only allow non-commercial research, so beaker does not redistribute any of the photos.

The training set (`train.parquet`) has 117,067 photos, 41,994 of them without a bird. We set aside 2,282 of these photos as a validation set, which is called "dev" in the scripts and is used to choose thresholds. The test set consists of test or validation photos of the original datasets.

### Missing labels

Only CUB-200-2011 has labels for heads, eyes and beaks. For the other photos, we trained a second detector, the "teacher", on close-ups of the birds in CUB-200-2011 and used it to label the parts. We only kept its confident predictions, which are 122,000 heads, 53,000 eyes and 39,000 beaks. Uncertain predictions are ignored by the loss.

Some birds in the datasets are not labeled either. If the largest RF-DETR trained on COCO detects a bird that has no label, the loss ignores that region, so detecting a bird there is neither rewarded nor penalized.

## Results

The table compares the current model (v2) with the first version (v1), which beaker used up to version 0.6, and with the original RF-DETR weights trained on COCO. All models run at 576 pixels. For v2, we used the thresholds of beaker: 0.5 for birds, 0.42 for heads, 0.36 for eyes and 0.25 for beaks. For the other two, we chose the thresholds with the best F1 on the validation set. AP is the average precision as defined by COCO, over IoU thresholds from 0.5 to 0.95.

| Test photos | Metric | v1 (August 2025) | COCO weights | **v2** |
|---|---|---|---|---|
| Single large birds (CUB, 3,000 photos) | AP | .897 | .883 | **.927** |
| Field photos (iNaturalist 2017, 3,000) | AP | .334 | .634 | **.676** |
| | recall | 62% | 90% | **92%** |
| Everyday scenes (COCO, 125) | AP | .156 | **.478** | .476 |
| | recall | 29% | 62% | **63%** |
| Flocks (iNaturalist, 719) | AP | .124 | .574 | **.625** |
| | recall | 23% | 52% | **76%** |
| Other animals (iNaturalist, 2,000) | photos with a false positive | 86% | 19% | **1.8%** |
| Everyday scenes without birds (COCO, 3,000) | photos with a false positive | 92% | **0.2%** | 0.5% |
| Heads (CUB) | AP at IoU 0.5 | .874 | | **.981** |
| Eyes (CUB) | center within 0.1 head sizes | 67% | | **96%** |
| Beaks (CUB) | center within 0.1 head sizes | 58% | | **94%** |
| Orientation of the body (CUB) | median error | 3.6° | | **2.2°** |
| Orientation of the head (CUB) | median error | 4.1° | | **2.9°** |

![Dot plot of v1 and v2 on nine test measurements. v2 finds more birds in field photos (92% instead of 62%), everyday scenes (63% instead of 29%) and flocks (76% instead of 23%), and as many large birds. It places 90 to 96% of the heads, eyes and beaks correctly instead of 58 to 67%, and has false positives in 1.8% and 0.5% of the photos without birds instead of 86% and 92%.](../../models/detector/evaluation/detector-v1-v2.svg)

The plot shows v1 and v2 at the same thresholds as in the table. A part is in the right place if its center is within 0.1 head sizes of the label. [`results/test.json`](results/test.json) contains all metrics.

[`models/detector/evaluation`](../../models/detector/evaluation/RESULTS.md) tests the complete `beaker detect` command, including the rules that beaker applies to the output of the model, on photos from other datasets.

Notes:

- v1 was only trained on CUB-200-2011, which has mostly large birds and no photos without birds. This explains its poor results on the other sources.
- Small birds are difficult to detect. Of the birds that are shorter than 5% of the photo's side, v2 finds 68% in the flock photos and 36% in the COCO photos.
- At an input size of 704 pixels, v2 finds 5 percentage points more of the birds in flocks, but takes 1.5 times as long.
- The model is not good at deciding whether an eye is visible (AUC 0.69).
- iNaturalist 2017 is not split by photographer. 89% of the test photos are by people who also have photos in the training set. This doesn't seem to give v2 an unfair advantage: compared to the COCO weights, its AP is .042 higher on these photos, and .052 higher on the 829 photos by other people. However, the recall of v2 is 4 percentage points lower on the photos by other people.
- The boxes in the flock photos were proposed by detectors trained on COCO, which gives the COCO weights an advantage.

### Precision and recall

![Precision against recall. For birds, precision stays above 90% up to a recall of 80% and then falls quickly. At beaker's threshold, recall is 85% and precision is 85%, or 95% in the photos with birds. For heads, eyes and beaks, precision is 93 to 97% at a recall of 90 to 95%.](../../models/detector/evaluation/detector-precision-recall.svg)

The curves show how precision and recall depend on the confidence threshold. They come from photos that are not in the training set, namely the part of the [test set of the evaluation](../../models/detector/evaluation/RESULTS.md#data-and-labels) that has been used so far:

- **Birds:** 977 photos from PASCAL VOC, Open Images, Wikimedia Commons and camera traps, in which all 1,009 birds are labeled. Of these photos, 281 have no birds. They are harder than typical photos without birds, since another classifier had wrongly detected one in them, and they cause two thirds of the false positives.
- **Heads, eyes and beaks:** 433 photos of birds from Birdsnap and PASCAL VOC. Most of the birds are large.

At beaker's threshold, the recall for all 1,401 labeled birds of the test set is higher than in the plot, namely 89%. The curves for birds leave out photos in which not every bird is labeled. Most of these are from Birdsnap and IBERBIRDS and show single large birds. Beaker finds 98% of the labeled birds in these two sources.

A lower threshold for birds doesn't help much: at 0.3 instead of 0.5, the detector finds 89% of the birds instead of 85%, but 32% of its detections are wrong instead of 15%. It gives 7% of the birds a confidence below 0.05 or misses them completely.

The curves show the output of the network after removing duplicates, without the options `--small-birds` and `--close-ups`. Heads, eyes and beaks outside of the labeled birds are not counted as errors. We didn't use the curves to choose the thresholds. [`curves.py`](../../models/detector/evaluation/curves.py) computes them.

## Training

[Training the detector](../../models/detector/training/decisions-v2.md) explains why we trained it like this.

This takes about six hours on an RTX 4090, four of them for the last training run.

```sh
# Pack the data
python pack.py --data DIR --out DATA

# Train a first detector on the original labels (we used two shorter runs, see below)
python train.py --data DATA --out warm --photos 107000 --sizes 448 512 576 640 704

# Train the teacher for heads, eyes and beaks, and add the missing labels
python teacher.py crops --data DATA
python train.py --data DATA --labels crops.parquet --out teacher --photos 160000 --batch 16 --sizes 384 448 512 --mosaic 0
python teacher.py label --data DATA --teacher teacher/final.pth

# Train the final model, starting from the first detector
python train.py --data DATA --labels train-parts.parquet --init warm/final.pth --out long \
    --photos 750000 --batch 20 --sizes 448 512 576 640 704

# Evaluate and export it
python evaluate.py --data DATA --dev train-parts.parquet --model v2=long/final.pth --out results.json
python export.py --checkpoint long/final.pth --out onnx --name NAME --thresholds BIRD HEAD EYE BEAK
git show da7e411:tools/shrink.py > shrink.py
uv run shrink.py onnx/NAME.onnx --out onnx/NAME-small.onnx
```

`--photos` is the number of training samples. The final run uses 6.5 times as many samples as there are photos, but the sources are weighted (see `WEIGHTS` in `data.py`), so it uses each photo from CUB-200-2011 about 24 times and each one from iNaturalist 2017 about 5 times.

**Thresholds.** The ONNX file of v2 contains thresholds that were chosen on photos similar to the training data. On other photos, thresholds of 0.5, 0.42, 0.36 and 0.25 [work better](../../models/detector/evaluation/RESULTS.md), so beaker uses these instead. Pass them to `export.py` when you export a new model. To evaluate a model with the thresholds that beaker uses, pass them to `evaluate.py --thresholds`.

**Quantization.** Storing the weights in 8 bits reduces the file to a quarter of its size. The model is as fast as before, and its AP stays within .002 on every source. Doing the calculations in 8 bits as well would save 30% of the time on a CPU, but lower the AP by up to .004 and increase the error of the body orientation by 0.35°.

## Training curves

We trained the detector in three runs. The second and the third one started from the weights of the run before. The settings for the learning rate were the same in all of them: 1,000 steps of warm-up, then a cosine schedule that ends at 2% of the maximum.

| Run | Starts from | Labels | Photos seen | Batch size | Photos per second | Time |
|---|---|---|---|---|---|---|
| 1 | RF-DETR trained on COCO | original | 32,000 | 16 | 31 | 17 minutes |
| 2 | run 1 | original | 74,455 | 20 | 46 | 27 minutes |
| 3 | run 2 | with the additions of the teacher | 750,000 | 20 | 53 | 4 hours |

The time is computed from the logged speed, so it doesn't include the start of the program. Run 1 used an older and slower version of `train.py`, in which all batches had the same number of photos. Runs 1 and 2 were planned to be longer (200,000 and 300,000 photos), but we stopped them early and continued from their last checkpoints. The learning rate was still at 94% and 86% of its maximum then.

![Four losses during the three training runs. In run 3, all of them fall quickly over the first 20,000 photos, and then slowly until the end. The direction loss is near zero in run 2, jumps to 0.15 at the start of run 3, and ends at 0.065.](../../models/detector/training/detector-training.svg)

The faint lines are the values in the logs, which are averages over 100 steps (about 2,100 photos, or 1,600 in run 1). The strong lines are running medians over 5 of these values in runs 1 and 2, and over 15 in run 3 (fewer at both ends). The horizontal axis is more compressed for run 3 than for the other two, and only the vertical axis of the direction loss starts at zero. The training of the teacher is missing from the plot, because we don't have its log.

All losses are averages over the labeled objects:

- The **classification loss** is low if correct boxes have a high confidence and all others a low one.
- The **box overlap loss** is 1 minus the generalized IoU of the box and its label.
- The **box distance loss** is the error of the box's center and size, as a fraction of the image size.
- The **direction loss** is 1 minus the cosine of the angle between the predicted and the labeled orientation. It is zero for objects without an orientation label.

**The values of run 3 can't be compared with the ones before.** With the labels from the teacher, heads, eyes and beaks make up about 48% of the labeled objects instead of 14%. They are small, which is probably why the box overlap loss starts at a higher value than at the end of run 2, and the box distance loss at a lower one. (We estimated these percentages from the label tables and the weights of the sources.)

**The direction loss drops quickly twice.** The first time is at the start of run 1, because RF-DETR has no output for the orientation, and the new layers start from random weights. The second time is at the start of run 3. Until then, only CUB-200-2011 had labels for the orientation, so about 9% of the labeled objects had one. With the labels from the teacher, 61% do. Since the loss is an average over all labeled objects, this alone would raise it by a factor of seven, from 0.004 to about 0.03. It actually jumps to 0.15, probably because more than 90% of the orientation labels are now in kinds of photos for which the model had not learned the orientation before. It falls to 0.10 within 10,500 photos.

**The loss was still falling slightly at the end.** The sum of the four losses, weighted as in `model.py`, was 0.6% lower in the last tenth of run 3 than in the tenth before. For comparison, it was 2.8% lower in the second tenth than in the first. The learning rate is close to its minimum at the end, which probably explains part of the slowdown. A longer run might give a slightly better model, but we haven't tried it.

The logs only contain the loss on the training photos, so they don't show whether the model overfits. We didn't evaluate it during training, but we did before and after run 3. The average precision for birds improved on every source of the test set, although the difference for COCO is small and based on only 125 photos:

| Test photos | Metric | Before run 3 | After run 3 |
|---|---|---|---|
| Single large birds (CUB) | AP | .911 | .927 |
| Field photos (iNaturalist 2017) | AP | .658 | .676 |
| Everyday scenes (COCO) | AP | .468 | .476 |
| Flocks (iNaturalist) | AP | .591 | .625 |
| Orientation of the body (CUB) | median error | 8.1° | 2.2° |
| Orientation of the head (CUB) | median error | 5.1° | 2.9° |

`results/training-1.jsonl` to `training-3.jsonl` are the complete logs. We only shortened the paths in their first lines. The last one is also part of the [release](https://github.com/ericphanson/beaker/releases/tag/bird-orientation-detector-v2.0.0), as `log.jsonl`.

## Pose and habitat

Version 2.1.0 of the model has two more outputs. Both are probabilities, and they are computed from features that the network already had:

| Output | Shape | Classes |
|---|---|---|
| `pose` | [1, 300, 6], one row per query, like `boxes` | `flying`, `in_water`, `on_ground`, `in_vegetation`, `on_structure` (wire, post, roof, feeder and so on), `in_hand` |
| `habitat` | [1, 10], for the whole photo | `open_water`, `wetland`, `shore`, `forest`, `open_land`, `rock_or_snow`, `town_or_garden`, `sky`, `captive`, `no_scene` |

The metadata of the ONNX file lists the classes in this order (`beaker.pose`, `beaker.habitat`), the classes that should never be shown (`beaker.pose_hidden`, `beaker.habitat_hidden`), and the thresholds: 0.589 for a pose, 0.61 for `flying`, and 0.464 for a habitat. If the most likely class is hidden or its probability is below the threshold, don't show an answer. The labels use older names for some of the classes, which `heads.py` translates.

On the test photos, 90% of the birds get a pose and 94% of those are right. 75% of the photos get a habitat and 88% of those are right. The model is less reliable on photos from sites other than iNaturalist, where 84% of the poses shown are right. [`models/detector/evaluation/pose`](../../models/detector/evaluation/pose/RESULTS.md) has the details.

The next two plots show which classes are confused. Each row contains the test photos with one label, and the numbers are the percentages of them that get each answer. "No answer" means that no bird was detected, that the probability is below the threshold, or that the most likely class is hidden. The classes below the gap are always hidden.

![Confusion matrix of the poses for 1,525 test photos. 94% of the flying birds, 85% of those in water, 85% of those on the ground, 88% of those in vegetation and 66% of those on a structure get the right answer. The largest confusion is that 16% of the birds on a structure are called in vegetation.](../../models/detector/evaluation/pose/pose-confusion.svg)

**Poses.** Of the 86 wrong answers, 35 confuse `on_structure` and `in_vegetation`, for example when a bird sits on a wire or fence in front of plants. Another 18 confuse `on_ground` and `in_water`. Many of these are borderline cases, such as waders on wet sand or in very shallow water.

![Confusion matrix of the habitats for 1,525 test photos. Open water is recognized in 87% of the photos, forest in 79%, shore and town or garden in 69%, open land in 60%, wetland in 51%, and rock or snow in 46%. Among these habitats, the largest confusions are open land called forest and wetland called open land, with 16% each, and wetland called open water with 12%.](../../models/detector/evaluation/pose/habitat-confusion.svg)

**Habitats.** The model mostly confuses habitats that blend into each other. The most common case is open land, which includes scrub, that is called `forest` (40 photos). Wetland is often called `open_land` or `open_water`. The plot only uses the labeler's first choice, but in the results above, the second choice also counts as right. This applies to 95 of the 233 answers that differ from the first choice, and to 19 of the 40 photos of open land that are called `forest`.

[`confusion.csv`](../../models/detector/evaluation/pose/confusion.csv) has the numbers of photos.

There are no training curves for the two classifiers, because we didn't log their loss. The habitat classifier is a logistic regression, fitted with L-BFGS in up to 100 iterations. The pose classifier has one hidden layer with 32 units, and was trained with AdamW, on about 12 times as many samples as there are training examples.

The detector itself wasn't trained again. Its existing nodes and weights are the same as in version 2.0.0, so `boxes`, `logits` and `directions` are bit-identical, and it takes about 0.5% longer to run. Beaker accepts files with and without the two new outputs, but builds from before they were added reject this one.

| File | Purpose |
|---|---|
| `features.py` | Run the detector on photos and store averages of its features over regions around the birds and over the photo |
| `pose_teacher.py` | Compute BioCLIP 2 features, which are used to add poses to unlabeled photos |
| `heads.json` | The features, the size and the thresholds of both heads |
| `heads.py`, `train_heads.py` | Train the heads, which takes a few minutes on a GPU |
| `add_heads.py` | Add the heads to an ONNX file that has already been quantized |
| `test_heads.py` | Check that the ONNX file and the training code compute the same probabilities |

```sh
# Compute the features. DATA is described in train_heads.py
python -I features.py --model bird-orientation-detector-v2.0.0.onnx --photos PHOTOS --out DATA/features/whole.npz

# Train the heads and add them to the detector
python train_heads.py DATA --out heads.npz
python add_heads.py --model bird-orientation-detector-v2.0.0.onnx --heads heads.npz \
    --name bird-orientation-detector-v2.1.0 --thresholds 0.5 0.42 0.36 0.25 --out DIR

# Compare the existing outputs and the run time of both files
python -I ../../models/detector/evaluation/pose/same.py --old bird-orientation-detector-v2.0.0.onnx \
    --new DIR/bird-orientation-detector-v2.1.0.onnx --photos PHOTOS
```

If you train a new detector, compute the features and train the heads again, because they only fit the weights that they were trained with.
