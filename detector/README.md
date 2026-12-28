# Detector

This directory contains the training code for the model behind `beaker detect`, from data preparation to evaluation and ONNX export. The model is an RF-DETR Medium with four classes (bird, head, eye and beak) that also predicts the orientation of birds and heads. Training needs a GPU with 24 GB of memory. [`tools/pod.py`](../tools/pod.py) can rent one.

| File | Purpose |
|---|---|
| `pack.py` | Pack the photos and bounding boxes from all sources into two files per split |
| `teacher.py` | Fill gaps in the original labels: add heads, eyes and beaks, and mark unlabeled birds so that the loss ignores them |
| `data.py` | Augmentation and batches |
| `model.py` | The model, and a loss that ignores missing labels |
| `train.py` | Training loop |
| `metrics.py`, `evaluate.py` | Metrics on the test set |
| `export.py` | Export to ONNX. `tools/shrink.py` then quantizes the weights to 8 bits |

## Data

`pack.py --data DIR` expects these subdirectories:

| Directory | Source | Bird boxes |
|---|---|---|
| `cub/CUB_200_2011` | [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/) | by people, along with 15 keypoints |
| `inat17` | [iNaturalist 2017](https://github.com/visipedia/inat_comp/tree/master/2017): photos with small or several birds, and a sample of the others | by people |
| `openimages` | [Open Images V7](https://storage.googleapis.com/openimages/web/index.html): photos with several birds | by people |
| `inat-flocks`, `flocks-test` | iNaturalist open data: photos with several birds | proposed by two large detectors trained on COCO, then each box checked by an AI agent (Claude) |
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
| Other animals (iNaturalist, 2,000) | photos with a false positive | 87% | 19% | **1.8%** |
| Everyday scenes without birds (COCO, 3,000) | photos with a false positive | 92% | **0.2%** | 0.5% |
| Heads (CUB) | AP at IoU 0.5 | .874 | | **.981** |
| Eyes (CUB) | center within 0.1 head sizes | 67% | | **96%** |
| Beaks (CUB) | center within 0.1 head sizes | 58% | | **94%** |
| Orientation of the body (CUB) | median error | 3.6° | | **2.2°** |
| Orientation of the head (CUB) | median error | 4.1° | | **2.9°** |

[`evaluation/detector`](../evaluation/detector/RESULTS.md) tests the complete `beaker detect` command, including the rules that beaker applies to the output of the model, on photos from other datasets.

Notes:

- v1 was only trained on CUB-200-2011, which has mostly large birds and no photos without birds. This explains its poor results on the other sources.
- Small birds are difficult to detect. Of the birds that are shorter than 5% of the photo's side, v2 finds 68% in the flock photos and 36% in the COCO photos.
- At an input size of 704 pixels, v2 finds 5 percentage points more of the birds in flocks, but takes 1.5 times as long.
- The model is not good at deciding whether an eye is visible (AUC 0.69).
- iNaturalist 2017 is not split by photographer. 89% of the test photos are by people who also have photos in the training set. This doesn't seem to give v2 an unfair advantage: compared to the COCO weights, its AP is .042 higher on these photos, and .052 higher on the 829 photos by other people. However, the recall of v2 is 4 percentage points lower on the photos by other people.
- The boxes in the flock photos were proposed by detectors trained on COCO, which gives the COCO weights an advantage.

## Training

This takes about six hours on an RTX 4090, four of them for the last training run.

```sh
# Pack the data
python pack.py --data DIR --out DATA

# Train a first detector on the original labels
python train.py --data DATA --out warm --photos 107000 --sizes 448 512 576 640 704

# Train the teacher for heads, eyes and beaks, and add the missing labels
python teacher.py crops --data DATA
python train.py --data DATA --labels crops.parquet --out teacher --photos 250000 --sizes 384 448 512 --mosaic 0
python teacher.py label --data DATA --teacher teacher/final.pth

# Train the final model, starting from the first detector
python train.py --data DATA --labels train-parts.parquet --init warm/final.pth --out long \
    --photos 750000 --batch 20 --sizes 448 512 576 640 704

# Evaluate and export it
python evaluate.py --data DATA --dev train-parts.parquet --model v2=long/final.pth --out results.json
python export.py --checkpoint long/final.pth --out onnx --name NAME --thresholds BIRD HEAD EYE BEAK
../tools/shrink.py onnx/NAME.onnx --out onnx/NAME-small.onnx
```

`--photos` is the number of training samples, so the final run goes through the training set about 6.5 times.

**Thresholds.** The ONNX file of v2 contains thresholds that were chosen on photos similar to the training data. On other photos, thresholds of 0.5, 0.42, 0.36 and 0.25 [work better](../evaluation/detector/RESULTS.md), so beaker uses these instead. Pass them to `export.py` when you export a new model. To evaluate a model with the thresholds that beaker uses, pass them to `evaluate.py --thresholds`.

**Quantization.** Storing the weights in 8 bits reduces the file to a quarter of its size. The model is as fast as before, and its AP stays within .002 on every source. Doing the calculations in 8 bits as well would save 30% of the time on a CPU, but lower the AP by up to .004 and increase the error of the body orientation by 0.35°.

## Pose and habitat

Version 2.1.0 of the model has two more outputs. Both are probabilities, and they are computed from features that the network already had:

| Output | Shape | Classes |
|---|---|---|
| `pose` | [1, 300, 6], one row per query, like `boxes` | `flying`, `in_water`, `on_ground`, `in_vegetation`, `on_structure` (wire, post, roof, feeder and so on), `in_hand` |
| `habitat` | [1, 10], for the whole photo | `open_water`, `wetland`, `shore`, `forest`, `open_land`, `rock_or_snow`, `town_or_garden`, `sky`, `captive`, `no_scene` |

The metadata of the ONNX file lists the classes in this order (`beaker.pose`, `beaker.habitat`), the classes that should never be shown (`beaker.pose_hidden`, `beaker.habitat_hidden`), and the thresholds: 0.589 for a pose, 0.61 for `flying`, and 0.464 for a habitat. If the most likely class is hidden or its probability is below the threshold, don't show an answer. The labels use older names for some of the classes, which `heads.py` translates.

On the test photos, 90% of the birds get a pose and 94% of those are right. 75% of the photos get a habitat and 88% of those are right. The model is less reliable on photos from sites other than iNaturalist, where 84% of the poses shown are right. [`evaluation/pose`](../evaluation/pose/RESULTS.md) has the details.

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
python -I ../evaluation/pose/same.py --old bird-orientation-detector-v2.0.0.onnx \
    --new DIR/bird-orientation-detector-v2.1.0.onnx --photos PHOTOS
```

If you train a new detector, compute the features and train the heads again, because they only fit the weights that they were trained with.
