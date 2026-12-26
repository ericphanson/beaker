# Detector

Data, training, evaluation and export of the model behind `beaker detect`. Written for one rented
GPU with 24 GB; `tools/pod.py` rents it.

| File | What it does |
|---|---|
| `pack.py` | Packs photos and boxes from seven sources into two files |
| `teacher.py` | Fills in the parts and birds that people did not label |
| `data.py` | Augmentation and batches |
| `model.py` | RF-DETR with four classes, and a loss that skips what was not labelled |
| `train.py` | The training loop |
| `metrics.py`, `evaluate.py` | Scores on the test pack |
| `export.py` | The ONNX file; `tools/shrink.py` stores it in 8 bits |

## Data

`pack.py --data DIR` expects:

| Folder | From | Birds boxed by |
|---|---|---|
| `cub/CUB_200_2011` | [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/) | people, with 15 keypoints |
| `inat17` | [iNaturalist 2017](https://github.com/visipedia/inat_comp/tree/master/2017), photos with small or several birds and a sample of the rest | people |
| `openimages` | [Open Images V7](https://storage.googleapis.com/openimages/web/index.html), photos with several birds | people |
| `inat-flocks`, `flocks-test` | iNaturalist open data, photos with several birds | two large COCO detectors and a check of each box |
| `coco` | [COCO 2017](https://cocodataset.org) | people |
| `nonbirds-train`, `nonbirds-test` | iNaturalist open data, photos of anything but birds | nothing to box |

The photos keep their own licences and several sources are for non-commercial research only, so
beaker does not redistribute them.

`train.parquet` has 117,067 photos, 41,994 of them without a bird. 2,282 of them are set aside to choose
thresholds ("dev"). The test pack uses the datasets' own test or validation photos.

Only CUB has heads, eyes and beaks. A parts detector trained on close-ups of its birds (the "teacher")
marks them on the other photos: 122,000 heads, 53,000 eyes and 39,000 beaks that it is sure of. Where
it is unsure, that part is not taught. Where COCO's largest RF-DETR sees a bird that nobody labelled,
neither "bird" nor "no bird" is taught.

## Results

The test pack, at 576 pixels. v2 has the thresholds that beaker uses: 0.5 for birds, 0.42 for heads, 0.36 for
eyes and 0.25 for beaks. The other two have those that are best for them on the dev photos.
AP is COCO's average precision over box overlaps from 0.5 to 0.95.

| | | v1 (August 2025) | RF-DETR's COCO weights | **v2** |
|---|---|---|---|---|
| One large bird (CUB, 3,000 photos) | AP | .897 | .883 | **.927** |
| Field photos (iNaturalist 2017, 3,000) | AP | .334 | .634 | **.676** |
| | birds found | 62% | 90% | **92%** |
| Everyday scenes (COCO, 125) | AP | .156 | **.478** | .476 |
| | birds found | 29% | 62% | **63%** |
| Flocks (iNaturalist, 719) | AP | .124 | .574 | **.625** |
| | birds found | 23% | 52% | **76%** |
| Photos of other animals (2,000) | with a "bird" | 87% | 19% | **1.8%** |
| Everyday scenes without birds (COCO, 3,000) | with a "bird" | 92% | **0.2%** | 0.5% |
| Heads (CUB) | AP50 | .874 | | **.981** |
| Eyes (CUB) | centre within 0.1 head | 67% | | **96%** |
| Beaks (CUB) | centre within 0.1 head | 58% | | **94%** |
| Direction of the body (CUB) | median error | 3.6° | | **2.2°** |
| Direction of the head (CUB) | median error | 4.1° | | **2.9°** |

- v1 was trained on CUB alone, so it had never seen a small bird or a photo without one.
- iNaturalist 2017 does not separate photographers: 89% of its test photos are by people who are in
  the training photos too. That does not flatter v2: against the COCO weights it gains .042 in AP on
  their photos, and .052 on those of the 829 by others. It finds 4 fewer of 100 birds of the latter.
- The boxes of the flock photos were proposed by COCO detectors, which favours the COCO weights.
- At 704 pixels v2 finds 5 more of 100 flock birds, in 1.5 times the time.
- Of birds shorter than 5% of the photo's side, it finds 68% in the flock photos and 36% in COCO.
- Whether an eye is visible is still a weak point: AUC .69.

## Run

About six hours on an RTX 4090, of which the long run takes four.

```sh
python pack.py --data DIR --out DATA
python train.py --data DATA --out warm --photos 107000 --sizes 448 512 576 640 704
python teacher.py crops --data DATA
python train.py --data DATA --labels crops.parquet --out teacher --photos 250000 --sizes 384 448 512 --mosaic 0
python teacher.py label --data DATA --teacher teacher/final.pth
python train.py --data DATA --labels train-parts.parquet --init warm/final.pth --out long \
    --photos 750000 --batch 20 --sizes 448 512 576 640 704
python evaluate.py --data DATA --dev train-parts.parquet --model v2=long/final.pth --out results.json
python export.py --checkpoint long/final.pth --out onnx --name NAME --thresholds BIRD HEAD EYE BEAK
../tools/shrink.py onnx/NAME.onnx --out onnx/NAME-small.onnx
```

The export's own thresholds of v2 were chosen on photos like those it was trained with. On others 0.5, 0.42,
0.36 and 0.25 do [better](../evaluation/detector/RESULTS.md), so beaker uses these. Give them to the next
export, and to `evaluate.py --thresholds` to score a model as beaker runs it.

The 8-bit file is a quarter of the size, as fast, and within .002 of the AP of the full one on every
source. Calculating in 8 bits too would save 30% of the time on a CPU, but costs up to .004 in AP and
0.35° in the direction of the body.
