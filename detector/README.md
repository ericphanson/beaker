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
