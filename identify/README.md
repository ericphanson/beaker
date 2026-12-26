# Identify

Data, training, evaluation and export of the model behind `beaker identify`: which species is the
bird in this photo? Written for one rented GPU with 24 GB; `tools/pod.py` rents it.

| File | What it does |
|---|---|
| `table.py` | Chooses species and photos from iNaturalist's tables; splits them by observer |
| `pack.py` | Fetches the photos, finds the bird with `../detector`, packs the crops into one file |
| `data.py` | Decoding on the CPU, augmentation on the GPU |
| `model.py` | The picture network, the place network, and how their answers are combined |
| `train.py`, `place.py` | Train one and the other |
| `evaluate.py` | Fits temperature, weight of the place and thresholds on dev; scores the test photos |
| `export.py`, `check.py` | The ONNX files; the whole path from a full-size photo, on the CPU |
| `reference.py` | BioCLIP 2 on the same test photos, for comparison |

## Data

Photos and labels are [iNaturalist open data](https://github.com/inaturalist/inaturalist-open-data):
research-grade observations with a photo under CC0, CC BY or CC BY-NC. The photos keep their own
licences, so beaker does not redistribute them. English names are from
[iNaturalist's taxonomy](https://www.inaturalist.org/pages/developers).

A species needs 30 training photos. It gets at most 130, from as many observers, places and months as
there are. Of the observers, 12% are set aside for testing and 6% for every choice made on the
way ("dev"). Nobody's photos are in two splits, in the pictures or in the sightings.

There are two kinds of test and dev photos. `balanced` has up to 10 (dev: 6) of every species;
`natural` is a random draw from what people post, where common species dominate.
