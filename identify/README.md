# Identify

Data, training, evaluation and export of the model behind `beaker identify`: which species is the
bird in this photo? Written for one rented GPU with 24 GB; `tools/pod.py` rents it.

| File | What it does |
|---|---|
| `table.py` | Chooses species and photos from iNaturalist's tables; splits them by observer |
| `names.py` | The English names that iNaturalist shows by default |
| `pack.py` | Fetches the photos, finds the bird with `../detector`, packs the crops into one file |
| `data.py` | Decoding on the CPU, augmentation on the GPU |
| `model.py` | The picture network, the place network, and how their answers are combined |
| `train.py`, `place.py` | Train one and the other |
| `evaluate.py` | Fits temperature, weight of the place and thresholds on dev; scores the test photos |
| `export.py`, `check.py` | The ONNX file; the whole path from a full-size photo, on the CPU |
| `reference.py` | BioCLIP 2 on the same test photos, for comparison |
| `test_identify.py` | Checks of the parts that would be wrong without looking wrong |

## Data

Photos and labels are [iNaturalist open data](https://github.com/inaturalist/inaturalist-open-data):
research-grade observations with a photo under CC0, CC BY or CC BY-NC. The photos keep their own
licences, so beaker does not redistribute them. English names are the ones that iNaturalist shows.

A species needs 30 training photos. It gets at most 130, from as many observers, places and months as
there are. Of the observers, 12% are set aside for testing and 6% for every choice made on the
way ("dev"). Nobody's photos are in two splits, in the pictures or in the sightings.

Three kinds of photos are scored. `balanced` has up to 10 (dev: 6) of every species; `natural` is a
random draw from what people post, where common species dominate; `unlisted` shows species with too
few photos to be learnt.

`pack.py` keeps the bird that covers most of the photo and that the detector is sure of. A photo
without a box is dropped: beaker would not get that far either.

## Model

- **Picture**: DINOv2 ViT-S/14 with registers (Apache-2.0), all layers trained, 336 px.
- **Place**: a small network from latitude, longitude and day of the year to the share each species
  has of the sightings there, trained on 29 million research-grade observations.
- **Answer**: `softmax(picture / temperature + weight * log(place))`. A part of the place's
  probability is spread over all species, so no place rules a species out. If the place is unknown,
  the place network gives how often a species is reported at all, and that counts for less.

Genus and family probabilities are sums over their species.

## Run

```sh
B=https://inaturalist-open-data.s3.amazonaws.com
for f in taxa observations photos; do curl -o tables/$f.csv.gz $B/$f.csv.gz; done   # 35 GB
python table.py --tables tables --out data
python names.py --data data
python pack.py --photos data/photos.parquet --detector DETECTOR.pth --out data      # 30 minutes
python place.py --data data --out place.pth
M=vit_small_patch14_reg4_dinov2.lvd142m
python train.py --data data --out main --model $M --photos 9000000 --batch 384
python train.py --data data --out fine --model $M --init main/final.pth --side 336 \
    --photos 1900000 --batch 160 --lr 3e-4 --warmup 300
python evaluate.py --data data --picture fine/final.pth --place place.pth --out eval
python export.py --data data --picture fine/final.pth --place place.pth \
    --answer eval/answer.pt --out bird-species-32-bit.onnx
../tools/shrink.py bird-species-32-bit.onnx --out bird-species.onnx
```

## The ONNX file

| | Name | Shape | |
|---|---|---|---|
| in | `photo` | birds, 3, 336, 336 | RGB, `(value / 255 - mean) / std` |
| in | `place` | birds, 3 | latitude, longitude, day of the year (1 to 366); NaN where unknown |
| out | `species` | birds, 7306 | probabilities that sum to 1, in the order of `beaker.species` |

NaN in the day alone is fine. NaN in the latitude or longitude means that the place is unknown, and
the day is then ignored.

The crop: a square around the middle of the bird's box, `1 + 2 * crop_margin` times as wide as the
box's longer side, filled with `pad_rgb` where it leaves the photo, then shrunk with an antialiased
bilinear filter (`crop` in `check.py`).

| Metadata, all with the prefix `beaker.` | |
|---|---|
| `name`, `version`, `license`, `attribution` | |
| `input_size`, `crop_margin`, `pad_rgb`, `mean`, `std` | How to make the input |
| `species` | A line for each output: scientific name, English name, family, with tabs in between. The genus is the first word of the scientific name |
| `genus`, `family` | A line for each: scientific name, tab, English name (may be empty) |
| `thresholds_90`, `_95`, `_98` | Least probability to name a species, a genus, a family, if the place is unknown |
| `thresholds_90_place`, `_95_place`, `_98_place` | The same if the place is known |
| `temperature`, `place_weight`, `place_floor` | Already applied inside the file; for the record. The first number is for an unknown place |

To answer, take the best species; if its probability is below the first threshold, add up the
probabilities by genus and compare the best with the second; then by family with the third; or else
say "bird".
