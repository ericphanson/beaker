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
few photos to be learnt, by anyone.

`pack.py` keeps the bird that covers most of the photo and that the detector is sure of. A photo
without a box is dropped: beaker would not get that far either.

## Model

- **Picture**: DINOv2 ViT-S/14 with registers (Apache-2.0), all layers trained, 336 px.
- **Place**: a small network from latitude, longitude and day of the year to the share each species
  has of the sightings there, trained on 29 million research-grade observations. The right species is
  among its first 100 of 7,306 for 92% of the dev sightings, and for 43% if the place is unknown.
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
python train.py --data data --out main --model $M --photos 9000000 --batch 384 --warmup 1000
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

`thresholds_95_place` has a 1 for the genus: among the few photos left over by the species, no
confidence reaches 95%, so the genus is never named.

## Families

The library has a table of the families, [`families.txt`](../beaker/src/families.txt), so that beaker can group and sort
birds without opening the model: 7,306 species in 237 families, in taxonomic sequence.
[`tools/families.py`](../tools/families.py) makes it from the list of species in the ONNX file. If a new model has
other species, run it again:

```sh
curl -O https://cran.r-project.org/src/contrib/avilistr_0.0.1.tar.gz
../tools/families.py make --model bird-species.onnx --avilist avilistr_0.0.1.tar.gz
../tools/families.py check
```

**Source**: families, orders and sequence follow [AviList v2025](https://doi.org/10.2173/avilist.v2025) of 11 June 2025, the
checklist in which IOC, Clements and BirdLife were merged. It is licensed under CC BY 4.0, which [NOTICE](../NOTICE)
mentions. The script reads it from the R package avilistr 0.0.1. AviList v2025b of June 2026, with a few
corrections, is not included.

**Names**: species keep the names that the model gives them, which are iNaturalist's. AviList has 7,230 of the
7,306 under the same name. The other 76 are subspecies there, or have another spelling or genus, and the script lists how it
matched each of them. English family names are iNaturalist's as well, so that a family has the same name everywhere in beaker.
AviList's names are used for families of a single species ("Osprey" instead of "Ospreys"), and for those that differ below.

**Where taxonomies disagree**: the family is the same as in the model, and therefore iNaturalist, for all but five species.
We also compared a random sample of 200 species with the IOC World Bird List 15.2 (13 December 2026, on ChecklistBank).
Family and order are the same for 196 of them.

| Species | In the table | Elsewhere |
|---|---|---|
| *Spindalis* (4 species) | Spindalidae | Phaenicophilidae (iNaturalist) |
| *Nesospingus speculiferus* | Nesospingidae | Phaenicophilidae (iNaturalist) |
| *Alcippe nipalensis* | Leiothrichidae | Alcippeidae (IOC) |
| *Brachygalba salmoni*, *Notharchus hyperrhynchus*, *Notharchus tectus* | order Galbuliformes | order Piciformes (IOC) |

The same differences apply to the other species of *Alcippe*, and to all jacamars and puffbirds.

## Results

All numbers are from [`results/`](results), on photos of observers that neither training nor dev
has seen, cropped by the detector. The place is where and on which day the photo was taken.

| Test photos | | Species | In the first 5 | Genus | Family |
|---|---|---|---|---|---|
| balanced, 63,391 | without place | 87.2% | 96.2% | 94.5% | 97.0% |
| | with place | 92.8% | 98.0% | 96.3% | 98.0% |
| natural, 19,344 | without place | 87.3% | 95.8% | 93.4% | 96.4% |
| | with place | 93.6% | 97.7% | 95.4% | 97.4% |

| Species, balanced | Without place | With place |
|---|---|---|
| 30 to 100 observations worldwide | 81.7% | 86.3% |
| 100 to 300 | 88.8% | 93.2% |
| 300 to 1000 | 88.8% | 94.1% |
| 1000 to 10,000 | 86.9% | 93.9% |
| more | 87.1% | 92.9% |

What beaker would say, natural photos. "Right" is the share of the answers of that kind:

| Thresholds | Species | right | Genus | right | Family | right | Only "bird" |
|---|---|---|---|---|---|---|---|
| 90 | 95.8% | 90.2% | 0.5% | 89.5% | 0.9% | 94.2% | 2.8% |
| 95 | 85.2% | 94.9% | 6.5% | 95.8% | 2.4% | 95.1% | 5.9% |
| 98 | 69.6% | 98.0% | 13.6% | 98.1% | 4.8% | 98.5% | 11.9% |
| 90, with place | 100% | 93.5% | | | | | 0.0% |
| 95, with place | 97.1% | 95.3% | | | 0.7% | 97.1% | 2.2% |
| 98, with place | 85.2% | 98.3% | 3.8% | 97.6% | 2.6% | 97.8% | 8.4% |

On balanced photos the thresholds hold to within 0.4 points.

**A species that has no label** (8,956 photos of 3,356 species) gets a wrong species name in 54%, 26%
and 9% of the photos with the thresholds 90, 95 and 98, and in 99%, 43% and 11% if the place is known.

**For comparison**, [BioCLIP 2](https://huggingface.co/imageomics/bioclip-2) (304 million parameters)
names 69.9% of the balanced and 84.6% of the natural crops, zero-shot with the same list of species and
no place. That is what a much larger model does without training for the task, not a contest: ours was
trained on these species, and BioCLIP 2 may have seen the test photos in its training.

**The file**: 8-bit weights change the best species in 4 of 1000 natural photos and the accuracy by one
photo ([`check.json`](results/check.json); its times are from a busy machine). A bird takes 62 ms with
four threads and 212 ms with one on a Ryzen 9 7950X. The whole path from the full-size photo is no worse
than the packed crops: 88.6% against 86.6% on 1000 photos without place, 93.8% against 93.6% with it.

## What the choices rest on

All on dev photos.

- DINOv2 ViT-S beat ConvNeXt-Tiny (ImageNet-22k) by 83.6% to 82.6% after 650,000 photos of 1,133
  species.
- 336 px instead of 224 px: 87.5% became 88.4% (balanced, without the place network), for twice the
  time per bird.
- Margins from 0 to 20% of the box score within about 0.4 points of each other.
- Weighing species by how often they are reported lifts natural photos of an unknown place from 82.3%
  to 87.5% and costs balanced ones 0.9 points.
- With a known place, the fitted weight is within 0.2 points of the best one for either kind.
- 8-bit calculations (ONNX Runtime's dynamic quantisation) were 1.7 times faster on an earlier
  checkpoint, but moved the confidences nine times as much as 8-bit storage does.

## What the numbers cannot tell

- iNaturalist's labels are votes, and one label stands for the whole photo. Of 48 confident
  "mistakes" on natural photos, about 18 were clearly right about the bird in the crop: the label
  meant another bird in the photo. With one bird in the photo and a known place, 95.8% of the natural
  photos are right; with five or more, 76.1%.
- The place helps to agree with iNaturalist partly because its users know the place too. It hurts
  where it misleads: with the places of the dev photos shuffled, accuracy is 85% (balanced) and 79%
  (natural), below the 87.5% without a place. Some island species lose against their common relatives.
- Research-grade photos show birds that people could name. Blurred, distant or odd birds are rarer
  here than on a memory card. A bird smaller than 60 px is right in 55% without and 74% with the place.
- 3% of the test photos have no box and are not counted.
- Pets and poultry are hardly in the data: iNaturalist's research grade leaves out captive birds.
- 7,306 species are about two thirds of the world's birds.
