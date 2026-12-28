# Species model

This directory contains the training code for the model behind `beaker identify`, from data preparation to evaluation and ONNX export. The model combines an image classifier with a second network that predicts which species are likely at the location and time of year where the photo was taken. Training needs a GPU with 24 GB of memory. [`tools/pod.py`](../tools/pod.py) can rent one.

| File | Purpose |
|---|---|
| `table.py` | Select species and photos from the iNaturalist tables, and split them by observer |
| `names.py` | Look up the English names that iNaturalist shows by default |
| `pack.py` | Download the photos, detect the birds with `../detector`, and pack the crops into one file |
| `data.py` | Image decoding on the CPU, augmentation on the GPU |
| `model.py` | The image network, the location network, and how their outputs are combined |
| `train.py`, `place.py` | Train the image network and the location network |
| `evaluate.py` | Choose the temperature, the weight of the location and the thresholds on the validation set, and compute the metrics on the test set |
| `export.py`, `check.py` | Export to ONNX, and check the complete pipeline on full-size photos on the CPU |
| `reference.py` | Evaluate BioCLIP 2 on the same test photos, for comparison |
| `test_identify.py` | Tests for errors that would otherwise go unnoticed |

## Data

The photos and labels are from the [iNaturalist open data](https://github.com/inaturalist/inaturalist-open-data). We use research-grade observations with a photo that is licensed under CC0, CC BY or CC BY-NC. The photos remain under their own licenses, so beaker does not redistribute them.

The model covers the 7,306 bird species that have at least 30 training photos. We use up to 130 photos per species, from as many observers, places and months as possible.

The data is split by observer: 12% of the observers are in the test set, and 6% are in the validation set ("dev" in the scripts), which we used for all choices. No observer is in more than one split. This also applies to the observations that the location network was trained on.

There are three sets of test photos:

- `natural` is a random sample of what people upload to iNaturalist, so common species dominate.
- `balanced` has up to 10 photos of every species (up to 6 in the validation set).
- `unlisted` has photos of species with too few photos for training, to test what happens with unknown species.

`pack.py` crops the main bird of each photo, which it selects by size and by the confidence of the detector. Photos in which it doesn't detect a bird are dropped, since `beaker identify` couldn't process them either.

## Model

- **Image network:** DINOv2 ViT-S/14 with registers (Apache-2.0), finetuned in all layers, with an input size of 336 px.
- **Location network:** A small network that takes the latitude, longitude and day of the year, and predicts which fraction of the observations at that place and time belongs to each species. It was trained on 29 million research-grade observations. For 92% of the observations in the validation set, the correct species is among its top 100 of 7,306. Without a location, that is only the case for 43%.
- **Combination:** `softmax(image / temperature + weight * log(location))`. A part of the probability from the location network is spread evenly over all species, so that no species is ruled out because of the location. If the location is unknown, the location network returns how common each species is overall, which gets a lower weight.

The probability of a genus or family is the sum of the probabilities of its species.

## Results

All numbers are from [`results/`](results). The photos are by observers who are not in the training or validation set, and were cropped by the detector. "With location" means that the model gets the place and the date of the photo.

| Test photos | | Species | Species in top 5 | Genus | Family |
|---|---|---|---|---|---|
| natural (19,344) | without location | 87.3% | 95.8% | 93.4% | 96.4% |
| | with location | 93.6% | 97.7% | 95.4% | 97.4% |
| balanced (63,391) | without location | 87.2% | 96.2% | 94.5% | 97.0% |
| | with location | 92.8% | 98.0% | 96.3% | 98.0% |

The accuracy is lowest for species with few observations:

| Observations worldwide (balanced photos) | Without location | With location |
|---|---|---|
| 30 to 100 | 81.7% | 86.3% |
| 100 to 300 | 88.8% | 93.2% |
| 300 to 1,000 | 88.8% | 94.1% |
| 1,000 to 10,000 | 86.9% | 93.9% |
| more than 10,000 | 87.1% | 92.9% |

### Confidence thresholds

Beaker only reports a species if its probability is above a threshold, and otherwise tries the genus and then the family. The thresholds were chosen on the validation set so that 90%, 95% or 98% of the answers are correct. This table shows how often each rank is reported for the natural test photos, and how many of these answers are correct:

| Target accuracy | Species | correct | Genus | correct | Family | correct | Only "bird" |
|---|---|---|---|---|---|---|---|
| 90%, without location | 95.8% | 90.2% | 0.5% | 89.5% | 0.9% | 94.2% | 2.8% |
| 95%, without location | 85.2% | 94.9% | 6.5% | 95.8% | 2.4% | 95.1% | 5.9% |
| 98%, without location | 69.6% | 98.0% | 13.6% | 98.1% | 4.8% | 98.5% | 11.9% |
| 90%, with location | 100% | 93.5% | | | | | 0.0% |
| 95%, with location | 97.1% | 95.3% | | | 0.7% | 97.1% | 2.2% |
| 98%, with location | 85.2% | 98.3% | 3.8% | 97.6% | 2.6% | 97.8% | 8.4% |

On the balanced photos, the accuracy is within 0.4 percentage points of the target.

**Unknown species.** We also tested 8,956 photos of 3,356 species that the model doesn't cover. Any species that it reports for them is wrong. This table shows how often that happens:

| Target accuracy | Without location | With location |
|---|---|---|
| 90% | 54% | 99% |
| 95% | 26% | 43% |
| 98% (default) | 9% | 11% |

### Comparison with BioCLIP 2

[BioCLIP 2](https://huggingface.co/imageomics/bioclip-2) is a much larger model (304 million parameters) for all kinds of organisms. Used zero-shot with the same list of species and without a location, it identifies 84.6% of the natural and 69.9% of the balanced crops correctly. This is not a fair comparison in either direction: our model was trained on exactly these species, while BioCLIP 2 may have seen some of the test photos during its training.

### The exported model

Storing the weights with 8 bits hardly affects the results. Out of 1,000 natural photos, the most likely species changed for 4, and the number of correct answers changed by one ([`check.json`](results/check.json); the timings in that file are from a busy machine). On a Ryzen 9 7950X, one bird takes 62 ms with four threads and 212 ms with one.

The complete pipeline, which starts from the full-size photo, is at least as accurate as the packed crops. On 1,000 photos, the accuracy is 88.6% compared to 86.6% without a location, and 93.8% compared to 93.6% with one.

### Design choices

We made these comparisons on the validation set:

- DINOv2 ViT-S was better than ConvNeXt-Tiny pretrained on ImageNet-22k, with an accuracy of 83.6% compared to 82.6% after training on 650,000 photos of 1,133 species.
- An input size of 336 px instead of 224 px increases the accuracy from 87.5% to 88.4% (balanced photos, without the location network), but doubles the time per bird.
- The margin around the bird hardly matters. Margins from 0 to 20% of the bounding box are within about 0.4 percentage points of each other.
- If the location is unknown, taking into account how common each species is increases the accuracy on natural photos from 82.3% to 87.5%, and lowers it by 0.9 percentage points on balanced photos.
- If the location is known, the weight we chose is within 0.2 percentage points of the optimum for both kinds of photos.
- Doing the calculations in 8 bits as well (dynamic quantization in ONNX Runtime) was 1.7 times faster on an earlier checkpoint, but changed the confidences nine times as much as storing the weights in 8 bits.

## Limitations

- **The labels are not perfect.** iNaturalist users vote on the species, and there is one label for the whole photo. We looked at 48 natural photos in which the model was confident but disagreed with the label. In about 18 of them, the model was clearly right about the bird in the crop, and the label referred to another bird in the photo. With a known location, the accuracy on natural photos is 95.8% if there is only one bird in the photo, and 76.1% if there are five or more.
- **The benefit of the location may be overestimated**, because iNaturalist users also know the location when they identify a bird.
- **The location can also be misleading.** Some species that only live on islands are mistaken for common relatives. A wrong location is worse than none: if we randomly swap the locations of the validation photos, the accuracy drops to 85% (balanced) and 79% (natural), compared to 87.5% without a location.
- **Research-grade photos are easier than average.** They show birds that people were able to identify, so there are fewer blurry, distant or unusual birds than among the photos that you would take on a typical day. For birds smaller than 60 px, the accuracy is 55% without and 74% with a location.
- 3% of the test photos are not included in the results because the detector found no bird in them.
- There are hardly any pets or poultry in the data, because iNaturalist excludes captive animals from research grade.
- 7,306 species are only about two thirds of all bird species.

## ONNX file

| | Name | Shape | Contents |
|---|---|---|---|
| Input | `photo` | birds, 3, 336, 336 | RGB image, normalized as `(value / 255 - mean) / std` |
| Input | `place` | birds, 3 | latitude, longitude, and day of the year (1 to 366). NaN if unknown |
| Output | `species` | birds, 7306 | probabilities that add up to 1, in the order of the `beaker.species` metadata |

If only the day is NaN, the model still uses the location. If the latitude or longitude is NaN, the model ignores the day as well.

The input image is a square crop centered on the bounding box of the bird. Its side is `1 + 2 * crop_margin` times the longer side of the box. Areas outside the photo are filled with `pad_rgb`. The crop is then resized with an antialiased bilinear filter (see `crop` in `check.py`).

The file contains the following metadata. All keys start with `beaker.`:

| Key | Contents |
|---|---|
| `name`, `version`, `license`, `attribution` | |
| `input_size`, `crop_margin`, `pad_rgb`, `mean`, `std` | How to prepare the input image |
| `species` | One line per output: scientific name, English name and family, separated by tabs. The first word of the scientific name is the genus |
| `genus`, `family` | One line per genus or family: scientific name and English name, separated by a tab. The English name can be empty |
| `thresholds_90`, `thresholds_95`, `thresholds_98` | Minimum probabilities for reporting a species, genus or family if the location is unknown |
| `thresholds_90_place`, `thresholds_95_place`, `thresholds_98_place` | The same if the location is known |
| `temperature`, `place_weight`, `place_floor` | Parameters that are already applied inside the model, for information only. The first value of each is for an unknown location |

To decide which name to report, start with the most likely species. If its probability is below the first threshold, add up the probabilities by genus and compare the highest sum with the second threshold. If that is also too low, do the same for the families with the third threshold. If that fails as well, the answer is just "bird".

Note that the genus threshold in `thresholds_95_place` is 1, which means that beaker never reports a genus at this setting. If the location is known, only about 3% of the photos are below the species threshold, and for these photos, no genus threshold reaches an accuracy of 95%.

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

## Training

```sh
# Download the iNaturalist tables (35 GB)
B=https://inaturalist-open-data.s3.amazonaws.com
for f in taxa observations photos; do curl -o tables/$f.csv.gz $B/$f.csv.gz; done

# Prepare the data (the last step takes about 30 minutes)
python table.py --tables tables --out data
python names.py --data data
python pack.py --photos data/photos.parquet --detector DETECTOR.pth --out data

# Train the location network, and the image network first at 224 px and then at 336 px
python place.py --data data --out place.pth
M=vit_small_patch14_reg4_dinov2.lvd142m
python train.py --data data --out main --model $M --photos 9000000 --batch 384 --warmup 1000
python train.py --data data --out fine --model $M --init main/final.pth --side 336 \
    --photos 1900000 --batch 160 --lr 3e-4 --warmup 300

# Evaluate and export
python evaluate.py --data data --picture fine/final.pth --place place.pth --out eval
python export.py --data data --picture fine/final.pth --place place.pth \
    --answer eval/answer.pt --out bird-species-32-bit.onnx
../tools/shrink.py bird-species-32-bit.onnx --out bird-species.onnx
```
