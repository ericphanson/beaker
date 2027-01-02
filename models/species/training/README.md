# Species model

This directory contains the training code for the models behind `beaker identify`, from data preparation to evaluation and ONNX export. There are two versions. Most of this page is about version 1, which beaker 0.7 used. Since version 0.8, beaker has used version 2, a [smaller model](#small-model) that learned from it.

Both combine an image classifier with a second network that predicts which species are likely at the location and time of year where the photo was taken. Training needs a GPU with 24 GB of memory. [`tools/pod.py`](../../../tools/pod.py) can rent one. [models/README.md](../../README.md) has a summary, along with those of beaker's other models.

| File | Purpose |
|---|---|
| `table.py` | Select species and photos from the iNaturalist tables, and split them by observer |
| `names.py` | Look up the English names that iNaturalist shows by default |
| `pack.py` | Download the photos, detect the birds with version 2 of the detector (`../../../archive/detector_v2`), and pack the crops into one file |
| `data.py` | Image decoding on the CPU, augmentation on the GPU |
| `model.py` | The image network, the location network, and how their outputs are combined |
| `train.py`, `place.py` | Train the image network and the location network |
| `evaluate.py` | Choose the temperature, the weight of the location and the thresholds on the validation set, and compute the metrics on the test set |
| `export.py`, `check.py` | Export to ONNX, and check the complete pipeline on full-size photos on the CPU |
| `reference.py` | Evaluate BioCLIP 2 on the same test photos, for comparison |
| `curves.py` | Compute the accuracy at every confidence threshold from the output of `evaluate.py` |
| `more.py`, `distill.py`, `rebalance.py`, `unknown.py`, `compare.py` | Select more photos for the [small model](#small-model), train it, correct it for rare species, raise its thresholds, and compare it with version 1 |
| `traits.py`, `traits_moves.csv`, `traits_photos.csv` | Make the [table with the size of each species and how it lives](#size-and-way-of-life), and test it |
| `test_identify.py` | Tests for errors that would otherwise go unnoticed |
| `results/` | Test results and the parts of the training logs that we still have, which [`tools/plots.py`](../../../tools/plots.py) uses for the plots on this page |

## Data

The photos and labels are from the [iNaturalist open data](https://github.com/inaturalist/inaturalist-open-data). We use research-grade observations with a photo that is licensed under CC0, CC BY or CC BY-NC. The photos remain under their own licenses, so beaker does not redistribute them.

The model covers the 7,306 bird species for which we selected at least 30 training photos. Some of them have fewer, because the detector didn't find the bird in every photo. We use up to 130 photos per species, from as many observers, places and months as possible.

The data is split by observer: 12% of the observers are in the test set, and 6% are in the validation set ("dev" in the scripts), which we used for all choices. No observer is in more than one split. This also applies to the observations that the location network was trained on, but not to the photos of species that the model doesn't cover (`unlisted`): 7,530 of these 9,335 photos are by observers who also have training photos.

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

These are the results of version 1. Those of [version 2](#small-model) are slightly better. All numbers are from [`results/`](results). The photos are by observers who are not in the training or validation set, and were cropped by the detector. "With location" means that the model gets the place and the date of the photo.

| Test photos | | Species | Species in top 5 | Genus | Family |
|---|---|---|---|---|---|
| natural (19,344) | without location | 87.3% | 95.8% | 93.4% | 96.4% |
| | with location | 93.6% | 97.7% | 95.4% | 97.4% |
| balanced (63,391) | without location | 87.2% | 96.2% | 94.5% | 97.0% |
| | with location | 92.8% | 98.0% | 96.3% | 98.0% |

![Dot plot of the accuracy in different groups of photos, without and with location. For birds under 60 pixels, it is 55.1% and 73.9%, and for birds of 480 pixels or more, 90.4% and 94.6%. With one bird in the photo, it is 88.5% and 93.8%, and with five or more, 62.2% and 72.3%. For species with 30 to 100 observations, it is 81.7% and 86.3%, and for species with more, 86.9 to 88.8% and 92.9 to 94.1%.](../evaluation/species-difficulty.svg)

Small birds and flocks are the most difficult, and the location helps the most with small birds. The number of observations of a species matters less: only species with fewer than 100 observations have a clearly lower accuracy. The plot shows the balanced photos. The size of the bird is measured in the photo as we downloaded it from iNaturalist, where the longer side has at most 1,024 pixels.

### Confidence

![Left: accuracy against confidence in steps of 10 percentage points. All points are within 8 points of the diagonal, on which the confidence equals the accuracy. Right: how often each confidence occurs. It is 90% or more for 69% of the photos without location and for 84% with location.](../evaluation/species-confidence.svg)

The confidence of a species is a good estimate of the probability that it is correct. For example, for natural test photos with a confidence between 70% and 80%, the species is correct in 79% of the cases without and 81% with a location. The average difference between confidence and accuracy is 0.8 percentage points without and 1.2 with a location (`calibration_error` in [`results.json`](results/results.json)). The left plot leaves out confidences below 10%, which only 31 photos have without and 16 with a location.

This is only true for species that the model covers. For other species, any species name is wrong, but the confidence is still 90% or more in about 10% of the photos.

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

On the balanced photos, the accuracy of the species names is within 0.4 percentage points of the target, except for the target of 90% with a location. In that case, beaker reports a species for every photo, and 92.8% of them are correct.

**Unknown species.** We also tested 8,956 photos of 3,356 species that the model doesn't cover. Any species that it reports for them is wrong. This table shows how often that happens:

| Target accuracy | Without location | With location |
|---|---|---|
| 90% | 54% | 99% |
| 95% | 26% | 43% |
| 98% (default) | 9% | 11% |

![Left: the more photos get a species name, the fewer of the names are correct. Without location, 98% of the names are correct if 70% of the photos get one, and 87% if all of them do. With location, 98% are correct if 85% of the photos get a name, and 94% if all do. Right: the share of photos of species that the model doesn't cover that get a wrong species name. It increases from about 10% at the default setting to 54% at the 90% setting without location, and to 99% with location.](../evaluation/species-thresholds.svg)

The curves show what happens at other thresholds for the species, and the dots are the targets of 90%, 95% and 98%. `--accuracy` only offers the last two, because with a location, a target of 90% gives a species name to almost every photo of an unknown species. The horizontal axis is the same in both plots, namely how many of the natural test photos get a species name. The left plot shows how many of these names are correct, and the right one how many of the photos of unknown species also get a name, which is always wrong. Note that the vertical axis of the left plot starts at 86%. If beaker knows the location, it makes fewer errors of both kinds for the same number of names.

[`curves.py`](curves.py) computes the data for the last two plots, [`results/curves.csv`](results/curves.csv), from the test photos. The thresholds themselves were chosen on the validation set.

### Comparison with BioCLIP 2

[BioCLIP 2](https://huggingface.co/imageomics/bioclip-2) is a much larger model (304 million parameters) for all kinds of organisms. Used zero-shot with the same list of species and without a location, it identifies 84.6% of the natural and 69.9% of the balanced crops correctly. This is not a fair comparison in either direction: our model was trained on exactly these species, while BioCLIP 2 may have seen some of the test photos during its training.

### The exported model

Storing the weights with 8 bits hardly affects the results. Out of 1,000 natural photos, the most likely species changed for 4, and the number of correct answers changed by one ([`check.json`](results/check.json); the timings in that file are from a busy machine). On a Ryzen 9 7950X, one bird takes 62 ms with four threads and 212 ms with one.

The complete pipeline, which starts from the full-size photo, is at least as accurate as the packed crops. On 1,000 photos, the accuracy is 88.6% compared to 86.6% without a location, and 93.8% compared to 93.6% with one.

### Design choices

We made these comparisons on the validation set, except for the last one, which used 400 test photos. [How the species model was trained](decisions-v1.md) explains these decisions, and what we didn't compare.

- DINOv2 ViT-S was better than ConvNeXt-Tiny pretrained on ImageNet-22k, with an accuracy of 83.6% compared to 82.6% after training on 650,000 photos of 1,133 species.
- Continuing the training with an input size of 336 px instead of 224 px increased the accuracy from 87.5% to 88.4% (balanced photos, without the location network). The larger input doubles the time per bird.
- The margin around the bird hardly matters. Margins from 0 to 20% of the bounding box are within about 0.4 percentage points of each other.
- If the location is unknown, taking into account how common each species is increases the accuracy on natural photos from 82.3% to 87.5%, and lowers it by 0.9 percentage points on balanced photos.
- If the location is known, the weight we chose is within 0.2 percentage points of the optimum for both kinds of photos.
- Doing the calculations in 8 bits as well (dynamic quantization in ONNX Runtime) was 1.7 times faster with half-trained weights, but changed the confidences nine times as much as storing the weights in 8 bits.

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
| Input | `photo` | birds, 3, `input_size`, `input_size` | RGB image, normalized as `(value / 255 - mean) / std`. The size is 336 px for version 1 and 280 px for version 2 |
| Input | `place` | birds, 3 | latitude, longitude, and day of the year (1 to 366). −9999 if unknown |
| Output | `species` | birds, 7306 | probabilities that add up to 1, in the order of the `beaker.species` metadata |

If only the day is unknown, the model still uses the location. If the latitude or longitude is unknown, the model ignores the day as well. The network in PyTorch, the file that `export.py` writes, and the released files up to `bird-species-model-v2.0.0.onnx` expect NaN for an unknown value. [`tools/finish.py`](../../../tools/finish.py) changes this to −9999 and adds the metadata key `beaker.check`. Beaker refuses a file without this key.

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

Note that the genus threshold in `thresholds_95_place` of version 1 is 1, which means that beaker never reports a genus at this setting. If the location is known, only about 3% of the photos are below the species threshold, and for these photos, no genus threshold reaches an accuracy of 95%.

## Families

The library has a table of the families, [`families.txt`](../../../beaker/src/families.txt), so that beaker can group and sort
birds without opening the model: 7,306 species in 237 families, in taxonomic sequence.
[`tools/families.py`](../../../tools/families.py) makes it from the list of species in the ONNX file. If a new model has
other species, run it again:

```sh
curl -O https://cran.r-project.org/src/contrib/avilistr_0.0.1.tar.gz
../../../tools/families.py make --model bird-species.onnx --avilist avilistr_0.0.1.tar.gz
../../../tools/families.py check
```

**Source**: families, orders and sequence follow [AviList v2025](https://doi.org/10.2173/avilist.v2025) of 11 June 2025, the
checklist in which IOC, Clements and BirdLife were merged. It is licensed under CC BY 4.0, which [NOTICE](../../../NOTICE)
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

## Size and way of life

The library also has a table with typical [traits](../../../beaker/src/traits.rs) of each species, so that collages and animations can draw a swan larger than a wren, and let a sandpiper run and a sparrow hop. `beaker::traits::of("Cygnus olor")` returns them. Genera and families have the median or most common values of their species. [`traits.py`](traits.py) makes the table, which has 220 kB, or 36 kB when compressed with brotli (before the food, habitat and migration were added, it had 67 kB and 14 kB):

```sh
./traits.py make --sources DIR   # downloads the sources into DIR
./traits.py test --sources DIR   # compares the table with other sources, and with what we expected
```

| Trait | Source |
|---|---|
| Mass, length of the folded wing | [AVONET](https://doi.org/10.6084/m9.figshare.16586228.v7) (Tobias et al. 2022, CC BY 4.0). Four masses are wrong there, such as 82 g for the Band-bellied Owl, and are estimated from the wing instead |
| Life: swimmer, diver, wader, ground, percher, flyer or mixed | The primary lifestyle in AVONET. [EltonTraits](https://doi.org/10.6084/m9.figshare.3559887.v1) (Wilman et al. 2014, CC0) tells divers from swimmers and waders from other birds on the ground |
| Whether it is nocturnal | EltonTraits |
| Company: the fraction of photos with more than one bird | Our detector, on the 1.5 million photos in the data for the [small model](#small-model) ([`traits_photos.csv`](traits_photos.csv)) |
| Gait and flight, such as walks, runs or hops, and flaps, glides or soars | Entered by hand for orders, families and some genera ([`traits_moves.csv`](traits_moves.csv)). There is no source for all species that we could use |
| Diet and foraging: percentages of each kind of food, and of each layer where the species looks for it | EltonTraits |
| Habitat, and whether it migrates | AVONET |

**License.** The dataset of AVONET on figshare is licensed under CC BY 4.0 according to its [metadata](https://api.figshare.com/v2/oai?verb=GetRecord&metadataPrefix=oai_datacite&identifier=oai:figshare.com:article/16586228) and its [entry at DataCite](https://api.datacite.org/dois/10.6084/m9.figshare.16586228.v7), although the `license` field in the other API of figshare is empty. The [paper](https://doi.org/10.1111/ele.13898) has the same license. [NOTICE](../../../NOTICE) mentions it.

**Names.** AVONET has 7,034 of the 7,306 species under the same name in one of its three checklists. Another 176 have moved to a different genus since then, and the script finds them by the second word of the name within the same family. The other 96 are entered by hand in the script, most of them because they were split from another species, whose values they get.

**Food, habitat and migration.** These are the columns of the sources, with their own descriptions:

| Trait | Column and description | Species | Comments |
|---|---|---|---|
| Diet | EltonTraits, `Diet-Inv`, `-Vfish`, `-Vend` and others: "estimated % use (categories sum to 100% total)" | 7,304 of 7,306 | For 314 species, EltonTraits has no data, and the value is typical for the genus. For 92, it is typical for the family. Another 137 are "unclear or inferred from a specific congeneric species" |
| Foraging | EltonTraits, `ForStrat-ground`, `-understory` and others: "Prevalence of: Foraging on ground" etc., also in percent | 7,304 | For 95 species, it isn't "based on species-level data". 338 species have the same value for three or more layers, which usually means that the handbook had no details |
| Habitat | AVONET, `Habitat`: one of 11, such as "Wetland (= wide range of freshwater aquatic habitats including lakes, marshes, swamps and reedbeds)" | 7,288 | |
| Migration | AVONET, `Migration`: "1 = Sedentary. 2 = Partially migratory, i.e. minority of population migrates long distances, or most of population undergoes short-distance migration, nomadic movements, distinct altitudinal migration, etc. 3 = Migratory, i.e. majority of population undertakes long-distance migration" | 7,306 | 5,385 are sedentary, 991 partially migratory and 930 migratory |

- The percentages in EltonTraits were estimated from the text of handbooks: "Eats mostly fruit" became 60% or more, and "occasionally eats fruit" at most 10%. We combined mammals and birds (`Vend`), reptiles and amphibians (`Vect`) and "vertebrates-general or unknown" (`Vunk`) into meat, and the two layers below and at the surface of water into one. The table has tenths, and the library returns percentages.
- The understory ends at a height of 2 m, and the midstory is above it, up to the canopy. "Aerial" in EltonTraits only means "well above vegetation or any structures". Two thirds of the species that AVONET calls aerial, such as the Barn Swallow, hunt lower and have 0% there. `life` tells that they hunt in flight.
- EltonTraits follows an older checklist. About 530 species, most of which have been split from another one since then, have the values of that one.
- *Herpsilochmus frater* and *Sporophila iberaensis* aren't in EltonTraits, and 18 species, such as *Diomedea sanfordi*, have no habitat in AVONET. `make` lists them, and the library returns `None`.
- The sources don't have the season of a food, a second habitat, or how far and when a species migrates. So a Eurasian Blackbird lives in the forest, although it is common in gardens.

**Accuracy.**

- We compared food, habitat and migration with 453 [species of Europe](https://doi.org/10.5061/dryad.n6k3n), for which that dataset says whether a kind of food is at least 10% of the diet. Kinds of food with at least 30% in our table are correct in 93% of the cases, and those with at least 10% in 64%. On the other hand, our table has 93% of the foods in that dataset with at least 10%. So treat 10% as "maybe", and 30% or more as reliable. The habitat is one of those where the species breeds for 91%. Of the 245 species that are migratory in our table, 8 are sedentary in the other one, and of the 104 that are sedentary in ours, none migrates far.
- Before we looked at the values, we wrote down what we expected of 60 species drawn at random and of 40 common ones from gardens, shores and woods ([`traits_expected.csv`](traits_expected.csv)). `traits.py test` lists the differences. The main food is as expected for 92 of 100 species, the main layer for 90, the habitat for 90, and the migration for 85. Many differences are a matter of opinion, but these values are wrong in EltonTraits: the Northern Cardinal eats 70% "other plants" and no seeds, the Red Crossbill eats more "other plants" than seeds, and the Eurasian Treecreeper eats 40% seeds and looks for food on the ground more often than in trees. The library corrects the cardinal, which comes to feeders for seeds in the [world](../../../docs/development/world.md): stomachs of wild birds contained 29% animals, mostly insects, 45% grain and seeds, and 24% fruit ([McAtee 1908](https://archive.org/details/foodhabitsofgros32mcat), public domain).
- AVONET also names the main food of most species, without percentages. It is at least 40% of the diet in EltonTraits for 98% of them. For 26 species the sources contradict each other. For example, the Snow Bunting eats mostly seeds according to AVONET, and none according to EltonTraits. We kept the values of EltonTraits for them.
- The length of a bird, estimated only from its mass, has a standard deviation of 15% from the lengths of 453 [species of Europe](https://doi.org/10.5061/dryad.n6k3n) (Storchová and Hořák 2018, CC0). Birds with long necks or tails, such as flamingos, are much longer than estimated.
- The wingspan, estimated from the mass and the wing, has a standard deviation of 8% from those of 115 species (Protocol S1 of [Alerstam et al. 2007](https://doi.org/10.1371/journal.pbio.0050197), CC BY). Both formulas were fitted to the same species.
- A species counts as social if more than 13% of its photos show several birds. This limit was chosen on 169 species of Europe that live in flocks or alone outside the breeding season. On 195 other species, it is correct for 84%: it finds 81% of the 137 that live in flocks, and is wrong for 10% of the 58 solitary ones.
- The gaits and kinds of flight have not been compared with a dataset, and they ignore differences within a genus. We looked up what Wikipedia says about the gait of about 30 kinds of birds, and corrected three entries because of it.

**Drawn size.** `Traits::size` estimates how large a bird looks, in the unit in which collages measure birds. Its factors are the medians of 300 standing and 175 flying birds whose bill and tail were labeled for the [joints](../../detector/training/joints/README.md). Flying birds vary the most, by 36%, depending on how far their wings are open. True sizes differ too much for most pictures, because a swan is ten times as large as a wren. The square root of the size keeps the order, and makes the swan three times as large.

## Training

[How the species model was trained](decisions-v1.md) explains why we trained it like this.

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
# Store each weight in 8 bits, and make the file for beaker, which takes -9999 for an unknown location
../../../tools/fewer_bits/quantize.py bird-species-32-bit.onnx --out rounded.onnx
../../../tools/finish.py identify rounded.onnx --name bird-species --out .

# Compute the data for the plots
python curves.py --eval eval
../../../tools/plots.py
```

## Training curves

The image network was trained in two runs on an RTX 4090. The second one continues with the weights of the first one at a higher resolution and with a lower learning rate.

| Run | Input size | Photos seen | Passes through the training photos | Batch size | Photos per second | Time |
|---|---|---|---|---|---|---|
| 1 | 224 px | 9,000,000 | 11.5 | 384 | 1,700 | 90 minutes |
| 2 | 336 px | 1,900,000 | 2.4 | 160 | 790 | 40 minutes |

The training set has 779,386 photos in which the detector found a bird. The time is computed from the logged speed.

![Loss, accuracy and learning rate during the two runs. The accuracy on the training photos rises from 2% to 61% within the first 1.2 million photos and to 93% after 9 million. It drops to 88% early in the second run and is back at 91% in the middle of it. On the validation photos, it is 87.5% after the first run and 88.4% after the second.](species-training.svg)

**The logs are incomplete.** We didn't keep the files, so the blue points are only the progress lines that we could recover from the terminal output: 24 of 118 lines of the first run, and 3 of 60 of the second. There are none between 1.2 and 4.3 million photos, for example. [`results/training-224px.jsonl`](results/training-224px.jsonl) and [`results/training-336px.jsonl`](results/training-336px.jsonl) contain these lines and the validation results. We have no log of the location network. The learning rate is not from a log, but computed as in `train.py`. It is the one of the last layer, and earlier layers have lower ones.

Each blue point is an average over 200 steps, which are 76,800 photos in the first run and 32,000 in the second. The arrows stand for the first point, which is outside of the range of both plots. The loss is the cross-entropy with label smoothing, so it can't fall below 1.21. The orange points are the accuracy on the 36,404 balanced validation photos, for the image network alone. The complete model only reaches 87.5% on these photos if the location is unknown, because it also takes into account how common each species is ([design choices](#design-choices)).

**The network memorizes some of the training photos.** The loss falls in steps, at the start of a new pass through the training photos. For example, it is 2.11 at the end of the sixth pass and 1.99 at the start of the seventh, and then stays between 1.99 and 2.01 until the end of that pass. If the network only learned what birds of a species have in common, it wouldn't matter whether it has seen a photo before. At the end of the first run, it identifies 93% of the training photos, but only 87.5% of the validation photos. The real difference is probably larger, because the training photos are cropped, rotated, blurred and recolored at random, which makes them harder, and the validation photos aren't.

This doesn't mean that the last passes were useless. After 3.8 of the 9 million photos, we evaluated the weights by hand, and 85.3% of the validation photos were correct, 2.2 percentage points fewer than at the end of the run. We don't have any other results during the training, because `train.py` only evaluates the network at the end.

**The second run increased the validation accuracy by 0.9 percentage points.** We can't tell how much of that is due to the higher resolution and how much to the additional training, because we didn't continue at 224 px for comparison. The accuracy on the training photos drops at the start of this run, probably because the network has to adapt to the new input size, and because the learning rate goes up again.

## Small model

Version 2 has a smaller image network, which learned to give the same answers as that of version 1. The location network is the same. On the test photos, it identifies as many species correctly as version 1 or up to 1.2 percentage points more, and it is 2.3 times as fast ([results](../evaluation/RESULTS.md)).

| | Version 1 | Version 2 |
|---|---|---|
| Image network | 12 blocks of DINOv2 ViT-S/14, 336 px | 8 of these blocks, 280 px |
| Parameters, with the location network | 28.7 million | 20.2 million |
| File (download, compressed by the server) | 29.7 MB (26.6 MB) | 21.1 MB (12.7 MB) |
| WebAssembly, 1 / 2 / 4 threads | 1,168 / 633 / 375 ms | 511 / 278 / 166 ms |
| WebAssembly memory with 2 threads | 352 MB | 275 MB |
| ONNX Runtime on the CPU, 1 / 4 threads | 299 / 134 ms | 131 / 58 ms |
| WebGPU, RTX 5080 | 6.7 ms | 5.6 ms |

Times are for one bird, without decoding the photo and without the detector, on an AMD EPYC 9554.

This table shows how often version 2 reports each rank for the natural test photos, and how many of these answers are correct:

| Target accuracy | Species | correct | Genus | correct | Family | correct | Only "bird" |
|---|---|---|---|---|---|---|---|
| 90%, without location | 94.1% | 92.0% | 1.4% | 92.1% | 1.5% | 91.6% | 2.9% |
| 95%, without location | 82.9% | 96.4% | 8.0% | 96.2% | 3.4% | 95.5% | 5.6% |
| 98%, without location | 66.0% | 98.5% | 18.0% | 97.9% | 4.8% | 98.0% | 11.2% |
| 90%, with location | 100% | 94.0% | | | | | 0.0% |
| 95%, with location | 96.4% | 96.1% | 0.3% | 97.0% | 0.5% | 96.7% | 2.8% |
| 98%, with location | 84.0% | 98.5% | 4.4% | 97.9% | 3.9% | 98.0% | 7.6% |

The species names are more often correct than the target, because we [raised the thresholds](#after-the-training). In return, fewer birds get a species name than with [version 1](#confidence-thresholds).

### How it was trained

The network starts with 8 of the 12 blocks of version 1. Both see the same random view of a bird, and the small network learns to predict the probabilities of version 1 (3/4 of the loss), the label of the photo (1/4), and the last layer of features. The classifier has 192 inputs instead of 384. [How the small species model was trained, and why](decisions-v2.md) explains these choices and the pilots with other networks.

It was trained with 1,439,112 photos. 792,196 of them are from the selection for version 1, which was itself trained with 779,386 photos from it. The other 646,916 are new and raise the limit from 130 to 300 photos per species. The new photos are by photographers without photos in the validation and test sets. The run had 12 million samples, or 8.3 passes through the photos, and took 4 hours and 40 minutes on an RTX 5080.

![Accuracy and loss during the training. On the validation photos, the small network gets 83.5% right after 0.8 million samples and 88.6% at the end. It passes the network of version 1, which has 88.4%, after 9 million samples. On the training photos, it rises to 91%, slightly more than version 1 with 90.7%. The loss for the label, the answers and the features of version 1 falls until the end.](species-small-training.svg)

The top plot shows the accuracy of the image networks alone, without the location network. The training photos are cropped, rotated, blurred and recolored at random, so they are more difficult than the validation photos. The vertical lines are the starts of new passes through the photos. The accuracy on the training photos rises there, so the network memorizes some of them. The accuracy on the validation photos still improved slowly at the end (88.51%, 88.56% and 88.58% in the last three checks), so a longer training would hardly have helped. The logs of the long run and of all pilots are in [`results/small`](results/small).

### After the training

- **Rare species.** There were hardly any new photos of rare species, so common species were about 2.3 times as frequent as in the training of version 1, and the small network preferred them. On 4,027 validation photos of species with fewer than 100 observations, it was 2.0 points worse than version 1 without location. `rebalance.py` corrects the bias of each species by the logarithm of this ratio. With it, the small model is 0.1 points better than version 1 on these photos, and it also improves slightly on the balanced photos as a whole. In return, it is 0.7 points worse than version 1 for species with 300 to 1,000 observations if the location is unknown ([test photos](../evaluation/RESULTS.md#groups-of-birds)).
- **Coarser weights.** Version 2.0 had weights with fewer different values, so that a web server could compress the file better: from 18.8 to 12.7 MB. This cost at most 0.2 points on the natural and the balanced validation photos, and 0.5 points for rare species without location. Version 2.1 has the same 32-bit weights, [rounded in a better way](../../smaller-files/README.md): with gzip, it has 10.3 MB, and it is just as accurate as 2.0 on the test photos.
- **Temperature and thresholds** are fitted on the validation photos as for version 1, after rounding.
- **Higher thresholds.** In the test, the small model gave a species name to more birds of species that it doesn't cover than version 1. So `unknown.py` raises the thresholds until it reports a species at most as often as version 1 if the correct species is removed from the list of answers. The [plan](../../smaller-files/PLAN-smaller-models.md#after-the-test-higher-thresholds) has the details. [New photos](../evaluation/RESULTS.md#new-photos) of such species confirm the new thresholds.

```sh
# More photos, up to 300 per species. `data` is the directory of version 1, after names.py (see above)
python more.py select --tables tables --data data --most 300 --out more.parquet
python pack.py --photos more.parquet --detector DETECTOR.pth --out more
python more.py join data/crops more/crops --out both

python distill.py --data both --teacher picture-336.pth --out small --model teacher --blocks 0 2 3 5 6 8 9 11 \
    --side 280 --width 192 --photos 12000000 --batch 192 --lr 5e-4 --warmup 1000 --checks 15

python rebalance.py apply small/final.pth --photos results/small/photos-per-species.csv --out balanced.pth
python evaluate.py --dev-only --data data --picture balanced.pth --place place.pth --out eval-small
python evaluate.py --dev-only --data data --picture picture-336.pth --place place.pth --out eval-present
python unknown.py --data data --present eval-present --present-place place.pth --new eval-small --new-place place.pth \
    --out eval-small/answer-raised.pt
python export.py --data data --picture balanced.pth --place place.pth --answer eval-small/answer-raised.pt \
    --version 2.1.0 --out small-32-bit.onnx
# Then round the weights (../../../tools/fewer_bits/README.md) and make the file for beaker
../../../tools/finish.py identify ROUNDED.onnx --name bird-species-model-v2.1.0 --out .
```
