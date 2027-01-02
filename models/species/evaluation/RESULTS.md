# The small species model

`beaker identify` uses a model with two networks: one looks at the bird, and the other one knows which species are common at a place and time of year. We trained
[a smaller image network](../training/README.md#small-model) to give the same answers as the one of beaker 0.7, because that one is slow in browsers. On this page, the "larger model" is the
one of beaker 0.7. Can the small model replace it?

**Yes, with higher confidence thresholds.** The small model is 2.3 times as fast, and browsers download 12.7 MB instead of 26.6 MB. It identifies slightly more birds correctly than the
larger model. But it failed one of the five criteria: it gave a wrong species name to more birds of species that it doesn't cover. We then raised its thresholds, as the plan required.
With them, it names about as many of these birds as the larger model. [New photos](#new-photos) of 1,249 such species, which neither model had seen, confirm this:
the small model named 8.6% of these birds and the larger one 9.7%, or 12.1% and 11.9% with location.

Since version 0.8, beaker has used the small model with the higher thresholds on all devices.

The [plan](../../smaller-files/PLAN-smaller-models.md#species-model) set the criteria before the test, and the test ran once ([log](OPENED.md)). 95% confidence intervals are in brackets. They come from
resampling photographers. The test photos are by photographers without photos in the training or validation set, except for most of the `unlisted` ones ([see below](#species-that-the-model-doesnt-cover)).

| | Question | Criterion | Result | |
|---|---|---|---|---|
| S1 | Correct species, compared to the larger model | at most 1.5 points fewer, no interval below −2.0 | **0.1 to 1.0 points more**, lowest interval −0.1 | passed |
| S2 | The same for species with fewer than 100 observations | at most 1.5 points fewer, no interval below −2.5 | **0.0 and 1.2 points more**, lowest interval −0.6 | passed |
| S3 | Wrong species names at the default setting | at most 0.3 points more | between 0.2 points fewer and **0.1 more** | passed |
| | Birds that get a species name | at most 5 points fewer | **0.9 to 3.7 points more** | passed |
| S4 | Birds of species that the model doesn't cover that get a species name | at most 2 points more | **2.8 points more** [2.3, 3.3] without location, **4.9 more** [4.3, 5.5] with it | **failed** |
| S5 | Download | at most 13 MB | **12.7 MB** instead of 26.6 MB | passed |
| | WebAssembly, 1 and 2 threads | at least twice as fast | **2.3 times** | passed |
| | ONNX Runtime on the CPU, 1 and 4 threads | at least twice as fast | **2.3 times** | passed |
| | WebAssembly memory | at most 80% | **78%** (275 MB instead of 352 MB) | passed |
| | WebGPU | not slower | **5.6 ms** instead of 6.7 ms | passed |

## Accuracy

| Test photos | | Larger model | Small model | Difference |
|---|---|---|---|---|
| natural (19,343) | without location | 87.3% | 88.3% | +1.0 [+0.7, +1.3] |
| | with location | 93.6% | 94.1% | +0.5 [+0.3, +0.7] |
| balanced (63,356) | without location | 87.2% | 87.3% | +0.1 [−0.1, +0.3] |
| | with location | 92.7% | 93.2% | +0.5 [+0.4, +0.6] |
| rare species (7,855 of the balanced photos) | without location | 81.7% | 81.7% | 0.0 [−0.6, +0.6] |
| | with location | 86.3% | 87.6% | +1.2 [+0.8, +1.7] |

`natural` is a random sample of what people upload to iNaturalist, and `balanced` has up to 10 photos of every species. The genus and the family are also correct at least as often as
with the larger model (0.1 to 0.3 points more).

How can the small network be better than the one that it imitates? It also learned from the labels, and from 646,916 photos that the larger network had never seen.
We didn't train the larger network with these photos, so we can't tell how much of the difference is due to them.

The first version of the small network would probably have failed S2, because it was 2.0 points worse than the larger one on rare species in the validation set. We
[corrected this](../../smaller-files/PLAN-smaller-models.md#choice-of-the-files-for-the-test) with the validation photos, before the test.

The plan mentions 8,167 photos of rare species. This number probably includes photos in which the detector found no bird.

We left out 36 test photos that show almost the same picture as a training photo. With them, no difference changes by more than 0.01 points.

## Groups of birds

The two models often get different photos wrong. Without location, only the larger model is right for 1,499 of the balanced photos, and only the small one for 1,551.
With location, these are 609 and 929 photos. We compared both models for 110 families with at least 100 photos, and for groups by region, size of the bird, number of
birds in the photo, size of the genus, and number of observations of the species ([`groups.py`](groups.py), [all groups](results/groups.csv)). With so many groups, some
differ by chance, so we corrected the p-values for all 402 comparisons (Holm), and looked at the same groups in the validation photos. These are the differences for the
balanced test photos:

| Group | Photos | without location | with location |
|---|---|---|---|
| Species with 30 to 100 observations | 7,855 | 0.0 [−0.5, +0.6] | +1.2 [+0.8, +1.7] |
| 100 to 300 | 15,847 | +0.7 [+0.4, +1.1] | +0.8 [+0.6, +1.1] |
| **300 to 1,000** | 15,370 | **−0.7 [−1.0, −0.4]** | +0.1 [−0.2, +0.3] |
| 1,000 to 10,000 | 18,033 | 0.0 [−0.4, +0.3] | +0.2 [−0.1, +0.4] |
| more than 10,000 | 6,251 | +0.7 [+0.2, +1.3] | +0.8 [+0.4, +1.2] |
| Birds smaller than 60 px | 1,195 | +1.6 [−0.2, +3.4] | +3.4 [+2.0, +4.9] |

- **Species with 300 to 1,000 observations** are the only group with clearly more errors than with the larger model, and only without a location. They also differ clearly
  from the rest of the photos (p < 0.001 after the correction). The validation photos show the same (−0.50 [−0.94, −0.05]). The
  [correction for rare species](../training/README.md#after-the-training) is a likely reason: before it, this group was 0.4 points better than with the larger model on the
  validation photos, and the rare species 2.0 points worse.
- **No family is clearly worse.** The differences between families are about as large as we would expect by chance, and there is no correlation between those in the test and
  those in the validation set. For families with at least 1,000 photos, the lower ends of all intervals are above −2.7 points. Families with fewer photos could have larger
  losses that we can't see.
- **No region is clearly worse.** Small birds gain the most, although the input is smaller (280 instead of 336 px).

**The higher thresholds affect some birds more than others.** For natural photos without location, 57.4% of the water birds get a species name instead of 62.3%
(−4.9 [−5.8, −4.1]), compared to −2.9 for other birds. With location, the difference is −2.2 for water birds and −0.7 for others. We only defined this group after we had seen
that most of the families with the largest losses are water birds, such as rails and cormorants. But the validation photos show the same: −4.3 and −3.1 without location, and
−2.1 and −1.0 with it. Balanced photos of species with 300 to 1,000 observations lose 5.2 points without and 1.8 with location.

## Species that the model doesn't cover

The model covers 7,306 species, about two thirds of all birds. The 8,956 `unlisted` photos show other species, so any species name is wrong. This table shows how many of them get one:

| Setting | | Larger model | Small model, as tested | Small model, higher thresholds |
|---|---|---|---|---|
| 98% (default) | without location | 9.4% | 12.2% | **9.5%** (+0.1 [−0.4, +0.6]) |
| | with location | 11.1% | 16.1% | **11.7%** (+0.5 [+0.1, +1.0]) |
| 95% | without location | 25.9% | 30.7% | **25.6%** |
| | with location | 43.3% | 51.9% | **42.5%** |
| 90% | without location | 53.7% | 61.9% | **51.4%** |
| | with location | 99.0% | 98.6% | 98.6% |

**The higher thresholds** were chosen with validation photos only. We removed the correct species of each photo from the list of answers, to simulate a species that the model doesn't cover,
and raised the threshold until the small model gave such photos a species name at most as often as the larger model
([rule](../../smaller-files/PLAN-smaller-models.md#after-the-test-higher-thresholds)). We wrote down the rule and the new thresholds before we applied them to the test photos, and
applied them only once. Still, we only raised them because of this test, so we checked them again [on new photos](#new-photos).

The price is that fewer birds get a species name, but fewer of these names are wrong:

| Default setting | | Gets a species: larger | small, higher thresholds | Wrong: larger | small, higher thresholds |
|---|---|---|---|---|---|
| natural | without location | 69.6% | 66.0% | 2.0% | 1.5% |
| | with location | 85.2% | 84.0% | 1.7% | 1.5% |
| balanced | without location | 65.8% | 62.6% | 2.1% | 1.6% |
| | with location | 81.6% | 81.0% | 1.9% | 1.7% |

This would also pass S3. Birds of species that the model doesn't cover are rare in practice: 21 of the 19,364 natural photos show one.

7,232 of the 8,956 photos are by people who also have photos of other species in the training set. For the 1,724 photos by other people, the difference at the default setting is
+3.0 points [+1.8, +4.2] without and +6.0 [+4.7, +7.6] with location, and +0.5 [−0.7, +1.7] and +0.6 [−0.6, +1.8] with the higher thresholds.

### New photos

We had raised the thresholds because of the test photos and then checked them on the same photos. So we collected new ones, and wrote down [the plan](../../smaller-files/PLAN-smaller-models.md#confirmation-with-new-photos)
before anyone looked at them: 3,222 research-grade photos from iNaturalist that show species that the model doesn't cover. The detector found a bird in 3,121 of them. These show 1,249 species from
142 families, and are by 2,110 people without photos in the validation and test sets. We ran both released files for browsers on them once ([log](OPENED.md)). Any species name is wrong for these birds:

| Birds that get a species name | | Larger model | Small model | Difference |
|---|---|---|---|---|
| 98% (default) | without location | 9.7% | **8.6%** | −1.1 [−1.9, −0.2] |
| | with location | 11.9% | **12.1%** | +0.3 [−0.6, +1.1] |
| 95% | without location | 28.2% | 27.6% | −0.6 [−2.0, +0.8] |
| | with location | 45.0% | 44.3% | −0.7 [−2.2, +0.8] |
| 90% | without location | 59.1% | 56.3% | −2.9 [−4.4, −1.3] |
| | with location | 99.4% | 99.1% | −0.3 [−0.7, +0.1] |

**The higher thresholds are confirmed.** We had expected at most 2 points more at the default setting, and both differences and their intervals are below that. S4 still counts as failed, because the
small model failed it with its original thresholds.

If we also count wrong genera and families, the small model gives a wrong name to 10.0% instead of 10.3% of the birds without location (−0.3 [−1.2, +0.7]), and to 12.8% instead of 12.3% with location
(+0.5 [−0.4, +1.4]).

**Few of the photos are by new people.** We wanted 3,000 photos by people who have no photos in any of our sets, but such photos hardly exist, because nearly everyone who photographs rare birds is in the
training sets with other species. Only 244 of the photos are by such people (222 of them, and the location network was trained on observations of other species by 67 of these). For these photos, the differences at the default
setting are 0.0 [−2.8, +2.8] without and +0.8 [−1.7, +3.3] with location. That agrees with the other photos, but is too few for a conclusion of its own.

## Speed

Times are for one bird, without decoding the photo and without the detector. We measured each file three times in turn, on an AMD EPYC 9554 and an RTX 5080, with
ONNX Runtime Web 1.31.1 and ONNX Runtime 1.32.0.

| | Larger model | Small model |
|---|---|---|
| WebAssembly in Node.js, 1 / 2 / 4 threads | 1,168 / 633 / 375 ms | **511 / 278 / 166 ms** |
| ONNX Runtime on the CPU, 1 / 4 threads | 299 / 134 ms | **131 / 58 ms** |
| WebGPU in Chromium | 6.7 ms | **5.6 ms** |
| WebGPU without graph capture | 7.2 ms | **6.3 ms** |
| Opening the file, WebAssembly | 0.53 s | **0.44 s** |
| Memory, WebAssembly with 2 threads | 352 MB | **275 MB** |
| Memory of the process, ONNX Runtime | 361 MB | **267 MB** |

With WebGPU, all 7,306 probabilities of 50 photos were the same as with WebAssembly, to 0.00002.

## The larger network with coarser weights

This was the alternative without training: the larger network, with weights that are rounded so that they compress better. It passes its own test, because it loses at most 1 point,
including the interval. It is as slow as before and downloads 14.9 MB, so it wouldn't meet S5. The small model is more accurate, faster and smaller, so there is no reason to use this file.

| Test photos | without location | with location |
|---|---|---|
| natural | −0.5 [−0.7, −0.2] | −0.4 [−0.5, −0.2] |
| balanced | −0.5 [−0.6, −0.4] | −0.2 [−0.3, −0.2] |
| rare species | −0.5 [−0.9, −0.1] | −0.5 [−0.8, −0.2] |
| unlisted, gets a species name | +0.4 [+0.1, +0.8] | +0.3 [0.0, +0.6] |

## Limitations

- **S4 failed in the test.** The higher thresholds solve the problem, also [on new photos](#new-photos). But most of these new photos are by people whose photos of other species were used for training.
- **We should have found this weakness earlier.** On the validation photos, the simulation shows the same weakness as the test. We only tried it afterwards.
- **Crops instead of whole photos.** The test ran files for browsers on crops made by `pack.py`, and not the program itself. We ran the program on two small sets:
  - 200 random validation photos, half natural and half balanced. In 194 of them, the program found the same bird as `pack.py`. The small model then gave the same most likely species as for the crop to 192 of
    them with location and to 189 without. All species names that it reported were correct (162 and 124). The larger model reported 172 and 129, and 2 of those with location were wrong.
  - The 25 example photos of the website. No bird got a wrong name. One kingfisher gets its family instead of its species, and two chicks of a Killdeer get a more precise name than with the larger model.
- **Macs.** The test didn't run on a Mac. We later compared Core ML with the CPU on 504 birds, and all of them [got the same name](../../../evaluation/speed/RESULTS.md#the-small-species-model).
- **One machine.** On phones and other processors, the factor may differ from 2.3.
- **The same test photos were used before**, for the [results of the larger model](../training/README.md#results), but not for choices.
- The limitations of the [larger model](../training/README.md#limitations) also apply to the small one, for example the errors in the labels.

## The released files

Since 31 December 2026, beaker uses version 2.1.0, with the same 32-bit weights and [another rounding](../../smaller-files/README.md). It gives as many correct answers on
82,756 test photos. The results on this page are for version 2.0.0:

[The release](https://github.com/ericphanson/beaker/releases/tag/bird-species-model-v2.0.0) has `bird-species-model-v2.0.0.onnx` (21,143,738 bytes, MD5 `7db2d82d47cedc5852911bd2816bf9f9`) and, for browsers,
`bird-species-model-v2.0.0-web.onnx` (21,095,227 bytes, MD5 `becfc1af0286b0212b44b2c77a2e11fa`). They have the same weights as the tested file, and only differ in the thresholds and the English names.

- **The file for browsers** gives the same answers as the tested one on the 55,779 validation photos (before we changed the names). We used it for the [new photos](#new-photos).
- **The other file** was not part of the test. With it, 14 of the validation photos without and 36 with location get a name of a different rank at the default setting. This is due to small numerical
  differences on the GPU: on the CPU, the probabilities of both files were the same to 0.000002 in a check with 24 locations.
- **English names:** the first version of these files (MD5 `fdbe2d09…` and `c4beb904…`) was never published. It was exported with a species table from before `names.py`, so
  925 species, 192 genera and 20 families had other English names than in the larger model, such as "Gos" for the Eurasian Goshawk. The files above have the names of the
  larger model, and everything else is the same.

The species and all names are the same as in the larger model, so `families.txt` didn't change.

## Files

[`results/`](results) has the numbers behind this page, as JSON. `test-small.json` and `test-present-coarser.json` are the test, and `test-small-raised.json` is the small model with the higher thresholds.
`new-photos.json` is the comparison on the [new photos](#new-photos).
`raised-thresholds.json` has the old and new thresholds and their effect on the validation photos. `groups.csv` has the comparison for groups of birds. We also computed S1 to S4 again from the
answers for each photo with a separate script, and got the same numbers. To run the comparison again:

```sh
cd models/species/training
python compare.py run bird-species-model-v1.0.0-web.onnx --data DATA --split test --out present.parquet
python compare.py run bird-species-model-v2.0.0-web.onnx --data DATA --split test --out small.parquet
python compare.py report --present present.parquet --new small.parquet --known train-photos.parquet \
    --left-out ../evaluation/left-out.csv
```
