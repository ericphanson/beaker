# How we made the files smaller, and why

The weights of a model are most of its file. Beaker's models compute with 32-bit weights, but the files store fewer bits. For the versions of 31 December 2026, we chose these bits anew, by how much each weight matters for the answers. With gzip, as the website sends them, the four files now need 19.1 MB instead of 25.1 MB, and with Zstandard 17.4 MB instead of 24.4 MB. Without compression, they grow from 35.5 MB to 39.0 MB, and the command line downloads them that way. The desktop program comes in a compressed archive with all models, which becomes smaller, too. (With files compressed by gzip in the releases as well, the command line could download 18.9 MB, but we didn't build this.) The models weren't trained again. This chapter explains the method, how we chose its settings, what we measured, and what we didn't.

Claude, an AI model, made these decisions. The author of beaker had asked for smaller downloads that nobody would notice in the results.

## In short

| | Detector | Species | Cutouts | Quality |
|---|---|---|---|---|
| New file | `bird-orientation-detector-v3.1.0` | `bird-species-model-v2.1.0` | `beaker-cutout-model-v4.1` | `quality-model-v2.1` |
| With gzip | 6.3 MB instead of 8.5 MB | 10.3 MB instead of 12.7 MB | 1.4 MB instead of 2.2 MB | 1.1 MB instead of 1.7 MB |
| With Zstandard | 5.8 MB instead of 8.5 MB | 9.3 MB instead of 12.0 MB | 1.3 MB instead of 2.2 MB | 1.0 MB instead of 1.7 MB |
| Size on disk | 13.0 MB instead of 9.8 MB | 21.1 MB as before | 2.8 MB instead of 2.6 MB | 2.1 MB instead of 2.0 MB |
| Average bits per weight in the download | 4.6 | 3.7 | 4.6 | 4.2 |
| Main result, on test photos unless noted, compared to the file before | +0.40 points of recall (−0.19 to 0.86), but −0.68 in flocks (−1.49 to 0.06) | −0.01 points of correct species (−0.08 to 0.06) | −0.1 points of spoiled cutouts on validation photos (−0.3 to 0.1) | not tested, scores change by 0.04 of 100 on validation photos |

The numbers in parentheses are 95% confidence intervals. Below, "download" is the size with Zstandard. Visitors of the website get the files with gzip.

The most important decision was to measure how much each layer of the detector really matters, instead of relying on the predictions alone. This saved about 1 MB.

## The problem

The files before had been rounded with two different methods:

- For the detector, the cutouts and the quality model, `tools/shrink.py` (at commit da7e411) gave each column of a matrix its own step size and stored the weights with 8 bits. The least affected tensors of the detector got about 5 bits, until the file was smaller than 9.9 MB.
- For the species model, `species_model/coarsen.py` (at the same commit) rounded the weights to 6 to 12 values per column on average and corrected the error of each weight with the others of its row. Its file has 8 bits per weight, but compresses well.

Both treat the weights of a tensor alike. They also cost something. Compared with its 32-bit weights, the detector found 0.92 points fewer birds on the validation photos, and the species model named 0.11 points fewer correctly. So there was a gap to close as well as bytes to save.

The new files had to meet these conditions, which we set before we tested:

1. The answers are at least as close to those of the 32-bit model as the answers of the file before.
2. No result on the validation photos gets worse by an amount that the interval separates from zero, compared to the file before.
3. ONNX Runtime unpacks the weights to 32 bits when it opens the file, with operators that our [build for browsers](../web.md#our-own-build-of-onnx-runtime) contains, so the speed and memory stay the same.

Some of the files that we chose [don't meet the first two conditions everywhere](#conditions-that-we-didnt-meet).

## How it works

The scripts are in [`tools/fewer_bits`](../../tools/fewer_bits/README.md).

**What an error costs.** For each layer, we need to know how much a small error of its weights changes the answer of the model. We measure an answer's change as a Kullback-Leibler divergence, in nats: for the species, between the two distributions over 7,306 species. For the detector, it is a sum over boxes, scores, directions, poses and the habitat, where a change of the box by 5% of its size or of the direction by about 6° counts as much as half a nat. For the cutouts, it is a sum over the pixels, and for the quality score a tolerance of 1 point.

For small errors, this divergence is a quadratic form. Its matrix has as many rows and columns as the layer has weights, which is far too large. We use the approximation of [K-FAC](https://arxiv.org/abs/1503.05671): the matrix for a layer is the product of two small ones, the second moments of its inputs and those of the gradients at its outputs. We only keep the diagonal of the second one. The estimate for a layer is then

> effect = ½ · Σ (over rows *i*) *Gᵢ* · *eᵢ*ᵀ · *H* · *eᵢ*

where *eᵢ* is the error of row *i*, *H* the second moments of the inputs, and *Gᵢ* the mean squared gradient at output *i*. A few hundred photos are enough to estimate both.

**Step sizes.** Each row and each column of a matrix has a factor, and the step size of a weight is the product of both. Rows with a large *G* and columns with a large *H* get small steps. The factors are powers of the 4th root of 2, which costs less than 1% of the file.

**Rounding.** We round the columns one after the other and correct the remaining columns of the same row for the error so far, as in [GPTQ](https://arxiv.org/abs/2210.17323). We also subtract a small price for the number of bits that a value needs after the compression, so that a weight halfway between two values goes to the more frequent one.

**Bias.** The mean of the error at each output goes into the bias of the layer, which removes it completely.

**Same effect everywhere.** One number sets the size of a file: the effect that each weight may have. The steps of a layer follow from it. This spends the bytes where they help most, because at the optimum another bit saves the same effect in every layer.

**The file.** Each weight is an 8-bit integer. The graph converts it to a 32-bit number and multiplies it with the factors of its row and its column. Matrices with fewer than 70,000 weights and those that need more than 8 bits are stored as two integers. The compression of the download then removes the unused bits. An entropy coder made for these files would save another 7%, see [below](#what-we-tried-and-dropped).

## The photos

| Model | Photos | Source |
|---|---|---|
| Detector | 400 | Training photos of all sources, 94 of them with flocks. We chose 560 and used the first 400 |
| Species, image network | 2,608 crops, with and without location | Validation photos, which we left out of the comparison on validation photos |
| Species, location network | 20,000 places and days, and 6,667 without a place | Training photos |
| Cutouts | 350 birds | The 560 training photos of the detector |
| Quality | 2,400 | The same 560, and 1,947 validation photos of the detector that had no part in this comparison. Half of them blurred, compressed, noisy, too bright or too dark |

We started with 64 photos for the detector. This was too few: the predicted effect of a file was a quarter of the measured one, because the layers with one input per photo or per bird saw fewer inputs than they have columns. The errors then hide where these photos have no signal. Four changes made the predictions right to within a factor of 1.5 for the whole model:

- more photos, and for the location network and the last layers of the species model many more inputs, which are cheap to compute
- a tenth of the mean of *H* added to its diagonal (3% for the species and cutout models)
- half of *H* from all positions alike, and half weighted with the gradient at the same position
- 8 bits without corrections for layers that still see too few inputs

## The settings

We chose all settings on validation photos. This table shows the candidates that we ran on all of them. [`candidates.csv`](../../evaluation/fewer-bits/candidates.csv) lists the settings and sizes of all candidates.

![Change of the results against the download size for the four models. For each model, the change stays close to that of the 32-bit weights until a certain size and grows quickly below it. The files that we chose are left of the files before and have the same or a smaller change.](../models/smaller-files.svg)

**The detector: layers.** The estimates for single layers can be wrong by a factor of 10, because a transformer passes on errors in ways that the approximation ignores. So we rounded one layer at a time and measured the effect on 60 photos ([`layers.py`](../../tools/fewer_bits/layers.py)). The convolutions of the first part matter 5 to 10 times less than predicted, and the layers of the decoder 2 to 4 times more. With these factors ([`detector-layers.json`](../../tools/fewer_bits/detector-layers.json)), the same measured effect needs about 1 MB less.

| Effect per weight | Download | Birds found, compared to the file before | Flocks | Beaks (CUB) |
|---|---|---|---|---|
| 32-bit weights | | +0.92 (0.54 to 1.24) | −0.08 (−0.49 to 0.42) | 0.00 (−0.87 to 0.98) |
| 7·10⁻⁶ | 6.2 MB | +0.80 (0.49 to 1.13) | −0.19 (−0.59 to 0.25) | −0.25 (−1.12 to 0.74) |
| **1.2·10⁻⁵** | **5.8 MB** | +0.98 (0.61 to 1.34) | −0.13 (−0.53 to 0.36) | −0.49 (−1.48 to 0.50) |
| 2·10⁻⁵ | 5.3 MB | +0.76 (0.35 to 1.13) | +0.03 (−0.41 to 0.49) | −1.23 (−2.21 to 0.25) |
| 3·10⁻⁵ | 5.0 MB | +0.73 (0.28 to 0.99) | −0.34 (−0.77 to 0.23) | −2.22 (−3.95 to −0.50) |

"Birds found" is the mean recall in percentage points at equal numbers of false positives, 5 to 30 per 100 photos. We took the third row, because beaks get worse below it.

**The species model.** The same measurement showed that the layers of the location network matter about 16 times more than predicted. The correction gave no better trade-off between size and accuracy, so we didn't use it.

| Effect per weight | Download | Correct without location | With location | Gets a species name at 98% accuracy |
|---|---|---|---|---|
| 32-bit weights | | +0.11 (0.02 to 0.20) | +0.08 (0.02 to 0.14) | −0.08 (−0.22 to 0.08) |
| 2.5·10⁻¹⁰ | 9.8 MB | −0.04 (−0.13 to 0.05) | −0.02 (−0.10 to 0.05) | −0.28 (−0.45 to −0.11) |
| **3.5·10⁻¹⁰** | **9.3 MB** | −0.09 (−0.19 to 0.01) | −0.07 (−0.15 to 0.01) | −0.40 (−0.57 to −0.21) |
| 5·10⁻¹⁰ | 8.7 MB | −0.15 (−0.24 to −0.04) | −0.08 (−0.16 to 0.00) | −0.69 (−0.89 to −0.46) |
| 7·10⁻¹⁰ | 8.1 MB | −0.27 (−0.37 to −0.15) | −0.20 (−0.29 to −0.11) | −0.85 (−1.05 to −0.64) |

The last column is for the balanced validation photos without location. We took the smallest file whose overall accuracy can't be told from the one before. It gives slightly fewer birds a species name, and is worse for rare species with location ([below](#conditions-that-we-didnt-meet)).

**Cutouts.** We compared the opacity of each pixel on 700 validation views, and the overlap with the labels.

| Effect per weight | Download | Mean change of the opacity from the 32-bit model, of 255 | Overlap with the label (IoU), compared to the file before |
|---|---|---|---|
| File before | 2.2 MB | 0.29 | 91.48 |
| 3·10⁻⁹ | 1.6 MB | 0.10 | +0.03 (0.00 to 0.08) |
| **10⁻⁸** | **1.3 MB** | 0.19 | +0.02 (−0.02 to 0.07) |
| 3·10⁻⁸ | 1.1 MB | 0.37 | +0.05 (0.00 to 0.10) |
| 10⁻⁷ | 0.9 MB | 0.76 | +0.04 (−0.03 to 0.12) |
| 10⁻⁶ | 0.3 MB | 56 | the model no longer works |

The overlap doesn't get worse down to 0.9 MB, but a small file is worth little if single feathers change. So we took the smallest one that is closer to the 32-bit model than the file before.

**Quality.** The same rule, on 5,378 validation photos and on worse versions of them:

| Effect per weight | Download | Mean change of the score from the 32-bit model, of 100 | Worse versions |
|---|---|---|---|
| File before | 1.7 MB | 0.09 | 0.13 |
| 3·10⁻⁹ | 1.1 MB | 0.02 | 0.03 |
| **10⁻⁸** | **1.0 MB** | 0.04 | 0.04 |
| 3·10⁻⁸ | 0.8 MB | 0.09 | 0.10 |
| 10⁻⁷ | 0.6 MB | 0.25 | 0.29 |

## Results

We ran the files on the test photos once, after the choice, but without a written plan, and the photos were not new: they had been opened for versions 3.0 of the detector and 2.0 of the species model, and those of the species model once before that. We chose none of the settings above with them. The records of the [detector](../../evaluation/detector/OPENED.md) and the [species model](../../evaluation/species/OPENED.md) list every use. We also ran two other candidates for the detector and one for the species model, but the choice was final by then. All changes are in percentage points unless noted, compared to the file before.

**Detector**, on 4,473 test photos ([all measures](../../evaluation/fewer-bits/detector-test.json)):

| | Before | 32-bit weights | New file |
|---|---|---|---|
| Birds found, all | 89.4% | +0.29 (−0.28 to 0.81) | +0.40 (−0.19 to 0.86) |
| Birds found, at least a tenth of the photo | 96.3% | +0.52 (0.17 to 0.92) | +0.45 (0.13 to 0.85) |
| Birds found in flocks | 82.4% | −0.91 (−1.54 to −0.13) | −0.68 (−1.49 to 0.06) |
| Overlap of the boxes (IoU) | 87.1 | +0.19 (0.03 to 0.37) | +0.13 (−0.06 to 0.32) |
| Overlap of the boxes in flocks | 88.1 | −0.27 (−0.46 to −0.10) | −0.24 (−0.46 to −0.05) |
| False positives per 100 photos at the default threshold | 15.0 | +1.35 (0.48 to 2.19) | +0.86 (−0.01 to 1.79) |
| Heads found (CUB) | 98.9% | +0.06 (−0.19 to 0.24) | +0.19 (0.02 to 0.43) |
| Eyes (CUB) | 96.7% | +0.14 (−0.11 to 0.32) | −0.28 (−0.60 to 0.00) |
| Beaks (CUB) | 94.7% | +0.14 (−0.16 to 0.52) | −0.21 (−0.87 to 0.31) |
| Median error of the direction, body | 2.7° | −0.29° (−0.45 to −0.21) | −0.08° (−0.21 to 0.07) |
| Median error of the direction, head | 2.9° | −0.08° (−0.19 to 0.04) | +0.09° (−0.10 to 0.25) |

The new file behaves like the 32-bit weights: it is slightly more confident than the file before, so it finds more birds at the same threshold and has a few more false positives. In flocks, both find about as many birds at the default threshold (−0.24 points, −0.91 to 0.46), but their boxes fit a little less well. We had not expected that the old rounding was better than the original weights in flocks, and it may be chance. The intervals for flocks may also be too narrow: the script doesn't know the photographers of these photos, so it draws random samples of photos instead.

97.3% of the birds keep their pose and 91.0% of the photos their habitat. With the 32-bit weights, it is 98.1% and 91.9%, so most of these changes come from the rounding of the file before. We didn't measure whether the poses and habitats became more or less accurate.

**Species**, on 82,756 test photos ([all measures](../../evaluation/fewer-bits/species-test.json)):

| | Before | 32-bit weights | New file |
|---|---|---|---|
| Correct without location | 87.5% | +0.15 (0.08 to 0.22) | −0.01 (−0.08 to 0.06) |
| Correct with location | 93.4% | +0.10 (0.04 to 0.15) | −0.01 (−0.08 to 0.05) |
| Rare species without location | 81.8% | +0.39 (0.13 to 0.66) | +0.06 (−0.24 to 0.36) |
| Rare species with location | 87.6% | −0.05 (−0.29 to 0.19) | −0.20 (−0.49 to 0.07) |
| Wrong names at 98% accuracy, natural photos with location | 1.5% | +0.02 (−0.02 to 0.07) | 0.00 (−0.07 to 0.08) |
| Gets a species name at 98%, natural photos with location | 84.0% | +0.20 (0.02 to 0.36) | −0.16 (−0.38 to 0.05) |
| Gets a species name at 98%, balanced photos without location | 62.6% | −0.02 (−0.12 to 0.08) | −0.38 (−0.52 to −0.24) |

So the new file is right just as often, but a little less confident, and between 1 in 600 and 1 in 260 photos get a genus instead of a species at the default setting. We didn't adjust the thresholds.

**Cutouts and quality.** We didn't open test photos for these two, because their outputs hardly change. For the cutouts, we ran the complete evaluation on the validation photos with both files ([all measures](../../evaluation/fewer-bits/cutouts-dev.md)):

| | Before | New file |
|---|---|---|
| Spoiled cutouts, of 2,450 photos with birds | 10.2% | −0.1 (−0.3 to 0.1) |
| Birds that lost a leg, beak or other thin part, of 1,002 | 28.6% | +0.4 (−0.5 to 1.3) |
| Pixels of thin parts kept, 1,557 birds | 76.9% | −0.2 (−0.3 to 0.0) |
| Birds without a part of at least 0.3% that the other file shows, of 3,320 | 7.3% | 5.8% |
| Birds without a part of at least 1% that the other file shows, of 3,320 | 2.0% | 1.2% |

So the new file doesn't cut off parts of birds more often. In beaker, the box of the detector also matters, and it changed as well. With both new files instead of both before, 0.5 points fewer cutouts are spoiled (−1.1 to 0.1), and 0.4 points more birds lose a thin part (−0.9 to 1.7).

We looked into this because beaker's test of the collage does lose something: the tip of the magpie's tail in `example.jpg`, at three times the size of the photo. This tip is a separate piece behind a gap, and whether a file finds it depends on the size of the photo. At the photo's own size, neither file does. Of six larger sizes, the file before finds it at four, the 32-bit weights at one, and the new file at none.

**In beaker.** All four files give identical outputs with the official build of ONNX Runtime Web and with ours, in WebAssembly and in WebGPU (emulated on a CPU). In Chromium and Firefox, with one thread and with several, beaker finds the same birds, names, poses and scores in two photos as the native program does. The networks are the same as before and take the same time per photo. Opening a file takes about 0.1 s more for the detector, and 0.02 s or less for the cutout and quality models (processor time of the native program), because more weights have to be unpacked.

Before beaker uses a GPU, it compares the answers for two photos with stored ones. If each value of a pixel changes by at most 1 of 255, the directions of the new detector typically change by 0.08 instead of 0.05, and by up to 0.13 (40 tries, boxes with a score of at least 0.38). The limit before was 0.1, so the check would have refused some GPUs that are right. We raised it to 0.2, and only compare boxes with a score of at least 0.38, the lowest default. The check still notices all errors that change the answers visibly, but fewer of the small ones ([study](../../evaluation/web/models/README.md#does-the-check-of-a-gpu-notice-errors)).

### Conditions that we didn't meet

**Closeness to the 32-bit model.** If the location is unknown, the new species file is further from the 32-bit model than the file before: the mean divergence of its answers is 0.0047 nats instead of 0.0034 (+0.0013, 0.0010 to 0.0016). With a location, both are about as close (0.0038 instead of 0.0040; −0.0002, −0.0013 to 0.0007). We measured this only after the choice, on 3,500 of the validation photos. The larger file (2.5·10⁻¹⁰) meets the condition: 0.0032 nats without location, instead of 0.0034, on 16,000 validation photos. We kept the smaller one, because it is right just as often on the test photos.

The other new files are closer to the 32-bit model than the files before. For the detector, the difference is 6.4 nats per photo instead of 16.7 on 400 validation photos, mostly in the directions of birds and heads. For the cutouts and the quality model, the tables above have the numbers.

**Validation results that got worse.** The evaluation of the detector and the species model on the validation photos has 63 results. For the files that we chose, 6 of them are better than before by an amount that the interval separates from zero, and 9 are worse. By chance alone, it would be about 2 of each. These are the 9, and one of the cutouts:

| Validation photos | Before | New file |
|---|---|---|
| False positives of the detector per 100 photos, second validation set | 4.0 | +0.77 (0.13 to 1.49) |
| Overlap of the boxes (IoU), nature photos of the second validation set | 95.5 | −0.22 (−0.47 to −0.02) |
| Boxes whose size is right to within 20%, flocks | 93.8% | −0.68 (−1.40 to −0.02) |
| Rare species with location, 3,731 photos | 90.3% | −0.38 (−0.75 to −0.03) |
| Gets a species name at 98%, balanced photos without location | 63.4% | −0.40 (−0.57 to −0.21) |
| Gets a species name at 98%, balanced photos with location | 81.8% | −0.24 (−0.39 to −0.08) |
| Gets a species name at 98%, natural photos without location | 65.8% | −0.27 (−0.51 to −0.03) |
| Gets a species name at 95%, balanced photos without location | 81.4% | −0.33 (−0.51 to −0.15) |
| Gets a species name at 90%, balanced photos without location | 94.2% | −0.17 (−0.31 to −0.04) |
| Error along the edge of the cutouts, in percent | 21.07 | +0.04 (0.01 to 0.07) |

- **False positives:** the 32-bit weights have even more of them (+1.18, 0.36 to 1.95).
- **Rare species:** the loss is probably smaller than it looks. The larger file (2.5·10⁻¹⁰) gains 0.03 points on these photos and the smaller one (5·10⁻¹⁰) loses only 0.03. On the test photos, the loss is 0.20 points (−0.49 to 0.07).
- **Species names:** this is the lower confidence that the test photos also show.

## One file for the species model

Before, the native program and browsers had different files of the species model. The one for the native program took several birds at once, NaN for an unknown location, and computed the sizes of its tensors while it ran. WebGPU supports none of this. Now, all platforms use the same file:

- −9999 stands for an unknown value.
- The sizes are constants, except for the number of birds. The native program still identifies up to 8 birds at once. Browsers set the number to 1 when they open the file, as they did before.

We first tried a file that always takes one bird. On a machine of GitHub with an ARM processor, naming the 12 birds of a flock took 12% longer with it (10 to 15% in the middle half of 15 rounds), so we let the number free.

With the file that we chose, naming birds takes as long as before on the CPU, and the names are the same ([times](../../evaluation/fewer-bits/species-times.json), medians of 20 rounds in which both programs took turns):

| | One bird in each photo | 12 birds in each photo |
|---|---|---|
| Machine of GitHub with an x86 processor | 1.01 times as long | 0.96 times as long |
| Machine of GitHub with an ARM processor | 1.00 times as long | 1.00 times as long |

The new file wasn't released yet, so we timed one with the same steps and the weights of version 2.0.

## What we tried and dropped

- **Our own entropy coder.** An adaptive arithmetic coder whose statistics depend on the neighbors and the layer would make the new detector 6.7% smaller than Zstandard with its best settings (0.4 MB). With all four files, visitors would save about 1.2 MB, but would need a decoder in WebAssembly. Brotli is 5% smaller than Zstandard here, but browsers can only unpack it if the server compresses the file, and GitHub Pages doesn't.
- **Three weights in two bytes.** The detector's file before stored its 5-bit weights this way. It makes the uncompressed file smaller, but costs 0.2 MB of the download, because the compression no longer sees the single weights. This is why the file on disk is now larger.
- **Factors that fit the rounded weights again.** After the rounding, we computed the best factor for each row once more. It hardly changed anything.
- **A higher price for bits.** Between 0 and 0.1, files with the same effect have the same size to within 1%.
- **8-bit arithmetic.** We didn't try it. It would change the speed as well, but WebGPU doesn't support it.

The settings of Zstandard matter, too: a window of 128 KB and matches of at least 7 bytes make these files 1 to 3% smaller than level 19, because shorter matches are chance.

## What we didn't test

- The photos of the 14 criteria for [version 3 of the detector](small-detector.md), on which the numbers in the README are based. The numbers there are still those of version 3.0.
- Photos without any bird from everyday life, except for those in the test set.
- How accurate poses and habitats are, as opposed to whether they stay the same.
- Species that the model doesn't know.
- Real GPUs. The outputs with WebGPU come from an emulation, and those with Core ML from [a virtual Mac](../../evaluation/speed/RESULTS.md#the-smaller-files-of-31-december-2026). Beaker checks each GPU before it uses it.
- Whether other photos for the statistics give a file of the same quality. All final files come from one choice of photos.

## Making a file

```sh
cd tools/fewer_bits
python prepare.py detect PACK --out PHOTOS
python collect.py detect DETECTOR-32-bit.onnx PHOTOS --count 400 --out STATISTICS.pt  # on a GPU, 5 minutes
python quantize.py DETECTOR-32-bit.onnx --out ROUNDED.onnx --statistics STATISTICS.pt \
    --effect 1.2e-5 --damping 0.1 --price 0.08 --layers detector-layers.json
python ../finish.py detect ROUNDED.onnx --name bird-orientation-detector-v3.1.0 --like RELEASED.onnx --out DIR
```

The [README of the scripts](../../tools/fewer_bits/README.md) lists the packages that they need, and has the commands for the other models. `quantize.py` gives the same bytes for the same statistics, and `finish.py` makes the released files byte for byte from the rounded ones. We didn't keep the statistics, which had 0.2 to 0.3 GB for each model, so a new run gives files of about the same size and quality but not the same bytes. Afterwards, we simplified `quantize.py`. With statistics of 128 photos, it still gives the same weights for the detector and the species model as the version that made the files.

The work took one evening and $0.18 for a rented GPU.
