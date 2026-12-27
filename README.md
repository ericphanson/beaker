# Beaker

[![Beaker CI](https://github.com/ericphanson/beaker/actions/workflows/beaker-ci.yml/badge.svg?branch=main)](https://github.com/ericphanson/beaker/actions/workflows/beaker-ci.yml)

Beaker is a command-line tool for bird photos. It detects birds along with their heads, eyes and beaks, identifies the species, and measures how sharp each head is. It can also crop the birds, remove the background, and pick the sharpest shots from a burst.

All models run on your own computer, and your photos are never uploaded.

![A magpie with bounding boxes around its body and its head, and arrows showing which way each of them is facing](./example_bounding-box.jpg)

| Command | Description |
|---|---|
| `beaker detect` | Detect birds, heads, eyes and beaks, and measure how sharp the heads are |
| `beaker identify` | Identify the species of each bird |
| `beaker crop` | Save crops of the birds, or of their heads, eyes or beaks |
| `beaker boxes` | Save copies of the photos with bounding boxes drawn on them |
| `beaker cutout` | Remove the background |
| `beaker cull` | Group similar shots into series and pick the sharpest shot of each |
| `beaker collage` | Arrange the birds from many photos in one picture |
| `beaker quality` | Score the technical quality of whole photos |
| `beaker models` | List the models, or download them for offline use |

There is also a [desktop app](#desktop-app) for going through a day's worth of photos, and a [Rust library](#rust-library).

## Installation

Beaker runs on Linux, Windows, and Macs with Apple silicon. Starting with version 0.7.0, each [release](https://github.com/ericphanson/beaker/releases/latest) includes prebuilt binaries. On Linux (x86-64, with glibc 2.38 or newer, such as Ubuntu 24.04):

```bash
curl -L https://github.com/ericphanson/beaker/releases/latest/download/beaker-x86_64-unknown-linux-gnu.tar.gz | tar xz ./beaker
sudo mv beaker /usr/local/bin/
```

On a Mac, run the same commands with `beaker-aarch64-apple-darwin.tar.gz`. The binary is not notarized by Apple, so macOS may refuse to open it if you download it with a browser instead of `curl`. On Windows, download `beaker-x86_64-pc-windows-msvc.tar.gz` and extract `beaker.exe`.

You can also build it from source with [Rust](https://rustup.rs) 1.93 or newer:

```bash
cargo install --git https://github.com/ericphanson/beaker beaker-cli
```

Beaker downloads each model the first time a command needs it. The detector (31 MB) is used by every command except `quality`. `identify` needs another 30 MB, `cutout` and `collage` another 46 MB, and `quality` 12 MB. To download everything in advance, run `beaker models --download`.

## Quick start

```bash
beaker detect photos/                      # list the birds in each photo and how sharp they are
beaker identify photos/                    # identify the species
beaker crop --part head photos/            # save a square crop of each head
beaker cutout photo.jpg                    # remove the background and save a transparent PNG
beaker cull --sheet choice.html photos/    # pick the sharpest shots, and show them on an HTML page
beaker collage photos/ -o collage.png      # arrange all the birds in one picture
```

You can pass photos, directories, or glob patterns such as `"*.jpg"`. Add `--recursive` to include subdirectories. JPEG, PNG, WebP, BMP, TIFF and the most common RAW formats are supported, but HEIC is not. To see all options of a command, run for example `beaker help crop`.

This repository has two example photos, one of a magpie and one of two parakeets:

```console
$ beaker detect example.jpg example-2-birds.jpg
example.jpg: 1 bird, head soft (blur 44, detail 83)
example-2-birds.jpg: 2 birds, sharpest head soft (blur 44, detail 144)
3 birds in 2 of 2 photos
```

These commands save the pictures below as `example_crop-head.jpg` and `example_cutout.png`, and `beaker boxes example.jpg` saves the one at the top of this page as `example_boxes.jpg`:

```console
$ beaker crop --part head example.jpg
example.jpg: 1 bird, head soft (blur 44, detail 83), saved 1 crop
$ beaker cutout --trim example.jpg
example.jpg: 1 bird cut out, saved example_cutout.png
```

| Original | `crop --part head` | `cutout --trim` |
|---|---|---|
| ![A magpie standing on a lawn](./example.jpg) | ![The head of the magpie](./example_crop_head.jpg) | ![The magpie without the background](./example_cutout.png) |

## Usage

### Identifying birds

```bash
beaker identify photos/
beaker identify --near 52.37,4.9 photos/       # set the location of photos that don't have one
beaker identify --only osprey,larus photos/    # only list photos of ospreys, or of gulls in the genus Larus
beaker identify --xmp photos/                  # save the names as keywords in XMP sidecar files
```

The species model looks at the bird, and also takes the location and date into account if the photo's metadata contains them. In our tests, that increased the accuracy from 87% to 94%, so it is worth adding `--near` if your camera doesn't record the location. By default, beaker only reports a species if it is confident enough that 98% of such answers are correct. Otherwise, it falls back to the genus or the family:

```console
$ beaker identify example.jpg
example.jpg: genus Pica (True Magpies) 99%, species uncertain
$ beaker identify --near 52.37,4.9 example.jpg
example.jpg: Eurasian Magpie (Pica pica) 98%
```

Use `--sure 95` to get more species names, of which about 95% are correct. For photos from zoos and aviaries, use `--anywhere`, which ignores the location.

### Crops and cutouts

```bash
beaker crop --part head,eye photos/                         # crop heads and eyes instead of whole birds
beaker crop --padding 0.5 photos/                           # leave more space around the bird
beaker cutout --background white --trim photo.jpg           # white background, trimmed to the bird
curl -s "$url" | beaker cutout -o - > bird.png              # read from stdin, write to stdout
```

Crops are square, and each bird or part gets its own file. A cutout contains all the birds in the photo. `beaker cutout --any-subject` also works for photos of something other than birds.

### Culling

<!-- cull: numbers follow from evaluation/cull -->

```bash
beaker cull --sheet choice.html photos/    # show which shots would be kept, on an HTML page
beaker cull -o best/ photos/               # copy the photos to keep to another directory
beaker cull --xmp photos/                  # save star ratings in XMP sidecar files
```

`beaker cull` groups photos into series of similar shots, ranks each series by how sharp the bird's head is, and suggests which shot to keep. It never moves or deletes your photos.

Two consecutive shots belong to the same series if they were taken at most 2 seconds apart (`--gap`) and the focal length changed by less than a factor of 2. In each series, the shot whose head has the narrowest edges, measured in pixels, comes first, and shots without a visible head come last. A photo without a capture time is a series of its own.

The best shot of a series can still be blurry, so `cull` also rejects every shot in which no head has a [detail](#what-the-results-mean) of at least 150, even if that leaves nothing of the series. Use `--min-detail` to change this limit, or `--min-detail 0` to always keep the best shot. The limit is meant for full-size files from the camera: `example.jpg` was scaled down and only has a detail of 83. A shot without a visible head has no detail value and is not rejected for that reason.

Look at the `--sheet` before you delete anything, because the choices are far from perfect ([evaluation](./evaluation/series/RESULTS.md)):

- **The detail limit is [not tested yet](./evaluation/cull/PLAN.md).** On the photos that we used to choose it, it rejected 5 in 6 of the shots that two AI judges would both delete because of blur, and 1 in 40 of the shots that both would keep. However, there were only a few good shots with heads smaller than 200 pixels, and it rejected 3 in 10 of those. If your birds are usually far away, use a lower limit.
- **Series are based on time and focal length, not on what the photos show.** In about 1 in 7 pairs of neighboring shots in a series, each shot shows something that is missing from the other, and `--gap 1` does not improve this. Conversely, only 1 in 4 pairs of neighboring shots that do belong together end up in the same series.
- **The ranking is better than chance, but it does not replace your own judgment.** A shot that the photographer had developed into a finished photo ranked above another shot of the same series in 65% of the cases, and a shot that people had marked as one of the best on Wikimedia Commons did so in 60%. In 72 bursts by one photographer, the finished shot came first in only 15.
- **A small head can rank above a larger one that shows more detail**, because `cull` compares edge widths in pixels. In series where this makes a difference, the AI judges preferred the shot with more detail 65% of the time. The few shots that people had marked suggest the opposite, although not conclusively, so we have not changed this yet.
- **Bad poses and hidden heads are not recognized.** In series where one shot was spoiled and another was not, `cull` kept the spoiled one in 24% of the cases (9 to 43%, from only a few examples).

### Collages

![28 colorful birds, cut out of their photos and arranged side by side without touching](./example_collage.jpg)

`beaker collage photos/ -o collage.png` cuts the birds out of all photos and arranges them in one picture by their outlines, without overlaps. Use `--size` and `--background` to choose the size and color of the picture, and `--seed` to get a different arrangement.

<details><summary>Photo credits (all from iNaturalist, CC0)</summary>

[Antipodean Albatross](https://www.inaturalist.org/photos/471455831), [Black-chested Jay](https://www.inaturalist.org/photos/223627503), [Boat-billed Heron](https://www.inaturalist.org/photos/283675835), [Brown-hooded Gull](https://www.inaturalist.org/photos/395926639), [Crane Hawk](https://www.inaturalist.org/photos/586105959), [Greater Hoopoe-Lark](https://www.inaturalist.org/photos/353332640), [Green-backed Kingfisher](https://www.inaturalist.org/photos/477467504), [Ibisbill](https://www.inaturalist.org/photos/502354968), [Javan Banded-Pitta](https://www.inaturalist.org/photos/740805620), [Lovely Fairywren](https://www.inaturalist.org/photos/744937315), [Madagascar Jacana](https://www.inaturalist.org/photos/452184974), [Maghreb Magpie](https://www.inaturalist.org/photos/462343295), [Pale Yellow Robin](https://www.inaturalist.org/photos/458573194), [Purple-backed Fairywren](https://www.inaturalist.org/photos/615404377), [Red Kite](https://www.inaturalist.org/photos/715111857), [Red-breasted Nuthatch](https://www.inaturalist.org/photos/738809291), [Red-crested Cardinal](https://www.inaturalist.org/photos/539850216), [Red-headed Barbet](https://www.inaturalist.org/photos/250107360), [Rusty-naped Pitta](https://www.inaturalist.org/photos/358956142), [Scaly Ground-Roller](https://www.inaturalist.org/photos/454716246), [Sooty Oystercatcher](https://www.inaturalist.org/photos/445193484), [Southern Emuwren](https://www.inaturalist.org/photos/454357842), [Southern Lapwing](https://www.inaturalist.org/photos/262790996), [Striated Caracara](https://www.inaturalist.org/photos/348290378), [Sulphur-crested Cockatoo](https://www.inaturalist.org/photos/216475738), [Swallow-tailed Gull](https://www.inaturalist.org/photos/114114264), [White-tailed Trogon](https://www.inaturalist.org/photos/470848488), [Whitehead's Trogon](https://www.inaturalist.org/photos/599774071)

</details>

## Output files

By default, beaker saves images next to the original photo, for example as `photo_crop-head.jpg`, `photo_boxes.jpg` and `photo_cutout.png`. Use `-o` to choose another output directory. If there is only one image to save, `-o` can also be a file such as `bird.png`, or `-` for stdout.

Beaker never overwrites your photos. It will replace its own earlier output for the same photo, unless you have edited the file or made it read-only since. If any other file already has the name, beaker picks another one. Images created by beaker are skipped when you process a directory that also contains the original photos.

Crops, cutouts and copies with bounding boxes keep the EXIF metadata of the photo, including the location if it has one, so keep that in mind before you share them.

[docs/reference.md](./docs/reference.md) has the details, along with the supported file formats and which photo editors read the XMP files.

## JSON output and pipes

With `--json`, every command prints one JSON object per photo, on a line of its own ([JSON Lines](https://jsonlines.org)). Every command also accepts this format as input, from a file or a pipe. It reuses the results that are already there and only runs the models that are still needed. This way you can run detection once and then try different settings:

```bash
beaker detect --json photos/ > birds.jsonl
beaker identify birds.jsonl
beaker cull --gap 5 birds.jsonl
```

You can also combine commands, or filter the records with other tools such as [jq](https://jqlang.org):

```bash
# Draw bounding boxes that are labeled with the species
beaker identify --json photos/ | beaker boxes -o labeled/

# Copy the best shots of ospreys
beaker identify --json --only osprey photos/ | beaker cull -o ospreys/

# List all photos with a sharp bird
beaker detect --json photos/ | jq -r 'select(any(.birds[]?; .sharpness.verdict == "sharp")) | .photo'
```

[docs/json.md](./docs/json.md) describes all fields, and has more examples, including how to use beaker from Python.

## What the results mean

- **Confidence** goes from 0 to 1. Birds below 0.5 are not reported, and birds below 0.7 are marked as "doubtful". In photos with birds, about a third of the doubtful birds are false positives, compared to 2% of the others. Use `--confidence 0.7` to leave out the doubtful ones, but note that most of them are real birds.
- **Blur** goes from 0 (sharp) to 100 (very blurry). It is measured at full resolution on the center of the head, and is fairly insensitive to contrast and noise. A blur of up to 43 is labeled "sharp", 63 or more "blurred", and anything in between "soft". Heads smaller than about 55 pixels are too small to judge. Since the same blur is less noticeable on a large head, heads over 200 pixels are scored as if they were scaled down to 200 pixels. [How it works](./docs/blur-score/README.md)
- **Detail** is the size of the head divided by the width of its edges, both in pixels. It is low if the head is blurry, but also if it is small. `cull` rejects shots with a detail below 150.
- **Quality** goes from 0 to 100, where higher is better. It is a model's estimate of how people would rate the technical quality of the photo as a whole, and has nothing to do with birds.

All coordinates are in pixels of the upright photo, after applying the EXIF orientation.

## Desktop app

[`beaker-gui`](./beaker-gui/) is a desktop app for going through a day's worth of photos. It shows each series along with the choices of `beaker cull`, and lets you compare the shots at 100% and decide for yourself which ones to keep. It is not part of the releases yet, so you need to build it from a clone of this repository:

```bash
cargo run --release --manifest-path beaker-gui/Cargo.toml -- photos/
```

## Rust library

The commands are a thin layer on top of a library, which you can use in your own programs:

```toml
[dependencies]
beaker = { git = "https://github.com/ericphanson/beaker" }
```

The [crate documentation](./beaker/src/lib.rs) starts with an example, and [`names.rs`](./beaker/examples/names.rs) is a small complete program that identifies birds.

## Performance

On Macs with macOS 15 or newer, beaker runs its larger models on the GPU. Here is how long it takes on a MacBook Pro with an M5 Max, for photos of 11 to 22 megapixels:

| | 1 photo | 24 photos | 192 photos |
|---|---|---|---|
| `detect`, `cull` | 0.2 s | 0.4 s | 2 s |
| `identify` | 0.2 s | 0.5 s | 4 s |
| `cutout` | 0.4 s | 1.5 s | 20 s |

On other computers, beaker uses the CPU, or an NVIDIA GPU if you build it with `--features cuda`. For 24 photos, the CPU of the same MacBook took 5 to 14 times as long as its GPU. [More on speed and devices](./docs/reference.md#speed-and-devices)

## Limitations

We test beaker's models, and also the hand-written rules around them, on photos that were not used to develop them. Where the photos had no suitable labels, two AI models labeled them, so those numbers are provisional. [`evaluation/`](./evaluation/README.md) describes the method and has all results.

**Detection** ([evaluation](./evaluation/detector/RESULTS.md))

- Small birds are often missed. Of the birds that are smaller than about 5% of the photo's width, beaker finds about 70% in photos of flocks, but only about 40% in everyday scenes and camera-trap photos.
- `--small-birds` increases this to about 60% for camera-trap photos, but it also adds 1 or 2 false positives per 10 photos, most of which are marked as doubtful. In camera-trap photos without birds, it increases the percentage of photos with a false positive from 4% to 18%. It has no effect on photos of up to 1035 pixels.
- In ordinary photos without a bird, false positives are rare: they occur in fewer than 1% of everyday scenes and in 2% of photos of other animals. But if something in the photo looks like a bird, beaker can be fooled. In photos that another model had mistaken for bird photos, beaker reports a bird in 20%, and a confident one in 10%.
- If a head is inside the bounding boxes of two birds, it is assigned to the wrong one in about 9% of the cases.
- Photos taken at night, with a phone or with a long lens are not covered by our tests.

**Species**

- The model knows 7,306 species, which is about two thirds of all bird species. It has seen hardly any pets or poultry. About 10% of birds of unknown species get the name of a wrong species.
- A wrong location is worse than no location, so use `--anywhere` if the bird is not in the wild.

**Sharpness** ([evaluation](./evaluation/sharpness/RESULTS.md))

- The labels are only a rough guide, and tend to be too strict. Of 186 heads that two AI judges both called sharp, beaker labeled 37 as soft, mostly heads smaller than 200 pixels, and 1 as blurred. It labeled about 1 in 30 blurred heads as sharp. These numbers may be somewhat optimistic, because we chose the rule for large heads using the same photos.
- When both judges agreed on which of two photos is sharper, beaker agreed with them in 78% of 101 pairs (95% confidence interval: 68 to 86%). If the blur scores differ by less than 5, the order is hardly better than a coin toss: it was correct in 35 of 58 pairs.

**Cutouts** ([evaluation](./evaluation/cutout/RESULTS.md))

- About 1 in 5 cutouts has a serious error, meaning that more than a tenth of the bird is missing, a similar amount of something else is left, or one of several birds is missing. This depends on the photo: it is 1 in 9 if the bird fills most of the frame, more than 1 in 3 if there are several birds or something in front of the bird, and 1 in 2 if all birds are shorter than a tenth of the photo's longer side. Beaker cannot tell which cutouts are affected.
- Most missing birds were already missed by the detector. Occasionally, this happens to a large bird whose confidence is just below 0.5.
- Everything outside the detected bounding box is removed, so toes, a tail or a wing that stick out of the box are cut off. Things that touch the bird inside the box, such as a branch, may remain.

See [Culling](#culling) for the limitations of `beaker cull`.

## Models

### Detector

Used by all commands except `quality`. It was trained for beaker, see [`detector/`](./detector/README.md) for the details.

- **Architecture:** RF-DETR Medium, about 30M parameters, with an additional output for the orientation of birds and heads
- **Training data:** 117,000 photos from CUB-200-2011, iNaturalist, Open Images and COCO, 42,000 of them without a bird. Only CUB-200-2011 has labels for heads, eyes and beaks. In the other photos, those were labeled by a model trained on CUB-200-2011.
- **Classes:** 4 (bird, head, eye, beak)
- **Input size:** 576x576 pixels
- **File size:** 31 MB, with weights quantized to 8 bits

These are the results of `beaker detect` with its default settings on the held-out test set of [`evaluation/detector`](./evaluation/detector/RESULTS.md), which has 1,401 birds in photos that were not used for training. Parentheses contain 95% confidence intervals.

| Class | Precision | Recall |
|---|---|---|
| bird, all sizes | confident: 97.8% (95.9 to 99.1), doubtful: 71% (58 to 84) | 88.7% (80.4 to 94.6) |
| bird, at least 10% of the photo's width | | 96.8% (95.8 to 97.8) |
| head | 97.2% (94.8 to 98.9) | 94.5% (91.9 to 96.8) |
| eye | 94.0% (91.6 to 96.3) | 91.6% (88.5 to 94.3) |
| beak | 96.1% (93.8 to 98.0) | 89.7% (86.2 to 92.7) |

The precision for birds only counts photos with birds. The median error of the orientation is 2.2° for birds and 2.9° for heads, measured on CUB-200-2011. The orientation of a bird is the direction from its tail to its head, and that of a head is the direction from the eye to the beak.

The detector of beaker 0.6 was only trained on CUB-200-2011, which has mostly large birds and no photos without birds. The new one finds 92% instead of 62% of the birds in field photos and 76% instead of 23% in flocks. In photos of other animals, it reports a bird in 1.8% instead of 87% of the photos. [`detector/README.md`](./detector/README.md#results) has the full comparison, including the average precision.

### Species model

Used by `identify`. It was also trained for beaker, see [`identify/`](./identify/README.md).

- **Architecture:** a [DINOv2](https://github.com/facebookresearch/dinov2) ViT-S/14 for the image (about 25M parameters), and a small network that predicts how common each species is at a given location and time of year (about 4M parameters)
- **Training data:** iNaturalist photos with confirmed identifications, 30 to 130 per species, and 29 million observations for the location network
- **Classes:** 7,306 species, with their genera and families
- **Input size:** 336x336 pixels, cropped around the bird
- **File size:** 30 MB, with weights quantized to 8 bits

The test photos are a random sample of 19,344 iNaturalist photos, by people whose photos were not used for training:

| | Species | Species in top 5 | Genus | Family |
|---|---|---|---|---|
| Without location and date | 87.3% | 95.8% | 93.4% | 96.4% |
| With location and date | 93.6% | 97.7% | 95.4% | 97.4% |

With the default setting of `--sure 98`, beaker gives a species name for 70% of these photos without location, and for 85% with it.

### Cutout model

`cutout` and `collage` use [BiRefNet_lite](https://github.com/ZhengPeng7/BiRefNet), an off-the-shelf model with about 45M parameters. It has not been finetuned, only converted to 8-bit weights (46 MB). Its input is 768x768 pixels, cropped around the birds.

On 1,347 test photos, 21.8% of the cutouts have a serious error (19.4 to 24.3%), as defined under [Limitations](#limitations). With ISNet, which beaker 0.6 used, the failure rate is 16.1 points higher. In photos without birds, beaker produces a cutout in 1.6% of the cases (0.9 to 2.4%).

### Quality model

`quality` uses [PaQ-2-PiQ](https://github.com/baidut/paq2piq), an off-the-shelf model with about 12M parameters (12 MB). It has not been finetuned on photos of birds.

## License

The code is licensed under the [Apache License 2.0](./LICENSE). The models have their own terms:

| Model | Terms |
|---|---|
| Detector, species model | **Non-commercial research and education only**, because they were trained on photos that come with this restriction. Commercial use would require separate rights to the photos. |
| BiRefNet_lite, PaQ-2-PiQ | MIT |

The models are provided as is, without any warranty. The evaluation uses labels from several public datasets, some of which are also limited to non-commercial use ([list](./evaluation/detector/PLAN.md#photos)).

## Development

```bash
cargo install --locked just cargo-nextest
just ci-dev      # clippy and unit tests
just ci          # all checks and tests, as in CI
```

| Directory | Contents |
|---|---|
| [`beaker/`](./beaker/) | The Rust library ([architecture](./docs/architecture.md)) |
| [`beaker-cli/`](./beaker-cli/) | The command-line tool |
| [`beaker-gui/`](./beaker-gui/) | The desktop app |
| [`detector/`](./detector/), [`identify/`](./identify/) | Data preparation, training and evaluation of the detector and the species model |
| [`detect_rfdetr/`](./detect_rfdetr/) | The fork of RF-DETR that adds orientations, and the training code of the first detector |
| [`cutout_model/`](./cutout_model/), [`quality_model/`](./quality_model/) | Export of the other two models |
| [`evaluation/`](./evaluation/) | Tests of the hand-written rules |

See [`.github/copilot-instructions.md`](./.github/copilot-instructions.md) for more on the development workflow.

The code in this repository was largely written by Claude.
