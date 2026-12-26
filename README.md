# Beaker

[![Beaker CI](https://github.com/ericphanson/beaker/actions/workflows/beaker-ci.yml/badge.svg?branch=main)](https://github.com/ericphanson/beaker/actions/workflows/beaker-ci.yml)

A command-line tool for photos of birds. It finds the birds, picks the sharpest shots of a burst, and
cuts birds out of their background. Everything runs on your own machine.

| Command | What it does |
|---|---|
| `beaker detect` | finds birds and their heads, eyes and beaks, says how sharp they are, and crops them |
| `beaker cull` | sorts photos into series and picks the sharpest of each |
| `beaker cutout` | removes the background |
| `beaker collage` | puts the birds of many photos in one picture |
| `beaker quality` | scores whole photos for technical quality and blur |
| `beaker models` | lists the models, or downloads them for later use without a network |

![A magpie with a box round its body and one round its head, and arrows for their directions](./example_bounding-box.jpg)

## Install

Beaker runs on Linux, Windows, and Macs with Apple silicon. From version 0.7.0 on, each
[release](https://github.com/ericphanson/beaker/releases/latest) has the program ready to run:

```bash
# Linux with glibc 2.38 or newer, such as Ubuntu 24.04. On a Mac: aarch64-apple-darwin
curl -L https://github.com/ericphanson/beaker/releases/latest/download/beaker-x86_64-unknown-linux-gnu.tar.gz | tar xz ./beaker
```

Or build it with [Rust](https://rustup.rs):

```bash
cargo install --git https://github.com/ericphanson/beaker beaker
```

The models are downloaded when a command first needs them: 31 MB for `detect` and `cull`, 91 MB more for
`cutout` and `collage`, 12 MB for `quality`.

## Use

Every command takes photos, folders, or patterns such as `"*.jpg"`.

```bash
beaker detect photo.jpg                      # what is there, and how sharp is it?
beaker detect --crop head,bird photos/       # save square crops
beaker detect --boxes photos/                # save copies with the boxes drawn on them
beaker detect --small-birds flock.jpg        # also search in tiles: slower, finds distant birds

beaker cull --sheet choice.html burst/       # look at the choice before you trust it
beaker cull --copy-to best/ burst/           # copy the photos to keep
beaker cull --xmp burst/                     # star ratings for photo programs

beaker cutout photo.jpg                      # a transparent PNG
beaker cutout --background white --trim photo.jpg

beaker quality --json photos/ > scores.jsonl # one JSON object per photo
```

Each photo gives one line:

```
in/example.jpg: 1 bird, head soft (blur 46), saved 2 crops
```

Results go next to the photo, or into the folder that `--output-dir` names: `example_crop-head.jpg`,
`example_boxes.jpg`, `example_cutout.png`. `--metadata` saves everything it found in
`example.beaker.toml`, and `--recursive` looks in subfolders. `beaker help detect` has the rest.

Beaker replaces only files that it made from the same photo and that nobody changed or made read-only
since, which it knows by a mark inside them. Where another file is in the way, the result gets the next
free name. Given a photo and its results together, it takes only the photo, and `cull` never compares
photos with results.

### Collage

```bash
beaker collage photos/ -o collage.png
beaker collage *.jpg -o poster.jpg --size 4000x6000 --background '#dce8f2'
```

![28 birds of many colours, cut out of their photos and laid out side by side without touching](./example_collage.jpg)

<details><summary>The photos, all from iNaturalist and in the public domain (CC0)</summary>

[Antipodean Albatross](https://www.inaturalist.org/photos/471455831), [Black-chested Jay](https://www.inaturalist.org/photos/223627503), [Boat-billed Heron](https://www.inaturalist.org/photos/283675835), [Brown-hooded Gull](https://www.inaturalist.org/photos/395926639), [Crane Hawk](https://www.inaturalist.org/photos/586105959), [Greater Hoopoe-Lark](https://www.inaturalist.org/photos/353332640), [Green-backed Kingfisher](https://www.inaturalist.org/photos/477467504), [Ibisbill](https://www.inaturalist.org/photos/502354968), [Javan Banded-Pitta](https://www.inaturalist.org/photos/740805620), [Lovely Fairywren](https://www.inaturalist.org/photos/744937315), [Madagascar Jacana](https://www.inaturalist.org/photos/452184974), [Maghreb Magpie](https://www.inaturalist.org/photos/462343295), [Pale Yellow Robin](https://www.inaturalist.org/photos/458573194), [Purple-backed Fairywren](https://www.inaturalist.org/photos/615404377), [Red Kite](https://www.inaturalist.org/photos/715111857), [Red-breasted Nuthatch](https://www.inaturalist.org/photos/738809291), [Red-crested Cardinal](https://www.inaturalist.org/photos/539850216), [Red-headed Barbet](https://www.inaturalist.org/photos/250107360), [Rusty-naped Pitta](https://www.inaturalist.org/photos/358956142), [Scaly Ground-Roller](https://www.inaturalist.org/photos/454716246), [Sooty Oystercatcher](https://www.inaturalist.org/photos/445193484), [Southern Emuwren](https://www.inaturalist.org/photos/454357842), [Southern Lapwing](https://www.inaturalist.org/photos/262790996), [Striated Caracara](https://www.inaturalist.org/photos/348290378), [Sulphur-crested Cockatoo](https://www.inaturalist.org/photos/216475738), [Swallow-tailed Gull](https://www.inaturalist.org/photos/114114264), [White-tailed Trogon](https://www.inaturalist.org/photos/470848488), [Whitehead's Trogon](https://www.inaturalist.org/photos/599774071)

</details>

Beaker cuts out each bird and fits them together by their outlines. Cutouts that you already have, with a
transparent background, are used as they are. Birds are never enlarged, so the picture is smaller than
`--size` if the photos have too few pixels. The same photos give the same collage; `--seed 1` gives
another.

### What the results mean

- **Boxes** are in pixels of the upright photo: a camera's rotation tag is applied first.
- **"Doubtful"** is a bird with a confidence below 0.7. In photos with birds, 1 in 3 of these is wrong
  (with `--small-birds` 1 in 2), and 1 in 45 of the others. `--confidence 0.7` leaves them out, and with
  them many real birds.
- **Directions** are in degrees, 0 to the right, counting towards the bottom of the photo. A bird's
  runs from tail to head, a head's from the eye to the bill.
- **Blur** runs from 0, sharp, to 100. It is measured on the head at full size, and depends little on
  contrast and noise. [How it works](./docs/blur-score/README.md)
- **Series** are shots with the same zoom and orientation, each at most 5 seconds after the one
  before (`--gap`). The best shot has the sharpest head.

### Files

JPEG, PNG, WebP, BMP and TIFF. Of raw files (CR2, CR3, NEF, ARW, DNG, RAF, ORF, RW2), beaker uses the
preview that the camera stored in them, so boxes refer to the preview. In a folder with both, it uses
the JPEG instead of the raw file of the same name. HEIC is not supported: export such photos as JPEG.

Crops, cutouts and pictures with boxes keep the photo's EXIF data, such as the time, the camera, the
copyright and, if the photo has it, the place where it was taken.

`--xmp` writes `photo.xmp` beside `photo.jpg`. [darktable](https://docs.darktable.org/usermanual/stable/en/overview/sidecar-files/sidecar-import/)
reads it when it imports the photo, digiKam if "Compatible filenames for commercial programs" is set,
and Lightroom only for raw files.

### Speed

Beaker uses CoreML on a Mac where that is faster, and an NVIDIA card if built with
`--features cuda`. `--device cpu` and `--threads 4` limit it. `tools/bench.py` measures a build of
beaker on your photos.

## Limits

- The detector misses many birds that are tiny in the frame: it finds 7 in 10 of those shorter than 5%
  of the photo's side in flocks, and 4 in 10 in everyday scenes and in photos by camera traps. In the
  latter `--small-birds` finds 6 in 10, and 1 or 2 more false birds in 10 photos, most of them called
  doubtful. In photos by camera traps without a bird it sees one in 18 of 100, against 4 without it. In
  photos of up to 1035 pixels it changes nothing.
- Some things look like a bird to it. In photos without one that had already fooled another program, it
  sees a bird in 1 of 5 and a sure one in 1 of 10; in photos of other animals in 1 of 50, and in ordinary
  photos without one in fewer than 1 of 100.
- Where a head lies in the boxes of two birds, 1 in 11 goes to the wrong one.
- The detector is untested at night, on phones and with long lenses.
  [All results](./evaluation/detector/RESULTS.md)
- The blur verdicts (sharp, soft, blurred) were set on artificially blurred photos. Trust the order
  within a series more than the words.
- Many of beaker's other rules have not been tested on large, varied data yet.
  [How they will be](./evaluation/README.md)

## Models and licence

The code is under the [Apache License 2.0](./LICENSE). The models have terms of their own:

| Model | For | Terms |
|---|---|---|
| [RF-DETR Medium, trained here](./detector/README.md) on CUB-200-2011, iNaturalist, Open Images and COCO | `detect`, `cull`, `cutout`, `collage` | **Non-commercial research and education only**, because the terms of the photos say so. Commercial use would need separate rights to the photos. |
| [BiRefNet_lite](https://github.com/ZhengPeng7/BiRefNet) | `cutout`, `collage` | MIT |
| [PaQ-2-PiQ](https://github.com/baidut/paq2piq) | `quality` | MIT |

No warranty; the models are provided as they are.

The detector marks birds, heads, eyes and beaks, and says which way birds and heads face. On test photos,
against the one that came with beaker 0.6, each at the threshold that is best for it:

| | Beaker 0.6 | Now |
|---|---|---|
| Birds found in field photos (iNaturalist 2017) | 62% | 93% |
| Birds found in flocks | 23% | 79% |
| Birds found in everyday scenes (COCO) | 29% | 66% |
| Photos of other animals in which it sees a bird | 87% | 2.1% |
| Everyday scenes without birds in which it sees one | 92% | 0.7% |
| Heads: average precision at half overlap (CUB) | .874 | .981 |
| Direction of the body, median error (CUB) | 3.6° | 2.2° |

[All results, and how it was trained](./detector/README.md)

`beaker models` shows where they are kept; `ONNX_MODEL_CACHE_DIR` names another folder.
To use another model, give `--model-path` or `--model-url`, or set `BEAKER_DETECT_MODEL_PATH`,
`BEAKER_CUTOUT_MODEL_PATH` or `BEAKER_QUALITY_MODEL_PATH`.

## Development

```bash
cargo install just cargo-nextest
just ci-dev      # format, clippy and the fast tests
just ci          # everything, as in CI
```

| Folder | What is in it |
|---|---|
| [`beaker/`](./beaker/) | the program; [how it is built](./docs/architecture.md) |
| [`beaker-gui/`](./beaker-gui/) | a window that shows detections |
| [`detector/`](./detector/) | data, training and evaluation of the detector |
| [`detect_rfdetr/`](./detect_rfdetr/) | RF-DETR with directions, which the detector is built on, and the training of the first one |
| [`cutout_model/`](./cutout_model/), [`quality_model/`](./quality_model/) | export of the other models |
| [`evaluation/`](./evaluation/) | tests of the rules that nobody trained |

The code in this repository was largely written by Claude.
