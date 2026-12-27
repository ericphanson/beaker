# Beaker

[![Beaker CI](https://github.com/ericphanson/beaker/actions/workflows/beaker-ci.yml/badge.svg?branch=main)](https://github.com/ericphanson/beaker/actions/workflows/beaker-ci.yml)

A command-line tool for photos of birds. It finds the birds, says which species they are, picks the
sharpest shots of a burst, and cuts birds out of their background. Everything runs on your own machine.

| Command | What it does |
|---|---|
| `beaker detect` | finds birds and their heads, eyes and beaks, and says how sharp they are |
| `beaker identify` | says which species the birds are |
| `beaker cull` | sorts photos into series, picks the sharpest of each, and throws out blurred ones |
| `beaker crop` | saves crops of the birds, or of their heads, eyes or beaks |
| `beaker boxes` | saves copies of the photos with the boxes drawn on them |
| `beaker cutout` | removes the background |
| `beaker collage` | puts the birds of many photos in one picture |
| `beaker quality` | scores whole photos for technical quality |
| `beaker models` | lists the models, or downloads them for later use without a network |

Each command does one thing, and they [fit together in pipes](#one-after-another), also with programs of your
own. [`beaker-gui`](./beaker-gui/) is a window to go through a day of photos and choose for yourself, with
`cull`'s proposals beside them. Both stand on a [library in Rust](#build-on-it).

![A magpie with a box round its body and one round its head, and arrows for their directions](./example_bounding-box.jpg)

## Install

Beaker runs on Linux, Windows, and Macs with Apple silicon. From version 0.7.0 on, each
[release](https://github.com/ericphanson/beaker/releases/latest) has the program ready to run:

```bash
# Linux with glibc 2.38 or newer, such as Ubuntu 24.04. On a Mac: aarch64-apple-darwin
curl -L https://github.com/ericphanson/beaker/releases/latest/download/beaker-x86_64-unknown-linux-gnu.tar.gz | tar xz ./beaker
sudo mv beaker /usr/local/bin/   # or any folder on your PATH
```

On Windows, download `beaker-x86_64-pc-windows-msvc.tar.gz` from the release and unpack `beaker.exe`.

Or build it with [Rust](https://rustup.rs):

```bash
cargo install --git https://github.com/ericphanson/beaker beaker-cli
```

The models are downloaded when a command first needs them: 31 MB for all that look for birds, 30 MB more for
`identify`, 46 MB more for `cutout` and `collage`. `quality` needs only its own, of 12 MB.

## Use

Every command takes photos, folders, patterns such as `"*.jpg"`, or [what another one found](#one-after-another).

```bash
beaker detect photo.jpg                      # what is there, and how sharp is it?
beaker detect --small-birds flock.jpg        # also search in tiles: slower, finds distant birds

beaker identify photos/                      # which species?
beaker identify --near 52.37,4.9 photos/     # surer, for photos that do not say where they were taken
beaker identify --xmp photos/                # names as keywords for photo programs
beaker identify --only osprey,larus photos/  # only the photos with an osprey or a gull of that genus

beaker crop photos/                          # square crops of the birds
beaker crop --part head,eye photos/          # of heads and eyes; --close-ups finds more eyes, but is slower

beaker cull --sheet choice.html burst/       # look at the choice before you trust it
beaker cull --min-detail 100 burst/          # keep more; 0 keeps the best of each series, even if blurred
beaker cull -o best/ burst/                  # copy the photos to keep
beaker cull --xmp burst/                     # star ratings for photo programs
                                             # these two save beaker's choice; for your own, use beaker-gui

beaker cutout photo.jpg                      # a transparent PNG
beaker cutout --background white --trim photo.jpg
curl -s "$url" | beaker cutout -o - > bird.png

beaker quality photos/                       # how would people rate them?
```

Each photo gives one line:

```
in/example.jpg: 1 bird, head soft (blur 44, detail 83), saved 1 crop
```

Pictures go next to the photo: `example_crop-head.jpg`, `example_boxes.jpg`, `example_cutout.png`. `-o` names
another place: a folder or, for one picture of one photo, a file such as `bird.png`, or `-` for standard output.
`--recursive` looks in subfolders. `beaker help crop` has the rest.

Beaker replaces only files that it made from the same photo and that nobody changed or made read-only
since, which it knows by a mark inside them. Where another file is in the way, the result gets the next
free name. A file that you name with `-o` may also be from another photo, but if it is not beaker's, or was
changed, beaker stops. Given a photo and its results together, it takes only the photo, and `cull` never
compares photos with results.

### One after another

With `--json`, a command prints [all that is known](./docs/json.md) about each photo on a line of its own.
Every command takes such lines in place of photos, from a file or through a pipe. It uses what they say and finds
out only what is missing:

```bash
beaker detect --json photos/ > birds.jsonl   # find the birds once
beaker identify birds.jsonl                  # name them
beaker cull --gap 5 birds.jsonl              # and try another gap at once, without decoding a photo

beaker identify --json --only osprey photos/ | beaker cull -o ospreys/
```

Commands in a pipe work at the same time, as each answers a line as soon as it can. Only `cull` and `collage`,
which compare photos, wait for the last one.

### Build on it

- With [jq](./docs/json.md#recipes) you can choose photos by all that beaker knows, and correct it.
- Any program can [keep `beaker` running](./docs/json.md#from-another-program) and ask it about photo after photo.
- In Rust, use the library. Its [front page](./beaker/src/lib.rs) shows how, and
  [`names.rs`](./beaker/examples/names.rs) is a small whole program:

  ```toml
  beaker = { git = "https://github.com/ericphanson/beaker" }
  ```

### Collage

```bash
beaker collage photos/ -o collage.png
beaker collage *.jpg -o poster.jpg --size 4000x6000 --background '#dce8f2'
beaker collage *.jpg -o ring.png --layout ring          # birds in a ring that look at each other
beaker collage *.jpg -o look.png --gaze 0.5,0 --spacing -12   # overlapping; all look at the top
```

![28 birds of many colours, cut out of their photos and laid out side by side without touching](./example_collage.jpg)

<details><summary>The photos, all from iNaturalist and in the public domain (CC0)</summary>

[Antipodean Albatross](https://www.inaturalist.org/photos/471455831), [Black-chested Jay](https://www.inaturalist.org/photos/223627503), [Boat-billed Heron](https://www.inaturalist.org/photos/283675835), [Brown-hooded Gull](https://www.inaturalist.org/photos/395926639), [Crane Hawk](https://www.inaturalist.org/photos/586105959), [Greater Hoopoe-Lark](https://www.inaturalist.org/photos/353332640), [Green-backed Kingfisher](https://www.inaturalist.org/photos/477467504), [Ibisbill](https://www.inaturalist.org/photos/502354968), [Javan Banded-Pitta](https://www.inaturalist.org/photos/740805620), [Lovely Fairywren](https://www.inaturalist.org/photos/744937315), [Madagascar Jacana](https://www.inaturalist.org/photos/452184974), [Maghreb Magpie](https://www.inaturalist.org/photos/462343295), [Pale Yellow Robin](https://www.inaturalist.org/photos/458573194), [Purple-backed Fairywren](https://www.inaturalist.org/photos/615404377), [Red Kite](https://www.inaturalist.org/photos/715111857), [Red-breasted Nuthatch](https://www.inaturalist.org/photos/738809291), [Red-crested Cardinal](https://www.inaturalist.org/photos/539850216), [Red-headed Barbet](https://www.inaturalist.org/photos/250107360), [Rusty-naped Pitta](https://www.inaturalist.org/photos/358956142), [Scaly Ground-Roller](https://www.inaturalist.org/photos/454716246), [Sooty Oystercatcher](https://www.inaturalist.org/photos/445193484), [Southern Emuwren](https://www.inaturalist.org/photos/454357842), [Southern Lapwing](https://www.inaturalist.org/photos/262790996), [Striated Caracara](https://www.inaturalist.org/photos/348290378), [Sulphur-crested Cockatoo](https://www.inaturalist.org/photos/216475738), [Swallow-tailed Gull](https://www.inaturalist.org/photos/114114264), [White-tailed Trogon](https://www.inaturalist.org/photos/470848488), [Whitehead's Trogon](https://www.inaturalist.org/photos/599774071)

</details>

Beaker cuts out each bird and fits them together by their outlines. It mirrors and turns the birds a little so that
they all look to the same side; `--gaze` makes them look somewhere else, `--max-turn` limits how far they are turned,
and `--no-mirror` keeps left and right as they were. A bird that looks into the camera stays as it is. Birds that are
blurred, tiny, cut off by the edge of the photo, or partly hidden by a branch are left out if there are enough others.

Cutouts that you already have, with a transparent background, are used as they are. Birds are never enlarged, so the
picture is smaller than `--size` if the photos have too few pixels. The same photos give the same collage; `--seed 1`
gives another.

### What the results mean

- **Boxes** are in pixels of the upright photo: a camera's rotation tag is applied first.
- **"Doubtful"** is a bird with a confidence below 0.7. In photos with birds, 1 in 3 of these is wrong
  (with `--small-birds` 1 in 2), and 1 in 45 of the others. `--confidence 0.7` leaves them out, and with
  them many real birds.
- **Directions** are in degrees, 0 to the right, counting towards the bottom of the photo. A bird's
  runs from tail to head, a head's from the eye to the bill.
- **Blur** runs from 0, sharp, to 100. It is measured on the middle of the head at full size, and depends
  little on contrast and noise. A soft edge shows less in a large head, so for a head of over 200 pixels, blur
  is given as if it had 200. [How it works](./docs/blur-score/README.md)
- **Sharp** is a head with a blur up to 43, **blurred** one from 63, **soft** one between them. Heads under
  some 55 pixels and birds without a visible head get no such word.
- **Detail** is the size of a head divided by the width of its edges, both in pixels: the root of its box's
  area over `pixels / resolved` in the JSON. Blurred heads have little, and so have small ones. If no head in a
  shot has a detail of 150 (`--min-detail`), `cull` does not keep it, even if it is the best of its series. So
  give it the camera's files: `example.jpg`, a copy made smaller, has 83. A bird without a visible head has no
  detail, and is not thrown out for it.
- **Species** come from the bird's looks and, if the photo has them, the place and the day. Beaker
  gives a species name only if 98 of 100 such names are right (`--sure`), and otherwise the genus, the
  family, or neither; `--json` has the five best guesses. The place is not sent anywhere.
- **Series** are shots taken at most 2 seconds after one another (`--gap`), without zooming to more than
  twice or less than half the focal length. First comes the shot with the sharpest head, the one with the
  narrowest edges in pixels; those that show no head come last. A photo that does not say when it was taken is
  a series of its own.
- **Quality** runs from 0 to 100, higher is better. It is one model's guess at how people would rate the
  photo, whatever it shows.

### Files

JPEG, PNG, WebP, BMP and TIFF. Of raw files (CR2, CR3, NEF, ARW, DNG, RAF, ORF, RW2), beaker uses the
preview that the camera stored in them, so boxes refer to the preview. In a folder with both, it uses
the JPEG instead of the raw file of the same name. HEIC is not supported: export such photos as JPEG.

Crops, cutouts and pictures with boxes keep the photo's EXIF data, such as the time, the camera, the
copyright and, if the photo has it, the place where it was taken.

`--xmp` writes `photo.xmp` beside `photo.jpg`, or `photo.jpg.xmp` if another photo of that name lies
there: `cull` puts stars there, but leaves those that you decided on in beaker-gui, and `identify`
keywords.
[darktable](https://docs.darktable.org/usermanual/stable/en/overview/sidecar-files/sidecar-import/)
reads it when it imports the photo, digiKam if "Compatible filenames for commercial programs" is
set, and Lightroom only for raw files.

### Speed

Seconds for a whole run on photos of 11 to 22 megapixels, on a MacBook Pro with an M5 Max:

| | 1 photo | 24 photos | 192 photos |
|---|---|---|---|
| `detect`, `cull` | 0.1 | 0.2 | 1.2 |
| `identify` | 0.2 | 0.4 | 2.2 |
| `cutout` | 0.4 | 1.5 | 18 |

On a Mac with Apple's own processor and macOS 15 or later, beaker runs its larger models on the GPU. The first run
with each model takes longer, because macOS prepares the model for the GPU: about 1 second as a rule, and up to
15. This happens again after an update of macOS.

<!-- metal_detect: this paragraph, and the table -->
On an M5 or later with macOS 26 or later, the detector has a faster engine, and the table is with it. Without it, with
`--device coreml`, `detect` takes 0.2, 0.4 and 1.6 seconds. Only an M5 Max with 40 GPU cores was measured.

On other computers beaker runs on the processor, or on an NVIDIA card if built with `--features cuda`. For 24
photos, the processor of the same Mac took about 10 times as long as its GPU.

The same computer gives the same results each time. Another device gives slightly other numbers: boxes move by
less than a pixel, as a rule, and birds that are equally sure may change places in the list. `--device cpu`
gives a Mac the numbers of other computers.

`--threads 4` leaves room for other programs. `tools/bench.py` measures a build of beaker on your photos.
[How the speed was measured](./evaluation/speed/RESULTS.md)

## Limits

Beaker's models and hand-made rules are tested on photos that nobody used to make them. What people had
not labelled, two AI models judged, so those numbers are provisional. [How it is done](./evaluation/README.md)

**Finding birds** ([results](./evaluation/detector/RESULTS.md))

- Birds shorter than 5% of the photo's side are often missed: beaker finds 7 in 10 of them in flocks, and 4
  in 10 in everyday scenes and in photos by camera traps.
- `--small-birds` finds 6 in 10 of the latter, at a price: 1 or 2 more false birds in 10 photos, most of them
  called doubtful. In photos by camera traps without a bird it sees one in 18 of 100, against 4 without it.
  In photos of up to 1035 pixels it changes nothing.
- In photos without a bird that had already fooled another program, beaker sees one in 1 of 5, and is sure of
  it in 1 of 10. In photos of other animals it does so in 1 of 50, and in ordinary photos without a bird in
  fewer than 1 of 100.
- Where a head lies in the boxes of two birds, 1 in 11 goes to the wrong one.
- Night, phones and long lenses are untested.

**Names**

- `identify` knows 7,306 species, two thirds of the world's birds, and hardly any pets or poultry. One in ten
  birds that it does not know gets the name of a wrong species.
- A wrong place hurts more than none: use `--anywhere` for zoos and aviaries.

**Sharpness** ([results](./evaluation/sharpness/RESULTS.md))

- Beaker's words for blur are a hint, not a judgement. Of 186 heads that both judges called sharp, it called 1
  blurred and 37 soft: 10 of the 107 with 200 pixels or more, and 27 of the 79 smaller ones. It called 1 in 30
  blurred heads sharp. For large heads this may be too kind, since the same photos chose the rule.
- A head that is too small or hidden gets no such word: 1 in 15 of the birds that the judges called sharp, 1 in
  3 of the soft and 2 in 5 of the blurred ones.
- In 101 pairs in which both judges saw the same difference, it chose the sharper photo in 78% (68 to 86). Of
  all 58 pairs in the evaluation whose blur differed by less than 5, it was right in 35, little better than a
  coin toss.

**Choosing shots** ([results](./evaluation/series/RESULTS.md))

- `cull` throws out shots by their `detail`, which is [not tested yet](./evaluation/cull/PLAN.md). On the photos
  that chose the limit, it threw out 5 in 6 of the shots that both AI judges would delete for their blur, and
  1 in 40 of those that both would keep. But of the few good shots of small heads, under 200 pixels, it threw
  out 3 in 10. If your birds are far away, lower `--min-detail`.
- `cull` goes by time and zoom, not by what the photos show. In one of seven pairs of neighbours in a
  series, each shot shows something that you would miss without it, and `--gap 1` is no better. Of the
  neighbours that belong together it joins only one pair in four. Look at the `--sheet` before you delete
  anything.
- Its order is better than chance, not an expert's. The shot that the photographer finished stood above
  another of its series in 65% of cases, one that people marked in 60%. But it came first in only 15 of one
  photographer's 72 bursts.
- It goes by the width of edges in pixels, so a small head can come before a large one that shows more. The
  two AI judges would rather keep the shot with more detail across the head, in 65% of the series where that
  is another one. The few shots that people marked speak against it, but not firmly. So this is open.
- It does not see a bad pose or a hidden head. Where one shot was spoilt and another was not, it kept the
  spoilt one in 24% (9 to 43%: few examples).

**Cutting out** ([results](./evaluation/cutout/RESULTS.md))

- On varied photos one cutout in five has to be done again: over a tenth of the bird is missing, as much of
  something else is left, or one of several birds is not there. It is one in nine where a bird fills most of
  the photo, more than one in three with several birds or something in front of the bird, and one in two where
  the birds are shorter than a tenth of the photo's side. Beaker cannot tell which.
- Most missing birds are ones that `detect` did not find. It drops birds with a confidence below 0.5, now and
  then a large one.
- `cutout` shows nothing outside the box that `detect` finds, so toes, a tail or a wing that reach out of it
  are cut off. What the bird touches within the box, such as a branch, can stay.

## Models and licence

The code is under the [Apache License 2.0](./LICENSE). The models have terms of their own:

| Model | For | Terms |
|---|---|---|
| [RF-DETR Medium, trained here](./detector/README.md) on CUB-200-2011, iNaturalist, Open Images and COCO | `detect`, `identify`, `cull`, `crop`, `boxes`, `cutout`, `collage` | **Non-commercial research and education only**, because the terms of the photos say so. Commercial use would need separate rights to the photos. |
| [Species model, trained here](./identify/README.md) on iNaturalist, starting from [DINOv2](https://github.com/facebookresearch/dinov2) | `identify` | The same |
| [BiRefNet_lite](https://github.com/ZhengPeng7/BiRefNet) | `cutout`, `collage` | MIT |
| [PaQ-2-PiQ](https://github.com/baidut/paq2piq) | `quality` | MIT |

No warranty; the models are provided as they are.

Labels by others that the tests use are under [the terms of those who made them](./evaluation/detector/PLAN.md#photos),
some for non-commercial use only.

The detector marks birds, heads, eyes and beaks, and says which way birds and heads face. The table compares
it, on test photos, with the one that came with beaker 0.6: this one at beaker's usual thresholds, the old
one at those that are best for it.

| | Beaker 0.6 | Now |
|---|---|---|
| Birds found in field photos (iNaturalist 2017) | 62% | 92% |
| Birds found in flocks | 23% | 76% |
| Birds found in everyday scenes (COCO) | 29% | 63% |
| Photos of other animals in which it sees a bird | 87% | 1.8% |
| Everyday scenes without birds in which it sees one | 92% | 0.5% |
| Heads: average precision at half overlap (CUB) | .874 | .981 |
| Direction of the body, median error (CUB) | 3.6° | 2.2° |

[All results, and how it was trained](./detector/README.md)

The species model names the right species in 87% of 19,344 photos by people whose photos it never saw,
as they come in on iNaturalist, and in 94% if it knows the place and the day.
[All results, and how it was trained](./identify/README.md)

`beaker models` shows where they are kept; `ONNX_MODEL_CACHE_DIR` names another folder.
To use another model, give `--model-path` or `--model-url`, or set `BEAKER_DETECT_MODEL_PATH`,
`BEAKER_IDENTIFY_MODEL_PATH`, `BEAKER_CUTOUT_MODEL_PATH` or `BEAKER_QUALITY_MODEL_PATH`.

## Development

```bash
cargo install just cargo-nextest
just ci-dev      # clippy and the fast tests
just ci          # everything, as in CI
```

| Folder | What is in it |
|---|---|
| [`beaker/`](./beaker/) | the library that does the work; [how it is built](./docs/architecture.md) |
| [`beaker-cli/`](./beaker-cli/) | the program `beaker` |
| [`beaker-gui/`](./beaker-gui/) | a window to go through a day of photos and pick the ones to keep |
| [`detector/`](./detector/) | data, training and evaluation of the detector |
| [`identify/`](./identify/) | data, training and evaluation of the species model |
| [`detect_rfdetr/`](./detect_rfdetr/) | RF-DETR with directions, which the detector is built on, and the training of the first one |
| [`cutout_model/`](./cutout_model/), [`quality_model/`](./quality_model/) | export of the other models |
| [`evaluation/`](./evaluation/) | tests of the rules that nobody trained |

The code in this repository was largely written by Claude.
