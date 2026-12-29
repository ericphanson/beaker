# Beaker

[![Beaker CI](https://github.com/ericphanson/beaker/actions/workflows/beaker-ci.yml/badge.svg?branch=main)](https://github.com/ericphanson/beaker/actions/workflows/beaker-ci.yml)

Beaker is a command-line tool for bird photos. It detects birds along with their heads, eyes and beaks, identifies the species, measures how sharp each head is, and recognizes flying birds and the habitat. It can also crop the birds, remove the background, and pick the sharpest shots from a burst.

The models run locally, so your photos never leave your computer. Note that the detector and the species model may only be used for non-commercial research and education (see [License](#license)).

![A magpie with bounding boxes around its body and its head, and arrows showing which way each of them is facing](./example_bounding-box.jpg)

| Command | Description |
|---|---|
| `beaker detect` | Detect birds, heads, eyes and beaks, measure how sharp the heads are, and predict the pose of each bird and the habitat |
| `beaker identify` | Identify the species of each bird |
| `beaker crop` | Save crops of the birds, or of their heads, eyes or beaks |
| `beaker boxes` | Save copies of the photos with bounding boxes drawn on them |
| `beaker cutout` | Remove the background |
| `beaker cull` | Group similar shots into series and pick the best shot of each |
| `beaker collage` | Arrange the birds from many photos in one picture |
| `beaker quality` | Score the technical quality of whole photos |
| `beaker models` | List the models, or download them for offline use |

There is also a [GUI](#gui) for all of this, which you can [try in your browser](https://ericphanson.github.io/beaker/), and a [Rust library](#rust-library).

## Installation

Beaker runs on Linux, Windows, and Macs with Apple silicon. Starting with version 0.7.0, each [release](https://github.com/ericphanson/beaker/releases/latest) includes prebuilt binaries. The Linux binary is for x86-64 and needs glibc 2.38 or newer, which Ubuntu 24.04 has, for example. To install it, run:

```bash
curl -L https://github.com/ericphanson/beaker/releases/latest/download/beaker-x86_64-unknown-linux-gnu.tar.gz | tar xz ./beaker
sudo mv beaker /usr/local/bin/
```

On a Mac, run the same commands with `beaker-aarch64-apple-darwin.tar.gz`. The binary is not notarized by Apple, so macOS may refuse to open it if you download it with a browser instead of `curl`. In that case, run `xattr -d com.apple.quarantine beaker`. On Windows, download `beaker-x86_64-pc-windows-msvc.tar.gz` and extract `beaker.exe`. If Windows says that `MSVCP140.dll` is missing, install the [Visual C++ runtime](https://aka.ms/vs/17/release/vc_redist.x64.exe) from Microsoft.

You can also build it from source with [Rust](https://rustup.rs) 1.93 or newer:

```bash
cargo install --git https://github.com/ericphanson/beaker beaker-cli
```

Beaker downloads each model the first time a command needs it. The detector (32 MB) is used by every command except `quality`. `identify` needs another 21 MB, `cutout` and `collage` another 3 MB (`collage` also uses the model of `identify` if it shows names), and `quality` 2 MB. To download everything in advance, run `beaker models --download`.

If you are upgrading from version 0.6, note that many options have changed. [Upgrading from 0.6](./docs/reference.md#upgrading-from-06) lists the new ones.

## Quick start

```bash
beaker detect photos/                      # list the birds in each photo, their sharpness and pose, and the habitat
beaker identify photos/                    # identify the species
beaker crop --part head photos/            # save a square crop of each head
beaker cutout photo.jpg                    # remove the background and save a transparent PNG
beaker cull --sheet choice.html photos/    # pick the best shots, and show them on an HTML page
beaker collage photos/ -o collage.png      # arrange all the birds in one picture
```

You can pass photos, directories, or glob patterns such as `"*.jpg"`. Add `--recursive` to include subdirectories. JPEG, PNG, WebP, BMP, TIFF and the most common RAW formats are supported, but HEIC is not. To see all options of a command, run for example `beaker help crop`.

This repository has two example photos, one of a magpie and one of two parakeets:

```console
$ beaker detect example.jpg example-2-birds.jpg
example.jpg: 1 bird on the ground, head soft (blur 44, detail 8.2), habitat: town or garden
example-2-birds.jpg: 2 birds, 1 on the ground, best head soft (blur 47, detail 10.8), habitat: town or garden
Found 3 birds in 2 of 2 photos
```

Each line shows the number of birds and their poses, how sharp the head is that shows the most detail, and the habitat. Poses and habitats are left out if they are uncertain, as for the second parakeet. [What the results mean](#what-the-results-mean) explains the poses, the label ("soft"), the blur score and the detail.

The next two commands create the pictures below. The one at the top of this page was made with `beaker boxes example.jpg`.

```console
$ beaker crop --part head example.jpg
example.jpg: 1 bird on the ground, head soft (blur 44, detail 8.2), saved 1 crop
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
beaker identify --location 52.37,4.9 photos/   # set the location of photos that don't have one
beaker identify --only osprey,larus photos/    # only list photos of ospreys, or of gulls in the genus Larus
beaker identify --xmp photos/                  # save the names as keywords in XMP sidecar files
```

If the photo's metadata contains the location and date, beaker uses them to narrow down the species. In our tests, this increased the accuracy from 88% to 94%, so it is worth adding `--location` if your camera doesn't record the location.

By default, beaker is cautious: its confidence threshold is chosen so that about 98% of the species it reports are correct. If it is less certain than that, it only reports the genus or the family, or leaves the bird unidentified if even the family is uncertain:

```console
$ beaker identify example.jpg
example.jpg: genus Pica (True Magpies) 99%, species uncertain
$ beaker identify --location 52.37,4.9 example.jpg
example.jpg: Eurasian Magpie (Pica pica) 97%
```

Use `--accuracy 95` to get more species names, of which about 95% are correct. For photos from zoos and aviaries, use `--ignore-location`.

### Crops and cutouts

```bash
beaker crop --part head,eye photos/                         # crop heads and eyes instead of whole birds
beaker crop --padding 0.5 photos/                           # leave more space around the bird
beaker cutout --background white --trim photo.jpg           # white background, trimmed to the bird
curl -s "$url" | beaker cutout -o - > bird.png              # read from stdin, write to stdout
```

Crops are square, and each bird or part gets its own file. A cutout contains all the birds in the photo. `beaker cutout --any-subject` also works for photos of something other than birds. It uses a more general model, which has 46 MB and takes about four times as long.

### Culling

<!-- cull: the numbers come from evaluation/cull/RESULTS.md and evaluation/series/RESULTS.md -->

```bash
beaker cull --sheet choice.html photos/    # show which shots would be kept, on an HTML page
beaker cull -o best/ photos/               # copy the photos to keep to another directory
beaker cull --xmp photos/                  # save star ratings in XMP sidecar files
beaker cull --min-detail 11.5 photos/      # also reject the best shot of a series if it is blurry
beaker cull --keep all --min-detail 11.5 photos/   # keep every sharp shot instead of the best one
beaker cull --by-pose photos/              # keep the best shot of each pose in a series
```

`beaker cull` groups photos into series of similar shots, ranks the shots of each series by how much you can see of the bird's head, and suggests which shot to keep. It never moves or deletes your photos.

Two consecutive shots in the same directory belong to the same series if they were taken at most 2 seconds apart (`--gap`) and the focal length changed by at most a factor of 2. A photo without a capture time forms its own series. Within a series, shots are ranked by the size of the bird's head divided by the width of its edges, so a head ranks higher if it is sharper or if it is larger. Shots without a visible head come last, and photos in which beaker does not detect a bird are never kept.

By default, `cull` keeps the best shot of every series, even if all of them are blurry, because we have not found a reliable way to tell blurry shots from good ones. To reject blurry shots anyway, use `--min-detail`. This rejects every shot in which no head has the given [detail](#what-the-results-mean), even if nothing is left of the series. In our [test on new photos](./evaluation/cull/RESULTS.md), a limit of 11.5 had these effects:

| | Rejected | 95% confidence interval |
|---|---|---|
| Blurry shots, which two AI judges would both delete | 78% | 63 to 89% |
| Good shots, which both would keep | 8% | 3 to 15% |
| Good shots with a head smaller than 200 pixels (only 16 shots) | 38% | 13 to 65% |

If your birds are usually far away, use a lower limit. Don't use 11.5 for photos that were scaled down, because they have less detail: after we scaled the same photos to 1,024 pixels, it rejected 45% of the good shots.

If you want to keep every pose of a bird, and not only the best shot, use `--by-pose`. It compares where the head is and which way the bird and its head face, and splits each series so that every pose becomes a series of its own. This is not the [pose](#what-the-results-mean) that `detect` prints. In our [test](./evaluation/outline/RESULTS.md) on 61 sequences by one photographer, `cull` missed 7 poses with this option instead of 44, but kept a third more photos (401 instead of 302). It works best with one bird per photo, because beaker judges each photo by its best bird, which can be a different one in the next shot.

If you photograph one bird at a time, try `--by-pose --gap 30`, which missed 15 poses and kept 280 photos. This only worked for that photographer. For other people's photos, 31% of the pairs of shots that these settings put into the same series showed different things, compared to 14% with the default settings.

Look at the `--sheet` before you delete anything, because the choices are far from perfect. In our [evaluation](./evaluation/series/RESULTS.md), we compared them with the choices of photographers and of two AI judges:

- **Shots in the same series can show different things**, because beaker groups them by time and focal length and not by content. In about 15% of the pairs of consecutive shots in a series, each shot shows something that the other one doesn't. A shorter `--gap` of 1 second does not improve this. On the other hand, beaker only groups about a quarter of the consecutive shots that do belong together.
- **The ranking is better than chance, but far from perfect.** Given two shots of the same series, beaker preferred the one that the photographer had chosen to edit in 69% of the cases, and the one that had been marked as one of the best on Wikimedia Commons in 61%. For 108 bursts by one photographer, its first choice was the photographer's own choice 28 times, compared to 14 times by chance.
- **Bad poses and hidden heads are not detected.** In series that contain good shots as well as shots ruined by such a problem, beaker kept a ruined one in 21% of the cases (95% confidence interval: 7 to 38%).

### Collages

![28 colorful birds, cut out of their photos and arranged side by side without touching](./example_collage.jpg)

```bash
beaker collage photos/ -o collage.png                      # side by side, all facing the same way
beaker collage photos/ -o ring.png --layout ring           # in a ring, facing the center
beaker collage photos/ -o year.png --layout text --text 2026
beaker collage photos/ -o plate.png --layout plate         # like a page of a field guide, with names
beaker collage photos/ -o poster.png --spacing -12         # overlapping, without covering faces
beaker collage bird.jpg -o rosette.png                     # one bird becomes a pattern
beaker collage bird.jpg -o lines.svg --layout packed --print lines
```

| | | |
|:-:|:-:|:-:|
| ![A bird nine times in a circle, with the heads outside](./docs/collages/rosette.jpg) | ![A red and blue flower whose petals are heads of a bird](./docs/collages/flower.jpg) | ![The portrait of a blue bird, made of hundreds of small birds](./docs/collages/mosaic.jpg) |
| `--layout rosette` | `--layout flower` | `--layout mosaic` |
| ![A ring of birds, printed as dots of a few colors](./docs/collages/inks.jpg) | ![A bird drawn with three winding lines on green](./docs/collages/lines.jpg) | ![White birds on a sheet of paper that was painted blue](./docs/collages/cyanotype.jpg) |
| `--print inks` | `--print lines` | `--print cyanotype` |

Beaker cuts the birds out of all photos and arranges them in one picture by their outlines. Birds are mirrored and turned a little so that they face the same way. Use `--gaze` to make them look somewhere else, `--max-turn` to limit how far they are turned, and `--no-mirror` to never swap left and right. Birds that look into the camera are not turned. Beaker leaves out birds that are cut off at the edge of the photo or partly hidden in it, and those whose head it cannot find, unless there are no others. If there are enough other birds, it also leaves out those that are blurred or very small. It prints the reason for each of them.

There are 13 layouts, and `beaker collage --help` lists them all. In `stare`, everybody looks at one bird, and in `pairs`, two birds at a time touch bills. `group` is like a band photo, and `class` like a school photo, with the names in rows underneath. `wires` puts the birds on wires. In `heart`, `text` and `silhouette`, they fill a shape. The silhouette is that of a bird in the first photo, or of the clearest bird if you pass a directory. `repeat` makes a tile for wrapping paper. In `flock`, small birds far away become large ones nearby. `class` and `plate` identify the birds, unless you use `--no-names` or the input already has names from `beaker identify --json`.

There are also 7 patterns, which repeat the birds that suit them best. `rosette` has up to three rings of birds. `flower` and `tiles` are kaleidoscopes of a piece of the photo itself, with the leaves and the sky, and beaker takes the photo in which this works best. You can also [choose the piece](docs/reference.md#flowers-and-wallpaper) with `--piece`. In `fit`, birds interlock, and in `escher`, one bird interlocks with itself. `mosaic` is a bird made of birds, and `border` has friezes, one above the other. Use `--copies` to change how often a bird is repeated.

With `--print`, a collage looks as if it was printed by hand: in overlapping dots of two to four inks, as one unbroken line for each color, as a spiral, as a cyanotype or as an engraving. Beaker chooses the inks and the paper to suit the birds, or you can choose them with `--inks yellow,medium-blue` and `--background`. Lines and spirals can also be saved as `.svg`, for example for a pen plotter.

Without `--layout`, a single bird becomes a rosette, two birds touch bills, and more are arranged side by side. Use `--size`, `--background`, `--paper`, `--border` and `--shadow` to change how the picture looks. If the photos don't have enough pixels, the picture is smaller than `--size`, because birds are only enlarged in patterns and prints, or to at most twice their size if its longer side would otherwise have less than 2,000 pixels. The same photos and options always give the same collage. To get a different one, use `--seed`. You can also pass cutouts with a transparent background, which are used as they are.

<details><summary>Photo credits (all from iNaturalist, CC0)</summary>

[Antipodean Albatross](https://www.inaturalist.org/photos/471455831), [Black-chested Jay](https://www.inaturalist.org/photos/223627503), [Boat-billed Heron](https://www.inaturalist.org/photos/283675835), [Brown-hooded Gull](https://www.inaturalist.org/photos/395926639), [Crane Hawk](https://www.inaturalist.org/photos/586105959), [Greater Hoopoe-Lark](https://www.inaturalist.org/photos/353332640), [Green-backed Kingfisher](https://www.inaturalist.org/photos/477467504), [Ibisbill](https://www.inaturalist.org/photos/502354968), [Javan Banded-Pitta](https://www.inaturalist.org/photos/740805620), [Lovely Fairywren](https://www.inaturalist.org/photos/744937315), [Madagascar Jacana](https://www.inaturalist.org/photos/452184974), [Maghreb Magpie](https://www.inaturalist.org/photos/462343295), [Pale Yellow Robin](https://www.inaturalist.org/photos/458573194), [Purple-backed Fairywren](https://www.inaturalist.org/photos/615404377), [Red Kite](https://www.inaturalist.org/photos/715111857), [Red-breasted Nuthatch](https://www.inaturalist.org/photos/738809291), [Red-crested Cardinal](https://www.inaturalist.org/photos/539850216), [Red-headed Barbet](https://www.inaturalist.org/photos/250107360), [Rusty-naped Pitta](https://www.inaturalist.org/photos/358956142), [Scaly Ground-Roller](https://www.inaturalist.org/photos/454716246), [Sooty Oystercatcher](https://www.inaturalist.org/photos/445193484), [Southern Emuwren](https://www.inaturalist.org/photos/454357842), [Southern Lapwing](https://www.inaturalist.org/photos/262790996), [Striated Caracara](https://www.inaturalist.org/photos/348290378), [Sulphur-crested Cockatoo](https://www.inaturalist.org/photos/216475738), [Swallow-tailed Gull](https://www.inaturalist.org/photos/114114264), [White-tailed Trogon](https://www.inaturalist.org/photos/470848488), [Whitehead's Trogon](https://www.inaturalist.org/photos/599774071)

</details>

## Output files

By default, beaker saves images next to the original photo, for example as `photo_crop-head.jpg`, `photo_boxes.jpg` and `photo_cutout.png`. Use `-o` to choose another output directory. If there is only one image to save, `-o` can also be a file such as `bird.png`, or `-` for stdout.

Beaker never overwrites your photos. It will replace its own earlier output for the same photo, unless you have edited the file or made it read-only since. If any other file already has the name, beaker picks another one. Images created by beaker are skipped when you process a directory that also contains the original photos.

Crops, cutouts and copies with bounding boxes retain the EXIF metadata of the photo, including the GPS location, so you may want to remove it before you share them.

[docs/reference.md](./docs/reference.md) has the details, along with the supported file formats and which photo editors read the XMP files.

## JSON output and pipes

With `--json`, every command prints its results as [JSON Lines](https://jsonlines.org), with one object per photo. Every command also accepts this output as input, from a file or a pipe. All commands except `detect` then reuse the birds in it instead of running the detector again. For example, you can run detection once and then try different settings:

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

# List all photos with a flying bird
beaker detect --json photos/ | jq -r 'select(any(.birds[]?; .pose.name == "flying")) | .photo'
```

[docs/json.md](./docs/json.md) describes all fields, and has more examples, including how to use beaker from Python.

## What the results mean

- **Confidence** goes from 0 to 1. Birds below 0.5 are not reported, and birds below 0.7 are marked as "doubtful". In photos with birds, about a third of the doubtful birds are false positives, compared to 2% of the others. Use `--confidence 0.7` to leave out the doubtful ones, but note that most of them are real birds.
- **Pose** is what a bird is doing or where it is: flying, in water, on the ground, in vegetation, or on a structure such as a wire, a post or a feeder. In our tests, 90% of the birds got a pose. For the others, it was uncertain, or the bird was not detected.
- **Habitat** describes the surroundings of the birds: open water, wetland, shore, forest, open land, rock or snow, or town or garden. It is only reported for photos with birds. About a quarter of the photos have no habitat, either because it is uncertain or because the photo only shows the sky.
- **Blur** goes from 0 (sharp) to 100 (very blurry). It is measured at full resolution on the center of the head, and is fairly insensitive to contrast and noise. A blur of up to 43 is labeled "sharp", 63 or more "blurred", and anything in between "soft". Heads smaller than about 55 pixels get no label, and neither do birds whose head is not visible. Since the same blur is less noticeable on a large head, heads over 200 pixels are scored as if they were scaled down to 200 pixels. [How it works](./docs/blur-score/README.md)
- **Detail** is the square root of the head's size divided by the width of its edges, both in pixels. It is low if the head is blurry, but also if it is small. A head that is four times as large has the same detail if its edges are twice as wide. `cull --min-detail` uses it to reject blurry shots.
- **Quality** goes from 0 to 100, where higher is better. It is a model's estimate of how people would rate the technical quality of the photo as a whole, and has nothing to do with birds.

All coordinates are in pixels, after applying the EXIF orientation.

## GUI

[`beaker-gui`](./beaker-gui/) shows your best photo of each species, sorted by family, and all photos of a species when you click on it. You can filter the photos, and go through each series along with the choices of `beaker cull` to decide for yourself which shots to keep. It also makes collages that you can change by hand. You can save photos, crops, cutouts, names and ratings, and copy the command that does the same.

![The GUI on a phone: the opening, the head of a bird, and a series](./beaker-gui/docs/phone.jpg)

**Try it in your browser: [ericphanson.github.io/beaker](https://ericphanson.github.io/beaker/).** It works on phones as well as on computers, opens with example photos, and your own photos stay on your device.

It also runs as a normal program on your computer, which is faster for many photos. From version 0.8 on, you can download it from the [releases](https://github.com/ericphanson/beaker/releases/latest):

- **Mac with Apple silicon:** extract `beaker-gui-mac.zip` and move Beaker to your applications. Apple has not notarized it, so macOS refuses to open it the first time. In System Settings, go to "Privacy & Security" and click on "Open Anyway".
- **Windows:** extract `beaker-gui-windows.zip` and open `Beaker.exe`. If Windows says that it protected your PC, click on "More info" and then on "Run anyway". It also needs the Visual C++ runtime, see [Installation](#installation).
- **Linux:** extract `beaker-gui-linux.tar.gz` and run `beaker-gui`. It is for x86-64 and needs glibc 2.39 or newer.

Or build it with [Rust](https://rustup.rs) from a clone of this repository:

```bash
cargo run --release --manifest-path beaker-gui/Cargo.toml
```

Once it is open, choose photos or folders, or drop them on it.

You can also run the web version on your own computer. This needs Rust, [just](https://just.systems), Python 3 and [Node.js](https://nodejs.org):

```bash
just web-setup    # only once: installs the tools that compile Rust for browsers
just web
```

Then open <http://localhost:8080/beaker/>.

## Rust library

The commands are a thin layer on top of a library, which you can use in your own programs:

```toml
[dependencies]
beaker = { git = "https://github.com/ericphanson/beaker" }
```

The [crate documentation](./beaker/src/lib.rs) starts with an example, and [`names.rs`](./beaker/examples/names.rs) is a small complete program that identifies birds.

## Performance

On Macs with Apple silicon and macOS 15 or newer, beaker runs its larger models on the GPU. Here is how long it takes on a MacBook Pro with an M5 Max, for photos of 11 to 22 megapixels:

| | 1 photo | 24 photos | 192 photos |
|---|---|---|---|
| `detect`, `cull` | 0.1 s | 0.2 s | 1.2 s |
| `identify` | 0.2 s | 0.4 s | 2.2 s |
| `cutout` | 0.2 s | 0.5 s | 4.4 s |

<!-- metal_detect: this paragraph, and the table -->
Beaker has a faster implementation of the detector for Macs with an M5 or newer and macOS 26 or newer, which was used for these measurements. Other Macs use Core ML instead, which takes 0.2, 0.4 and 1.6 seconds for `detect` on the same MacBook. We have only measured an M5 Max with 40 GPU cores.

On other computers, beaker uses the CPU, or an NVIDIA GPU if you build it with `--features cuda`. The CPU of the same MacBook takes about 10 times as long as its GPU. On a Linux server with 6 CPU cores and no GPU, 12 photos of 2 to 4 megapixels took 1.6 seconds with `detect` and 2.3 seconds with `identify`. `cutout` takes about 30% longer than `detect`. [More on speed and devices](./docs/reference.md#speed-and-devices)

We measured the times of `identify` with the larger species model of beaker 0.7. With the present one, it takes 9% less time for 1 photo and 16% less for 24 photos on the same MacBook. On a CPU, the present model takes less than half as long per bird.

## Limitations

We evaluate beaker's models, and the hand-written rules around them, on photos that were not used for development. Where no suitable labels existed, two AI judges labeled the photos independently. Both are instances of the same model and may make the same mistakes, so treat those results as provisional. [`evaluation/`](./evaluation/README.md) describes the method and has all results.

**Detection** ([evaluation](./evaluation/detector/RESULTS.md))

- Small birds are often missed. Of the birds that are smaller than about 5% of the photo's width, beaker finds about 70% in photos of flocks, but only 35% in everyday scenes and 30% in photos from camera traps.
- `--small-birds` increases this to about 40% for camera traps, at the cost of 1 or 2 additional false positives per 10 photos. Most of these are marked as doubtful. For camera-trap photos without any birds, the percentage of photos with a false positive goes up from 4% to 18%. The option has no effect if the longer side of the photo is 1,035 pixels or less.
- False positives are rare in ordinary photos without birds: they occur in fewer than 1% of everyday scenes and in 2% of photos of other animals. They are more common if something in the photo resembles a bird. We tested this on photos without birds in which another classifier had wrongly detected one. Beaker reports a bird in 20% of them, and in about half of these cases it is not marked as doubtful.
- If a head is inside the bounding boxes of two birds, it is assigned to the wrong one in about 9% of the cases.
- Photos taken at night, with a phone or with a long lens are not covered by our tests.

**Pose and habitat** ([evaluation](./evaluation/pose/RESULTS.md))

- About 94% of the poses and 88% of the habitats that beaker reports are correct for photos from iNaturalist. For everyday photos from Flickr, only about 80% of the poses are (based on 47 birds). The labels of these test photos also come from an AI model.
- "Flying" is the most reliable pose: 96% of the birds that are reported as flying really are. In photos of flocks, however, only two thirds of the flying birds are reported as flying, mostly because the detector misses the smallest ones.
- Birds on a wire, a fence or a post are often reported as "in vegetation" if there are plants behind them. Of the birds on structures that got a pose, 77% got the correct one.
- The poses are less reliable if the bird does something unusual for its species (88% correct). If the confidence is below 0.7, only about 60% are correct.

**Species** ([evaluation](./identify/README.md#results))

- The model covers 7,306 species, about two thirds of all bird species. Its training data contains hardly any pets or poultry. If a bird belongs to a species that is not covered, beaker reports a wrong species in about 10% of the cases, or 12% if the location is known. Otherwise, it falls back to a genus or a family, or leaves the bird unidentified.
- A wrong location is worse than no location, so use `--ignore-location` if the bird is not in the wild.

**Sharpness** ([evaluation](./evaluation/sharpness/RESULTS.md))

- The labels are only a rough guide, and they tend to be too strict. Of 186 heads that both AI judges considered sharp, beaker labeled 37 as soft (20%) and one as blurred. This mostly affects small heads: beaker labeled 34% of the heads smaller than 200 pixels as soft, but only 9% of the larger ones. In the other direction, it labeled about 4% of the blurred heads as sharp. The numbers for large heads may be somewhat optimistic, because we chose the rule for them using the same photos.
- Keep in mind that some birds get no label, because their head is hidden or too small. This is more common for blurry birds: it affects 7% of the birds that the judges considered sharp, 33% of the soft ones and 39% of the blurred ones.
- When both judges agreed on which of two photos is sharper, beaker agreed with them in 78% of the cases (95% confidence interval: 68 to 86%, from 101 pairs). Ignore small differences in the blur score. In the whole evaluation, there were 58 pairs whose scores differed by less than 5, and only 35 of them were in the correct order.

**Cutouts** ([evaluation](./evaluation/cutout/RESULTS.md))

- About 1 in 5 cutouts has a serious error: more than 10% of the bird is missing, a similar amount of background is left, or one of several birds is missing. The error rate depends on the photo. It is 8% if the bird fills most of the frame, about 35% if there are several birds or something is in front of the bird, and 53% if all birds are shorter than a tenth of the photo's longer side. Beaker can't tell which cutouts are affected, so check them yourself.
- If a bird is missing from a cutout, it is usually because the detector didn't find it. Occasionally, this happens to a large bird with a confidence just below 0.5. In that case, try again with a lower `--confidence`.
- Everything outside the detected bounding box is removed, so toes, a tail or a wing that stick out of the box are cut off. Beaker also removes separate pieces with less than 0.5% of the bird's area. They are mostly bits of leaves or claws behind a branch. Larger pieces of the background may remain, and so may things that touch the bird, such as a branch.
- About 1 in 4 birds with thin legs loses at least part of a leg.

**Collages** ([evaluation](./evaluation/collage/RESULTS.md))

- Beaker leaves some good birds out of a collage, and keeps some bad ones. In our test with ordinary photos, it left out 7% of the birds that two AI judges wanted, and kept 31% of those that they didn't want, mostly because they were blurry or partly hidden. In the GUI, you can put a bird back or take it out with one click.

See [Culling](#culling) for the limitations of `beaker cull`.

## Models

We trained all of beaker's models ourselves, except for BiRefNet_lite. [docs/models.md](./docs/models.md) explains how they were made, how well the training went, and how far you can trust them.

### Detector

All commands except `quality` use this model. We trained it specifically for beaker. [`detector/`](./detector/README.md) contains the training code and more details.

- **Architecture:** RF-DETR Medium, about 30M parameters, with additional outputs for the orientation of birds and heads, the pose of each bird, and the habitat
- **Training data:** 117,000 photos from CUB-200-2011, iNaturalist, Open Images and COCO, 42,000 of them without a bird. Only CUB-200-2011 has labels for heads, eyes and beaks. In the other photos, those were labeled by a model trained on CUB-200-2011.
- **Classes:** 4 (bird, head, eye, beak)
- **Input size:** 576x576 pixels
- **Poses and habitats:** 5 poses and 7 habitats, predicted by two small classifiers. They were trained on 2,046 iNaturalist photos labeled by an AI model, and on about 26,000 photos that were labeled automatically by other models.
- **File size:** 32 MB, with weights quantized to 8 bits

These are the results of `beaker detect` with its default settings on the held-out test set of [`evaluation/detector`](./evaluation/detector/RESULTS.md), which has 1,401 birds in photos that were not used for training. The numbers in parentheses are 95% confidence intervals.

| Class | Precision | Recall |
|---|---|---|
| bird, all sizes | confident: 97.8% (95.9 to 99.1), doubtful: 71% (58 to 84) | 88.7% (80.4 to 94.6) |
| bird, at least 10% of the photo's width | | 96.8% (95.8 to 97.8) |
| head | 97.2% (94.8 to 98.9) | 94.5% (91.9 to 96.8) |
| eye | 94.0% (91.6 to 96.3) | 91.6% (88.5 to 94.3) |
| beak | 96.1% (93.8 to 98.0) | 89.7% (86.2 to 92.7) |

The precision for birds was measured only on photos that contain birds. The model also predicts an orientation: from the tail to the head for a bird, and from the eye to the beak for a head. The median error is 2.2° for birds and 2.9° for heads, measured on CUB-200-2011.

The detector of beaker 0.6 was only trained on CUB-200-2011, which has mostly large birds and no photos without birds. The new one finds 92% of the birds in field photos (up from 62%), 76% in photos of flocks (up from 23%), and 63% in everyday scenes (up from 29%). It also has far fewer false positives: it reports a bird in 1.8% of the photos of other animals, down from 86%. [`detector/README.md`](./detector/README.md#results) has the full comparison, including the average precision.

We tested the poses and habitats on 1,525 other iNaturalist photos, by people whose photos were not used to train the classifiers:

| | Reported | Correct if reported |
|---|---|---|
| Pose | 90.1% (88.5 to 91.6) | 93.7% (92.4 to 95.0) |
| Habitat | 74.6% (72.3 to 76.8) | 87.9% (86.0 to 89.7) |

Some photos fit two habitats, so the labels include a second choice, which also counts as correct. If only the first choice counts, 79.5% are correct.

### Species model

`identify` uses this model, which we also trained for beaker. [`identify/`](./identify/README.md) contains the training code and more details.

- **Architecture:** 8 blocks of a [DINOv2](https://github.com/facebookresearch/dinov2) ViT-S/14 for the image (about 16M parameters), and a small network that predicts how common each species is at a given location and time of year (about 4M parameters)
- **Training data:** 1.4 million iNaturalist photos with confirmed identifications, up to 300 per species, and 29 million observations for the location network. The model also learned from the answers of a larger one
- **Classes:** 7,306 species, with their genera and families
- **Input size:** 280x280 pixels, cropped around the bird
- **File size:** 21 MB, with weights quantized to 8 bits

The test photos are a random sample of 19,343 iNaturalist photos, by people whose photos were not used for training:

| | Species | Species in top 5 | Genus | Family |
|---|---|---|---|---|
| Without location and date | 88.3% | 96.2% | 93.6% | 96.5% |
| With location and date | 94.1% | 97.9% | 95.8% | 97.5% |

With the default setting of `--accuracy 98`, beaker reports a species for 84% of these photos, a genus or a family for 8%, and leaves 8% unidentified. Without a location and date, it reports a species for 66%, a genus or a family for 23%, and leaves 11% unidentified.

### Cutout model

`cutout` and `collage` use a small model that we trained for beaker. [`cutout-model/`](./cutout-model/README.md) contains the training code and more details.

- **Architecture:** a small convolutional network with an [HGNetV2](https://github.com/huggingface/pytorch-image-models) encoder (2.3M parameters in total)
- **Training data:** 30,000 birds from the photos that the detector was trained on, and from other public datasets. The masks come from two much larger models, BiRefNet and SAM 2.1
- **Input:** 768x768 pixels, cropped around the bird, and the bounding box of the bird
- **File size:** 2.6 MB, with weights quantized to 8 bits

On 1,340 test photos, 20.0% of the cutouts have a serious error (17.6 to 22.5%), as defined under [Limitations](#limitations). In more than half of these photos, the detector missed a bird. On the same photos, the error rate is 25.1% with [BiRefNet_lite](https://github.com/ZhengPeng7/BiRefNet), a much larger off-the-shelf model, and 40.4% with ISNet, which beaker 0.6 used.

`cutout --any-subject` still uses BiRefNet_lite, because our model has only seen birds.

### Quality model

- **Architecture:** HGNetV2 b0
- **Training data:** 121,000 photos of birds and other subjects, with scores from [PaQ-2-PiQ](https://github.com/baidut/paq2piq), a larger off-the-shelf model that beaker used until version 0.7
- **Input:** The whole photo, resized to 224x224 pixels
- **File size:** 2.0 MB, with weights quantized to 8 bits

The model gives nearly the same scores as PaQ-2-PiQ: on 2,921 test photos, the mean difference is 0.6 points (rank correlation 0.978). On 10,794 photos with ratings by people, both agree about equally well with the ratings. We haven't tested how well either of them rates photos of birds.

## License

The code is licensed under the [Apache License 2.0](./LICENSE). The models have their own terms:

| Model | Terms |
|---|---|
| Detector, species model, cutout model | **Non-commercial research and education only**, because they were trained on photos that come with this restriction. Commercial use would require separate rights to the photos. |
| Quality model | Apache License 2.0. All of its training photos are listed as CC BY or CC0. |
| BiRefNet_lite (`cutout --any-subject`) | MIT |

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
| [`beaker-gui/`](./beaker-gui/) | The GUI ([how it is built](./docs/window.md)) |
| [`detector/`](./detector/), [`identify/`](./identify/), [`cutout-model/`](./cutout-model/) | Data preparation, training and evaluation of the detector, the species model and the cutout model |
| [`detect_rfdetr/`](./detect_rfdetr/) | The fork of RF-DETR that adds orientations, and the training code of the first detector |
| [`quality_model/`](./quality_model/) | Training of the quality model, and export of PaQ-2-PiQ |
| [`cutout_model/`](./cutout_model/) | Export of BiRefNet_lite |
| [`evaluation/`](./evaluation/) | Tests of the hand-written rules |

See [`.github/copilot-instructions.md`](./.github/copilot-instructions.md) for more on the development workflow.

The code in this repository was largely written by Claude.
