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
| `beaker animate` | Let the birds from many photos move around in a scene, as an animated GIF |
| `beaker quality` | Score the technical quality of whole photos |
| `beaker models` | List the models, or download them for offline use |
| `beaker pictures` | List the backgrounds and decorations that come with beaker, with their artists and sources |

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

Beaker downloads each model the first time a command needs it. The detector (13 MB) is used by every command except `quality`. `identify` needs another 21 MB, `cutout`, `collage` and `animate` another 3 MB (`animate` also uses the model of `identify`, and so does `collage` if it shows names), `quality` 2 MB, and `animate` and `detect --joints` 1 MB. To download everything in advance, run `beaker models --download`.

## Quick start

```bash
beaker detect photos/                      # list the birds in each photo, their sharpness and pose, and the habitat
beaker identify photos/                    # identify the species
beaker crop --part head photos/            # save a square crop of each head
beaker cutout photo.jpg                    # remove the background and save a transparent PNG
beaker cull --sheet choice.html photos/    # pick the best shots, and show them on an HTML page
beaker collage photos/ -o collage.png      # arrange all the birds in one picture
beaker animate photos/ -o birds.gif        # let them fly, swim and walk around
```

You can pass photos, directories, or glob patterns such as `"*.jpg"`. Add `--recursive` to include subdirectories. JPEG, PNG, WebP, BMP, TIFF and the most common RAW formats are supported, but HEIC is not. To see all options of a command, run for example `beaker help crop`.

This repository has two example photos, one of a magpie and one of two parakeets:

```console
$ beaker detect example.jpg example-2-birds.jpg
example.jpg: 1 bird on the ground, head (blur 43, detail 8.7), habitat: town or garden
example-2-birds.jpg: 2 birds on the ground, best head (blur 44, detail 11.5), habitat: town or garden
Found 3 birds in 2 of 2 photos
```

Each line shows the number of birds and their poses, how sharp the best head is, and the habitat. Poses and habitats are left out if they are uncertain. If a head is clearly sharp or clearly blurred, the line says so, as in `head sharp (blur 12, detail 24.3)`. [What the results mean](#what-the-results-mean) explains the poses, these labels, the blur score and the detail.

The next two commands create the pictures below. The one at the top of this page was made with `beaker boxes example.jpg`.

```console
$ beaker crop --part head example.jpg
example.jpg: 1 bird on the ground, head (blur 43, detail 8.7), saved 1 crop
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
beaker identify --only osprey,parrot photos/   # only list photos of ospreys, or of any parrot
beaker identify --xmp photos/                  # save the names as keywords in XMP sidecar files
```

If the photo's metadata contains the location and date, beaker uses them to narrow down the species. In our tests, this increased the accuracy from 88% to 94%, so it is worth adding `--location` if your camera doesn't record the location.

By default, beaker is cautious: its confidence threshold is chosen so that about 98% of the species it reports are correct. If it is less certain than that, it only reports the genus or the family, or leaves the bird unidentified if even the family is uncertain:

```console
$ beaker identify example.jpg
example.jpg: genus Pica (True Magpies) 99%, species uncertain
$ beaker identify --location 52.37,4.9 example.jpg
example.jpg: Eurasian Magpie (Pica pica) 98%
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

Look at the `--sheet` before you delete anything, because the choices are far from perfect. In our [evaluation](./evaluation/series/RESULTS.md), we compared them with the choices of photographers and of two AI judges. All numbers in this section are from beaker 0.7. With the present detector, `cull` ranked a shot that the photographer had marked or edited above another one in 59.7% of the comparisons instead of 61.5%, which may be chance:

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
| ![A bird nine times in a circle, with the heads outside](./docs/guide/collages/rosette.jpg) | ![A red and blue flower whose petals are heads of a bird](./docs/guide/collages/flower.jpg) | ![The portrait of a kingfisher, made of hundreds of small birds](./docs/guide/collages/mosaic.jpg) |
| `--layout rosette` | `--layout flower` | `--layout mosaic` |
| ![A ring of birds, printed as dots of a few colors](./docs/guide/collages/inks.jpg) | ![A bird drawn with three winding lines on green](./docs/guide/collages/lines.jpg) | ![White birds on a sheet of paper that was painted blue](./docs/guide/collages/cyanotype.jpg) |
| `--print inks` | `--print lines` | `--print cyanotype` |

Beaker cuts the birds out of all photos and arranges them in one picture by their outlines. Birds are mirrored and turned a little so that they face the same way. Use `--gaze` to make them look somewhere else, `--max-turn` to limit how far they are turned, and `--no-mirror` to never swap left and right. Birds that look into the camera are not turned. Beaker leaves out birds that are cut off at the edge of the photo or partly hidden in it, and those whose head it cannot find, unless there are no others. If there are enough other birds, it also leaves out those that are blurred or very small. It prints the reason for each of them.

There are 15 layouts, and `beaker collage --help` lists them all. In `stare`, everybody looks at one bird, and in `pairs`, two birds at a time touch bills. `group` is like a band photo, and `class` like a school photo, with the names in rows underneath. `wires` puts the birds on wires. In `branch`, a few of them sit on a bough from an old print, in front of a painted sky. In `heart`, `text` and `silhouette`, they fill a shape. For the silhouette, beaker uses the clearest bird. `repeat` makes a tile for wrapping paper. In `flock`, small birds far away become large ones nearby. `class` and `plate` identify the birds, unless you use `--no-names` or the input already has names from `beaker identify --json`.

In `scene`, the birds are in a landscape: on the ground, on the water, on a bough or a wire, or in the sky, depending on what they do in their photos. Beaker chooses a background with places for these birds, or you choose one with `--background`, such as `park`, `sea` or a photo of your own. With `--decorations auto`, there is a plant from an old print in front on which birds can sit. The picture shows one moment of the scene that [`beaker animate`](#animations) makes from the same photos, background and seed. Beaker picks a moment at which as many birds as possible can be seen and those in flight have their wings open. An animation has at most 12 birds unless you use its option `--birds`, and a picture up to 50, as far as there is room. Birds in a scene have no border, and options such as `--gaze`, `--spacing` and `--title` don't work there.

There are also 7 patterns, which repeat the birds that suit them best. `rosette` has up to three rings of birds. `flower` and `tiles` are kaleidoscopes of a piece of the photo itself, with the leaves and the sky, and beaker takes the photo in which this works best. You can also [choose the piece](docs/guide/reference.md#flowers-and-wallpaper) with `--piece`. In `fit`, birds interlock without touching each other, and in `escher`, one bird interlocks with itself. `mosaic` is a large bird made of hundreds of small ones in their own colors, so it works best with many birds of different colors, and `border` has friezes, one above the other. Use `--copies` to change how often a bird is repeated.

To choose the bird in the middle of `stare`, the silhouette, the large bird of `mosaic`, or the one that another pattern repeats, pass its photo with `--main`. Repeat the option for several birds: up to three in `rosette`, from the outermost ring to the innermost, four in `fit`, and one for each row in `border`, where they take turns. Most layouts and patterns also have settings of their own, such as the number of wires or rings. Many layouts can draw large species larger than small ones, for which beaker identifies the birds. `beaker collage --help` lists all of these settings for `--adjust`, and the reference [describes them](docs/guide/reference.md#settings-of-the-layouts-and-patterns):

```bash
beaker collage photos/ --layout mosaic --main heron.jpg --adjust close=0   # all of the heron, not only its head
beaker collage photos/ --layout border --main heron.jpg --main wren.jpg   # the two birds take turns
beaker collage photos/ --layout rosette --adjust rings=2,lean=20
beaker collage photos/ --layout text --text HERON --adjust letters=poster
beaker collage photos/ --layout pairs --adjust sizes=natural   # an eagle is larger than a wren
beaker collage photos/ --layout heart --adjust times=4   # each bird four times
```

`--title` writes a title above the birds, in one of 12 fonts. It can also be larger, have another color, be somewhere else, or have an outline or a shadow, so that it stands out from a picture:

```bash
beaker collage photos/ --title "Birds of May" --font poster --title-size 200
beaker collage photos/ --title "Birds of May" --font script --title-place bottom-left --background sky --title-edge outline
```

With `--credits`, beaker also makes a page to print and to put beside the collage. It shows the birds, the old plates and paintings that the plants and the background come from, and who made them:

```bash
beaker collage photos/ --layout branch --title "Birds of May" --credits credits.pdf
beaker collage photos/ --credits credits.pdf --credits-name "Ada Example" --credits-note "For Grandmother"
```

If some photos are from other people, [add their names to the JSON records](docs/guide/json.md).

With `--print`, a collage looks as if it was printed by hand: in overlapping dots of two to four inks, as one unbroken line for each color, as a spiral, as a cyanotype or as an engraving. Beaker chooses the inks and the paper to suit the birds, or you can choose them with `--inks yellow,medium-blue` and `--background`. Lines and spirals can also be saved as `.svg`, for example for a pen plotter.

To change a collage in a drawing program such as Inkscape or Illustrator, save it as `.svg`. Each bird is then an object of its own, named after its species, so you can move, resize or remove it, or have stickers cut along its white edge. Use a larger `--size` if you want to print it large. Mosaics, flowers and most prints don't have separate objects, so the SVG contains them as one picture.

```bash
beaker collage photos/ -o collage.svg --layout heart --title "Birds of May"
```

Without `--layout`, a single bird becomes a rosette, two birds touch bills, and more are arranged side by side. Use `--size`, `--background`, `--paper`, `--border` and `--shadow` to change how the picture looks. The background can also be a picture, either your own (`--background beach.jpg`) or one of 32 paintings, prints and photos that come with beaker, such as `--background sky`. With `--background picture`, beaker chooses one of them that suits the birds. Two colors, such as `--background "#8fb7d3 to white"`, go from the top to the bottom, like the sky of a Japanese print. With `--decorations reeds,moon`, there are [plants and other things](docs/development/collage.md#decorations) from old paintings around the birds, and `--decorations auto` chooses some that suit them. If the photos don't have enough pixels, the picture is smaller than `--size`, because birds are only enlarged in patterns and prints, or to at most twice their size if its longer side would otherwise have less than 2,000 pixels. The same photos and options always give the same collage. To get a different one, use `--seed`. With `--explain`, beaker also writes beside the birds why they are there, so large and turned like that. You can also pass cutouts with a transparent background, which are used as they are.

<details><summary>Photo credits (all from iNaturalist, CC0)</summary>

[Antipodean Albatross](https://www.inaturalist.org/photos/471455831), [Black-chested Jay](https://www.inaturalist.org/photos/223627503), [Boat-billed Heron](https://www.inaturalist.org/photos/283675835), [Brown-hooded Gull](https://www.inaturalist.org/photos/395926639), [Crane Hawk](https://www.inaturalist.org/photos/586105959), [Greater Hoopoe-Lark](https://www.inaturalist.org/photos/353332640), [Green-backed Kingfisher](https://www.inaturalist.org/photos/477467504), [Ibisbill](https://www.inaturalist.org/photos/502354968), [Javan Banded-Pitta](https://www.inaturalist.org/photos/740805620), [Lovely Fairywren](https://www.inaturalist.org/photos/744937315), [Madagascar Jacana](https://www.inaturalist.org/photos/452184974), [Maghreb Magpie](https://www.inaturalist.org/photos/462343295), [Pale Yellow Robin](https://www.inaturalist.org/photos/458573194), [Purple-backed Fairywren](https://www.inaturalist.org/photos/615404377), [Red Kite](https://www.inaturalist.org/photos/715111857), [Red-breasted Nuthatch](https://www.inaturalist.org/photos/738809291), [Red-crested Cardinal](https://www.inaturalist.org/photos/539850216), [Red-headed Barbet](https://www.inaturalist.org/photos/250107360), [Rusty-naped Pitta](https://www.inaturalist.org/photos/358956142), [Scaly Ground-Roller](https://www.inaturalist.org/photos/454716246), [Sooty Oystercatcher](https://www.inaturalist.org/photos/445193484), [Southern Emuwren](https://www.inaturalist.org/photos/454357842), [Southern Lapwing](https://www.inaturalist.org/photos/262790996), [Striated Caracara](https://www.inaturalist.org/photos/348290378), [Sulphur-crested Cockatoo](https://www.inaturalist.org/photos/216475738), [Swallow-tailed Gull](https://www.inaturalist.org/photos/114114264), [White-tailed Trogon](https://www.inaturalist.org/photos/470848488), [Whitehead's Trogon](https://www.inaturalist.org/photos/599774071)

</details>

### Animations

```bash
beaker animate photos/ -o birds.gif                        # birds fly, swim and walk around in a scene
beaker animate photos/ -o wire.gif --plot rest             # they stay in their places and look around
beaker animate photos/ -o sea.gif --background sea
beaker animate photos/ -o lively.gif --often 3             # the birds do something three times as often
beaker animate photos/ -o branch.gif --decorations auto    # they sit on a branch, a rock or a log
beaker animate photos/ -o why.gif --explain                # also show why each bird does what it does
beaker animate photos/ -o birds.gif --credits credits.pdf  # also make a page with the birds and the painting behind them
beaker animate photos/ -o ring.gif --layout ring           # a collage whose birds move in their places
beaker animate --plan plan.json -o mine.gif                # a scene that you describe in a JSON file
beaker animate photos/ -o food.gif --input food.json       # seeds fall, and birds come to eat them
beaker animate photos/ --flock heart --seconds 15 -o heart.gif
beaker animate photos/ -o birds.js                         # a script that draws the animation on your website
```

Beaker cuts the birds out of your photos, and lets each one do what it did in its photo: flying birds circle or fly past, and others swim, walk around or sit on a wire. Only the pixels of the photos move. Beaker doesn't draw any new parts of a bird, so it leaves out birds that are cut off or partly hidden. It uses only one photo of each series of similar shots, because the others show the same birds. The species decides how large a bird is next to the others, how fast it beats its wings, and whether it walks or hops. With `--plot rest`, one of the birds flies away and comes back if another photo shows the same species in flight.

Beaker chooses a picture that suits the birds and the places where you took the photos, unless you use `--background`. `beaker pictures` lists its backgrounds. Some are photos of places, such as `park`, `harbor` and `desert`, in which birds are about as large as they would be there, and darker in the evening. To keep them as bright as in your photos, use `--light 0`. The background can also be a photo of your own, in which beaker finds the water, the ground and the sky. If it gets them wrong, you can [describe them yourself](./docs/guide/json.md#your-own-photo-as-the-background-of-a-scene). With `--explain`, the animation also shows the bones with which beaker moves the birds, their routes, and what each decision is based on, and `--json` prints all of these reasons.

To say which birds are in the scene and what each one does, write a [plan](./docs/guide/json.md#a-plan-for-an-animation).

The animation is calm. All birds breathe and sway a little. Now and then, one of them does something small, then another one. To change this, use `--often` for how often the birds do something, `--much` for how large their movements are, and `--speed` for how fast everything goes. These are factors, so 1 is the usual value, and 2 is twice as much. With the name of a photo, `--often` and `--much` are for the bird in it, such as `--often osprey.jpg=3`. The others don't move more often because of that, and if the scene doesn't have room for all birds, this one comes first. In some of beaker's pictures, something always moves a little: the grass in `dunes`, `grasses`, `farm` and `marsh`, the reeds in `ice`, the bushes in `desert`, and the leaves and twigs in `park`, `common`, `forest`, `glade`, `railing`, `benches` and `tower` sway, the clouds in `dunes`, `common`, `ice`, `desert`, `railing`, `tower`, `quay` and `clouds` drift, and the water in `sunset`, `marsh` and `harbor` has low waves. `--wind` makes the wind stronger or weaker, and `--wind 0` switches it off.

Beaker also decides what each bird does and where. To change that for the bird in a photo, use `--way` and `--side`, such as `--way osprey.jpg=circle --side heron.jpg=left`. Each bird can only do what suits its photo and its species: a bird that stands on the ground can walk or stay there, but it can't circle in the sky. Birds that stand, sit or swim can also fly away once and come back to their places, with `--way robin.jpg=leave`. With `--often 2` or more, one of them does so by itself.

It is a GIF of 36 seconds that repeats without a jump. Use `--seconds`, `--size` and `--birds` to change its length, its size and how many birds it can have. The same photos and options always give the same animation. To get a different one, use `--seed`.

For a website, end the output file in `.js` or `.html`. Then the animation isn't a film: the browser draws the birds on a canvas, so it is smooth and sharp, and a file of two minutes has less than a tenth of the size of a GIF. [docs/guide/website.md](./docs/guide/website.md) explains how to put it into your page.

**Flocks.** A single photo of a whole bird in flight, with both wings spread, is enough for a flock of 1,000 birds. Use `--flock free` to let them fly across the sky, `--flock heart` or `--flock silhouette` to trace a heart or the outline of a bird, or `--flock text --text FLY` for a short word. Use `--birds` to change the number. The default background is `harbor`. Flocks are available as GIFs.

## Output files

By default, beaker saves images next to the original photo, for example as `photo_crop-head.jpg`, `photo_boxes.jpg` and `photo_cutout.png`. Use `-o` to choose another output directory. If there is only one image to save, `-o` can also be a file such as `bird.png`, or `-` for stdout.

Beaker never overwrites your photos. It will replace its own earlier output for the same photo, unless you have edited the file or made it read-only since. If any other file already has the name, beaker picks another one. Images created by beaker are skipped when you process a directory that also contains the original photos.

Crops, cutouts and copies with bounding boxes retain the EXIF metadata of the photo, including the GPS location, so you may want to remove it before you share them.

[docs/guide/reference.md](./docs/guide/reference.md) has the details, along with the supported file formats and which photo editors read the XMP files.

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

# List all photos in which the head of a bird shows enough detail (see "Culling" for the limit)
beaker detect --json photos/ | jq -r 'select(any(.birds[]?; .sharpness.detail >= 11.5)) | .photo'

# List all photos with a flying bird
beaker detect --json photos/ | jq -r 'select(any(.birds[]?; .pose.name == "flying")) | .photo'
```

[docs/guide/json.md](./docs/guide/json.md) describes all fields, and has more examples, including how to use beaker from Python.

## What the results mean

- **Confidence** goes from 0 to 1. Birds below 0.5 are not reported, and birds below 0.7 are marked as "doubtful". In our validation and test photos with birds, about half of the doubtful birds are false positives, compared to 5% of the others. Use `--confidence 0.7` to leave out the doubtful ones, but note that the other half are real birds. The detector is more confident than that of beaker 0.7, so about 8% of the birds are doubtful now instead of 14%.
- **Pose** is what a bird is doing or where it is: flying, in water, on the ground, in vegetation, or on a structure such as a wire, a post or a feeder. In our tests, 93% of the birds got a pose. For the others, it was uncertain, or the bird was not detected.
- **Habitat** describes the surroundings of the birds: open water, wetland, shore, forest, open land, rock or snow, or town or garden. It is only reported for photos with birds. About a fifth of the photos have no habitat, either because it is uncertain or because the photo only shows the sky.
- **Blur** goes from 0 (sharp) to 100 (very blurry). It is measured at full resolution on the center of the head, and is fairly insensitive to contrast and noise. Since the same blur is less noticeable on a large head, heads over 200 pixels are scored as if they were scaled down to 200 pixels. [How it works](./evaluation/sharpness/blur-score/README.md)
- **Detail** is the square root of the head's size divided by the width of its edges, both in pixels. It is low if the head is blurry, but also if it is small. A head that is four times as large has the same detail if its edges are twice as wide. `cull --min-detail` uses it to reject blurry shots.
- **Sharp** or **blurred** is what beaker calls a head if this is clear: sharp if the detail is at least 20, and blurred if it is at most 3. Beaker says nothing about the heads in between, which are most of them, because its label would often be wrong there. The numbers are shown for every head. For heads smaller than about 55 pixels and for birds whose head is not visible, beaker says that it can't judge the sharpness.
- **Quality** goes from 0 to 100, where higher is better. It is a model's estimate of how people would rate the technical quality of the photo as a whole, and has nothing to do with birds.

All coordinates are in pixels, after applying the EXIF orientation.

## GUI

[`beaker-gui`](./beaker-gui/) shows your best photo of each species, sorted by family, and opens the photos of a species when you click on it. You can filter the photos, and go through each series along with the choices of `beaker cull` to decide for yourself which shots to keep. It also makes collages that you can change by hand, and animations of your birds as GIFs. You can save photos, crops, cutouts, names and ratings, and copy the command that does the same.

![The GUI on a phone: the opening, the head of a bird, and a series](./beaker-gui/docs/phone.jpg)

**Try it in your browser: [ericphanson.github.io/beaker](https://ericphanson.github.io/beaker/).** It works on phones as well as on computers, opens with example photos, and your own photos stay on your device.

It also runs as a normal program on your computer, which is faster for many photos. From version 0.8 on, you can download it from the [releases](https://github.com/ericphanson/beaker/releases/latest). The download includes the models, so it works without the internet:

- **Mac with Apple silicon:** extract `beaker-gui-mac.zip` and move Beaker to your applications. Apple has not notarized it, so macOS refuses to open it the first time. In System Settings, go to "Privacy & Security" and click on "Open Anyway".
- **Windows:** extract `beaker-gui-windows.zip` and open `Beaker.exe`. The folder `models` has to stay next to it. If Windows says that it protected your PC, click on "More info" and then on "Run anyway". It also needs the Visual C++ runtime, see [Installation](#installation).
- **Linux:** extract `beaker-gui-linux.tar.gz` and run `beaker-gui/beaker-gui`. The folder `models` has to stay next to the program. It is for x86-64 and needs glibc 2.39 or newer. Its file dialogs need a desktop portal, which GNOME and KDE include, or `zenity`.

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
| `detect` | 0.2 s | 0.3 s | 1.6 s |
| `cull` | 0.2 s | 0.3 s | 2.1 s |
| `identify` | 0.2 s | 0.4 s | 2.9 s |
| `cutout` | 0.2 s | 0.6 s | 5.5 s |

`detect` is slower here than in beaker 0.7 (0.1 s for 1 photo, 0.2 s for 24), which had its own implementation of the larger detector for this GPU.

On other computers, beaker uses the CPU, or an NVIDIA GPU if you build it with `--features cuda`. The CPU of the same MacBook takes about as long as its GPU for 1 photo, and 3 to 6 times as long for 24 and 192 photos. On a Linux server with 6 CPU cores and no GPU, 12 photos of 2 to 4 megapixels took 1.6 seconds with `detect` and 2.3 seconds with `identify` of beaker 0.7. `cutout` took about 30% longer than `detect`. On another server, one run of the present detector takes 80 ms with 4 threads instead of 127 ms. [More on speed and devices](./docs/guide/reference.md#speed-and-devices)

## Limitations

We evaluate beaker's models, and the hand-written rules around them, on photos that were not used for development. Where no suitable labels existed, two AI judges labeled the photos independently. Both are instances of the same model and may make the same mistakes, so treat those results as provisional. [`evaluation/`](./evaluation/README.md) describes the method and has all results.

**Detection** (evaluations of [the model](./models/detector/evaluation/PLAN-small.md) and [the rules](./models/detector/evaluation/RESULTS.md))

- Small birds are often missed. Of the birds that are smaller than about 5% of the photo's width, beaker finds 72% in photos of flocks, but only 49% in photos from camera traps. In everyday scenes, beaker 0.7 found 36%. We haven't measured this again.
- `--small-birds` finds more of them, at the cost of more false positives. With the detector of beaker 0.7, it found about 10 percentage points more of these birds in photos from camera traps, and added 1 or 2 false positives per 10 photos, most of them marked as doubtful. For camera-trap photos without any birds, the percentage of photos with a false positive went up from 4% to 18%. We haven't repeated these measurements with the present detector. The option has no effect if the longer side of the photo is 1,150 pixels or less.
- False positives are rare in ordinary photos without birds: they occur in fewer than 1% of everyday scenes and in 1.5% of photos of other animals. They are more common if something in the photo resembles a bird. We tested this on photos without birds in which another classifier had wrongly detected one. Beaker reports a bird in 17% of them, and in three quarters of these cases it is not marked as doubtful. A group of similar animals, such as seals on a beach, can result in dozens of false positives.
- Large birds right in front of a camera trap are often blurred or cut off. Of 77 such birds, beaker finds 56. Beaker 0.7 found 69. In photos from camera traps, beaker also finds fewer of the birds that take up 5 to 10% of the photo's width: 77% instead of 87%.
- About 2 in 100 large birds get a second bounding box, usually around a part of the bird.
- If a head is inside the bounding boxes of two birds, it is assigned to the wrong one in about 11% of the cases.
- Photos taken at night, with a phone or with a long lens are not covered by our tests.

**Pose and habitat** (evaluations of [version 3](./models/detector/evaluation/PLAN-small.md#thresholds-for-poses-and-habitats) and [version 2](./models/detector/evaluation/pose/RESULTS.md))

- About 93% of the poses and 85% of the habitats that beaker reports are correct for photos from iNaturalist. The labels of these test photos come from an AI model.
- "Flying" is the most reliable pose: all 149 birds that were reported as flying in this test really were.
- Birds on a wire, a fence or a post are often reported as "in vegetation" if there are plants behind them. Of the birds on structures that got a pose, 80% got the correct one.
- If the confidence is below 0.7, only about 65% of the poses are correct.
- We tested some difficult cases only with the detector of beaker 0.7, from which the present one has learned the poses. For everyday photos from Flickr, only about 80% of its poses were correct (based on 47 birds), and 88% for birds that do something unusual for their species. In photos of flocks, it reported only two thirds of the flying birds as flying, mostly because it missed the smallest ones.

**Species** ([evaluation](./models/species/training/README.md#results))

- The model covers 7,306 species, about two thirds of all bird species. Its training data contains hardly any pets or poultry. If a bird belongs to a species that is not covered, beaker reports a wrong species in about 10% of the cases, or 12% if the location is known. Otherwise, it falls back to a genus or a family, or leaves the bird unidentified.
- A wrong location is worse than no location, so use `--ignore-location` if the bird is not in the wild.

**Sharpness** ([evaluation](./evaluation/sharpness/RESULTS.md))

- When beaker calls a head sharp, this is correct in 94% of the cases (95% confidence interval: 87 to 99%, from 88 heads), and when it calls one blurred, in 92% (75 to 100%, from 26 heads). In beaker 0.7, it was 72% and 64% on the same photos. AI models labeled each head twice, and we only counted the heads that got the same label both times. No person has checked these labels.
- All mistakes with "sharp" in this test were in heads smaller than 400 pixels, of which only 16 of 21 were correct. Strong noise and heavy sharpening can make a blurry head look sharp to beaker. In turn, it can take a head without any markings for blurred, such as a white one seen from behind.
- For most heads, beaker says neither. In our test photos, it called 5 to 18% of the heads sharp, depending on where the photos came from, and 5 to 6% blurred. This is a quarter to a half of the heads that the judges considered sharp, and a fifth to a quarter of the blurred ones, so a missing label does not mean that a head is sharp enough. Heads smaller than 100 pixels are hardly ever called sharp, because they can't show enough detail.
- Birds whose head is hidden or too small can't be judged at all. This is more common for blurry birds: in an earlier test, it affected 7% of the birds that the judges considered sharp, and 39% of the blurred ones.
- When both judges agreed on which of two photos is sharper, beaker agreed with them in 78% of the cases (95% confidence interval: 68 to 86%, from 101 pairs). Ignore small differences in the blur score. In the whole evaluation, there were 58 pairs whose scores differed by less than 5, and only 35 of them were in the correct order.

**Cutouts** ([evaluation](./models/cutout/evaluation/RESULTS.md))

- About 1 in 5 cutouts has a serious error: more than 10% of the bird is missing, a similar amount of background is left, or one of several birds is missing. The error rate depends on the photo. It is 8% if the bird fills most of the frame, about 35% if there are several birds or something is in front of the bird, and 53% if all birds are shorter than a tenth of the photo's longer side. Beaker can't tell which cutouts are affected, so check them yourself.
- If a bird is missing from a cutout, it is usually because the detector didn't find it. Occasionally, this happens to a large bird with a confidence just below 0.5. In that case, try again with a lower `--confidence`.
- Everything outside the detected bounding box is removed, so toes, a tail or a wing that stick out of the box are cut off. Beaker also removes separate pieces with less than 0.5% of the bird's area. They are mostly bits of leaves or claws behind a branch. Larger pieces of the background may remain, and so may things that touch the bird, such as a branch.
- About 1 in 4 birds with thin legs loses at least part of a leg.

**Collages** ([evaluation](./evaluation/collage/RESULTS.md))

- Beaker leaves some good birds out of a collage, and keeps some bad ones. In our test with ordinary photos, it left out 7% of the birds that two AI judges wanted, and kept 31% of those that they didn't want, mostly because they were blurry or partly hidden. In the GUI, you can put a bird back or take it out with one click.

See [Culling](#culling) for the limitations of `beaker cull`.

## Models

We trained all of beaker's models ourselves, except for BiRefNet_lite. [models/README.md](./models/README.md) explains how they were made, how well the training went, and how far you can trust them.

### Detector

All commands except `quality` use this model. We trained it specifically for beaker. [`models/detector/training/`](./models/detector/training/README.md) contains the training code and more details.

- **Architecture:** [D-FINE-S](https://github.com/Peterande/D-FINE), 10M parameters, with additional outputs for the orientation of birds and heads, the pose of each bird, and the habitat
- **Training data:** 410,000 photos from iNaturalist, Open Images, COCO, CUB-200-2011 and other public datasets. If nobody had labeled the birds in a photo, larger models did. The previous version of the detector labeled the heads, eyes, beaks, poses and habitats.
- **Classes:** 4 (bird, head, eye, beak)
- **Input size:** 640x640 pixels
- **Poses and habitats:** 5 poses and 7 habitats
- **File size:** 13 MB, or 6.3 MB compressed. [Weights that matter less have fewer bits](./models/smaller-files/README.md)

These are the results of `beaker detect` with its default settings on [906 test photos](./models/detector/evaluation/PLAN-small.md) with 1,277 birds, which were not used for training. The numbers in parentheses are 95% confidence intervals.

| Class | Precision | Recall |
|---|---|---|
| bird, all sizes | confident: 92.4% (83.3 to 97.7), doubtful: 51% (29 to 70) | 89.7% (86.4 to 93.3) |
| bird, at least 10% of the photo's width | | 96.3% (95.0 to 97.5) |
| head | 97.1% (95.5 to 98.5) | 94.6% (92.4 to 96.5) |
| eye | 89.6% (86.6 to 92.5) | 94.3% (91.6 to 96.6) |
| beak | 97.6% (96.0 to 99.0) | 86.5% (82.5 to 90.0) |

The precision for birds was measured only on photos that contain birds. The model also predicts an orientation: from the tail to the head for a bird, and from the eye to the beak for a head. The median error is 2.8° for both, measured on CUB-200-2011.

This is version 3 of the detector. Its file has a third of the size of version 2, which beaker 0.7 used, and it is almost three times as fast in browsers without WebGPU. It finds about as many birds on the same photos (89.7% instead of 89.1%), and more in photos of flocks (85% instead of 82%). Some things got worse, though: it finds fewer beaks (86.5% instead of 90.0%), and more of the birds that it is confident about are false positives (7.6% instead of 3.4%). It failed 5 of the 14 criteria that we had set before the training. [`models/README.md`](./models/README.md#detector) has the comparison. We measured these numbers with the file of version 3.0. Version 3.1 has the same weights, [stored in fewer bytes](./models/smaller-files/README.md#results), and finds about as many birds on another 4,473 test photos (+0.4 points, −0.2 to 0.9), but slightly fewer in flocks (−0.7 points, −1.5 to 0.1).

We tested the poses and habitats on 1,525 other iNaturalist photos:

| | Reported | Correct if reported |
|---|---|---|
| Pose | 93.3% (92.0 to 94.5) | 93.4% (92.1 to 94.6) |
| Habitat | 79.7% (77.6 to 81.7) | 85.3% (83.3 to 87.3) |

Some photos fit two habitats, so the labels include a second choice, which also counts as correct. If only the first choice counts, 76.7% are correct. These numbers are from a second look at the test photos. In the test itself, version 3 reported a habitat too rarely, so we chose new thresholds on other photos. Compared with version 2, beaker now reports a habitat for more photos (80% instead of 74%), but fewer of them are correct (85% instead of 88%).

With `--joints`, `detect` also finds the bill, neck, tail, legs and wings of each bird, and prints them with `--json`. They come from a small addition to the detector, which has a file of its own (0.8 MB). [models/README.md](./models/README.md#joints) says how reliable they are.

### Species model

`identify` uses this model, which we also trained for beaker. [`models/species/training/`](./models/species/training/README.md) contains the training code and more details.

- **Architecture:** 8 blocks of a [DINOv2](https://github.com/facebookresearch/dinov2) ViT-S/14 for the image (about 16M parameters), and a small network that predicts how common each species is at a given location and time of year (about 4M parameters)
- **Training data:** 1.4 million iNaturalist photos with confirmed identifications, up to 300 per species, and 29 million observations for the location network. The model also learned from the answers of a larger one
- **Classes:** 7,306 species, with their genera and families
- **Input size:** 280x280 pixels, cropped around the bird
- **File size:** 21 MB, or 10.3 MB compressed

The test photos are a random sample of 19,343 iNaturalist photos, by people whose photos were not used for training:

| | Species | Species in top 5 | Genus | Family |
|---|---|---|---|---|
| Without location and date | 88.3% | 96.2% | 93.6% | 96.5% |
| With location and date | 94.1% | 97.9% | 95.8% | 97.5% |

With the default setting of `--accuracy 98`, beaker reports a species for 84% of these photos, a genus or a family for 8%, and leaves 8% unidentified. Without a location and date, it reports a species for 66%, a genus or a family for 23%, and leaves 11% unidentified.

### Cutout model

`cutout` and `collage` use a small model that we trained for beaker. [`models/cutout/training/`](./models/cutout/training/README.md) contains the training code and more details.

- **Architecture:** a small convolutional network with an [HGNetV2](https://github.com/huggingface/pytorch-image-models) encoder (2.3M parameters in total)
- **Training data:** 30,000 birds from the photos that the detector was trained on, and from other public datasets. The masks come from two much larger models, BiRefNet and SAM 2.1
- **Input:** 768x768 pixels, cropped around the bird, and the bounding box of the bird
- **File size:** 2.8 MB, or 1.4 MB compressed

On 1,340 test photos, 20.0% of the cutouts have a serious error (17.6 to 22.5%), as defined under [Limitations](#limitations). In more than half of these photos, the detector missed a bird. On the same photos, the error rate is 25.1% with [BiRefNet_lite](https://github.com/ZhengPeng7/BiRefNet), a much larger off-the-shelf model, and 40.4% with ISNet, which beaker 0.6 used.

`cutout --any-subject` still uses BiRefNet_lite, because our model has only seen birds.

### Quality model

- **Architecture:** HGNetV2 b0
- **Training data:** 121,000 photos of birds and other subjects, with scores from [PaQ-2-PiQ](https://github.com/baidut/paq2piq), a larger off-the-shelf model that beaker used until version 0.7
- **Input:** The whole photo, resized to 224x224 pixels
- **File size:** 2.1 MB, or 1.1 MB compressed

The model gives nearly the same scores as PaQ-2-PiQ: on 2,921 test photos, the mean difference is 0.6 points (rank correlation 0.978). On 10,794 photos with ratings by people, both agree about equally well with the ratings. We haven't tested how well either of them rates photos of birds.

## License

The code is licensed under the [Apache License 2.0](./LICENSE). The models have their own terms:

| Model | Terms |
|---|---|
| Detector, joints, water and ground, species model, cutout model | **Non-commercial research and education only**, because they were trained on photos that come with this restriction. Commercial use would require separate rights to the photos. |
| Quality model | Apache License 2.0. All of its training photos are listed as CC BY or CC0. |
| BiRefNet_lite (`cutout --any-subject`) | MIT |

The models are provided as is, without any warranty. The evaluation uses labels from several public datasets, some of which are also limited to non-commercial use ([list](./models/detector/evaluation/PLAN.md#photos)).

## Development

```bash
cargo install --locked just cargo-nextest
just ci-dev      # clippy and unit tests
just ci          # all checks and tests, as in CI
```

| Directory | Contents |
|---|---|
| [`docs/`](./docs/README.md) | All documentation, by who it is for |
| [`beaker/`](./beaker/) | The Rust library |
| [`beaker-cli/`](./beaker-cli/) | The command-line tool |
| [`beaker-gui/`](./beaker-gui/) | The GUI for computers and the website |
| [`models/`](./models/README.md) | Data, training and evaluation of the models |
| [`evaluation/`](./evaluation/README.md) | Tests of the hand-written rules |
| [`archive/`](./archive/) | Code of the models that beaker no longer uses, and old experiments |

See [`AGENTS.md`](./AGENTS.md) for more on the development workflow.

The code in this repository was largely written by Claude.
