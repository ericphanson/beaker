# Reference

This page has the details that are too long for the [README](../../README.md). The options of each command are listed by `beaker help <command>`, and the JSON format is described in [json.md](json.md).

- [Input files](#input-files)
- [Output files](#output-files)
- [XMP sidecar files](#xmp-sidecar-files)
- [Detections](#detections)
- [Exit status](#exit-status)
- [Flowers and wallpaper](#flowers-and-wallpaper)
- [Settings of the layouts and patterns](#settings-of-the-layouts-and-patterns)
- [Speed and devices](#speed-and-devices)
- [Models](#models)
- [Upgrading from 0.7](#upgrading-from-07)
- [Upgrading from 0.6](#upgrading-from-06)

## Input files

Every command accepts photos, directories, glob patterns, and the [JSON Lines](json.md) output of other commands. Quote a pattern, as in `"photos/*/*.jpg"`, if you want beaker to expand it instead of the shell. A photo or JSON Lines can also be piped to stdin, or passed as `-` along with other arguments. By default, only photos directly in a directory are used. Pass `--recursive` to include subdirectories.

| Format | Notes |
|---|---|
| JPEG, PNG, WebP, BMP, TIFF | up to 400 megapixels |
| CR2, CR3, NEF, ARW, DNG, RAF, ORF, RW2 | Beaker reads the JPEG preview that the camera embeds in the RAW file. Bounding boxes refer to the preview, which can be smaller than the RAW image. Previews below 1,000 pixels on the longer side are rejected |
| HEIC, AVIF, JPEG XL, GIF, PSD and other RAW formats | Not supported. Export these photos as JPEG first |

Beaker skips some of the files it finds, and prints a warning with the number of skipped files:

- RAW and HEIC files, if the input also contains a JPEG with the same name in the same directory.
- Images that beaker created from other photos in the input, so that you can process the same directory again. `cull` and `identify --xmp` skip all images created by beaker, unless the input contains nothing else.
- Images in the output directory, unless you pass that directory as input.
- Files in formats that beaker can't read. If you list such a file explicitly, you get an error instead.

## Output files

### File names

The output for `photo.jpg` is saved next to it:

| Command | File |
|---|---|
| `crop` | `photo_crop-bird.jpg`, `photo_crop-head.jpg` and so on. If there are several birds, their number is added, as in `photo_crop-head-02.jpg`. If both eyes of a bird are visible, they get the letters `a` and `b` |
| `boxes` | `photo_boxes.jpg`, scaled down to at most 2048 pixels on the longer side |
| `cutout` | `photo_cutout.png`, or `photo_cutout.jpg` with `--background` |
| `cutout --mask` | also `photo_mask.png` |

If the directory contains both `photo.jpg` and `photo.png`, the extension becomes part of the name, as in `photo.jpg_cutout.png` and `photo.png_cutout.png`.

With `-o DIR`, all files are saved in that directory. With `--recursive`, the subdirectory structure is preserved, so `beaker crop --recursive -o crops photos/` writes the crops for `photos/may/a.jpg` to `crops/may/`. If two directories on the command line contain photos with the same name, each of them gets its own subdirectory. Images from stdin are named `photo_cutout.png`, `photo-2_cutout.png` and so on.

If a command produces exactly one image, `-o` can also be a `.png` or `.jpg` file, or `-` for stdout.

### Overwriting

Beaker never overwrites one of the input photos, or any other file that it did not create. To recognize its own files, it adds a comment with the name of the original photo and a checksum to every image. It only replaces an image if

- the comment says that it was made from the same photo,
- the checksum shows that it has not been edited since, and
- it is not read-only.

Otherwise, beaker prints a warning and uses a different name, such as `photo.jpg_cutout.png`, or `photo.jpg-2_cutout.png` if that is also taken.

A file that you specify with `-o`, such as `-o bird.png`, will also be replaced if beaker created it from a different photo. If the file was not created by beaker, has been edited or is read-only, the command fails instead of choosing another name.

Each file is first written under a temporary name and then renamed, so you never end up with half an image if you interrupt a run.

### Metadata

Crops, cutouts and copies with bounding boxes retain the color profile of the photo and its EXIF metadata, for example the capture time, the camera, the copyright and the GPS location. If the location should stay private, remove it before you share these images.

## XMP sidecar files

With `--xmp`, beaker saves its results where photo editors can read them:

- `beaker identify --xmp` writes the English and scientific names of the species as keywords.
- `beaker cull --xmp` writes a rating of 5 stars for the photos to keep and 1 star for the others. Photos without a bird don't get a rating.

The file for `photo.jpg` is `photo.xmp`. If there is another photo with the same name but a different extension, it is `photo.jpg.xmp`. A RAW file and its JPEG share one sidecar file.

Beaker never changes a sidecar file that was written or edited by another program. It reports an error for that photo instead. Ratings that you chose yourself in [`beaker-gui`](../../beaker-gui/README.md) are also kept.

Not all photo editors read these files automatically:

- [darktable](https://docs.darktable.org/usermanual/stable/en/overview/sidecar-files/sidecar-import/) reads them when it imports a photo.
- [digiKam](https://docs.digikam.org/en/setup_application/metadata_settings.html) reads them if "Sidecar file names are compatible with commercial programs" is enabled in its metadata settings.
- Lightroom only reads sidecar files of RAW photos, not of JPEGs.

## Detections

Beaker uses a separate confidence threshold for each class: 0.5 for birds, 0.38 for heads, 0.44 for eyes and 0.48 for beaks. `--confidence` changes the threshold for birds. Birds with a confidence below 0.7 are marked as doubtful.

In photos with birds, about half of the doubtful birds are false positives, and about 5% of the others. With `--small-birds`, there are more of them, but we haven't measured how many for the present detector.

`--small-birds` also runs the detector on a grid of overlapping tiles that covers the whole photo, with two or three tiles along the longer side. Small birds take up more of a tile than of the whole photo, so the detector is more likely to find them. A large photo with an aspect ratio of 3:2 is split into 6 tiles, so detection takes several times as long. The option has no effect if the longer side of the photo is 1,150 pixels or less.

`--close-ups` runs the detector again on enlarged crops of the 8 largest birds, mainly to find more eyes. It skips birds that already fill most of the photo, since a crop would hardly enlarge them. For the other birds, this increased the percentage with a correctly detected eye by about 5 points in our tests with the detector of beaker 0.7.

Orientations are given as angles in degrees, measured clockwise from the positive horizontal axis: 0 means facing right, 90 facing down, 180 facing left, and 270 facing up. For a bird, this is the direction from the tail to the head, and for a head, the direction from the eye to the beak.

The pose of a bird is reported if its confidence is at least 0.502, or 0.72 for flying birds. For the habitat, the threshold is 0.322. These thresholds can't be changed, but you can filter the [JSON output](json.md#recipes) if you need a higher confidence. We evaluated both without the options above ([results](../../models/detector/evaluation/PLAN-small.md#thresholds-for-poses-and-habitats)). With `--close-ups`, a bird keeps the pose from the full photo. With `--small-birds`, the pose of a bird that was found in a tile is based on that tile. The habitat always comes from the full photo.

The [evaluation of the rules](../../models/detector/evaluation/RESULTS.md) explains how we chose them and how well they worked with the detector of beaker 0.7. We chose the thresholds again for the [present detector](../../models/detector/evaluation/PLAN-small.md).

## Flowers and wallpaper

`beaker collage` with `--layout flower` or `--layout tiles` repeats one triangular piece of a photo. By default, beaker looks for a piece around the head of the bird. Use `--piece X,Y,SIZE,ANGLE` to choose it yourself:

```bash
beaker collage bird.jpg --layout flower --piece 0.4,0.25,0.15,180
```

- `X,Y` is the point of the photo that becomes the center of the flower, measured from the top left corner of the photo.
- `SIZE` is the length of a petal in the photo.
- `ANGLE` is the direction in which the petal lies in the photo, starting at `X,Y`. As for [birds](#detections), 0 is right and 90 is down.

`X`, `Y` and `SIZE` are fractions of the width of the photo, also for `Y`, so in a photo with an aspect ratio of 3:2, the bottom edge is at 0.667. If the piece extends beyond the edge of the photo, the photo is mirrored there.

For `tiles`, you can add the symmetry of the pattern as a fifth value, for example `--piece 0.4,0.25,0.15,180,p4m`. The names are those of the [wallpaper groups](https://en.wikipedia.org/wiki/Wallpaper_group): p6m (the default), p6, p4m, p3m1, p4g, p31m, p4, p3, cmm and pmm.

`--piece` needs exactly one photo. In the GUI, you can drag the piece around on the photo, and the command that it shows for a collage includes the piece.

The piece shows the photo with everything around the bird. To repeat only the bird, without its photo, choose a color with `--background`. Beaker then cuts out the bird and puts it on that color. This also works with `--piece`, and the coordinates stay the same:

```bash
beaker collage bird.jpg --layout flower --background "#d0e8f0"
```

In the GUI, choose the photo or a color under Paper.

## Settings of the layouts and patterns

`beaker collage --adjust NAME=VALUE` changes what only some layouts and patterns have. Separate several settings with commas, for example `--layout stare --adjust middle=200,sizes=yes`. The GUI has the same settings as knobs and buttons under Adjust.

| Setting | Layouts and patterns | Values | Default | What it changes |
|---|---|---|---|---|
| `middle` | `stare` | 100 to 300 | 150 | Size of the bird in the middle, in percent of the size of the others |
| `hole` | `ring` | 0 to 80 | 32 | Width of the open middle, in percent of the shorter side of the picture. The birds get smaller for a large one |
| `wires` | `wires` | 1 to 9 | Depends on the birds | Number of wires |
| `rows` | `class`, `plate` | 1 to 16 | Depends on the birds | Number of rows |
| `times` | `heart`, `text`, `silhouette` | 1 to 10 | 1, or more in `text` with few birds | How often each bird appears. With more birds, the shape is easier to recognize |
| `depth` | `flock` | 0 to 90 | Depends on the number of birds | How much smaller the birds far away are, in percent |
| `sizes` | `packed`, `ring`, `stare`, `pairs`, `plate`, `wires`, `branch`, `repeat` | `yes` or `no` | `no`, or `yes` in `branch` | Large species are larger than small ones. The differences are smaller than in nature, so that a wren next to an eagle can still be seen. In `stare`, `middle` multiplies the size of the species |
| `bough` | `branch` | `auto`, `log`, `stump`, `rock`, `larch`, `jessamine`, `winterberry`, `alder`, `ardisia`, `nutmeg` or `apple` | Depends on the birds and `--seed` | The [plant](../development/collage.md#decorations) on which the birds sit |
| `second` | `branch` | `auto`, `none`, or the same plants as for `bough` | Depends on the birds and `--seed` | Another plant |
| `right` | `branch` | `yes` or `no` | Depends on `--seed` | The bough comes in from the right. A second plant is on the other side |
| `plant-size` | `branch` | 60 to 180 | 100 | Size of the plants, in percent of the usual size |
| `bird-size` | `branch` | 50 to 250 | 100 | Size of the birds, in percent of the usual size |
| `letters` | `text` | `sign`, `poster`, `playful`, `tall` or `script` | `sign` | Font of the word |
| `close` | `mosaic` | 0 to 100 | 100, or 0 for a bird without a visible head | How close up the large bird is: 0 shows all of it, and 100 only its head |
| `face` | `mosaic` | 0 to 100 | 72 | How much smaller the birds on the face are |
| `rings` | `rosette` | 1 to 5 | Depends on the birds | Number of rings, one inside the other. Each bird of `--main` has at least one |
| `lean` | `rosette` | -90 to 90 | 0 | How many degrees each bird is tilted |
| `facing` | `rosette` | `yes` or `no` | Depends on `--seed` | The birds of each ring stand bill to bill |
| `birds` | `fit` | 1 to 4 | Depends on the birds | Number of different birds. It has no effect with `--main` |
| `tones` | `fit` | `yes` or `no` | `no` | Light and dark shapes behind the birds |
| `frieze` | `border` | `mixed`, `bill-to-bill`, `one-way`, `tumbling-pairs`, `tumbling`, `upside-down`, `reflected-pairs` or `reflected` | `mixed` | How the birds in each row stand |
| `symmetry` | `tiles` | `auto`, or a [wallpaper group](#flowers-and-wallpaper) | `auto` | Symmetry in which the piece of the photo is repeated |

Not every number of rows, wires or repetitions looks good with every number of birds. In `class` and `plate`, birds keep at least half of the size that they have with the default number of rows, and in `plate`, the names below them don't touch. Beaker uses the nearest number with which this is possible. For example, 16 birds in `plate` on a canvas of 900 x 675 pixels can have 3 or 4 rows, and `rows=9` gives 4.

## Exit status

| Status | Meaning |
|---|---|
| 0 | All photos were processed. A photo without a bird is not an error |
| 1 | At least one photo failed, or the command could not run at all, for example because a model could not be downloaded |
| 2 | Invalid options or arguments |

If a photo fails, beaker prints the error to stderr and continues with the others. With `--permissive`, the exit status is only 1 if every photo failed.

## Speed and devices

By default, beaker uses the fastest device that is available for each model:

- **Macs with Apple silicon and macOS 15 or newer:** The detector, the species model and both cutout models run on the GPU, using Core ML. The quality model is small and runs on the CPU, and so do the additions to the detector for `detect --joints` and `animate`. When you use a model for the first time, macOS has to prepare it, which usually takes about a second, but we have seen up to 15 seconds. This happens again after an update of macOS.
- **NVIDIA GPUs:** Build beaker with `--features cuda`. Only the additions to the detector for `detect --joints` and `animate` still run on the CPU.
- **Everything else:** The CPU, with all cores. Use `--threads 4`, for example, to leave some of them for other programs.

On the same computer, beaker gives identical results every time. Between devices, there are small differences: bounding boxes usually move by less than a pixel, and birds with nearly the same confidence can swap places in the output. If you need the results on a Mac to match other platforms, use `--device cpu`.

The [README](../../README.md#performance) has timings for a MacBook Pro and for a server without a GPU. [`evaluation/speed`](../../evaluation/speed/RESULTS.md) explains how we measured them and compares the results of CPU and GPU. To time beaker on your own photos, use [`tools/bench.py`](../../tools/bench.py).

## Models

`beaker models` lists the models and shows where they are stored. `beaker models --download` downloads all of them, so that you can use beaker offline. To store them in a different directory, set `ONNX_MODEL_CACHE_DIR`. Beaker also uses models from a directory `models` beside the program, for example if you copy both to a computer without internet.

You can replace each model with your own ONNX file. `detect`, `identify`, `cull`, `cutout` and `quality` accept `--model-path`, or `--model-url` along with an optional `--model-checksum` (MD5). For `identify` and `cutout`, these options refer to the species model and the cutout model, not to the detector. You can also set environment variables, which apply to all commands:

| Model | Environment variables |
|---|---|
| Detector | `BEAKER_DETECT_MODEL_PATH`, `BEAKER_DETECT_MODEL_URL`, `BEAKER_DETECT_MODEL_CHECKSUM` |
| Joints | `BEAKER_JOINTS_MODEL_PATH`, `BEAKER_JOINTS_MODEL_URL`, `BEAKER_JOINTS_MODEL_CHECKSUM` |
| Water and ground | `BEAKER_SURFACES_MODEL_PATH`, `BEAKER_SURFACES_MODEL_URL`, `BEAKER_SURFACES_MODEL_CHECKSUM` |
| Species model | `BEAKER_IDENTIFY_MODEL_PATH`, `BEAKER_IDENTIFY_MODEL_URL`, `BEAKER_IDENTIFY_MODEL_CHECKSUM` |
| Cutout model | `BEAKER_CUTOUT_MODEL_PATH`, `BEAKER_CUTOUT_MODEL_URL`, `BEAKER_CUTOUT_MODEL_CHECKSUM` |
| Quality model | `BEAKER_QUALITY_MODEL_PATH`, `BEAKER_QUALITY_MODEL_URL`, `BEAKER_QUALITY_MODEL_CHECKSUM` |

The options and variables for the cutout model also apply to `cutout --any-subject`, which otherwise uses a model of its own.

The model has to have the same inputs and outputs as the one it replaces, but a cutout model without the input for the bounding box works as well. The models for joints and for water and ground are additions to the detector and only work with the version for which they were made, so `animate` and `detect --joints` can't be used with another detector. [`models/species/training/README.md`](../../models/species/training/README.md#onnx-file) documents them for the species model. Beaker refuses species models that were made for version 0.8.0 or earlier, because they expect another value for an unknown location. `tools/finish.py identify OLD.onnx --name NAME --out DIR` in [beaker's repository](../../tools/finish.py) converts them. `beaker version` shows which models and environment variables are in use, and the [JSON output](json.md) says which version, model and options each result comes from.

## Upgrading from 0.8

- **Birds made of birds:** In `--layout mosaic`, the small birds keep the colors of their photos, and nothing of the photo of the large bird is in the picture. So the setting `--adjust tint` is gone. The large bird isn't one of the small ones, and birds that don't help to make it are left out. The [JSON output](json.md) lists those under `left_out`.
- **Silhouette:** `--layout silhouette` no longer takes the outline of the first photo, but chooses a bird whose outline is easy to recognize. Use `--main PHOTO` for a certain one.

## Upgrading from 0.7

- **Results:** The detector, the species model and the quality model are new, so you will get slightly different bounding boxes, names, confidences and scores. Beaker downloads the new models the first time it needs them. Each record in the [JSON output](json.md) now says in `made_by` which version and model it comes from.
- **Sharpness:** Beaker only calls a head "sharp" or "blurred" if this is clear, and no longer calls any head "soft". The limits are new, too, and depend on the [detail](../../README.md#what-the-results-mean) instead of the blur score. Most heads get neither label. In that case, the output only shows the numbers, as in `head (blur 43, detail 8.7)`, and the `verdict` in the [JSON output](json.md) is `uncertain`. The blur score and the detail are calculated as before, but can differ a little, because the new detector draws slightly different boxes around the heads. `cull` and `collage` can therefore choose other photos, too. Scripts that select sharp birds by the `verdict` will find fewer of them, so use a limit for the `detail` instead, such as 11.5.

## Upgrading from 0.6

The command line changed in version 0.7:

| 0.6 | 0.7 |
|---|---|
| `cargo install --git ... beaker` | `cargo install --git ... beaker-cli` |
| `beaker detect --crop=head` | `beaker crop --part head` |
| `beaker detect --bounding-box` | `beaker boxes` |
| `beaker detect -c 0.6` | `beaker detect --confidence 0.6` |
| `--output-dir DIR` | `-o DIR`, or `--output DIR` |
| `--metadata`, `--metadata-index FILE` | `--json > FILE` |
| `--force` | removed. Beaker replaces its own earlier output, but no other files |
| `beaker cutout --background-color "255,255,255,255"` | `beaker cutout --background white` |
| `beaker cutout --save-mask` | `beaker cutout --mask` |
| `beaker cutout --alpha-matting`, `--post-process` | removed |
| `beaker detect --refine-detection-quality` | removed. `detect` always measures the sharpness of each head |
| `beaker quality --save-heatmap`, and the options for tuning the score | removed |

- **Position of options:** `--recursive` and `--permissive` now have to come after the command, as in `beaker detect --recursive photos/`.
- **File names:** Crops are saved as `photo_crop-head.jpg` (previously `photo_crop_head.jpg`), and copies with bounding boxes as `photo_boxes.jpg` (previously `photo_bounding-box.jpg`).
- **Results:** The detector and the cutout model are new, and there is a new blur score, so you will get different detections, confidences and cutouts.
