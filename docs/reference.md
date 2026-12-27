# Reference

This page has the details that are too long for the [README](../README.md). The options of each command are listed by `beaker help <command>`, and the JSON format is described in [json.md](json.md).

- [Input files](#input-files)
- [Output files](#output-files)
- [XMP sidecar files](#xmp-sidecar-files)
- [Detections](#detections)
- [Exit status](#exit-status)
- [Speed and devices](#speed-and-devices)
- [Models](#models)

## Input files

Every command accepts photos, directories, glob patterns, and the [JSON Lines](json.md) output of other commands. Quote a pattern, as in `"photos/*/*.jpg"`, if you want beaker to expand it instead of the shell. A photo or JSON Lines can also be piped to stdin, or passed as `-` along with other arguments. By default, only photos directly in a directory are used. Pass `--recursive` to include subdirectories.

| Format | Notes |
|---|---|
| JPEG, PNG, WebP, BMP, TIFF | up to 400 megapixels |
| CR2, CR3, NEF, ARW, DNG, RAF, ORF, RW2 | Beaker reads the JPEG preview that the camera embeds in the RAW file. Bounding boxes refer to the preview, which can be smaller than the RAW image. Previews below 1,000 pixels on the longer side are rejected |
| HEIC, AVIF, JPEG XL, GIF, PSD and other RAW formats | Not supported. Export these photos as JPEG first |

When beaker searches a directory or a pattern, it skips

- RAW and HEIC files for which there is a JPEG with the same name in the same directory,
- images that beaker created from other photos in the input, so that you can process the same directory again,
- files in formats that it cannot read.

It prints a warning with the number of files it skipped.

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

With `-o DIR`, all files are saved in that directory. The structure of the subdirectories is kept, so `beaker crop --recursive -o crops photos/` writes the crops for `photos/may/a.jpg` to `crops/may/`. If two directories on the command line contain photos with the same name, each of them gets its own subdirectory. Images from stdin are named `photo_cutout.png`, `photo-2_cutout.png` and so on.

If a command produces exactly one image, `-o` can also be a `.png` or `.jpg` file, or `-` for stdout.

### Overwriting

Beaker never overwrites one of the input photos, or any other file that it did not create. To recognize its own files, it adds a comment with the name of the original photo and a checksum to every image. It only replaces an image if

- the comment says that it was made from the same photo,
- the checksum shows that it has not been edited since, and
- it is not read-only.

Otherwise, beaker prints a warning and uses a different name, such as `photo.jpg_cutout.png`, or `photo.jpg-2_cutout.png` if that is also taken.

A file that you specify with `-o`, such as `-o bird.png`, will also be replaced if beaker created it from a different photo. If the file was not created by beaker or has been edited, the command fails instead of choosing another name.

Each file is first written under a temporary name and then renamed, so you never end up with half an image if you interrupt a run.

### Metadata

Crops, cutouts and copies with bounding boxes keep the EXIF metadata of the photo, for example the capture time, camera, copyright and location, and also its color profile. Remove the location before you share these images if it should stay private.

## XMP sidecar files

With `--xmp`, beaker saves its results where photo editors can read them:

- `beaker identify --xmp` writes the English and scientific names of the species as keywords.
- `beaker cull --xmp` writes a rating of 5 stars for the photos to keep and 1 star for the others. Photos without a bird don't get a rating.

The file for `photo.jpg` is `photo.xmp`. If there is another photo with the same name but a different extension, it is `photo.jpg.xmp`. A RAW file and its JPEG share one sidecar file.

Beaker never changes a sidecar file that was written or edited by another program. It reports an error for that photo instead. Ratings that you chose yourself in [`beaker-gui`](../beaker-gui/README.md) are also kept.

Whether an editor finds these files depends on the program:

- [darktable](https://docs.darktable.org/usermanual/stable/en/overview/sidecar-files/sidecar-import/) reads them when it imports a photo.
- [digiKam](https://docs.digikam.org/en/setup_application/metadata_settings.html) reads them if "Sidecar file names are compatible with commercial programs" is enabled in its metadata settings.
- Lightroom only reads sidecar files of RAW photos, not of JPEGs.

## Detections

Beaker uses a separate confidence threshold for each class: 0.5 for birds, 0.42 for heads, 0.36 for eyes and 0.25 for beaks. `--confidence` changes the threshold for birds. Birds with a confidence below 0.7 are marked as doubtful.

| In photos with birds | Default | With `--small-birds` |
|---|---|---|
| False positives among the doubtful birds | about 1 in 3 | about 1 in 2 |
| False positives among the others | about 2% | 2 to 3% |

`--small-birds` also runs the detector on up to three overlapping tiles along the longer side of the photo, which makes small birds appear larger. It has no effect on photos of up to 1035 pixels on the longer side.

`--close-ups` runs the detector again on crops of the 8 largest birds. In our tests, this found a correct eye for 5 percentage points more of the birds that are small enough to benefit from it.

Angles are in degrees. 0 points to the right and 90 down. The angle of a bird goes from its tail to its head, and the angle of a head from the eye to the beak.

The [evaluation of the detector](../evaluation/detector/RESULTS.md) explains how we chose these rules and how well they work.

## Exit status

| Status | Meaning |
|---|---|
| 0 | All photos were processed. A photo without a bird is not an error |
| 1 | At least one photo failed, or the command could not run at all, for example because a model could not be downloaded |
| 2 | Invalid options or arguments |

If a photo fails, beaker prints the error to stderr and continues with the others. With `--permissive`, the exit status is only 1 if every photo failed.

## Speed and devices

By default, beaker uses the fastest device that is available for each model:

- **Macs with Apple silicon and macOS 15 or newer:** The detector, the species model and the cutout model run on the GPU, using Core ML. The quality model always runs on the CPU. When you use a model for the first time, macOS has to prepare it, which usually takes about a second, but we have seen up to 15 seconds. This happens again after an update of macOS.
- **NVIDIA GPUs:** Build beaker with `--features cuda`.
- **Everything else:** The CPU, with all cores. Use `--threads 4`, for example, to leave some of them for other programs.

On the same computer, beaker gives identical results every time. Between devices, there are small differences: bounding boxes usually move by less than a pixel, and birds with nearly the same confidence can swap places in the output. If you need the results on a Mac to match other platforms, use `--device cpu`.

The [README](../README.md#performance) has timings for a MacBook Pro. [`evaluation/speed`](../evaluation/speed/RESULTS.md) explains how we measured them and compares the results of CPU and GPU. To time beaker on your own photos, use [`tools/bench.py`](../tools/bench.py).

## Models

`beaker models` lists the models and shows where they are stored. `beaker models --download` downloads all of them, so that you can use beaker offline. To store them in a different directory, set `ONNX_MODEL_CACHE_DIR`.

You can replace each model with your own ONNX file. `detect`, `identify`, `cull`, `cutout` and `quality` accept `--model-path`, or `--model-url` along with an optional `--model-checksum` (MD5). For `identify` and `cutout`, these options refer to the species model and the cutout model, not to the detector. You can also set environment variables, which apply to all commands:

| Model | Environment variables |
|---|---|
| Detector | `BEAKER_DETECT_MODEL_PATH`, `BEAKER_DETECT_MODEL_URL`, `BEAKER_DETECT_MODEL_CHECKSUM` |
| Species model | `BEAKER_IDENTIFY_MODEL_PATH`, `BEAKER_IDENTIFY_MODEL_URL`, `BEAKER_IDENTIFY_MODEL_CHECKSUM` |
| Cutout model | `BEAKER_CUTOUT_MODEL_PATH`, `BEAKER_CUTOUT_MODEL_URL`, `BEAKER_CUTOUT_MODEL_CHECKSUM` |
| Quality model | `BEAKER_QUALITY_MODEL_PATH`, `BEAKER_QUALITY_MODEL_URL`, `BEAKER_QUALITY_MODEL_CHECKSUM` |

The model has to have the same inputs and outputs as the one it replaces. [`identify/README.md`](../identify/README.md#onnx-file) documents them for the species model. `beaker version` shows which models and environment variables are in use.
