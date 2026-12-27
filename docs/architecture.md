# Architecture

Beaker consists of three packages:

- **`beaker/`** is the library that does the actual work. It doesn't print anything, doesn't parse arguments, and its error messages don't mention command-line options.
- **`beaker-cli/`** is the command-line tool `beaker`. It handles arguments, text output and the progress bar, and has one file per command.
- **`beaker-gui/`** is a desktop app that uses the same library.

## Design principles

1. **Never overwrite the user's files.** Beaker never writes to one of the input photos, and only replaces a file if beaker created it and nobody has edited it since. The file also has to be from the same photo, unless the user specified the file name with `-o`. To check this, beaker adds a mark to its images that contains the name of the photo and a checksum of the rest of the file. Outputs are written to a temporary file, which is then renamed.

   Beaker creates the output directory before it processes the first photo. Later, it only creates subdirectories inside it. If a directory that existed at the start is gone, the user has probably renamed it, and beaker reports an error instead of creating it again.

   XMP sidecar files have no mark. Beaker only changes a sidecar file if its content is exactly what beaker itself would have written. Star ratings that the user chose in the GUI are recorded as such in the file, and only the GUI changes them.
2. **An error in one photo doesn't stop the run.** Beaker reports the error, continues with the other photos, and exits with status 1 at the end. With `--permissive`, it only does so if every photo failed. Commands that save files also keep running if stdout is closed, for example by `| head`.
3. **Report results and progress.** Each photo produces one line on stdout, or one [JSON record](json.md) with `--json`, unless `identify --only` filters it out. Diagnostics and the summary at the end go to stderr. Every operation that can take a second or more reports its progress to a `Watch`, and stops soon after the `Watch` is canceled. The library only sends these events. The CLI and the GUI decide how to display them.
4. **Coordinates are pixels in the upright photo.** The EXIF orientation is applied when a photo is read, and every bounding box refers to the result at full resolution.
5. **Decode each photo only once.** All steps of a command share the decoded photo, and only a few photos are in memory at the same time.
6. **Commands can be combined.** Every command accepts the JSON records of the others, reuses the results in them, and only computes what is missing. For example, `beaker cull photos/` prints the same as `beaker detect --json photos/ | beaker cull`. A command prints one record for each record it reads, in the same order, and as soon as possible. It reads at most 1,000 records ahead. Commands that need all photos at once, such as `cull`, read their whole input first (`photo::find` instead of `photo::lines`).
7. **Results are deterministic.** They don't depend on which photo finishes first or on how busy the machine is. Photos are reported in the order of the arguments, and sorted by name within a directory. Beaker selects a device for each model when it loads the model, and makes the same choice in every run. Results on another device differ slightly, usually by less than a pixel ([measurements](../evaluation/speed/RESULTS.md)).

## Modules of the library

| Module | Purpose | Depends on |
|---|---|---|
| `geometry` | Bounding boxes: `BBox`, `PixelRect` | |
| `mark` | Marks in the files created by beaker, which identify the original photo and show whether the file was edited | paths from `photo` |
| `photo` | Finding photos and records in the arguments, and reading photos (pixels, color profile, EXIF) | `mark`, `pipeline`, `record`, `watch` |
| `outputs` | Choosing names for output files, saving JPEG, PNG and text files without overwriting others, copying photos | `mark`, types from `photo` |
| `watch` | Progress events with their descriptions, cancellation, speed and remaining time | names of steps and models |
| `pipeline` | Processing several photos in parallel while keeping them in order, handling errors and cancellation | `watch` |
| `models` | Selecting, downloading and verifying model files | `watch` |
| `session` | Running a model on a device, with ONNX Runtime or Core ML | `coreml`, `watch` |
| `coreml` | Running beaker's own models on the GPU of a Mac | plans created by `tools/coreml.py`, `watch` |
| `sharpness` | Measuring the sharpness of a region, and deciding whether a head is sharp | |
| `detector` | Detecting birds and their parts, and measuring their sharpness | `session`, `sharpness`, types from `photo` and `species` |
| `species` | Identifying the species, genus or family of a bird from the image, location and date | `session`, types from `photo` and `detector` |
| `quality` | PaQ-2-PiQ score of a whole photo | `session` |
| `cutout` | Computing a mask from a photo and its bounding boxes, and removing the background color from the edges | `session`, types from `photo` |
| `series` | Grouping photos into series, ranking them by sharpness, and rejecting those with too little detail | capture times, paths from `photo`, types from `detector` |
| `collage` | Arranging the birds from many photos on a canvas by their outlines | `cutout`, `watch`, types from `photo` and `detector` |
| `overlay` | Drawing bounding boxes on a photo | types from `detector` |
| `sidecar` | Reading and writing star ratings and keywords in XMP sidecar files | `outputs`, types from `photo` |
| `record` | The JSON record of a photo | the types above |

In the CLI, `cli` defines the arguments, `progress` displays the progress, and `commands` contains a `Job` that runs photos or records through a command. If an option or another command can help with an error, `explain` in `commands` adds a hint to the message. It recognizes errors by their type or by constants that the library exports, and never searches the message.

## Core ML

On Macs with Apple silicon and macOS 15 or newer, the detector, the cutout model and the species model run on the GPU through Core ML. ONNX Runtime also has a Core ML backend, but it only runs parts of these models on Core ML, which was slower than using the CPU.

- **Plans.** `tools/coreml.py` converts a released ONNX file to a *plan*: a compiled Core ML model without its weights, along with the position of each weight in the ONNX file. The plans are embedded in the binary and take up 0.4 MB in total. Models without a plan, for example those passed with `--model-path`, run in ONNX Runtime.
- **First use.** When a model is used for the first time, `coreml` combines the plan and the weights in the user's cache directory and verifies the checksum. It then compares the output for a test image with that of ONNX Runtime. If the results differ, beaker uses the CPU on this Mac until macOS is updated.
- **Later runs.** The model is loaded in the background while the first photo is decoded. Core ML has a cache of its own that can become corrupted, for example if several programs load a new model at the same time. Beaker therefore runs the test image again and compares a checksum of the output. If it is wrong, beaker rebuilds the model. A lock file ensures that only one instance of beaker loads a model at a time.
- **New models need a new plan.** Without one, a model still works, but runs on the CPU. A test fails if there is a plan for a model that beaker doesn't download.
