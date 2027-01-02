# Architecture

Beaker consists of these packages:

- **`beaker/`** is the library that does the actual work. It doesn't print anything, doesn't parse arguments, and its error messages don't mention command-line options.
- **`beaker-collage/`** arranges and draws cutouts of birds. It has no models and opens no files, so the library, the command-line tool and the GUI all use it ([collage.md](collage.md)).
- **`beaker-animation/`** finds the bones of these cutouts, from the joints that an addition to the detector has found and from the outline, and moves them, in a collage ([animation.md](animation.md)) or through a scene ([scenes.md](scenes.md)). It doesn't have models and doesn't open files either.
- **[`beaker-tree/`](../../beaker-tree/README.md)** runs The Great Tree, including habitat changes, visits, saved games and replay.
- **`beaker-world/`** simulates birds that react to what people do, for example to food, and tests its rules with random games ([world.md](world.md)). Scenes use it if somebody does something in them.
- **`beaker-cli/`** is the command-line tool `beaker`. It handles arguments, text output and the progress bar, and has one file per command.
- **`beaker-gui/`** is the GUI, which uses the same library and runs natively and in browsers. [gui.md](gui.md) describes how it is built.
- **`beaker-engine/`** runs the models on the CPU in browsers, in place of ONNX Runtime ([README](../../beaker-engine/README.md)).

[models/README.md](../../models/README.md) describes the models that the library runs, how we trained them, and how accurate they are.

## Design principles

1. **Never overwrite the user's files.** Beaker never writes to one of the input photos, and only replaces a file if beaker created it and nobody has edited it since. The file also has to be from the same photo, unless the user specified the file name with `-o`. To check this, beaker adds a mark to its images that contains the name of the photo and a checksum of the rest of the file. Outputs are written to a temporary file, which is then renamed.

   Beaker creates the output directory before it processes the first photo. Later, it only creates subdirectories inside it. If a directory that existed at the start is gone, the user has probably renamed it, and beaker reports an error instead of creating it again.

   XMP sidecar files have no mark. Beaker only changes a sidecar file if its content is exactly what beaker itself would have written. Star ratings that the user chose in the GUI are recorded as such in the file, and only the GUI changes them.
2. **An error in one photo doesn't stop the run.** Beaker reports the error, continues with the other photos, and exits with status 1 at the end. With `--permissive`, it only does so if every photo failed. Commands that save files also keep running if stdout is closed, for example by `| head`.
3. **Report results and progress.** Each photo produces one line on stdout, or one [JSON record](../guide/json.md) with `--json`, unless `identify --only` filters it out. Diagnostics and the summary at the end go to stderr. Every operation that can take a second or more reports its progress to a `Watch`, and stops soon after the `Watch` is canceled. The library only sends these events. The CLI and the GUI decide how to display them.
4. **Coordinates are in pixels, after applying the EXIF orientation.** Beaker rotates each photo when it reads it, and every bounding box refers to the result at full resolution.
5. **Decode each photo only once.** All steps of a command share the decoded photo, and only a few photos are in memory at the same time.
6. **Commands can be combined.** Every command accepts the JSON records of the others, reuses the results in them, and only computes what is missing. For example, `beaker cull photos/` prints the same as `beaker detect --json photos/ | beaker cull`. A command prints one record for each record it reads, in the same order, and as soon as possible. The exceptions are `identify --only`, which skips photos, and `cull`, which sorts them by series and rank. A command reads at most 1,000 records ahead. Commands that need all photos at once, such as `cull`, read their whole input first (`photo::find` instead of `photo::lines`).
7. **Results are deterministic.** They don't depend on which photo finishes first or on how busy the machine is. Photos are reported in the order of the arguments, and sorted by name within a directory. Beaker selects a device for each model when it loads the model, and makes the same choice in every run. Results on another device differ slightly, usually by less than a pixel ([measurements](../../evaluation/speed/RESULTS.md)).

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
| `session` | Running a model on a device, with ONNX Runtime or one of the `engines`; [in a browser](web.md), with ONNX Runtime Web on the GPU or [beaker-engine](../../beaker-engine/README.md) on the CPU (`session_web.rs`) | `engines`, `watch` |
| `engines` | Faster ways to run beaker's own models on Macs, and checking that their output is correct | plans created by `tools/coreml.py`, `watch` |
| `sharpness` | Measuring the sharpness of a region, and deciding whether a head is sharp | |
| `detector` | Detecting birds and their parts, and measuring their sharpness | `session`, `scene`, `sharpness`, types from `photo` and `species` |
| `scene` | The poses and habitats, and choosing the one to report from the output of the detector | |
| `species` | Identifying the species, genus or family of a bird from the image, location and date | `families`, `session`, types from `photo` and `detector` |
| `quality` | Score for the technical quality of a whole photo | `session` |
| `cutout` | Computing a mask from a photo and its bounding boxes, and removing the background color from the edges | `session`, types from `photo` |
| `families` | The family and order of each species, and the taxonomic sequence, from a table in the library | nothing |
| `traits` | The size of each species, how it lives and moves, what it eats and where, and whether it migrates, from a table in the library | `families` |
| `series` | Grouping photos into series, optionally splitting the series by pose, ranking the shots by how much the bird's head shows, and optionally rejecting those with too little detail | capture times, paths from `photo`, types from `detector` |
| `animation` | The crate `beaker-animation`, which moves the birds of `collage` ([animation.md](./animation.md), [scenes.md](./scenes.md)) | `beaker-animation` |
| `collage` | Cutting the birds out of many photos for a collage. It re-exports the crate `beaker-collage`, which arranges and draws them ([collage.md](./collage.md)) | `cutout`, types from `photo` and `detector`, `beaker-collage` |
| `overlay` | Drawing bounding boxes on a photo | `species`, types from `detector` |
| `sidecar` | Reading and writing star ratings and keywords in XMP sidecar files | `outputs`, types from `photo` |
| `record` | The JSON record of a photo | the types above |

In the CLI, `cli` defines the arguments, `progress` displays the progress, and `commands` contains a `Job` that runs photos or records through a command. If an option or another command can help with an error, `explain` in `commands` adds a hint to the message. To decide which hint to add, it looks at the type of the error, or compares it with constants exported by the library. It doesn't match on the text of the message.

## Engines

ONNX Runtime can run every model on every computer. `beaker/src/engines` contains faster alternatives for some models, which so far only exist for Macs. `--device auto` tries them in the order of the list in `engines/mod.rs`, and uses ONNX Runtime if none of them is suitable.

- **Independence.** The rest of the code doesn't depend on a particular engine. To add one, create a file or directory in `engines` with a function that opens a model, and add it to `engines/mod.rs` twice: as a module and in the list. To remove one, delete it along with everything that `git grep` finds for its name outside `evaluation`.
- **Selection.** Each engine decides whether it supports a model and a computer. If it doesn't, beaker tries the next one without a message. If an engine fails, beaker prints a warning and tries the next one, or uses the CPU if there is none left.
- **Checking.** `engines/check.rs` runs an engine on a test image of a bird and compares the output with that of ONNX Runtime. This happens on first use, and again after each update of macOS or beaker. Later runs only compare a checksum of the output.

### Core ML

On Macs with Apple silicon and macOS 15 or newer, the detector, the species model and both cutout models run on the GPU through Core ML. ONNX Runtime also has a Core ML backend, but it only runs parts of these models on Core ML, which was slower than using the CPU.

- **Plans.** `tools/coreml.py` converts a released ONNX file to a *plan*: a compiled Core ML model without its weights, along with the position of each weight in the ONNX file. The plans are embedded in the binary and take up 0.2 MB in total. Models without a plan, for example those passed with `--model-path`, run in ONNX Runtime.
- **First use.** When a model is used for the first time, `engines/coreml.rs` combines the plan and the weights in the user's cache directory and verifies the checksum. It then compares the output for a test image with that of ONNX Runtime. If the results differ, beaker uses the CPU on this Mac until macOS or beaker is updated.
- **Later runs.** The model is loaded in the background while the first photo is decoded. Core ML has a cache of its own that can become corrupted, for example if several programs load a new model at the same time. Beaker therefore runs the test image again and compares a checksum of the output. If it is wrong, beaker rebuilds the model. A lock file ensures that only one instance of beaker loads a model at a time.
- **New models need a new plan.** Without one, a model still works, but runs on the CPU. A test fails if there is a plan for a model that beaker doesn't download.
