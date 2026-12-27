# How beaker is built

Beaker takes photos of birds and answers five questions: where the birds are, which species they are,
how sharp they are, which shot of a burst to keep, and what the bird looks like without its background.

## Rules

1. **Never harm a photo.** No output path may equal an input path of the run, and a file is replaced
   only if beaker made it from the same photo and nobody changed it since. What beaker makes carries a
   mark with the photo's name and a checksum of the rest of the file. Outputs are written to a temporary
   name and renamed. An XMP file has no mark: beaker changes only one that it can have written word for
   word, and only the window changes stars that the file calls the photographer's.
2. **One photo's failure is one photo's failure.** The run goes on, reports it, and exits 1 at the end
   (with `--permissive`: only when every photo failed). A run that saves files also goes on when nobody
   reads its output any more, as after `| head`.
3. **Say what happened, and what is happening.** Each photo gives one line on stdout, or one JSON object
   with `--json`. Diagnostics go to stderr. Whatever can take a second tells a `Watch` what it does, and
   ends soon when the `Watch` says stop. The library only tells; the program and the window draw.
4. **Pixels are upright, and coordinates are pixels.** EXIF orientation is applied when a photo is
   read, and every box refers to the upright photo at full size.
5. **Decode once.** A photo is read a single time per run, and at most a few are in memory.
6. **Results do not depend on order, speed or machine load.** Photos are reported in the order given,
   then by name. Beaker chooses a device for each model once, before the first photo, and chooses the same
   one next time. Another device gives slightly other numbers, as a rule by less than a pixel:
   [how much](../evaluation/speed/RESULTS.md).

## Modules

| Module | Job | Knows about |
|---|---|---|
| `geometry` | `BBox`, `PixelRect` | nothing |
| `mark` | what a file that beaker made comes from, and whether it was changed | nothing |
| `photo` | find photos in arguments; read one (pixels, colour profile, EXIF) | `image`, EXIF, `mark`, `pipeline`, `watch` |
| `outputs` | names of output files; saving JPEG, PNG and text safely | `photo` types, `mark` |
| `watch` | what beaker is doing, told as it happens; stopping it; speed and time left | names of steps and models |
| `pipeline` | take photos as they come, several at once, through a command; order, errors, stopping | `watch`, nothing about birds |
| `models` | which model file to use; download and check it; `beaker models` | HTTP, cache folder, `watch` |
| `session` | open a model on a device; what it ran on | ONNX Runtime, `coreml`, `watch` |
| `coreml` | run beaker's own models on a Mac's GPU | Core ML, plans made by `tools/coreml.py` |
| `detector` | boxes from pixels | `session` |
| `sharpness` | how much fine detail a region has; whether a head is sharp, which depends on its size | nothing |
| `quality` | PaQ-2-PiQ score of a whole photo | `session` |
| `cutout` | mask from pixels and the birds' boxes; cut out without the background's colour | `session` |
| `species` | which species a bird is, or genus or family, by its picture, the place and the day | `session` |
| `series` | which photos were taken in quick succession; which of them is sharpest, and which are thrown out whatever the others are like | capture times, `sharpness` types |
| `collage` | a place on a canvas for each bird, by outline | `cutout`, `geometry`, `watch` |
| `overlay` | draw boxes on a photo | `detector` types |
| `sidecar` | stars and keywords in XMP files beside photos, and whose the stars are; leaves files of other programs alone | `outputs`, `photo` types |
| `report` | what is written to TOML and JSON | the types above |
| `progress` | the line on the terminal that shows what beaker does | `watch`, indicatif |
| `cli`, `commands/*` | arguments, and one file per command | everything |

Modules above `report` are a library: no printing, no arguments, no paths they invent themselves.

## Models on a Mac's GPU

On Macs with Apple's own processor and macOS 15 or later, the detector, the cutout model and the species
model run on the GPU through Core ML. ONNX Runtime can also use Core ML, but hands it only parts of these
models, which was slower than the processor.

- `tools/coreml.py` translates a released ONNX file into a *plan*: a compiled Core ML model without its
  weights, and where in the ONNX file each weight is. The plans are built into beaker, 0.4 MB in all. A
  model that has no plan, such as one given with `--model-path`, runs in ONNX Runtime.
- The first time, `coreml` puts plan and weights together in the user's cache folder, checks the sum, and
  compares the answers for one picture with those of ONNX Runtime. If they differ, beaker uses the processor
  on this Mac until macOS is updated.
- Later runs open the model in the background while the first photo is read.
- **A new model needs a new plan.** Without one it still works, on the processor. A test fails if a plan is
  for a model that beaker does not download.
