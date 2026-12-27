# How beaker is built

Beaker takes photos of birds and answers five questions: where the birds are, which species they are,
how sharp they are, which shot of a burst to keep, and what the bird looks like without its background.

It is three packages. `beaker/` is a library that does the work; it prints nothing, reads no arguments and
knows no option's name. `beaker-cli/` is the program `beaker`: arguments, words for people, the line of progress,
and one file per command. `beaker-gui/` is the GUI on the same library; [window.md](window.md) says how it is built.

## Rules

1. **Never harm a photo.** No output path may equal an input path of the run, as far as beaker knows them yet,
   and a file is replaced only if beaker made it and nobody changed it since. It must also be from the same
   photo, unless the user named the file. What beaker makes carries a mark with the photo's name and a checksum
   of the rest of the file. Outputs are written to a temporary name and renamed. Beaker creates the folder that the user gives for
   results before the first photo, and later only folders within it: a photo's folder may have another name by
   then, and must not come back. An XMP file has no mark: beaker changes only one that it can have written word
   for word, and only the GUI changes stars that the file calls the photographer's.
2. **One photo's failure is one photo's failure.** The run goes on, reports it, and exits 1 at the end
   (with `--permissive`: only when every photo failed). A run that saves files also goes on when nobody
   reads its output any more, as after `| head`.
3. **Say what happened, and what is happening.** Each photo gives one line on stdout, or one
   [JSON object](json.md) with `--json`, unless `identify --only` leaves it out. Diagnostics go to stderr.
   Whatever can take a second tells a `Watch` what it does, and ends soon when the `Watch` says stop. The
   library only tells; the program and the GUI draw. After several photos, `detect`, `identify`, `cull` and the
   commands that save pictures of each photo end by summing them up, on stderr.
4. **Pixels are upright, and coordinates are pixels.** EXIF orientation is applied when a photo is
   read, and every box refers to the upright photo at full size.
5. **Decode once.** A photo is read a single time for each answer, and at most a few are in memory.
6. **Use what is known.** Every command takes the lines of another in place of photos, finds what is missing,
   and does its own part anew. So `beaker cull photos/` prints the same as
   `beaker detect --json photos/ | beaker cull`. A command does one thing; what another does comes through
   the pipe. It answers each line as it comes, one for one and in order, and reads at most a thousand ahead.
   Whatever must know all photos first, as `cull` does, reads the lines to their end: `photo::lines` or
   `photo::find`.
7. **Results do not depend on order, speed or machine load.** Photos are reported in the order given,
   then by name. Beaker chooses a device for each model once, when it opens it, and chooses the same
   one next time. Another device gives slightly other numbers, as a rule by less than a pixel:
   [how much](../evaluation/speed/RESULTS.md).

## Modules

| Module | Job | Knows about |
|---|---|---|
| `geometry` | `BBox`, `PixelRect` | nothing |
| `mark` | what a file that beaker made comes from, and whether it was changed | `photo` paths |
| `photo` | find photos and lines in arguments; read a photo (pixels, colour profile, EXIF) | `image`, EXIF, `mark`, `pipeline`, `record`, `watch` |
| `outputs` | names of output files; saving JPEG, PNG and text safely; copying photos | `photo` types, `mark` |
| `watch` | what beaker is doing, told as it happens, and the words for it; stopping it; speed and time left | names of steps and models |
| `pipeline` | take photos as they come, several at once, through a command; order, errors, stopping | `watch`, nothing about birds |
| `models` | which model file to use; download and check it; `beaker models` | HTTP, cache folder, `watch` |
| `session` | open a model on a device; what it ran on | ONNX Runtime, `engines`, `watch` |
| `engines` | other ways to run beaker's own models; whether their answers are right | Core ML, Metal, plans made by `tools/coreml.py`, `watch` |
| `sharpness` | how much fine detail a region has; whether a head is sharp, which depends on its size | nothing |
| `detector` | birds and their parts, and how sharp they are | `session`, `sharpness`, `photo` and `species` types |
| `quality` | PaQ-2-PiQ score of a whole photo | `session` |
| `cutout` | mask from a photo and the birds' boxes; cut out without the background's colour | `session`, `photo` types |
| `families` | the family and order of each species, and the taxonomic sequence, from a table in the library | nothing |
| `species` | which species a bird is, or genus or family, by its picture, the place and the day | `families`, `session`, `photo` and `detector` types |
| `series` | which photos were taken in quick succession; which of them is sharpest, and which are thrown out whatever the others are like | capture times, `photo` paths, `detector` types |
| `collage` | cuts birds out of many photos and finds each a place on a canvas, by outline | `cutout`, `photo` and `detector` types, `watch` |
| `overlay` | draw boxes on a photo | `detector` types |
| `sidecar` | stars and keywords in XMP files beside photos, and whose the stars are; leaves files of other programs alone | `outputs`, `photo` types |
| `record` | all that is known about a photo, as a line of JSON | the types above |

The library invents no paths itself. Its errors say what is wrong; where an option or a command helps, `explain` in
the program's `commands` adds which, by what the error holds, never by its words.

The program has `cli`, the arguments; `progress`, the line on the terminal that shows what beaker does; and
`commands`, whose `Job` takes photos or lines through one of them.

## Engines

ONNX Runtime can run every model on every computer. `beaker/src/engines` holds faster ways for some models on some
computers. `--device auto` tries them in the order of the list in `engines/mod.rs`, and takes ONNX Runtime
if none fits.

- **Nothing outside the folder names an engine**, so that one can come and go without changes elsewhere. To add one, put a
  file or folder there with a function that opens a model, and name it twice in `engines/mod.rs`: as a module and in the
  list. To remove one, delete these.
- An engine decides itself whether it is for a model and a computer. If not, the next one is asked, in
  silence. If it fails to open, beaker warns and asks the next one.
- `engines/check.rs` compares an engine's answers for a picture of a bird with ONNX Runtime's, the first time and after each
  update of macOS. Later runs compare a checksum.

### Core ML

On Macs with Apple's own processor and macOS 15 or later, the detector, the cutout model and the species
model run on the GPU through Core ML. ONNX Runtime can also use Core ML, but hands it only parts of these
models, which was slower than the processor.

- `tools/coreml.py` translates a released ONNX file into a *plan*: a compiled Core ML model without its
  weights, and where in the ONNX file each weight is. The plans are built into beaker, 0.4 MB in all. A
  model that has no plan, such as one given with `--model-path`, runs in ONNX Runtime.
- The first time, `engines/coreml.rs` puts plan and weights together in the user's cache folder, checks the sum, and
  compares the answers for one picture with those of ONNX Runtime. If they differ, beaker uses the processor
  on this Mac until macOS is updated.
- Later runs open the model in the background while the first photo is read. They give it the same picture
  again and compare a checksum of the answers, because Core ML's own cache can be damaged, for example when
  several programs open a new model at the same time. If the answers are wrong, beaker builds the model again.
  A lock file lets only one beaker at a time open a model.
- **A new model needs a new plan.** Without one it still works, on the processor. A test fails if a plan is
  for a model that beaker does not download.

### The detector on an M5

`engines/metal_detect` runs the released detector on a Mac with an M5 or later and macOS 26 or later, with shaders written for this one
model and for the hardware for matrices in these GPUs. Its answers are as close to ONNX Runtime's as Core
ML's are, and it takes about half the time: [results](../evaluation/speed/RESULTS.md).

- `network.rs` lists the passes of the network, and which weights go where; `weights.rs` reads them from the ONNX file each time;
  `gpu.rs` runs the passes, for up to three photos at once.
- **It knows one file**, by its MD5. A new detector runs through Core ML or ONNX Runtime instead, and a test fails until
  this folder is deleted or made anew.
- `--device coreml` avoids it. There is no option that asks for it.
- GitHub's Macs have no M5. Its tests with the model end early there, so run `just ci` on an M5 before a release.
