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
3. **Say what happened, and what is happening.** Each photo gives one line on stdout, or one
   [JSON object](json.md) with `--json`. Diagnostics go to stderr. Whatever can take a second tells a `Watch`
   what it does, and ends soon when the `Watch` says stop. The library only tells; the program and the window
   draw.
4. **Pixels are upright, and coordinates are pixels.** EXIF orientation is applied when a photo is
   read, and every box refers to the upright photo at full size.
5. **Decode once.** A photo is read a single time per run, and at most a few are in memory.
6. **Use what is known.** Every command takes the lines of another in place of photos, finds what is missing,
   and does its own part anew. So `beaker cull photos/` prints the same as
   `beaker detect --json photos/ | beaker cull`.
7. **Results do not depend on order, speed or machine load.** Photos are handled and reported in the
   order given, then by name.

## Modules

| Module | Job | Knows about |
|---|---|---|
| `geometry` | `BBox`, `PixelRect` | nothing |
| `mark` | what a file that beaker made comes from, and whether it was changed | `photo` paths |
| `photo` | find photos in arguments; read one (pixels, colour profile, EXIF) | `image`, EXIF, `mark`, `pipeline`, `record`, `watch` |
| `outputs` | names of output files; saving JPEG, PNG and text safely; copying photos | `photo` types, `mark` |
| `watch` | what beaker is doing, told as it happens; stopping it; speed and time left | names of steps and models |
| `pipeline` | take photos as they come, decode ahead, run models in order, write behind; errors | `watch`, nothing about birds |
| `models` | which model file to use; download and check it; `beaker models` | HTTP, cache folder, `watch` |
| `session` | open a model on a device; what it ran on | ONNX Runtime, `watch` |
| `sharpness` | how much fine detail a region has; whether a head is sharp, which depends on its size | nothing |
| `detector` | birds and their parts, and how sharp they are | `session`, `sharpness`, `photo` and `species` types |
| `quality` | PaQ-2-PiQ score of a whole photo | `session` |
| `cutout` | mask from a photo and the birds' boxes; cut out without the background's colour | `session`, `photo` types |
| `species` | which species a bird is, or genus or family, by its picture, the place and the day | `session`, `photo` and `detector` types |
| `series` | which photos were taken in quick succession; which of them is sharpest | capture times, `photo` paths, `detector` types |
| `collage` | cuts birds out of many photos and finds each a place on a canvas, by outline | `cutout`, `photo` and `detector` types, `watch` |
| `overlay` | draw boxes on a photo | `detector` types |
| `sidecar` | stars and keywords in XMP files beside photos, and whose the stars are; leaves files of other programs alone | `outputs`, `photo` types |
| `record` | all that is known about a photo, as a line of JSON | the types above |
| `progress` | the line on the terminal that shows what beaker does | `watch`, indicatif |
| `cli`, `commands/*` | arguments, and one file per command | everything |

Modules above `progress` are a library: no printing, no arguments, no paths they invent themselves.
