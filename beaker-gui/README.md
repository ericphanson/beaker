# Beaker GUI

A window to go through a day of bird photos and pick the ones to keep. It shows them series by series
with the proposal of `beaker cull`, whose code it uses, and lets you compare shots at 100%: the head of
the same bird stays at the same place of the screen from shot to shot.

![A jacana at 100%, above the strip with the shots of its series](docs/window.jpg)

(The series is made from one public-domain
[photo of a Madagascar jacana](https://www.inaturalist.org/photos/452184974), shifted and blurred.
"keep?" is beaker's proposal; "keep" and "reject" are the photographer's decisions.)

```bash
cargo run --release --manifest-path beaker-gui/Cargo.toml -- photos/
```

Without a name on the command line, open or drop folders and photos in the window. A folder without
photos of its own stands for the folders inside it. The first start downloads the model that finds
birds.

The bar at the bottom says what beaker does and how long it will take. You can look at each photo as soon
as it is read, and decide, before beaker has judged it. "Stop" ends the work at any time: you can go through
what is judged so far and save it, or let beaker go on. "2 failed…" lists the photos that beaker could not
judge, and why, and lets it try again.

It also opens the lines that `beaker detect --json` and the other commands print, saved in a file. It takes
the birds and their names from there, and needs no model for them:

```bash
beaker identify --json photos/ > birds.jsonl
beaker-gui birds.jsonl
```

| Key | |
|---|---|
| ← → | previous and next shot, the best of a series first |
| ↑ ↓ | previous and next series |
| Space, or a click on the photo | the whole photo, or 100% at the bird's head; drag to move it |
| K, X, U | keep, reject, leave it to beaker |
| B | show or hide the boxes and the sharpness |
| V | show only the photos to keep |
| S | save |
| Ctrl+O, Ctrl+Q (Cmd on a Mac) | open a folder, quit |

"Names of the birds" adds the species, and downloads another model the first time. "Save…" writes what
`beaker cull --xmp` and `-o` write, with your decisions in place of beaker's. A photo that you
keep has 5 stars, one that you reject 1. Nothing is written before that, and the photos themselves are
never changed. The files with the stars say which of them are your decisions. If you open the photos
again, these are read back, and `beaker cull --xmp` leaves them as they are.

Beaker always suggests keeping the best shot of a series, even if it is blurry. Unlike [`beaker cull`](../README.md#culling),
the app has no option to reject shots with too little detail yet.

It needs OpenGL. On Linux the dialogs for files need a desktop portal or `zenity`, and Wayland takes no
dropped files.

| File | What it does |
|---|---|
| `src/choice.rs` | series, order and decisions, without a window |
| `src/work.rs` | what takes time, on threads: judging, reading, naming, saving |
| `src/app.rs` | the window, the first screen, opening files |
| `src/photos.rs` | the open photos: bars, strip, keys, saving |
| `src/picture.rs` | the large photo |
| `src/recent.rs`, `src/style.rs` | what was opened last; colours and font |

`just gui-ci` checks the format and runs clippy, the build and the tests. One test needs the model that
finds birds; none needs a screen.
