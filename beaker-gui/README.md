# Beaker GUI

A life list of the birds in your photos. Open a folder, and beaker finds the birds, names them, checks whether they are
sharp, and lists your best photo of each species, sorted by family as in a field guide.

![The life list: the best photo of each species under the names of the families, with all eyes on one line](docs/life-list.jpg)

(The photos are in the public domain, from [iNaturalist](https://www.inaturalist.org/).)

```bash
cargo run --release --manifest-path beaker-gui/Cargo.toml -- photos/
```

Without a name on the command line, open or drop folders and photos in the GUI. It also reads the folders inside a folder.
The first start downloads the models that find and name birds. You can look at everything that is done while beaker goes
on, and stop it at any time. When you open the same photos again, they are there at once.

There are four places:

- **Life list**: the species, by family, name, date or number of photos. A click opens the page of a species with all
  its photos, where they look, and when you saw them.
- **Photos**: all photos.
- **Series**: shots taken in quick succession, with the proposal of `beaker cull` for which to keep. At 100%, the head of
  the same bird stays at the same place of the screen from shot to shot, so that you can compare them.
- **Collages** cannot be made here yet; `beaker collage` makes them.

The search takes names of species and families, scientific ones too, and names of folders and files. "Add a filter" opens
filters for how sure the name is, the direction in which a bird looks, the date, and the sharpness.

| Key | |
|---|---|
| Arrows, Enter, Esc | go from picture to picture, open one, go back |
| Space | select a picture; at a single photo, switch between the whole photo and 100% |
| / | search |
| F | show or hide the filters |
| [ ] | previous and next species |
| K, X, U | keep, reject, leave it to beaker |
| 1 to 5 | give stars |
| B | show or hide the boxes and the sharpness |
| V | in the series, show only the photos to keep |
| Ctrl+1 to Ctrl+4 | the four places |
| Ctrl+Z, Ctrl+Shift+Z | undo and redo |
| Ctrl+S | save your ratings |
| Ctrl+O, Ctrl+Q | open a folder, quit |

On a Mac, press Cmd instead of Ctrl.

## Your ratings

A photo that you keep has 5 stars, and one that you reject has 1. beaker remembers your ratings by itself. For other
programs, "Export" writes them to XMP files beside the photos, and "Save" in the series writes what `beaker cull --xmp`
and `-o` write, with your decisions in place of beaker's. The files say which stars are your decisions: they are read
back, and `beaker cull --xmp` leaves them as they are. The photos themselves are never changed.

If beaker proposes no photo of a series, no head in it has enough detail: the button "Leave to beaker" says so, and
[`cull`](../README.md#what-the-results-mean) goes by the same limit.

## Results of the command line

The GUI also opens the lines that `beaker detect --json` and the other commands print, saved in a file. It takes the
birds and their names from there, and needs no model for them:

```bash
beaker identify --json photos/ > birds.jsonl
beaker-gui birds.jsonl
```

## Systems

It needs OpenGL. On Linux the dialogs for files need a desktop portal or `zenity`, and Wayland takes no dropped files.

[docs/window.md](../docs/window.md) says how the GUI is built. `just gui-ci` checks the format and runs clippy, the build
and the tests. Two tests need the model that finds birds; none needs a screen.
