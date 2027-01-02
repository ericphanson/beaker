# Beaker GUI

The GUI makes beaker easy to use without the command line: add some photos, and name the birds, pick the best shots, cut the birds out, or make a collage. Beaker detects the birds, identifies the species and measures how sharp they are, and shows the best photo of each species.

![The website's opening, with the first species below it](docs/species.jpg)

(The photos are in the public domain, from [iNaturalist](https://www.inaturalist.org/).)

You can [download it](../README.md#gui) for a Mac, Windows or Linux, or run this in a clone of the repository:

```bash
cargo run --release --manifest-path beaker-gui/Cargo.toml
```

Once it runs, open folders or photos, or drop them on it. Subdirectories are included. If you built it yourself, the first start downloads the models. You can look at the results while beaker is still working, and stop it at any time. The results are cached, so a folder opens immediately the next time.

The GUI also runs in browsers, on phones as well as on computers. [Open it](https://ericphanson.github.io/beaker/), or [run it on your own computer](../README.md#gui). It opens with example photos there, and your own photos stay on your device. Beaker downloads its models as soon as you add photos, and the first one before that if your browser says that the connection is good. On mobile data, or if your browser saves data, it asks first. Browsers download the files that you save, and phones can also share them.

![A phone: the opening, the head of a bird, and a series](docs/phone.jpg)

![A computer: a photo with what beaker found in it](docs/photo.jpg)

There are four tabs:

- **Species** shows the best photo of each species, sorted by family, name, date or number of photos. Click on a species to open its best photo, with all others of the species beside it.
- **Photos** shows all photos. A slider goes from the whole photos to the birds and to their heads, for all of them at once. Open a photo to see what beaker found in it, to zoom to the eye, and to correct the name. A button on the photo shows or hides what beaker found: boxes around birds and heads, arrows for the direction in which they point, and the outlines of the birds. Each of the three can be switched on and off. A note beside the photo says what is typical of the species.
- **Series** groups shots that were taken in quick succession, and shows which ones `beaker cull` would keep. The eye of the bird stays in the same place on the screen as you go from shot to shot, or compare each shot with the best one. "Rules" sets whether beaker keeps the best shot of a series or all that are sharp enough, and whether each pose of the bird is a series of its own.
- **Collages** opens with a collage of your birds, one of each species, or of the photos you have selected. Choose one of 20 designs, a print such as a blueprint or an engraving, a color, a picture or your own photo as the background, and the format, and shuffle until you like it. The birds look where they did in the photo, or to the middle, outward, one way, or at a circle that you can drag. Drag a bird to move it, or touch it to turn it with its handle, flip it, enlarge it or take it out. On a touch screen, two fingers also turn, enlarge and move it. "Flower" and "Kaleidoscope" repeat a small piece of a photo: drag it around on the photo under "Adjust", and see what becomes of it. Save the picture, or copy a command that makes a similar collage.

  ![A computer and a phone: a collage of 20 birds, the same one printed with dots, and a bird that was touched](docs/collage.jpg)

You can search for species and families, including scientific names, and for names of folders and files. "Find" filters by how certain the identification is, how sharp the head is, what the bird is doing, the direction in which it looks, the date, and your ratings.

| Key | Action |
|---|---|
| Arrows, Enter, Esc | Move between pictures, open one, go back |
| Space | Select a picture. If a single photo is open, switch between the whole photo and the eye |
| +, - | Go closer to the bird, its head and its eye, or back |
| Z | Hold it over a photo to see its pixels |
| / | Search |
| F | Show or hide the filters |
| [ ] | Previous and next species |
| K, X, U | Keep, reject, or leave the choice to beaker |
| 1 to 5 | Set a star rating |
| B | Show or hide what beaker found: boxes, outlines, and the direction in which birds point |
| Left, right, up, down | In a series, go to the next shot or to the next series |
| T, O, Enter | In a series, compare two shots, keep only this shot, go on |
| S, Backspace | In a collage, shuffle, or take out the bird you have touched |
| Ctrl+1 to Ctrl+4 | Switch tabs |
| Ctrl+Z, Ctrl+Shift+Z | Undo, redo |
| Ctrl+S | Save your ratings |
| Ctrl+O, Ctrl+Q | Open a folder, quit |

On a Mac, use Cmd instead of Ctrl.

## Ratings

Keeping a photo gives it 5 stars, and rejecting it gives it 1 star. Beaker remembers your ratings automatically. To use them in other programs, save them to XMP sidecar files with "Save…". You can also save the suggestions of beaker for all photos in "Series", or copy the photos to keep to another folder, just like `beaker cull --xmp` and `beaker cull -o` do. Beaker reads your ratings back from the sidecar files, and `beaker cull --xmp` does not change them. It never modifies the photos themselves.

Beaker suggests keeping the best shot of a series, even if it is blurry. To keep every shot that is sharp enough instead, choose "All sharp enough" in "Rules", or drag the line up at the bars below a series: beaker then keeps the shots above it, and no others. The line is at the same height in all series, and distant birds show less detail. This is the same as `--keep all --min-detail 11.5` in [`beaker cull`](../README.md#culling), with the limit that you have set.

To keep the best shot of each pose instead of only one per series, switch on "Split series by pose" in "Rules". Poses with a single shot then leave "Series", because there is nothing to choose, but they are still kept. This is the option `--by-pose`.

## Opening results from the command line

The GUI can open the JSON Lines output of `beaker detect --json` and the other commands. It reuses the detections and names in it, so it doesn't need the models:

```bash
beaker identify --json photos/ > birds.jsonl
beaker-gui birds.jsonl
```

## Requirements

The GUI needs OpenGL. On Linux, the file dialogs need a desktop portal or `zenity`, and dropping files does not work on Wayland.

## Development

See [docs/development/gui.md](../docs/development/gui.md) for how the GUI is built. Run `just gui-ci` to check the format and run clippy, the build and the tests. Two tests need the bird detector, but none of them needs a screen.
