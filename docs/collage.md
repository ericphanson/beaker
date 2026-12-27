# Collages

The crate `beaker-collage` arranges and draws birds. It has no models and opens no files, so it also runs in a browser. `beaker::collage` re-exports it and adds `cut_out`, which makes its birds from photos. The documentation of the crate (`cargo doc -p beaker-collage --open`) explains the units and how to write a layout.

## Where things are

| Module | Task |
|---|---|
| `bird`, `place`, `geometry`, `distance` | A bird with its outline as a distance field, where it is on the canvas, and the gap between two birds |
| `aim` | Mirroring and turning a bird so that it looks somewhere |
| `seats` | Who goes where (Hungarian algorithm), with birds of the same color apart |
| `packing` | Growing birds on a grid of cells until there is no more room: on the canvas, in a shape, or on a tile without edges |
| `layouts` | One module for each layout. `spread` finds the first places in a shape, and `crowd` knows what is hidden behind others |
| `setting`, `text` | What is drawn besides the birds (paper, wires, mat, captions), and the outlines of letters |
| `draw`, `ground` | Stickers with borders and shadows, and background colors |
| `motion` | Birds that follow the pointer and glide to a new arrangement |

`arrange` leaves out bad birds, calls the layout, brings covered faces to the front, and shrinks the canvas until no bird is enlarged.

## In a window

- Draw `Setting::draw_below` once, then the birds as textures at the poses from `Motion::step`, then `Setting::draw_above`. Call `Motion::go` for a new arrangement.
- A bird can have several places in `Repeat`, and in `Shape::Text` if there are few birds.
- `Layout::Flock` has four control points that a person can drag, `Layout::Stare` and `Shape::Bird` the index of a bird, and `Shape::Text` any text.
- `arrange` can take a second or more with 100 birds, so call it in a thread or a worker. It reports its progress and can be stopped.

## How to judge a change

`cargo run --release -p beaker-collage --example collage -- out.jpg LAYOUT 16` draws made-up birds. With your own cutouts it needs a directory with `birds.json`, which the example describes. Look at 1, 2, 3, 16, 40 and 100 birds, some of them in flight, seen from behind, cut off, or with a torn outline. `--example speed` measures all layouts.

## Open

- The limits for blurred, small and torn birds were set by eye on about 160 birds from iNaturalist and have not been measured on photos that nobody used to choose them.
- The classifier does not say in which order species are in a field guide, so `Plate` sorts by size unless `About::order` is set.
- The caption font has Latin letters only. A name in another script is left out, and the scientific name is shown instead.
- In `Wires`, birds in flight and swimming ones sit on the wire as well.
