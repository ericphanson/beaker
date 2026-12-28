# Collages

The crate `beaker-collage` arranges and draws birds. It has no models and opens no files, so it also runs in a browser. `beaker::collage` re-exports it and adds `cut_out`, which makes its birds from photos. The documentation of the crate (`cargo doc -p beaker-collage --open`) explains the units and how to write a layout.

| Module | Task |
|---|---|
| `bird`, `place`, `geometry`, `distance` | A bird with its outline as a distance field, where it is on the canvas, and the gap between two birds |
| `aim`, `seats` | Mirroring and turning a bird so that it looks somewhere, and who goes where (Hungarian algorithm), with birds of the same color apart |
| `packing` | Growing birds on a grid of cells until there is no more room: on the canvas, in a shape, or on a tile without edges |
| `layouts` | One module for each layout. `spread` finds the first places in a shape, and `crowd` knows what is hidden behind others |
| `draw`, `setting`, `text`, `ground` | Stickers with borders and shadows, what else is drawn (paper, wires, mat, captions), the outlines of letters, and background colors |
| `pattern` | Patterns that repeat a few birds. One module for each: `rosette`, `kaleidoscope` (flower and tiles), `fit` (also Escher), `mosaic`, `border` |
| `print` | Prints of a finished picture: `scene` (its input), `color` and `press` (choosing and mixing inks), and one module for each technique |
| `motion` | Birds that follow the pointer and glide to a new arrangement |

`Design` is a layout or a pattern, and `Design::of` is the default for a number of birds. `arrange` leaves out bad birds, calls the layout, brings covered faces to the front, and shrinks the canvas until no bird is enlarged. `Style::covered` estimates how large the birds of a layout will be, so that birds with few pixels are left out or get smaller beforehand. If a new layout often shrinks the canvas, check that number first.

## Patterns and prints

- Flowers and tiles need the photo, not the cutout. `beaker::collage::from_photo` crops the photo around the head and scores the result, so that the caller can keep the best of many photos. `Pattern::picture` draws them on a plain color instead.
- A print starts from a `Scene`. `Scene::of` draws an arrangement for it, with a narrow gap where birds overlap. The inks and the paper are chosen from the colors of the birds and of what was around them in the photo (`About::surroundings`, which `cut_out` fills in). `Lines` and `Spiral` can also be saved as SVG.

## In a GUI

- Clones of a `Bird` share its picture, so they are cheap. Keep all birds in one list, send clones of the selected ones to `arrange` in a thread, and then replace each `Place::bird` by the position in your list, because `Motion` recognizes birds by it. Do the same with `left_out` and `flawed`.
- Draw `Setting::draw_below` once, then the birds as textures at the poses from `Motion::step`, then `Setting::draw_above`. Call `Motion::go` for a new arrangement. `Arrangement::scaled` converts an arrangement from the size on the screen to that of the exported picture, and enlarges birds for a print.
- A bird can have several places in `Repeat`, and in `Shape::Text` if there are few birds. `Layout::Flock` has four control points that a person can drag, `Layout::Stare` and `Shape::Bird` the index of a bird, or `None` for a suitable one, and `Shape::Text` any text. `text::missing` returns the letters that it cannot show.
- `arrange`, `Fit::search` and `print` can take a second or more, so call them in a thread or a worker. They report their progress and can be stopped.

## How to judge a change

`cargo run --release -p beaker-collage --example collage -- out.jpg LAYOUT 16` draws made-up birds. Instead of the layout, it also takes the name of a pattern. With your own cutouts it needs a directory with `birds.json`, which the example describes. Look at 1, 2, 3, 16, 40 and 100 birds, some of them in flight, seen from behind, cut off, or with a torn outline. `--example speed` measures all layouts.

## Open

- The limits for blurred, small and torn birds were set by eye on about 160 birds. On 120 other photos from iNaturalist (133 cutouts), they looked right, but nobody has labeled them. What remains are cutouts with a piece of a branch or a leaf, and birds behind a wire.
- The classifier does not say in which order species are in a field guide, so `Plate` sorts by size unless `About::order` is set.
- With 300 birds on four slow cores, `Group` needs 5.5 seconds and `Pairs` 10.
- Inks are chosen for all birds together. In a collage of many species, three or four inks cannot show every color. The inks and papers were judged by eye on 20 birds that were not used to choose the rules, not measured.
- The fonts have Latin, Greek and Cyrillic letters only. For a name in another script, the caption shows the scientific name. In `Wires`, birds in flight and swimming ones sit on the wire as well.
