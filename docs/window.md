# How the GUI is built

`beaker-gui/` is one program for computers and for browsers, drawn with [egui](https://github.com/emilk/egui). egui
has no widgets that stay: every frame, code runs from top to bottom and draws what is there now. So nothing slow may
happen while a frame is drawn, and nothing has to be told that something changed.

## The parts

| File | What it does |
|---|---|
| `app.rs` | `App` holds everything that is open. It listens to the background work, draws the frame around the views, and applies their actions |
| `collection.rs`, `collection/` | What is known about the photos: birds, names, ratings, series, selection, undo. Works out what a filter leaves. Plain data: no egui, no threads, no files |
| `work.rs`, `work/native.rs`, `work/web.rs` | Everything slow: finding and analyzing photos, making pictures for tiles, dialogs, saving. The same functions on threads and in a browser |
| `kept.rs` | The files that beaker keeps: records and small copies of photos in the cache folder, and the ratings in the data folder |
| `tiles.rs` | Pictures of photos and of parts of them, as textures, at most 200 MB |
| `full.rs` | Photos with all their pixels, for the pages that show one photo; at most 200 megapixels |
| `nav.rs` | Where one is: one of four places, and a path in it |
| `status.rs` | How far the work is, what failed, and what was saved |
| `settings.rs`, `recent.rs` | The settings, and what was opened before |
| `style.rs` | Fonts, colors and sizes |
| `widgets.rs`, `widgets/` | Everything that more than one view draws |
| `picture.rs` | The large photo: whole or at 100%, with boxes |
| `view.rs`, `view/` | One module for each view |

## How a view gets data and changes something

```
work ──News──▶ App ──Collection, Shown──▶ view ──Action──▶ App::apply ──▶ Collection, work
```

In each frame, `App::show`

1. handles keys that work everywhere, dropped files and dialogs (`events`);
2. takes the news from the background (`hear`), but not in a frame in which somebody clicks or types, because the click
   is about what was on the screen;
3. asks the collection what the query leaves, if the query or the collection has changed (`update`);
4. draws the frame and the view (`draw`), and collects the view's actions;
5. applies the actions (`apply`), which is the only place where they change anything.

A view implements `View`:

| | |
|---|---|
| `sentence` | the left part of the first line: the path, what is shown in words, and the filters |
| `sorting` | the right part of the first line, drawn from right to left |
| `body` | the rest |
| `bottom` | the band at the bottom. By default it has the choice between the selection and everything, and "Export" |
| `all` | what the buttons act on if nothing is selected |

It gets a `Cx`, from which it reads

- `collection`: all photos. A photo is an index into `collection.photos`, and a bird is an `Item`, which is a photo and
  the number of the bird in it. `collection.name(item)` is the name that counts, which can be the owner's correction;
  `stars`, `decision`, `keeps`, `place`, `series` and `fate` say what the owner and beaker think of a photo.
- `shown`: what the query leaves, sorted. `photos` and `kinds` are lists, `photo_groups` and `kind_groups` divide them
  for headings and the index, and `facets` counts what each choice of a filter would leave.
- `query`, `nav`, `settings`, `status`, `neighbors`.
- `cx.paint(ui, rect, photo, part)` paints a photo, or a part of it in pixels of the photo, in exactly the pixels of
  `rect`. If the picture is not ready, it paints what there is and asks for the rest; the next frame comes by itself.
- `cx.full.want(photos)` in every frame says which photos are needed with all their pixels, most urgent first, and
  `cx.full.get(photo)` returns one when it is there.

It never changes any of this. It calls `cx.act(Action::…)`. In its own struct it keeps only what concerns its looks:
where a grid is scrolled to, whether boxes are shown. `App::close` resets the views when something else is opened.

## Adding a view, step by step

1. Write `view/name.rs` with a struct that implements `Default` and `View`.
2. Add it to `Views` in `app.rs`, and to the `match` in `draw` that chooses the view for a place and a path.
3. If one gets there from another view, add a `Step` in `nav.rs`. `Nav::within` says which photos such a page is about.
4. If it does something new, add an `Action` and carry it out in `App::apply`. An action that changes ratings or names
   is an `Edit`: `Collection::edit` makes it undoable, and `write_down` keeps it.
5. If it needs something slow, add a function to `work/native.rs` and `work/web.rs` with the same signature, and a
   `News` for the result. If a browser cannot do it, the button must not be there, or say why.
6. Add it to `every_view_fits_every_size` in `app/tests.rs`, and test what it does through its labels and keys.

## Widgets

Views use the widgets of `widgets.rs` and do not style egui's own, so that the same thing looks and behaves the same
everywhere. Each has a name for screen readers, works with the keyboard, and shows where the focus is.

| | |
|---|---|
| `Button` | with `key` it shows its shortcut; `look`, `on`, `enabled`, `tall`, `fill` |
| `menu`, `menu_item`, `menu_line` | a button that opens a list |
| `Segmented` | one of a few choices |
| `said`, `note`, `crumb`, `word` | the parts of the first line: a sentence, quiet text, a step of the path, and a filter that a click removes |
| `check`, `slider`, `link`, `heading`, `key` | |
| `grid::{columns, justified}`, `Grid` | tiles of one size, or rows of photos with their own shapes. `Grid::show` scrolls, moves the cursor, selects with the mouse, Shift and Space, draws only what is in view, and returns a `Did`. `Grid::index` is the list at the right edge, which is also the scroll bar |
| `flag`, `kept_frame`, `rejected_cross`, `proposed_frame` | the marks on tiles |
| `histogram`, `dial`, `calendar` | the filters for sharpness, direction and date |
| `elided`, `lines`, `line`, `painted_title` | painted text and lines |

Blue is only for what the owner decided: selection, kept photos, limits of filters. Red is only for failures and
rejected photos. `pressed(ui, key)` is for shortcuts of one letter; it is false while somebody types or a menu is open.
Arrow keys belong to the view and do not move the focus from button to button; Tab does.

The first line has text that is written like a sentence. Buttons say what they do.

## Narrow screens

`widgets::is_narrow` is true below 700 points, the width of a phone. Then the places are at the bottom, the filters
and the panel take the whole width, shortcuts are not printed on buttons, and the bottom band can be pushed to the side.

## What is kept, and where

| | |
|---|---|
| cache folder | `records/`: one file of JSON lines for each folder of photos, with the record of each photo and the models and settings that it was made with. `photos/`: small JPEGs for tiles. Together at most 2 GB, and the settings have a button that deletes them |
| data folder | `decisions.jsonl`: ratings and corrected names, one line for each change, added at once. The last line of a photo counts |
| config folder | `settings.json` and `recent.json` |
| beside the photos | `.xmp` files with the stars, only when somebody saves them |

A record is found again by the path, the size and the date of the photo, so a photo that has changed is analyzed again.
If only one part was made with other settings, only that part is computed again. The number in front of
`work::native::made_by` has to change when beaker computes something else from the same model.

In a browser there are no such folders, and nothing is kept yet.

## Tests

```bash
just gui-ci
```

It checks the format and runs clippy, the build and the tests. `app/tests.rs` drives the whole GUI without a screen, with
[egui_kittest](https://docs.rs/egui_kittest): `opened` and `analyzed` start it with a few photos whose birds are made up,
and `photos_with_lines` makes files that can be opened without a model. A test finds buttons by the names that screen
readers get, so a widget without a name cannot be tested and is a mistake. Two tests need the model that finds birds.

`collection/tests.rs` and `app/tests.rs` print how long 3,000 photos take to filter and to draw:

```bash
cargo test --release -- --nocapture thousands
```

The GUI also has to compile for browsers:

```bash
cargo check --target wasm32-unknown-unknown
```
