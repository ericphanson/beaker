# How the GUI is built

`beaker-gui/` is a single program that runs natively and in browsers. It uses [egui](https://github.com/emilk/egui), an immediate-mode GUI library: the code that draws the screen runs from top to bottom for every frame, and there are no widget objects to keep in sync with the data. This only works if drawing is fast, so everything slow runs in the background.

## Modules

All paths are relative to `beaker-gui/src/`.

| File | Contents |
|---|---|
| `app.rs` | `App`, which owns all state. It receives results from the background, draws the frame around the views, and applies their actions |
| `collection.rs`, `collection/` | The photos and everything beaker has found out about them, plus ratings, corrected names, series, selection, undo, filtering and sorting. Plain data without egui, threads or files |
| `work.rs`, `work/native.rs`, `work/web.rs` | Everything slow: finding and analyzing photos, making thumbnails, file dialogs, saving. The same functions exist for threads and for browsers |
| `kept.rs` | The cache of records and thumbnails, and the log of ratings and names |
| `tiles.rs` | Thumbnails of photos and crops as textures, using at most 200 MB |
| `full.rs` | Photos at full resolution, for pages that show a single photo. It holds at most 200 megapixels |
| `nav.rs` | The current location: one of the four places, and a path inside it |
| `status.rs` | Progress, failed photos, and what was saved |
| `settings.rs`, `recent.rs` | Settings and recently opened folders |
| `style.rs` | Fonts, colors and sizes |
| `widgets.rs`, `widgets/` | Everything that more than one view draws |
| `picture.rs` | The large photo, fit to the screen or at 100%, with bounding boxes |
| `view.rs`, `view/` | One module per view |

## How data flows

```
work ──News──▶ App ──Collection, Shown──▶ view ──Action──▶ App::apply ──▶ Collection, work
```

Each frame, `App::show` does the following:

1. `events` handles global shortcuts, dropped files and dialogs.
2. `hear` applies results from the background. It skips frames with a click or a key press, because the user reacted to what was on the screen before the results came in.
3. `update` applies the filters and the sorting again if the query or the collection has changed.
4. `draw` draws the frame and the current view, and collects the actions of the view.
5. `apply` carries out the actions. This is the only place where views change anything.

A view implements the trait `View`:

| Method | Draws or returns |
|---|---|
| `sentence` | The left part of the first line: the path, a summary such as "209 species in 3,000 photos", and the active filters |
| `sorting` | The right part of the first line. The layout goes from right to left |
| `body` | The main area |
| `bottom` | The bar at the bottom. The default has the choice between the selection and all items, and the "Export" menu |
| `all` | The items that the buttons in the bar act on if nothing is selected |

Every method gets a `Cx`, which has everything a view can read:

- **`collection`** has all photos. A photo is an index into `collection.photos`, and an `Item` is a photo together with the index of a bird in it. `collection.name(item)` returns the name to display, which may be a correction by the user. `stars`, `decision`, `keeps`, `place`, `series` and `fate` return how the user and beaker rate a photo.
- **`shown`** has what is left after filtering, already sorted. `photos` and `kinds` are lists, `photo_groups` and `kind_groups` divide them for the headings and the index, and `facets` has the number of photos that each filter option would leave.
- **`query`, `nav`, `settings`, `status`, `neighbors`** are the current filters and sorting, the location, the settings, the progress, and the previous and next species.
- **`cx.paint(ui, rect, photo, part)`** draws a photo, or a crop of it, into `rect`. If the thumbnail isn't ready, it draws the best one available and requests the right one. The view is redrawn when it arrives.
- **`cx.full`** loads photos at full resolution. Call `cx.full.want(photos)` in every frame with the photos you need, most urgent first. `cx.full.get(photo)` returns a photo once it is loaded.

To change something, a view calls `cx.act(Action::...)`. Its own struct only holds state that nothing else needs, such as the scroll position. `App::close` resets the views when the user opens other photos.

## Adding a view

1. Create `view/<name>.rs` with a struct that implements `Default` and `View`.
2. Add it to `Views` in `app.rs`, and to the `match` in `draw` that picks the view for the current location.
3. If users get there from another view, add a variant to `Step` in `nav.rs`. `Nav::within` determines which photos a page is about.
4. If it does something new, add an `Action` and handle it in `App::apply`. Changes to ratings and names are an `Edit`: `Collection::edit` makes them undoable, and `write_down` saves them.
5. If it needs something slow, add a function with the same signature to `work/native.rs` and `work/web.rs`, and a variant to `News` for the result. If browsers can't do it, hide the button there or explain why it doesn't work.
6. Add it to the test `every_view_fits_every_size` in `app/tests.rs`, and test its behavior through labels and keys.

## Widgets

Use the widgets in `widgets.rs` instead of styling egui's own, so that everything looks and behaves consistently. They all have accessible names, work with the keyboard and show the focus.

| Widget | Purpose |
|---|---|
| `Button` | A button. `key` shows its shortcut; see also `look`, `on`, `enabled`, `tall` and `fill` |
| `menu`, `menu_item`, `menu_line` | A button that opens a list |
| `Segmented` | A choice between a few options |
| `crumb`, `said`, `note`, `word` | The parts of the first line: a step of the path, a sentence, secondary text, and an active filter that is removed by clicking it |
| `check`, `slider`, `link`, `heading`, `key` | A checkbox, a slider, a link, a heading, and a key cap |
| `grid::columns`, `grid::justified` | Compute the layout of a grid with equal tiles, or of rows of photos that keep their aspect ratio |
| `Grid` | `show` handles scrolling, the keyboard cursor and selection, only draws the visible tiles, and returns what the user did as a `Did`. `index` draws the list on the right, which is also the scroll bar |
| `flag`, `kept_frame`, `rejected_cross`, `proposed_frame` | Marks on tiles |
| `histogram`, `dial`, `calendar` | Filters for sharpness, direction and date |
| `elided`, `lines`, `line`, `painted_title` | Text and lines that are painted directly |

Some conventions:

- Blue is reserved for the user's own choices: selection, kept photos, and the limits of filters. Red is only for errors and rejected photos.
- Use `pressed(ui, key)` for single-letter shortcuts. It returns `false` while the user is typing or a menu is open.
- The arrow keys belong to the view and don't move the keyboard focus. Tab does.
- The texts follow the [writing style](writing.md). Buttons say what they do.

## Phones and browsers

`widgets::is_narrow` is true if the screen is less than 700 points wide. The tabs then move to the bottom, the filters and the progress panel cover the whole width, buttons don't show their shortcuts, and the bottom bar scrolls sideways.

Threads, `std::fs`, `rfd`, `dirs` and `Instant` compile for browsers but fail at runtime, so only use them in `work/native.rs` and `kept.rs`. Use `ui.input(|input| input.time)` to measure time while drawing. The model runs in a web worker, but decoding and thumbnails still run on the main thread; [web.md](web.md) describes what works and how fast it is. Names, saving, dropped files and the cache are not available in browsers yet.

## Files

| Location | Contents |
|---|---|
| Cache directory | `records/` has a JSON Lines file per directory of photos, with the record of each photo and the models and settings that produced it. `photos/` has thumbnails. The cache is limited to 2 GB, and there is a button in the settings to delete it |
| Data directory | `decisions.jsonl` is a log of all ratings and corrected names. Each change is appended immediately, and the last entry for a photo wins |
| Config directory | `settings.json` and `recent.json` |
| Next to the photos | `.xmp` files with star ratings, only when the user saves them |

Cached records are looked up by the path, size and modification time of the photo, so a photo is analyzed again after it has changed. If the user changes a setting, only the affected part of the record is recomputed. If a new version of beaker computes something differently with the same model, increase the number at the start of the strings in `made_by` in `work/native.rs`, because the cached results would be reused otherwise.

## Development

```bash
just gui-ci      # format, clippy, build and tests
just web-check   # clippy for browsers
```

`app/tests.rs` drives the whole GUI without a screen, using [egui_kittest](https://docs.rs/egui_kittest). `opened` and `analyzed` start it with a few photos and made-up detections, and `photos_with_lines` creates files that can be opened without a model. The tests find buttons by their accessible names, so a button without one can't be tested. Two tests need the bird detector.

`just web-check` only finds code that doesn't compile. To see whether the GUI works in Chromium, Firefox and WebKit, install the tools with `evaluation/web/setup.sh`, build it with `evaluation/web/build.sh`, and run `evaluation/web/window.mjs`. It opens a folder of photos at desktop and phone size, and saves screenshots and errors.

To print how long it takes to filter and draw 3,000 photos, run:

```bash
cargo test --release -- --nocapture thousands
```
