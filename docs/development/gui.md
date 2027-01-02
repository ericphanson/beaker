# How the GUI is built

The code in `beaker-gui/` runs natively and in browsers. It uses [egui](https://github.com/emilk/egui), an immediate-mode GUI library: the code that draws the screen runs from top to bottom for every frame, and there are no widget objects to keep in sync with the data. This only works if drawing is fast, so everything slow runs in the background.

## Modules

All paths are relative to `beaker-gui/src/`.

| File | Contents |
|---|---|
| `app.rs` | `App`, which owns all state. It receives results from the background, draws the frame, the view and the open sheet, and applies their actions |
| `frame.rs` | Where everything goes on a phone, on a phone on its side, and on a computer: the places, the buttons, the first line, the drawer and the messages |
| `sheets.rs`, `sheets/` | What comes from below on a phone, and is a dialog on a computer: settings, search, saving, progress, models, licenses |
| `collection.rs`, `collection/` | The photos and everything beaker has found out about them, plus ratings, corrected names, series, selection, undo, filtering and sorting. Plain data without egui, threads or files |
| `work.rs`, `work/cuts.rs`, `work/native.rs`, `work/web.rs`, `work/web/worker.rs` | Everything slow: finding and analyzing photos, making thumbnails, file dialogs, saving. The same functions exist for threads and for browsers, where a web worker does the work |
| `save.rs`, `zip.rs` | What can be saved, under which names, and as which command, see [Saving](#saving) |
| `kept.rs` | The cache of records and thumbnails, and the log of ratings and names |
| `tiles.rs` | Thumbnails of photos and crops as textures, using at most 200 MB |
| `full.rs` | Photos at full resolution, for pages that show a single photo. It holds at most 200 megapixels |
| `nav.rs` | The current location, its address, and the history of the browser |
| `examples.rs` | The photos that the website opens with, and their results |
| `status.rs` | Progress, failed photos, and what was saved |
| `wait.rs` | `Missing`, the list of everything that the open page still needs, and the progress bar above the tabs |
| `settings.rs`, `recent.rs` | Settings and recently opened folders |
| `style.rs` | Fonts, colors and sizes. Colors are functions, because there is a light and a dark set |
| `flock.rs`, `view/welcome.rs` | The opening of the website: birds that look at the button, and at the finger or pointer when it moves. `examples/flock.json` says where they are; run the ignored test `arrange_the_flock` with `BEAKER_WRITE_EXAMPLES=1` to arrange them again |
| `flight.rs` | The picture that grows from its tile into its place on the next page, and shrinks back. Views do nothing for it |
| `widgets.rs`, `widgets/` | Everything that more than one view draws |
| `stir.rs` | The small answer of a bird, a decoration or a tile to a tap |
| `picture.rs`, `parts.rs` | The large photo, from all of it to the eye at 100%, with zoom and pan, and what beaker found drawn on it, with a label for the mark that somebody asks about |
| `outline.rs` | The outlines of the birds in the open photo, traced from their cutouts |
| `collage.rs`, `collage/`, `view/collages.rs`, `view/collages/` | The collage maker, see [collage.md](collage.md#the-collage-maker-of-beakers-gui) |
| `view/animation.rs`, `view/scene.rs`, `view/frames.rs`, `view/background.rs`, `why.rs` | Collages that move, and scenes, see [animation.md](animation.md#collages-that-move-in-the-gui) and [scenes.md](scenes.md#in-the-gui) |
| `names.rs` | The names of all species that beaker knows |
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

A view implements the trait `View`. It only says what there is, and the frame decides where it goes:

| Method | Returns or draws |
|---|---|
| `title` | The first line, such as "209 species in 3,000 photos", and what is at its other end: a button or a number |
| `body` | The main area |
| `verbs` | What can be done, as `Verb`s. They are at the bottom, or at the side of a phone that is held sideways |
| `drawer` | More about what is shown, in tabs of at most 160 points in height: the filters of a list, the facts about a photo. A phone shows one tab at a time, and a computer has all of them beside the view, unless there are too many (`Drawer::is_one_by_one`), as for a collage. Another set of tabs can take their place for a while, such as those about a bird in a collage. On a phone, the ends of a tab that scrolls fade out |
| `all` | The items that the buttons act on if nothing is selected |
| `scrolls`, `has_filters` | Whether the content scrolls, and whether there are filters. A view that scrolls has the whole area: its content also lies behind the first line and, on a phone, behind the buttons, which both go away while one scrolls down |
| `above` | The height of a picture above the first line, such as the opening of the website. The first line stays at the top once it gets there |

A sheet implements `Sheet`, with a `title`, a `body` and up to two buttons in `foot`. There is no "Cancel": what somebody does in a sheet happens at once. `Over` in `nav.rs` lists the sheets. On a phone, a sheet stands at the bottom, so everything in it moves when its height changes. If its content depends on what is chosen, `fixed` or `is_tall` gives it a height of its own.

Every method gets a `Cx`, which has everything a view can read:

- **`collection`** has all photos. A photo is an index into `collection.photos`, and an `Item` is a photo together with the index of a bird in it. `collection.name(item)` returns the name to display, which may be a correction by the user. `stars`, `decision`, `keeps`, `place`, `series` and `fate` return how the user and beaker rate a photo.
- **`shown`** has what is left after filtering, already sorted. `photos` and `kinds` are lists, `photo_groups` and `kind_groups` divide them for the headings and the index, and `facets` has the number of photos that each filter option would leave.
- **`query`, `nav`, `settings`, `status`** are the current filters and sorting, the location, the settings and the progress. **`frame`** is `Hand`, `Side` or `Desk`. Use it to choose sizes, not to leave something out.
- **`cx.paint(ui, rect, photo, part)`** draws a photo, or a crop of it, into `rect`. If the thumbnail isn't ready, it draws the best one available and requests the right one. The view is redrawn when it arrives. A view that draws a photo in another way calls `cx.note`, so that a picture can grow into it.
- **`cx.room` and `cx.foot`** are the parts of a scrolling view that lie behind the first line and the buttons. `Grid` leaves them free. A view that scrolls without `Grid` has to do that itself, and sets `cx.scrolled`. Messages stay above `cx.foot`, so a view that does not scroll can use it to keep them away from its buttons.
- **`cx.full`** loads photos at full resolution. Call `cx.full.want(photos)` in every frame with the photos you need, most urgent first. `cx.full.get(photo)` returns a photo once it is loaded.

To change something, a view calls `cx.act(Action::...)`. Its own struct only holds state that nothing else needs, such as the scroll position. What belongs to one page and not to the next has `cx.visit` in its name, as the scroll position of the drawer does. The next photo is on the same page. `App::close` resets the views when the user opens other photos.

## Locations and the back button

Every location has an address, such as `#species/f-Corvidae/s-12.0!settings`: a place, a path of `Step`s, and an open sheet or the filters. `Nav` pushes an entry for everything that covers what was there before, so the back button, the back gesture of a phone and Esc close the last thing that was opened. In a browser, `history.back()` takes effect later. Therefore an action must not go back and then to another location; `Nav::visit` replaces the entry of the sheet instead. A family has no page anymore once its last bird has another name: `Nav::follow` goes on to the page before it. Whoever changes an option stays on the same page, and the collage stays too, unless beaker looks for the birds in another way.

The Games tab (`#games`) and The Great Tree (`#games/tree`) both work with an empty collection. The game fills the screen, so `Nav` tracks it as `Over::Tree` and leaves the paths in the other tabs alone. If you start the game from Games or open a direct link, the game's Back button takes you to Games. If you use the shortcut on the start page, Back returns you there. `Nav::follow` replaces the old addresses `#collages!tree` and `#games!tree` in the current history entry so Back still works after a reload.

There is no page between a grid and a photo: a touch on a tile of Species or Photos opens the photo. The arrow keys, a sliding finger and the buttons go to the photos beside it, and "Back" leads to the grid again, however many photos somebody has seen in the meantime. With the first rating or name that somebody gives there, the list stops changing until they leave the page. Otherwise, a photo that is rated under the filter "Undecided" would no longer be in it, and nothing would lead to the next one.

| Step | Address | The photos beside it |
|---|---|---|
| `Photo` | `p-12.0` | All photos that pass the filters |
| `OfKind`, from the list of species | `s-12.0` | Those of the same species. If the species is not certain, those of the series |
| `Series` | `b-12.13` | The shots of the series |

The photos of a species are in the same order as under Photos, and end with its last photo. The best one is open first, and all of them are in a row below it if there is enough room. The note "Name" has the scientific name and links to the family. `[` and `]` go to the species before and after. Until beaker 0.7, each species had a page of its own, and addresses such as `#species/s-Pica_pica` now lead to its best photo.

## Adding a view

1. Create `view/<name>.rs` with a struct that implements `Default` and `View`.
2. Add it to `Views` in `app.rs`, and to the `match` in `draw` that picks the view for the current location. A sheet goes into `Sheets` and `Over` instead.
3. If users get there from another view, add a variant to `Step` in `nav.rs`. `Nav::within` determines which photos a page is about.
4. If it does something new, add an `Action` and handle it in `App::apply`. Changes to ratings and names are an `Edit`: `Collection::edit` makes them undoable, and `write_down` saves them.
5. If it needs something slow, add a function with the same signature to `work/native.rs` and `work/web.rs`, and a variant to `News` for the result. If browsers can't do it, hide the button there or explain why it doesn't work.
6. Add it to the test `every_view_fits_every_size` in `app/tests.rs`, and test its behavior through labels and keys.

## A single photo and a series

Both pages show photos with `Picture` in `picture.rs`. It has four steps, `Near::{Photo, Bird, Head, Eye}`, and what the user adds with two fingers or the wheel is on top of a step. Each step has a fixed place on the screen, which `Collection::sight` provides, so the exact pixels of a step can be made in the background: `picture::prepare` requests them for the photos that may come next, and `Tiles::exact` returns them. Only if the user has moved the photo by hand does it use `cx.full`.

- **Series:** `Collection::sight_in_series` follows the bird by which the best shot is judged, and shows it at the same scale in every shot. The eye is always at the same point, so that only what differs changes. If two shots are compared, the best one is always on the left (on a phone above), and the shot in front is always on the right, also if it is the best one. `widgets/film.rs` draws the shots with their detail.
- **Poses:** with "Split series by pose" in the rules (`Rules::by_pose`), each pose is a series of its own, as in `beaker cull --by-pose`, and not a group within the film. A series is always a set of shots of which you need one, so the rank, "2 of 5 kept", the comparison with the best shot, and "Next" mean the same with and without the option. The poses of a series follow each other in the list. The shots of a pose need not be neighbors: if the bird looks away and back, the shots before and after are in the same film.
- **Decisions about a series** are the user's stars, as everywhere else. `App::passed` additionally remembers, until the photos are closed, which series the user has left with "Next".
- **`parts::draw`** marks what beaker found on any picture, given the place of the whole photo: boxes for the bird, its head and its beak, rings for the eyes, and arrows for where head and body point. A tab of the photo page is a note about some of these parts; `OnePhoto::marks` returns them while the tab is open. One button on the photo shows them on every photo, also in the grid and in series (`view::is_marked`). Until it is used, only a single photo on a computer has them.
- **Layers** (`settings::Layer`) are the four kinds of marks: boxes, outlines, bones, and the arrows for where a bird is facing. On the page of a photo, each has a switch while the marks are shown. In the grid and in series, there are no outlines and no bones, because both need the cutout model.
  - **Outlines** are off until somebody switches them on. `Outlines::missing` then lists the birds of the photo whose outlines or bones are missing, the chosen bird first, and `Traced::of` traces their cutouts at 480 pixels from side to side. The collage has such a list, too. In each frame, the open page tells `App` which birds it still needs, and `App::cut` sends the whole list to `work::Cutting`, unless it is on its way already. The birds of the open page come first. Each bird gets its own answer, also if it can't be cut out, and stays in the list until nothing is missing.
  - **What comes first** is decided in `work/cuts.rs`, for threads and for browsers. Everything that needs no model is done before anything waits for one: stored cutouts and joints, and round pieces for a collage. Then the birds are cut out. A bird that only lacks its joints comes last, and the page shows its outline until then, so a slow or failed download of that model never holds up an outline or a collage. Birds that the open page doesn't show (`Cut::is_rest`) come after all steps for those that it shows. In a browser, a new request for something stored is answered while a model is still being downloaded, and the model looks for the joints of at most 8 birds before the next request has its turn.
  - **Bones** come from the same cutout (`bones.rs`), but also need the joints. `Cut::with_joints` asks for them, and then `work` finds the joints of the birds of the photo, 8 at a time. This needs another file of the detector (`work::files`), which the GUI downloads together with it, after the other models. If the file isn't here yet, `layers::say_why_not` shows the progress below the switches. If it fails, there is still an outline, and the message is a button for another attempt. The cause is in its tooltip and, in a browser, in the console. Joints are kept with the cutouts, and the examples come with theirs. `Rig::of` in `beaker-animation` decides which joints can be right, and a limb is only drawn if the detector has found all of its joints. `Rig` can also guess limbs from the outline. These guesses aren't shown: on the 545 birds with labels, the lower end of the neck was within 10% of the bird's length in 75%, the tip of the tail in 57%, and the foot in 53% of those that `Rig` had guessed.
  - **In a browser**, outlines and bones are made in the worker, which sends lines and finished labels. So the program of the page doesn't contain `beaker-animation`.
  - **Small birds** have no room for a box together with arrows or bones. Birds other than the chosen one only have those if their box is at least 72 points long on the screen, or if the boxes are off.
- **What is typical of the species** (`view/photo/typical.rs`) comes from `beaker::traits`, and not from the photo. So it is in a note of its own, which says that.
- **What a mark is** appears at the mark when somebody asks for it on the page of a photo (`parts::Asked`): the name of the bird, "Head", or "Looks left, 17° down". There is one label at a time. It is white with square corners like the marks, so that it doesn't look like a button.
  - **Mouse:** the smallest mark under the pointer gets the label, because the head is inside the box of the bird. In the sidebar, a line beside a note shows that it has more about this mark. The label appears after the pointer has been on the mark for 0.12 s, but not if the pointer rests and only the photo below it changes. A click does the same as without boxes: it goes closer or chooses another bird.
  - **Finger:** each touch does one thing. On a mark of the chosen bird, it shows the label. Anywhere else, or on the mark that already has its label, it goes closer. On another bird, it chooses that bird, whose name is then in the title. The box of a bird is touched at its line, because people touch the inside to go closer. All lines can be touched up to 22 points away, and the nearest one counts. A head smaller than 88 points is touched as a whole, and an eye or beak smaller than 44 points belongs to the head. The label disappears with the next touch, or when the photo moves.
  - **Screen readers** find a label at the place of every mark. The marks can't be reached with Tab, because the notes say the same in text.
- **Birds whose species is not certain** have one tile for each series under Species, and do not count as species there. Two birds of which beaker only knows the genus, or nothing at all, can be different species, so only those of a series are treated as the same (`Collection::same`).
- **Names:** `names.rs` searches the 7,306 species of the species model. Its list, `assets/species.txt`, has to be made again if a new model has other species.
- **`photos::near`** is the slider for how close the tiles are. While it is dragged, tiles are cut out of the thumbnails that are there (`Cx::paint_roughly`), and the exact ones are made when it stops.

## Widgets

Use the widgets in `widgets.rs` instead of styling egui's own, so that everything looks and behaves consistently. They all have accessible names, work with the keyboard and show the focus.

| Widget | Purpose |
|---|---|
| `Button` | A button. `key` shows its shortcut; see also `look`, `wide`, `height`, `count` and `menu` |
| `Segmented` | A choice between a few options |
| `option`, `check_box`, `search`, `link`, `heading`, `key` | A tile that switches a filter, a checkbox, a text field for searching, a link, a heading, and a key cap |
| `grid::columns`, `grid::justified` | Compute the layout of a grid with equal tiles, or of rows of photos that keep their aspect ratio |
| `Grid` | `show` handles scrolling, the keyboard cursor and selection, only draws the visible tiles, and returns what the user did as a `Did`. On a touch screen, a long touch begins a selection, sliding extends it, and two fingers change the size. `index` draws the list on the right, which is also the scroll bar |
| `view::tiles_of` | The place of a grid, and of its index if the list is long enough for one: two screens on a computer, three on a phone |
| `Icon` | The icons of the places and of "Find". They always stand with a word |
| `Fate`, `flag` | Marks on tiles. `Fate` is the same everywhere: a round sign for a kept photo, blue if the user has decided it, and a pale tile with a cross for a rejected one |
| `scroll` | Everything that scrolls and isn't a `Grid`, such as lists, sheets and drawers. Its content is where the finger is in the same frame, which it isn't in a `ScrollArea`. A finger that moves up or down scrolls it, also if it was put down on a knob, a slider or a `row` (`widgets/finger.rs`) |
| `row` | Things beside each other that don't always fit: options, dials, pictures, tabs, filters. A finger, a mouse or its wheel moves them to the side. The wheel does so only after the pointer was moved onto the row, so that nobody who scrolls a page gets stuck in it, and at the end of the row it moves the page. The row fades out where it goes on, and its gaps are chosen so that the last visible thing is clearly cut. What is chosen (`Row::item`) is in view when the row appears. On a computer, a row can go on in the next line instead |
| `Slider`, `stars` | A value on a line with a handle that says what it is, and five stars to touch. A mouse brings the handle to where it clicks. A finger only moves it from where it is, after 8 points to the side, so that a tap or the beginning of scrolling changes nothing |
| `Film` | The shots of a series. A finger that slides along it flips through them, and holding selects |
| `knob` | A round knob for a number. A mouse turns it up or to the right, and a finger only to the side, because up and down scroll. A double click returns to the usual value. `Turned` says whether it is still being turned |
| `histogram`, `dial`, `calendar` | Filters for sharpness, direction and date |
| `elided`, `lines`, `line`, `painted_title` | Text and lines that are painted directly |

Some conventions:

- Blue is reserved for the user's own choices: selection, kept photos, and the limits of filters. Red is only for errors and rejected photos.
- Use `pressed(ui, key)` for single-letter shortcuts. It returns `false` while the user is typing or a menu is open.
- `Tab`s of a drawer have a second title for computers, `Drawer::heading`, which says the result already: "The head is sharp".
- The arrow keys belong to the view and don't move the keyboard focus. Tab does.
- The texts follow the [writing style](writing.md). Buttons say what they do.

## Design

The photos are the only thing on the screen with color and weight, and everything else is quiet. After each change, look at the GUI at 390 x 844 and 1440 x 900 and ask what one sees first, what can be left out, and whether a stranger would know what to do next.

- **Grounds:** `ground()` is for browsing. It is almost white, or dark if the system is. A single photo and the shots of a series lie on `STAGES`, a neutral gray by default, in both appearances. `field()` is the only other surface, for what can be touched. No gradients, no shadows, no tinted grays, no cards.
- **Type:** serif for names of birds and titles (`NAME` 17, `TITLE` 23, `HEADLINE` 36 only in the opening), sans for the rest (`BODY` 16, `SMALL` 14, and nothing smaller). `ink()` is for what one reads, `pencil()` for what one may skip.
- **Spacing:** `frame.margin()` at the edges, 8 between what belongs together, 16 between groups, 24 or more before something new. Photos have square corners and buttons have `CORNER`. Prefer space to a line. `hair()` is only for the edge below which content scrolls, and between the lines of a sheet.
- **Buttons:** one `Look::Main` per screen, in ink. The others lie on `field()`, and those that are always there are `Look::Bare`. At least 44 points high, and 48 where a mistake costs something. A disabled button must be able to become enabled; otherwise leave it out. It takes the tap, so that nothing below it reacts. Buttons on a photo are shown by `on_photo`, which also takes the taps just beside them.
- **Words:** say each thing once. No labels for what a photo shows anyway, no count of one, no verdict that is the same for every photo, no numbers of a scale that nobody knows.
- **Motion:** 150 to 250 ms, only to show where something comes from or goes to, always as an answer to a touch. It follows the finger and can be interrupted. `is_calm()` turns it off. Only the birds of the opening and of pieces that move do that for their own sake. With `is_calm()`, animations are paused at first. After somebody has started one, the next ones play at once (`Settings::plays`).
- **Work:** photos look the same while beaker works on them. Progress is in one place, at the right of the first line and as a line at the tabs. The user can go on with everything else.
- **A tap is answered** (`stir.rs`): what somebody taps moves a little for about half a second, as if it had noticed. Each bird in a collage has its own way, a hop, a bow or a wiggle. A bird in the air dips and goes on. Plants sway from their base, a kite bobs, a tile gives way, and a bird in its photo gets 5% larger together with the photo around it, so that nothing of the bird at rest shows behind it. `stir::tap` begins the answer, and whoever paints the thing asks `stir::now` in every frame. So it begins at once, also while a model runs, and no worker and no layout knows of it. It ends exactly where it began, and then no more frames are drawn. A second tap adds to the first instead of starting anew. A finger that scrolls or drags gets no answer. With `is_calm()`, the thing only becomes a little darker.
- **Waiting:** after 0.3 s without a result, something says what beaker is doing, and after 2 s there is a number that grows, or at least something that moves (`widgets::alive`, `widgets::progress`). It moves four times per second, which costs little battery, and with `is_calm()` it only becomes lighter and darker. A picture that is on its way has a short line in its place, and one that failed says "Failed". A bar never stands still, never runs backwards, and is full only when the work is done. Everything that the open page still needs is in one list, `Missing`: photos to analyze, names, cutouts, bones, the plan of a scene, the picture and the frames. Each view returns its part in `View::missing`, including what can only be requested later, and `App` adds what is missing for the photos. The bar above the tabs, the texts and the buttons that wait are derived from this list, so don't add another flag or timer for any of them. While nobody does anything, the list never grows. What has failed is not in it, until somebody tries again.

  The bar fills once for the whole list (`Wait`). Each step counts as much as it usually takes, and if there is more to do than expected, the bar slows down. During steps whose progress is unknown, such as planning a scene, it keeps moving, but more and more slowly. The text beside it stays for at least a second. "Save" only waits for what the file needs: the picture on the screen for a collage, and the plan with all birds and their bones for anything that moves, because the frames of the file are made later. [Here](../../evaluation/web/RESULTS.md#waiting) are the measured times.
- **Undo:** offer to take something back instead of asking whether somebody is sure, and say what was changed.

## Phones and browsers

Everything that can be touched is at least 44 points high on a phone, and within reach of a thumb. `widgets::touch_height` returns the height, and `every_view_fits_every_size` tests it. Nothing may be drawn while nothing changes, because it drains the battery.

`web/page.js` has everything that only the browser can do: files, the web worker, the history, the on-screen keyboard and the parts of the screen that a phone covers. `src/web.rs` declares its functions. Threads, `std::fs`, `rfd`, `dirs` and `Instant` compile for browsers but fail at runtime, so only use them in `work/native.rs` and `kept.rs`. Treat the path of a photo as a name, because in a browser nothing can be looked up beside it. Use `ui.input(|input| input.time)` to measure time while drawing.

**The on-screen keyboard** covers a part of the page without changing its size. `page.js` reports that part like the edges that a phone covers, and `frame::keyboard` returns its height. `Frame` ignores the keyboard, so the layout stays the same, and while somebody types on a phone, the drawer has only its text field, right above the keyboard. When the keyboard closes, the drawer is scrolled to where it was before (`frame::Rest`). eframe closes the keyboard as soon as egui stops drawing the text cursor, for example when the field is outside of the screen, so draw text fields with `widgets::search`, which prevents that. iPhones only open the keyboard while a finger is lifted, so call `widgets::opens_keyboard` for a button that leads to a text field. `web/keyboard.mjs` tests typing with a simulated keyboard.

If eframe is busy when the browser wants a frame, it never draws again. This happened in WebKit when a link opened a new tab, so `page.js` wakes it up afterwards. If the screen stands still while the address changes, look for something similar.

### The web worker

Nothing slow runs on the page. `web/worker.js` is a web worker with a program of its own, in which `work/web/worker.rs` decodes and measures the photos, makes all pictures and runs the models. Each model has a worker of its own ([web.md](web.md#how-a-model-runs)), so pictures are made while a model runs.

- **Two programs:** the website is compiled once with the feature `page` and once with `workers`, and each program leaves out the entry points of the other, along with everything that only they use. The program for the workers also runs in the studios that make collages (`web/studio.js`). It is downloaded after the page's program, so the GUI has to work without it for some seconds: see [web.md](web.md#what-is-downloaded-when). If you use a large crate in a view, check the size of `beaker-gui_bg.wasm.zst` afterwards.
- **Messages:** `work/web.rs` sends an `Order` and gets `Answer`s, which it turns into `News`. To add something slow, add a variant to both, and handle the order in `take_order`. If it needs an answer, send it with `Page::ask`, so that it survives a change of the worker.
- **Before anything is decoded**, `photo::glance` reads the date and the shape of all photos from the first 256 kB of each file. Otherwise photos would move to another place in the list one by one.
- **Models are downloaded** as soon as somebody opens the dialog for photos or drags files onto the page. If the browser says that the connection is good (`effectiveType` is `4g`, at least 5 Mbit/s, and no mobile data), the detector with its add-ons and the program that runs it come already when the page has been quiet for 3 seconds (`App::fetch_if_quiet`), but nothing else, because many visitors only look at the examples. Safari and Firefox don't say anything about the connection. The order is that in which the results are wanted: detector and that program, species, cutout, quality, and then the add-ons of the detector. They are only stored, because open models take too much memory for a phone. Photos that are opened meanwhile are read and wait for each model (`fetch` in `worker.rs`).
- **Beaker asks before the download** if the browser saves data or is on mobile data, as far as it tells (Safari and Firefox don't). The question comes when the first 8 photos can be seen. Whoever refuses or stops the download is not asked again (`Settings::has_declined`). Then `Status::needs_models` is set and the button at the top is "Find birds".
- **Order of the work:** pictures first, then the photos on the screen, then the others. Each photo is searched for birds, then the birds are named, then the photo is scored. On a processor with more than two cores, a second detector opens as soon as the first bird has its name, and takes every other photo (`help` in `worker.rs`), so the results can come in a different order. If one of the models then fails, for example for lack of memory, the second detector is closed, and the photo is looked at again. Phones with WebGPU have one model open at a time, so they do this in batches, which grow from 8 to 64 photos. Cutouts wait until all of that is done. With one open model at a time, a phone could not do both, and the collage starts with round pieces of the photos anyway.
- **Memory:** one photo is decoded at a time, and the decoder waits until the photos in use leave enough room (30 megapixels on phones, 120 elsewhere, or a single larger one). WebAssembly never returns memory, so `page.js` replaces a large worker after 5 idle seconds. It also replaces a worker that has crashed, and doesn't open the photo again on which that happened, or on which a phone has closed the page twice.
- **Photos are not decoded again for each model.** As soon as a photo has been searched, beaker keeps small pictures of its birds and of the whole photo (`keep_for_others` in `worker.rs`). The species and quality models get exactly the same pixels from them as from the photo.
- **Photos at 100%** stay in the worker. `Full::close` returns the blocks of 512 pixels that are there, and requests the others.
- **Storage:** the browser's private file system has `photos.jsonl`, `records.jsonl`, `decisions.jsonl`, `originals/` and `copies/` in `beaker/gui/`. The photos themselves are stored until the site uses half of its quota or 10 GB. After a reload, the program opens them again and continues where it stopped. A photo is recognized by its name and size, because phones give a new date to every copy. Photos are copied one after the other in a queue of their own (`copying` in `worker.js`), and a copy counts only if it has the size of the photo. A browser without storage, such as WebKit in a private window, keeps the lines of the files in the page (`lines` in `page.js`), which gives them to each new worker.
- **What views can call:** `work::own()` returns the stored photos and their size, `Action::StartOver` forgets them, which can be undone until something else is opened or a few seconds have passed, and `work::missing(role)` returns the size of a model that has to be downloaded.

### Scrolling

egui draws everything again in every frame, so nothing in a frame may be slow. Measured in Chromium with an NVIDIA RTX 2000 Ada at its lowest clock and a processor slowed 6 times, at 1170 x 2532 pixels, before and after 28 December 2026:

- **Drawing:** 2.2 ms per frame, now 0.5 ms (3.4 and 1.0 ms at 2880 x 1800). The canvas has one sample per pixel instead of four, the background is the clear color instead of a rectangle, and there is no dithering. Don't fill the whole screen in a view.
- **Delay behind the finger:** one frame, now none, in WebKit too. A `ScrollArea` moves its content only in the next frame, so `widgets/follow.rs` sets the offset itself, for `Grid` and for `scroll`. Fast movements on a trackpad were also spread over 100 ms, see `web::follow_trackpad`.
- **beaker's own work:** 2.3 ms per frame, as before, and 0.6 ms in WebKit without slowing. The worst frame took 9 ms.
- **Tiles:** up to two uploads per frame on a phone, now one while the list moves. Their pixels are copied once instead of three times.
- **The birds of the opening** rest while the page moves.

The address with `?frames` shows how the last scroll went on any device, and copies the details (`web/frames.js`). `?frames&density=2` draws with two pixels per point. `just web-test` fails if a frame has too many draw calls, triangles or uploads, or if anything is drawn while nothing changes.

### The example photos

The website opens with the photos in `examples/`. They are all in the public domain; `photos.json` has the source, the photographer and the license of each, and the GUI lists them under "Sources and licenses". `just examples` downloads them again and cuts out the birds. `results.json` has what beaker finds in them. The test `beaker_still_finds_the_same` fails if that changes; run it with `BEAKER_WRITE_EXAMPLES=1` to update the file. The backgrounds and the decorations of collages are listed there, too, and come from `beaker-collage/` (see [collage.md](collage.md#backgrounds)).

With `Options::fresh_examples`, a setting under "Speed on this device", the examples are analyzed like the photos of a visitor, including the cutouts. `Status::took` has the time. "Start like a first visit" below it calls `startAnew` in `page.js`, which deletes everything that the website has stored except the settings. If you store something in a new place, delete it there as well.

## Saving

`save.rs` knows nothing of the screen: a `Plan` says what to save (photos, birds, heads, cutouts, boxes, names, ratings or data) and how. `Plan::names` returns the names of all files before anything is written, with the same functions as the command, `Plan::bytes` estimates their size, and `Plan::command` returns the command that does the same, if there is one. `sheets/save.rs` shows this, and `Save::begin` chooses the defaults for each page. `Part` says whether to save all photos, the best or the others; names, ratings and data are for all, unless somebody has chosen. To add something to save, add a variant to `What`, and handle it in `save.rs`, `work/native/save.rs` and `work/web/worker/save.rs`.

- **On a computer**, a save has a channel of its own (`Saving` in `app.rs`), so it goes on when other photos are opened, and only one runs at a time. Four threads write the files. Files from an earlier time are replaced only if beaker wrote the same ones, and others get a number.
- **In a browser**, the worker makes the files, and `page.js` hands them over: a single file as it is, several files as a zip, which `zip.rs` describes and which is made of parts of files, so that it never is in memory.
- **On a phone**, files can go to the share sheet, but only right after a touch and only if they exist already. That is why up to 40 photos are made ready as soon as the sheet opens, and why the button says "Prepare" for anything that takes longer. Until somebody downloads or shares them, `Status::handed` is `None`, and the GUI only says "Preparing". A share sheet takes no folders and at most 100 files.

### Options of the command

The GUI can do almost everything that the command can. These options have no place in it:

| Option | Reason |
|---|---|
| `--any-subject` | Everything in the GUI is about the birds that were found |
| `--sheet` | The page "Series" shows the same |
| `--recursive` | The GUI always includes subdirectories |
| `--only` | The filters do this |
| `--permissive` | The GUI always continues, and lists the photos that failed |
| `--model-path`, `--model-url`, `--model-checksum` | These are for the development of models |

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
just web-check   # clippy for browsers, for both programs of the website
```

The releases contain the GUI for Macs, Windows and Linux. `just gui-pack TARGET` makes the file for one of them with all models, for example with the target `aarch64-apple-darwin`, and `gui-pack.yml` does so for each pull request and each release. On a Mac it is an app that is signed without a certificate, so macOS warns people who download it. `just icon` makes the icons again.

`app/tests.rs` drives the whole GUI without a screen, using [egui_kittest](https://docs.rs/egui_kittest). `opened` and `analyzed` start it with a few photos and made-up detections, and `photos_with_lines` creates files that can be opened without a model. The tests find buttons by their accessible names, so a button without one can't be tested. Two tests need the bird detector.

The GUI hands its slow work to `Hands` in `work/hands.rs` as a series of steps. In the program, each piece of work has a thread of its own. In the tests, `app/tests/bench.rs` runs the steps between two frames on the thread of the test, so nothing depends on the speed of the computer. `settle` is the only way to wait: it draws frames until no work is left and the page has everything that it needs, and it fails if the page waits for something that nobody works on.

The time of the GUI is `input.time` of egui. In a test, it passes one frame at a time. `clippy.toml` forbids the clock of the computer and `sleep`, except where the program really waits for something outside, such as a dialog of the system. Pictures for the screen are small in tests, because nobody looks at their pixels. Saved files have their full size.

By default, all work is done before the next frame. With a seed, a random part of it is done in random order, as on a slow computer. The same seed repeats the same order, and a test that fails prints what was done before each frame:

```bash
BEAKER_SEED=7 cargo nextest run steady
```

`just web-check` only finds code that doesn't compile. To see whether the GUI works in Chromium, Firefox and WebKit, install the tools with `evaluation/web/setup.sh`, build it with `just web-build`, and run `evaluation/web/window.mjs`. It adds photos at desktop and phone size, reloads the page while it works, measures the time between frames, and saves screenshots and errors.

Most behavior belongs in the tests without a browser, because they are faster and deterministic. The ones in `beaker-gui/web/*.mjs` control real browsers, and they only check what depends on a browser: loading, the service worker, storage, the on-screen keyboard, and how the web workers download and run the models. `just web-test` and `just web-test-photos` run them with the site in `target/site`.

They don't wait for a time either. `beaker.open()` lists everything that is still going to happen without any input, for example `["Cutouts 3 of 9", "photos"]`, and `calm(page)` in `web/orders.mjs` waits until that list is empty. It comes from `App::to_come`, which also decides when `settle` is done in the tests without a browser, and from the files that `page.js` is loading. To check that something doesn't happen, compare the page before and after `calm`.

Two more functions describe the screen: `beaker.say()` returns the page, the design and the place of each bird in the collage, and `beaker.controls()` returns the role, name and area of every control, as a screen reader would get them. `live.mjs` uses both to [visit the published site](web.md#visiting-the-site).

Some tests send orders to the web worker without the GUI, because certain things only go wrong at a certain moment, such as when a photo has been copied halfway. They take the messages from `web/messages.json`, which has one sample of each, and only change the fields that matter to them. If you change a message, the test `the_tests_in_browsers_have_a_sample_of_each_message` fails; run it with `BEAKER_WRITE_MESSAGES=1` to update the file.

## What is missing

- **Opening other photos** in a browser ends a save that is running. On a computer, it goes on.
- **Saving** in a browser makes copies at the size of the original. There is no choice of a smaller size yet, and none in the command either.
- **Models** cannot be deleted one by one, and the settings do not say how large they are once they are downloaded.
- **Series:** a computer has no list of the other series beside the film.
- **Filters** have nothing for photos without birds, photos that failed, or the technical quality.
- **In WebKit**, only touches have been tested, not sliding and pinching, because the tests cannot emulate them there.
- **Memory on a computer** is not limited while the models run on many cores: with 3,000 photos of 12 megapixels and a collage, it took 4 GB on 16 cores.
- **WebKit sometimes crashes** if a model runs on more than one thread, so it gets only one ([web.md](web.md#on-the-cpu)). Nobody has tested Safari.
- It has only been tried on a real phone now and then, never systematically. In browsers without a GPU, it has been tested with emulated touches at 390 x 844 and 360 x 780: 200 photos of 12 megapixels, HEIC files and damaged ones, no network, a reload in the middle, and two tabs.
