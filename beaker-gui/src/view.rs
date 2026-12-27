//! What is on the screen. Each view is a module. A view reads the collection through `Cx`, keeps only what concerns
//! its own looks, such as where it is scrolled to, and changes nothing itself: it adds an `Action`, and `App::apply`
//! carries it out. See docs/window.md for how to add a view.

pub mod collages;
pub mod facets;
pub mod life;
pub mod panel;
pub mod photo;
pub mod photos;
pub mod series;
pub mod settings;
pub mod start;

use std::path::PathBuf;

use beaker::count;
use beaker::geometry::PixelRect;
use beaker::watch::grouped;
use egui::{Align, Color32, Key, Layout, Rect, Ui};

use crate::collection::{
    self, photos_of, short, Collection, Fate, Filter, Item, Query, Shown, Within,
};
use crate::collection::{KindOrder, PhotoOrder};
use crate::full::FullPhotos;
use crate::kept::Kept;
use crate::nav::{Nav, Place, Step};
use crate::recent::Recent;
use crate::settings::Settings;
use crate::status::Status;
use crate::style::{sans, EMPTY, PENCIL};
use crate::tiles::{Picture, Tiles};
use crate::widgets::{self, Button, Look, Segmented};
use crate::work::Want;

/// What to choose in a dialog.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pick {
    Folder,
    Files,
    /// A folder to write to.
    Target,
}

/// Everything that views can do. `App::apply` is the only place where it happens.
#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    Go(Place),
    Enter(Step),
    /// One step back, as Esc does.
    Up,
    /// Back to the first steps of the path.
    Back(usize),
    /// Shows or hides the settings.
    Settings,
    /// Shows or hides the panel with the progress and the failures.
    Panel,
    /// Shows or hides the column with the filters.
    Column,

    /// Asks for photos to open.
    Ask(Pick),
    Open(Vec<PathBuf>),
    Stop,
    GoOn,
    /// Analyzes the photos that failed again.
    TryAgain,

    Toggle(Vec<Item>),
    Select(Vec<Item>),
    Unselect,
    /// Whether buttons act on everything that is shown although something is selected.
    ActOnAll(bool),

    Filter(Filter),
    SortKinds(KindOrder),
    SortPhotos(PhotoOrder),
    TileSize(f32),
    Set(Box<Settings>),

    /// The owner's stars for photos. `None` leaves the choice to beaker.
    Rate(Vec<usize>, Option<u8>),
    Undo,
    Redo,

    /// Writes the owner's new stars to XMP files.
    SaveStars,
    /// Writes stars for these photos, the owner's or else beaker's.
    WriteStars(Vec<Fate>),
    /// Copies photos to a folder, after asking which one.
    Copy(Vec<Fate>),
    StopSaving,
    /// Closes the message about what was saved.
    Dismiss,
    DeleteKept,
}

/// What a view can read, and the actions that it wants.
pub struct Cx<'a> {
    pub collection: &'a Collection,
    pub shown: &'a Shown,
    pub query: &'a Query,
    pub nav: &'a Nav,
    pub settings: &'a Settings,
    pub status: &'a Status,
    pub recent: &'a Recent,
    pub kept: &'a Kept,
    /// The kinds before and after the one whose page is open, by their scientific names.
    pub neighbors: &'a [Option<String>; 2],
    pub acts_on_all: bool,
    pub has_column: bool,
    pub tiles: &'a mut Tiles,
    pub full: &'a mut FullPhotos,
    pub actions: Vec<Action>,
}

impl Cx<'_> {
    pub fn act(&mut self, action: Action) {
        self.actions.push(action);
    }

    /// Whether buttons act on the selection. If not, they act on everything that is shown.
    pub fn acts_on_selection(&self) -> bool {
        !self.collection.selection.is_empty() && !self.acts_on_all
    }

    /// Paints a photo, or a part of it, in exactly the pixels of `rect`, or something like it until that is ready.
    pub fn paint(&mut self, ui: &Ui, rect: Rect, photo: usize, part: Option<PixelRect>) {
        ui.painter().rect_filled(rect, 0.0, EMPTY);
        match self.picture(ui, rect.size(), photo, part) {
            Some(Picture { texture, uv }) => {
                ui.painter().image(texture, rect, uv, Color32::WHITE);
            }
            None if self.collection.photos[photo].problem.is_some() => {
                let text = widgets::lines(
                    ui.painter(),
                    "Failed",
                    sans(13.5),
                    PENCIL,
                    rect.width(),
                    1,
                    None,
                );
                ui.painter()
                    .galley(rect.center() - text.size() / 2.0, text, PENCIL);
            }
            None => {}
        }
    }

    /// The picture that `paint` paints.
    pub fn picture(
        &mut self,
        ui: &Ui,
        size: egui::Vec2,
        photo: usize,
        part: Option<PixelRect>,
    ) -> Option<Picture> {
        let pixels = ui.pixels_per_point();
        let side = |side: f32| ((side * pixels).round() as u32).max(1);
        let want = Want {
            photo,
            part,
            width: side(size.x),
            height: side(size.y),
        };
        // While something is dragged, sizes change in every frame.
        let is_settled = !ui.input(|input| input.pointer.primary_down());
        let whole = self.collection.photos[photo].size().unwrap_or([3, 2]);
        self.tiles.get(want, whole, is_settled)
    }

    /// The title of a kind of bird, by its scientific name.
    pub fn kind_title(&self, key: &str) -> String {
        let kind = self.shown.kinds.iter().find(|kind| kind.key() == key);
        match kind {
            Some(kind) => kind.title().into(),
            None if key.is_empty() => "No name".into(),
            None => self.collection.title(key).unwrap_or(key).into(),
        }
    }
}

/// A view fills the area between the tabs and the bottom edge.
pub trait View {
    /// The left part of the first line: the path, what is shown in words, and the filters.
    fn sentence(&mut self, ui: &mut Ui, cx: &mut Cx);

    /// The right part of the first line, from right to left.
    fn sorting(&mut self, _ui: &mut Ui, _cx: &mut Cx) {}

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx);

    /// What buttons act on if nothing is selected.
    fn all(&self, cx: &Cx) -> Vec<Item>;

    /// The bottom band. By default it has the choice between the selection and everything, and the actions.
    fn bottom(&mut self, ui: &mut Ui, cx: &mut Cx) {
        scope(ui, cx, "photo");
        ui.add_space(14.0);
        export(ui, cx, |cx| self.all(cx));
    }
}

/// The path to where one is, for the start of a sentence. The last step is not clickable.
pub fn path(ui: &mut Ui, cx: &mut Cx) {
    let steps = cx.nav.steps();
    if steps.is_empty() {
        return;
    }
    if widgets::crumb(ui, cx.nav.place.title()).clicked() {
        cx.act(Action::Back(0));
    }
    for (k, step) in steps.iter().enumerate() {
        let is_last = k + 1 == steps.len();
        // On the way to a species comes its family, also if one went there directly.
        if let Step::Kind(key) = step {
            let family = cx.collection.family(key);
            let is_new = k == 0 || !matches!(steps[k - 1], Step::Family(_));
            if let Some(family) = family.filter(|_| is_new && cx.nav.place == Place::LifeList) {
                if widgets::crumb(ui, &short(&collection::family_title(family))).clicked() {
                    cx.act(Action::Back(k));
                    cx.act(Action::Enter(Step::Family(family.scientific.into())));
                }
            }
        }
        let title = match step {
            Step::Family(key) => title_of_family(cx, key),
            Step::Kind(key) => cx.kind_title(key),
            Step::Photo(item) => cx.collection.photos[item.photo].file_name(),
        };
        if is_last {
            widgets::said(ui, &title);
        } else if widgets::crumb(ui, &title).clicked() {
            cx.act(Action::Back(k + 1));
        }
    }
}

fn title_of_family(cx: &Cx, key: &str) -> String {
    let family = cx.shown.kinds.iter().filter_map(|kind| kind.family());
    let family = family.into_iter().find(|family| family.scientific == key);
    family.map_or(key.into(), collection::family_title)
}

/// The parts of the filter as words, and the button that opens the column with all filters.
pub fn filters(ui: &mut Ui, cx: &mut Cx) {
    let clauses = cx.query.filter.clauses();
    let count = clauses.len();
    for (clause, text) in clauses {
        if widgets::word(ui, &text).clicked() {
            cx.act(Action::Filter(cx.query.filter.without(clause)));
        }
    }
    let text = if cx.has_column {
        "Filters"
    } else {
        "Add a filter"
    };
    ui.add_space(8.0);
    let button = Button::new(text).key("F").on(cx.has_column).show(ui);
    if button.clicked() || widgets::pressed(ui, Key::F) {
        cx.act(Action::Column);
    }
    if count > 0
        && Button::new("Clear")
            .look(Look::Bare)
            .name("Remove all filters")
            .show(ui)
            .clicked()
    {
        cx.act(Action::Filter(Filter::default()));
    }
}

/// `Sort by family` as a menu. Returns what was chosen.
pub fn sort_menu<T: Copy + PartialEq>(
    ui: &mut Ui,
    all: &[T],
    chosen: T,
    title: impl Fn(T) -> &'static str,
) -> Option<T> {
    ui.spacing_mut().item_spacing.x = 0.0;
    let button = Button::new(title(chosen)).look(Look::Bare);
    let name = format!("Sort by {}", title(chosen));
    let (_, picked) = widgets::menu(ui, button.name(&name), |ui| {
        let mut picked = None;
        for &one in all {
            if widgets::menu_item(ui, title(one), one == chosen).clicked() {
                picked = Some(one);
            }
        }
        picked
    });
    widgets::note(ui, "Sort by");
    ui.spacing_mut().item_spacing.x = 8.0;
    picked.flatten()
}

/// The slider for the size of tiles.
pub fn size_slider(ui: &mut Ui, cx: &mut Cx) {
    let mut size = cx.settings.tile_size;
    if widgets::slider(ui, "Size of the pictures", &mut size, 110.0).changed() {
        cx.act(Action::TileSize(size));
    }
    widgets::note(ui, "Size");
    ui.add_space(14.0);
}

/// By how much tiles are larger than normal. There is room for larger ones in a large window.
pub fn scale(ui: &Ui, cx: &Cx) -> f32 {
    let window = if ui.content_rect().width() > 2000.0 {
        1.35
    } else {
        1.0
    };
    window * f32::powf(2.0, 2.4 * (cx.settings.tile_size - 0.44))
}

/// The choice between the selection and everything that is shown.
pub fn scope(ui: &mut Ui, cx: &mut Cx, noun: &str) {
    let selected = cx.collection.selected_photos();
    let everything = match noun {
        "species" => cx.shown.kinds.len(),
        _ => cx.shown.photos.len(),
    };
    if selected + everything == 0 {
        return;
    }
    let own = format!("{} selected", grouped(selected as u64));
    let all = match noun {
        "species" => format!("All {}", grouped(everything as u64)),
        _ => format!("All {}", count(everything, noun)),
    };
    let choices = [&*own, &*all];
    let segmented = Segmented::new(&choices, usize::from(!cx.acts_on_selection())).own(0);
    let clicked = segmented.off((selected == 0).then_some(0)).show(ui);
    if let Some(choice) = clicked {
        cx.act(Action::ActOnAll(choice == 1));
    }
    if selected > 0 && Button::new("Unselect").look(Look::Bare).show(ui).clicked() {
        cx.act(Action::Unselect);
    }
}

/// The menu for writing files. `all` is what it acts on if nothing is selected.
pub fn export(ui: &mut Ui, cx: &mut Cx, all: impl Fn(&Cx) -> Vec<Item>) {
    let unsaved = cx.collection.unsaved_stars();
    let is_empty = match cx.nav.place {
        Place::LifeList => cx.shown.kinds.is_empty(),
        _ => cx.shown.photos.is_empty(),
    };
    let has_any = cx.acts_on_selection() || !is_empty;
    if !has_any && unsaved == 0 {
        return;
    }
    let is_saving = cx.status.saving.is_some();
    ui.add_enabled_ui(!is_saving, |ui| {
        widgets::menu(ui, Button::new("Export"), |ui| {
            let items = if cx.acts_on_selection() {
                Vec::from_iter(cx.collection.selection.iter().copied())
            } else {
                all(cx)
            };
            let photos = photos_of(items);
            let copy = format!("Copy {} to a folder…", count(photos.len(), "photo"));
            if !photos.is_empty() && widgets::menu_item(ui, &copy, false).clicked() {
                let fate = |photo| {
                    let fate = cx.collection.fate(photo).unwrap_or(Fate {
                        photo,
                        keep: true,
                        stars: None,
                        is_decided: false,
                    });
                    Fate { keep: true, ..fate }
                };
                cx.act(Action::Copy(photos.into_iter().map(fate).collect()));
            }
            let save = format!("Save {} to XMP files", count(unsaved, "rating"));
            if unsaved > 0 && widgets::menu_item(ui, &save, false).clicked() {
                cx.act(Action::SaveStars);
            }
        });
    });
}

/// How a key together with Ctrl is written, or with Cmd on a Mac.
pub fn command(key: &'static str) -> &'static str {
    let is_mac = cfg!(target_os = "macos");
    match key {
        "O" if is_mac => "⌘O",
        "O" => "Ctrl O",
        "S" if is_mac => "⌘S",
        "S" => "Ctrl S",
        "Z" if is_mac => "⌘Z",
        "Z" => "Ctrl Z",
        _ => key,
    }
}

/// Text at the right end of the bottom band, if there is room.
pub fn hint(ui: &mut Ui, text: impl FnOnce(&mut Ui)) {
    // A band that can be pushed to the side has no right end.
    if !ui.available_width().is_finite() {
        return;
    }
    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        text(ui);
    });
}

/// Rates photos with K, X, U and the digits.
pub fn rate_with_keys(ui: &Ui, cx: &mut Cx, photos: &[usize]) {
    let keys = [
        (Key::K, Some(5)),
        (Key::X, Some(1)),
        (Key::U, None),
        (Key::Num1, Some(1)),
        (Key::Num2, Some(2)),
        (Key::Num3, Some(3)),
        (Key::Num4, Some(4)),
        (Key::Num5, Some(5)),
        (Key::Num0, None),
    ];
    for (key, stars) in keys {
        if !photos.is_empty() && widgets::pressed(ui, key) {
            cx.act(Action::Rate(photos.to_vec(), stars));
        }
    }
}

/// Whether it is not known yet which photos there are.
pub fn is_searching(cx: &Cx) -> bool {
    cx.collection.photos.is_empty() && cx.status.is_working()
}

/// `3 species so far in 412 photos`, or without `so far` when all photos are analyzed.
pub fn so_far(cx: &Cx) -> &'static str {
    if cx.status.is_working() {
        " so far"
    } else {
        ""
    }
}

/// Text in the middle of a view that has nothing else to show.
pub fn empty(ui: &mut Ui, title: &str, text: &str) {
    ui.vertical_centered(|ui| {
        ui.add_space(ui.available_height() * 0.36);
        ui.set_max_width((ui.available_width() - 32.0).min(520.0));
        ui.label(egui::RichText::new(title).font(crate::style::serif(23.0)));
        ui.add_space(4.0);
        ui.label(egui::RichText::new(text).color(PENCIL));
    });
}

/// Explains why nothing is shown, and offers the way out.
pub fn nothing(ui: &mut Ui, cx: &mut Cx) {
    let is_filtered = !cx.query.filter.is_empty();
    let (title, text) = if is_filtered && !cx.collection.photos.is_empty() {
        (
            "Nothing matches these filters",
            "Remove one of them, or all.",
        )
    } else if cx.status.is_working() {
        (
            "No birds yet",
            "They appear here as soon as beaker has found them.",
        )
    } else if cx.collection.photos.is_empty() {
        (
            "There are no photos here",
            "Beaker reads JPEG, PNG, WebP and TIFF files, and the previews in RAW files.",
        )
    } else if cx.query.within == Within::Everything {
        (
            "No birds were found in these photos",
            "Small birds are easy to miss. There is a setting for them.",
        )
    } else {
        (
            "There is nothing here anymore",
            "The birds in it have been renamed.",
        )
    };
    empty(ui, title, text);
    if is_filtered {
        ui.vertical_centered(|ui| {
            ui.add_space(8.0);
            if Button::new("Remove all filters").show(ui).clicked() {
                cx.act(Action::Filter(Filter::default()));
            }
        });
    }
}
