//! What is on the screen. Each view is a module. A view reads the collection through `Cx`, keeps only what concerns
//! its own looks, such as where it is scrolled to, and changes nothing itself: it adds an `Action`, and `App::apply`
//! carries it out. A view draws only its main area. It returns its title, its buttons and its drawer, and `frame.rs`
//! puts them where they belong on a phone or a computer. See docs/development/gui.md for how to add a view.

pub mod all_series;
pub mod collages;
pub mod facets;
pub mod photo;
pub mod photos;
pub mod series;
pub mod species;
pub mod start;
pub mod welcome;

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use beaker::count;
use beaker::geometry::PixelRect;
use egui::{pos2, vec2, Align, Color32, Key, Rect, RichText, TextureId, Ui, UiBuilder};

use crate::collage::cutouts::Cut;
use crate::collage::Make;
use crate::collection::{
    self, Collection, Filter, Item, Kind, KindOrder, PhotoOrder, Query, Shown, Within,
};
use crate::flight::Painted;
use crate::frame::Frame;
use crate::full::FullPhotos;
use crate::kept::Kept;
use crate::nav::{Nav, Over, Place, Step};
use crate::recent::Recent;
use crate::save::{Plan, What};
use crate::settings::{Settings, Size};
use crate::status::Status;
use crate::style::{field, pencil, sans, serif, BODY, INDEX, SMALL, TITLE};
use crate::tiles::{Picture, Tiles};
use crate::wait::{Missing, Wait};
use crate::widgets::{self, Button, Icon, Layout, Look};
use crate::work::cuts::Survey;
use crate::work::{Excerpt, Want};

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
    /// One level up: closes what is open, ends the selection, or goes back to where one came from.
    Up,
    /// To the first steps of the path, and from there to another one.
    BackTo(usize, Option<Step>),
    /// To a step from the first level of a place.
    Visit(Place, Step),
    /// Opens the filters or a sheet, or closes it if it is open.
    Show(Over),
    /// Opens the sheet that saves this.
    ShowSave(What),
    /// Opens the settings at the place of the photos.
    ShowPlace,
    Close,
    /// To the photo before (-1) or after (1).
    Beside(i32),
    /// Another bird in the photo that is open.
    Choose(Item),
    /// To the first level of a place.
    Home(Place),

    /// Asks for photos to open.
    Ask(Pick),
    Open(Vec<PathBuf>),
    /// Closes the photos and forgets them, which can be undone. The website shows its examples again.
    StartOver,
    /// Downloads the models for the photos that wait for them, or forgets these photos.
    Download(bool),
    Stop,
    GoOn,
    /// Forgets what was found in the examples.
    AnalyzeAgain,
    /// Deletes everything but the settings, and loads the page again.
    #[cfg(target_arch = "wasm32")]
    StartAnew,
    /// Analyzes the photos that failed again.
    TryAgain,

    /// Begins or ends selecting.
    Selecting(bool),
    Toggle(Vec<Item>),
    Select(Vec<Item>),

    Filter(Filter),
    SortKinds(KindOrder),
    SortPhotos(PhotoOrder),
    Resize(Size),
    Set(Box<Settings>),

    /// The owner's stars for photos. `None` leaves the choice to beaker.
    Rate(Vec<usize>, Option<u8>),
    /// The owner's names for birds. `None` leaves the name to beaker.
    Name(Vec<(Item, Option<beaker::species::Name>)>),
    /// Keeps this shot, and rejects the others of its series.
    Only(usize),
    /// The owner is done with the series that begins with this photo, and goes on to another one or to the end.
    Done(usize, Step),
    /// The owner leaves these series to beaker, and goes to the end.
    Accept(Vec<usize>),
    Undo,
    Redo,

    /// Changes the collage.
    Make(Make),
    /// Reads parts of a photo for a collage.
    Excerpt(Excerpt),
    /// Gives a finished file to the owner: its name, its type and what is in it. On a phone it can go to the share sheet.
    Give(String, &'static str, Arc<Vec<u8>>, bool),

    /// Saves something of these photos: natively in a folder, after asking which one. In a browser this only makes the
    /// files.
    Save(Box<Plan>, Vec<Item>),
    /// Gives the files that a browser has made to the owner: with the share sheet of the phone, or as a download.
    HandOver(bool),
    /// Copies a text.
    CopyText(String),
    /// Shows a message for a moment.
    Say(String),
    StopSaving,
    /// Closes the message about what was saved.
    Dismiss,
    DeleteKept,
}

/// What a view can read, and the actions that it wants.
pub struct Cx<'a> {
    pub frame: Frame,
    pub collection: &'a Collection,
    pub shown: &'a Shown,
    pub query: &'a Query,
    pub nav: &'a Nav,
    pub settings: &'a Settings,
    pub status: &'a Status,
    /// What the page still needs: until the view is drawn that of the frame before, and then that of this one.
    pub wait: &'a mut Wait,
    pub recent: &'a Recent,
    pub kept: &'a Kept,
    /// What is open, for the title of its menu.
    pub name: &'a str,
    /// The folder that was opened, if it is only one.
    pub folder: Option<&'a Path>,
    /// Whether the photos are the examples of the site.
    pub has_examples: bool,
    /// Whether touching a tile selects it.
    pub is_selecting: bool,
    /// The first photos of the series that the owner is done with.
    pub passed: &'a HashSet<usize>,
    /// Goes up with every page that is opened, so that what belongs to a page can begin anew. The next photo is on the
    /// same page.
    pub visit: u64,
    /// Room that a view has to leave free in what it scrolls, for the first line at the top and for the strip at the
    /// bottom. See `View::scrolls`. Messages stay above `foot`, so other views can keep them away from their buttons.
    pub room: f32,
    pub foot: f32,
    /// The height of what the view shows above the first line.
    pub above: f32,
    /// How far the view is scrolled.
    pub scrolled: f32,
    pub tiles: &'a mut Tiles,
    pub full: &'a mut FullPhotos,
    /// The pictures in this frame.
    pub painted: Vec<Painted>,
    /// The birds that the page still needs, most urgent first. They are cut out with a model, which is downloaded for that.
    pub cuts: Vec<Cut>,
    /// The photos in which it needs to know where the sky, the water and the ground are, most urgent first.
    pub surveys: Vec<Survey>,
    pub actions: Vec<Action>,
}

impl Cx<'_> {
    pub fn act(&mut self, action: Action) {
        self.actions.push(action);
    }

    /// Paints a part of a photo from whatever there is, for a part that changes with every frame.
    pub fn paint_roughly(&mut self, ui: &Ui, rect: Rect, photo: usize, part: Option<PixelRect>) {
        ui.painter().rect_filled(rect, 0.0, field());
        let whole = self.collection.photos[photo].size().unwrap_or([3, 2]);
        if let Some(Picture { texture, uv }) = self.tiles.rough(photo, part, whole) {
            ui.painter().image(texture, rect, uv, Color32::WHITE);
        }
    }

    /// Paints a photo, or a part of it, in exactly the pixels of `rect`, or something like it until that is ready.
    pub fn paint(&mut self, ui: &Ui, rect: Rect, photo: usize, part: Option<PixelRect>) {
        ui.painter().rect_filled(rect, 0.0, field());
        let picture = self.picture(ui, rect.size(), photo, part);
        self.note(photo, rect, part, picture);
        match picture {
            Some(Picture { texture, uv }) => {
                ui.painter().image(texture, rect, uv, Color32::WHITE);
            }
            None if self.has_failed(photo, part) => {
                let painter = ui.painter();
                let width = rect.width();
                let text = widgets::elided(painter, "Failed", sans(SMALL), pencil(), width);
                painter.galley(rect.center() - text.size() / 2.0, text, pencil());
            }
            None if self.tiles.is_slow(photo, part) => {
                let size = vec2(rect.width().min(96.0) / 2.0, 3.0);
                widgets::alive(ui, Rect::from_center_size(rect.center(), size));
            }
            None => {}
        }
    }

    fn has_failed(&self, photo: usize, part: Option<PixelRect>) -> bool {
        self.collection.photos[photo].problem.is_some() || self.tiles.has_failed(photo, part)
    }

    /// Notes that a picture is on the screen, so that it can move from here to the next page.
    pub fn note(
        &mut self,
        photo: usize,
        rect: Rect,
        part: Option<PixelRect>,
        picture: Option<Picture>,
    ) {
        let size = self.collection.photos[photo].size();
        let part = part.zip(size).map(|(part, [width, height])| {
            let size = vec2(width as f32, height as f32);
            let min = vec2(part.x as f32, part.y as f32) / size;
            Rect::from_min_size(
                min.to_pos2(),
                vec2(part.width as f32, part.height as f32) / size,
            )
        });
        let all = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
        self.painted.push(Painted {
            photo,
            rect,
            part: part.unwrap_or(all),
            picture,
        });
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
        let whole = self.collection.photos[photo].size().unwrap_or([3, 2]);
        self.tiles.get(want, whole)
    }

    /// A part of a photo in exactly these pixels of the screen, or `None` until it is there.
    pub fn exact(&mut self, photo: usize, part: PixelRect, pixels: [u32; 2]) -> Option<TextureId> {
        self.tiles.exact(Want {
            photo,
            part: Some(part),
            width: pixels[0],
            height: pixels[1],
        })
    }

    /// What the buttons act on: the selection, or else `all`.
    pub fn chosen(&self, all: impl FnOnce() -> Vec<Item>) -> Vec<Item> {
        let selection = &self.collection.selection;
        if selection.is_empty() {
            all()
        } else {
            selection.iter().copied().collect()
        }
    }
}

/// What is at the right end of the first line.
#[derive(Debug, Clone, PartialEq)]
pub enum Aside {
    Nothing,
    Text(String),
    /// A button that opens a sheet.
    Menu(&'static str, Over),
    /// One of a few words, and what each of them does.
    Choice(Vec<(&'static str, Action)>, usize),
}

/// The first line: what is shown, in words.
#[derive(Debug, Clone, PartialEq)]
pub struct Title {
    pub text: String,
    /// Quieter words behind the text, which are left out if there is no room.
    pub note: String,
    pub aside: Aside,
}

/// Something in the strip.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::large_enum_variant)] // There are six of them at most
pub enum Verb {
    Do {
        text: String,
        act: Action,
        look: Look,
        /// The key that does the same.
        key: Option<(Key, &'static str)>,
        /// A blue number behind the text, if it is not 0.
        count: usize,
        icon: Option<widgets::Icon>,
        /// Whether it is on. On a phone, there is only the icon.
        is_symbol: Option<bool>,
        /// On a phone, it is as wide as the others leave room for.
        fills: bool,
    },
    /// `Reject` and `Keep` for a photo, and what the owner has decided. The same button again takes it back.
    Decide(usize, Option<bool>),
    Say(String),
    /// How close the tiles of photos are.
    Near,
    /// Moves what follows to the other end.
    Space,
}

impl Verb {
    pub fn new(text: impl Into<String>, act: Action) -> Self {
        Self::Do {
            text: text.into(),
            act,
            look: Look::Plain,
            key: None,
            count: 0,
            icon: None,
            is_symbol: None,
            fills: false,
        }
    }

    pub fn icon(mut self, new: widgets::Icon) -> Self {
        if let Self::Do { icon, .. } = &mut self {
            *icon = Some(new);
        }
        self
    }

    /// On a phone, it is only this icon. It is dark while `is_on`, on a computer as well.
    pub fn symbol(mut self, new: widgets::Icon, is_on: bool) -> Self {
        if let Self::Do {
            icon, is_symbol, ..
        } = &mut self
        {
            (*icon, *is_symbol) = (Some(new), Some(is_on));
        }
        self
    }

    /// Makes it look like a search field on a phone, as wide as the other buttons leave room for.
    pub fn fills(mut self) -> Self {
        if let Self::Do { fills, .. } = &mut self {
            *fills = true;
        }
        self
    }

    pub fn look(mut self, new: Look) -> Self {
        if let Self::Do { look, .. } = &mut self {
            *look = new;
        }
        self
    }

    pub fn key(mut self, new: Key, name: &'static str) -> Self {
        if let Self::Do { key, .. } = &mut self {
            *key = Some((new, name));
        }
        self
    }

    pub fn count(mut self, new: usize) -> Self {
        if let Self::Do { count, .. } = &mut self {
            *count = new;
        }
        self
    }

    /// Pale and without effect if there is nothing to do.
    pub fn enabled(self, is_enabled: bool) -> Self {
        if is_enabled {
            self
        } else {
            self.look(Look::Off)
        }
    }
}

/// How the value of a tab is written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    /// Nothing is set.
    Any,
    Set,
    /// The owner chose it.
    Own,
}

pub struct Tab {
    pub name: &'static str,
    pub value: String,
    pub tone: Tone,
}

/// Tabs that show their values. On a phone one of them is open, and on a computer all are, below each other, unless they are shown
/// [one by one](Drawer::is_one_by_one).
pub trait Drawer {
    /// Buttons for immediate changes and tabs for everything with a choice.
    fn controls(&mut self, cx: &Cx) -> (Vec<Verb>, Vec<Tab>);
    /// What stands above a tab on a computer, if that is not its name.
    fn heading(&self, _tab: usize, _: &Cx) -> Option<String> {
        None
    }
    /// The content of a tab: 292 to 390 points wide, and 13 points less high than the drawer.
    fn show(&mut self, tab: usize, ui: &mut Ui, cx: &mut Cx);
    /// Whether a computer, too, shows one tab at a time, because all of them would be too high.
    fn is_one_by_one(&self, _: &Cx) -> bool {
        false
    }
}

/// A view fills the area between the first line and the strip.
pub trait View {
    /// The first line. A computer adds the path before it.
    fn title(&self, cx: &Cx) -> Title;

    /// The main area. `cx.frame` is only for choosing sizes, never for leaving something out.
    fn body(&mut self, ui: &mut Ui, cx: &mut Cx);

    /// What can be done. From left to right, or on a phone on its side from top to bottom.
    fn verbs(&self, cx: &Cx) -> Vec<Verb>;

    fn drawer(&mut self, _: &Cx) -> Option<&mut dyn Drawer> {
        None
    }

    /// What the buttons act on if nothing is selected.
    fn all(&self, cx: &Cx) -> Vec<Item>;

    /// How high the picture is that a view which scrolls shows above its first line, at the full width of `area`.
    fn above(&self, _: &Cx, _area: Rect) -> f32 {
        0.0
    }

    /// Whether the main area is a list that begins with `heading` and sets `cx.scrolled`. Then the line with the
    /// collection scrolls away with it.
    fn scrolls(&self) -> bool {
        false
    }

    /// Whether the photos in it can be filtered.
    fn has_filters(&self) -> bool {
        false
    }

    /// What it still needs, apart from what is to be found out about the photos.
    fn missing(&self, _: &Cx) -> Missing {
        Missing::default()
    }

    /// How much is done of something that a person has asked for, from 0 to 1.
    fn progress(&self) -> Option<f32> {
        None
    }
}

/// The verbs of a list.
pub fn list_verbs(cx: &Cx, all: impl FnOnce() -> Vec<Item>) -> Vec<Verb> {
    let filters = cx.query.filter.clauses().len();
    let find = Verb::new("Find", Action::Show(Over::Filter)).key(Key::F, "F");
    let find = find.count(filters).icon(Icon::Find).fills();
    let selected = cx.collection.selected_photos();
    let mut verbs = if cx.is_selecting {
        let number = beaker::watch::grouped(selected as u64);
        let (text, look) = match cx.frame {
            _ if selected == 0 => ("Cancel".into(), Look::Plain),
            // There is no room for more beside the others.
            Frame::Hand => (format!("{number} ×"), Look::Own),
            _ => (format!("{number} selected ×"), Look::Own),
        };
        vec![
            Verb::new(text, Action::Selecting(false)).look(look),
            Verb::new("All", Action::Select(all())).look(Look::Bare),
        ]
    } else {
        let select = Verb::new("Select", Action::Selecting(true)).look(Look::Bare);
        let select = (!cx.shown.photos.is_empty()).then_some(select);
        let view = Verb::new("View", Action::Show(Over::View)).look(Look::Bare);
        match cx.frame.is_desk() {
            true => {
                let near = shows_photos(cx).then_some([Verb::Space, Verb::Near]);
                let near = near.into_iter().flatten();
                Vec::from_iter([find].into_iter().chain(select).chain(near))
            }
            false => {
                let rare = [Some(view), select].into_iter().flatten();
                Vec::from_iter([find, Verb::Space].into_iter().chain(rare))
            }
        }
    };
    if !verbs.contains(&Verb::Space) {
        verbs.push(Verb::Space);
    }
    if cx.is_selecting && selected > 0 {
        let photos = collection::photos_of(cx.collection.selection.iter().copied());
        let rate = |text, stars| Verb::new(text, Action::Rate(photos.clone(), Some(stars)));
        // A phone has no room for all of them. Whoever selects species does not cull.
        if cx.frame.is_desk() || shows_photos(cx) {
            verbs.extend([rate("Reject", 1), rate("Keep", 5)]);
        }
        if cx.frame != Frame::Hand || !shows_photos(cx) {
            verbs.push(Verb::new("Collage", Action::Go(Place::Collages)));
        }
    }
    if !cx.shown.photos.is_empty() {
        verbs.push(Verb::new("Save", Action::Show(Over::Save)));
    }
    verbs
}

/// The verbs while the filters are open.
pub fn filter_verbs(cx: &Cx) -> Vec<Verb> {
    let clear = Verb::new("Clear", Action::Filter(Filter::default()));
    vec![
        clear.enabled(!cx.query.filter.is_empty()),
        Verb::Space,
        Verb::Say(count(cx.shown.photos.len(), "photo")),
        Verb::new("Done", Action::Close).look(Look::Main),
    ]
}

/// The steps before the last one, as links, for the first line on a computer.
pub fn path(ui: &mut Ui, cx: &mut Cx) {
    let Some((_, before)) = cx.nav.steps().split_last() else {
        return;
    };
    if widgets::crumb(ui, cx.nav.place.title()).clicked() {
        cx.act(Action::BackTo(0, None));
    }
    for (k, step) in before.iter().enumerate() {
        let title = match step {
            Step::Family(key) => title_of_family(cx, key),
            Step::Photo(item) | Step::OfKind(item) => cx.collection.photos[item.photo].file_name(),
            Step::Series(..) => "One series".into(),
            Step::Birds => "Choose birds".into(),
            Step::Library(shelf) => shelf.title().into(),
            Step::Background => "Background".into(),
            Step::Places => "Places for birds".into(),
            Step::End => "The end".into(),
        };
        if widgets::crumb(ui, &title).clicked() {
            cx.act(Action::BackTo(k + 1, None));
        }
    }
}

pub fn title_of_family(cx: &Cx, key: &str) -> String {
    let mut families = cx.shown.kinds.iter().filter_map(|kind| kind.family());
    let family = families.find(|family| family.scientific == key);
    family.map_or(key.into(), collection::family_title)
}

/// The top of a list: the room for the lines above it, the active filters, and notes.
pub fn heading(ui: &mut Ui, cx: &mut Cx) {
    ui.spacing_mut().item_spacing.y = 0.0;
    ui.add_space(cx.room);
    let clauses = cx.query.filter.clauses();
    // On a phone, the open filters and the "Clear" below them say it themselves.
    let is_said = !cx.frame.is_desk() && cx.nav.over == Some(Over::Filter);
    if !clauses.is_empty() && !is_said {
        widgets::row(ui, "active filters", 7.0, cx.frame.is_desk(), |row| {
            for (clause, text) in clauses {
                let text = photo::capital(&text);
                if row.item(false, |ui| widgets::word(ui, &text)).clicked() {
                    cx.act(Action::Filter(cx.query.filter.without(clause)));
                }
            }
            let clear = Button::new("Clear").look(Look::Bare);
            let clear = clear.name("Remove all filters");
            if row.item(false, |ui| clear.show(ui)).clicked() {
                cx.act(Action::Filter(Filter::default()));
            }
        });
        ui.add_space(8.0);
    }
}

/// Says why there is nothing here, or what to do next, with at most two buttons.
pub fn note(
    ui: &mut Ui,
    width: f32,
    title: &str,
    text: &str,
    buttons: Option<&mut dyn FnMut(&mut Ui)>,
) {
    ui.add_space((0.16 * ui.ctx().content_rect().height()).min(140.0));
    ui.scope(|ui| {
        ui.set_width(width.min(480.0));
        ui.spacing_mut().item_spacing.y = 6.0;
        let title = RichText::new(title).font(serif(TITLE));
        ui.add(egui::Label::new(title.line_height(Some(29.0))).wrap());
        let text = RichText::new(text).font(sans(BODY)).color(pencil());
        ui.add(egui::Label::new(text.line_height(Some(22.0))).wrap());
        if let Some(buttons) = buttons {
            ui.add_space(10.0);
            ui.horizontal(buttons);
        }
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

/// The choice between keeping and rejecting a photo.
pub fn decide(cx: &Cx, photo: usize) -> Verb {
    Verb::Decide(photo, cx.collection.decision(photo))
}

/// Whether to draw on photos what beaker found. `usual` is for whoever has not chosen.
pub fn is_marked(cx: &Cx, usual: bool) -> bool {
    cx.settings.boxes.unwrap_or(usual)
}

/// Shows or hides the boxes around birds and heads, and the other `Layers`.
pub fn toggle_boxes(cx: &Cx, usual: bool) -> Action {
    let mut settings = cx.settings.clone();
    settings.boxes = Some(!is_marked(cx, usual));
    Action::Set(Box::new(settings))
}

pub fn mark_with_key(ui: &Ui, cx: &mut Cx, usual: bool) {
    if widgets::pressed(ui, Key::B) {
        cx.act(toggle_boxes(cx, usual));
    }
}

/// Shows or hides how the animation is made.
pub fn toggle_bones(cx: &Cx) -> Action {
    let mut settings = cx.settings.clone();
    settings.shows_bones = !settings.shows_bones;
    Action::Set(Box::new(settings))
}

/// The switch for them, in the upper right corner of a large photo. It says what it will do. Returns its place.
pub fn mark_with_button(ui: &mut Ui, cx: &mut Cx, area: Rect, usual: bool) -> Rect {
    let is_on = is_marked(cx, usual);
    let place = Rect::from_min_max(
        pos2(area.center().x, area.top() + 10.0),
        pos2(area.right() - 10.0, area.top() + 54.0),
    );
    let layout = egui::Layout::right_to_left(egui::Align::Center);
    let place = place.expand(widgets::BESIDE);
    let builder = UiBuilder::new().max_rect(place).id_salt("marks");
    ui.scope_builder(builder.layout(layout), |ui| {
        let name = if is_on { "Hide marks" } else { "Show marks" };
        let button = match cx.frame.is_desk() {
            true => Button::new(name).key("B"),
            false => {
                let icon = Button::new("").icon(Some(Icon::Boxes));
                icon.wide(Some(44.0)).on(is_on)
            }
        };
        let button = button.height(44.0).name(name);
        let response = widgets::on_photo(ui, |ui| button.show(ui));
        if response.clicked() {
            cx.act(toggle_boxes(cx, usual));
        }
        response.rect
    })
    .inner
}

/// Whether it is not known yet which photos there are.
pub fn is_searching(cx: &Cx) -> bool {
    cx.collection.photos.is_empty() && cx.status.is_working()
}

/// Text in the middle of a view that has nothing else to show.
pub fn empty(ui: &mut Ui, title: &str, text: &str) {
    ui.vertical_centered(|ui| {
        ui.add_space(ui.available_height() * 0.36);
        ui.set_max_width((ui.available_width() - 32.0).min(520.0));
        ui.label(RichText::new(title).font(serif(TITLE)));
        ui.add_space(4.0);
        ui.label(RichText::new(text).color(pencil()));
    });
}

/// Whether there is a grid of photos. The list of species is one, too, until the first bird has a name: whoever has just
/// added photos wants to see that they are there.
pub fn shows_photos(cx: &Cx) -> bool {
    match cx.nav.steps().last() {
        Some(_) => false,
        None if cx.nav.place == Place::Species => {
            let has_name = |kind: &Kind| kind.name.is_some();
            !cx.shown.photos.is_empty() && !cx.shown.kinds.iter().any(has_name)
        }
        None => cx.nav.place == Place::Photos,
    }
}

/// Explains why nothing is shown, and offers the way out.
pub fn nothing(ui: &mut Ui, cx: &mut Cx) {
    let area = ui.available_rect_before_wrap();
    let margin = cx.frame.margin();
    let inner = Rect::from_min_max(area.min + vec2(margin, 0.0), area.max - vec2(margin, 0.0));
    ui.scope_builder(UiBuilder::new().max_rect(inner), |ui| {
        heading(ui, cx);
        let is_filtered = !cx.query.filter.is_empty();
        let is_gone = cx.query.within != Within::Everything;
        let (title, text) = if is_filtered && !cx.collection.photos.is_empty() {
            (
                "Nothing matches these filters",
                "Remove one of them, or all.",
            )
        } else if cx.status.is_working() && cx.status.is_fetching() && !is_gone {
            (
                "No birds yet",
                "Beaker downloads its models first. You can already look at your photos.",
            )
        } else if cx.status.is_working() && !is_gone {
            (
                "No birds yet",
                "They appear here as soon as beaker has found them.",
            )
        } else if cx.status.is_waiting() && !is_gone {
            (
                "Beaker has not looked at these photos yet",
                "It finds the birds, where their heads are, and how sharp they are.",
            )
        } else if cx.collection.photos.is_empty() {
            (
                "There are no photos here",
                "Beaker reads JPEG, PNG, WebP and TIFF files, and the previews in RAW files.",
            )
        } else if !is_gone {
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
        let mut remove = |ui: &mut Ui| {
            if Button::new("Remove all filters").show(ui).clicked() {
                cx.act(Action::Filter(Filter::default()));
            }
        };
        let remove: Option<&mut dyn FnMut(&mut Ui)> = is_filtered.then_some(&mut remove);
        note(ui, inner.width(), title, text, remove);
    });
}

/// Lays out the tiles of a list, given the width that they have. Returns the area for them, their layout, and the area for
/// the index if the list is long enough to need one.
pub fn tiles_of(
    area: Rect,
    cx: &Cx,
    has_groups: bool,
    layout: impl Fn(f32) -> Layout,
) -> (Rect, Layout, Option<Rect>) {
    let tiles = area.shrink2(vec2(cx.frame.margin(), 0.0));
    let of_all = layout(tiles.width());
    // So many screens are scrolled faster than anything is found in an index.
    let screens = if cx.frame.is_desk() { 2.0 } else { 3.0 };
    if !has_groups || of_all.height < screens * area.height() {
        return (tiles, of_all, None);
    }
    let index = Rect::from_min_max(
        area.min + vec2(0.0, cx.room),
        area.max - vec2(0.0, cx.foot + 8.0),
    );
    if !cx.frame.is_desk() {
        // It lies on the tiles, and only while they are scrolled.
        return (tiles, of_all, Some(index));
    }
    let tiles = tiles.with_max_x(area.right() - INDEX - 24.0);
    let index = index.with_min_x(area.right() - INDEX);
    // It does not go up and down with what is above the first line.
    let index = (cx.scrolled >= cx.above).then_some(index);
    (tiles, layout(tiles.width()), index)
}

/// Text at both ends of a line, for drawers and sheets.
pub fn ends(ui: &mut Ui, left: RichText, right: RichText) {
    ui.horizontal(|ui| {
        ui.label(left);
        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
            ui.label(right)
        });
    });
}
