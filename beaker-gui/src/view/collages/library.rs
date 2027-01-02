//! All backgrounds or all decorations at once, in groups and with large pictures, and where each of them comes from. The
//! panels show a few of them and the way to this page.

use std::cell::Cell;
use std::collections::BTreeMap;

use beaker::collage::{backdrop, decor, Credit, Decoration, Scenery};
use beaker_animation::scene::Stage;
use egui::epaint::RectShape;
use egui::{
    pos2, vec2, Align2, Color32, Context, OpenUrl, Painter, Pos2, Rect, Role, Sense, Stroke,
    StrokeKind, TextureHandle, Ui, UiBuilder, Vec2, WidgetInfo,
};

use super::backdrops::{background, part, texture, DECORATIONS, SMALL_ONES};
use super::decorations::turning;
use super::panels::{size_of_swatch, swatch, title, RADIO};
use super::Collages;
use crate::collage::Paper;
use crate::examples;
use crate::frame::{within, Frame};
use crate::nav::{Over, Place, Step};
use crate::sheets::{say, Sheet};
use crate::style::{blue, field, hair, ink, medium, pencil, sans, serif, BODY, NAME, SMALL};
use crate::tiles::Picture;
use crate::view::{Action, Cx};
use crate::widgets::{self, row, Button, Icon};

/// How many a panel shows, and how many of one's own photos. Beside a scene, these are among the few.
const FEW: usize = 7;
const OWN: usize = 3;
/// The width of the button in a panel that leads to all of them.
const ALL: f32 = 64.0;
/// The space between the pictures on the page, and the line with a name below each.
const GAP: f32 = 8.0;
const LINE: f32 = 22.0;
/// The space for two lines about what is chosen.
const ABOUT: f32 = 46.0;
/// If the birds cover more of the background than this, one sees too little of it behind them.
const MOST_COVERED: f32 = 0.5;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Shelf {
    Backgrounds,
    Decorations,
    /// The backgrounds in which birds can move.
    Scenes,
}

impl Shelf {
    pub fn title(self) -> &'static str {
        match self {
            Self::Backgrounds | Self::Scenes => "Backgrounds",
            Self::Decorations => "Decorations",
        }
    }

    /// Its name in an address.
    pub fn word(self) -> &'static str {
        match self {
            Self::Backgrounds => "backgrounds",
            Self::Decorations => "decorations",
            Self::Scenes => "scenes",
        }
    }

    fn count(self) -> usize {
        match self {
            Self::Backgrounds => Scenery::ALL.len(),
            Self::Decorations => Decoration::ALL.len(),
            Self::Scenes => Stage::sceneries().count(),
        }
    }
}

/// The part of the library that the page shows.
pub fn shelf(cx: &Cx) -> Option<Shelf> {
    match cx.nav.steps() {
        [Step::Library(shelf)] => Some(*shelf),
        _ => None,
    }
}

/// Something in the library.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum What {
    Background(Scenery),
    Decoration(Decoration),
}

impl What {
    fn all() -> impl Iterator<Item = Self> {
        let backgrounds = Scenery::ALL.iter().copied().map(Self::Background);
        backgrounds.chain(Decoration::ALL.iter().copied().map(Self::Decoration))
    }

    pub fn credit(self) -> Credit {
        match self {
            Self::Background(scenery) => scenery.credit(),
            Self::Decoration(decoration) => decoration.credit(),
        }
    }

    /// Its name for people.
    pub fn title(self) -> String {
        let credit = self.credit();
        match credit.short {
            Some(short) => short.into(),
            None => title(&credit.name),
        }
    }

    /// Its name in the library, and in an address.
    pub fn name(self) -> &'static str {
        match self {
            Self::Background(scenery) => scenery.name(),
            Self::Decoration(decoration) => decoration.name(),
        }
    }

    pub fn of_name(name: &str) -> Option<Self> {
        Self::all().find(|what| what.name() == name)
    }

    /// The name of its small file.
    fn file(self) -> String {
        match self {
            Self::Background(scenery) => format!("{SMALL_ONES}{}", scenery.name()),
            Self::Decoration(one) => format!("{DECORATIONS}{SMALL_ONES}{}", one.name()),
        }
    }

    fn group(self) -> &'static str {
        match self {
            Self::Background(scenery) => scenery.origin().group.name(),
            Self::Decoration(decoration) => decoration.origin().group.name(),
        }
    }

    fn role(self) -> Role {
        match self {
            Self::Background(_) => Role::RadioButton,
            Self::Decoration(_) => Role::CheckBox,
        }
    }

    /// Its small picture, once the file is there.
    fn picture(self, ctx: &Context) -> Option<TextureHandle> {
        let file = self.file();
        let picture = examples::picture(&background(&file)?)?.into_rgba8();
        Some(texture(ctx, &file, &picture))
    }

    /// The colors until the picture is there. For decorations, it is a smaller picture if the panel has loaded it.
    fn before(self, painter: &Painter, place: Rect, previews: Option<&TextureHandle>) {
        match self {
            Self::Background(scenery) => {
                let [r, g, b] = scenery.origin().color;
                painter.rect_filled(place, 6.0, Color32::from_rgb(r, g, b));
            }
            Self::Decoration(decoration) => {
                painter.rect_filled(place, 6.0, field());
                if let Some(previews) = previews {
                    let (number, all) = (decoration as usize, Decoration::ALL.len());
                    let part = part(number, all, decor::PREVIEWS_ACROSS);
                    painter.image(previews.id(), place.shrink(3.0), part, Color32::WHITE);
                }
            }
        }
    }

    fn paint(self, painter: &Painter, place: Rect, picture: &TextureHandle, opacity: f32) {
        let (color, shape) = (
            Color32::WHITE.gamma_multiply(opacity),
            picture.resolution_vec2(),
        );
        match self {
            Self::Background(scenery) => {
                let [x, y] = scenery.origin().focus;
                let part = filling(shape, pos2(x, y), place);
                let shape = RectShape::filled(place, 6.0, color);
                painter.add(shape.with_texture(picture.id(), part));
            }
            Self::Decoration(_) => {
                if opacity == 1.0 {
                    painter.rect_filled(place, 6.0, field());
                }
                // As large as in the smaller picture.
                let room = place.shrink(3.0).size() * (1.0 - 8.0 / 120.0);
                let size = shape * (room / shape).min_elem();
                let place = Rect::from_center_size(place.center(), size);
                let whole = Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0));
                painter.image(picture.id(), place, whole, color);
            }
        }
    }
}

/// The part of a picture that fills a place of another shape, as behind the birds.
fn filling(picture: Vec2, focus: Pos2, place: Rect) -> Rect {
    let size = place.size() / (place.size() / picture).max_elem() / picture;
    let corner = |focus: f32, size: f32| (focus - size / 2.0).clamp(0.0, (1.0 - size).max(0.0));
    let corner = pos2(corner(focus.x, size.x), corner(focus.y, size.y));
    Rect::from_min_size(corner, size)
}

/// The page while it is open. What it shows was decided when it was opened, so that nothing moves under the finger.
struct Page {
    shelf: Shelf,
    /// From the one that suits the birds best.
    suiting: Vec<What>,
    /// Whether the birds are in front of the backgrounds.
    has_birds: bool,
    /// Where the groups begin, and where the list is scrolled to.
    tops: Vec<f32>,
    top: f32,
    goal: Option<f32>,
}

#[derive(Default)]
pub struct Library {
    page: Option<Page>,
    small: BTreeMap<What, TextureHandle>,
    /// In the panels: what was chosen here and is not one of the few.
    guests: [Vec<What>; 3],
    /// The person's own photos that were behind the birds, by their numbers, from the last one.
    pub own: Vec<u32>,
}

impl Library {
    pub fn is_open(&self) -> bool {
        self.page.is_some()
    }

    /// Somebody has put their own photo behind the birds.
    pub fn know(&mut self, photo: u32) {
        self.own.retain(|own| *own != photo);
        self.own.insert(0, photo);
        self.own.truncate(OWN);
    }

    /// The page was left.
    pub fn close(&mut self) {
        if self.page.take().is_some() {
            self.small.clear();
        }
    }

    /// The small picture of something in sight. In each frame, at most one is decoded.
    fn picture(&mut self, ctx: &Context, what: What, may_load: &mut bool) -> Option<TextureHandle> {
        if *may_load && !self.small.contains_key(&what) {
            if let Some(picture) = what.picture(ctx) {
                self.small.insert(what, picture);
                *may_load = false;
                ctx.request_repaint();
            }
        }
        self.small.get(&what).cloned()
    }
}

/// The longest text about who made something that fits into this width. The license is left out first.
fn by(credit: &Credit, fits: impl Fn(&str) -> bool) -> String {
    let all = credit.by();
    if fits(&all) {
        return all;
    }
    let maker = Credit {
        license: None,
        ..credit.clone()
    };
    maker.by()
}

/// What is chosen and who made it, in one line or in two, with the way to more about it.
fn about(ui: &mut Ui, cx: &mut Cx, what: What, is_beakers: bool, has_two: bool) {
    let credit = what.credit();
    let width = ui.available_width();
    let height = if has_two {
        ABOUT
    } else {
        widgets::touch_height(ui).min(28.0)
    };
    let (rect, response) = ui.allocate_exact_size(vec2(width, height), Sense::click());
    let painter = ui.painter();
    let lead = if is_beakers { "Auto: " } else { "" };
    let more = painter.layout_no_wrap("About".into(), sans(SMALL), ink());
    let room = width - more.size().x - 12.0;
    let small = |text: &str| painter.layout_no_wrap(text.into(), sans(SMALL), pencil());
    let fits = |text: &str| small(text).size().x <= room;
    let title = match what {
        What::Background(_) if credit.is_photo() => what.title(),
        What::Background(_) => credit.title.clone().unwrap_or_default().into(),
        What::Decoration(_) => what.title(),
    };
    let y = if has_two {
        let text = format!("{lead}{title}");
        let first = widgets::elided(painter, &text, medium(BODY), ink(), width);
        let second = by(&credit, fits);
        let second = widgets::elided(painter, &second, sans(SMALL), pencil(), room);
        painter.galley(rect.min + vec2(0.0, 1.0), first, ink());
        painter.galley(rect.min + vec2(0.0, 24.0), second, pencil());
        rect.top() + 24.0
    } else {
        let with = |by: &str| match credit.is_photo() {
            true => format!("{lead}{by}"),
            false => format!("{lead}{title}, {by}"),
        };
        let text = with(&by(&credit, |by| fits(&with(by))));
        let text = widgets::elided(painter, &text, sans(SMALL), pencil(), room);
        let y = rect.center().y - text.size().y / 2.0;
        painter.galley(pos2(rect.left(), y), text, pencil());
        y
    };
    let at = pos2(rect.right() - more.size().x, y);
    let under = at.y + more.size().y;
    painter.galley(at, more, ink());
    widgets::line(painter, at.x, rect.right(), under, ink());
    widgets::focus_ring(ui, &response, rect);
    let name = format!("About {}", what.title());
    response.widget_info(|| WidgetInfo::labeled(Role::Button, true, &name));
    let response = response.on_hover_cursor(egui::CursorIcon::PointingHand);
    if response.clicked() {
        cx.act(Action::Show(Over::About(what)));
    }
}

impl Collages {
    /// The person's own photo behind the birds.
    fn own_photo(&self, shelf: Shelf) -> Option<u32> {
        match (shelf, self.choice.recipe.paper) {
            (Shelf::Scenes, _) => self.choice.background,
            (Shelf::Backgrounds, Paper::Photo(photo)) => Some(photo),
            _ => None,
        }
    }

    /// Those that the panel offers.
    fn own_photos(&self, shelf: Shelf) -> Vec<u32> {
        let now = self.own_photo(shelf);
        let mut own = self.library.own.clone();
        match shelf {
            Shelf::Backgrounds => {}
            Shelf::Decorations => own.clear(),
            // Somebody has said where birds have a place in them.
            Shelf::Scenes => own.retain(|photo| self.choice.bands.contains_key(photo)),
        }
        if let Some(now) = now.filter(|now| !own.contains(now)) {
            own.insert(0, now);
            own.truncate(OWN);
        }
        own
    }

    /// A line about it, if it is there.
    fn about_own(&self, ui: &mut Ui, cx: &Cx, shelf: Shelf) -> bool {
        let Some(photo) = self.own_photo(shelf) else {
            return false;
        };
        let photo = &cx.collection.photos[self.cast.item(photo).photo];
        super::quiet(ui, &format!("Your photo {}", photo.file_name()));
        true
    }

    /// What is in the picture, and whether beaker chose it. The last one is that of which the panel speaks.
    fn taken(&self, shelf: Shelf) -> Vec<(What, bool)> {
        match shelf {
            Shelf::Backgrounds => match self.choice.recipe.behind(self.kind()) {
                Paper::Picture(scenery) => {
                    let is_beakers = self.choice.recipe.paper == Paper::Auto;
                    vec![(What::Background(scenery), is_beakers)]
                }
                _ => Vec::new(),
            },
            Shelf::Scenes => {
                let chosen = self.choice.recipe.motion.scenery;
                let there = chosen.or(self.scenes.scenery());
                let there = there.filter(|_| self.choice.background.is_none());
                let there = there.map(|scenery| (What::Background(scenery), chosen.is_none()));
                Vec::from_iter(there)
            }
            Shelf::Decorations => {
                let mut all = Vec::from_iter(&self.choice.decorations);
                all.sort_by_key(|one| Some(one.number) == self.held);
                let all = all.into_iter();
                all.map(|one| (What::Decoration(one.what), one.is_optional))
                    .collect()
            }
        }
    }

    /// Puts something into the picture. The same once more takes it away.
    fn take(&mut self, shelf: Shelf, what: What) {
        match what {
            What::Background(scenery) if shelf == Shelf::Scenes => {
                let now = self.choice.recipe.motion.scenery;
                let is_there = now == Some(scenery) && self.choice.background.is_none();
                self.put_behind_scene(None, (!is_there).then_some(scenery));
            }
            What::Background(scenery) => {
                let paper = match self.choice.recipe.paper {
                    Paper::Picture(now) if now == scenery => Paper::Auto,
                    _ => Paper::Picture(scenery),
                };
                let kind = self.kind();
                self.commit(|choice| choice.recipe.take_paper(Some(paper), kind));
            }
            What::Decoration(decoration) => {
                self.toggle(decoration);
                // Nothing is held on this page.
                if self.library.is_open() {
                    self.held = None;
                }
            }
        }
    }

    /// Without both, beaker chooses a picture.
    fn put_behind_scene(&mut self, photo: Option<u32>, scenery: Option<Scenery>) {
        self.commit(|choice| {
            choice.background = photo;
            choice.recipe.motion.scenery = scenery;
        });
    }

    /// Everything, from what suits the birds best. The order is made once and stays, until `decide` takes other birds. For scenes,
    /// it can be another one at the next visit of the page, and it is empty until the first scene is there.
    fn suiting_things(&mut self, cx: &Cx, shelf: Shelf) -> Vec<What> {
        match shelf {
            Shelf::Backgrounds => {
                if self.sceneries.is_empty() {
                    self.sceneries = self.suiting_sceneries();
                }
                let all = self.sceneries.iter().copied();
                all.map(What::Background).collect()
            }
            Shelf::Scenes => {
                let all = self.scenes.suiting(cx.visit).iter().copied();
                all.map(What::Background).collect()
            }
            Shelf::Decorations => {
                let scenery = self.surroundings().1;
                if self.offered.is_empty() || self.offered_on != scenery {
                    (self.offered, self.offered_on) = (self.suiting(), scenery);
                }
                let all = self.offered.iter().copied();
                all.map(What::Decoration).collect()
            }
        }
    }

    /// The row in a panel: a few that suit the birds, and the way to all of them. Below it, if there is room, a line about the
    /// one that is chosen.
    pub fn few(&mut self, ui: &mut Ui, cx: &mut Cx, shelf: Shelf, side: f32, has_line: bool) {
        let (is_desk, is_scene) = (cx.frame.is_desk(), shelf == Shelf::Scenes);
        let mut few = self.suiting_things(cx, shelf);
        let is_known = !few.is_empty();
        let own = self.own_photos(shelf);
        let most = if is_scene { FEW - own.len() } else { FEW };
        few.truncate(most);
        let mut taken = self.taken(shelf);
        if is_scene {
            // For a picture that beaker has chosen, "Auto" is marked.
            taken.retain(|(_, is_beakers)| !is_beakers);
        }
        let guests = &mut self.library.guests[shelf as usize];
        guests.retain(|guest| !few.contains(guest));
        for (what, _) in &taken {
            if !few.contains(what) && !guests.contains(what) {
                guests.insert(0, *what);
            }
        }
        // A background takes the place of the last one. Decorations stay, so that one can put them back.
        match shelf {
            Shelf::Decorations => guests.truncate(taken.len().max(3)),
            Shelf::Backgrounds | Shelf::Scenes => {
                guests.truncate(1);
                few.truncate(most - guests.len());
            }
        }
        few.splice(0..0, guests.iter().copied());
        // On a computer, all panels are in one column, and this one may be below the edge.
        let place = Rect::everything_below(ui.cursor().top());
        let previews = match ui.is_rect_visible(place) {
            true => match shelf {
                Shelf::Backgrounds | Shelf::Scenes => self.backdrops.previews(ui.ctx()),
                Shelf::Decorations => self.decor.previews(ui.ctx()),
            }
            .cloned(),
            false => None,
        };
        let (mut chosen, is_opened) = (None, Cell::new(false));
        let (mut photo, mut is_choosing, mut is_auto) = (None, false, false);
        let own = self.own_backgrounds(ui, cx, side, own.into_iter());
        let now = self.own_photo(shelf);
        let all = format!("All {}", shelf.count());
        // On a computer, it has a place in the grid of a scene.
        let wide = if is_desk && is_scene { side } else { ALL };
        let tile = |ui: &mut Ui, what: What| {
            let is_in = taken.iter().any(|(one, _)| *one == what);
            let is_coming = matches!(what, What::Decoration(one) if is_in && !self.decor.has(one));
            let paint = |painter: &Painter, place: Rect| match (what, &previews) {
                (What::Background(scenery), Some(previews)) => {
                    let (number, all) = (scenery as usize, Scenery::ALL.len());
                    let part = part(number, all, backdrop::PREVIEWS_ACROSS);
                    let shape = RectShape::filled(place, 6.0, Color32::WHITE);
                    painter.add(shape.with_texture(previews.id(), part));
                }
                _ => {
                    what.before(painter, place, previews.as_ref());
                    if is_coming {
                        let pale = field().gamma_multiply(0.7);
                        painter.rect_filled(place, 6.0, pale);
                        turning(painter, place.center());
                    }
                }
            };
            swatch(ui, &what.title(), side, what.role(), is_in, paint)
        };
        let mut tiles = |ui: &mut Ui| {
            let gap = if is_desk && is_scene { 0.0 } else { 4.0 };
            row(ui, ("few", shelf), gap, is_desk, |row| {
                if is_scene {
                    let is_now = now.is_none() && taken.is_empty();
                    let paint = |painter: &Painter, place: Rect| {
                        painter.rect_filled(place, 6.0, field());
                        let (middle, font) = (Align2::CENTER_CENTER, medium(12.0));
                        painter.text(place.center(), middle, "Auto", font, ink());
                    };
                    is_auto = row.item(is_now, |ui| swatch(ui, "Auto", side, RADIO, is_now, paint));
                }
                for (number, name, picture) in &own {
                    let is_in = now == Some(*number);
                    let paint = |painter: &Painter, place: Rect| {
                        painter.rect_filled(place, 6.0, field());
                        if let Some(Picture { texture, uv }) = *picture {
                            let picture = RectShape::filled(place, 6.0, Color32::WHITE);
                            painter.add(picture.with_texture(texture, uv));
                        }
                    };
                    let role = Role::RadioButton;
                    if row.item(is_in, |ui| swatch(ui, name, side, role, is_in, paint)) {
                        photo = Some(*number);
                    }
                }
                if shelf != Shelf::Decorations {
                    is_choosing = row.item(false, |ui| your_photo(ui, side));
                }
                for &what in &few {
                    let is_in = taken.iter().any(|(one, _)| *one == what);
                    if row.item(is_in, |ui| tile(ui, what)) {
                        chosen = Some(what);
                    }
                }
                // They have their places before beaker knows which ones suit the birds.
                for _ in few.len()..if is_known { 0 } else { most } {
                    row.item(false, |ui| {
                        let (_, place) = ui.allocate_space(size_of_swatch(ui, side));
                        let place =
                            Rect::from_center_size(place.center(), Vec2::splat(place.width()));
                        ui.painter().rect_filled(place.shrink(4.0), 6.0, field());
                    });
                }
                if is_desk {
                    is_opened.set(row.item(false, |ui| all_of_them(ui, &all, vec2(wide, side))));
                }
            });
        };
        if is_desk {
            tiles(ui);
        } else {
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                let width = ui.available_width() - ALL - 6.0;
                ui.allocate_ui(vec2(width, side), tiles);
                is_opened.set(all_of_them(ui, &all, vec2(ALL, side)));
            });
        }
        if let Some(what) = chosen {
            self.take(shelf, what);
        }
        if is_auto {
            self.put_behind_scene(None, None);
        }
        // The same once more takes it away.
        if let Some(photo) = photo.filter(|_| is_scene) {
            self.put_behind_scene((now != Some(photo)).then_some(photo), None);
        } else if let Some(photo) = photo {
            let paper = Paper::Photo(photo);
            let paper = if now == Some(photo) {
                Paper::Auto
            } else {
                paper
            };
            let kind = self.kind();
            self.commit(|choice| choice.recipe.take_paper(Some(paper), kind));
        }
        if is_choosing {
            cx.act(Action::Enter(Step::Background));
        }
        if is_opened.get() {
            cx.act(Action::Enter(Step::Library(shelf)));
        }
        if has_line {
            // The line has its place also while nothing is chosen.
            let (mut place, width) = (ui.cursor(), ui.available_width());
            place.set_width(width);
            place.set_height(widgets::touch_height(ui).min(28.0));
            ui.allocate_space(place.size());
            let builder = UiBuilder::new().max_rect(place).id_salt(("about", shelf));
            ui.scope_builder(builder, |ui| {
                if let Some((what, is_beakers)) = self.taken(shelf).last() {
                    about(ui, cx, *what, *is_beakers, false);
                } else {
                    self.about_own(ui, cx, shelf);
                }
            });
        }
    }

    /// The page with all of them, beside the collage or below it. Where the collage is large, the pictures of the backgrounds
    /// are plain, and where it is small, they have the birds in front of them.
    pub fn library_page(&mut self, ui: &mut Ui, cx: &mut Cx, shelf: Shelf, area: Rect) {
        let has_scene = cx.nav.place == Place::Animation && self.animated().has_ground();
        if shelf == Shelf::Scenes && !has_scene {
            // An address or Undo has led here, where there is no scene.
            return cx.act(Action::Up);
        }
        let is_small = cx.frame == Frame::Hand && shelf != Shelf::Decorations;
        if self
            .library
            .page
            .as_ref()
            .is_none_or(|page| page.shelf != shelf)
        {
            self.library.close();
            let covered = || self.stage.covered(&self.cast.birds);
            let has_birds = is_small && shelf == Shelf::Backgrounds && covered() <= MOST_COVERED;
            self.library.page = Some(Page {
                shelf,
                suiting: self.suiting_things(cx, shelf),
                has_birds,
                tops: Vec::new(),
                top: 0.0,
                goal: None,
            });
        }
        if let Some(mut page) = self.library.page.take() {
            if page.suiting.is_empty() {
                // Somebody has opened this address, and the first scene was not there yet.
                page.suiting = self.suiting_things(cx, shelf);
            }
            self.library.page = Some(page);
        }
        let [wide, high] = self.format(cx.frame).size(self.screen);
        let shape = wide as f32 / high as f32;
        let margin = cx.frame.margin();
        // The canvas comes before the list: what is touched there is ordered in the next frame, when its file is known.
        match cx.frame {
            Frame::Hand if is_small => {
                let bar = area.with_min_y(area.bottom() - 104.0);
                let inner = bar.shrink2(vec2(margin, 8.0));
                let small = inner.with_max_x(inner.left() + 0.4 * inner.width());
                let canvas = self.canvas_beside(ui, cx, shelf, small, Align2::LEFT_CENTER);
                // Too small for changing anything in it, so it leads back to the large one.
                let back = ui.interact(canvas, ui.scope_id().with("back"), Sense::click());
                let name = match shelf {
                    Shelf::Scenes => "Back to the scene",
                    _ => "Back to the collage",
                };
                back.widget_info(|| WidgetInfo::labeled(Role::Button, true, name));
                if back.clicked() {
                    cx.act(Action::Up);
                }
                widgets::line(ui.painter(), area.left(), area.right(), bar.top(), hair());
                let text = inner.with_min_x(canvas.right() + 12.0);
                let size = vec2(text.width(), ABOUT);
                self.about_taken(ui, cx, shelf, Rect::from_center_size(text.center(), size));
                let across = if shape < 0.9 { 3 } else { 2 };
                self.groups_in(ui, cx, area.with_max_y(bar.top()), across, shape);
            }
            Frame::Hand => {
                let width = area.width() - 2.0 * margin;
                let high = (width / shape).min(0.4 * area.height());
                let top = Rect::from_min_size(area.min + vec2(margin, 4.0), vec2(width, high));
                let canvas = self.canvas_beside(ui, cx, shelf, top, Align2::CENTER_CENTER);
                let about = pos2(top.left(), canvas.bottom() + 8.0);
                let about = Rect::from_min_size(about, vec2(width, ABOUT));
                self.about_taken(ui, cx, shelf, about);
                self.groups_in(ui, cx, area.with_min_y(about.bottom()), 3, shape);
            }
            Frame::Side | Frame::Desk => {
                let wide = match cx.frame {
                    Frame::Desk => (0.46 * area.width()).clamp(360.0, 640.0),
                    _ => 0.58 * area.width(),
                };
                let list = area.with_min_x(area.right() - wide);
                let left = area.with_max_x(list.left());
                let left = left.shrink2(vec2(margin, 8.0));
                let left = left.with_max_x(list.left() - 12.0);
                let room = left.with_max_y(left.bottom() - ABOUT - 12.0);
                let canvas = self.canvas_beside(ui, cx, shelf, room, Align2::CENTER_CENTER);
                let about = pos2(left.left(), canvas.bottom() + 12.0);
                let about = Rect::from_min_size(about, vec2(left.width(), ABOUT));
                self.about_taken(ui, cx, shelf, about);
                let across = match shelf {
                    Shelf::Decorations if wide > 400.0 => 4,
                    _ => 3,
                };
                self.groups_in(ui, cx, list, across, shape);
            }
        }
    }

    /// The collage or the scene beside the list.
    fn canvas_beside(
        &mut self,
        ui: &mut Ui,
        cx: &mut Cx,
        shelf: Shelf,
        area: Rect,
        align: Align2,
    ) -> Rect {
        if shelf != Shelf::Scenes {
            return self.small_canvas(ui, cx, area, align);
        }
        let canvas = self.fitted(cx, area, align);
        self.show_scene(ui, cx, canvas);
        canvas
    }

    fn about_taken(&mut self, ui: &mut Ui, cx: &mut Cx, shelf: Shelf, area: Rect) {
        let taken = self.taken(shelf).last().copied();
        let missing = match shelf {
            Shelf::Backgrounds => self.backdrops.is_missing(),
            Shelf::Scenes => self.scenes.is_stage_missing(),
            Shelf::Decorations => {
                let all = self.choice.decorations.iter().map(|one| one.what);
                self.decor.is_missing(&Vec::from_iter(all))
            }
        };
        within(ui, area, "about", |ui| match taken {
            Some(_) if missing => super::quiet(ui, "The picture did not load. Trying again…"),
            Some(_) if shelf == Shelf::Scenes && self.scenes.is_empty() => {
                super::quiet(ui, "No bird has a place here.");
            }
            Some((what, is_beakers)) => about(ui, cx, what, is_beakers, true),
            None if self.about_own(ui, cx, shelf) => {}
            None => {
                let touch = if cx.frame.is_desk() { "Click" } else { "Touch" };
                let end = match shelf {
                    Shelf::Backgrounds | Shelf::Scenes => "a picture to put it behind the birds.",
                    Shelf::Decorations => "something to put it into the picture.",
                };
                super::quiet(ui, &format!("{touch} {end}"));
            }
        });
    }

    /// Buttons that lead to the groups, and the groups below them.
    fn groups_in(&mut self, ui: &mut Ui, cx: &mut Cx, area: Rect, across: usize, shape: f32) {
        let Some(mut page) = self.library.page.take() else {
            return;
        };
        let (shelf, margin) = (page.shelf, cx.frame.margin());
        let groups = groups(&page, across);
        let (head, list) = area.split_top_bottom_at_y(area.top() + 50.0);
        // A little too far is still at the beginning of a group.
        let now = page.tops.iter().rposition(|top| *top <= page.top + 24.0);
        let buttons = head.shrink2(vec2(margin, 5.0));
        ui.scope_builder(UiBuilder::new().max_rect(buttons), |ui| {
            row(ui, ("groups", shelf), 6.0, false, |row| {
                let height = widgets::touch_height(row.ui).min(40.0);
                if shelf != Shelf::Decorations {
                    let button = Button::new("Your photos").icon(Some(Icon::Photos));
                    let button = button.height(height).font(sans(BODY));
                    if row.item(false, |ui| button.show(ui)).clicked() {
                        cx.act(Action::Enter(Step::Background));
                    }
                }
                for (k, (name, _)) in groups.iter().enumerate() {
                    let is_now = now.unwrap_or(0) == k;
                    let button = Button::new(name).on(is_now).height(height);
                    let button = button.font(sans(BODY));
                    if row.item(is_now, |ui| button.show(ui)).clicked() {
                        page.goal = page.tops.get(k).copied();
                    }
                }
            });
        });
        widgets::line(ui.painter(), area.left(), area.right(), list.top(), hair());
        let goal = page.goal.take();
        let mut chosen = None;
        within(ui, list.with_min_y(list.top() + 1.0), "library", |ui| {
            let name = format!("library {shelf:?}");
            widgets::scroll(ui, &name, goal, false, |ui, view| {
                page.top = view.top();
                let margin = egui::Margin::symmetric(margin as i8, 3);
                egui::Frame::NONE.inner_margin(margin).show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 0.0;
                    (page.tops, chosen) = self.groups(ui, &page, groups, across, shape);
                });
            });
        });
        self.library.page = Some(page);
        if let Some(what) = chosen {
            self.take(shelf, what);
        }
    }

    /// Returns where the groups begin, and what was touched.
    fn groups(
        &mut self,
        ui: &mut Ui,
        page: &Page,
        groups: Vec<(String, Vec<What>)>,
        across: usize,
        shape: f32,
    ) -> (Vec<f32>, Option<What>) {
        let width = (ui.available_width() - GAP * (across - 1) as f32) / across as f32;
        let width = width.floor();
        let shape = match page.shelf {
            Shelf::Decorations => 1.0,
            Shelf::Backgrounds if page.has_birds => shape.clamp(0.8, 1.5),
            Shelf::Backgrounds | Shelf::Scenes => 1.5,
        };
        let size = vec2(width, (width / shape).round());
        let taken = self.taken(page.shelf);
        let previews = match page.shelf {
            Shelf::Backgrounds | Shelf::Scenes => None,
            Shelf::Decorations => self.decor.previews(ui.ctx()).cloned(),
        };
        let (start, mut may_load) = (ui.cursor().top(), true);
        let (mut tops, mut chosen) = (Vec::new(), None);
        for (number, (name, all)) in groups.into_iter().enumerate() {
            tops.push(ui.cursor().top() - start);
            ui.add_space(if number == 0 { 4.0 } else { 10.0 });
            ui.label(egui::RichText::new(name).font(serif(NAME)).color(ink()));
            ui.add_space(6.0);
            for line in all.chunks(across) {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = GAP;
                    for &what in line {
                        let is_in = taken.iter().find(|(one, _)| *one == what);
                        let (rect, response) =
                            ui.allocate_exact_size(size + vec2(0.0, LINE), Sense::click());
                        let place = rect.with_max_y(rect.top() + size.y);
                        if ui.is_rect_visible(rect) {
                            let small = self.library.picture(ui.ctx(), what, &mut may_load);
                            let is_there = ui
                                .ctx()
                                .animate_bool(response.id.with("small"), small.is_some());
                            let painter = ui.painter();
                            if is_there < 1.0 {
                                what.before(painter, place, previews.as_ref());
                            }
                            if let Some(small) = small {
                                what.paint(painter, place, &small, is_there);
                            }
                            if page.has_birds {
                                let clip = place.intersect(painter.clip_rect());
                                let painter = painter.with_clip_rect(clip);
                                self.stage.paint_small(&painter, place);
                            }
                            let is_coming =
                                matches!(what, What::Decoration(one) if !self.decor.has(one));
                            if is_in.is_some() && is_coming {
                                turning(painter, place.center());
                            }
                            edge(painter, place, is_in.is_some());
                            let is_beakers = is_in.is_some_and(|(_, is_beakers)| *is_beakers);
                            let note = if is_beakers { "Auto" } else { "" };
                            caption(painter, rect.with_min_y(place.bottom()), what, note);
                        }
                        if response.gained_focus() {
                            ui.scroll_to_rect(rect.expand(GAP), None);
                        }
                        widgets::focus_ring(ui, &response, rect);
                        let name = format!("{}: {}", what.title(), what.credit());
                        response.widget_info(|| {
                            WidgetInfo::selected(what.role(), true, is_in.is_some(), &name)
                        });
                        if response.clicked() {
                            chosen = Some(what);
                        }
                    }
                });
                ui.add_space(8.0);
            }
        }
        ui.add_space(20.0);
        (tops, chosen)
    }
}

/// The names of the groups and what is in them: first what suits the birds, which is in its own group, too.
fn groups(page: &Page, across: usize) -> Vec<(String, Vec<What>)> {
    let rows = (page.suiting.len() / 24).clamp(1, 2);
    let best = Vec::from_iter(page.suiting.iter().copied().take(rows * across));
    let mut groups = vec![("For these birds".to_string(), best)];
    let names = match page.shelf {
        Shelf::Backgrounds | Shelf::Scenes => {
            backdrop::Group::ALL.map(backdrop::Group::name).to_vec()
        }
        Shelf::Decorations => decor::Group::ALL.map(decor::Group::name).to_vec(),
    };
    for name in names {
        let all = What::all().filter(|what| page.suiting.contains(what) && what.group() == name);
        let all = Vec::from_iter(all);
        if !all.is_empty() {
            groups.push((title(name), all));
        }
    }
    groups
}

fn edge(painter: &Painter, place: Rect, is_in: bool) {
    let line = Stroke::new(1.0_f32, hair());
    painter.rect_stroke(place, 6.0, line, StrokeKind::Inside);
    if is_in {
        let ring = Stroke::new(3.0_f32, blue());
        painter.rect_stroke(place, 6.0, ring, StrokeKind::Outside);
    }
}

fn caption(painter: &Painter, place: Rect, what: What, note: &str) {
    let note = painter.layout_no_wrap(note.into(), sans(SMALL), pencil());
    let room = place.width() - note.size().x - 4.0;
    let name = widgets::elided(painter, &what.title(), sans(SMALL), ink(), room);
    let y = place.top() + 3.0;
    painter.galley(pos2(place.left(), y), name, ink());
    painter.galley(pos2(place.right() - note.size().x, y), note, pencil());
}

/// The way to the person's photos, as large as the pictures beside it.
fn your_photo(ui: &mut Ui, side: f32) -> bool {
    let paint = |painter: &Painter, place: Rect| {
        painter.rect_filled(place, 6.0, field());
        let has_text = place.height() >= 44.0;
        let up = if has_text { 7.0 } else { 0.0 };
        Icon::Photos.paint(painter, place.center() - vec2(0.0, up), ink(), false);
        if has_text {
            let at = place.center_bottom() - vec2(0.0, 3.0);
            painter.text(at, Align2::CENTER_BOTTOM, "Yours", medium(11.0), ink());
        }
    };
    swatch(ui, "Your photo", side, Role::Button, false, paint)
}

fn all_of_them(ui: &mut Ui, text: &str, size: Vec2) -> bool {
    let size = vec2(size.x, widgets::touch_height(ui).max(size.y));
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let place = rect.shrink2(vec2(0.0, 4.0));
    let fill = if response.hovered() { hair() } else { field() };
    ui.painter().rect_filled(place, 6.0, fill);
    let middle = Align2::CENTER_CENTER;
    ui.painter()
        .text(place.center(), middle, text, medium(BODY), ink());
    widgets::focus_ring(ui, &response, rect);
    response.widget_info(|| WidgetInfo::labeled(Role::Button, true, text));
    response.clicked()
}

/// The sheet about one picture.
#[derive(Default)]
pub struct About {
    picture: Option<(What, TextureHandle)>,
}

impl Sheet for About {
    fn title(&self, cx: &Cx) -> String {
        match cx.nav.over {
            Some(Over::About(what)) => what.title(),
            _ => String::new(),
        }
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let Some(Over::About(what)) = cx.nav.over else {
            return;
        };
        let credit = what.credit();
        if self.picture.as_ref().is_none_or(|(of, _)| *of != what) {
            self.picture = what.picture(ui.ctx()).map(|picture| (what, picture));
        }
        // It has its place before it is there.
        let size = vec2(ui.available_width(), 200.0);
        let (place, _) = ui.allocate_exact_size(size, Sense::hover());
        if let Some((_, picture)) = &self.picture {
            let size = picture.resolution_vec2();
            let size = size * (place.size() / size).min_elem();
            let place = Rect::from_center_size(place.center(), size);
            let whole = Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0));
            let painter = ui.painter();
            painter.image(picture.id(), place, whole, Color32::WHITE);
        }
        ui.add_space(12.0);
        let title = credit.title.as_deref().unwrap_or_default();
        let (title, from) = match what {
            What::Decoration(_) if !credit.is_photo() => (title, "Cut out of this picture:"),
            _ => (title, ""),
        };
        if !from.is_empty() {
            crate::sheets::quiet(ui, from, pencil());
        }
        let text = egui::RichText::new(title).font(serif(NAME)).color(ink());
        ui.add(egui::Label::new(text).wrap());
        ui.add_space(4.0);
        let maker = Credit {
            license: None,
            ..credit.clone()
        };
        let facts = [
            Some(maker.by()),
            credit.technique.as_deref().map(Into::into),
            credit.museum.as_deref().map(Into::into),
        ];
        for fact in facts.into_iter().flatten().filter(|fact| !fact.is_empty()) {
            say(ui, &fact);
        }
        let license = match (credit.terms(), credit.is_photo()) {
            (Some("CC0"), true) => {
                "The photographer has given this photo to everybody (CC0). You may use it for anything."
            }
            _ => "In the public domain. You may use it for anything.",
        };
        say(ui, license);
        if let Some(source) = &credit.source {
            let is_of_museum = credit.museum.is_some() && !source.contains("wikimedia.org");
            let text = match is_of_museum {
                true => "Its page at the museum",
                false => "Its page on the web",
            };
            if widgets::link(ui, text).clicked() {
                ui.ctx().open_url(OpenUrl::new_tab(source));
            }
        }
        if widgets::link(ui, "All sources and licenses").clicked() {
            cx.act(Action::Show(Over::Licenses));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    /// An address says only the name, and people and screen readers only have the title.
    #[test]
    fn everything_has_a_name_and_a_title_of_its_own() {
        let names = BTreeSet::from_iter(What::all().map(What::name));
        assert_eq!(names.len(), What::all().count());
        // There is a background with grasses, and there are grasses as a decoration.
        let titles = What::all().map(|what| (matches!(what, What::Background(_)), what.title()));
        assert_eq!(BTreeSet::from_iter(titles).len(), What::all().count());
        for what in What::all() {
            assert_eq!(What::of_name(what.name()), Some(what));
        }
    }

    #[test]
    fn a_picture_fills_its_place_around_what_is_important() {
        let part = filling(
            vec2(300.0, 100.0),
            pos2(0.9, 0.5),
            Rect::from_min_size(Pos2::ZERO, vec2(50.0, 50.0)),
        );
        assert!((part.width() - 1.0 / 3.0).abs() < 1e-4 && part.height() == 1.0);
        assert!((part.right() - 1.0).abs() < 1e-4);
        let part = filling(
            vec2(300.0, 100.0),
            pos2(0.4, 0.5),
            Rect::from_min_size(Pos2::ZERO, vec2(50.0, 50.0)),
        );
        assert!((part.center().x - 0.4).abs() < 1e-4);
    }

    #[test]
    fn a_short_line_says_who_made_it_rather_than_the_license() {
        let credit = Scenery::Sea.credit();
        assert_eq!(
            by(&credit, |_| true),
            "Gustave Courbet, 1866 · public domain"
        );
        assert_eq!(by(&credit, |text| text.len() < 30), "Gustave Courbet, 1866");
    }
}
