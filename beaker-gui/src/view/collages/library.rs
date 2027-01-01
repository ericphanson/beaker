//! The library: all backgrounds or all decorations at once, with large previews in groups, and where each of them comes
//! from. This is a prototype with placeholders, so that one sees how it looks with many more pictures.

use beaker::collage::{Decoration, Scenery};
use egui::epaint::RectShape;
use egui::{
    pos2, vec2, Align2, Color32, Context, Id, OpenUrl, Rect, Role, Sense, Stroke, StrokeKind,
    TextureHandle, Ui, UiBuilder, WidgetInfo,
};
use image::{imageops, RgbaImage};

use super::backdrops::texture;
use super::panels::title;
use super::Collages;
use crate::collage::Paper;
use crate::examples;
use crate::frame::{within, Frame};
use crate::nav::{Over, Step};
use crate::sheets::Sheet;
use crate::style::{blue, field, hair, ink, medium, pencil, sans, serif, BODY, NAME, SMALL};
use crate::view::{Action, Cx};
use crate::widgets::{self, row, Button};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Shelf {
    Backgrounds,
    Decorations,
}

impl Shelf {
    pub fn title(self) -> &'static str {
        match self {
            Self::Backgrounds => "Backgrounds",
            Self::Decorations => "Decorations",
        }
    }
}

/// Whether the birds are in the previews and the list is where the panels are.
pub fn is_second() -> bool {
    std::env::var("BEAKER_LIBRARY").is_ok_and(|variant| variant == "b")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum What {
    Background(Scenery),
    Decoration(Decoration),
}

/// Where a picture comes from, in the words that people read.
#[derive(Debug, Clone, PartialEq)]
pub struct Credit {
    pub name: String,
    title: String,
    author: String,
    year: String,
    license: String,
    source: String,
    is_photo: bool,
    /// Of the preview.
    shape: f32,
}

impl Credit {
    /// The author and the license.
    fn by(&self) -> String {
        if self.is_photo {
            return format!("Photo by {} · CC0", self.author);
        }
        let author = match self.author.as_str() {
            "Unknown" => "",
            author => &format!("{author}, "),
        };
        format!("{author}{} · public domain", self.year)
    }

    pub fn line(&self) -> String {
        match self.is_photo {
            true => self.by(),
            false => format!("{}, {}", self.title, self.by()),
        }
    }
}

#[derive(Clone)]
struct Card {
    what: What,
    group: usize,
    credit: Credit,
    picture: TextureHandle,
}

const SCENES: [&str; 5] = ["Sky", "Water", "Woods", "Fields", "Town"];
const THINGS: [&str; 5] = ["Waterside", "Flowers", "Ground", "Boughs", "Sky"];

/// Placeholders: a name, its group, and the picture of which it shows a part.
const PHOTOS: [(&str, usize, Scenery); 20] = [
    ("dawn", 0, Scenery::Sunset),
    ("haze", 0, Scenery::Clouds),
    ("pond", 1, Scenery::River),
    ("lake", 1, Scenery::Dusk),
    ("harbor", 1, Scenery::Sea),
    ("beach", 1, Scenery::Dunes),
    ("birches", 2, Scenery::Woods),
    ("clearing", 2, Scenery::Woods),
    ("path", 2, Scenery::Grasses),
    ("meadow", 3, Scenery::Clouds),
    ("marsh", 3, Scenery::Grasses),
    ("snow", 3, Scenery::Mountains),
    ("park", 4, Scenery::Woods),
    ("lawn", 4, Scenery::Clouds),
    ("bench", 4, Scenery::Dunes),
    ("street", 4, Scenery::River),
    ("roofs", 4, Scenery::Mountains),
    ("bridge", 4, Scenery::River),
    ("wall", 4, Scenery::Waves),
    ("garden", 4, Scenery::Grasses),
];
const PAINTINGS: [(&str, usize, Scenery); 13] = [
    ("storm", 0, Scenery::Night),
    ("moonrise", 0, Scenery::Woods),
    ("canal", 1, Scenery::River),
    ("cliffs", 1, Scenery::Sea),
    ("rain", 1, Scenery::Waves),
    ("pines", 2, Scenery::Woods),
    ("autumn", 2, Scenery::Sunset),
    ("harvest", 3, Scenery::Dusk),
    ("hills", 3, Scenery::Mountains),
    ("orchard", 3, Scenery::Clouds),
    ("village", 3, Scenery::Sky),
    ("square", 4, Scenery::Sea),
    ("quay", 4, Scenery::Night),
];
const BOUGHS: [(&str, Decoration); 8] = [
    ("cherry", Decoration::Jessamine),
    ("oak", Decoration::Winterberry),
    ("birch", Decoration::Willow),
    ("spruce", Decoration::Larch),
    ("apple", Decoration::Winterberry),
    ("beech", Decoration::Maple),
    ("plum", Decoration::Jessamine),
    ("cedar", Decoration::Larch),
];

fn scene_group(scenery: Scenery) -> usize {
    match scenery {
        Scenery::Sky | Scenery::Clouds | Scenery::Dusk | Scenery::Sunset | Scenery::Night => 0,
        Scenery::Sea | Scenery::River | Scenery::Waves => 1,
        Scenery::Woods => 2,
        _ => 3,
    }
}

fn thing_group(decoration: Decoration) -> usize {
    use Decoration::*;
    match decoration {
        Lilies | Reeds | Marigold | Iris => 0,
        Phlox | Campion | Poppies | Thistle => 1,
        Grass | Mushrooms | Cactus | Fern | Pine | Shells => 2,
        Larch | Jessamine | Winterberry | Willow | Maple => 3,
        Kite | Balloon | Moon => 4,
    }
}

fn small(picture: &RgbaImage, side: u32) -> RgbaImage {
    let (width, height) = picture.dimensions();
    let scale = side as f32 / width.min(height) as f32;
    let size = [width, height].map(|one| (one as f32 * scale).round() as u32);
    imageops::thumbnail(picture, size[0], size[1])
}

/// Another part of a picture, so that the placeholders differ.
fn section(picture: &RgbaImage, k: usize) -> RgbaImage {
    let (width, height) = picture.dimensions();
    let [x, y] = [[0.02, 0.05], [0.38, 0.3], [0.2, 0.0], [0.4, 0.02]][k % 4];
    let (x, y) = (width as f32 * x, height as f32 * y);
    let size = [width as f32 * 0.58, height as f32 * 0.66].map(|one| one as u32);
    let part = imageops::crop_imm(picture, x as u32, y as u32, size[0], size[1]).to_image();
    match k % 2 {
        0 => part,
        _ => imageops::flip_horizontal(&part),
    }
}

fn backgrounds(ctx: &Context) -> Vec<Card> {
    let all = Scenery::ALL.iter();
    let all = all.map(|one| examples::picture(one.file()).unwrap().into_rgba8());
    let all = Vec::from_iter(all.map(|picture| small(&picture, 420)));
    let mut cards = Vec::new();
    for &scenery in Scenery::ALL {
        let origin = scenery.origin();
        let picture = &all[scenery as usize];
        cards.push(Card {
            what: What::Background(scenery),
            group: scene_group(scenery),
            credit: Credit {
                name: title(scenery.name()),
                title: origin.title.into(),
                author: origin.author.into(),
                year: origin.year.into(),
                license: origin.license.into(),
                source: origin.source.into(),
                is_photo: scenery == Scenery::Dunes,
                shape: picture.width() as f32 / picture.height() as f32,
            },
            picture: texture(ctx, scenery.name(), picture),
        });
    }
    let photos = PHOTOS.iter().map(|one| (one, true));
    let others = photos.chain(PAINTINGS.iter().map(|one| (one, false)));
    for (k, (&(name, group, of), is_photo)) in others.enumerate() {
        let picture = section(&all[of as usize], k);
        let origin = of.origin();
        cards.push(Card {
            what: What::Background(of),
            group,
            credit: Credit {
                name: title(name),
                title: if is_photo {
                    title(name)
                } else {
                    origin.title.into()
                },
                author: if is_photo {
                    "Eric P. Hanson".into()
                } else {
                    origin.author.into()
                },
                year: origin.year.into(),
                license: "CC0 1.0".into(),
                source: origin.source.into(),
                is_photo,
                shape: picture.width() as f32 / picture.height() as f32,
            },
            picture: texture(ctx, name, &picture),
        });
    }
    cards
}

fn decorations(ctx: &Context) -> Vec<Card> {
    let picture = |what: Decoration| {
        let picture = examples::picture(what.file()).unwrap().into_rgba8();
        let side = picture.width().max(picture.height());
        let mut square = RgbaImage::new(side, side);
        let at = [side - picture.width(), side - picture.height()].map(|one| i64::from(one / 2));
        imageops::overlay(&mut square, &picture, at[0], at[1]);
        small(&square, 320)
    };
    let own = Decoration::ALL.iter();
    let own = own.map(|&what| (what.name(), what, thing_group(what), false));
    let others = BOUGHS.iter().map(|&(name, what)| (name, what, 3, true));
    let card = |(name, what, group, is_other): (&str, Decoration, usize, bool)| {
        let (origin, mut picture) = (what.origin(), picture(what));
        if is_other {
            picture = imageops::flip_horizontal(&picture);
        }
        Card {
            what: What::Decoration(what),
            group,
            credit: Credit {
                name: title(name),
                title: origin.title.into(),
                author: origin.author.into(),
                year: origin.year.into(),
                license: origin.license.into(),
                source: origin.source.into(),
                is_photo: false,
                shape: 1.0,
            },
            picture: texture(ctx, name, &picture),
        }
    };
    own.chain(others).map(card).collect()
}

/// The names of the groups and the numbers of their cards.
type Groups = Vec<(String, Vec<usize>)>;

#[derive(Default)]
pub struct Library {
    cards: [Vec<Card>; 2],
    /// The background that a person has touched, because the placeholders use the same files.
    chosen: Option<usize>,
    /// The card about which the line at the bottom speaks.
    last: [Option<usize>; 2],
    /// Where the groups begin.
    tops: Vec<f32>,
    top: f32,
    goal: Option<f32>,
}

impl Library {
    fn open(&mut self, ctx: &Context, shelf: Shelf) {
        if self.cards[shelf as usize].is_empty() {
            self.cards[shelf as usize] = match shelf {
                Shelf::Backgrounds => backgrounds(ctx),
                Shelf::Decorations => decorations(ctx),
            };
        }
    }
}

/// The part of a picture that fills a place of another shape.
fn covering(shape: f32, place: Rect) -> Rect {
    let wide = place.width() / place.height() / shape;
    let size = if wide < 1.0 {
        vec2(wide, 1.0)
    } else {
        vec2(1.0, 1.0 / wide)
    };
    Rect::from_center_size(pos2(0.5, 0.5), size)
}

/// Whether the page shows the library, and which part of it.
pub fn shelf(cx: &Cx) -> Option<Shelf> {
    match cx.nav.steps() {
        [Step::Library(shelf)] => Some(*shelf),
        _ => None,
    }
}

/// How a credit looks, in one line or in two.
fn credit_line(ui: &mut Ui, credit: &Credit, is_beakers: bool, has_two: bool) -> bool {
    let width = ui.available_width();
    let height = if has_two { 44.0 } else { 24.0 };
    let (rect, response) = ui.allocate_exact_size(vec2(width, height), Sense::click());
    let painter = ui.painter();
    let lead = if is_beakers { "Beaker's choice: " } else { "" };
    let more = painter.layout_no_wrap("About".into(), sans(SMALL), ink());
    let room = width - more.size().x - 12.0;
    let y = if has_two {
        let text = format!("{lead}{}", credit.title);
        let first = widgets::elided(painter, &text, medium(BODY), ink(), room);
        let second = widgets::elided(painter, &credit.by(), sans(SMALL), pencil(), room);
        painter.galley(rect.min + vec2(0.0, 1.0), first, ink());
        painter.galley(rect.min + vec2(0.0, 23.0), second, pencil());
        rect.top() + 23.0
    } else {
        let text = format!("{lead}{}", credit.line());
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
    let name = format!("{lead}{}. More about it", credit.line());
    response.widget_info(|| WidgetInfo::labeled(Role::Button, true, &name));
    let response = response.on_hover_cursor(egui::CursorIcon::PointingHand);
    if response.clicked() {
        ui.data_mut(|data| data.insert_temp(Id::unique("credit"), credit.clone()));
    }
    response.clicked()
}

impl Collages {
    /// The card of what is chosen, and whether beaker chose it.
    fn chosen_card(&self, shelf: Shelf) -> Option<(usize, bool)> {
        let cards = &self.library.cards[shelf as usize];
        match shelf {
            Shelf::Backgrounds => {
                let Paper::Picture(scenery) = self.choice.recipe.paper else {
                    return None;
                };
                let what = What::Background(scenery);
                let is_it = |k: &usize| cards.get(*k).is_some_and(|card| card.what == what);
                let own = self.library.chosen.filter(is_it);
                Some((
                    own.or_else(|| cards.iter().position(|card| card.what == what))?,
                    false,
                ))
            }
            Shelf::Decorations => {
                let held = self.held.filter(|held| self.is_decoration(*held));
                let all = &self.choice.decorations;
                let held = all.iter().find(|one| Some(one.number) == held);
                let one = held.or_else(|| all.last())?;
                let what = What::Decoration(one.what);
                let card = cards.iter().position(|card| card.what == what)?;
                Some((card, one.is_optional))
            }
        }
    }

    /// Whether a card is in the picture, and whether beaker put it there.
    fn has_card(&self, shelf: Shelf, k: usize) -> (bool, bool) {
        let card = &self.library.cards[shelf as usize][k];
        match card.what {
            What::Background(_) => (self.chosen_card(shelf).map(|(k, _)| k) == Some(k), false),
            What::Decoration(what) => {
                let cards = &self.library.cards[shelf as usize];
                let is_first = cards.iter().position(|one| one.what == card.what) == Some(k);
                let mut all = self.choice.decorations.iter();
                let one = all.find(|one| one.what == what).filter(|_| is_first);
                (one.is_some(), one.is_some_and(|one| one.is_optional))
            }
        }
    }

    fn take(&mut self, shelf: Shelf, k: usize) {
        let card = self.library.cards[shelf as usize][k].clone();
        self.library.last[shelf as usize] = Some(k);
        match card.what {
            What::Background(scenery) => {
                let (is_in, _) = self.has_card(shelf, k);
                self.library.chosen = (!is_in).then_some(k);
                let paper = match is_in {
                    true => Paper::Auto,
                    false => Paper::Picture(scenery),
                };
                let kind = self.kind();
                self.commit(|choice| choice.recipe.take_paper(Some(paper), kind));
            }
            What::Decoration(what) => self.toggle(what),
        }
    }

    /// The cards in groups: those that suit the birds first.
    fn groups(&self, shelf: Shelf, across: usize) -> Groups {
        let cards = &self.library.cards[shelf as usize];
        let (names, suiting) = match shelf {
            Shelf::Backgrounds => {
                let all = self.sceneries.iter().map(|one| What::Background(*one));
                (SCENES, Vec::from_iter(all))
            }
            Shelf::Decorations => {
                let all = self.offered.iter().map(|one| What::Decoration(*one));
                (THINGS, Vec::from_iter(all))
            }
        };
        let place = |what: &What| cards.iter().position(|card| card.what == *what);
        // One's own comes before them.
        let first = suiting.iter().filter_map(place).take(2 * across - 1);
        let mut groups = vec![("For these birds".to_string(), Vec::from_iter(first))];
        for (number, name) in names.into_iter().enumerate() {
            let own = (0..cards.len()).filter(|k| cards[*k].group == number);
            groups.push((name.to_string(), own.collect()));
        }
        groups
    }

    /// The row in a panel: a few that suit the birds, the chosen one, and a way to all of them.
    pub fn few(&mut self, ui: &mut Ui, cx: &mut Cx, shelf: Shelf, side: f32) {
        self.library.open(ui.ctx(), shelf);
        let is_desk = cx.frame.is_desk();
        let cards = &self.library.cards[shelf as usize];
        let count = cards.len();
        let mut few = self.groups(shelf, 4).remove(0).1;
        few.truncate(match (is_desk, shelf) {
            // With one's own photo and the way to all, they fill two lines.
            (true, Shelf::Backgrounds) => 6,
            _ => 7,
        });
        // What is in the picture comes first if it is not among them.
        let others = (0..count).filter(|k| self.has_card(shelf, *k).0 && !few.contains(k));
        for k in Vec::from_iter(others) {
            few.insert(0, k);
            few.truncate(few.len().max(2) - 1);
        }
        let mut chosen = None;
        let all = format!("All {count}");
        let is_opened = std::cell::Cell::new(false);
        let mut tiles = |ui: &mut Ui| {
            row(ui, ("few", shelf), 4.0, is_desk, |row| {
                if shelf == Shelf::Backgrounds {
                    row.item(false, |ui| own_photo(ui, vec2(side, side), false));
                }
                for &k in &few {
                    let (is_in, is_beakers) = self.has_card(shelf, k);
                    let card = &self.library.cards[shelf as usize][k];
                    if row.item(is_in, |ui| {
                        picture(
                            ui,
                            card,
                            vec2(side, side),
                            is_in,
                            is_beakers,
                            false,
                            |_, _| {},
                        )
                    }) {
                        chosen = Some(k);
                    }
                }
                if is_desk {
                    let was_touched = row.item(false, |ui| all_of_them(ui, &all, vec2(64.0, side)));
                    is_opened.set(was_touched);
                }
            });
        };
        if is_desk {
            tiles(ui);
        } else {
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                let across = ui.available_width() - 70.0;
                ui.allocate_ui(vec2(across, side), tiles);
                is_opened.set(all_of_them(ui, &all, vec2(64.0, side)));
            });
        }
        if let Some(k) = chosen {
            self.take(shelf, k);
        }
        if is_opened.get() {
            cx.act(Action::Enter(Step::Library(shelf)));
        }
        // The line has its place also while nothing is chosen.
        ui.add_space(4.0);
        match self.chosen_card(shelf) {
            Some((k, is_beakers)) => {
                let credit = self.library.cards[shelf as usize][k].credit.clone();
                if credit_line(ui, &credit, is_beakers, false) {
                    cx.act(Action::Show(Over::Credit));
                }
            }
            None => ui.add_space(24.0),
        }
    }

    /// All cards in groups, in columns of the width that there is. Returns where the groups begin.
    fn all_cards(&mut self, ui: &mut Ui, cx: &mut Cx, shelf: Shelf, across: usize) -> Vec<f32> {
        const GAP: f32 = 8.0;
        let has_birds = is_second() && shelf == Shelf::Backgrounds;
        let width = (ui.available_width() - GAP * (across - 1) as f32) / across as f32;
        let width = width.floor();
        let shape = match shelf {
            Shelf::Decorations => 1.0,
            Shelf::Backgrounds if has_birds => {
                let [wide, high] = self.format(cx.frame).size(self.screen);
                (wide as f32 / high as f32).clamp(0.8, 1.5)
            }
            Shelf::Backgrounds => 1.5,
        };
        let size = vec2(width, (width / shape).round());
        let (start, mut tops, mut chosen) = (ui.cursor().top(), Vec::new(), None);
        for (number, (name, cards)) in self.groups(shelf, across).into_iter().enumerate() {
            tops.push(ui.cursor().top() - start);
            ui.add_space(if number == 0 { 4.0 } else { 10.0 });
            let heading = egui::RichText::new(&name).font(serif(NAME)).color(ink());
            ui.label(heading);
            ui.add_space(6.0);
            let has_own = number == 0 && shelf == Shelf::Backgrounds;
            let all = has_own
                .then_some(None)
                .into_iter()
                .chain(cards.into_iter().map(Some));
            let all = Vec::from_iter(all);
            for line in all.chunks(across) {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = GAP;
                    for one in line {
                        let Some(k) = *one else {
                            own_photo(ui, size, true);
                            continue;
                        };
                        let (is_in, is_beakers) = self.has_card(shelf, k);
                        let card = &self.library.cards[shelf as usize][k];
                        let birds = |painter: &egui::Painter, place: Rect| {
                            if has_birds {
                                self.stage.paint_small(painter, place);
                            }
                        };
                        if picture(ui, card, size, is_in, is_beakers, true, birds) {
                            chosen = Some(k);
                        }
                    }
                });
                ui.add_space(8.0);
            }
        }
        ui.add_space(20.0);
        if let Some(k) = chosen {
            self.take(shelf, k);
        }
        tops
    }

    /// Chips that lead to the groups, and the cards below them.
    fn cards_in(&mut self, ui: &mut Ui, cx: &mut Cx, shelf: Shelf, area: Rect, across: usize) {
        let head = area.with_max_y(area.top() + 50.0);
        let names = Vec::from_iter(self.groups(shelf, across).into_iter().map(|(name, _)| name));
        let now = self
            .library
            .tops
            .iter()
            .rposition(|top| *top <= self.library.top + 24.0);
        let builder = UiBuilder::new().max_rect(head.shrink2(vec2(0.0, 5.0)));
        ui.scope_builder(builder, |ui| {
            row(ui, ("groups", shelf), 6.0, false, |row| {
                for (k, name) in names.iter().enumerate() {
                    let is_now = now.unwrap_or(0) == k;
                    let height = widgets::touch_height(row.ui).min(40.0);
                    let chip = Button::new(name).on(is_now).height(height).font(sans(BODY));
                    if row.item(is_now, |ui| chip.show(ui)).clicked() {
                        self.library.goal = self.library.tops.get(k).copied();
                    }
                }
            });
        });
        widgets::line(
            ui.painter(),
            area.left(),
            area.right(),
            head.bottom(),
            hair(),
        );
        let goal = self.library.goal.take();
        within(ui, area.with_min_y(head.bottom() + 1.0), "library", |ui| {
            let name = format!("{shelf:?}");
            let (mut tops, mut top) = (Vec::new(), 0.0);
            widgets::scroll(ui, &name, goal, false, |ui, view| {
                top = view.top();
                egui::Frame::NONE
                    .inner_margin(egui::Margin::symmetric(3, 3))
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 0.0;
                        tops = self.all_cards(ui, cx, shelf, across);
                    });
            });
            (self.library.tops, self.library.top) = (tops, top);
        });
    }

    fn about_chosen(&mut self, ui: &mut Ui, cx: &mut Cx, shelf: Shelf, area: Rect) {
        let builder = UiBuilder::new().max_rect(area).id_salt("about");
        ui.scope_builder(builder, |ui| match self.chosen_card(shelf) {
            Some((k, is_beakers)) => {
                let credit = self.library.cards[shelf as usize][k].credit.clone();
                if credit_line(ui, &credit, is_beakers, true) {
                    cx.act(Action::Show(Over::Credit));
                }
            }
            None => {
                let text = match shelf {
                    Shelf::Backgrounds => "Touch a picture to put it behind the birds.",
                    Shelf::Decorations => "Touch one to put it into the picture.",
                };
                ui.add_space(12.0);
                super::quiet(ui, text);
            }
        });
    }

    /// The page with all of them.
    pub fn library_page(&mut self, ui: &mut Ui, cx: &mut Cx, shelf: Shelf, area: Rect) {
        self.library.open(ui.ctx(), shelf);
        if self.sceneries.is_empty() {
            self.sceneries = self.suiting_sceneries();
        }
        if self.offered.is_empty() {
            self.offered = self.suiting();
        }
        let margin = cx.frame.margin();
        match cx.frame {
            Frame::Desk => {
                let wide = (0.46 * area.width()).clamp(360.0, 640.0);
                let list = area.with_min_x(area.right() - wide);
                let left = area.with_max_x(list.left());
                let left = left
                    .shrink2(vec2(margin, 8.0))
                    .with_max_x(left.right() - 12.0);
                let about = left.with_min_y(left.bottom() - 48.0);
                let canvas = left.with_max_y(about.top() - 12.0);
                let canvas = self.small_canvas(ui, cx, canvas, Align2::CENTER_CENTER);
                let about = about.translate(vec2(0.0, canvas.bottom() + 12.0 - about.top()));
                self.about_chosen(
                    ui,
                    cx,
                    shelf,
                    about.intersect(canvas.expand2(vec2(0.0, 999.0))),
                );
                let across = if shelf == Shelf::Backgrounds { 3 } else { 4 };
                self.cards_in(ui, cx, shelf, list.shrink2(vec2(margin, 0.0)), across);
            }
            _ if is_second() => {
                let about = area.with_min_y(area.bottom() - 104.0);
                let inner = about.shrink2(vec2(margin, 8.0));
                let small = inner.with_max_x(inner.left() + 0.4 * inner.width());
                // Before the list: what is touched there is ordered in the next frame, when its file is there.
                let canvas = self.small_canvas(ui, cx, small, Align2::LEFT_CENTER);
                widgets::line(ui.painter(), area.left(), area.right(), about.top(), hair());
                let text = inner.with_min_x(canvas.right() + 12.0);
                let text = Rect::from_center_size(text.center(), vec2(text.width(), 46.0));
                self.about_chosen(ui, cx, shelf, text);
                let list = area.with_max_y(about.top()).shrink2(vec2(margin, 0.0));
                let [wide, high] = self.format(cx.frame).size(self.screen);
                let is_upright = shelf == Shelf::Decorations || 10 * wide < 9 * high;
                let across = if is_upright { 3 } else { 2 };
                self.cards_in(ui, cx, shelf, list, across);
            }
            _ => {
                let [across, down] = self.format(cx.frame).size(self.screen);
                let width = area.width() - 2.0 * margin;
                let high = (width * down as f32 / across as f32).min(0.4 * area.height());
                let top = Rect::from_min_size(area.min + vec2(margin, 4.0), vec2(width, high));
                self.small_canvas(ui, cx, top, Align2::CENTER_CENTER);
                let about =
                    Rect::from_min_size(top.left_bottom() + vec2(0.0, 8.0), vec2(width, 46.0));
                self.about_chosen(ui, cx, shelf, about);
                let list = area.with_min_y(about.bottom()).shrink2(vec2(margin, 0.0));
                self.cards_in(ui, cx, shelf, list, 3);
            }
        }
    }

    /// The same in the column of the panels.
    pub fn library_column(&mut self, ui: &mut Ui, cx: &mut Cx, shelf: Shelf) {
        self.library.open(ui.ctx(), shelf);
        let place = Rect::from_min_size(ui.cursor().min, vec2(ui.available_width(), 48.0));
        ui.allocate_space(place.size());
        self.about_chosen(ui, cx, shelf, place);
        ui.add_space(6.0);
        let across = if shelf == Shelf::Backgrounds { 2 } else { 3 };
        self.all_cards(ui, cx, shelf, across);
    }
}

/// One card. Returns whether it was touched.
fn picture(
    ui: &mut Ui,
    card: &Card,
    size: egui::Vec2,
    is_in: bool,
    is_beakers: bool,
    has_name: bool,
    birds: impl FnOnce(&egui::Painter, Rect),
) -> bool {
    const NAME: f32 = 22.0;
    let (own, credit) = (if has_name { NAME } else { 0.0 }, &card.credit);
    let (rect, response) = ui.allocate_exact_size(size + vec2(0.0, own), Sense::click());
    let place = Rect::from_min_size(rect.min, size);
    let place = if has_name { place } else { place.shrink(4.0) };
    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let (is_thing, round) = (matches!(card.what, What::Decoration(_)), 6.0);
        if is_thing {
            painter.rect_filled(place, round, field());
        }
        let inner = if is_thing { place.shrink(3.0) } else { place };
        let uv = covering(credit.shape, inner);
        let shape = RectShape::filled(inner, round, Color32::WHITE);
        painter.add(shape.with_texture(card.picture.id(), uv));
        birds(
            &painter.with_clip_rect(place.intersect(painter.clip_rect())),
            place,
        );
        let (line, kind) = (Stroke::new(1.0_f32, hair()), StrokeKind::Inside);
        painter.rect_stroke(place, round, line, kind);
        if is_in {
            let ring = Stroke::new(3.0_f32, blue());
            painter.rect_stroke(place, round, ring, StrokeKind::Outside);
        }
        if has_name {
            let note = match (is_beakers, credit.is_photo) {
                (true, _) => "Auto",
                (_, true) => "Photo",
                _ => "",
            };
            let note = painter.layout_no_wrap(note.into(), sans(SMALL), pencil());
            let room = size.x - note.size().x - 4.0;
            let name = widgets::elided(painter, &credit.name, sans(SMALL), ink(), room);
            let y = place.bottom() + 3.0;
            painter.galley(pos2(rect.left(), y), name, ink());
            painter.galley(pos2(rect.right() - note.size().x, y), note, pencil());
        }
    }
    widgets::focus_ring(ui, &response, rect);
    let role = match card.what {
        What::Background(_) => Role::RadioButton,
        What::Decoration(_) => Role::CheckBox,
    };
    let name = format!("{}: {}", credit.name, credit.line());
    response.widget_info(|| WidgetInfo::selected(role, true, is_in, &name));
    if has_name {
        response.clicked()
    } else {
        response.on_hover_text(&credit.name).clicked()
    }
}

/// The way to a background from one's own photos.
fn own_photo(ui: &mut Ui, size: egui::Vec2, has_name: bool) -> bool {
    let own = if has_name { 22.0 } else { 0.0 };
    let (rect, response) = ui.allocate_exact_size(size + vec2(0.0, own), Sense::click());
    let place = Rect::from_min_size(rect.min, size);
    let place = if has_name { place } else { place.shrink(4.0) };
    let painter = ui.painter();
    painter.rect_filled(place, 6.0, field());
    let middle = place.center();
    let stroke = Stroke::new(1.6_f32, ink());
    for along in [vec2(8.0, 0.0), vec2(0.0, 8.0)] {
        painter.line_segment([middle - along, middle + along], stroke);
    }
    if has_name {
        let at = pos2(rect.left(), place.bottom() + 3.0);
        painter.text(at, Align2::LEFT_TOP, "Your own photo", sans(SMALL), ink());
    }
    widgets::focus_ring(ui, &response, rect);
    response.widget_info(|| WidgetInfo::labeled(Role::Button, true, "Your own photo"));
    response.on_hover_text("Your own photo").clicked()
}

fn all_of_them(ui: &mut Ui, text: &str, size: egui::Vec2) -> bool {
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let place = rect.shrink2(vec2(0.0, 4.0));
    let fill = if response.hovered() { hair() } else { field() };
    ui.painter().rect_filled(place, 6.0, fill);
    let at = place.center();
    ui.painter()
        .text(at, Align2::CENTER_CENTER, text, medium(BODY), ink());
    widgets::focus_ring(ui, &response, rect);
    response.widget_info(|| WidgetInfo::labeled(Role::Button, true, text));
    response.clicked()
}

/// The sheet about one picture.
#[derive(Default)]
pub struct About;

impl Sheet for About {
    fn title(&self, _: &Cx) -> String {
        "About this picture".into()
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let Some(credit) = ui.data(|data| data.get_temp::<Credit>(Id::unique("credit"))) else {
            return;
        };
        if !credit.is_photo {
            let text = egui::RichText::new(&credit.title)
                .font(serif(NAME))
                .color(ink());
            ui.add(egui::Label::new(text).wrap());
            ui.add_space(4.0);
        }
        let by = match credit.is_photo {
            true => format!("Photo by {}", credit.author),
            false => format!("{}, {}", credit.author, credit.year),
        };
        crate::sheets::say(ui, &by);
        let license = match credit.license.as_str() {
            "CC0 1.0" if credit.is_photo => {
                "The photographer has given it to the public domain (CC0). You may use it for anything."
            }
            "CC0 1.0" => {
                "In the public domain. The museum has released its scan under CC0, so you may use it for anything."
            }
            _ => "In the public domain. You may use it for anything.",
        };
        crate::sheets::say(ui, license);
        let source = match credit.is_photo {
            true => "The page of the photo",
            false => "The page of the museum",
        };
        if widgets::link(ui, source).clicked() {
            ui.ctx().open_url(OpenUrl::new_tab(&credit.source));
        }
        ui.add_space(4.0);
        if widgets::link(ui, "All sources and licenses").clicked() {
            cx.act(Action::Show(Over::Licenses));
        }
    }
}
