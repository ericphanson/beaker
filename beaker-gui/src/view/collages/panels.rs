//! What can be changed about a collage: tabs on a phone, and a column on a computer.

use beaker::collage::dial::Dial;
use beaker::collage::print::Technique;
use beaker::collage::{backdrop, decor, ground, Decoration, Scenery, Typeface};
use beaker::sort::Sort;
use egui::epaint::RectShape;
use egui::text::LayoutJob;
use egui::{
    pos2, vec2, Align, Align2, Color32, Id, Painter, Rect, Role, Sense, Stroke, StrokeKind, Ui,
    Vec2, WidgetInfo,
};

use super::backdrops::part;
use super::cast::Seat;
use super::choose::{close_up, picture_of};
use super::film::{tile, Film, NAME};
use super::lettering::FIELD;
use super::library::Shelf;
use super::{stage, Collages};
use crate::collage::animation::{self, Pace};
use crate::collage::{Format, Kind, Knob, Looks, Make, Paper, MOST_LETTERS, PAPERS};
use crate::frame::{DrawerSize, Frame};
use crate::nav::Step;
use crate::stir;
use crate::style::{self, blue, field, hair, ink, pencil, sans, BODY, SMALL};
use crate::view::{Action, Cx, Drawer, Tab, Tone};
use crate::widgets::{self, knob, row, Button, Icon, Row, Segmented, Turned, KNOB};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Panel {
    Birds,
    Design,
    Adjust,
    Title,
    Background,
    Plants,
    Paper,
    Decor,
    Motion,
    Print,
    Format,
    /// These are about a bird that is held.
    Photos,
    Why,
    Joints,
}

impl Panel {
    /// Those about the whole piece, from what is in it to how it is printed.
    const ALL: [Self; 11] = [
        Self::Birds,
        Self::Design,
        Self::Adjust,
        Self::Title,
        Self::Background,
        Self::Plants,
        Self::Paper,
        Self::Decor,
        Self::Motion,
        Self::Print,
        Self::Format,
    ];

    fn title(self) -> &'static str {
        match self {
            Self::Birds => "Birds",
            Self::Design => "Design",
            Self::Adjust => "Adjust",
            Self::Title => "Title",
            Self::Background => "Background",
            Self::Plants => "Plants",
            Self::Paper => "Paper",
            Self::Decor => "Decor",
            Self::Motion => "Motion",
            Self::Print => "Print",
            Self::Format => "Format",
            Self::Photos => "Other photos of",
            Self::Why => "Why",
            Self::Joints => "Joints",
        }
    }
}

/// The tab that is open at first.
pub const DESIGNS: usize = Panel::Design as usize;
/// The previews of prints have the numbers from here.
pub const PRINTS: u32 = 100;
/// The previews of what is chosen from [a few pictures](Kind::sorts) have the numbers from here.
pub const SORTS: u32 = 200;
/// So many numbers for each design.
pub const EACH: u32 = 100;
/// The least width of a knob beside others.
const LEAST: f32 = 62.0;
/// As many knobs fit beside each other on a phone.
const ON_PHONE: usize = 5;
/// The columns of knobs on a computer, which are wide enough for all titles.
const COLUMNS: f32 = 3.0;
/// The side of the pictures by which designs are chosen.
const TILE: f32 = 68.0;
const TILE_ON_DESK: f32 = 96.0;
const PORTRAIT: f32 = 56.0;
/// The least side of a color, and that of a picture behind the birds. On a phone, the pictures are as small as the colors
/// if there is a third row.
pub const SWATCH: f32 = 38.0;
const SCENERY: f32 = 56.0;
/// The same on a phone if there is another row between them and the knobs.
const SMALL_PORTRAIT: f32 = 44.0;
/// Only one of them can be chosen.
pub const RADIO: Role = Role::RadioButton;
/// The height of the picture on which the piece of a photo is dragged.
const PICKER: f32 = 156.0;
const PICKER_ON_DESK: f32 = 220.0;

/// The number of a preview for a position in the list of [`Kind::sorts`].
pub fn sort_id(kind: Kind, position: u32) -> u32 {
    SORTS + EACH * kind as u32 + position
}

impl Drawer for Collages {
    fn tabs(&self, cx: &Cx) -> Vec<Tab> {
        let tab = |panel: Panel| match panel {
            Panel::Photos => self.other_photos_tab(cx),
            _ => Some(Tab {
                name: panel.title(),
                value: String::new(),
                tone: Tone::Any,
            }),
        };
        self.panels(cx).into_iter().filter_map(tab).collect()
    }

    fn show(&mut self, tab: usize, ui: &mut Ui, cx: &mut Cx) {
        ui.spacing_mut().item_spacing.y = 0.0;
        let Some(&panel) = self.panels(cx).get(tab) else {
            return;
        };
        // For the line around what is chosen. Papers have room for it.
        if panel != Panel::Paper {
            ui.add_space(3.0);
        }
        let held = self.held_bird();
        match panel {
            Panel::Birds => self.members(ui, cx),
            Panel::Design => self.designs(ui, cx),
            Panel::Adjust => self.adjust(ui, cx),
            Panel::Title => self.title(ui, cx),
            Panel::Print => self.prints(ui, cx),
            Panel::Paper => self.paper(ui, cx),
            Panel::Decor => self.decoration_row(ui, cx),
            Panel::Format => self.formats(ui, cx),
            Panel::Background => self.show_sceneries(ui, cx),
            Panel::Plants => self.show_plants(ui, cx),
            Panel::Motion => self.show_motion(ui, cx),
            Panel::Photos => self.other_photos(ui, cx),
            Panel::Why => held
                .into_iter()
                .for_each(|bird| self.show_why(ui, cx, bird)),
            Panel::Joints => held
                .into_iter()
                .for_each(|bird| self.show_fix(ui, cx, bird)),
        }
    }

    fn size(&self) -> DrawerSize {
        // The special bird is chosen above the knobs, and so is what has small pictures.
        let kind = self.kind();
        match (kind.sorts(), kind.which()) {
            (Some(_), _) => DrawerSize::High,
            (None, Some(_)) => DrawerSize::Open,
            (None, None) => DrawerSize::Low,
        }
    }

    fn heading(&self, tab: usize, cx: &Cx) -> Option<String> {
        let panels = self.panels(cx);
        (panels.get(tab) == Some(&Panel::Decor)).then(|| "Decorations".into())
    }
}

impl Collages {
    /// What can be changed now. A computer shows the designs, and the other photos of a bird that is held, below the picture.
    fn panels(&self, cx: &Cx) -> Vec<Panel> {
        let (is_desk, has_ground) = (cx.frame.is_desk(), self.kind().has_ground());
        if self.holds_bird() && !(is_desk && !self.has_set()) {
            let mut panels = Vec::from_iter((!is_desk).then_some(Panel::Photos));
            // About a bird that is left out, this is the first question, and also for somebody who has asked for the reasons.
            let held = self.held_bird();
            let mut without_place = self.scenes.without_place().into_iter();
            let is_first = cx.settings.shows_bones
                || !self.has_other_photos(cx)
                || has_ground && without_place.any(|(out, _)| Some(out) == held);
            if self.has_set() {
                panels.insert(if is_first { 0 } else { panels.len() }, Panel::Why);
            }
            panels.extend((!has_ground && self.moves()).then_some(Panel::Joints));
            return panels;
        }
        let is_there = |panel: &Panel| match panel {
            Panel::Design => !is_desk,
            Panel::Background | Panel::Plants => has_ground,
            Panel::Adjust | Panel::Title | Panel::Paper | Panel::Decor => !has_ground,
            Panel::Motion => self.moves(),
            Panel::Print => !self.has_set(),
            _ => true,
        };
        Panel::ALL.into_iter().filter(is_there).collect()
    }

    /// How much the birds move, as one of a few words.
    fn paces(&mut self, ui: &mut Ui) {
        let size = vec2(ui.available_width(), 36.0);
        ui.allocate_ui(size, |ui| {
            if !self.kind().can_move() {
                ui.add_space(8.0);
                return super::quiet(ui, "The birds of this design do not move.");
            }
            let names = Pace::ALL.map(Pace::title);
            let choice = Segmented::new(&names, self.pace() as usize);
            if let Some(k) = choice.height(size.y).fill(size.x).show(ui) {
                self.make_animation(animation::Make::Pace(Pace::ALL[k]));
            }
        });
    }

    pub fn designs(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let side = if cx.frame.is_desk() {
            TILE_ON_DESK
        } else {
            self.paces(ui);
            ui.add_space(5.0);
            TILE
        };
        let now = self.kind();
        let mut chosen = None;
        let count = self.count();
        let kinds = self.choice.kinds(count);
        // One bird has other designs, which begin at the left.
        let name = if kinds.get(1) == Some(&Kind::Rosette) {
            "designs of one"
        } else {
            "designs"
        };
        let gap = if cx.frame.is_desk() { 12.0 } else { 8.0 };
        row(ui, name, gap, false, |row| {
            for kind in kinds {
                let (id, is_now) = (kind as u32, kind == now);
                if !is_now && self.film.is_impossible(id) {
                    continue;
                }
                let title = kind.title(count);
                let is_touched = row.item(is_now, |ui| match kind {
                    Kind::Scene => self.tile_of_scene(ui, title, side, is_now),
                    _ => self.film.tile(ui, id, title, side, is_now),
                });
                if is_touched {
                    chosen = Some(kind);
                }
            }
        });
        if let Some(kind) = chosen {
            self.design(kind);
        }
    }

    /// The place in which the birds are. Before there is one, this is always the same picture, and not another one with each bird that
    /// beaker finds.
    fn tile_of_scene(&mut self, ui: &mut Ui, name: &str, side: f32, is_now: bool) -> bool {
        let own = self.choice.recipe.motion.scenery.or(self.scenes.scenery());
        let scenery = own.unwrap_or(Scenery::Dunes);
        let previews = self
            .backdrops
            .previews(ui.ctx())
            .map(|previews| previews.id());
        let paint = |ui: &Ui, rect: Rect| {
            if let Some(previews) = previews {
                let count = Scenery::ALL.len();
                let part = part(scenery as usize, count, backdrop::PREVIEWS_ACROSS);
                ui.painter().image(previews, rect, part, Color32::WHITE);
            }
        };
        let size = vec2(side, side);
        tile(ui, name, size, size + vec2(0.0, NAME), is_now, paint)
    }

    fn adjust(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let kind = self.kind();
        if kind == Kind::Word {
            let mut word = self.choice.recipe.word.clone();
            if text_field(ui, "collage word", &mut word, "A word", FIELD) {
                let word = word.chars().take(MOST_LETTERS).collect();
                self.type_text(ui, |recipe| &mut recipe.word, word);
            }
            ui.add_space(if cx.frame.is_desk() { 10.0 } else { 4.0 });
        }
        if let Some(question) = kind.which() {
            self.special_birds(ui, cx, question);
        }
        // On a phone, the picker is beside the knobs, because a finger on it moves the piece, and cannot scroll to it.
        let is_beside = kind.is_from_photo() && cx.frame == Frame::Hand;
        if let Some(dial) = kind.sorts() {
            self.sorts(ui, cx, dial);
        }
        let (mut first, mut more) = self.choice.recipe.knobs(kind);
        if kind.is_from_photo() {
            first.extend([Knob::Piece, Knob::Angle]);
        }
        let is_desk = cx.frame.is_desk();
        // A switch has its name inside, and takes up the room of two knobs.
        let room = |knobs: &[Knob]| -> usize {
            let each = knobs.iter().map(|one| 1 + usize::from(one.is_switch()));
            each.sum()
        };
        let has_pages = !is_desk && room(&first) + room(&more) > ON_PHONE;
        let mut shown = first;
        let other = if has_pages {
            // One place is for the button that leads to the others.
            let count = (0..=shown.len()).rev();
            let count = count
                .into_iter()
                .find(|count| room(&shown[..*count]) < ON_PHONE);
            more.splice(..0, shown.split_off(count.unwrap_or(0)));
            let is_over = self.turned_over == Some(kind);
            if is_over {
                shown = more;
            }
            Some(if is_over { "Back" } else { "More" })
        } else {
            let has_more = !more.is_empty() && !self.is_more;
            shown.extend(more.into_iter().filter(|_| self.is_more));
            has_more.then_some("More")
        };
        let mut change = None;
        let across = ui.available_width();
        if is_beside {
            let two = 2.0 * KNOB.x + 6.0;
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                self.picker(ui, vec2(across - two - 10.0, PICKER));
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
                    for two in shown.chunks(2) {
                        ui.horizontal(|ui| {
                            for &one in two {
                                self.knob(ui, one, KNOB.x, &mut change);
                            }
                        });
                    }
                });
            });
        } else {
            // Five of them just fit on a phone, where every slide turns a knob and does not lead to the others.
            let (switches, knobs) = shown
                .iter()
                .partition::<Vec<Knob>, _>(|one| one.is_switch());
            // A bare button has less space around its text.
            let wide = switches.iter().map(|one| chip_width(ui, one.title(kind)));
            let wide = wide.chain(
                other
                    .filter(|_| has_pages)
                    .map(|other| chip_width(ui, other) - 16.0),
            );
            let room = across - 2.0 - wide.map(|wide| wide + 4.0).sum::<f32>();
            let count = knobs.len().max(1);
            let each = (room / count as f32 - 4.0).floor();
            let each = if is_desk {
                ((across + 8.0) / COLUMNS - 8.0).floor()
            } else if each < LEAST {
                KNOB.x
            } else {
                each.min(KNOB.x)
            };
            let mut is_touched = false;
            if is_desk {
                row(ui, "knobs", 8.0, true, |row| {
                    for one in knobs {
                        row.item(false, |ui| self.knob(ui, one, each, &mut change));
                    }
                });
                // They would move the knobs out of their columns.
                if !switches.is_empty() || other.is_some() {
                    ui.add_space(8.0);
                    row(ui, "switches", 6.0, true, |row| {
                        for one in switches {
                            row.item(false, |ui| self.switch(ui, one, &mut change));
                        }
                        if let Some(other) = other {
                            is_touched = row.item(false, |ui| chip(ui, other, false));
                        }
                    });
                }
            } else {
                row(ui, "knobs", 8.0, false, |row| {
                    for one in shown {
                        row.item(false, |ui| self.knob(ui, one, each, &mut change));
                    }
                    if let Some(other) = other {
                        let button = Button::new(other).look(widgets::Look::Bare);
                        let button = row.item(false, |ui| {
                            // Its text is beside the middle of the knobs, and not of their titles.
                            let size = vec2(chip_width(ui, other) - 16.0, KNOB.y);
                            let show = |ui: &mut Ui| button.height(54.0).show(ui);
                            ui.allocate_ui(size, |ui| ui.vertical(show).inner).inner
                        });
                        is_touched = button.clicked();
                    }
                });
            }
            if is_touched && has_pages {
                self.turned_over = (self.turned_over != Some(kind)).then_some(kind);
            } else if is_touched {
                self.is_more = true;
            }
            if kind.is_from_photo() {
                ui.add_space(10.0);
                self.picker(ui, vec2(across, (0.75 * across).min(PICKER_ON_DESK)));
            }
        }
        if let Some((one, turned)) = change {
            self.turn(one, turned);
        }
        // Patterns look where their symmetry wants it.
        if kind.pattern().is_none() {
            ui.add_space(if is_desk { 10.0 } else { 6.0 });
            self.looks(ui, cx);
        }
    }

    /// The birds of which one can be special, such as the large one, or a few.
    fn special_birds(&mut self, ui: &mut Ui, cx: &mut Cx, question: &str) {
        let seats = self.in_row();
        let left_out = self.left_out(&seats);
        let is_in = |seat: &&Seat| left_out.iter().all(|(bird, _)| *bird != seat.bird);
        let seats = Vec::from_iter(seats.iter().filter(is_in));
        if seats.len() < 2 {
            return;
        }
        // A phone has no room for a line above the birds, or the knobs below them would be cut off.
        let is_hand = cx.frame == Frame::Hand;
        if !is_hand {
            super::quiet(ui, question);
            ui.add_space(6.0);
        }
        let is_tight = is_hand && self.kind().sorts().is_some();
        let side = if is_tight { SMALL_PORTRAIT } else { PORTRAIT };
        let most = self.choice.most_stars(self.kind(), self.size);
        let mut now = self.choice.stars.clone();
        now.retain(|star| seats.iter().any(|seat| seat.id == *star));
        now.truncate(most);
        let mut chosen = None;
        row(ui, "special", 6.0, false, |row| {
            row.is_still = most > 1;
            if auto_first(row, side, is_hand.then_some(question), now.is_empty()) {
                chosen = Some(Vec::new());
            }
            for seat in seats {
                let place = now.iter().position(|star| *star == seat.id);
                let is_now = place.is_some();
                let has_room = is_now || most == 1 || now.len() < most;
                let portrait = |ui: &mut Ui| {
                    if !has_room {
                        ui.multiply_opacity(0.4);
                    }
                    let is_touched =
                        self.portrait(ui, cx, seat.bird, side, None, [is_now, is_now, true]);
                    if let Some(place) = place.filter(|_| most > 1) {
                        let corner = ui.min_rect().left_top() + vec2(side - 9.0, side - 9.0);
                        let number = (place + 1).to_string();
                        let painter = ui.painter();
                        painter.circle_filled(corner, 11.0, style::paper());
                        painter.circle_filled(corner, 9.5, blue());
                        let (middle, font) = (egui::Align2::CENTER_CENTER, sans(SMALL));
                        painter.text(corner, middle, number, font, style::paper());
                    }
                    is_touched
                };
                if !row.item(is_now, |ui| ui.vertical(portrait).inner) {
                    continue;
                }
                let mut stars = now.clone();
                match place {
                    // A second touch undoes the first.
                    Some(place) => _ = stars.remove(place),
                    None if most == 1 => stars = vec![seat.id],
                    None if has_room => stars.push(seat.id),
                    None => {
                        let text = match self.kind() {
                            Kind::Ribbons => "One bird for each row",
                            Kind::Puzzle => "At most four birds",
                            Kind::Branch => "At most seven birds",
                            _ => "At most three birds",
                        };
                        cx.act(Action::Say(text.into()));
                        continue;
                    }
                }
                chosen = Some(stars);
            }
        });
        if let Some(stars) = chosen {
            self.make_special(stars);
        }
        ui.add_space(if is_hand { 4.0 } else { 10.0 });
    }

    /// What is chosen from a few pictures, such as how the birds of a ribbon stand.
    fn sorts(&mut self, ui: &mut Ui, cx: &mut Cx, dial: Dial) {
        let kind = self.kind();
        if dial == Dial::Letters {
            let word = self.choice.recipe.word.clone();
            let now = self.choice.recipe.word_font(kind);
            let chosen = self.font_row(ui, cx.frame.is_desk(), &Typeface::WIDE, now, &word);
            if let Some(font) = chosen {
                let place = Typeface::WIDE.iter().position(|wide| *wide == font);
                let place = place.filter(|place| *place > 0);
                let turned = place.map_or(Turned::Reset, |place| Turned::Done(place as f32));
                self.turn(Knob::Own(dial), turned);
            }
            return ui.add_space(8.0);
        }
        if dial == Dial::Bough {
            return self.boughs(ui, cx);
        }
        // A phone has no room for the names, and the pictures say it all.
        let is_hand = cx.frame == Frame::Hand;
        let room = match is_hand {
            true => vec2(44.0, 44.0),
            false => vec2(64.0, 64.0 + NAME),
        };
        let (now, is_own) = self.knob_value(Knob::Own(dial));
        let mut chosen = None;
        row(ui, "sorts", 8.0, false, |row| {
            for (position, name) in sort_titles(dial).iter().enumerate() {
                if name.is_empty() {
                    continue;
                }
                let is_now = position == now as usize;
                let id = sort_id(kind, position as u32);
                if row.item(is_now, |ui| self.film.picture(ui, id, name, room, is_now)) {
                    // A second touch undoes the first.
                    chosen = Some(if is_now && is_own {
                        Turned::Reset
                    } else {
                        Turned::Done(position as f32)
                    });
                }
            }
        });
        if let Some(turned) = chosen {
            self.turn(Knob::Own(dial), turned);
        }
        ui.add_space(6.0);
    }

    /// The plants on which the birds of a branch can sit.
    fn boughs(&mut self, ui: &mut Ui, cx: &mut Cx) {
        const DIALS: [Dial; 2] = [Dial::Bough, Dial::Second];
        let dials = self.choice.recipe.tuning(Kind::Branch).dials;
        let plant = |dial: Dial| {
            let name = dial.text(dials.own(dial)?);
            let mut all = Decoration::ALL.iter().copied();
            all.find(|plant| plant.name() == name)
        };
        let now = Vec::from_iter(DIALS.into_iter().filter_map(plant));
        if cx.frame != Frame::Hand {
            super::quiet(ui, "Plants");
            ui.add_space(6.0);
        }
        if let Some(plants) = self.plant_row(ui, cx, Some(&now), false) {
            let plants = plants.unwrap_or_default();
            self.commit(|choice| {
                let dials = &mut choice.recipe.tune(Kind::Branch).dials;
                let value = |dial: Dial, k: usize| {
                    let name = plants.get(k).map_or("none", |plant| plant.name());
                    dial.value(name).filter(|_| !plants.is_empty())
                };
                for (k, dial) in DIALS.into_iter().enumerate() {
                    dials.set(dial, value(dial, k));
                }
            });
        }
        ui.add_space(6.0);
    }

    /// All plants on which birds can sit. One or two can be chosen, or none if `is_optional`: then the first choice is to have no
    /// plants. An empty list stands for plants that suit the birds. Returns what somebody has chosen.
    pub fn plant_row(
        &mut self,
        ui: &mut Ui,
        cx: &mut Cx,
        now: Option<&[Decoration]>,
        is_optional: bool,
    ) -> Option<Option<Vec<Decoration>>> {
        let is_desk = cx.frame.is_desk();
        // The knobs below have more room without the pictures.
        let is_short = is_desk && now.is_none();
        let side = match is_desk {
            true if is_short || is_optional => widgets::touch_height(ui).max(40.0),
            true => PORTRAIT,
            false => SMALL_PORTRAIT,
        };
        let previews = self.decor.previews(ui.ctx()).map(|previews| previews.id());
        let mut chosen = None;
        let wraps = is_desk && !is_optional;
        row(ui, "boughs", 4.0, wraps, |row| {
            row.is_still = true;
            let is_auto = now.is_some_and(<[_]>::is_empty);
            let suits = if is_optional {
                if chip_beside(row, side, ["None", "No plants"], now.is_none()) {
                    chosen = Some(None);
                }
                chip_beside(row, side, ["Auto", "Plants that suit"], is_auto)
            } else {
                auto_first(
                    row,
                    side,
                    (cx.frame == Frame::Hand).then_some("Plants"),
                    is_auto,
                )
            };
            if suits {
                chosen = Some(Some(Vec::new()));
            }
            if is_short {
                return;
            }
            let now = now.unwrap_or_default();
            for &plant in Decoration::ALL {
                if plant.origin().bough.is_none() {
                    continue;
                }
                let is_in = now.contains(&plant);
                let paint = |painter: &Painter, place: Rect| {
                    painter.rect_filled(place, 6.0, field());
                    if let Some(previews) = previews {
                        let part = part(
                            plant as usize,
                            Decoration::ALL.len(),
                            decor::PREVIEWS_ACROSS,
                        );
                        painter.image(previews, place.shrink(2.0), part, Color32::WHITE);
                    }
                };
                let name = title(plant.name());
                let is_last = now.last() == Some(&plant);
                if row.item(is_last, |ui| {
                    swatch(ui, &name, side, Role::CheckBox, is_in, paint)
                }) {
                    // A second touch undoes the first, and a third plant comes in place of the second one.
                    let mut plants = now.to_vec();
                    plants.retain(|other| *other != plant);
                    if !is_in {
                        plants.truncate(1);
                        plants.push(plant);
                    }
                    chosen =
                        Some(Some(plants).filter(|plants| !(is_optional && plants.is_empty())));
                }
            }
        });
        chosen
    }

    /// Shows a knob, or a switch, and sets `change` if it is turned.
    fn knob(&self, ui: &mut Ui, one: Knob, width: f32, change: &mut Option<(Knob, Turned)>) {
        let kind = self.kind();
        let (value, is_own) = self.knob_value(one);
        let range = self.knob_range(one);
        // While one is turned, the others are quiet.
        let is_quiet = self.turning.is_some_and(|turning| turning != one);
        let width = if one.is_switch() {
            chip_width(ui, one.title(kind))
        } else {
            width
        };
        // A row that wraps has to know the size beforehand.
        ui.allocate_ui(vec2(width, KNOB.y), |ui| {
            if one.is_switch() {
                // In the middle beside the knobs.
                let high = widgets::touch_height(ui).min(40.0);
                ui.vertical(|ui| {
                    ui.add_space((54.0 - high) / 2.0);
                    self.switch(ui, one, change);
                });
                return;
            }
            if is_quiet {
                ui.multiply_opacity(0.3);
            }
            if range[0] == range[1] || one == Knob::Own(Dial::Birds) && !self.has_kinds() {
                ui.disable();
            }
            let text = one.text(value);
            let goes_round = one == Knob::Angle;
            let title = one.title(kind);
            let turned = knob(ui, width, title, &text, value, range, goes_round, is_own);
            if let Some(turned) = turned {
                *change = Some((one, turned));
            }
        });
    }

    /// A knob that is only on or off.
    fn switch(&self, ui: &mut Ui, one: Knob, change: &mut Option<(Knob, Turned)>) {
        let (title, is_on) = (one.title(self.kind()), self.knob_value(one).0 > 0.0);
        let size = vec2(chip_width(ui, title), widgets::touch_height(ui).min(40.0));
        ui.allocate_ui(size, |ui| {
            if self.turning.is_some() {
                ui.multiply_opacity(0.3);
            }
            if chip(ui, title, is_on) {
                *change = Some((one, Turned::Done(f32::from(!is_on))));
            }
        });
    }

    /// Whether beaker chooses among several birds for a puzzle.
    fn has_kinds(&self) -> bool {
        self.special_count() == 0 && self.count() > 1
    }

    /// Where the birds look.
    fn looks(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let kind = self.kind();
        let now = self.choice.recipe.looks(kind);
        let pinned = match now {
            Looks::At(_) => now,
            _ => Looks::At(self.middle()),
        };
        let choices = [
            ("As in the photo", Looks::Photo),
            ("To the middle", Looks::Middle),
            ("Outward", Looks::Outward),
            ("All one way", Looks::OneWay),
            ("Where I point", pinned),
        ];
        let (question, is_desk) = ("Birds look", cx.frame.is_desk());
        if is_desk {
            super::quiet(ui, question);
            ui.add_space(6.0);
        }
        let mut chosen = None;
        row(ui, "looks", 6.0, is_desk, |row| {
            if !is_desk {
                // A phone has no room for another line.
                let high = widgets::touch_height(row.ui).min(40.0);
                question_beside(row, high, question);
            }
            for (text, looks) in choices {
                let is_now = looks == now;
                if row.item(is_now, |ui| chip(ui, text, is_now)) {
                    chosen = Some(looks);
                }
            }
        });
        if let Some(looks) = chosen {
            self.commit(|choice| choice.recipe.tune(kind).looks = Some(looks));
        }
    }

    /// Colors that suit the birds, first that of the paper. Those of a layout are decided, and a pattern has those of the birds
    /// that it shows. A print has a paper of its own.
    pub fn suiting_colors(&self) -> &[[u8; 3]] {
        let recipe = &self.choice.recipe;
        match self.kind().pattern() {
            Some(_) => &self.stage.colors,
            None if recipe.print.is_some() => &[],
            None => &self.choice.decided.colors,
        }
    }

    pub fn paper_color(&self) -> [u8; 3] {
        let color = self.suiting_colors().first();
        color.copied().unwrap_or(ground::PAPER)
    }

    /// All pictures, from the one that suits the birds best. Our own photos are last: beaker doesn't choose them by itself.
    pub fn suiting_sceneries(&self) -> Vec<Scenery> {
        let (birds, _) = self.surroundings();
        let mut all = backdrop::suiting(&birds);
        all.order_by(|a, b| b.1.total_cmp(&a.1));
        all.order_by_key(|(scenery, _)| scenery.is_ours());
        all.into_iter().map(|(scenery, _)| scenery).collect()
    }

    fn paper(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let (kind, is_desk) = (self.kind(), cx.frame.is_desk());
        let suiting = self.suiting_colors().to_vec();
        let own = suiting.iter().copied().skip(1);
        let auto = self.paper_color();
        let suits = "Suits the birds".to_string();
        let mut papers = match self.choice.recipe.behind(kind) {
            // Beaker has chosen one of the pictures.
            Paper::Picture(_) if kind == Kind::Branch => {
                vec![
                    (Paper::Auto, auto, "A painting".to_string()),
                    (Paper::Color(auto), auto, suits),
                ]
            }
            _ => vec![(Paper::Auto, auto, suits)],
        };
        papers.extend(own.map(|color| (Paper::Color(color), color, "Color of a bird".into())));
        let fixed = PAPERS.into_iter();
        papers.extend(fixed.map(|(name, color)| (Paper::Color(color), color, name.into())));
        let has_background = self.choice.recipe.has_background(kind);
        let has_sheet = kind.has_sheet() && self.choice.recipe.print.is_none();
        let now = match self.choice.recipe.paper {
            Paper::Transparent | Paper::Picture(_) if !has_background => Paper::Auto,
            paper => paper,
        };
        // A flower can be cut from the photo, which then is its paper.
        let photo = self.original.bird().filter(|_| kind.is_from_photo());
        let is_of_photo = photo.is_some() && self.choice.recipe.is_of_photo();
        let is_from_bird = photo.is_some();
        let photo = photo.map(|bird| picture_of(ui, cx, self.cast.item(bird), SWATCH));
        let mut chosen = None;
        let none = (Paper::Transparent, None, "Transparent".into());
        let papers = papers
            .into_iter()
            .map(|(paper, color, name)| (paper, Some(color), name));
        row(ui, "papers", 4.0, is_desk, |row| {
            if let Some(photo) = photo {
                let paint = |painter: &Painter, place: Rect| {
                    let shape =
                        RectShape::filled(place, 6.0, photo.map_or(hair(), |_| Color32::WHITE));
                    painter.add(match photo {
                        Some(photo) => shape.with_texture(photo.texture, photo.uv),
                        None => shape,
                    });
                };
                let swatch =
                    |ui: &mut Ui| swatch(ui, "Its photo", SWATCH, RADIO, is_of_photo, paint);
                if row.item(is_of_photo, swatch) {
                    chosen = Some(None);
                }
            }
            for (paper, color, name) in papers.chain(has_background.then_some(none)) {
                let is_now = paper == now && !is_of_photo;
                let paint = |painter: &Painter, place: Rect| {
                    plain(color)(painter, place);
                    if let (Paper::Auto, Some([r, g, b])) = (paper, color) {
                        let is_light = Color32::from_rgb(r, g, b).intensity() > 0.5;
                        let color = if is_light {
                            Color32::BLACK
                        } else {
                            Color32::WHITE
                        };
                        let (middle, font) = (Align2::CENTER_CENTER, style::medium(12.0));
                        painter.text(place.center(), middle, "Auto", font, color);
                    }
                };
                if row.item(is_now, |ui| swatch(ui, &name, SWATCH, RADIO, is_now, paint)) {
                    chosen = Some(Some(paper));
                }
            }
        });
        if is_from_bird {
            ui.add_space(6.0);
            let text = match is_of_photo {
                true => "Photo: the bird and what is around it",
                false => "Cutout: only the bird, on this color",
            };
            super::quiet(ui, text);
        }
        if has_background {
            let has_room = is_desk || !has_sheet;
            let side = if has_room { SCENERY } else { SWATCH };
            self.few(ui, cx, Shelf::Backgrounds, side, has_room);
        }
        if let Some(paper) = chosen {
            self.commit(|choice| choice.recipe.take_paper(paper, kind));
        }
        if has_sheet {
            let usual = if kind == Kind::Heart {
                ground::HEART
            } else {
                ground::MAT
            };
            let now = self.choice.recipe.sheet;
            let mut sheets = vec![(None, usual, "As usual".to_string())];
            let colors = [ground::HEART, ground::MAT]
                .into_iter()
                .filter(|c| *c != usual);
            let colors = colors.chain(suiting.iter().copied().skip(1));
            sheets.extend(colors.map(|color| (Some(color), color, "Color".into())));
            let mut chosen = None;
            ui.add_space(6.0);
            row(ui, "sheets", 4.0, is_desk, |row| {
                for (sheet, color, name) in sheets {
                    let is_now = sheet == now;
                    if row.item(is_now, |ui| {
                        swatch(ui, &name, SWATCH, RADIO, is_now, plain(Some(color)))
                    }) {
                        chosen = Some(sheet);
                    }
                }
            });
            if let Some(sheet) = chosen {
                self.commit(|choice| choice.recipe.sheet = sheet);
            }
        }
    }

    fn prints(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let now = self.choice.recipe.print;
        let knobs = self.choice.recipe.print_knobs();
        let is_desk = cx.frame.is_desk();
        let side = match cx.frame {
            Frame::Desk => 80.0,
            Frame::Side => TILE,
            // So small that several of them can be seen beside the knobs.
            Frame::Hand => 66.0,
        };
        let (mut chosen, mut change) = (None, None);
        let prints = Technique::ALL.into_iter().map(Some);
        let tiles = |ui: &mut Ui, film: &mut Film| {
            row(ui, "prints", 10.0, is_desk, |row| {
                for (id, print) in (PRINTS..).zip([None].into_iter().chain(prints)) {
                    let (name, is_now) = (print.map_or("Photo", print_title), print == now);
                    if row.item(is_now, |ui| film.tile(ui, id, name, side, is_now)) {
                        chosen = Some(print);
                    }
                }
            });
        };
        if cx.frame == Frame::Hand {
            // Below each other, they would be too high for a phone.
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                let across = ui.available_width() - knobs.len() as f32 * (KNOB.x + 6.0);
                ui.allocate_ui(vec2(across, side + 24.0), |ui| tiles(ui, &mut self.film));
                for knob in knobs {
                    self.knob(ui, *knob, KNOB.x, &mut change);
                }
            });
        } else {
            tiles(ui, &mut self.film);
            if !knobs.is_empty() {
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    for knob in knobs {
                        self.knob(ui, *knob, KNOB.x, &mut change);
                    }
                });
            }
        }
        if let Some((one, turned)) = change {
            self.turn(one, turned);
        }
        if let Some(print) = chosen {
            self.commit(|choice| choice.recipe.print = print);
        }
    }

    fn formats(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let now = self.format(cx.frame);
        let screen = self.screen;
        let is_phone = !cx.frame.is_desk();
        let side = 76.0;
        let mut chosen = None;
        row(ui, "formats", 10.0, !is_phone, |row| {
            for format in Format::ALL {
                let [width, height] = format.size(screen).map(|side| side as f32);
                let size = vec2(width, height) * (0.74 * side / width.max(height));
                let paint = |ui: &Ui, rect: Rect| {
                    let edge = Stroke::new(1.5_f32, ink());
                    ui.painter()
                        .rect_stroke(rect, 2.0, edge, StrokeKind::Inside);
                };
                let (name, is_now) = (format.title(is_phone), format == now);
                if row.item(is_now, |ui| {
                    tile(ui, name, size, vec2(side, side + NAME), is_now, paint)
                }) {
                    chosen = Some(format);
                }
            }
        });
        if let Some(format) = chosen {
            self.commit(|choice| choice.recipe.format = Some(format));
        }
    }

    /// The birds to choose from. In a scene, some can have no place, and there is a reason for each.
    fn members(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let mut touched = None;
        let is_scene = self.kind().has_ground();
        // Those that are out come first, because the others can be seen in the picture.
        let seats = self.in_row();
        let left_out = match is_scene {
            // The last collage may have been arranged with others.
            true => Vec::from_iter(seats.iter().filter_map(|seat| Some((seat.bird, seat.out?)))),
            false => self.left_out(&seats),
        };
        let is_out = |bird: u32| left_out.iter().any(|(other, _)| *other == bird);
        let unused = self.unused(&seats);
        let own = self.choice.out.iter().map(|&bird| (bird, "Taken out"));
        let out = own.chain(left_out.iter().copied());
        let out = Vec::from_iter(out.map(|(bird, why)| (bird, Some(why), None)));
        let without_place = match is_scene {
            true => self.scenes.without_place(),
            false => Vec::new(),
        };
        let reason = |seat: &Seat| {
            let mut all = without_place.iter();
            let (_, why) = all.find(|(bird, _)| seat.shown == Some(*bird))?;
            Some(&**why)
        };
        let there = seats.iter().filter(|seat| !is_out(seat.bird));
        let there = there.map(|seat| (seat.bird, reason(seat), Some(seat.id)));
        let mut there = Vec::from_iter(there);
        there.sort_by_key(|(_, reason, _)| reason.is_none());
        // The panel of a scene is never so high that it has to be scrolled.
        let wraps = cx.frame.is_desk() && !is_scene;
        let choose = |ui: &mut Ui, cx: &mut Cx, wide: Option<f32>| {
            let button = Button::new("Choose birds").wide(wide);
            let height = widgets::touch_height(ui);
            if button.height(height).show(ui).clicked() {
                cx.act(Action::Enter(Step::Birds));
            }
        };
        if wraps {
            // Many portraits would push it off the screen.
            choose(ui, cx, None);
            ui.add_space(10.0);
        }
        row(ui, "birds", 6.0, wraps, |row| {
            if is_scene {
                row.item(false, |ui| self.show_most(ui));
            }
            // A computer has the second one beside "Shuffle", and a phone has the first one below the birds.
            let (icon, name, act) = match cx.frame.is_desk() {
                true => (Icon::Species, "Choose birds", Action::Enter(Step::Birds)),
                false => {
                    let arrange = Make::Animate(animation::Make::Arrange);
                    (Icon::Collages, "Auto position", Action::Make(arrange))
                }
            };
            if is_scene && row.item(false, |ui| round(ui, icon, name)) {
                cx.act(act);
            }
            for (bird, reason, seat) in out.into_iter().chain(there) {
                let is_held = seat.is_some() && seat == self.held;
                let is_in = seat.is_some();
                let is_used = is_scene || !unused.contains(&bird);
                if row.item(is_held, |ui| {
                    self.portrait(ui, cx, bird, PORTRAIT, reason, [is_held, is_in, is_used])
                }) {
                    touched = Some((bird, seat));
                }
            }
        });
        match touched {
            Some((bird, None)) => self.put_in(vec![bird]),
            Some((_, seat)) if seat == self.held => self.held = None,
            Some((_, seat)) => self.held = seat,
            None => {}
        }
        if !cx.frame.is_desk() {
            // Two lines below a bird leave less room.
            ui.add_space(if without_place.is_empty() { 8.0 } else { 4.0 });
            choose(ui, cx, Some(ui.available_width()));
        }
        if let Some(problem) = self.cast.problem() {
            ui.add_space(8.0);
            super::quiet(ui, &format!("The birds could not be cut out: {problem}"));
        }
    }

    /// A bird in a circle, and why it is not in the collage. One that a pattern doesn't use is pale. Returns whether it was
    /// touched.
    fn portrait(
        &self,
        ui: &mut Ui,
        cx: &mut Cx,
        number: u32,
        side: f32,
        reason: Option<&str>,
        [is_held, is_chosen, is_used]: [bool; 3],
    ) -> bool {
        let reason_below = reason.map(|reason| {
            let mut job = LayoutJob::simple(reason.into(), sans(SMALL), pencil(), 92.0);
            (job.wrap.max_rows, job.halign) = (2, Align::Center);
            job.sections[0].format.line_height = Some(15.0);
            ui.painter().layout_job(job)
        });
        let (width, below) = match &reason_below {
            Some(text) => (92.0, text.size().y - 1.0),
            None => (side, 4.0),
        };
        let size = vec2(width, side + below);
        let (rect, response) = ui.allocate_exact_size(size, Sense::click());
        let item = self.cast.item(number);
        let name = cx.collection.name(item).1;
        let name = name.map(|name| name.english.as_ref().unwrap_or(&name.scientific));
        let name = name.map_or("A bird", |name| name).to_string();
        if ui.is_rect_visible(rect) {
            let place = Rect::from_min_size(
                pos2(rect.center().x - side / 2.0, rect.top()),
                vec2(side, side),
            )
            .shrink(2.0);
            let is_there = reason.is_none() && is_used;
            let opacity = if is_there { 1.0 } else { 0.45 };
            stir::press(ui, response.id, place, response.clicked(), |ui| {
                close_up(ui, cx, place, item, opacity);
                if is_held {
                    let ring = Stroke::new(3.0_f32, blue());
                    let (middle, radius) = (place.center(), place.width() / 2.0);
                    ui.painter().circle_stroke(middle, radius, ring);
                }
            });
            if let Some(text) = reason_below {
                let at = pos2(rect.center().x, place.bottom() + 1.0);
                ui.painter().galley(at, text, pencil());
            }
        }
        widgets::focus_ring(ui, &response, rect);
        let text = match reason {
            Some(reason) if is_chosen => format!("{name}, left out: {reason}"),
            Some(reason) => format!("{name}, left out: {reason}. Put it in"),
            None if is_used => name,
            None => format!("{name}, not used in this picture"),
        };
        response.widget_info(|| WidgetInfo::selected(Role::Button, true, is_chosen, &text));
        response.on_hover_text(&text).clicked()
    }
}

/// A button that is as large as a portrait beside it.
fn round(ui: &mut Ui, icon: Icon, name: &str) -> bool {
    let (rect, response) = ui.allocate_exact_size(vec2(84.0, PORTRAIT + 14.0), Sense::click());
    let center = pos2(rect.center().x, rect.top() + PORTRAIT / 2.0);
    let place = Rect::from_center_size(center, Vec2::splat(PORTRAIT - 4.0));
    stir::press(ui, response.id, place, response.clicked(), |ui| {
        let painter = ui.painter();
        let fill = if response.hovered() { hair() } else { field() };
        painter.circle_filled(center, place.width() / 2.0, fill);
        icon.paint(painter, center, ink(), false);
        let below = pos2(center.x, place.bottom() + 1.0);
        painter.text(below, Align2::CENTER_TOP, name, sans(SMALL), pencil());
    });
    widgets::focus_ring(ui, &response, rect);
    response.widget_info(|| WidgetInfo::labeled(Role::Button, true, name));
    response.clicked()
}

/// The names of prints, by what somebody sees.
fn print_title(technique: Technique) -> &'static str {
    match technique {
        Technique::Inks => "Dots",
        Technique::Lines => "One line",
        Technique::Spiral => "Spiral",
        Technique::Cyanotype => "Blueprint",
        Technique::Engraving => "Engraving",
    }
}

/// The name of a background or a decoration, which is also its name in the command.
pub fn title(name: &str) -> String {
    name[..1].to_uppercase() + &name[1..]
}

/// The width of a [`chip`].
fn chip_width(ui: &Ui, text: &str) -> f32 {
    let text = ui
        .painter()
        .layout_no_wrap(text.into(), sans(BODY), Color32::PLACEHOLDER);
    let padding = if widgets::is_phone(ui) { 16.0 } else { 13.0 };
    (text.size().x + 2.0 * padding).ceil()
}

/// Starts a row of pictures with this height: what they are, if that is not above them, and a [`chip`] for no choice. They
/// are in the middle beside the pictures. Returns whether the chip was touched.
fn auto_first(row: &mut Row, side: f32, question: Option<&str>, is_on: bool) -> bool {
    if let Some(question) = question {
        question_beside(row, side, question);
    }
    chip_beside(row, side, ["Auto"; 2], is_on)
}

/// What the things in a row with this height are, in the middle beside them.
fn question_beside(row: &mut Row, height: f32, question: &str) {
    row.item(false, |ui| {
        ui.vertical(|ui| {
            ui.add_space((height - SMALL * 1.3) / 2.0);
            super::quiet(ui, question);
        })
    });
}

/// A [`chip`] in a row of pictures with this height, and its name for screen readers.
fn chip_beside(row: &mut Row, side: f32, [text, name]: [&str; 2], is_on: bool) -> bool {
    let chip = |ui: &mut Ui| {
        let height = widgets::touch_height(ui).min(40.0);
        ui.add_space((side - height) / 2.0);
        let chip = Button::new(text).name(name).on(is_on);
        chip.height(height).font(sans(BODY)).show(ui).clicked()
    };
    row.item(is_on, |ui| ui.vertical(chip).inner)
}

/// A choice in a word or two. Returns whether it was touched.
pub fn chip(ui: &mut Ui, text: &str, is_on: bool) -> bool {
    let height = widgets::touch_height(ui).min(40.0);
    Button::new(text)
        .on(is_on)
        .height(height)
        .font(sans(BODY))
        .show(ui)
        .clicked()
}

/// The names below the pictures of [`Kind::sorts`], in the order of the words in the command. Without a name, there is no
/// picture, because that word is what beaker does without a choice.
fn sort_titles(dial: Dial) -> &'static [&'static str] {
    match dial {
        Dial::Frieze => &[
            "Mixed",
            "Bill to bill",
            "One way",
            "Tumbling",
            "Turning",
            "Flipped",
            "Lake pairs",
            "Lake",
        ],
        Dial::Symmetry => &[
            "",
            "Snowflake",
            "Pinwheel",
            "Cross",
            "Clover",
            "Weave",
            "Triangle",
            "Windmill",
            "Propeller",
            "Bricks",
            "Mirrors",
        ],
        _ => &[],
    }
}

/// Paints a color, or that there is none.
pub fn plain(color: Option<[u8; 3]>) -> impl FnOnce(&Painter, Rect) {
    move |painter, place| match color {
        Some([r, g, b]) => {
            painter.rect_filled(place, 6.0, Color32::from_rgb(r, g, b));
        }
        None => stage::checkers(painter, place),
    }
}

/// The room for a [`swatch`] with at least this side.
pub fn size_of_swatch(ui: &Ui, side: f32) -> Vec2 {
    let side = widgets::touch_height(ui).max(side);
    let gap = if widgets::is_phone(ui) { 0.0 } else { 6.0 };
    vec2(side, side + gap)
}

/// A paper or a decoration to choose. Returns whether it was touched.
pub fn swatch(
    ui: &mut Ui,
    name: &str,
    side: f32,
    role: Role,
    is_chosen: bool,
    paint: impl FnOnce(&Painter, Rect),
) -> bool {
    let size = size_of_swatch(ui, side);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let place = Rect::from_center_size(rect.center(), Vec2::splat(size.x)).shrink(4.0);
    stir::press(ui, response.id, place, response.clicked(), |ui| {
        let painter = ui.painter();
        paint(painter, place);
        painter.rect_stroke(place, 6.0, Stroke::new(1.0_f32, hair()), StrokeKind::Inside);
        if is_chosen {
            let ring = Stroke::new(3.0_f32, blue());
            painter.rect_stroke(place, 6.0, ring, StrokeKind::Outside);
        }
    });
    widgets::focus_ring(ui, &response, rect);
    response.widget_info(|| WidgetInfo::selected(role, true, is_chosen, name));
    response.on_hover_text(name).clicked()
}

/// A text field. Returns whether the text has changed.
pub fn text_field(ui: &mut Ui, id: &str, text: &mut String, hint: &str, height: f32) -> bool {
    widgets::search(ui, Id::unique(id), text, hint, height).changed()
}
