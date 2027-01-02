//! The settings of a piece, one tab at a time. `table.rs` says which there are, and this draws them: on a phone below the picture, and on
//! a computer beside it.

use beaker::collage::dial::Dial;
use beaker::collage::print::Technique;
use beaker::collage::{backdrop, decor, ground, Decoration, Scenery, Typeface};
use beaker::sort::Sort;
use egui::epaint::RectShape;
use egui::text::LayoutJob;
use egui::{
    pos2, vec2, Align, Align2, Color32, Id, Key, Layout, Painter, Rect, Role, Sense, Stroke,
    StrokeKind, Ui, UiBuilder, Vec2, WidgetInfo,
};

use super::backdrops::part;
use super::choose::{close_up, picture_of};
use super::film::tile;
use super::lettering::FIELD;
use super::library::Shelf;
use super::table::{self, Piece, Setting, Shown, SETTINGS};
use super::{stage, Collages};
use crate::collage::animation::{self, Move, Pace};
use crate::collage::{Format, Kind, Knob, Looks, Make, Paper, MOST_LETTERS, PAPERS};
use crate::frame::Frame;
use crate::nav::Step;
use crate::stir;
use crate::style::{self, blue, field, hair, ink, pencil, sans, BODY, SMALL};
use crate::view::{Action, Cx, Drawer, Tab, Tone, Verb};
use crate::why;
use crate::widgets::{self, knob, row, Button, Icon, Row, Segmented, Turned, KNOB};

pub(super) type BirdTab = (&'static str, fn(&mut Collages, &mut Ui, &mut Cx, u32));

/// The previews of prints have the numbers from here.
pub const PRINTS: u32 = 100;
/// The previews of what is chosen from [a few pictures](Kind::sorts) have the numbers from here.
pub const SORTS: u32 = 200;
/// So many numbers for each design.
pub const EACH: u32 = 100;
/// The least width of a knob beside others.
const LEAST: f32 = 62.0;
/// The columns of knobs on a computer, which are wide enough for all titles. A switch and a few words need two of them.
const COLUMNS: f32 = 3.0;
/// The space between things beside each other, and between rows on a phone and on a computer.
const GAP: f32 = 8.0;
const ROWS: [f32; 2] = [4.0, 10.0];
/// The button for the other page of a tab on a phone: its width, and how far its middle is above the lower edge, which is where a knob is.
const MORE: f32 = 54.0;
const MORE_ABOVE: f32 = 38.0;
/// The side of the pictures by which designs are chosen.
const TILE: f32 = 68.0;
const TILE_ON_DESK: f32 = 96.0;
/// The same for prints, which are above the formats.
const SMALL_TILE: f32 = 50.0;
/// The place of a format, whose name is longer.
const FORMAT: Vec2 = vec2(80.0, 48.0);
/// A bird, and two lines below it that say why it is left out.
const PORTRAIT: f32 = 52.0;
const LINE: f32 = 14.0;
/// The side of colors and of other small pictures, which are larger where a finger touches them.
pub const SWATCH: f32 = 38.0;
/// The side of a picture that shows something, such as a background or a plant.
pub const PICTURE: f32 = 48.0;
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
    fn controls(&mut self, cx: &Cx) -> (Vec<Verb>, Vec<Tab>) {
        let tab = |name| Tab {
            name,
            value: String::new(),
            tone: Tone::Any,
        };
        if let Some(seat) = self.held {
            self.alternatives = self.others(cx);
            let photos = self.alternatives.is_some();
            let (buttons, panels) = self.actions(seat, cx.settings.shows_bones, photos);
            self.bird_tabs = panels;
            let tabs = self.bird_tabs.iter().map(|(name, _)| tab(*name));
            return (buttons, tabs.collect());
        }
        let tabs = table::tabs(&self.as_piece(), cx.frame.is_desk());
        let names = tabs.into_iter().map(|one| tab(one.name()));
        (Vec::new(), names.collect())
    }

    fn show(&mut self, tab: usize, ui: &mut Ui, cx: &mut Cx) {
        ui.spacing_mut().item_spacing.y = 0.0;
        ui.add_space(3.0);
        if self.held.is_some() {
            if let Some(((_, show), bird)) = self.bird_tabs.get(tab).zip(self.held_bird()) {
                show(self, ui, cx, bird);
            }
        } else {
            let tabs = table::tabs(&self.as_piece(), cx.frame.is_desk());
            if let Some(tab) = tabs.get(tab) {
                self.settings(*tab, ui, cx);
            }
        }
    }

    fn is_one_by_one(&self, _: &Cx) -> bool {
        true
    }
}

impl Collages {
    /// A button acts at once. A tab shows the choices for this bird.
    fn actions(&self, seat: u32, explains: bool, photos: bool) -> (Vec<Verb>, Vec<BirdTab>) {
        let mut buttons = Vec::new();
        let mut panels = Vec::<BirdTab>::new();
        let make = |name, make| Verb::new(name, Action::Make(make));
        let bird = !self.is_decoration(seat);
        if !bird || self.present() > 1 {
            buttons.push(make("Take out", Make::TakeOut).key(Key::Delete, "Del"));
        }
        let held = self.held_bird();
        let actor = held.and_then(|n| self.scenes.actor(n));
        let side = actor.and_then(|a| a.is_mirrored);
        let special = bird && self.choice.stars != [seat];
        if let Some(name) = self.kind().star().filter(|_| special) {
            buttons.push(make(name, Make::Star));
        } else if self.is_loose() || self.kind().has_ground() && side.is_some() {
            buttons.push(make("Flip", Make::Flip).key(Key::F, "F"));
        }
        if self.can_move() {
            buttons.push(make("−", Make::Grow(1.0 / 1.15)).key(Key::Minus, "−"));
            buttons.push(make("+", Make::Grow(1.15)).key(Key::Plus, "+"));
        }
        if let Some(front) = self.stage.is_in_front(seat) {
            let name = if front { "Behind" } else { "In front" };
            buttons.push(make(name, Make::InFront(!front)));
        }
        let hand = self.choice.hands.get(&seat);
        if bird && hand.is_some_and(super::Hand::is_changed) {
            buttons.push(make("Reset bird", Make::Back));
        }
        if held.is_some() {
            if photos {
                panels.push(("Other photos", Self::other_photos));
            }
            if self.moves() && actor.is_some_and(|actor| actor.ways.len() > 1) {
                panels.push(("What it does", Self::show_ways));
            }
            let first = explains || self.kind().has_ground() && actor.is_none();
            let at = if first { 0 } else { panels.len() };
            panels.insert(at, ("Why", Self::show_why));
            if self.moves() && !self.kind().has_ground() {
                panels.push(("Joints", Self::show_fix));
            }
        }
        (buttons, panels)
    }

    /// What decides which settings there are.
    pub fn as_piece(&self) -> Piece<'_> {
        Piece {
            kind: self.kind(),
            recipe: &self.choice.recipe,
            has_light: self.scenes.shows(|plan| plan.has_light),
            has_wind: self.scenes.shows(|plan| plan.has_wind),
            is_own_place: self.choice.background.is_some(),
        }
    }

    /// The settings of a tab. A phone has the rare ones on a second page, so that nobody has to scroll.
    fn settings(&mut self, tab: table::Tab, ui: &mut Ui, cx: &mut Cx) {
        self.turned_over.take_if(|other| *other != tab);
        let (piece, is_desk) = (self.as_piece(), cx.frame.is_desk());
        let all = SETTINGS.iter().filter(|setting| setting.tab == tab);
        let all = Vec::from_iter(all.filter(|setting| setting.has_effect(&piece)));
        let is_rare = |setting: &&Setting| (setting.is_rare)(piece.kind);
        let has_pages = !is_desk && all.iter().any(is_rare) && !all.iter().all(is_rare);
        let is_over = self.turned_over.is_some();
        let is_there = |setting: &&Setting| !has_pages || is_rare(setting) == is_over;
        let shown = Vec::from_iter(all.into_iter().filter(is_there));
        let is_knob = |setting: &Setting| matches!(setting.shown, Shown::Knob(_));
        let is_row = |setting: &Setting| matches!(setting.shown, Shown::Row(..));
        let groups = shown.chunk_by(|a, b| !is_row(a) && is_knob(b));
        let groups = Vec::from_iter(groups);
        let bottom = ui.clip_rect().right_bottom() - vec2(6.0, MORE_ABOVE);
        for (k, group) in groups.iter().enumerate() {
            ui.add_space(if k > 0 {
                ROWS[usize::from(is_desk)]
            } else {
                0.0
            });
            let knobs = group.iter().filter_map(|setting| match setting.shown {
                Shown::Knob(knob) => Some(knob),
                _ => None,
            });
            let knobs = Vec::from_iter(knobs);
            // The button for the other page is beside the last row.
            let has_button = has_pages && k + 1 == groups.len();
            let width = ui.available_width() - if has_button { MORE } else { 0.0 };
            ui.push_id(k, |ui| {
                ui.set_max_width(width);
                match group[0].shown {
                    Shown::Row(name, show) => {
                        if is_desk && !["", tab.name()].contains(&name) {
                            super::quiet(ui, name);
                            ui.add_space(4.0);
                        }
                        show(self, ui, cx);
                    }
                    Shown::Picker if cx.frame == Frame::Hand => self.beside_picker(ui, &knobs),
                    Shown::Picker => {
                        self.picker(ui, vec2(width, (0.75 * width).min(PICKER_ON_DESK)));
                        ui.add_space(GAP);
                        self.knob_row(ui, is_desk, &knobs);
                    }
                    Shown::Knob(_) => self.knob_row(ui, is_desk, &knobs),
                }
            });
        }
        if has_pages {
            let middle = bottom - vec2(MORE / 2.0, 0.0);
            let place = Rect::from_center_size(middle, vec2(MORE, widgets::touch_height(ui)));
            let text = if is_over { "Back" } else { "More" };
            let button = Button::new(text).look(widgets::Look::Bare);
            let button = button.wide(Some(MORE)).height(place.height());
            let builder = UiBuilder::new().max_rect(place).id_salt("other page");
            let is_touched = ui.scope_builder(builder, |ui| button.show(ui).clicked());
            if is_touched.inner {
                self.turned_over = (!is_over).then_some(tab);
            }
        }
        if tab == table::Tab::Place && is_desk && cx.settings.shows_bones && self.has_set() {
            ui.add_space(ROWS[1]);
            why::list(ui, self.scenes.reasons(None));
        }
    }

    /// Knobs, switches and short words beside each other. On a phone, all of them are in one row, where every slide turns a knob and does
    /// not lead to the others.
    fn knob_row(&mut self, ui: &mut Ui, is_desk: bool, knobs: &[Knob]) {
        let across = ui.available_width();
        let fixed = knobs.iter().filter_map(|one| self.fixed_width(ui, *one));
        let (count, fixed) = (knobs.len() as f32, Vec::from_iter(fixed));
        let room = across - 2.0 - GAP * (count - 1.0) - fixed.iter().sum::<f32>();
        let each = match is_desk {
            true => (across + GAP) / COLUMNS - GAP,
            false => (room / (count - fixed.len() as f32).max(1.0)).clamp(LEAST, KNOB.x),
        };
        let mut change = None;
        row(ui, ("knobs", knobs[0]), GAP, is_desk, |row| {
            for &one in knobs {
                let width = match self.fixed_width(row.ui, one) {
                    Some(_) if is_desk => 2.0 * each.floor() + GAP,
                    Some(width) => width,
                    None => each.floor(),
                };
                row.item(false, |ui| self.knob(ui, one, width, &mut change));
            }
        });
        self.turn_if(change);
    }

    /// On a phone, the picker is beside the knobs, because a finger on it moves the piece, and cannot scroll to them.
    fn beside_picker(&mut self, ui: &mut Ui, knobs: &[Knob]) {
        let (two, mut change) = (2.0 * KNOB.x + 6.0, None);
        let across = ui.max_rect().width() - two - GAP;
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = GAP;
            self.picker(ui, vec2(across, PICKER));
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
                for two in knobs.chunks(2) {
                    ui.horizontal(|ui| {
                        for &one in two {
                            self.knob(ui, one, KNOB.x, &mut change);
                        }
                    });
                }
            });
        });
        self.turn_if(change);
    }

    fn turn_if(&mut self, change: Option<(Knob, Turned)>) {
        if let Some((one, turned)) = change {
            self.turn(one, turned);
        }
    }

    /// How much the birds move, as one of a few words.
    pub fn paces(&mut self, ui: &mut Ui, _: &mut Cx) {
        let names = Pace::ALL.map(Pace::title);
        let choice = Segmented::new(&names, self.pace() as usize).height(36.0);
        if let Some(k) = choice.fill(ui.available_width()).show(ui) {
            self.make_animation(animation::Make::Pace(Pace::ALL[k]));
        }
    }

    pub fn designs(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let side = match cx.frame.is_desk() {
            true => TILE_ON_DESK,
            false => TILE,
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
        tile(ui, name, size, size, is_now, paint)
    }

    pub fn word(&mut self, ui: &mut Ui, _: &mut Cx) {
        let mut word = self.choice.recipe.word.clone();
        if text_field(ui, "collage word", &mut word, "A word", FIELD) {
            let word = word.chars().take(MOST_LETTERS).collect();
            self.type_text(ui, |recipe| &mut recipe.word, word);
        }
    }

    /// What is chosen from a few pictures, such as how the birds of a ribbon stand.
    pub fn sorts(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let kind = self.kind();
        let Some(dial) = kind.sorts() else {
            return;
        };
        if dial == Dial::Letters {
            let word = self.choice.recipe.word.clone();
            let now = self.choice.recipe.word_font(kind);
            let chosen = self.font_row(ui, cx.frame.is_desk(), &Typeface::WIDE, now, &word);
            if let Some(chosen) = chosen {
                let place = Typeface::WIDE.iter().position(|font| *font == chosen);
                let place = place.unwrap_or(0) as f32;
                self.turn(Knob::Own(dial), Turned::Done(place));
            }
            return;
        }
        let (now, is_own) = self.knob_value(Knob::Own(dial));
        let (mut chosen, side) = (None, SMALL_TILE);
        row(ui, "sorts", GAP, false, |row| {
            for (position, name) in sort_titles(dial).iter().enumerate() {
                if name.is_empty() {
                    continue;
                }
                let is_now = position == now as usize;
                let id = sort_id(kind, position as u32);
                if row.item(is_now, |ui| self.film.tile(ui, id, name, side, is_now)) {
                    // A second touch undoes the first.
                    chosen = Some(match is_now && is_own {
                        true => Turned::Reset,
                        false => Turned::Done(position as f32),
                    });
                }
            }
        });
        self.turn_if(chosen.map(|turned| (Knob::Own(dial), turned)));
    }

    /// The plants on which birds can sit: on a branch, or in front of a scene, which can also have none.
    pub fn plants_of_piece(&mut self, ui: &mut Ui, _: &mut Cx) {
        const DIALS: [Dial; 2] = [Dial::Bough, Dial::Second];
        if self.kind().has_ground() {
            let now = self.choice.recipe.motion.plants.clone();
            if let Some(plants) = self.plant_row(ui, now.as_deref(), true) {
                self.commit(|choice| choice.recipe.motion.plants = plants);
            }
            return;
        }
        let dials = self.choice.recipe.tuning(Kind::Branch).dials;
        let plant = |dial: Dial| {
            let name = dial.text(dials.own(dial)?);
            let mut all = Decoration::ALL.iter().copied();
            all.find(|plant| plant.name() == name)
        };
        let now = Vec::from_iter(DIALS.into_iter().filter_map(plant));
        if let Some(plants) = self.plant_row(ui, Some(&now), false) {
            let plants = plants.unwrap_or_default();
            self.commit(|choice| {
                let dials = &mut choice.recipe.tune(Kind::Branch).dials;
                for (k, dial) in DIALS.into_iter().enumerate() {
                    let name = plants.get(k).map_or("none", |plant| plant.name());
                    dials.set(dial, dial.value(name).filter(|_| !plants.is_empty()));
                }
            });
        }
    }

    /// All plants on which birds can sit. One or two can be chosen, or none if `is_optional`: then the first choice is to have no
    /// plants. An empty list stands for plants that suit the birds. Returns what somebody has chosen.
    pub fn plant_row(
        &mut self,
        ui: &mut Ui,
        now: Option<&[Decoration]>,
        is_optional: bool,
    ) -> Option<Option<Vec<Decoration>>> {
        let side = PICTURE;
        let previews = self.decor.previews(ui.ctx()).map(|previews| previews.id());
        let mut chosen = None;
        let problem = self.problem_of_plants().filter(|_| is_optional);
        row(ui, "boughs", 4.0, false, |row| {
            row.is_still = true;
            let is_auto = now.is_some_and(<[_]>::is_empty);
            if is_optional && chip_beside(row, side, ["None", "No plants"], now.is_none()) {
                chosen = Some(None);
            }
            if chip_beside(row, side, ["Auto", "Plants that suit"], is_auto) {
                chosen = Some(Some(Vec::new()));
            }
            if let Some(problem) = problem {
                question_beside(row, side, problem);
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

    /// The width of a switch or of a few words on a phone. A knob can have any width.
    fn fixed_width(&self, ui: &Ui, one: Knob) -> Option<f32> {
        if !one.words().is_empty() {
            return Some(Segmented::new(one.words(), 0).natural_width(ui));
        }
        let name = one.title(self.kind());
        one.is_switch().then(|| chip_width(ui, name))
    }

    /// Shows a knob, a switch or a few words, and sets `change` if somebody turns or touches it.
    fn knob(&self, ui: &mut Ui, one: Knob, width: f32, change: &mut Option<(Knob, Turned)>) {
        /// The height of what is not a knob, and of the circle of a knob.
        const HIGH: [f32; 2] = [40.0, 54.0];
        let title = one.title(self.kind());
        let (value, is_own) = self.knob_value(one);
        let range = self.knob_range(one);
        // A row that wraps has to know the size beforehand.
        let (_, place) = ui.allocate_space(vec2(width, KNOB.y));
        let below = Layout::top_down(Align::Min);
        let builder = UiBuilder::new().max_rect(place).layout(below);
        ui.scope_builder(builder.id_salt(one), |ui| {
            // While one is turned, the others are quiet.
            if self.turning.is_some_and(|turning| turning != one) {
                ui.multiply_opacity(0.3);
            }
            if range[0] == range[1] || one == Knob::Own(Dial::Birds) && !self.has_kinds() {
                ui.disable();
            }
            let words = one.words();
            if words.is_empty() && !one.is_switch() {
                let (text, goes_round) = (one.text(value), one == Knob::Angle);
                let turned = knob(ui, width, title, &text, value, range, goes_round, is_own);
                *change = turned.map(|turned| (one, turned)).or(change.take());
                return;
            }
            // In the middle beside the knobs.
            ui.add_space((HIGH[1] - HIGH[0]) / 2.0);
            let to = if one.is_switch() {
                chip(ui, title, value > 0.0).then_some(f32::from(value == 0.0))
            } else {
                let below = pos2(place.center().x, place.bottom() - 9.0);
                let (middle, font) = (Align2::CENTER_CENTER, sans(BODY - 1.0));
                ui.painter().text(below, middle, title, font, pencil());
                let choice = Segmented::new(words, value as usize).about(title);
                let choice = choice.height(HIGH[0]).fill(width);
                choice.show(ui).map(|k| k as f32)
            };
            *change = to.map(|to| (one, Turned::Done(to))).or(change.take());
        });
    }

    /// Whether beaker chooses among several birds for a puzzle.
    fn has_kinds(&self) -> bool {
        self.special_count() == 0 && self.count() > 1
    }

    /// Where the birds look.
    pub fn looks(&mut self, ui: &mut Ui, cx: &mut Cx) {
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
        let is_desk = cx.frame.is_desk();
        let mut chosen = None;
        row(ui, "looks", 6.0, is_desk, |row| {
            if !is_desk {
                // A phone has no room for another line.
                let high = widgets::touch_height(row.ui).min(40.0);
                question_beside(row, high, "Birds look");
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
            None if recipe.print_of(self.kind()).is_some() => &[],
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

    /// The color behind the birds.
    pub fn colors(&mut self, ui: &mut Ui, cx: &mut Cx) {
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
        if let Some(paper) = chosen {
            self.commit(|choice| choice.recipe.take_paper(paper, kind));
        }
    }

    /// The picture behind the birds, which is also the place of a scene.
    pub fn backgrounds(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let shelf = match self.kind().has_ground() {
            true => Shelf::Scenes,
            false => Shelf::Backgrounds,
        };
        self.few(ui, cx, shelf);
    }

    /// Leads to the page on which somebody says where birds can be in their photo.
    pub fn places_button(&mut self, ui: &mut Ui, cx: &mut Cx) {
        if chip(ui, "Places for birds", false) {
            cx.act(Action::Enter(Step::Places));
        }
    }

    /// The color of the heart, the letters and so on, on which the birds lie.
    pub fn sheets(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let usual = match self.kind() {
            Kind::Heart => ground::HEART,
            _ => ground::MAT,
        };
        let now = self.choice.recipe.sheet;
        let mut sheets = vec![(None, usual, "As usual")];
        let others = [ground::HEART, ground::MAT].into_iter();
        let others = others.filter(|color| *color != usual);
        let colors = others.chain(self.suiting_colors().iter().copied().skip(1));
        sheets.extend(colors.map(|color| (Some(color), color, "Color")));
        let mut chosen = None;
        row(ui, "sheets", 4.0, cx.frame.is_desk(), |row| {
            for (sheet, color, name) in sheets {
                let is_now = sheet == now;
                let paint = plain(Some(color));
                if row.item(is_now, |ui| swatch(ui, name, SWATCH, RADIO, is_now, paint)) {
                    chosen = Some(sheet);
                }
            }
        });
        if let Some(sheet) = chosen {
            self.commit(|choice| choice.recipe.sheet = sheet);
        }
    }

    /// Which motions there are in a collage.
    pub fn moves_of_birds(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let mut touched = None;
        row(ui, "moves", 6.0, cx.frame.is_desk(), |row| {
            for one in Move::ALL {
                let is_on = !self.choice.recipe.motion.off.contains(&one);
                if row.item(false, |ui| chip(ui, one.title(), is_on)) {
                    touched = Some(one);
                }
            }
        });
        if let Some(one) = touched {
            self.commit(|choice| {
                let off = &mut choice.recipe.motion.off;
                if !off.remove(&one) {
                    off.insert(one);
                }
            });
        }
    }

    pub fn prints(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let (now, mut chosen) = (self.choice.recipe.print, None);
        let prints = Technique::ALL.into_iter().map(Some);
        row(ui, "prints", 12.0, cx.frame.is_desk(), |row| {
            for (id, print) in (PRINTS..).zip([None].into_iter().chain(prints)) {
                let (name, is_now) = (print.map_or("Photo", print_title), print == now);
                let side = SMALL_TILE;
                if row.item(is_now, |ui| self.film.tile(ui, id, name, side, is_now)) {
                    chosen = Some(print);
                }
            }
        });
        if let Some(print) = chosen {
            self.commit(|choice| choice.recipe.print = print);
        }
    }

    pub fn formats(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let now = self.format(cx.frame);
        let screen = self.screen;
        let is_phone = !cx.frame.is_desk();
        let mut chosen = None;
        row(ui, "formats", 4.0, !is_phone, |row| {
            for format in Format::ALL {
                let [width, height] = format.size(screen).map(|side| side as f32);
                let size = vec2(width, height) * (FORMAT.y - 8.0) / width.max(height);
                let paint = |ui: &Ui, rect: Rect| {
                    let edge = Stroke::new(1.5_f32, ink());
                    ui.painter()
                        .rect_stroke(rect, 2.0, edge, StrokeKind::Inside);
                };
                let (name, is_now) = (format.title(is_phone), format == now);
                if row.item(is_now, |ui| tile(ui, name, size, FORMAT, is_now, paint)) {
                    chosen = Some(format);
                }
            }
        });
        if let Some(format) = chosen {
            self.commit(|choice| choice.recipe.format = Some(format));
        }
    }

    /// The birds to choose from: who is there, which ones are special in this design, and who is left out and why.
    pub fn people(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let (kind, is_scene) = (self.kind(), self.kind().has_ground());
        let seats = self.in_row();
        let left_out = self.left_out(&seats);
        let is_out = |bird: u32| left_out.iter().any(|(other, _)| *other == bird);
        let own = self.choice.out.iter().map(|&bird| (bird, "Taken out"));
        let out = own.chain(left_out.iter().copied());
        let out = out.map(|(bird, why)| (bird, Some(why.to_string()), None));
        let reason = |shown| self.scenes.left_out(shown?).map(|why| why.known.clone());
        let there = seats.iter().filter(|seat| !is_out(seat.bird));
        let there = there.map(|seat| (seat.bird, reason(seat.shown), Some(seat.id)));
        let mut birds = Vec::from_iter(there);
        // One of them can be special, such as the large one, or a few.
        let question = kind.which().filter(|_| birds.len() > 1);
        let most = self.choice.most_stars(kind, self.size);
        let mut stars = self.choice.stars.clone();
        stars.retain(|star| birds.iter().any(|(.., seat)| *seat == Some(*star)));
        stars.truncate(if question.is_some() { most } else { 0 });
        // Otherwise, those that are left out come first, because the others can be seen in the picture.
        birds.extend(out);
        if question.is_none() {
            birds.sort_by_key(|(_, reason, seat)| (seat.is_some(), reason.is_none()));
        }
        let unused = match is_scene || question.is_some() {
            true => Vec::new(),
            false => self.unused(&seats),
        };
        let (mut touched, mut is_auto) = (None, false);
        // The reasons come and go, and what is below stays where it is.
        let size = vec2(ui.available_width(), PORTRAIT + 2.0 * LINE - 1.0);
        let (_, place) = ui.allocate_space(size);
        let mut content = ui.new_child(UiBuilder::new().max_rect(place).id_salt("birds"));
        row(&mut content, "birds", 6.0, false, |row| {
            row.is_still = most > 1;
            if row.item(false, |ui| round(ui, Icon::Species, "Choose birds")) {
                cx.act(Action::Enter(Step::Birds));
            }
            // A computer has this button beside "Shuffle".
            if is_scene && !cx.frame.is_desk() {
                let arrange = Make::Animate(animation::Make::Arrange);
                if row.item(false, |ui| round(ui, Icon::Collages, "Auto position")) {
                    cx.act(Action::Make(arrange));
                }
            }
            if let Some(question) = question {
                question_beside(row, PORTRAIT, question);
                is_auto = chip_beside(row, PORTRAIT, ["Auto"; 2], stars.is_empty());
            }
            for (bird, reason, seat) in birds {
                let star = stars.iter().position(|star| seat == Some(*star));
                let is_held = seat.is_some() && seat == self.held || star.is_some();
                let is_full = question.is_some() && most > 1 && stars.len() == most;
                let is_used = !unused.contains(&bird) && !(is_full && star.is_none());
                let state = [is_held, seat.is_some(), is_used];
                let number = star.filter(|_| most > 1);
                if row.item(is_held, |ui| {
                    self.portrait(ui, cx, bird, reason.as_deref(), state, number)
                }) {
                    touched = Some((bird, seat));
                }
            }
        });
        match touched {
            Some((bird, None)) => self.put_in(vec![bird]),
            Some((_, Some(seat))) if question.is_some() => {
                // A second touch undoes the first.
                let was_there = stars.contains(&seat);
                stars.retain(|star| *star != seat);
                if most == 1 {
                    stars.clear();
                }
                if stars.len() == most {
                    let text = match kind {
                        Kind::Ribbons => "One bird for each row".into(),
                        _ => format!("At most {most} birds"),
                    };
                    return cx.act(Action::Say(text));
                }
                stars.extend((!was_there).then_some(seat));
                self.make_special(stars);
            }
            Some((_, seat)) => self.held = seat.filter(|_| seat != self.held),
            None if is_auto => self.make_special(Vec::new()),
            None => {}
        }
        if let Some(problem) = self.cast.problem() {
            super::quiet(ui, &format!("The birds could not be cut out: {problem}"));
        }
    }

    /// A bird in a circle, and why it is not in the collage. One that a pattern doesn't use is pale, and `star` is the
    /// number of a special one. Returns whether it was touched.
    fn portrait(
        &self,
        ui: &mut Ui,
        cx: &mut Cx,
        number: u32,
        reason: Option<&str>,
        [is_held, is_chosen, is_used]: [bool; 3],
        star: Option<usize>,
    ) -> bool {
        let side = PORTRAIT;
        let reason_below = reason.map(|reason| {
            let mut job = LayoutJob::simple(reason.into(), sans(SMALL), pencil(), 92.0);
            (job.wrap.max_rows, job.halign) = (2, Align::Center);
            job.sections[0].format.line_height = Some(LINE);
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
                if let Some(star) = star {
                    let corner = place.left_top() + Vec2::splat(side - 11.0);
                    let painter = ui.painter();
                    painter.circle_filled(corner, 11.0, style::paper());
                    painter.circle_filled(corner, 9.5, blue());
                    let (middle, font) = (Align2::CENTER_CENTER, sans(SMALL));
                    let number = (star + 1).to_string();
                    painter.text(corner, middle, number, font, style::paper());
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

#[cfg(test)]
impl Collages {
    /// Everything offered to somebody holding a bird with other photos.
    pub fn bird_actions(&self) -> Vec<String> {
        let (buttons, tabs) = self.actions(self.held.unwrap(), false, true);
        let names = buttons.into_iter().map(|verb| match verb {
            Verb::Do { text, .. } => text,
            _ => panic!("a bird action needs a button"),
        });
        names
            .chain(tabs.into_iter().map(|(name, _)| name.into()))
            .collect()
    }
}
