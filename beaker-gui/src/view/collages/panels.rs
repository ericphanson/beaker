//! What can be changed about a collage: tabs on a phone, and a column on a computer.

use beaker::collage::ground;
use beaker::collage::print::Technique;
use egui::scroll_area::ScrollBarVisibility;
use egui::{
    pos2, vec2, Color32, Id, Rect, Role, ScrollArea, Sense, Stroke, StrokeKind, Ui, WidgetInfo,
};

use super::choose::close_up;
use super::film::tile;
use super::{stage, Collages};
use crate::collage::{Format, Kind, Knob, Looks, Paper, MOST_LETTERS, PAPERS};
use crate::frame::Frame;
use crate::nav::Step;
use crate::style::{blue, hair, ink, pencil, sans, BODY, SMALL};
use crate::view::{Action, Cx, Drawer, Tab, Tone};
use crate::widgets::{self, knob, Button, Turned, KNOB};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Panel {
    Design,
    Birds,
    Adjust,
    Paper,
    Print,
    Format,
}

impl Panel {
    const ALL: [Self; 6] = [
        Self::Design,
        Self::Birds,
        Self::Adjust,
        Self::Paper,
        Self::Print,
        Self::Format,
    ];

    /// On a computer, the designs are below the picture.
    fn all(cx: &Cx) -> &'static [Self] {
        &Self::ALL[usize::from(cx.frame.is_desk())..]
    }

    fn title(self) -> &'static str {
        match self {
            Self::Design => "Design",
            Self::Adjust => "Adjust",
            Self::Paper => "Paper",
            Self::Print => "Print",
            Self::Format => "Format",
            Self::Birds => "Birds",
        }
    }
}

/// The previews of prints have the numbers from here.
pub const PRINTS: u32 = 100;
/// The side of the pictures by which designs are chosen.
const TILE: f32 = 84.0;
const TILE_ON_DESK: f32 = 96.0;
const PORTRAIT: f32 = 56.0;
/// The height of the picture on which the piece of a photo is dragged.
const PICKER: f32 = 156.0;
const PICKER_ON_DESK: f32 = 220.0;

impl Drawer for Collages {
    fn tabs(&self, cx: &Cx) -> Vec<Tab> {
        if self.shows_others(cx) {
            return self.other_photos_tab(cx).into_iter().collect();
        }
        let tabs = Panel::all(cx).iter().map(|panel| Tab {
            name: panel.title(),
            value: String::new(),
            tone: Tone::Any,
        });
        tabs.collect()
    }

    fn show(&mut self, tab: usize, ui: &mut Ui, cx: &mut Cx) {
        ui.spacing_mut().item_spacing.y = 0.0;
        ui.add_space(3.0);
        if self.shows_others(cx) {
            return self.other_photos(ui, cx);
        }
        let Some(panel) = Panel::all(cx).get(tab) else {
            return;
        };
        match panel {
            Panel::Design => self.designs(ui, cx),
            Panel::Adjust => self.adjust(ui, cx),
            Panel::Paper => self.paper(ui, cx),
            Panel::Print => self.prints(ui, cx),
            Panel::Format => self.formats(ui, cx),
            Panel::Birds => self.members(ui, cx),
        }
    }

    fn is_low(&self) -> bool {
        !self.kind().is_from_photo()
    }
}

impl Collages {
    /// While a bird is held, a phone shows the other photos of it here. A computer has room for them below the picture.
    fn shows_others(&self, cx: &Cx) -> bool {
        self.held.is_some() && !cx.frame.is_desk()
    }

    pub fn designs(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let side = if cx.frame.is_desk() {
            TILE_ON_DESK
        } else {
            TILE
        };
        let now = self.kind();
        let mut chosen = None;
        let count = self.count();
        let kinds = Kind::suiting(count);
        // One bird has other designs, which begin at the left.
        let name = if count < 2 {
            "designs of one"
        } else {
            "designs"
        };
        let tiles = |ui: &mut Ui| {
            for kind in kinds {
                let id = kind as u32;
                if kind != now && self.film.is_impossible(id) {
                    continue;
                }
                if self.film.tile(ui, id, kind.title(count), side, kind == now) {
                    chosen = Some(kind);
                }
            }
        };
        if cx.frame.is_desk() {
            // A wheel moves the film, because nothing else can scroll here.
            if ui.rect_contains_pointer(ui.max_rect()) {
                ui.input_mut(|input| {
                    let by = &mut input.smooth_scroll_delta;
                    *by = vec2(by.x + by.y, 0.0);
                });
            }
            let area = ScrollArea::horizontal().id_salt(name).auto_shrink(false);
            area.show(ui, |ui| {
                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = 12.0;
                    ui.add_space(4.0);
                    tiles(ui);
                    ui.add_space(4.0);
                });
            });
        } else {
            row(ui, name, cx, 8.0, |ui, _| tiles(ui));
        }
        if let Some(kind) = chosen {
            self.design(kind);
        }
    }

    fn adjust(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let kind = self.kind();
        if kind == Kind::Word {
            let mut word = self.choice.recipe.word.clone();
            if text_field(
                ui,
                "collage word",
                &mut word,
                "A word",
                cx.nav.over.is_none(),
            ) {
                let word = word.chars().take(MOST_LETTERS).collect();
                self.type_text(|recipe| &mut recipe.word, word);
            }
            ui.add_space(10.0);
        }
        let (mut first, more) = self.choice.recipe.knobs(kind);
        if kind.is_from_photo() {
            first.extend([Knob::Piece, Knob::Angle]);
        }
        let has_more = !more.is_empty();
        let mut change = None;
        let shown = first
            .into_iter()
            .chain(more.into_iter().filter(|_| self.is_more));
        let shown = Vec::from_iter(shown);
        // On a phone, the picker is beside the knobs, because a finger on it moves the piece, and cannot scroll to it.
        let is_beside = kind.is_from_photo() && cx.frame == Frame::Hand;
        let across = ui.available_width();
        if is_beside {
            let two = 2.0 * KNOB.x + 6.0;
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                self.picker(ui, vec2(across - two - 10.0, PICKER));
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
                    for two in shown.chunks(2) {
                        let turned = ui.horizontal(|ui| self.knobs(ui, two, false)).inner;
                        change = change.take().or(turned);
                    }
                });
            });
        } else {
            row(ui, "knobs", cx, 8.0, |ui, _| {
                change = self.knobs(ui, &shown, has_more);
            });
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
            ui.add_space(6.0);
            self.looks(ui, cx);
        }
    }

    /// Shows these knobs, and a button for the others. Returns what was done to one.
    fn knobs(&mut self, ui: &mut Ui, shown: &[Knob], has_more: bool) -> Option<(Knob, Turned)> {
        let kind = self.kind();
        let mut change = None;
        for &one in shown {
            if let Some(turned) = self.knob(ui, one, kind) {
                change = Some((one, turned));
            }
        }
        if has_more && !self.is_more {
            let more = Button::new("More").look(widgets::Look::Bare);
            if more.height(56.0).show(ui).clicked() {
                self.is_more = true;
            }
        }
        change
    }

    fn knob(&self, ui: &mut Ui, one: Knob, kind: Kind) -> Option<Turned> {
        let (value, is_own) = self.knob_value(one);
        let range = one.range(kind);
        // While one is turned, the others are quiet.
        let is_quiet = self.turning.is_some_and(|turning| turning != one);
        ui.scope(|ui| {
            if is_quiet {
                ui.multiply_opacity(0.3);
            }
            let text = one.text(value);
            let goes_round = one == Knob::Angle;
            knob(ui, one.title(kind), &text, value, range, goes_round, is_own)
        })
        .inner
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
        let mut chosen = None;
        row(ui, "looks", cx, 6.0, |ui, _| {
            for (text, looks) in choices {
                if chip(ui, text, looks == now) {
                    chosen = Some(looks);
                }
            }
        });
        if let Some(looks) = chosen {
            self.commit(|choice| choice.recipe.tune(kind).looks = Some(looks));
        }
    }

    fn paper(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let kind = self.kind();
        let suiting = self.stage.arranged.as_ref();
        let suiting = suiting.map_or(Vec::new(), |arranged| arranged.colors.clone());
        let mut own = suiting.iter().copied();
        let auto = own.next().unwrap_or(ground::PAPER);
        let mut papers = vec![(Paper::Auto, auto, "Suits the birds".to_string())];
        papers.extend(own.map(|color| (Paper::Color(color), color, "Color of a bird".into())));
        let fixed = PAPERS.into_iter();
        papers.extend(fixed.map(|(name, color)| (Paper::Color(color), color, name.into())));
        // The paper is a part of a print, and some patterns fill the picture.
        let can_be_empty = self.choice.recipe.print.is_none() && !kind.is_from_photo();
        let now = self.choice.recipe.paper;
        let mut chosen = None;
        row(ui, "papers", cx, 4.0, |ui, _| {
            for (paper, color, name) in papers {
                if swatch(ui, &name, Some(color), paper == now) {
                    chosen = Some(paper);
                }
            }
            if can_be_empty && swatch(ui, "Transparent", None, now == Paper::Transparent) {
                chosen = Some(Paper::Transparent);
            }
        });
        if let Some(paper) = chosen {
            self.commit(|choice| choice.recipe.paper = paper);
        }
        if kind.has_sheet() && self.choice.recipe.print.is_none() {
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
            row(ui, "sheets", cx, 4.0, |ui, _| {
                for (sheet, color, name) in sheets {
                    if swatch(ui, &name, Some(color), sheet == now) {
                        chosen = Some(sheet);
                    }
                }
            });
            if let Some(sheet) = chosen {
                self.commit(|choice| choice.recipe.sheet = sheet);
            }
        }
        if kind.pattern().is_none() {
            ui.add_space(8.0);
            let mut title = self.choice.recipe.title.clone();
            let is_free = cx.nav.over.is_none();
            if text_field(ui, "collage title", &mut title, "Add a title", is_free) {
                self.type_text(|recipe| &mut recipe.title, title);
            }
        }
        if kind.has_names() {
            ui.add_space(8.0);
            let is_nameless = self.choice.recipe.is_nameless;
            if chip(ui, "Names of the birds", !is_nameless) {
                self.commit(|choice| choice.recipe.is_nameless = !is_nameless);
            }
        }
    }

    fn prints(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let now = self.choice.recipe.print;
        let side = if cx.frame.is_desk() { 80.0 } else { TILE };
        let mut chosen = None;
        row(ui, "prints", cx, 10.0, |ui, _| {
            if self.film.tile(ui, PRINTS, "Photo", side, now.is_none()) {
                chosen = Some(None);
            }
            for (k, technique) in Technique::ALL.into_iter().enumerate() {
                let id = PRINTS + 1 + k as u32;
                let name = print_title(technique);
                if self.film.tile(ui, id, name, side, now == Some(technique)) {
                    chosen = Some(Some(technique));
                }
            }
        });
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
        row(ui, "formats", cx, 10.0, |ui, _| {
            for format in Format::ALL {
                let [width, height] = format.size(screen).map(|side| side as f32);
                let size = vec2(width, height) * (0.74 * side / width.max(height));
                let paint = |ui: &Ui, rect: Rect| {
                    let edge = Stroke::new(1.5_f32, ink());
                    ui.painter()
                        .rect_stroke(rect, 2.0, edge, StrokeKind::Inside);
                };
                if tile(ui, format.title(is_phone), size, side, format == now, paint) {
                    chosen = Some(format);
                }
            }
        });
        if let Some(format) = chosen {
            self.commit(|choice| choice.recipe.format = Some(format));
        }
    }

    fn members(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let mut touched = None;
        // Those that are out come first, because the others can be seen in the picture.
        let seats = self.seats();
        let left_out = self.left_out(&seats);
        let is_out = |bird: u32| left_out.iter().any(|(other, _)| *other == bird);
        let own = self.choice.out.iter().map(|&bird| (bird, "Taken out"));
        let out = own.chain(left_out.iter().copied());
        let out = Vec::from_iter(out.map(|(bird, why)| (bird, Some(why), None)));
        let there = seats.iter().filter(|seat| !is_out(seat.bird));
        let there = there.map(|seat| (seat.bird, None, Some(seat.id)));
        // On a computer, many portraits would push it off the screen.
        let is_desk = cx.frame.is_desk();
        let choose = |ui: &mut Ui, cx: &mut Cx, wide: Option<f32>| {
            let button = Button::new("Choose birds").wide(wide);
            let height = widgets::touch_height(ui);
            if button.height(height).show(ui).clicked() {
                cx.act(Action::Enter(Step::Birds));
            }
        };
        if is_desk {
            choose(ui, cx, None);
            ui.add_space(10.0);
        }
        row(ui, "birds", cx, 6.0, |ui, cx| {
            for (bird, reason, seat) in out.into_iter().chain(there) {
                let is_held = seat.is_some() && seat == self.held;
                if self.portrait(ui, cx, bird, reason, is_held) {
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
        if !is_desk {
            // There is just enough room for it.
            ui.add_space(1.0);
            choose(ui, cx, Some(ui.available_width()));
        }
        if let Some(problem) = &self.cast.problem {
            ui.add_space(8.0);
            super::quiet(ui, &format!("The birds could not be cut out: {problem}"));
        }
    }

    /// A bird in a circle, and why it is not in the collage. Returns whether it was touched.
    fn portrait(
        &self,
        ui: &mut Ui,
        cx: &mut Cx,
        number: u32,
        reason: Option<&str>,
        is_held: bool,
    ) -> bool {
        let width = if reason.is_some() { 92.0 } else { PORTRAIT };
        let size = vec2(width, PORTRAIT + if reason.is_some() { 20.0 } else { 4.0 });
        let (rect, response) = ui.allocate_exact_size(size, Sense::click());
        let item = self.cast.item(number);
        let name = cx.collection.name(item).1;
        let name = name.map(|name| name.english.as_ref().unwrap_or(&name.scientific));
        let name = name.map_or("A bird", |name| name).to_string();
        if ui.is_rect_visible(rect) {
            let place = Rect::from_min_size(
                pos2(rect.center().x - PORTRAIT / 2.0, rect.top()),
                vec2(PORTRAIT, PORTRAIT),
            )
            .shrink(2.0);
            let opacity = if reason.is_some() { 0.45 } else { 1.0 };
            close_up(ui, cx, place, item, opacity);
            if is_held {
                let ring = Stroke::new(3.0_f32, blue());
                ui.painter()
                    .circle_stroke(place.center(), place.width() / 2.0, ring);
            }
            if let Some(reason) = reason {
                let painter = ui.painter();
                let text = widgets::elided(painter, reason, sans(SMALL), pencil(), width);
                let at = pos2(rect.center().x - text.size().x / 2.0, place.bottom() + 3.0);
                painter.galley(at, text, pencil());
            }
        }
        widgets::focus_ring(ui, &response, rect);
        let is_in = reason.is_none();
        let text = match reason {
            Some(reason) => format!("{name}, left out: {reason}. Put it in"),
            None => name,
        };
        response.widget_info(|| WidgetInfo::selected(Role::Button, true, is_in, &text));
        response.on_hover_text(&text).clicked()
    }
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

/// Things beside each other. On a phone a finger moves them to the side, and on a computer they go on in the next line.
pub fn row(ui: &mut Ui, name: &str, cx: &mut Cx, gap: f32, content: impl FnOnce(&mut Ui, &mut Cx)) {
    if cx.frame.is_desk() {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(gap, gap);
            content(ui, cx);
        });
        return;
    }
    let area = ScrollArea::horizontal().id_salt(name);
    let area = area.auto_shrink([false, true]);
    let area = area.scroll_bar_visibility(ScrollBarVisibility::AlwaysHidden);
    area.show(ui, |ui| {
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            ui.add_space(3.0);
            content(ui, cx);
            ui.add_space(3.0);
        });
    });
}

/// A choice in a word or two. Returns whether it was touched.
fn chip(ui: &mut Ui, text: &str, is_on: bool) -> bool {
    let height = widgets::touch_height(ui).min(40.0);
    Button::new(text)
        .on(is_on)
        .height(height)
        .font(sans(BODY))
        .show(ui)
        .clicked()
}

/// A color, or none. Returns whether it was touched.
fn swatch(ui: &mut Ui, name: &str, color: Option<[u8; 3]>, is_chosen: bool) -> bool {
    let side = widgets::touch_height(ui).max(38.0);
    let (rect, response) = ui.allocate_exact_size(vec2(side, side + 6.0), Sense::click());
    let place = Rect::from_center_size(rect.center(), vec2(side, side)).shrink(4.0);
    let painter = ui.painter();
    match color {
        Some([r, g, b]) => {
            painter.rect_filled(place, 6.0, Color32::from_rgb(r, g, b));
        }
        None => stage::checkers(painter, place),
    }
    painter.rect_stroke(place, 6.0, Stroke::new(1.0_f32, hair()), StrokeKind::Inside);
    if is_chosen {
        let ring = Stroke::new(3.0_f32, blue());
        painter.rect_stroke(place, 6.0, ring, StrokeKind::Outside);
    }
    widgets::focus_ring(ui, &response, rect);
    response.widget_info(|| WidgetInfo::selected(Role::RadioButton, true, is_chosen, name));
    response.on_hover_text(name).clicked()
}

/// A text field. Returns whether the text has changed.
fn text_field(ui: &mut Ui, id: &str, text: &mut String, hint: &str, is_free: bool) -> bool {
    let response = widgets::search(ui, Id::unique(id), text, hint, 44.0);
    // The keyboard of a phone only opens for a touch that the page knows.
    #[cfg(target_arch = "wasm32")]
    if is_free {
        let rect = response.interact_rect;
        crate::web::typing(rect.left(), rect.top(), rect.right(), rect.bottom());
    }
    #[cfg(not(target_arch = "wasm32"))]
    let _ = is_free;
    response.changed()
}
