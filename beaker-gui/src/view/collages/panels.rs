//! What can be changed about a collage: tabs on a phone, and a column on a computer.

use beaker::collage::ground;
use beaker::collage::print::Technique;
use egui::scroll_area::ScrollBarVisibility;
use egui::{
    pos2, vec2, Color32, Id, Rect, Role, ScrollArea, Sense, Stroke, StrokeKind, Ui, WidgetInfo,
};

use super::cast::{Cutting, Source};
use super::film::tile;
use super::{stage, Collages};
use crate::collage::{Format, Kind, Knob, Looks, Paper, PAPERS};
use crate::collection::around;
use crate::style::{blue, field, hair, ink, pencil, sans, BODY, SMALL};
use crate::view::{Cx, Drawer, Tab, Tone};
use crate::widgets::{self, knob, Button, Turned};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Panel {
    Design,
    Adjust,
    Paper,
    Print,
    Format,
    Birds,
}

impl Panel {
    const ALL: [Self; 6] = [
        Self::Design,
        Self::Adjust,
        Self::Paper,
        Self::Print,
        Self::Format,
        Self::Birds,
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

impl Drawer for Collages {
    fn tabs(&self, cx: &Cx) -> Vec<Tab> {
        let tabs = Panel::all(cx).iter().map(|panel| Tab {
            name: panel.title(),
            value: String::new(),
            tone: Tone::Any,
        });
        tabs.collect()
    }

    fn show(&mut self, tab: usize, ui: &mut Ui, cx: &mut Cx) {
        let Some(panel) = Panel::all(cx).get(tab) else {
            return;
        };
        ui.spacing_mut().item_spacing.y = 0.0;
        ui.add_space(3.0);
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
        true
    }
}

impl Collages {
    pub fn designs(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let side = if cx.frame.is_desk() {
            TILE_ON_DESK
        } else {
            TILE
        };
        let now = self.kind();
        let mut chosen = None;
        let kinds = Kind::suiting(self.count());
        let tiles = |ui: &mut Ui| {
            for kind in kinds {
                let id = kind as u32;
                if kind != now && self.film.is_impossible(id) {
                    continue;
                }
                if self.film.tile(ui, id, kind.title(), side, kind == now) {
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
            let area = ScrollArea::horizontal().auto_shrink(false);
            area.show(ui, |ui| {
                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = 12.0;
                    ui.add_space(4.0);
                    tiles(ui);
                    ui.add_space(4.0);
                });
            });
        } else {
            row(ui, "designs", cx, 8.0, |ui, _| tiles(ui));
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
                self.type_text(|recipe| &mut recipe.word, word);
            }
            ui.add_space(10.0);
        }
        let (first, more) = self.choice.recipe.knobs(kind);
        let has_more = !more.is_empty();
        let mut change = None;
        let shown = first
            .into_iter()
            .chain(more.into_iter().filter(|_| self.is_more));
        let shown = Vec::from_iter(shown);
        row(ui, "knobs", cx, 8.0, |ui, _| {
            for one in shown {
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
        });
        if let Some((one, turned)) = change {
            self.turn(one, turned);
        }
        // Patterns look where their symmetry wants it.
        if kind.pattern().is_none() {
            ui.add_space(6.0);
            self.looks(ui, cx);
        }
    }

    fn knob(&self, ui: &mut Ui, one: Knob, kind: Kind) -> Option<Turned> {
        let (value, is_own) = self.choice.recipe.value(one, kind);
        let range = one.range(kind);
        // While one is turned, the others are quiet.
        let is_quiet = self.turning.is_some_and(|turning| turning != one);
        ui.scope(|ui| {
            if is_quiet {
                ui.multiply_opacity(0.3);
            }
            let text = one.text(value);
            knob(ui, one.title(kind), &text, value, range, is_own)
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
            ("To the middle", Looks::Middle),
            ("Outward", Looks::Outward),
            ("All one way", Looks::OneWay),
            ("As in the photo", Looks::Photo),
            ("Where I point", pinned),
        ];
        let mut chosen = None;
        row(ui, "looks", cx, 6.0, |ui, _| {
            for (text, looks) in choices {
                let is_on = match looks {
                    Looks::OneWay => matches!(now, Looks::OneWay | Looks::Left | Looks::Right),
                    _ => looks == now,
                };
                if chip(ui, text, is_on) {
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
        let can_be_empty = self.choice.recipe.print.is_none()
            && !matches!(kind, Kind::Flower | Kind::Kaleidoscope);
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
        let out = self.out();
        let is_out = |number: &u32| out.iter().any(|(other, _)| other == number);
        let ready = self.ready();
        let there = ready.iter().copied().filter(|number| !is_out(number));
        let there = there.map(|number| (number, None));
        let left = out.iter().map(|(number, reason)| (*number, Some(*reason)));
        let all = Vec::from_iter(left.chain(there));
        row(ui, "birds", cx, 6.0, |ui, cx| {
            for (number, reason) in all {
                if self.portrait(ui, cx, number, reason) {
                    touched = Some((number, reason.is_some()));
                }
            }
        });
        if let Some((number, is_out)) = touched {
            if is_out {
                self.commit(|choice| {
                    if !choice.out.remove(&number) {
                        choice.wanted.insert(number);
                    }
                });
            } else {
                self.held = if self.held == Some(number) {
                    None
                } else {
                    Some(number)
                };
            }
        }
        ui.add_space(5.0);
        let mut chosen = None;
        let source = self.cast.source.clone();
        row(ui, "sources", cx, 6.0, |ui, _| {
            if let Some(Source::Chosen(items)) = &source {
                let text = format!("Your {}", beaker::count(items.len(), "bird"));
                chip(ui, &text, true);
                if chip(ui, "All that is shown", false) {
                    chosen = Some(None);
                }
                return;
            }
            let choices = [
                ("One of each species", Source::Species),
                ("One of each series", Source::Photos),
            ];
            for (text, one) in choices {
                if chip(ui, text, source.as_ref() == Some(&one)) {
                    chosen = Some(Some(one));
                }
            }
        });
        if let Some(source) = chosen {
            self.choose(source);
        }
        if Cutting::now() == Cutting::Impossible {
            ui.add_space(8.0);
            let text =
                "This device cannot cut out birds, so your own photos become round pictures.";
            super::quiet(ui, text);
        }
        if let Some(problem) = &self.cast.problem {
            ui.add_space(8.0);
            super::quiet(ui, &format!("The birds could not be cut out: {problem}"));
        }
    }

    /// A bird in a circle, and why it is not in the collage. Returns whether it was touched.
    fn portrait(&self, ui: &mut Ui, cx: &mut Cx, number: u32, reason: Option<&str>) -> bool {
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
            let photo = &cx.collection.photos[item.photo];
            let part = photo.size().zip(item.bird);
            let part = part.map(|(size, bird)| around(size, &photo.birds()[bird], false, 1.0, 0.8));
            let picture = cx.picture(ui, place.size(), item.photo, part);
            let shade = if reason.is_some() { 0.45 } else { 1.0 };
            circle(ui, place, picture, shade);
            if self.held == Some(number) {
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
fn row(ui: &mut Ui, name: &str, cx: &mut Cx, gap: f32, content: impl FnOnce(&mut Ui, &mut Cx)) {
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

/// A picture in a circle.
fn circle(ui: &Ui, place: Rect, picture: Option<crate::tiles::Picture>, shade: f32) {
    let painter = ui.painter();
    let (center, radius) = (place.center(), place.width() / 2.0);
    let Some(picture) = picture else {
        painter.circle_filled(center, radius, field());
        return;
    };
    let mut mesh = egui::Mesh::with_texture(picture.texture);
    let color = Color32::WHITE.gamma_multiply(shade);
    let mut add = |at: egui::Pos2| {
        let share = (at - place.min) / place.size();
        let uv = picture.uv.min + share * picture.uv.size();
        mesh.vertices
            .push(egui::epaint::Vertex { pos: at, uv, color });
    };
    add(center);
    const SIDES: u32 = 48;
    for k in 0..SIDES {
        let angle = k as f32 / SIDES as f32 * std::f32::consts::TAU;
        add(center + egui::Vec2::angled(angle) * radius);
    }
    for k in 0..SIDES {
        mesh.indices.extend([0, 1 + k, 1 + (k + 1) % SIDES]);
    }
    painter.add(mesh);
}
