//! The title of a collage, and how it looks.

use std::sync::Arc;

use beaker::collage::title::{Edge, Spot};
use beaker::collage::{ground, Typeface};
use egui::{
    vec2, Align, Align2, Color32, FontId, Galley, Layout, Painter, Rect, Sense, Stroke, StrokeKind,
    Ui, Vec2, WidgetInfo,
};

use super::panels::{chip, swatch, text_field, RADIO, SWATCH};
use super::{quiet, Collages};
use crate::collage::Lettering;
use crate::frame::Frame;
use crate::style::{blue, field, ink, paper, pencil, rail, sans, serif, BODY, CORNER, SMALL};
use crate::view::photo::capital;
use crate::view::Cx;
use crate::widgets::{self, row, Row};

/// Where a title is shown in a font. A phone shows a part of the fourth, so that one sees that there are more.
const FONT: [f32; 2] = [104.0, 40.0];
/// Three rows of this height and a little more just fit on a phone.
pub const FIELD: f32 = 40.0;
/// How many are beside each other on a computer.
const FONTS_ON_DESK: f32 = 3.0;
/// The sizes of titles: what they are compared with the usual one, their names, and the letter that shows them.
const SIZES: [(f32, &str, f32); 4] = [
    (1.0, "Small", 13.0),
    (1.5, "Medium", 17.0),
    (2.0, "Large", 22.0),
    (3.0, "Huge", 28.0),
];
/// The lightness between a title and what is behind it, so that it can be read.
const CONTRAST: f32 = 25.0;

impl Collages {
    pub fn title(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let (kind, is_hand, is_desk) = (self.kind(), cx.frame == Frame::Hand, cx.frame.is_desk());
        if kind.pattern().is_some() {
            return quiet(ui, "Patterns have no title. Other designs can have one.");
        }
        if !kind.has_names() {
            self.title_field(ui);
        } else if is_hand {
            // Below each other, they would be too high for a phone.
            let size = vec2(ui.available_width(), widgets::touch_height(ui));
            let beside = Layout::right_to_left(Align::Center);
            ui.allocate_ui_with_layout(size, beside, |ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                self.names_chip(ui);
                self.title_field(ui);
            });
        } else {
            self.title_field(ui);
            ui.add_space(8.0);
            self.names_chip(ui);
        }
        let text = self.choice.recipe.title(kind).text;
        // On a computer, all panels are in one column, and the others are nearer without these.
        if text.is_empty() && is_desk {
            return;
        }
        let gap = if is_desk { 8.0 } else { 4.0 };
        ui.add_space(gap);
        let look = self.choice.recipe.lettering;
        let sample = if text.is_empty() { "Title" } else { &text };
        let font = self.font_row(ui, is_desk, Typeface::ALL, look.font, sample);
        ui.add_space(gap);
        let mut new = font.map(|font| Lettering { font, ..look });
        let groups = self.looks_of_title(look);
        let mut show = |row: &mut Row, group: Vec<Choice>| {
            for Choice {
                name,
                sign,
                is_now,
                look,
            } in group
            {
                let paint = |painter: &Painter, place: Rect| sign.paint(painter, place);
                // The row stays where it is, because something is chosen in each part of it.
                if row.item(false, |ui| swatch(ui, &name, SWATCH, RADIO, is_now, paint)) {
                    new = Some(look);
                }
            }
        };
        if is_desk {
            for (k, group) in groups.into_iter().enumerate() {
                row(ui, ("look", k), 4.0, true, |row| show(row, group));
            }
        } else {
            row(ui, "look", 4.0, false, |row| {
                for (k, group) in groups.into_iter().enumerate() {
                    if k > 0 {
                        row.item(false, |ui| ui.allocate_space(vec2(4.0, 1.0)));
                    }
                    show(row, group);
                }
            });
        }
        if let Some(look) = new {
            self.commit(|choice| choice.recipe.lettering = look);
        }
    }

    /// The same text in several fonts, to choose one.
    pub fn font_row(
        &mut self,
        ui: &mut Ui,
        is_desk: bool,
        fonts: &[Typeface],
        now: Typeface,
        text: &str,
    ) -> Option<Typeface> {
        let gap = 8.0;
        let size = match is_desk {
            true => ((ui.available_width() + gap) / FONTS_ON_DESK - gap).floor(),
            false => FONT[0],
        };
        let mut chosen = None;
        row(ui, "fonts", gap, is_desk, |row| {
            for &font in fonts {
                let is_now = font == now;
                let size = vec2(size, FONT[1]);
                if row.item(is_now, |ui| self.font_tile(ui, font, text, size, is_now)) {
                    chosen = Some(font);
                }
            }
        });
        chosen
    }

    fn font_tile(
        &mut self,
        ui: &mut Ui,
        font: Typeface,
        text: &str,
        size: Vec2,
        is_now: bool,
    ) -> bool {
        let (rect, response) = ui.allocate_exact_size(size, Sense::click());
        let name = capital(font.name());
        // Only what somebody sees is downloaded.
        if ui.is_rect_visible(rect) {
            let painter = ui.painter();
            painter.rect_filled(rect, CORNER, field());
            if is_now {
                let ring = Stroke::new(3.0_f32, blue());
                painter.rect_stroke(rect, CORNER, ring, StrokeKind::Inside);
            }
            let shown = self.fonts.shown(ui.ctx(), font, 17.0);
            let has_all = |id: &FontId| ui.fonts_mut(|fonts| fonts.has_glyphs(id, text));
            let (text, id, color) = match shown {
                // The title is in a font with more letters then.
                Some(id) if !has_all(&id) => (text, sans(BODY), ink()),
                Some(id) => (text, id, ink()),
                None => (&*name, sans(SMALL), pencil()),
            };
            let text = beginning(painter, text, id, color, rect.width() - 16.0);
            // Fonts differ in how high their letters are in a line.
            painter.galley(
                rect.center() - text.mesh_bounds.center().to_vec2(),
                text,
                color,
            );
        }
        widgets::focus_ring(ui, &response, rect);
        response.widget_info(|| WidgetInfo::selected(RADIO, true, is_now, &name));
        response.on_hover_text(&name).clicked()
    }

    fn title_field(&mut self, ui: &mut Ui) {
        let mut title = self.choice.recipe.title.clone();
        if text_field(ui, "collage title", &mut title, "Add a title", FIELD) {
            self.type_text(ui, |recipe| &mut recipe.title, title);
        }
    }

    /// Whether the names are below the birds.
    fn names_chip(&mut self, ui: &mut Ui) {
        let is_nameless = self.choice.recipe.is_nameless;
        if chip(ui, "Names of the birds", !is_nameless) {
            self.commit(|choice| choice.recipe.is_nameless = !is_nameless);
        }
    }
    /// What can be chosen about the look of a title, in groups.
    fn looks_of_title(&self, now: Lettering) -> [Vec<Choice>; 4] {
        let mut groups: [Vec<Choice>; 4] = Default::default();
        let mut add = |group: usize, name: &str, sign, is_now, look| {
            let name = capital(&name.replace('-', " "));
            groups[group].push(Choice {
                name,
                sign,
                is_now,
                look,
            });
        };
        for (size, name, high) in SIZES {
            let look = Lettering { size, ..now };
            add(0, name, Sign::Text("A", serif(high)), look == now, look);
        }
        for spot in Spot::ALL {
            let look = Lettering { spot, ..now };
            add(1, spot.name(), Sign::Spot(spot), look == now, look);
        }
        let arranged = self.stage.arranged.as_ref();
        let behind = arranged.and_then(|arranged| arranged.ground);
        let light = |color: [u8; 3]| ground::lab(color)[0];
        let behind = light(behind.unwrap_or(ground::PAPER));
        let mut colors = vec![(None, "As suits the background")];
        for &color in arranged.map_or(&[][..], |arranged| &arranged.colors) {
            if (light(color) - behind).abs() > CONTRAST {
                colors.push((Some(color), "Color of a bird"));
            }
        }
        colors.extend([(Some([0; 3]), "Black"), (Some([255; 3]), "White")]);
        // It stays when the background changes.
        if colors.iter().all(|(color, _)| *color != now.color) {
            colors.push((now.color, "Color"));
        }
        for (color, name) in colors {
            let sign = color.map_or(Sign::Text("Auto", sans(SMALL)), Sign::Color);
            let look = Lettering { color, ..now };
            add(2, name, sign, look == now, look);
        }
        // A second touch undoes the first.
        for (edge, name) in [(Edge::Outline, "Outline"), (Edge::Shadow, "Shadow")] {
            let is_now = now.edge == edge;
            let other = if is_now { Edge::Auto } else { edge };
            let look = Lettering { edge: other, ..now };
            add(3, name, Sign::Edge(edge), is_now, look);
        }
        let mut look = now;
        look.is_capital = !now.is_capital;
        let sign = Sign::Text("AA", serif(17.0));
        add(3, "Capitals", sign, now.is_capital, look);
        groups
    }
}

/// A button for the look of a title.
struct Choice {
    name: String,
    sign: Sign,
    is_now: bool,
    /// The look after a touch.
    look: Lettering,
}

/// What is on a button.
enum Sign {
    Text(&'static str, FontId),
    /// Where the title is on a page.
    Spot(Spot),
    Color([u8; 3]),
    /// A letter with something around it.
    Edge(Edge),
}

impl Sign {
    fn paint(&self, painter: &Painter, place: Rect) {
        let ground = match self {
            Self::Color([r, g, b]) => Color32::from_rgb(*r, *g, *b),
            _ => field(),
        };
        painter.rect_filled(place, 6.0, ground);
        let text = |by: [f32; 2], text: &str, font: &FontId, color| {
            let at = place.center() + by.into();
            painter.text(at, Align2::CENTER_CENTER, text, font.clone(), color);
        };
        match self {
            Self::Text(letters, font) => text([0.0; 2], letters, font, ink()),
            Self::Color(_) => {}
            Self::Spot(spot) => {
                let page = place.shrink2(vec2(5.0, 4.0));
                let line = Stroke::new(1.0_f32, pencil());
                painter.rect_stroke(page, 1.0, line, StrokeKind::Inside);
                let along = match spot {
                    Spot::TopLeft | Spot::BottomLeft => Align::Min,
                    Spot::Top | Spot::Bottom => Align::Center,
                    Spot::TopRight | Spot::BottomRight => Align::Max,
                };
                let down = match spot.is_below() {
                    true => Align::Max,
                    false => Align::Min,
                };
                let size = vec2(0.55 * page.width(), 3.0);
                let title = Align2([along, down]).align_size_within_rect(size, page.shrink(4.0));
                painter.rect_filled(title, 1.0, ink());
            }
            Self::Edge(edge) => {
                let font = serif(22.0);
                let (around, color, inside): (&[[f32; 2]], _, _) = match edge {
                    Edge::Outline => (&OUTLINE, ink(), paper()),
                    _ => (&[[2.5; 2]], rail(), ink()),
                };
                for by in around {
                    text(*by, "A", &font, color);
                }
                text([0.0; 2], "A", &font, inside);
            }
        }
    }
}

/// The letters below another one that are its outline.
const OUTLINE: [[f32; 2]; 4] = [[-1.5, -1.5], [1.5, -1.5], [-1.5, 1.5], [1.5, 1.5]];

/// The first words that have room. Only the look of the letters matters, so the others can be left out.
fn beginning(
    painter: &Painter,
    text: &str,
    mut font: FontId,
    color: Color32,
    room: f32,
) -> Arc<Galley> {
    /// A single word that is too long gets smaller, down to this size.
    const LEAST: f32 = 11.0;
    let text = text.trim();
    let wide = |text: &str| {
        let text = painter.layout_no_wrap(text.into(), font.clone(), color);
        text.size().x
    };
    let ends = text.match_indices(' ').map(|(end, _)| end);
    let ends = Vec::from_iter(ends.chain([text.len()]));
    let fits = ends.iter().rev().find(|end| wide(&text[..**end]) <= room);
    let text = &text[..*fits.unwrap_or(&ends[0])];
    if fits.is_none() {
        font.size = (font.size * 0.98 * room / wide(text)).max(LEAST);
    }
    widgets::elided(painter, text, font, color, room)
}
