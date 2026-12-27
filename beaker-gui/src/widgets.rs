//! Widgets that more than one view uses. All of them can be used with the keyboard and have names for screen readers.

mod calendar;
mod dial;
mod grid;
mod histogram;
mod index;

use egui::text::LayoutJob;
use egui::{
    pos2, vec2, Color32, FontId, Galley, Id, Key, Painter, Popup, Pos2, Rect, Response, Role,
    Sense, Shape, Stroke, StrokeKind, Ui, WidgetInfo,
};
use std::sync::Arc;

use crate::frame::Frame;
use crate::style::{
    bold, medium, sans, serif, BLUE, BUTTON, CORNER, FIELD, INK, LABEL, PENCIL, RED, WELL,
};

pub use calendar::calendar;
pub use dial::dial;
pub use grid::{columns, justified, sections, Did, Grid, Tile, Tiles};
pub use histogram::histogram;
pub use index::Index;

/// Whether keys are for the view: nobody is typing, and no menu or dialog is open.
pub fn has_keys(ctx: &egui::Context) -> bool {
    let is_covered = ctx.memory(|memory| memory.top_modal_layer().is_some());
    !(is_covered || ctx.text_edit_focused() || Popup::is_any_open(ctx))
}

/// Whether a key without Ctrl or Alt was pressed, if keys are for the view.
pub fn pressed(ui: &Ui, key: Key) -> bool {
    has_keys(ui) && ui.input_mut(|input| input.consume_key(egui::Modifiers::NONE, key))
}

/// Whether the screen is that of a phone, where everything that can be touched needs more room and there is no keyboard.
pub fn is_phone(ctx: &egui::Context) -> bool {
    !Frame::of(ctx.content_rect().size()).is_desk()
}

/// The least height of something to touch or click.
pub fn touch_height(ctx: &egui::Context) -> f32 {
    if is_phone(ctx) {
        40.0
    } else {
        BUTTON
    }
}

/// How a button looks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Look {
    Plain,
    /// The one main action, or a switch that is on.
    Main,
    /// Something that the owner decided.
    Own,
    /// Text only.
    Bare,
    /// Pale, and without effect.
    Off,
}

pub struct Button<'a> {
    text: &'a str,
    key: Option<&'a str>,
    look: Look,
    is_menu: bool,
    font: FontId,
    name: Option<&'a str>,
    height: Option<f32>,
    wide: Option<f32>,
    count: usize,
    selected: Option<bool>,
    fill: Option<Color32>,
    color: Color32,
    is_enabled: bool,
}

impl<'a> Button<'a> {
    pub fn new(text: &'a str) -> Self {
        Self {
            text,
            key: None,
            look: Look::Plain,
            is_menu: false,
            font: medium(15.0),
            name: None,
            height: None,
            wide: None,
            count: 0,
            selected: None,
            fill: None,
            color: INK,
            is_enabled: true,
        }
    }

    /// Prints the key that does the same on the button, if the screen is large enough for a computer with keys.
    pub fn key(mut self, key: &'a str) -> Self {
        self.key = Some(key);
        self
    }

    pub fn look(mut self, look: Look) -> Self {
        self.look = look;
        self
    }

    /// Otherwise it is as high as a finger or a mouse needs.
    pub fn height(mut self, height: f32) -> Self {
        self.height = Some(height);
        self
    }

    /// Makes it this wide, with the text in the middle.
    pub fn wide(mut self, width: Option<f32>) -> Self {
        self.wide = width;
        self
    }

    /// A number behind the text, in the color of what the owner did. 0 is not shown.
    pub fn count(mut self, count: usize) -> Self {
        self.count = count;
        self
    }

    /// Marks a switch as on or off.
    pub fn on(mut self, is_on: bool) -> Self {
        self.selected = Some(is_on);
        if is_on {
            self.look = Look::Main;
        }
        self
    }

    /// Adds a triangle, because it opens something.
    pub fn menu(mut self) -> Self {
        self.is_menu = true;
        self
    }

    pub fn font(mut self, font: FontId) -> Self {
        self.font = font;
        self
    }

    /// The color of the text.
    pub fn color(mut self, color: Color32) -> Self {
        self.color = color;
        self
    }

    pub fn fill(mut self, fill: Color32) -> Self {
        self.fill = Some(fill);
        self
    }

    /// A button that is pale and does nothing if there is nothing to do.
    pub fn enabled(mut self, is_enabled: bool) -> Self {
        self.is_enabled = is_enabled;
        self
    }

    /// For screen readers, if the text does not say enough.
    pub fn name(mut self, name: &'a str) -> Self {
        self.name = Some(name);
        self
    }

    pub fn show(self, ui: &mut Ui) -> Response {
        ui.add(self)
    }
}

impl egui::Widget for Button<'_> {
    fn ui(self, ui: &mut Ui) -> Response {
        let is_dark = matches!(self.look, Look::Main | Look::Own);
        let color = if is_dark { Color32::WHITE } else { self.color };
        let height = self.height.unwrap_or_else(|| touch_height(ui));
        let is_off = !self.is_enabled || self.look == Look::Off;
        let text = ui
            .painter()
            .layout_no_wrap(self.text.into(), self.font.clone(), color);
        let count = (self.count > 0).then(|| {
            let font = FontId::new(self.font.size, bold(1.0).family);
            let color = if is_dark { Color32::WHITE } else { BLUE };
            ui.painter()
                .layout_no_wrap(self.count.to_string(), font, color)
        });
        let count_width = count.as_ref().map_or(0.0, |count| 6.0 + count.size().x);
        let key = self.key.filter(|_| !is_phone(ui)).map(|key| {
            ui.painter()
                .layout_no_wrap(key.into(), medium(12.5), PENCIL)
        });
        let key_width = key.as_ref().map_or(0.0, |key| 7.0 + key_width(key));
        let menu_width = if self.is_menu { 16.0 } else { 0.0 };
        let padding = match self.look {
            Look::Bare => 8.0,
            _ => 11.0,
        };
        let content = text.size().x + count_width + key_width + menu_width;
        // Short words such as "All" are still wide enough for a finger.
        let least = if is_phone(ui) { 40.0 } else { 0.0 };
        let width = self
            .wide
            .unwrap_or((2.0 * padding + content).ceil().max(least));
        let is_enabled = !is_off && ui.is_enabled();
        let sense = if is_off {
            Sense::hover()
        } else {
            Sense::click()
        };
        let (rect, response) = ui.allocate_exact_size(vec2(width, height), sense);
        if ui.is_rect_visible(rect) {
            let is_hovered = response.hovered() && is_enabled;
            let fill = match self.look {
                Look::Plain if is_hovered => Color32::WHITE,
                Look::Plain | Look::Off => self.fill.unwrap_or(LABEL),
                Look::Main if is_hovered => Color32::from_gray(0x33),
                Look::Main => INK,
                Look::Own if is_hovered => BLUE.gamma_multiply(0.85),
                Look::Own => BLUE,
                Look::Bare if is_hovered => Color32::from_black_alpha(18),
                Look::Bare => Color32::TRANSPARENT,
            };
            let mut painter = ui.painter().clone();
            if is_off {
                painter.multiply_opacity(0.38);
            }
            painter.rect_filled(rect, CORNER, fill);
            let mut x = (rect.center().x - content / 2.0).max(rect.left() + 2.0);
            let mut put = |galley: Arc<Galley>| {
                let y = rect.center().y - galley.size().y / 2.0;
                let width = galley.size().x;
                painter.galley(pos2(x, y), galley, color);
                x += width;
            };
            put(text);
            if let Some(count) = count {
                x += 6.0;
                let y = rect.center().y - count.size().y / 2.0;
                let width = count.size().x;
                painter.galley(pos2(x, y), count, color);
                x += width;
            }
            if let Some(key) = key {
                paint_key(&painter, pos2(x + 7.0, rect.center().y), key, is_dark);
            }
            if self.is_menu {
                triangle(&painter, pos2(x + 11.0, rect.center().y), color);
            }
            focus_ring(ui, &response, rect);
        }
        let name = self.name.unwrap_or(self.text);
        response.widget_info(|| WidgetInfo {
            selected: self.selected,
            ..WidgetInfo::labeled(Role::Button, is_enabled, name)
        });
        response
    }
}

fn key_width(key: &Galley) -> f32 {
    (key.size().x + 9.0).max(18.0).ceil()
}

/// Paints the name of a key in its frame, and returns the width.
fn paint_key(painter: &Painter, left: Pos2, key: Arc<Galley>, is_on_dark: bool) -> f32 {
    let (line, text) = if is_on_dark {
        (Color32::from_white_alpha(0x88), Color32::WHITE)
    } else {
        (Color32::from_gray(0x8a), PENCIL)
    };
    let size = vec2(key_width(&key), 18.0);
    let rect = Rect::from_min_size(left - vec2(0.0, 9.0), size);
    let rect = Rect::from_min_size(rect.min.round(), rect.size());
    painter.rect_stroke(rect, CORNER, Stroke::new(1.0_f32, line), StrokeKind::Inside);
    let at = rect.center() - key.size() / 2.0;
    painter.galley_with_override_text_color(at, key, text);
    size.x
}

/// The name of a key in a line of text.
pub fn key(ui: &mut Ui, key: &str) {
    let key = ui
        .painter()
        .layout_no_wrap(key.into(), medium(12.5), PENCIL);
    let (rect, _) = ui.allocate_exact_size(vec2(key_width(&key), 18.0), Sense::hover());
    paint_key(ui.painter(), rect.left_center(), key, false);
}

/// The triangle of something that opens a menu.
fn triangle(painter: &Painter, center: Pos2, color: Color32) {
    let points = [vec2(-4.5, -2.5), vec2(4.5, -2.5), vec2(0.0, 2.5)].map(|corner| center + corner);
    painter.add(Shape::convex_polygon(points.into(), color, Stroke::NONE));
}

/// Shows which widget the keyboard acts on.
pub fn focus_ring(ui: &Ui, response: &Response, rect: Rect) {
    if response.has_focus() {
        let painter = ui.painter();
        painter.rect_stroke(
            rect,
            CORNER,
            Stroke::new(1.0_f32, LABEL),
            StrokeKind::Outside,
        );
        painter.rect_stroke(
            rect.expand(1.0),
            CORNER,
            Stroke::new(1.5_f32, INK),
            StrokeKind::Outside,
        );
    }
}

/// An option: a card with its count at the right, blue if it is chosen.
pub fn option(ui: &mut Ui, text: &str, is_on: bool, count: Option<usize>, width: f32) -> Response {
    let height = if is_phone(ui) { 42.0 } else { 32.0 };
    let (rect, response) = ui.allocate_exact_size(vec2(width, height), Sense::click());
    let (fill, color, pale) = match is_on {
        true => (BLUE, Color32::WHITE, Color32::from_white_alpha(0xd0)),
        false if response.hovered() => (Color32::WHITE, INK, PENCIL),
        false => (LABEL, INK, PENCIL),
    };
    let painter = ui.painter();
    painter.rect_filled(rect, CORNER, fill);
    let count = count.map(|count| beaker::watch::grouped(count as u64));
    let size = if is_phone(ui) { 15.0 } else { 14.0 };
    let count = painter.layout_no_wrap(count.unwrap_or_default(), sans(size - 1.0), pale);
    let room = rect.width() - 22.0 - count.size().x;
    let text_shown = elided(painter, text, medium(size), color, room);
    let middle = |galley: &Galley| rect.center().y - galley.size().y / 2.0;
    let at = pos2(rect.left() + 9.0, middle(&text_shown));
    painter.galley(at, text_shown, color);
    let at = pos2(rect.right() - 8.0 - count.size().x, middle(&count));
    painter.galley(at, count, pale);
    focus_ring(ui, &response, rect);
    response.widget_info(|| WidgetInfo::selected(Role::Button, true, is_on, text));
    response
}

fn check_mark(painter: &Painter, center: Pos2, scale: f32, color: Color32) {
    let points =
        [vec2(-5.0, 0.5), vec2(-1.5, 4.5), vec2(5.0, -4.5)].map(|corner| center + corner * scale);
    painter.line(points.into(), Stroke::new(2.0 * scale, color));
}

/// A horizontal line that is exactly one pixel or point high and never blurred.
pub fn line(painter: &Painter, left: f32, right: f32, y: f32, color: Color32) {
    let pixels = painter.pixels_per_point();
    let y = (y * pixels).round() / pixels;
    let rect = Rect::from_min_max(
        pos2(left, y),
        pos2(right, y + pixels.round().max(1.0) / pixels),
    );
    painter.rect_filled(rect, 0.0, color);
}

/// Text in one line that ends in `…` if it is longer than `width`.
pub fn elided(
    painter: &Painter,
    text: &str,
    font: FontId,
    color: Color32,
    width: f32,
) -> Arc<Galley> {
    lines(painter, text, font, color, width, 1, None)
}

/// Text in at most `most` lines.
pub fn lines(
    painter: &Painter,
    text: &str,
    font: FontId,
    color: Color32,
    width: f32,
    most: usize,
    line_height: Option<f32>,
) -> Arc<Galley> {
    let mut job = LayoutJob::simple(text.into(), font, color, width);
    job.wrap.max_rows = most;
    if let Some(section) = job.sections.first_mut() {
        section.format.line_height = line_height;
    }
    painter.layout_job(job)
}

/// Words in a line of the sentence.
pub fn said(ui: &mut Ui, text: &str, size: f32) -> Response {
    let (response, _) = in_line(ui, text, serif(size), INK, Sense::hover());
    response.widget_info(|| WidgetInfo::labeled(Role::Heading, true, text));
    response
}

/// Tells screen readers about a title that is painted at this place. It takes clicks.
pub fn painted_title(ui: &Ui, rect: Rect, id: egui::Id, text: &str) -> Response {
    let response = ui.interact(rect, id, Sense::CLICK);
    response.widget_info(|| WidgetInfo::labeled(Role::Heading, true, text));
    response
}

/// Quiet text in a line of controls.
pub fn note(ui: &mut Ui, text: &str) -> Response {
    let (response, _) = in_line(ui, text, sans(15.0), PENCIL, Sense::hover());
    response.widget_info(|| WidgetInfo::labeled(Role::Label, true, text));
    response
}

/// Text centered in the height of a button, so that everything in the line fits together.
fn in_line(
    ui: &mut Ui,
    text: &str,
    font: FontId,
    color: Color32,
    sense: Sense,
) -> (Response, Rect) {
    let width = ui.available_width();
    let galley = elided(ui.painter(), text, font, color, width);
    let (rect, response) = ui.allocate_exact_size(vec2(galley.size().x, BUTTON), sense);
    let at = pos2(rect.left(), rect.center().y - galley.size().y / 2.0);
    let text = Rect::from_min_size(at, galley.size());
    ui.painter().galley(at, galley, color);
    (response, text)
}

/// One step of the path, such as `Life list /`. A click goes back there.
pub fn crumb(ui: &mut Ui, text: &str) -> Response {
    let spacing = ui.spacing().item_spacing.x;
    ui.spacing_mut().item_spacing.x = 8.0;
    let (response, rect) = in_line(ui, text, serif(21.0), PENCIL, Sense::click());
    if response.hovered() || response.has_focus() {
        line(
            ui.painter(),
            rect.left(),
            rect.right(),
            rect.bottom() - 2.0,
            PENCIL,
        );
    }
    response.widget_info(|| WidgetInfo::labeled(Role::Link, true, text));
    in_line(
        ui,
        "/",
        serif(21.0),
        Color32::from_gray(0x80),
        Sense::hover(),
    );
    ui.spacing_mut().item_spacing.x = spacing;
    response.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// A part of the filter, in words. A click removes it.
pub fn word(ui: &mut Ui, text: &str) -> Response {
    let galley = ui.painter().layout_no_wrap(text.into(), serif(16.0), INK);
    let size = vec2(galley.size().x + 40.0, touch_height(ui).min(38.0));
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let fill = if response.hovered() {
        Color32::WHITE
    } else {
        LABEL
    };
    ui.painter().rect_filled(rect, CORNER, fill);
    let at = pos2(rect.left() + 9.0, rect.center().y - galley.size().y / 2.0);
    ui.painter().galley(at, galley, INK);
    let center = pos2(rect.right() - 13.5, rect.center().y + 0.5);
    let color = if response.hovered() { INK } else { PENCIL };
    cross(ui.painter(), center, 3.6, color);
    focus_ring(ui, &response, rect);
    response.widget_info(|| {
        WidgetInfo::labeled(Role::Button, true, format!("Remove the filter {text}"))
    });
    response.on_hover_text("Remove this filter")
}

fn cross(painter: &Painter, center: Pos2, half: f32, color: Color32) {
    for corner in [vec2(half, half), vec2(half, -half)] {
        painter.line_segment(
            [center - corner, center + corner],
            Stroke::new(1.4_f32, color),
        );
    }
}

/// Choices side by side, of which one is chosen.
pub struct Segmented<'a> {
    choices: &'a [&'a str],
    chosen: usize,
    own: Option<usize>,
    bad: Option<usize>,
    /// The ground, if the choice is dark instead of light.
    dark: Option<Color32>,
    height: Option<f32>,
    /// The width of all choices together, or that of each one if they are below each other.
    width: Option<f32>,
    is_column: bool,
}

impl<'a> Segmented<'a> {
    pub fn new(choices: &'a [&'a str], chosen: usize) -> Self {
        Self {
            choices,
            chosen,
            own: None,
            bad: None,
            dark: None,
            height: None,
            width: None,
            is_column: false,
        }
    }

    /// Makes a choice blue when it is chosen, because it stands for what the owner did.
    pub fn own(mut self, choice: usize) -> Self {
        self.own = Some(choice);
        self
    }

    /// Makes a choice red when it is chosen, because it rejects something.
    pub fn bad(mut self, choice: usize) -> Self {
        self.bad = Some(choice);
        self
    }

    /// For light grounds.
    pub fn dark(mut self, well: Color32) -> Self {
        self.dark = Some(well);
        self
    }

    /// For the strip.
    pub fn tall(mut self) -> Self {
        self.height = Some(40.0);
        self
    }

    /// As wide as the area, with equal choices.
    pub fn fill(mut self, width: f32) -> Self {
        self.width = Some(width);
        self
    }

    /// Puts the choices below each other, each this wide.
    pub fn column(mut self, width: Option<f32>) -> Self {
        if width.is_some() {
            (self.width, self.is_column) = (width, true);
        }
        self
    }

    /// Returns the choice that was clicked.
    pub fn show(self, ui: &mut Ui) -> Option<usize> {
        let layout = |text: &&str| {
            let painter = ui.painter();
            painter.layout_no_wrap(text.to_string(), medium(15.0), Color32::PLACEHOLDER)
        };
        let texts = Vec::from_iter(self.choices.iter().map(layout));
        let height = self.height.unwrap_or_else(|| touch_height(ui));
        let gaps = 2.0 * (texts.len() + 1) as f32;
        let natural = |text: &Arc<Galley>| (text.size().x + 20.0).ceil();
        let size = match self.width {
            Some(width) if self.is_column => vec2(width, texts.len() as f32 * (height - 2.0) + 2.0),
            Some(width) => vec2(width, height),
            None => vec2(texts.iter().map(natural).sum::<f32>() + gaps, height),
        };
        let equal = self
            .width
            .map(|width| (width - gaps) / texts.len() as f32)
            .filter(|_| !self.is_column);
        let (rect, group) = ui.allocate_exact_size(size, Sense::hover());
        ui.painter()
            .rect_filled(rect, 4.0, self.dark.unwrap_or(WELL));
        let (mut at, mut clicked) = (rect.min + vec2(2.0, 2.0), None);
        for (k, text) in texts.into_iter().enumerate() {
            let width = match equal {
                _ if self.is_column => rect.width() - 4.0,
                Some(width) => width,
                None => natural(&text),
            };
            let place = Rect::from_min_size(at, vec2(width, height - 4.0));
            if self.is_column {
                at.y += height - 2.0;
            } else {
                at.x += width + 2.0;
            }
            let is_chosen = k == self.chosen;
            // The gap belongs to the choice, so that a finger does not miss it.
            let response = ui.interact(place.expand(2.0), group.id.with(k), Sense::click());
            let (fill, color) = match is_chosen {
                true if self.own == Some(k) => (BLUE, Color32::WHITE),
                true if self.bad == Some(k) => (RED, Color32::WHITE),
                true if self.dark.is_some() => (INK, Color32::WHITE),
                true => (LABEL, INK),
                false if response.hovered() => (Color32::from_white_alpha(60), INK),
                false => (Color32::TRANSPARENT, INK),
            };
            ui.painter().rect_filled(place, CORNER, fill);
            let at = place.center() - text.size() / 2.0;
            ui.painter()
                .galley_with_override_text_color(at, text, color);
            focus_ring(ui, &response, place);
            response.widget_info(|| {
                WidgetInfo::selected(Role::RadioButton, true, is_chosen, self.choices[k])
            });
            if response.clicked() {
                clicked = Some(k);
            }
        }
        clicked
    }
}

/// A box with a check mark, or without one. The line around it takes the touch.
pub fn check_box(painter: &Painter, place: Rect, is_on: bool) {
    if is_on {
        painter.rect_filled(place, CORNER, BLUE);
        check_mark(painter, place.center(), 1.0, Color32::WHITE);
    } else {
        let edge = Stroke::new(1.5_f32, INK);
        painter.rect_stroke(place, CORNER, edge, StrokeKind::Inside);
    }
}

/// How often keys that go back or forth were pressed while a widget has the focus: the difference.
pub fn steps<const N: usize>(ui: &Ui, response: &Response, back: [Key; N], forth: [Key; N]) -> f32 {
    if !response.has_focus() {
        return 0.0;
    }
    ui.memory_mut(|memory| {
        let filter = egui::EventFilter {
            horizontal_arrows: true,
            vertical_arrows: true,
            ..Default::default()
        };
        memory.set_focus_lock_filter(response.id, filter);
    });
    ui.input_mut(|input| {
        let mut count = |keys: [Key; N]| {
            let one = |key| input.count_and_consume_key(egui::Modifiers::NONE, key);
            keys.into_iter().map(one).sum::<usize>() as f32
        };
        count(forth) - count(back)
    })
}

/// Text that does something when it is clicked.
pub fn link(ui: &mut Ui, text: &str) -> Response {
    let galley = elided(ui.painter(), text, sans(15.0), INK, ui.available_width());
    let height = touch_height(ui).max(galley.size().y + 2.0);
    let size = vec2(galley.size().x, height);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let at = pos2(rect.left(), rect.center().y - galley.size().y / 2.0);
    let y = at.y + galley.size().y;
    ui.painter().galley(at, galley, INK);
    line(ui.painter(), rect.left(), rect.right(), y, INK);
    focus_ring(ui, &response, rect);
    response.widget_info(|| WidgetInfo::labeled(Role::Link, true, text));
    response.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// A heading in a column or panel.
pub fn heading(ui: &mut Ui, text: &str) {
    let label = egui::Label::new(egui::RichText::new(text).font(bold(15.0)).color(INK));
    ui.add(label);
}

/// A field for a search. `id` can be given the focus from elsewhere.
pub fn search(ui: &mut Ui, id: Id, text: &mut String, hint: &str, height: f32) -> Response {
    let size = vec2(ui.available_width(), height);
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    ui.painter().rect_filled(rect, CORNER, FIELD);
    // Safari enlarges the page for smaller letters.
    let font = sans(16.0);
    let shown = egui::RichText::new(hint).font(font.clone()).color(PENCIL);
    let edit = egui::TextEdit::singleline(text)
        .id(id)
        .frame(egui::Frame::NONE)
        .font(font)
        .hint_text(shown)
        .align(egui::Align2::LEFT_CENTER);
    let inner = Rect::from_min_max(rect.min + vec2(11.0, 0.0), rect.max - vec2(40.0, 0.0));
    let mut response = ui.put(inner, edit).accessible_name(hint);
    if !text.is_empty() {
        let place = rect.with_min_x(rect.right() - 40.0);
        let clear = ui.interact(place, id.with("clear"), Sense::click());
        cross(ui.painter(), place.center(), 4.5, PENCIL);
        clear.widget_info(|| WidgetInfo::labeled(Role::Button, true, "Clear the search"));
        if clear.clicked() {
            text.clear();
            response.mark_changed();
        }
    }
    response
}

/// Marks a tile as selected: a flag at its top right corner. A click on it changes the selection.
pub fn flag(painter: &Painter, tile: Rect) {
    let flag = flag_place(tile);
    painter.rect_filled(flag, 0.0, BLUE);
    let points =
        [vec2(-7.0, 1.0), vec2(-2.0, 7.0), vec2(7.0, -6.0)].map(|corner| flag.center() + corner);
    painter.line(points.into(), Stroke::new(2.8_f32, Color32::WHITE));
}

/// The outline of a flag, on the tile under the pointer.
fn empty_flag(painter: &Painter, tile: Rect) {
    let flag = flag_place(tile);
    painter.rect_filled(flag, 0.0, Color32::from_white_alpha(150));
    painter.rect_stroke(flag, 0.0, Stroke::new(1.5_f32, BLUE), StrokeKind::Inside);
}

fn flag_place(tile: Rect) -> Rect {
    Rect::from_min_size(
        pos2(tile.right() - 36.0, tile.top() - 6.0),
        vec2(27.0, 37.0),
    )
}

/// Marks a photo that the owner keeps.
pub fn kept_frame(painter: &Painter, tile: Rect) {
    painter.rect_stroke(tile, 0.0, Stroke::new(4.0_f32, BLUE), StrokeKind::Inside);
}

/// Marks a photo that the owner rejected.
pub fn rejected_cross(painter: &Painter, tile: Rect) {
    let inner = tile.shrink(10.0);
    for (width, color) in [(7.5_f32, Color32::from_white_alpha(140)), (5.0, RED)] {
        let stroke = Stroke::new(width, color);
        painter.line_segment([inner.left_top(), inner.right_bottom()], stroke);
        painter.line_segment([inner.right_top(), inner.left_bottom()], stroke);
    }
}

/// Marks a photo that beaker proposes to keep.
pub fn proposed_frame(painter: &Painter, tile: Rect) {
    let tile = tile.expand(0.5);
    let corners = [
        tile.left_top(),
        tile.right_top(),
        tile.right_bottom(),
        tile.left_bottom(),
        tile.left_top(),
    ];
    painter.extend(Shape::dashed_line(
        &corners,
        Stroke::new(3.0_f32, INK),
        9.0,
        6.0,
    ));
}
