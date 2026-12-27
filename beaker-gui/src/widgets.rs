//! Widgets that more than one view uses. All of them can be used with the keyboard and have names for screen readers.

mod calendar;
mod dial;
mod grid;
mod histogram;
mod index;

use egui::text::LayoutJob;
use egui::{
    pos2, vec2, Align2, Color32, FontId, Galley, Id, Key, Painter, Popup, Pos2, Rect, Response,
    Role, Sense, Shape, Stroke, StrokeKind, Ui, Vec2, WidgetInfo,
};
use std::sync::Arc;

use crate::style::{
    bold, medium, sans, serif, BLUE, BUTTON, CORNER, FIELD, INK, LABEL, PAGE, PENCIL, RAIL, RED,
    WELL,
};

pub use calendar::calendar;
pub use dial::dial;
pub use grid::{columns, justified, Did, Grid, Tile, Tiles};
pub use histogram::histogram;

/// Whether keys are for the view: nobody is typing, and no menu or dialog is open.
pub fn has_keys(ctx: &egui::Context) -> bool {
    let is_covered = ctx.memory(|memory| memory.top_modal_layer().is_some());
    !(is_covered || ctx.text_edit_focused() || Popup::is_any_open(ctx))
}

/// Whether a key without Ctrl or Alt was pressed, if keys are for the view.
pub fn pressed(ui: &Ui, key: Key) -> bool {
    has_keys(ui) && ui.input_mut(|input| input.consume_key(egui::Modifiers::NONE, key))
}

/// Whether the screen is as narrow as that of a phone. Then there is one column, and no keyboard.
pub fn is_narrow(ctx: &egui::Context) -> bool {
    ctx.content_rect().width() < 700.0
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
}

pub struct Button<'a> {
    text: &'a str,
    key: Option<&'a str>,
    look: Look,
    is_menu: bool,
    font: FontId,
    name: Option<&'a str>,
    height: f32,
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
            height: BUTTON,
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

    /// For the one thing to do on an empty screen.
    pub fn tall(mut self) -> Self {
        self.height = 42.0;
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

    /// Adds a triangle. Use `menu` to show what opens.
    fn opens_menu(mut self) -> Self {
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
        let text = ui
            .painter()
            .layout_no_wrap(self.text.into(), self.font.clone(), color);
        let key = self.key.filter(|_| !is_narrow(ui)).map(|key| {
            ui.painter()
                .layout_no_wrap(key.into(), medium(12.5), PENCIL)
        });
        let key_width = key.as_ref().map_or(0.0, |key| 7.0 + key_width(key));
        let menu_width = if self.is_menu { 16.0 } else { 0.0 };
        let padding = match self.look {
            Look::Bare => 8.0,
            _ if self.height > BUTTON => 20.0,
            _ => 11.0,
        };
        let width = 2.0 * padding + text.size().x + key_width + menu_width;
        let is_enabled = self.is_enabled && ui.is_enabled();
        let sense = if self.is_enabled {
            Sense::click()
        } else {
            Sense::hover()
        };
        let (rect, response) = ui.allocate_exact_size(vec2(width.ceil(), self.height), sense);
        if ui.is_rect_visible(rect) {
            let is_hovered = response.hovered() && is_enabled;
            let fill = match self.look {
                Look::Plain if is_hovered => Color32::WHITE,
                Look::Plain => self.fill.unwrap_or(LABEL),
                Look::Main if is_hovered => Color32::from_gray(0x33),
                Look::Main => INK,
                Look::Own if is_hovered => BLUE.gamma_multiply(0.85),
                Look::Own => BLUE,
                Look::Bare if is_hovered => Color32::from_black_alpha(18),
                Look::Bare => Color32::TRANSPARENT,
            };
            let mut painter = ui.painter().clone();
            if !self.is_enabled {
                painter.multiply_opacity(0.5);
            }
            painter.rect_filled(rect, CORNER, fill);
            let mut x = rect.left() + padding;
            let mut put = |galley: Arc<Galley>| {
                let y = rect.center().y - galley.size().y / 2.0;
                let width = galley.size().x;
                painter.galley(pos2(x, y), galley, color);
                x += width;
            };
            put(text);
            if let Some(key) = key {
                paint_key(&painter, pos2(x + 7.0, rect.center().y), key, is_dark);
            }
            if self.is_menu {
                triangle(
                    &painter,
                    pos2(rect.right() - padding - 5.0, rect.center().y),
                    color,
                );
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

/// A button that opens a menu.
pub fn menu<R>(
    ui: &mut Ui,
    button: Button,
    content: impl FnOnce(&mut Ui) -> R,
) -> (Response, Option<R>) {
    let button = button.opens_menu().show(ui);
    let menu = Popup::menu(&button).gap(2.0).show(|ui| {
        ui.spacing_mut().item_spacing.y = 0.0;
        content(ui)
    });
    (button, menu.map(|menu| menu.inner))
}

/// A line of a menu, with a check mark if it is the one that is chosen now.
pub fn menu_item(ui: &mut Ui, text: &str, is_chosen: bool) -> Response {
    let galley = ui.painter().layout_no_wrap(text.into(), sans(15.0), INK);
    let width = ui.available_width().max(galley.size().x + 44.0);
    let (rect, response) = ui.allocate_exact_size(vec2(width, 28.0), Sense::click());
    if response.hovered() || response.has_focus() {
        ui.painter().rect_filled(rect, CORNER, PAGE);
    }
    if is_chosen {
        check_mark(
            ui.painter(),
            pos2(rect.left() + 14.0, rect.center().y),
            1.0,
            INK,
        );
    }
    let at = pos2(rect.left() + 28.0, rect.center().y - galley.size().y / 2.0);
    ui.painter().galley(at, galley, INK);
    response.widget_info(|| WidgetInfo::selected(Role::MenuItemRadio, true, is_chosen, text));
    response
}

/// One line that separates the parts of a menu.
pub fn menu_line(ui: &mut Ui) {
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 9.0), Sense::hover());
    line(
        ui.painter(),
        rect.left(),
        rect.right(),
        rect.center().y,
        WELL,
    );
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
pub fn said(ui: &mut Ui, text: &str) -> Response {
    let (response, _) = in_line(ui, text, serif(21.0), INK, Sense::hover());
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

/// The tab of a place. The one that is open has the color of the page below it.
pub fn tab(ui: &mut Ui, text: &str, is_open: bool, size: egui::Vec2) -> Response {
    let font = if is_open { bold(15.5) } else { medium(15.5) };
    let galley = ui.painter().layout_no_wrap(text.into(), font, INK);
    let margin = if size.x > 0.0 { 6.0 } else { 30.0 };
    let size = vec2(size.x.max(galley.size().x + margin), size.y);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let round = egui::CornerRadius {
        nw: 4,
        ne: 4,
        sw: 0,
        se: 0,
    };
    if is_open {
        ui.painter().rect_filled(rect, round, PAGE);
    } else if response.hovered() {
        ui.painter()
            .rect_filled(rect, round, Color32::from_white_alpha(50));
    }
    ui.painter()
        .galley(rect.center() - galley.size() / 2.0, galley, INK);
    focus_ring(ui, &response, rect.shrink(3.0));
    response.widget_info(|| WidgetInfo::selected(Role::Tab, true, is_open, text));
    response
}

/// A part of the filter, in words. A click removes it.
pub fn word(ui: &mut Ui, text: &str) -> Response {
    let galley = ui.painter().layout_no_wrap(text.into(), serif(18.0), INK);
    let size = vec2(galley.size().x + 36.0, BUTTON);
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
    off: Option<usize>,
}

impl<'a> Segmented<'a> {
    pub fn new(choices: &'a [&'a str], chosen: usize) -> Self {
        Self {
            choices,
            chosen,
            own: None,
            off: None,
        }
    }

    /// Makes a choice blue when it is chosen, because it stands for what the owner did.
    pub fn own(mut self, choice: usize) -> Self {
        self.own = Some(choice);
        self
    }

    /// Makes a choice unavailable.
    pub fn off(mut self, choice: Option<usize>) -> Self {
        self.off = choice;
        self
    }

    /// Returns the choice that was clicked.
    pub fn show(self, ui: &mut Ui) -> Option<usize> {
        let layout = |text: &&str| {
            let painter = ui.painter();
            painter.layout_no_wrap(text.to_string(), medium(15.0), Color32::PLACEHOLDER)
        };
        let texts = Vec::from_iter(self.choices.iter().map(layout));
        let widths = Vec::from_iter(texts.iter().map(|text| (text.size().x + 20.0).ceil()));
        let gaps = 2.0 * (texts.len() + 1) as f32;
        let size = vec2(widths.iter().sum::<f32>() + gaps, BUTTON);
        let (rect, group) = ui.allocate_exact_size(size, Sense::hover());
        ui.painter().rect_filled(rect, 4.0, WELL);
        let (mut x, mut clicked) = (rect.left() + 2.0, None);
        for (k, (text, width)) in texts.into_iter().zip(widths).enumerate() {
            let place = Rect::from_min_size(pos2(x, rect.top() + 2.0), vec2(width, BUTTON - 4.0));
            x += width + 2.0;
            let (is_chosen, is_on) = (k == self.chosen, self.off != Some(k));
            let sense = if is_on {
                Sense::click()
            } else {
                Sense::hover()
            };
            let response = ui.interact(place, group.id.with(k), sense);
            let (fill, color) = match (is_chosen, self.own == Some(k)) {
                (true, true) => (BLUE, Color32::WHITE),
                (true, false) => (LABEL, INK),
                _ if !is_on => (Color32::TRANSPARENT, Color32::from_gray(0x60)),
                _ if response.hovered() => (Color32::from_white_alpha(60), INK),
                _ => (Color32::TRANSPARENT, INK),
            };
            ui.painter().rect_filled(place, CORNER, fill);
            let at = place.center() - text.size() / 2.0;
            ui.painter()
                .galley_with_override_text_color(at, text, color);
            focus_ring(ui, &response, place);
            response.widget_info(|| {
                WidgetInfo::selected(Role::RadioButton, is_on, is_chosen, self.choices[k])
            });
            if response.clicked() {
                clicked = Some(k);
            }
        }
        clicked
    }
}

/// A box to check, with an optional number at the right edge. Returns whether it was clicked.
pub fn check(ui: &mut Ui, text: &str, is_on: bool, count: Option<usize>) -> bool {
    let count = count
        .map(|count| beaker::watch::grouped(count as u64))
        .unwrap_or_default();
    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), 23.0), Sense::click());
    let painter = ui.painter();
    let place = Rect::from_center_size(pos2(rect.left() + 7.5, rect.center().y), Vec2::splat(15.0));
    let fill = if is_on { INK } else { Color32::TRANSPARENT };
    painter.rect(
        place,
        2.0,
        fill,
        Stroke::new(1.5_f32, INK),
        StrokeKind::Inside,
    );
    if is_on {
        check_mark(painter, place.center(), 0.8, Color32::WHITE);
    }
    painter.text(
        rect.right_center(),
        Align2::RIGHT_CENTER,
        &count,
        sans(15.0),
        PENCIL,
    );
    let text_at = pos2(rect.left() + 23.0, rect.center().y);
    let room = rect.width() - 30.0 - 8.0 * count.len() as f32;
    let galley = elided(painter, text, sans(15.0), INK, room);
    painter.galley(text_at - vec2(0.0, galley.size().y / 2.0), galley, INK);
    focus_ring(ui, &response, rect);
    response.widget_info(|| WidgetInfo::selected(Role::CheckBox, true, is_on, text));
    response.clicked()
}

/// A slider from 0 to 1. The response is `changed` while it is dragged.
pub fn slider(ui: &mut Ui, name: &str, value: &mut f32, width: f32) -> Response {
    let (rect, mut response) = ui.allocate_exact_size(vec2(width, 22.0), Sense::click_and_drag());
    let before = *value;
    if let Some(pointer) = response.interact_pointer_pos() {
        *value = egui::remap_clamp(pointer.x, rect.x_range(), 0.0..=1.0);
    }
    *value += 0.05
        * steps(
            ui,
            &response,
            [Key::ArrowLeft, Key::ArrowDown],
            [Key::ArrowRight, Key::ArrowUp],
        );
    *value = value.clamp(0.0, 1.0);
    if *value != before {
        response.mark_changed();
    }
    let x = egui::lerp(rect.x_range(), *value);
    let painter = ui.painter();
    let rail = |from: f32, to: f32, color| {
        let y = rect.center().y;
        painter.rect_filled(
            Rect::from_min_max(pos2(from, y - 1.5), pos2(to, y + 1.5)),
            2.0,
            color,
        );
    };
    rail(rect.left(), rect.right(), RAIL);
    rail(rect.left(), x, INK);
    let handle = Rect::from_center_size(pos2(x, rect.center().y), vec2(9.0, 17.0));
    painter.rect_filled(handle.expand(2.0), 3.0, PAGE);
    painter.rect_filled(handle, 2.0, INK);
    focus_ring(ui, &response, rect.expand2(vec2(6.0, 0.0)));
    let percent = f64::from(*value * 100.0).round();
    response.widget_info(|| WidgetInfo::slider(true, percent, name));
    response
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
    let galley = ui.painter().layout_no_wrap(text.into(), sans(15.0), INK);
    let (rect, response) = ui.allocate_exact_size(galley.size() + vec2(0.0, 2.0), Sense::click());
    ui.painter().galley(rect.min, galley, INK);
    line(
        ui.painter(),
        rect.left(),
        rect.right(),
        rect.bottom() - 2.0,
        INK,
    );
    focus_ring(ui, &response, rect);
    response.widget_info(|| WidgetInfo::labeled(Role::Link, true, text));
    response.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// A heading in a column or panel.
pub fn heading(ui: &mut Ui, text: &str) {
    let label = egui::Label::new(egui::RichText::new(text).font(bold(15.0)).color(INK));
    ui.add(label);
}

/// The field for the search. `/` goes there from anywhere.
pub fn search(ui: &mut Ui, text: &mut String, width: f32) -> Response {
    let (rect, _) = ui.allocate_exact_size(vec2(width, BUTTON), Sense::hover());
    let id = search_id();
    let has_focus = ui.memory(|memory| memory.has_focus(id));
    let fill = if has_focus || !text.is_empty() {
        LABEL
    } else {
        FIELD
    };
    ui.painter().rect_filled(rect, CORNER, fill);
    let hint = egui::RichText::new("Search names, folders, files")
        .font(sans(15.0))
        .color(PENCIL);
    let edit = egui::TextEdit::singleline(text)
        .id(id)
        .frame(egui::Frame::NONE)
        .font(sans(15.0))
        .hint_text(hint)
        .align(egui::Align2::LEFT_CENTER);
    let inner = Rect::from_min_max(rect.min + vec2(9.0, 0.0), rect.max - vec2(32.0, 0.0));
    let mut response = ui.put(inner, edit);
    response = response.accessible_name("Search names, folders, files");
    let end = pos2(rect.right() - 18.0, rect.center().y);
    if text.is_empty() {
        if !is_narrow(ui) {
            let key = ui
                .painter()
                .layout_no_wrap("/".into(), medium(12.5), PENCIL);
            paint_key(ui.painter(), end - vec2(9.0, 0.0), key, false);
        }
    } else {
        let place = Rect::from_center_size(end, Vec2::splat(24.0));
        let clear = ui.interact(place, id.with("clear"), Sense::click());
        cross(ui.painter(), end, 4.0, PENCIL);
        clear.widget_info(|| WidgetInfo::labeled(Role::Button, true, "Clear the search"));
        if clear.clicked() {
            text.clear();
            response.mark_changed();
        }
    }
    response
}

pub fn search_id() -> Id {
    Id::unique("search")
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
