//! Widgets that more than one view uses. All of them can be used with the keyboard and have names for screen readers.

mod calendar;
mod dial;
pub mod film;
mod finger;
mod follow;
mod grid;
mod histogram;
mod icon;
mod index;
mod knob;
mod row;
mod slider;
mod stars;

use egui::text::LayoutJob;
use egui::{
    pos2, vec2, Color32, FontId, Galley, Id, Key, Painter, Popup, Pos2, Rect, Response, Role,
    Sense, Shape, Stroke, StrokeKind, Ui, WidgetInfo,
};
use std::sync::Arc;
use std::time::Duration;

use crate::frame::{keyboard, Frame};
use crate::style::{
    blue, bold, field, hover, ink, medium, paper, pencil, rail, raised, red, sans, serif, BODY,
    BUTTON, CORNER, SMALL, TITLE,
};

pub use calendar::calendar;
pub use dial::dial;
pub use film::{Film, Frame as Shot};
#[cfg(test)]
pub use finger::tests::{button, touch};
use finger::{drag, slide};
pub use follow::scroll;
use follow::Follow;
pub use grid::{columns, justified, sections, Did, Grid, Layout, Tile, Tiles};
pub use histogram::histogram;
pub use icon::Icon;
pub use index::Index;
pub use knob::{knob, Turned, SIZE as KNOB};
pub use row::{fade, row, Row};
pub use slider::Slider;
pub use stars::{star, stars};

/// How often something moves that says that beaker is alive. More would cost battery.
pub const ALIVE: Duration = Duration::from_millis(250);

/// A line that says that something is on its way, where nobody knows how long it takes.
pub fn alive(ui: &Ui, line: Rect) {
    ui.painter()
        .rect_filled(line, 0.0, rail().gamma_multiply(0.5));
    progress(ui, line, 0.0);
}

/// Fills a line up to `share`, from the left or from below. A short piece moves along the rest, because one photo or model
/// can take long. For those who want less motion, the rest only becomes lighter and darker.
pub fn progress(ui: &Ui, line: Rect, share: f32) {
    let part = |from: f32, to: f32| match line.width() > line.height() {
        true => Rect::from_x_y_ranges(
            line.left() + from * line.width()..=line.left() + to * line.width(),
            line.y_range(),
        ),
        false => Rect::from_x_y_ranges(
            line.x_range(),
            line.bottom() - to * line.height()..=line.bottom() - from * line.height(),
        ),
    };
    let share = share.clamp(0.0, 1.0);
    ui.painter().rect_filled(part(0.0, share), 0.0, ink());
    if share == 1.0 {
        return;
    }
    ui.ctx().request_repaint_after(ALIVE);
    let step = (ui.input(|input| input.time) / ALIVE.as_secs_f64()) as u64;
    let (from, to, strength) = if crate::is_calm() {
        (share, 1.0, [0.1, 0.25][(step / 6 % 2) as usize])
    } else {
        const STEPS: u64 = 10;
        let at = |step: u64| share + (1.0 - share) * step as f32 / STEPS as f32;
        (at(step % STEPS), at(step % STEPS + 1), 0.4)
    };
    ui.painter()
        .rect_filled(part(from, to), 0.0, ink().gamma_multiply(strength));
}

/// Whether keys are for the view: nobody is typing, and no menu or dialog is open.
pub fn has_keys(ctx: &egui::Context) -> bool {
    let is_covered = ctx.memory(|memory| memory.top_modal_layer().is_some());
    !(is_covered || ctx.text_edit_focused() || Popup::is_any_open(ctx))
}

/// Whether a key without Ctrl or Alt was pressed, if keys are for the view. The space bar is for the button that has the focus.
pub fn pressed(ui: &Ui, key: Key) -> bool {
    let is_for_button = key == Key::Space && ui.memory(|memory| memory.focused().is_some());
    has_keys(ui)
        && !is_for_button
        && ui.input_mut(|input| input.consume_key(egui::Modifiers::NONE, key))
}

/// Whether the screen is that of a phone, where everything that can be touched needs more room and there is no keyboard.
pub fn is_phone(ctx: &egui::Context) -> bool {
    !Frame::of(ctx).is_desk()
}

/// Whether a finger touches the screen, or did so last, and not a mouse.
#[derive(Debug, Default)]
pub struct Finger(Option<bool>);

impl Finger {
    /// Call it in every frame. Before the first touch, it is what the system says.
    pub fn follow(&mut self, ctx: &egui::Context) -> bool {
        let is_touch = |event: &egui::Event| matches!(event, egui::Event::Touch { .. });
        let (is_touch, has_moved) = ctx.input(|input| {
            let is_touch = input.any_touches() || input.events.iter().any(is_touch);
            (is_touch, input.pointer.is_moving())
        });
        let was_last = self
            .0
            .unwrap_or_else(|| is_phone(ctx) || crate::has_finger());
        let is_last = is_touch || was_last && !has_moved;
        self.0 = Some(is_last);
        is_last
    }

    pub fn is_last(&self) -> bool {
        self.0 == Some(true)
    }
}

/// The least height of something to touch or click.
pub fn touch_height(ctx: &egui::Context) -> f32 {
    if is_phone(ctx) {
        44.0
    } else {
        BUTTON
    }
}

/// The radius of the dot on a button.
const DOT: f32 = 5.0;

/// How a button looks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Look {
    Plain,
    /// The one main action, or a switch that is on.
    Main,
    /// Something that the owner decided.
    Own,
    /// A photo that the owner rejected.
    Bad,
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
    icon: Option<Icon>,
    dot: Option<Color32>,
    /// The text begins at the left, as in a text field.
    is_field: bool,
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
            font: medium(BODY),
            name: None,
            height: None,
            wide: None,
            count: 0,
            selected: None,
            icon: None,
            dot: None,
            is_field: false,
            fill: None,
            color: ink(),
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

    /// Makes it look like a text field for a search.
    pub fn field(mut self) -> Self {
        self.is_field = true;
        self
    }

    /// Adds a triangle, because it opens something.
    pub fn menu(mut self) -> Self {
        self.is_menu = true;
        self
    }

    /// Puts an icon before the text.
    pub fn icon(mut self, icon: Option<Icon>) -> Self {
        self.icon = icon;
        self
    }

    /// Puts a dot before the text: the color of what the button is for.
    pub fn dot(mut self, color: Color32) -> Self {
        self.dot = Some(color);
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
        let is_dark = matches!(self.look, Look::Main | Look::Own | Look::Bad);
        let color = if is_dark { paper() } else { self.color };
        let height = self.height.unwrap_or_else(|| touch_height(ui));
        let is_off = !self.is_enabled || self.look == Look::Off;
        let text = ui
            .painter()
            .layout_no_wrap(self.text.into(), self.font.clone(), color);
        let count = (self.count > 0).then(|| {
            let font = FontId::new(self.font.size, bold(1.0).family);
            let color = if is_dark { paper() } else { blue() };
            ui.painter()
                .layout_no_wrap(self.count.to_string(), font, color)
        });
        let count_width = count.as_ref().map_or(0.0, |count| 6.0 + count.size().x);
        let key = self.key.filter(|_| !is_phone(ui)).map(|key| {
            ui.painter()
                .layout_no_wrap(key.into(), medium(SMALL), pencil())
        });
        let key_width = key.as_ref().map_or(0.0, |key| 7.0 + key_width(key));
        let menu_width = if self.is_menu { 16.0 } else { 0.0 };
        let padding = match self.look {
            Look::Bare => 8.0,
            _ if is_phone(ui) => 16.0,
            _ => 13.0,
        };
        let gap = if self.text.is_empty() { 0.0 } else { 6.0 };
        let icon_width = self.icon.map_or(0.0, |_| Icon::SIDE + gap);
        let dot_width = self.dot.map_or(0.0, |_| 2.0 * DOT + 7.0);
        let content = icon_width + dot_width + text.size().x + count_width + key_width + menu_width;
        // Short words such as "All" are still wide enough for a finger.
        let least = if is_phone(ui) { 44.0 } else { 0.0 };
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
        if is_off {
            // A click ends here, and does not reach what lies below the button.
            ui.interact(rect, response.id.with("off"), Sense::CLICK);
        }
        if ui.is_rect_visible(rect) {
            let is_hovered = response.hovered() && is_enabled;
            let fill = match self.look {
                Look::Plain if is_hovered => hover(),
                Look::Plain | Look::Off => self.fill.unwrap_or(field()),
                Look::Main if is_hovered => ink().gamma_multiply(0.85),
                Look::Main => ink(),
                Look::Own if is_hovered => blue().gamma_multiply(0.85),
                Look::Own => blue(),
                Look::Bad if is_hovered => red().gamma_multiply(0.85),
                Look::Bad => red(),
                Look::Bare if is_hovered => field(),
                Look::Bare => Color32::TRANSPARENT,
            };
            let mut painter = ui.painter().clone();
            if is_off {
                painter.multiply_opacity(0.38);
            }
            painter.rect_filled(rect, CORNER, fill);
            // A finger covers what it touches, so the whole button answers.
            if response.is_pointer_button_down_on() {
                painter.rect_filled(rect, CORNER, self.color.gamma_multiply(0.12));
            }
            let mut x = if self.is_field {
                rect.left() + 12.0
            } else {
                (rect.center().x - content / 2.0).max(rect.left() + 2.0)
            };
            if let Some(icon) = self.icon {
                let center = pos2(x + Icon::SIDE / 2.0, rect.center().y);
                icon.paint(&painter, center, color, false);
                x += icon_width;
            }
            if let Some(dot) = self.dot {
                let center = pos2(x + DOT, rect.center().y);
                painter.circle_filled(center, DOT, dot);
                x += dot_width;
            }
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

/// How far beside the buttons on a photo a touch still belongs to them.
pub const BESIDE: f32 = 8.0;

/// Buttons that lie on a photo, with `BESIDE` around them. A touch that misses them by a little does nothing, instead of
/// zooming the photo.
pub fn on_photo<R>(ui: &mut Ui, buttons: impl FnOnce(&mut Ui) -> R) -> R {
    let builder = egui::UiBuilder::new().sense(Sense::CLICK);
    let own = ui.scope_builder(builder, |ui| {
        let frame = egui::Frame::NONE.inner_margin(BESIDE);
        frame.show(ui, buttons).inner
    });
    own.inner
}

fn key_width(key: &Galley) -> f32 {
    (key.size().x + 9.0).max(18.0).ceil()
}

/// Paints the name of a key in its frame, and returns the width.
fn paint_key(painter: &Painter, left: Pos2, key: Arc<Galley>, is_on_dark: bool) -> f32 {
    let (line, text) = if is_on_dark {
        (paper().gamma_multiply(0.5), paper())
    } else {
        (rail(), pencil())
    };
    let size = vec2(key_width(&key), 18.0);
    let rect = Rect::from_min_size(left - vec2(0.0, 9.0), size);
    let rect = Rect::from_min_size(rect.min.round(), rect.size());
    painter.rect_stroke(rect, 4.0, Stroke::new(1.0_f32, line), StrokeKind::Inside);
    let at = rect.center() - key.size() / 2.0;
    painter.galley_with_override_text_color(at, key, text);
    size.x
}

/// The name of a key in a line of text.
pub fn key(ui: &mut Ui, key: &str) {
    let key = ui
        .painter()
        .layout_no_wrap(key.into(), medium(SMALL), pencil());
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
            Stroke::new(1.0_f32, field()),
            StrokeKind::Outside,
        );
        painter.rect_stroke(
            rect.expand(1.0),
            CORNER,
            Stroke::new(1.5_f32, ink()),
            StrokeKind::Outside,
        );
    }
}

/// An option: a card with its count at the right, blue if it is chosen.
pub fn option(ui: &mut Ui, text: &str, is_on: bool, count: Option<usize>, width: f32) -> Response {
    let height = if is_phone(ui) { 42.0 } else { 32.0 };
    let (rect, response) = ui.allocate_exact_size(vec2(width, height), Sense::click());
    let (fill, color, pale) = match is_on {
        true => (blue(), paper(), paper().gamma_multiply(0.8)),
        false if response.hovered() => (hover(), ink(), pencil()),
        false => (field(), ink(), pencil()),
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
    // One line is filled to its end, even if the next word is long.
    job.wrap.break_anywhere = most == 1;
    if let Some(section) = job.sections.first_mut() {
        section.format.line_height = line_height;
    }
    painter.layout_job(job)
}

/// The title in the first line, and a note behind it if there is room.
pub fn said(ui: &mut Ui, text: &str, note: &str) {
    let (response, rect) = in_line(ui, text, serif(TITLE), ink(), Sense::hover());
    let all = format!("{text} {note}");
    response.widget_info(|| WidgetInfo::labeled(Role::Heading, true, all.trim()));
    let painter = ui.painter();
    let note = painter.layout_no_wrap(note.into(), sans(BODY), pencil());
    if note.size().x <= ui.available_width() {
        // Both stand on the same line.
        let base = |galley: &Galley| {
            let row = galley.rows.first();
            row.map_or(0.0, |row| {
                row.pos.y + row.glyphs.first().map_or(0.0, |glyph| glyph.pos.y)
            })
        };
        let title = painter.layout_no_wrap("H".into(), serif(TITLE), ink());
        let y = rect.top() + base(&title) - base(&note);
        painter.galley(pos2(rect.right() + 8.0, y), note, pencil());
    }
}

/// Tells screen readers about a title that is painted at this place. It takes clicks.
pub fn painted_title(ui: &Ui, rect: Rect, id: egui::Id, text: &str) -> Response {
    let response = ui.interact(rect, id, Sense::CLICK);
    response.widget_info(|| WidgetInfo::labeled(Role::Heading, true, text));
    response
}

/// Quiet text in a line of controls.
pub fn note(ui: &mut Ui, text: &str) -> Response {
    let (response, _) = in_line(ui, text, sans(BODY), pencil(), Sense::hover());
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

/// One step of the path, such as `Species /`. A click goes back there.
pub fn crumb(ui: &mut Ui, text: &str) -> Response {
    let spacing = ui.spacing().item_spacing.x;
    ui.spacing_mut().item_spacing.x = 8.0;
    let (response, rect) = in_line(ui, text, serif(TITLE), pencil(), Sense::click());
    if response.hovered() || response.has_focus() {
        line(
            ui.painter(),
            rect.left(),
            rect.right(),
            rect.bottom() - 2.0,
            pencil(),
        );
    }
    response.widget_info(|| WidgetInfo::labeled(Role::Link, true, text));
    in_line(ui, "/", serif(TITLE), rail(), Sense::hover());
    ui.spacing_mut().item_spacing.x = spacing;
    response.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// A part of the filter, in words. A click removes it.
pub fn word(ui: &mut Ui, text: &str) -> Response {
    let galley = ui
        .painter()
        .layout_no_wrap(text.into(), medium(BODY), blue());
    let size = vec2(galley.size().x + 42.0, touch_height(ui));
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let fill = if response.hovered() { hover() } else { field() };
    ui.painter().rect_filled(rect, CORNER, fill);
    let at = pos2(rect.left() + 12.0, rect.center().y - galley.size().y / 2.0);
    ui.painter().galley(at, galley, blue());
    let center = pos2(rect.right() - 15.0, rect.center().y + 0.5);
    let color = if response.hovered() { ink() } else { pencil() };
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
    /// What the choices are about, if only their place on the screen says it.
    about: Option<&'a str>,
    height: Option<f32>,
    /// The width of all choices together.
    width: Option<f32>,
}

/// The width of a choice with this text.
fn natural(text: &Arc<Galley>) -> f32 {
    (text.size().x + 20.0).ceil()
}

impl<'a> Segmented<'a> {
    pub fn new(choices: &'a [&'a str], chosen: usize) -> Self {
        Self {
            choices,
            chosen,
            about: None,
            height: None,
            width: None,
        }
    }

    pub fn about(mut self, about: &'a str) -> Self {
        self.about = Some(about);
        self
    }

    pub fn height(mut self, height: f32) -> Self {
        self.height = Some(height);
        self
    }

    /// As wide as the area, with equal choices.
    pub fn fill(mut self, width: f32) -> Self {
        self.width = Some(width);
        self
    }

    fn texts(&self, ui: &Ui) -> Vec<Arc<Galley>> {
        let layout = |text: &&str| {
            let painter = ui.painter();
            painter.layout_no_wrap(text.to_string(), medium(BODY), Color32::PLACEHOLDER)
        };
        self.choices.iter().map(layout).collect()
    }

    /// The space between the choices and around them.
    fn gaps(&self) -> f32 {
        2.0 * (self.choices.len() + 1) as f32
    }

    /// The width if it isn't as wide as the area.
    pub fn natural_width(&self, ui: &Ui) -> f32 {
        self.texts(ui).iter().map(natural).sum::<f32>() + self.gaps()
    }

    /// Returns the choice that was clicked.
    pub fn show(self, ui: &mut Ui) -> Option<usize> {
        let (texts, gaps) = (self.texts(ui), self.gaps());
        let height = self.height.unwrap_or_else(|| touch_height(ui));
        let width = self.width.unwrap_or_else(|| self.natural_width(ui));
        let size = vec2(width, height);
        let equal = self.width.map(|width| (width - gaps) / texts.len() as f32);
        let (rect, group) = ui.allocate_exact_size(size, Sense::hover());
        ui.painter().rect_filled(rect, CORNER, field());
        let (mut at, mut clicked) = (rect.min + vec2(2.0, 2.0), None);
        for (k, text) in texts.into_iter().enumerate() {
            let width = match equal {
                Some(width) => width,
                None => natural(&text),
            };
            let place = Rect::from_min_size(at, vec2(width, height - 4.0));
            at.x += width + 2.0;
            let is_chosen = k == self.chosen;
            // The gap belongs to the choice, so that a finger does not miss it.
            let response = ui.interact(place.expand(2.0), group.id.with(k), Sense::click());
            let (fill, color) = match is_chosen {
                true => (raised(), ink()),
                false if response.hovered() => (hover(), ink()),
                false => (Color32::TRANSPARENT, ink()),
            };
            ui.painter().rect_filled(place, 6.0, fill);
            let at = place.center() - text.size() / 2.0;
            ui.painter()
                .galley_with_override_text_color(at, text, color);
            focus_ring(ui, &response, place);
            let choice = self.choices[k];
            let name = match self.about {
                Some(about) => format!("{about}: {choice}"),
                None => choice.into(),
            };
            response
                .widget_info(|| WidgetInfo::selected(Role::RadioButton, true, is_chosen, &name));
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
        painter.rect_filled(place, 4.0, blue());
        check_mark(painter, place.center(), 1.0, paper());
    } else {
        let edge = Stroke::new(1.5_f32, ink());
        painter.rect_stroke(place, 4.0, edge, StrokeKind::Inside);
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
    let room = match ui.layout().main_wrap() {
        true => ui.max_rect().width(),
        false => ui.available_width(),
    };
    let galley = elided(ui.painter(), text, sans(BODY), ink(), room);
    let height = touch_height(ui).max(galley.size().y + 2.0);
    let size = vec2(galley.size().x, height);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let at = pos2(rect.left(), rect.center().y - galley.size().y / 2.0);
    let y = at.y + galley.size().y;
    ui.painter().galley(at, galley, ink());
    line(ui.painter(), rect.left(), rect.right(), y, ink());
    focus_ring(ui, &response, rect);
    response.widget_info(|| WidgetInfo::labeled(Role::Link, true, text));
    response.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// A heading in a column or panel.
pub fn heading(ui: &mut Ui, text: &str) {
    let label = egui::Label::new(egui::RichText::new(text).font(bold(BODY)).color(ink()));
    ui.add(label);
}

/// A field for a search. `id` can be given the focus from elsewhere.
pub fn search(ui: &mut Ui, id: Id, text: &mut String, hint: &str, height: f32) -> Response {
    let size = vec2(ui.available_width(), height);
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    ui.painter().rect_filled(rect, CORNER, field());
    // Safari enlarges the page for smaller letters.
    let font = sans(BODY);
    let shown = egui::RichText::new(hint).font(font.clone()).color(pencil());
    let edit = egui::TextEdit::singleline(text)
        .id(id)
        .frame(egui::Frame::NONE)
        .font(font)
        .hint_text(shown)
        .align(egui::Align2::LEFT_CENTER);
    let inner = Rect::from_min_max(rect.min + vec2(11.0, 0.0), rect.max - vec2(40.0, 0.0));
    let mut response = ui.put(inner, edit).accessible_name(hint);
    opens_keyboard(ui, response.interact_rect);
    if response.has_focus() {
        if keyboard(ui) > 0.0 && !ui.clip_rect().contains_rect(rect) {
            let at_once = egui::style::ScrollAnimation::none();
            ui.scroll_to_rect_animation(rect, Some(egui::Align::Center), at_once);
            // Then nobody sees this frame, which shows what is above the field.
            ui.ctx().request_discard("a field above the keyboard");
        }
        // Without this, eframe closes the keyboard of a phone. egui leaves it out while the text is outside the visible
        // part, such as in the frame in which the keyboard appears.
        let field = egui::output::IMEOutput {
            purpose: egui::IMEPurpose::Normal,
            rect,
            cursor_rect: rect,
            should_interrupt_composition: false,
        };
        ui.output_mut(|output| _ = output.ime.get_or_insert(field));
    }
    if !text.is_empty() {
        let place = rect.with_min_x(rect.right() - 40.0);
        let clear = ui.interact(place, id.with("clear"), Sense::click());
        cross(ui.painter(), place.center(), 4.5, pencil());
        clear.widget_info(|| WidgetInfo::labeled(Role::Button, true, "Clear the search"));
        if clear.clicked() {
            text.clear();
            response.mark_changed();
        }
    }
    response
}

/// Notes where a touch opens a text field, because iPhones only show the keyboard if the page answers the touch itself.
pub fn opens_keyboard(ui: &Ui, rect: Rect) {
    #[cfg(target_arch = "wasm32")]
    if rect.is_positive() && ui.memory(|memory| memory.allows_interaction(ui.layer_id())) {
        crate::web::typing(rect.left(), rect.top(), rect.right(), rect.bottom());
    }
    #[cfg(not(target_arch = "wasm32"))]
    let _ = (ui, rect);
}

/// Marks a tile as selected: a line around it, and a check mark at its top right corner. A click there changes the
/// selection.
pub fn flag(painter: &Painter, tile: Rect) {
    let line = Stroke::new(3.0_f32, blue());
    painter.rect_stroke(tile, 0.0, line, StrokeKind::Inside);
    let place = flag_place(tile);
    painter.rect_filled(place, 4.0, blue());
    check_mark(painter, place.center(), 1.1, Color32::WHITE);
}

/// Where the check mark would be.
fn empty_flag(painter: &Painter, tile: Rect) {
    let place = flag_place(tile);
    painter.rect_filled(place, 4.0, Color32::from_white_alpha(200));
    let line = Stroke::new(1.5_f32, Color32::from_gray(0x12));
    painter.rect_stroke(place, 4.0, line, StrokeKind::Inside);
}

fn flag_place(tile: Rect) -> Rect {
    let size = vec2(26.0, 26.0);
    Rect::from_min_size(pos2(tile.right() - size.x - 8.0, tile.top() + 8.0), size)
}

/// What becomes of a photo, as a small sign at its lower right corner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fate {
    Kept,
    /// Beaker proposes to keep it.
    Proposed,
    Rejected,
}

impl Fate {
    /// `decision` is what the owner decided, and `is_kept` whether the photo is kept in the end.
    pub fn of(decision: Option<bool>, is_kept: bool) -> Option<Self> {
        match (decision, is_kept) {
            (Some(true), _) => Some(Self::Kept),
            (Some(false), _) => Some(Self::Rejected),
            (None, true) => Some(Self::Proposed),
            (None, false) => None,
        }
    }

    pub fn draw(self, painter: &Painter, tile: Rect) {
        if self == Self::Rejected {
            pale(painter, tile);
        }
        let radius = (0.2 * tile.width().min(tile.height())).clamp(8.0, 13.0);
        let center = tile.right_bottom() - vec2(1.0, 1.0) * (radius + 0.3 * radius);
        let (fill, color) = match self {
            Self::Kept => (blue(), Color32::WHITE),
            Self::Proposed => (Color32::WHITE, Color32::BLACK),
            Self::Rejected => (red(), Color32::WHITE),
        };
        painter.circle_filled(center, radius + 1.0, Color32::from_black_alpha(70));
        painter.circle_filled(center, radius, fill);
        if self == Self::Rejected {
            let arm = 0.36 * radius;
            let stroke = Stroke::new(0.2 * radius, color);
            for by in [vec2(arm, arm), vec2(arm, -arm)] {
                painter.line_segment([center - by, center + by], stroke);
            }
        } else {
            check_mark(painter, center, 0.075 * radius, color);
        }
    }
}

/// Makes a photo pale that is not kept.
pub fn pale(painter: &Painter, tile: Rect) {
    painter.rect_filled(tile, 0.0, crate::style::ground().gamma_multiply(0.62));
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui_kittest::kittest::Queryable;
    use egui_kittest::Harness;

    #[test]
    fn a_disabled_button_takes_the_tap() {
        let show = |ui: &mut Ui, taps: &mut usize| {
            if ui.ctx().cumulative_pass_nr() == 0 {
                // The fonts are there in the next pass.
                return crate::style::apply(ui);
            }
            let below = ui.interact(ui.max_rect(), Id::unique("below"), Sense::click());
            *taps += usize::from(below.clicked());
            assert!(!Button::new("Next").enabled(false).show(ui).clicked());
        };
        let mut gui = Harness::new_ui_state(show, 0);
        gui.run();
        let button = gui.get_by_label("Next").rect();
        for (at, taps) in [(button.center(), 0), (button.max + vec2(50.0, 50.0), 1)] {
            gui.drag_at(at);
            gui.step();
            gui.drop_at(at);
            gui.run();
            assert_eq!(*gui.state(), taps);
        }
    }
}
