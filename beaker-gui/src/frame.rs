//! The frame around the views: the band with the places, the strip with what can be done, the first line, the drawer,
//! and messages. This is the only module that knows how large the screen is. A view returns its title, its buttons and
//! its drawer, and this puts them where a thumb or a mouse reaches them best.

use egui::{pos2, vec2, Align2, Key, Rect, Role, Sense, Ui, UiBuilder, WidgetInfo};

use crate::nav::{Over, Place};
use crate::status::State;
use crate::style::{
    blue, bold, field, ground, hair, ink, medium, paper, pencil, rail, red, sans, serif, BODY,
    CORNER, MARGIN, SMALL,
};
use crate::view::{self, Action, Aside, Cx, Drawer, Pick, Tab, Title, Tone, Verb};
use crate::widgets::{self, Button, Icon, Look, Segmented};

/// Where things go.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Frame {
    /// A phone in one hand: everything to touch is at the bottom.
    Hand,
    /// A phone on its side: everything to touch is at the sides.
    Side,
    /// A tablet or a computer.
    Desk,
}

impl Frame {
    /// The frame for this screen, without the parts that a phone covers. An on-screen keyboard changes nothing.
    pub fn of(ctx: &egui::Context) -> Self {
        let size = ctx.content_rect().size() + vec2(0.0, keyboard(ctx));
        if size.y < 480.0 && size.y < size.x {
            Frame::Side
        } else if size.x >= 760.0 && size.y >= 600.0 {
            Frame::Desk
        } else {
            Frame::Hand
        }
    }

    pub fn is_desk(self) -> bool {
        self == Frame::Desk
    }

    /// The space at the left of what is shown.
    pub fn margin(self) -> f32 {
        if self.is_desk() {
            MARGIN
        } else {
            14.0
        }
    }
}

/// How much of the screen the on-screen keyboard covers. Nothing else at the bottom of a phone is as high.
pub fn keyboard(ctx: &egui::Context) -> f32 {
    let covered = ctx.input(|input| input.safe_area_insets().0.bottom);
    if covered > 100.0 {
        covered
    } else {
        0.0
    }
}

const LINE: f32 = 48.0;
const STRIP: f32 = 54.0;
const TABS: f32 = 48.0;
/// Enough for three rows of things to touch, or for two and a row of knobs.
const CONTENT: f32 = 172.0;
const FIELD: f32 = 60.0;
/// The height of the tabs beside a view, which can be in several rows.
const ROW: f32 = 50.0;

/// Where each part of the frame is.
pub struct Parts {
    pub band: Rect,
    /// The first line when everything above it has scrolled away.
    pub line: Rect,
    /// A view that scrolls also lies behind the first line, and on a phone behind the strip.
    pub body: Rect,
    pub drawer: Rect,
    /// Whether the drawer has tabs above its content.
    pub has_tabs: bool,
    pub strip: Rect,
}

/// Divides `area`, the screen without the parts that a phone covers.
pub fn parts(
    frame: Frame,
    area: Rect,
    scrolls: bool,
    has_strip: bool,
    drawer: DrawerSize,
) -> Parts {
    let mut rest = area;
    let mut cut = |side: Edge, size: f32| {
        let (mut part, size) = (rest, size.max(0.0));
        match side {
            Edge::Left => {
                part.max.x = rest.min.x + size;
                rest.min.x = part.max.x;
            }
            Edge::Right => {
                part.min.x = rest.max.x - size;
                rest.max.x = part.min.x;
            }
            Edge::Top => {
                part.max.y = rest.min.y + size;
                rest.min.y = part.max.y;
            }
            Edge::Bottom => {
                part.min.y = rest.max.y - size;
                rest.max.y = part.min.y;
            }
        }
        part
    };
    let of = |is_there: bool, size: f32| if is_there { size } else { 0.0 };
    // The keyboard leaves little room, which is for the field and for what it changes.
    let is_typing = drawer == DrawerSize::Field;
    let has_strip = has_strip && !is_typing;
    let (band, strip, drawer) = match frame {
        Frame::Hand => (
            cut(Edge::Bottom, of(!is_typing, 52.0)),
            cut(Edge::Bottom, of(has_strip, STRIP)),
            cut(
                Edge::Bottom,
                match drawer {
                    DrawerSize::None => 0.0,
                    DrawerSize::Tabs => TABS,
                    DrawerSize::Field => FIELD,
                    DrawerSize::Open | DrawerSize::Left => TABS + CONTENT,
                },
            ),
        ),
        Frame::Side => (
            cut(Edge::Left, of(!is_typing, 78.0)),
            cut(Edge::Right, of(has_strip, 112.0)),
            cut(Edge::Right, of(drawer != DrawerSize::None, 320.0)),
        ),
        Frame::Desk => {
            let band = cut(Edge::Top, 56.0);
            let strip = cut(Edge::Bottom, of(has_strip, 60.0));
            let edge = if drawer == DrawerSize::Left {
                Edge::Left
            } else {
                Edge::Right
            };
            (
                band,
                strip,
                cut(edge, of(drawer != DrawerSize::None, 304.0)),
            )
        }
    };
    let line = cut(Edge::Top, if frame.is_desk() { 60.0 } else { LINE });
    if scrolls {
        rest.min.y = line.min.y;
        if frame == Frame::Hand {
            rest.max.y = strip.max.y - drawer.height();
        }
    }
    Parts {
        band,
        line,
        body: rest,
        drawer,
        has_tabs: !is_typing,
        strip,
    }
}

/// On a phone, the first line and the strip get out of the way while a list scrolls down, and come back when it scrolls up.
#[derive(Debug, Default)]
pub struct Away {
    /// From 0, where they are there, to 1.
    pub share: f32,
}

impl Away {
    /// `by` is how far the list has scrolled since the last frame, and `past` how far the first line is from its place in
    /// the list.
    pub fn follow(&mut self, ui: &Ui, by: f32, past: f32) {
        if past < LINE {
            self.share = self.share.min((past / LINE).max(0.0));
        }
        self.share = (self.share + by / LINE).clamp(0.0, 1.0);
        let is_between = self.share > 0.0 && self.share < 1.0;
        if is_between && by == 0.0 && !ui.input(|input| input.pointer.any_down()) {
            let step = ui.input(|input| input.stable_dt.min(0.05)) / 0.12;
            let step = if crate::is_calm() { 1.0 } else { step };
            let is_near = self.share > 0.5 && past >= LINE;
            self.share = (self.share + if is_near { step } else { -step }).clamp(0.0, 1.0);
            ui.ctx().request_repaint();
        }
    }
}

enum Edge {
    Left,
    Right,
    Top,
    Bottom,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrawerSize {
    None,
    /// Only the tabs, so that a photo above it has more room.
    Tabs,
    Open,
    /// Without the tabs, while somebody types into a field of it on a phone. The places and the strip are hidden, too.
    Field,
    /// On a computer, filters are at the left.
    Left,
}

/// Draws one part. What does not fit is cut off.
pub fn within<R>(ui: &mut Ui, rect: Rect, name: &str, content: impl FnOnce(&mut Ui) -> R) -> R {
    let builder = UiBuilder::new().max_rect(rect).id_salt(name);
    ui.scope_builder(builder, |ui| {
        ui.shrink_clip_rect(rect);
        content(ui)
    })
    .inner
}

/// The places, and the way back.
pub fn band(ui: &mut Ui, cx: &mut Cx, rect: Rect, progress: Option<f32>) {
    let screen = ui.ctx().viewport_rect();
    let place = match cx.frame {
        Frame::Hand => Rect::from_min_max(pos2(screen.left(), rect.top()), screen.max),
        Frame::Side => Rect::from_min_max(screen.min, pos2(rect.right(), screen.bottom())),
        Frame::Desk => Rect::from_min_max(screen.min, pos2(screen.right(), rect.bottom())),
    };
    ui.painter().rect_filled(place, 0.0, ground());
    let edge = match cx.frame {
        Frame::Hand => place.with_max_y(place.top()),
        Frame::Side => place.with_min_x(place.right()),
        Frame::Desk => place.with_min_y(place.bottom()),
    };
    if cx.frame == Frame::Side {
        let line = edge.with_max_x(edge.left() + 1.0);
        ui.painter().rect_filled(line, 0.0, hair());
    } else {
        widgets::line(ui.painter(), edge.left(), edge.right(), edge.top(), hair());
    }
    match cx.frame {
        Frame::Desk => {
            within(ui, rect.shrink2(vec2(14.0, 0.0)), "band", |ui| {
                desk_band(ui, cx)
            });
        }
        Frame::Hand => {
            let width = rect.width() / (Place::ALL.len() + 1) as f32;
            let (back, tabs) = rect.split_left_right_at_x(rect.left() + width);
            back_or_more(ui, cx, back);
            for (k, place) in Place::ALL.into_iter().enumerate() {
                let min = tabs.min + vec2(k as f32 * width, 0.0);
                let tab = Rect::from_min_size(min, vec2(width, rect.height()));
                place_tab(ui, cx, place, tab);
            }
        }
        Frame::Side => {
            let (back, tabs) = rect.split_top_bottom_at_y(rect.top() + 52.0);
            back_or_more(ui, cx, back);
            let height = tabs.height() / Place::ALL.len() as f32;
            for (k, place) in Place::ALL.into_iter().enumerate() {
                let min = tabs.min + vec2(0.0, k as f32 * height);
                let tab = Rect::from_min_size(min, vec2(rect.width(), height));
                place_tab(ui, cx, place, tab);
            }
        }
    }
    if let Some(share) = cx.wait.share().or(progress) {
        // The line grows along the edge towards the view.
        let line = match cx.frame {
            Frame::Side => rect.with_min_x(rect.right() - 3.0),
            Frame::Hand => rect.with_max_y(rect.top() + 3.0),
            Frame::Desk => rect.with_min_y(rect.bottom() - 3.0),
        };
        widgets::progress(ui, line, share);
    }
}

/// Whether there is somewhere to go back to.
fn has_back(cx: &Cx) -> bool {
    cx.nav.over.is_some() || cx.is_selecting || !cx.nav.steps().is_empty()
}

/// The way back. At the first level there is the menu instead, so that the tabs do not move.
fn back_or_more(ui: &mut Ui, cx: &mut Cx, rect: Rect) {
    let name = format!("{}. Open something else", cx.name);
    let (icon, text, name, action) = if has_back(cx) {
        (Icon::Back, "Back", "Back", Action::Up)
    } else if cx.frame.is_desk() {
        return;
    } else {
        let menu = Action::Show(Over::Menu);
        (Icon::More, "More", name.as_str(), menu)
    };
    let response = ui.interact(rect, ui.scope_id().with("back"), Sense::click());
    press(ui, &response, rect.shrink(4.0));
    if cx.frame.is_desk() {
        icon.paint(ui.painter(), rect.center(), ink(), false);
    } else {
        labeled(ui, rect, icon, text, false);
    }
    widgets::focus_ring(ui, &response, rect.shrink(6.0));
    response.widget_info(|| WidgetInfo::labeled(Role::Button, true, name));
    if response.clicked() {
        cx.act(action);
    }
}

/// The ground of something bare under a finger or the pointer.
fn press(ui: &Ui, response: &egui::Response, rect: Rect) {
    if response.is_pointer_button_down_on() || response.hovered() && !widgets::is_phone(ui) {
        ui.painter().rect_filled(rect, CORNER, field());
    }
}

/// An icon with a word below it.
fn labeled(ui: &Ui, rect: Rect, icon: Icon, text: &str, is_open: bool) {
    let (font, color) = if is_open {
        (bold(SMALL), ink())
    } else {
        (medium(SMALL), pencil())
    };
    let mut font = font;
    font.size = font.size.min(rect.width() * 0.235);
    let (painter, center) = (ui.painter(), rect.center());
    icon.paint(painter, center - vec2(0.0, 9.0), color, is_open);
    let at = center + vec2(0.0, 13.0);
    painter.text(at, Align2::CENTER_CENTER, text, font, color);
}

fn place_tab(ui: &mut Ui, cx: &mut Cx, place: Place, rect: Rect) {
    let is_open = cx.nav.place == place;
    let response = ui.interact(rect, ui.scope_id().with(place.title()), Sense::click());
    press(ui, &response, rect.shrink(4.0));
    let (painter, center) = (ui.painter(), rect.center());
    let icon = match place {
        Place::Species => Icon::Species,
        Place::Photos => Icon::Photos,
        Place::Series => Icon::Series,
        Place::Collages => Icon::Collages,
        Place::Games => Icon::Games,
    };
    if cx.frame.is_desk() {
        let (font, color) = if is_open {
            (bold(BODY), ink())
        } else {
            (medium(BODY), pencil())
        };
        let text = painter.layout_no_wrap(place.title().into(), font, color);
        let left = center.x - text.size().x / 2.0;
        let right = left + text.size().x;
        let at = pos2(left, center.y - text.size().y / 2.0);
        painter.galley(at, text, color);
        if is_open {
            let line =
                Rect::from_min_max(pos2(left, rect.bottom() - 3.0), pos2(right, rect.bottom()));
            painter.rect_filled(line, 0.0, ink());
        }
    } else {
        labeled(ui, rect, icon, place.title(), is_open);
    }
    widgets::focus_ring(ui, &response, rect.shrink(4.0));
    response.widget_info(|| WidgetInfo::selected(Role::Tab, true, is_open, place.title()));
    if response.clicked() {
        cx.act(Action::Go(place));
    }
}

fn desk_band(ui: &mut Ui, cx: &mut Cx) {
    let rect = ui.max_rect();
    let middle = |ui: &mut Ui, width: f32| {
        let min = pos2(ui.cursor().left(), rect.top());
        let place = Rect::from_min_size(min, vec2(width, rect.height()));
        ui.advance_cursor_after_rect(place);
        place
    };
    ui.horizontal_centered(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        // Leave the buttons on the right room even on a small tablet.
        let tabs = Place::ALL.len() as f32;
        let width = ((rect.width() - 376.) / tabs).clamp(70., 100.);
        collection(
            ui,
            cx,
            (rect.width() - 257. - width * tabs).clamp(115., 240.),
        );
        let back = middle(ui, 44.0);
        back_or_more(ui, cx, back);
        ui.spacing_mut().item_spacing.x = 0.0;
        for place in Place::ALL {
            let tab = middle(ui, width);
            place_tab(ui, cx, place, tab);
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            if Button::new("Settings").look(Look::Bare).show(ui).clicked() {
                cx.act(Action::Show(Over::Settings));
            }
            // The opening has the same button.
            let is_opening =
                cx.has_examples && cx.nav.place == Place::Species && cx.nav.steps().is_empty();
            doing(ui, cx, !is_opening);
        });
    });
}

/// The name of what is open, which opens the menu.
fn collection(ui: &mut Ui, cx: &mut Cx, width: f32) {
    let font = serif(if cx.frame.is_desk() { 16.0 } else { 18.0 });
    let name = widgets::elided(ui.painter(), cx.name, font.clone(), ink(), width - 32.0);
    let label = format!("{}. Open something else", cx.name);
    let shown: String = name.rows.iter().map(|row| row.text()).collect();
    let button = Button::new(&shown).font(font).look(Look::Bare).name(&label);
    let response = button.menu().show(ui);
    crate::sheets::note_button(ui, Over::Menu, response.rect);
    if response.clicked() {
        cx.act(Action::Show(Over::Menu));
    }
}

/// "Add photos", or what beaker is doing. That opens the sheet with the rest.
fn doing(ui: &mut Ui, cx: &mut Cx, has_add: bool) {
    let status = cx.status;
    let look = if cx.frame.is_desk() {
        Look::Bare
    } else {
        Look::Plain
    };
    if status.is_waiting() && status.saving.is_none() {
        // The sheet with the work has a "Go on", too.
        let (text, name) = match status.state {
            State::Stopped => ("Go on", "Go on finding birds"),
            _ => ("Find birds", "Find birds in these photos"),
        };
        let button = Button::new(text).look(Look::Main).name(name);
        if button.show(ui).clicked() {
            cx.act(Action::GoOn);
        }
        return;
    }
    // Whoever only looks at the examples can add photos meanwhile.
    let text = cx.wait.text();
    let text = text.filter(|_| !cx.has_examples || status.is_working());
    if status.is_quiet() && text.is_none() {
        let text = if cfg!(target_arch = "wasm32") {
            "Add photos"
        } else {
            "Open photos"
        };
        if has_add && Button::new(text).look(look).show(ui).clicked() {
            cx.act(Action::Ask(Pick::Files));
        }
        return;
    }
    let (text, is_bad) = match &status.state {
        _ if status.saving.is_some() && status.handed.is_none() => ("Preparing".into(), false),
        _ if status.saving.is_some() => ("Saving".into(), false),
        State::Idle | State::Working if status.lacks_program() => {
            (status.short().unwrap_or_default(), true)
        }
        State::Failed(_) => ("Stopped by an error".into(), true),
        State::Stopping => ("Stopping".into(), false),
        State::Stopped => ("Stopped".into(), false),
        State::Working if status.all == 0 => ("Looking for photos".into(), false),
        State::Idle | State::Working if text.is_some() => (text.unwrap_or_default().into(), false),
        State::Working => (cx.wait.step().into(), false),
        State::Idle if status.trouble.is_some() => ("Not saved".into(), true),
        State::Idle if status.failed + status.lost.len() > 0 => {
            let failed = status.failed + status.lost.len();
            (format!("{failed} failed"), true)
        }
        State::Idle if status.nameless.is_some() => ("No names".into(), true),
        State::Idle if status.outcome().is_none() => ("Not saved".into(), true),
        State::Idle => ("Saved".into(), false),
    };
    let color = if is_bad { red() } else { ink() };
    let button = Button::new(&text).look(look).color(color);
    if button
        .show(ui)
        .on_hover_text("Show the progress and what failed")
        .clicked()
    {
        cx.act(Action::Show(Over::Work));
    }
}

/// The first line. It is a part of the list until it reaches the top, and stays there.
pub fn line(ui: &mut Ui, cx: &mut Cx, parts: &Parts, title: &Title, away: &Away) {
    let above = cx.above;
    let down = (above - cx.scrolled).max(0.0);
    let rect = parts.line.translate(vec2(0.0, down));
    let is_first_level = cx.nav.steps().is_empty();
    let is_at_top = down == 0.0;
    // It moves behind the edge of the screen.
    let clip = parts
        .line
        .with_max_y(parts.body.bottom().max(parts.line.bottom()));
    let rect = rect.translate(vec2(0.0, -away.share * rect.height()));
    let id = ui.scope_id().with("line");
    let builder = UiBuilder::new().max_rect(rect).id_salt(id);
    ui.scope_builder(builder, |ui| {
        ui.shrink_clip_rect(clip);
        // It takes the touches, so that nothing below it is hit.
        ui.interact(rect, id, Sense::click());
        ui.painter().rect_filled(rect, 0.0, ground());
        if is_at_top && cx.scrolled > above {
            widgets::line(
                ui.painter(),
                rect.left(),
                rect.right(),
                rect.bottom(),
                hair(),
            );
        }
        let margin = cx.frame.margin();
        let inner = rect.shrink2(vec2(margin, 0.0));
        let builder = UiBuilder::new().max_rect(inner);
        ui.scope_builder(builder, |ui| {
            let right = egui::Layout::right_to_left(egui::Align::Center);
            ui.with_layout(right, |ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                // While the examples welcome somebody, the button is there.
                if !cx.frame.is_desk() && is_first_level && is_at_top {
                    // One photo at a time is no place to begin something else.
                    // The examples should lead to one's own photos from everywhere.
                    let is_list = matches!(cx.nav.place, Place::Species | Place::Photos);
                    let has_add = is_list || cx.has_examples;
                    doing(ui, cx, has_add);
                }
                match &title.aside {
                    Aside::Nothing => {}
                    Aside::Text(_) if cx.has_examples && is_first_level && !cx.frame.is_desk() => {}
                    Aside::Text(text) => drop(widgets::note(ui, text)),
                    // On a phone, "View" is in the strip.
                    Aside::Menu(text, over)
                        if cx.frame.is_desk() || *over == Over::Rules && is_first_level =>
                    {
                        let button = Button::new(text).look(Look::Bare).menu();
                        let response = button.show(ui);
                        crate::sheets::note_button(ui, *over, response.rect);
                        if response.clicked() {
                            cx.act(Action::Show(*over));
                        }
                    }
                    Aside::Menu(..) => {}
                    Aside::Choice(all, now) => {
                        let names = Vec::from_iter(all.iter().map(|(name, _)| *name));
                        if let Some(k) = Segmented::new(&names, *now).show(ui) {
                            cx.act(all[k].1.clone());
                        }
                    }
                }
                let left = egui::Layout::left_to_right(egui::Align::Center);
                ui.with_layout(left, |ui| {
                    if cx.frame.is_desk() {
                        view::path(ui, cx);
                    }
                    widgets::said(ui, &title.text, &title.note);
                });
            });
        });
    });
}

/// What can be done.
pub fn strip(ui: &mut Ui, cx: &mut Cx, rect: Rect, verbs: Vec<Verb>, away: &Away) {
    let is_column = cx.frame == Frame::Side;
    let screen = ui.ctx().viewport_rect();
    // It goes down behind the places.
    let clip = Rect::from_min_max(
        pos2(screen.left(), rect.top()),
        pos2(screen.right(), rect.bottom()),
    );
    let rect = rect.translate(vec2(0.0, away.share * rect.height()));
    let place = match cx.frame {
        Frame::Side => Rect::from_min_max(pos2(rect.left(), screen.top()), screen.max),
        _ => rect.with_min_x(screen.left()).with_max_x(screen.right()),
    };
    let painter = ui.painter().clone();
    let painter = if is_column {
        painter
    } else {
        painter.with_clip_rect(clip)
    };
    painter.rect_filled(place, 0.0, ground());
    if is_column {
        painter.rect_filled(place.with_max_x(place.left() + 1.0), 0.0, hair());
    } else {
        widgets::line(&painter, place.left(), place.right(), place.top(), hair());
    }
    // Narrow phones have less space between the buttons.
    let is_tight = rect.width() < 380.0;
    let (margin, gap) = match cx.frame {
        Frame::Desk => (MARGIN, 8.0),
        Frame::Side => (8.0, 8.0),
        Frame::Hand if is_tight => (8.0, 6.0),
        Frame::Hand => (12.0, 8.0),
    };
    let inner = rect.shrink2(vec2(margin, if is_column { 8.0 } else { 0.0 }));
    let builder = UiBuilder::new()
        .max_rect(inner.expand(3.0))
        .id_salt("strip");
    ui.scope_builder(builder, |ui| {
        ui.shrink_clip_rect(clip);
        // It takes the touches, so that nothing below it is hit.
        ui.interact(rect, ui.scope_id().with("ground"), Sense::click());
        let (mut first, mut last) = (verbs, Vec::new());
        if let Some(k) = first.iter().position(|verb| *verb == Verb::Space) {
            last = first.split_off(k + 1);
            first.pop();
        }
        last.reverse();
        let center = egui::Align::Center;
        let (forth, back) = if is_column {
            (
                egui::Layout::top_down(center),
                egui::Layout::bottom_up(center),
            )
        } else {
            (
                egui::Layout::left_to_right(center),
                egui::Layout::right_to_left(center),
            )
        };
        let mut area = inner;
        // What is at the end has its place first, and the first button may fill the rest.
        for (layout, verbs, name) in [(back, last, "last"), (forth, first, "first")] {
            let builder = UiBuilder::new().max_rect(area).layout(layout).id_salt(name);
            let used = ui.scope_builder(builder, |ui| {
                ui.spacing_mut().item_spacing = vec2(gap, gap);
                for verb in verbs {
                    show_verb(ui, cx, verb, is_column.then_some(inner.width()));
                }
            });
            let used = used.response.rect;
            if name == "last" && !is_column && used.width() > 1.0 {
                area.max.x = used.left() - gap;
            }
        }
    });
}

fn show_verb(ui: &mut Ui, cx: &mut Cx, verb: Verb, wide: Option<f32>) {
    match verb {
        Verb::Do {
            text,
            act,
            look,
            key,
            count,
            icon,
            is_symbol,
            fills,
        } => {
            let height = if cx.frame.is_desk() { 38.0 } else { 44.0 };
            let mut button = Button::new(&text).look(look).count(count).icon(icon);
            button = button.height(height).font(medium(BODY)).wide(wide);
            if let Some(is_on) = is_symbol {
                button = match cx.frame.is_desk() {
                    true => button.icon(None).on(is_on),
                    false => Button::new("")
                        .icon(icon)
                        .look(look)
                        .height(height)
                        .wide(Some(height))
                        .on(is_on)
                        .name(&text),
                };
            }
            if fills && wide.is_none() && !cx.frame.is_desk() {
                button = button.field().wide(Some(ui.available_width()));
            }
            if let Some((_, name)) = key.filter(|_| wide.is_none()) {
                button = button.key(name);
            }
            let is_clicked = button.show(ui).clicked();
            let pressed = |key| widgets::pressed(ui, key);
            let is_pressed = match key.map(|(key, _)| key) {
                Some(Key::Delete) => pressed(Key::Delete) || pressed(Key::Backspace),
                Some(Key::Plus) => pressed(Key::Plus) || pressed(Key::Equals),
                other => other.is_some_and(pressed),
            };
            if (is_clicked || is_pressed) && look != Look::Off {
                cx.act(act);
            }
        }
        Verb::Decide(photo, decision) => {
            let height = if cx.frame.is_desk() { 38.0 } else { 44.0 };
            // The keys are read by the view, which may be about several photos.
            for (text, key, own, look) in [
                ("Reject", "X", false, Look::Bad),
                ("Keep", "K", true, Look::Own),
            ] {
                let is_on = decision == Some(own);
                let button = Button::new(text).key(key).height(height).wide(wide);
                let button = button
                    .on(is_on)
                    .look(if is_on { look } else { Look::Plain });
                if button.show(ui).clicked() {
                    let stars = (!is_on).then_some(if own { 5 } else { 1 });
                    cx.act(Action::Rate(vec![photo], stars));
                }
            }
        }
        Verb::Say(text) => {
            let text = egui::RichText::new(text).font(sans(SMALL)).color(pencil());
            ui.add(egui::Label::new(text).wrap_mode(match wide {
                Some(_) => egui::TextWrapMode::Wrap,
                None => egui::TextWrapMode::Extend,
            }));
        }
        Verb::Near => {
            let width = wide.unwrap_or(250.0);
            view::photos::near(ui, cx, width);
        }
        Verb::Space => {}
    }
}

/// The drawer of a view, or the filters. `open` is the name of the open tab, if one is open. If there is no such tab now, the first one
/// is open instead, until it is there again.
pub fn drawer(
    ui: &mut Ui,
    cx: &mut Cx,
    parts: &Parts,
    drawer: &mut dyn Drawer,
    open: &mut Option<&'static str>,
) {
    let mut rect = parts.drawer;
    let (tools, tabs) = drawer.controls(cx);
    ui.painter().rect_filled(rect, 0.0, ground());
    if !tools.is_empty() {
        let closed = cx.frame == Frame::Hand && open.is_none();
        let desk = cx.frame.is_desk();
        let margin = if desk { 10.0 } else { 2.0 };
        let least = if desk { 34.0 } else { 44.0 };
        let inner = rect.shrink2(vec2(10.0, margin));
        let height = within(ui, inner, "tools", |ui| {
            ui.spacing_mut().item_spacing = vec2(4.0, 4.0);
            let row = ui.horizontal_wrapped(|ui| {
                for verb in tools {
                    let Verb::Do { text, .. } = &verb else {
                        continue;
                    };
                    let painter = ui.painter();
                    let label = painter.layout_no_wrap(text.clone(), medium(BODY), ink());
                    let width = (label.size().x + 14.0).ceil().max(least);
                    show_verb(ui, cx, verb, Some(width));
                }
                let more = Button::new("More").look(Look::Bare);
                if closed && !tabs.is_empty() && more.show(ui).clicked() {
                    *open = Some("");
                }
            });
            row.response.rect.height()
        });
        if closed || tabs.is_empty() {
            return;
        }
        rect.min.y += height + 2.0 * margin;
    }
    // Every page begins at the top of its drawer, and the filters do not move it.
    let name = format!("{} {}", tabs.first().map_or("", |tab| tab.name), cx.visit);
    let is_desk = cx.frame.is_desk();
    if is_desk && !drawer.is_one_by_one(cx) {
        return within(ui, rect, "drawer", |ui| {
            let _height = widgets::scroll(ui, &name, None, true, |ui, _| {
                let margin = egui::Margin::symmetric(20, 14);
                egui::Frame::NONE.inner_margin(margin).show(ui, |ui| {
                    ui.set_width(rect.width() - 40.0);
                    for (k, tab) in tabs.iter().enumerate() {
                        ui.add_space(if k > 0 { 14.0 } else { 0.0 });
                        let heading = drawer.heading(k, cx);
                        let heading = heading.as_deref().unwrap_or(tab.name);
                        if !heading.is_empty() {
                            widgets::heading(ui, heading);
                            ui.add_space(2.0);
                        }
                        ui.push_id(k, |ui| drawer.show(k, ui, cx));
                    }
                });
            });
            #[cfg(test)]
            TOO_HIGH.set(_height - rect.height());
        });
    }
    let painter = ui.painter().clone();
    let is_column = cx.frame == Frame::Side;
    if is_column {
        let line = rect.with_max_x(rect.left() + 1.0);
        painter.rect_filled(line, 0.0, hair());
    } else if !is_desk {
        widgets::line(&painter, rect.left(), rect.right(), rect.top(), hair());
    }
    let of_name = |name: &str| tabs.iter().position(|tab| tab.name == name).unwrap_or(0);
    // There is room for one on a computer.
    let name_now = open.or(is_desk.then_some("")).filter(|_| !tabs.is_empty());
    let open_tab = name_now.map(of_name);
    let mut touch = |k: usize| {
        let closes = open_tab == Some(k) && !is_desk;
        *open = (!closes).then_some(tabs[k].name);
    };
    // More than two rows of them would take the place of what is below.
    let has_rows = (is_column || is_desk && tabs.len() > 3 && rect.top() > parts.drawer.top())
        && tabs.len() <= 6;
    let bar_height = if !parts.has_tabs {
        0.0
    } else if has_rows {
        ROW * tabs.len().div_ceil(3) as f32
    } else {
        TABS
    };
    // The first name begins where the content does.
    let left = rect.left() + if is_desk { 5.0 } else { 0.0 };
    let bar = rect.with_min_x(left).with_max_y(rect.top() + bar_height);
    within(ui, bar, "tabs", |ui| {
        ui.spacing_mut().item_spacing = vec2(0.0, 0.0);
        if has_rows {
            let inner = bar.shrink2(vec2(8.0, 0.0));
            let width = inner.width() / tabs.len().min(3) as f32;
            for (k, tab) in tabs.iter().enumerate() {
                let min = inner.min + vec2((k % 3) as f32 * width, (k / 3) as f32 * ROW);
                let place = Rect::from_min_size(min, vec2(width, ROW));
                if drawer_tab(ui, place, tab, k, open_tab == Some(k)) {
                    touch(k);
                }
            }
        } else {
            let first = tabs.first().map_or("", |tab| tab.name);
            widgets::row(ui, first, 0.0, false, |row| {
                let widths = tab_widths(row.ui, &tabs, bar.width() - 8.0);
                for (k, (tab, width)) in tabs.iter().zip(widths).enumerate() {
                    let is_open = open_tab == Some(k);
                    let was_touched = row.item(is_open, |ui| {
                        let (place, _) = ui.allocate_exact_size(vec2(width, TABS), Sense::hover());
                        drawer_tab(ui, place, tab, k, is_open)
                    });
                    if was_touched {
                        touch(k);
                    }
                }
            });
        }
    });
    let Some(tab) = open_tab else {
        return;
    };
    let content = Rect::from_min_max(pos2(rect.left(), bar.bottom()), rect.max);
    let content = content.shrink2(vec2(if is_desk { 20.0 } else { 14.0 }, 6.0));
    let window = content.expand2(vec2(6.0, 0.0));
    within(ui, window, "content", |ui| {
        let (name, is_typing) = (format!("{name} {tab}"), !parts.has_tabs);
        let id = ui.scope_id().with(("before typing", &name));
        let last = ui.data(|data| data.get_temp::<Rest>(id));
        let mut rest = last.unwrap_or_default();
        let goal = (rest.is_typing && !is_typing).then_some(rest.scrolled);
        rest.is_typing = is_typing;
        let height = widgets::scroll(ui, &name, goal, false, |ui, view| {
            if !is_typing {
                rest.scrolled = view.top();
            }
            let margin = egui::Margin::symmetric(6, 0);
            egui::Frame::NONE.inner_margin(margin).show(ui, |ui| {
                ui.set_width(content.width());
                drawer.show(tab, ui, cx);
            });
        });
        ui.data_mut(|data| data.insert_temp(id, rest));
        #[cfg(test)]
        TOO_HIGH.set(height - window.height());
        if !is_typing {
            let below = height - window.height() - rest.scrolled;
            widgets::fade(ui.painter(), window, [rest.scrolled, below], 1);
        }
    });
}

#[cfg(test)]
thread_local! {
    /// By how much the content of the drawer is higher than its place, when it was last shown.
    pub static TOO_HIGH: std::cell::Cell<f32> = const { std::cell::Cell::new(0.0) };
}

/// Where the content of a drawer was before somebody typed. The keyboard leaves room only for the field, and when it has
/// closed, everything is in its place again.
#[derive(Debug, Clone, Copy, Default)]
struct Rest {
    scrolled: f32,
    is_typing: bool,
}

/// The space beside the texts of all tabs, which is less if they only fit on a small phone so.
const BESIDE: [f32; 2] = [10.0, 24.0];

fn tab_widths(ui: &Ui, tabs: &[Tab], room: f32) -> Vec<f32> {
    let painter = ui.painter();
    let width = |text: &str, font| painter.layout_no_wrap(text.into(), font, ink()).size().x;
    let texts = tabs.iter().map(|tab| match tab.tone {
        Tone::Any => width(tab.name, bold(BODY)),
        // A value can be long, such as a name.
        _ => width(tab.name, sans(SMALL)).max(width(&tab.value, bold(BODY))),
    });
    let texts = Vec::from_iter(texts);
    let beside = (room - texts.iter().sum::<f32>()) / tabs.len().max(1) as f32;
    let beside = if beside < BESIDE[0] {
        // They have to be scrolled anyway.
        BESIDE[1]
    } else {
        beside.min(BESIDE[1])
    };
    let most = if tabs.len() == 1 { room } else { 170.0 };
    let widths = texts
        .iter()
        .map(|text| (text + beside).clamp(44.0, most.max(44.0)));
    widths.collect()
}

/// Returns whether it was touched.
fn drawer_tab(ui: &mut Ui, rect: Rect, tab: &Tab, k: usize, is_open: bool) -> bool {
    let response = ui.interact(rect, ui.scope_id().with(("tab", k)), Sense::click());
    let painter = ui.painter();
    let mut inner = rect.shrink2(vec2(12.0, 0.0));
    let color = if tab.tone == Tone::Own { blue() } else { ink() };
    if tab.tone == Tone::Any {
        // Nothing is chosen, which takes no words.
        let color = if is_open { ink() } else { pencil() };
        let font = if is_open { bold(BODY) } else { medium(BODY) };
        inner = painter.text(rect.center(), Align2::CENTER_CENTER, tab.name, font, color);
    } else {
        let name = widgets::elided(painter, tab.name, sans(SMALL), pencil(), inner.width());
        let top = pos2(inner.left(), rect.center().y - 22.0);
        painter.galley(top, name, pencil());
        let value = widgets::elided(painter, &tab.value, bold(BODY), color, inner.width() + 6.0);
        painter.galley(top + vec2(0.0, 16.0), value, color);
    }
    if is_open {
        let line = Rect::from_min_max(
            pos2(inner.left(), rect.bottom() - 6.0),
            pos2(inner.right(), rect.bottom() - 3.0),
        );
        painter.rect_filled(line, 0.0, ink());
    }
    widgets::focus_ring(ui, &response, rect.shrink(3.0));
    let name = match &*tab.value {
        "" => tab.name.into(),
        value => format!("{}: {value}", tab.name),
    };
    response.widget_info(|| WidgetInfo::selected(Role::Tab, true, is_open, &name));
    response.clicked()
}

/// A short message above the strip.
pub struct Message {
    pub text: String,
    /// What one can do about it, and the word for that.
    pub act: Option<(&'static str, Action)>,
    /// When it goes away.
    pub until: f64,
}

/// Shows a message. Returns whether it is over.
pub fn message(ui: &mut Ui, cx: &mut Cx, body: Rect, message: &Message) -> bool {
    let now = ui.input(|input| input.time);
    if now > message.until {
        return true;
    }
    let left = std::time::Duration::from_secs_f64(message.until - now);
    ui.ctx().request_repaint_after(left);
    let width = (body.width() - 24.0).min(460.0);
    let min = pos2(body.center().x - width / 2.0, body.bottom() - 58.0);
    let rect = Rect::from_min_size(min, vec2(width, 46.0));
    // It takes the touches, so that nothing below it is hit, such as the film of a series, which can also be dragged.
    let sense = Sense::click_and_drag();
    ui.interact(rect, ui.scope_id().with("message"), sense);
    ui.painter().rect_filled(rect, CORNER, ink());
    let color = paper();
    let act = message.act.as_ref().map(|(word, act)| {
        let shown = ui
            .painter()
            .layout_no_wrap((*word).into(), bold(BODY), color);
        (*word, act, shown)
    });
    // The word is larger for a finger than it looks.
    let side = act.as_ref().map(|(_, _, shown)| shown.size().x + 28.0);
    let room = width - side.map_or(28.0, |side| side + 14.0);
    let text = widgets::elided(ui.painter(), &message.text, sans(BODY), color, room);
    let at = pos2(rect.left() + 14.0, rect.center().y - text.size().y / 2.0);
    ui.painter().galley(at, text, color);
    let label = Rect::from_min_size(rect.min, vec2(room, 46.0));
    ui.interact(label, ui.scope_id().with("message text"), Sense::hover())
        .widget_info(|| WidgetInfo::labeled(Role::Label, true, &message.text));
    if let Some(((word, act, shown), side)) = act.zip(side) {
        let button = rect.with_min_x(rect.right() - side);
        let response = ui.interact(button, ui.scope_id().with("act"), sense);
        let at = button.center() - shown.size() / 2.0;
        ui.painter().galley(at, shown, color);
        response.widget_info(|| WidgetInfo::labeled(Role::Button, true, word));
        if response.clicked() {
            cx.act(act.clone());
            return true;
        }
    }
    false
}

/// The line that shows how far something is.
pub fn progress(ui: &mut Ui, share: f32) -> egui::Response {
    let size = vec2(ui.available_width(), 5.0);
    let (rect, response) = ui.allocate_exact_size(size, Sense::hover());
    ui.painter()
        .rect_filled(rect, 0.0, rail().gamma_multiply(0.5));
    widgets::progress(ui, rect, share);
    response
}

/// Keys that lead back or to a place.
pub fn keys() -> [(Key, Place); Place::ALL.len()] {
    [
        (Key::Num1, Place::Species),
        (Key::Num2, Place::Photos),
        (Key::Num3, Place::Series),
        (Key::Num4, Place::Collages),
        (Key::Num5, Place::Games),
    ]
}
