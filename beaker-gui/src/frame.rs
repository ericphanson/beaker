//! The frame around the views: the band with the places, the strip with what can be done, the first line, the drawer,
//! and messages. This is the only module that knows how large the screen is. A view returns its title, its buttons and
//! its drawer, and this puts them where a thumb or a mouse reaches them best.

use egui::{
    pos2, vec2, Align2, Color32, CornerRadius, Key, Rect, Role, ScrollArea, Sense, Ui, UiBuilder,
    WidgetInfo,
};

use crate::nav::{Over, Place};
use crate::status::State;
use crate::style::{
    bold, medium, sans, serif, BAND, BLUE, INK, LABEL, MARGIN, PAGE, PENCIL, RAIL, RED,
};
use crate::view::{self, Action, Aside, Cx, Drawer, Pick, Tab, Title, Tone, Verb};
use crate::widgets::{self, Button, Look, Segmented};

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
    /// The frame for a screen of this size, without the parts that a phone covers.
    pub fn of(size: egui::Vec2) -> Self {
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

const LINE: f32 = 48.0;
const TABS: f32 = 52.0;
const CONTENT: f32 = 160.0;

/// Where each part of the frame is.
pub struct Parts {
    pub band: Rect,
    pub line: Rect,
    pub body: Rect,
    pub drawer: Rect,
    pub strip: Rect,
    /// How much of the first line and the line above it scrolls away.
    pub room: f32,
}

/// Divides `area`, the screen without the parts that a phone covers.
pub fn parts(
    frame: Frame,
    area: Rect,
    is_first_level: bool,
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
    let (band, strip, drawer) = match frame {
        Frame::Hand => (
            cut(Edge::Bottom, 50.0),
            cut(Edge::Bottom, of(has_strip, 56.0)),
            cut(
                Edge::Bottom,
                match drawer {
                    DrawerSize::None => 0.0,
                    DrawerSize::Tabs => TABS,
                    DrawerSize::Open | DrawerSize::Left => TABS + CONTENT,
                },
            ),
        ),
        Frame::Side => (
            cut(Edge::Left, 78.0),
            cut(Edge::Right, of(has_strip, 104.0)),
            cut(Edge::Right, of(drawer != DrawerSize::None, 320.0)),
        ),
        Frame::Desk => {
            let band = cut(Edge::Top, 52.0);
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
    let line = cut(Edge::Top, if frame.is_desk() { 62.0 } else { LINE });
    Parts {
        band,
        line,
        body: rest,
        drawer,
        strip,
        room: of(frame == Frame::Hand && is_first_level, LINE),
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
pub fn band(ui: &mut Ui, cx: &mut Cx, rect: Rect) {
    let screen = ui.ctx().viewport_rect();
    let ground = match cx.frame {
        Frame::Hand => Rect::from_min_max(pos2(screen.left(), rect.top()), screen.max),
        Frame::Side => Rect::from_min_max(screen.min, pos2(rect.right(), screen.bottom())),
        Frame::Desk => Rect::from_min_max(screen.min, pos2(screen.right(), rect.bottom())),
    };
    ui.painter().rect_filled(ground, 0.0, BAND);
    match cx.frame {
        Frame::Desk => {
            return within(ui, rect.shrink2(vec2(10.0, 0.0)), "band", |ui| {
                desk_band(ui, cx)
            })
        }
        Frame::Hand => {
            let (back, tabs) = rect.split_left_right_at_x(rect.left() + 48.0);
            back_button(ui, cx, back);
            let width = tabs.width() / 4.0;
            for (k, place) in Place::ALL.into_iter().enumerate() {
                let min = tabs.min + vec2(k as f32 * width, 0.0);
                let round = CornerRadius {
                    sw: 4,
                    se: 4,
                    ..CornerRadius::ZERO
                };
                let tab = Rect::from_min_size(min, vec2(width, rect.height()));
                place_tab(ui, cx, place, tab, tab.with_max_y(tab.top() + 44.0), round);
            }
        }
        Frame::Side => {
            let (back, tabs) = rect.split_top_bottom_at_y(rect.top() + 52.0);
            back_button(ui, cx, back);
            let height = tabs.height() / 4.0;
            for (k, place) in Place::ALL.into_iter().enumerate() {
                let min = tabs.min + vec2(0.0, k as f32 * height);
                let round = CornerRadius {
                    nw: 4,
                    sw: 4,
                    ..CornerRadius::ZERO
                };
                let tab = Rect::from_min_size(min, vec2(rect.width(), height));
                place_tab(ui, cx, place, tab, tab.with_min_x(tab.left() + 6.0), round);
            }
        }
    }
    if cx.status.is_working() {
        // The line grows along the edge towards the view.
        let share = cx.status.share();
        let line = match cx.frame {
            Frame::Side => Rect::from_min_max(
                pos2(rect.right() - 3.0, rect.bottom() - share * rect.height()),
                rect.max,
            ),
            _ => Rect::from_min_size(rect.min, vec2(share * rect.width(), 3.0)),
        };
        ui.painter().rect_filled(line, 0.0, INK);
    }
}

/// Whether there is somewhere to go back to.
fn has_back(cx: &Cx) -> bool {
    cx.nav.over.is_some() || cx.is_selecting || !cx.nav.steps().is_empty()
}

/// The way back. At the first level its place is empty, so that the tabs do not move.
fn back_button(ui: &mut Ui, cx: &mut Cx, rect: Rect) {
    if !has_back(cx) {
        return;
    }
    let response = ui.interact(rect, ui.scope_id().with("back"), Sense::click());
    let center = rect.center();
    let points = [vec2(4.0, -8.0), vec2(-4.0, 0.0), vec2(4.0, 8.0)].map(|corner| center + corner);
    let stroke = egui::Stroke::new(2.4_f32, INK);
    ui.painter().line(points.into(), stroke);
    widgets::focus_ring(ui, &response, rect.shrink(6.0));
    response.widget_info(|| WidgetInfo::labeled(Role::Button, true, "Back"));
    if response.clicked() {
        cx.act(Action::Up);
    }
}

/// `rect` takes the touch, and `card` is what is painted if the place is open.
fn place_tab(ui: &mut Ui, cx: &mut Cx, place: Place, rect: Rect, card: Rect, round: CornerRadius) {
    let is_open = cx.nav.place == place;
    let response = ui.interact(rect, ui.scope_id().with(place.title()), Sense::click());
    if is_open {
        ui.painter().rect_filled(card, round, LABEL);
    } else if response.hovered() {
        ui.painter()
            .rect_filled(card, round, Color32::from_white_alpha(50));
    }
    let size = if rect.width() < 82.0 { 15.0 } else { 16.0 };
    let font = if is_open { bold(size) } else { medium(size) };
    let center = Align2::CENTER_CENTER;
    ui.painter()
        .text(card.center(), center, place.title(), font, INK);
    widgets::focus_ring(ui, &response, card.shrink(3.0));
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
        collection(ui, cx, 260.0);
        ui.add_space(4.0);
        let back = middle(ui, 40.0);
        back_button(ui, cx, back);
        ui.spacing_mut().item_spacing.x = 0.0;
        for place in Place::ALL {
            let tab = middle(ui, if rect.width() < 900.0 { 84.0 } else { 104.0 });
            let card = tab.with_min_y(tab.top() + 7.0);
            let round = CornerRadius {
                nw: 4,
                ne: 4,
                ..CornerRadius::ZERO
            };
            place_tab(ui, cx, place, tab, card, round);
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            if Button::new("Settings").look(Look::Bare).show(ui).clicked() {
                cx.act(Action::Show(Over::Settings));
            }
            doing(ui, cx);
        });
    });
}

/// The name of what is open, which opens the menu.
fn collection(ui: &mut Ui, cx: &mut Cx, width: f32) {
    let font = serif(if cx.frame.is_desk() { 16.0 } else { 18.0 });
    let name = widgets::elided(ui.painter(), cx.name, font.clone(), INK, width - 32.0);
    let label = format!("{}. Open something else", cx.name);
    let shown: String = name.rows.iter().map(|row| row.text()).collect();
    let button = Button::new(&shown).font(font).look(Look::Bare).name(&label);
    if button.menu().show(ui).clicked() {
        cx.act(Action::Show(Over::Menu));
    }
}

/// "Add photos", or what beaker is doing. That opens the sheet with the rest.
fn doing(ui: &mut Ui, cx: &mut Cx) {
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
    if status.is_quiet() {
        let text = if cfg!(target_arch = "wasm32") {
            "Add photos"
        } else {
            "Open photos"
        };
        if Button::new(text).look(look).show(ui).clicked() {
            cx.act(Action::Ask(Pick::Files));
        }
        return;
    }
    let (text, is_bad) = match &status.state {
        _ if status.saving.is_some() => ("Saving".into(), false),
        State::Failed(_) => ("Stopped by an error".into(), true),
        State::Stopping => ("Stopping".into(), false),
        State::Stopped => ("Stopped".into(), false),
        State::Working if status.all == 0 => ("Looking for photos".into(), false),
        State::Working => match status.short() {
            Some(text) => (text, false),
            _ => (format!("Birds in {}", status.numbers()), false),
        },
        State::Idle if status.trouble.is_some() => ("Not saved".into(), true),
        State::Idle if status.failed + status.lost.len() > 0 => {
            let failed = status.failed + status.lost.len();
            (format!("{failed} failed"), true)
        }
        State::Idle if status.nameless.is_some() => ("No names".into(), true),
        State::Idle => ("Saved".into(), false),
    };
    let color = if is_bad { RED } else { INK };
    let button = Button::new(&text).look(look).color(color);
    if button
        .show(ui)
        .on_hover_text("Show the progress and what failed")
        .clicked()
    {
        cx.act(Action::Show(Over::Work));
    }
}

/// The first line, and on a phone the line with the collection. Both scroll with the view until the first line is at the
/// top.
pub fn lines(ui: &mut Ui, cx: &mut Cx, parts: &Parts, title: &Title, is_first_level: bool) {
    let away = cx.scrolled.clamp(0.0, parts.room);
    let rect = parts.line.translate(vec2(0.0, parts.room - away));
    ui.painter().rect_filled(rect, 0.0, PAGE);
    if parts.room > 0.0 {
        let line = parts.line.translate(vec2(0.0, -away));
        let line = line.shrink2(vec2(6.0, 0.0)).with_max_x(line.right() - 12.0);
        let builder = UiBuilder::new().max_rect(line).id_salt("collection");
        ui.scope_builder(builder, |ui| {
            ui.set_clip_rect(
                ui.clip_rect()
                    .intersect(parts.line.expand2(vec2(20.0, 0.0))),
            );
            ui.horizontal_centered(|ui| {
                collection(ui, cx, line.width() - 150.0);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    doing(ui, cx)
                });
            });
        });
    }
    let margin = cx.frame.margin();
    let right = if cx.frame.is_desk() { 16.0 } else { 14.0 };
    let inner = Rect::from_min_max(rect.min + vec2(margin, 0.0), rect.max - vec2(right, 0.0));
    within(ui, inner.expand2(vec2(4.0, 0.0)), "first line", |ui| {
        ui.horizontal_centered(|ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                // Beside an open drawer there is only room for the title.
                if cx.frame == Frame::Side && is_first_level && rect.width() > 480.0 {
                    doing(ui, cx);
                    let width = (0.4 * ui.available_width()).min(200.0);
                    collection(ui, cx, width);
                }
                match &title.aside {
                    Aside::Nothing => {}
                    Aside::Text(text) => drop(widgets::note(ui, text)),
                    Aside::Menu(text, over) => {
                        let button = Button::new(text).look(Look::Bare).menu();
                        if button.show(ui).clicked() {
                            cx.act(Action::Show(*over));
                        }
                    }
                }
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    ui.add_space(4.0);
                    if cx.frame.is_desk() {
                        view::path(ui, cx);
                    }
                    let size = if cx.frame.is_desk() { 23.0 } else { 20.0 };
                    widgets::said(ui, &title.text, size);
                });
            });
        });
    });
}

/// What can be done.
pub fn strip(ui: &mut Ui, cx: &mut Cx, rect: Rect, verbs: Vec<Verb>) {
    let is_column = cx.frame == Frame::Side;
    let screen = ui.ctx().viewport_rect();
    let (ground, color) = match cx.frame {
        Frame::Hand => (rect.with_max_x(screen.right()), LABEL),
        Frame::Side => (
            Rect::from_min_max(pos2(rect.left(), screen.top()), screen.max),
            LABEL,
        ),
        Frame::Desk => (rect, BAND),
    };
    let ground = if is_column {
        ground
    } else {
        ground.with_min_x(screen.left()).with_max_x(screen.right())
    };
    ui.painter().rect_filled(ground, 0.0, color);
    // Narrow phones have less space between the buttons.
    let is_tight = rect.width() < 380.0;
    let (margin, gap) = match cx.frame {
        Frame::Desk => (MARGIN, 8.0),
        Frame::Side => (8.0, 8.0),
        Frame::Hand if is_tight => (8.0, 6.0),
        Frame::Hand => (12.0, 8.0),
    };
    let inner = rect.shrink2(vec2(margin, if is_column { 8.0 } else { 0.0 }));
    within(ui, inner.expand(3.0), "strip", |ui| {
        let (mut first, mut last) = (verbs, Vec::new());
        if let Some(k) = first.iter().position(|verb| *verb == Verb::Space) {
            last = first.split_off(k + 1);
            first.pop();
        }
        last.reverse();
        let wide = is_column.then_some(inner.width());
        let mut show = |ui: &mut Ui, verbs: Vec<Verb>| {
            for verb in verbs {
                show_verb(ui, cx, verb, wide);
            }
        };
        let (forth, back) = if is_column {
            let center = egui::Align::Center;
            (
                egui::Layout::top_down(center),
                egui::Layout::bottom_up(center),
            )
        } else {
            let center = egui::Align::Center;
            (
                egui::Layout::left_to_right(center),
                egui::Layout::right_to_left(center),
            )
        };
        let area = ui.max_rect().shrink(3.0);
        for (layout, verbs, name) in [(forth, first, "first"), (back, last, "last")] {
            let builder = UiBuilder::new().max_rect(area).layout(layout).id_salt(name);
            ui.scope_builder(builder, |ui| {
                ui.spacing_mut().item_spacing = vec2(gap, gap);
                show(ui, verbs);
            });
        }
    });
}

fn show_verb(ui: &mut Ui, cx: &mut Cx, verb: Verb, wide: Option<f32>) {
    let fill = if cx.frame.is_desk() {
        LABEL
    } else {
        Color32::from_gray(0xd4)
    };
    match verb {
        Verb::Do {
            text,
            act,
            look,
            key,
            count,
        } => {
            let mut button = Button::new(&text).look(look).fill(fill).count(count);
            button = button.height(40.0).font(medium(16.0)).wide(wide);
            if let Some((_, name)) = key {
                button = button.key(name);
            }
            let is_clicked = button.show(ui).clicked();
            let is_pressed = key.is_some_and(|(key, _)| widgets::pressed(ui, key));
            if (is_clicked || is_pressed) && look != Look::Off {
                cx.act(act);
            }
        }
        Verb::Choose {
            of,
            chosen,
            act,
            keys: _,
        } => {
            // The keys are read by the view, which may be about several photos.
            let choice = Segmented::new(&of, chosen).own(2).bad(0);
            if let Some(k) = choice.tall().column(wide).show(ui) {
                let [first, second, third] = act;
                cx.act([first, second, third][k].clone());
            }
        }
        Verb::Say(text) => {
            let text = egui::RichText::new(text).font(sans(14.0)).color(PENCIL);
            ui.add(egui::Label::new(text).wrap_mode(match wide {
                Some(_) => egui::TextWrapMode::Wrap,
                None => egui::TextWrapMode::Extend,
            }));
        }
        Verb::Space => {}
    }
}

/// The drawer of a view, or the filters. `open` is the open tab, if one is open.
pub fn drawer(
    ui: &mut Ui,
    cx: &mut Cx,
    rect: Rect,
    drawer: &mut dyn Drawer,
    open: &mut Option<usize>,
) {
    let tabs = drawer.tabs(cx);
    ui.painter().rect_filled(rect, 0.0, PAGE);
    if cx.frame.is_desk() {
        return within(ui, rect, "drawer", |ui| {
            let area = ScrollArea::vertical().auto_shrink(false);
            area.show(ui, |ui| {
                let margin = egui::Margin::symmetric(20, 14);
                egui::Frame::NONE.inner_margin(margin).show(ui, |ui| {
                    ui.set_width(rect.width() - 40.0);
                    for (k, tab) in tabs.iter().enumerate() {
                        widgets::heading(ui, tab.name);
                        ui.add_space(2.0);
                        ui.push_id(k, |ui| drawer.show(k, ui, cx));
                        ui.add_space(16.0);
                    }
                });
            });
        });
    }
    let painter = ui.painter().clone();
    let is_column = cx.frame == Frame::Side;
    if is_column {
        let line = rect.with_max_x(rect.left() + 1.0);
        painter.rect_filled(line, 0.0, INK);
    } else {
        widgets::line(&painter, rect.left(), rect.right(), rect.top(), INK);
    }
    let open_tab = open.filter(|&open| open < tabs.len());
    let bar_height = if is_column {
        46.0 * tabs.len().div_ceil(4) as f32
    } else {
        TABS
    };
    let bar = rect.with_max_y(rect.top() + bar_height);
    within(ui, bar, "tabs", |ui| {
        ui.spacing_mut().item_spacing = vec2(0.0, 0.0);
        if is_column {
            let inner = bar.shrink2(vec2(8.0, 0.0));
            let width = inner.width() / 4.0;
            for (k, tab) in tabs.iter().enumerate() {
                let min = inner.min + vec2((k % 4) as f32 * width, (k / 4) as f32 * 46.0);
                let place = Rect::from_min_size(min, vec2(width, 46.0));
                drawer_tab(ui, place, tab, k, open);
            }
        } else {
            let area = ScrollArea::horizontal()
                .auto_shrink(false)
                .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden);
            area.show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.add_space(4.0);
                    for (k, tab) in tabs.iter().enumerate() {
                        let width = tab_width(ui, tab);
                        let size = vec2(width, TABS);
                        let (place, _) = ui.allocate_exact_size(size, Sense::hover());
                        drawer_tab(ui, place, tab, k, open);
                    }
                    ui.add_space(4.0);
                });
            });
        }
    });
    let Some(tab) = open_tab else {
        return;
    };
    let content = Rect::from_min_max(pos2(rect.left(), bar.bottom()), rect.max);
    let content = content.shrink2(vec2(14.0, 6.0));
    within(ui, content.expand2(vec2(6.0, 0.0)), "content", |ui| {
        let area = ScrollArea::vertical().auto_shrink(false).id_salt(tab);
        area.scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden)
            .show(ui, |ui| {
                let margin = egui::Margin::symmetric(6, 0);
                egui::Frame::NONE.inner_margin(margin).show(ui, |ui| {
                    ui.set_width(content.width());
                    drawer.show(tab, ui, cx);
                });
            });
    });
}

fn tab_width(ui: &Ui, tab: &Tab) -> f32 {
    let painter = ui.painter();
    let name = painter.layout_no_wrap(tab.name.into(), sans(12.5), PENCIL);
    let value = painter.layout_no_wrap(tab.value.clone(), bold(15.0), INK);
    // A value can be long, such as a name.
    (name.size().x.max(value.size().x) + 20.0).clamp(44.0, 170.0)
}

fn drawer_tab(ui: &mut Ui, rect: Rect, tab: &Tab, k: usize, open: &mut Option<usize>) {
    let is_open = *open == Some(k);
    let response = ui.interact(rect, ui.scope_id().with(("tab", k)), Sense::click());
    let painter = ui.painter();
    let inner = rect.shrink2(vec2(10.0, 0.0));
    let (font, color) = match tab.tone {
        Tone::Any => (sans(15.0), PENCIL),
        Tone::Set => (bold(15.0), INK),
        Tone::Own => (bold(15.0), BLUE),
    };
    let name = widgets::elided(painter, tab.name, sans(12.5), PENCIL, inner.width());
    painter.galley(inner.min + vec2(0.0, 7.0), name, PENCIL);
    let value = widgets::elided(painter, &tab.value, font, color, inner.width() + 6.0);
    painter.galley(inner.min + vec2(0.0, 23.0), value, color);
    if is_open {
        let line = Rect::from_min_max(
            pos2(inner.left(), rect.bottom() - 6.0),
            pos2(inner.right(), rect.bottom() - 3.0),
        );
        painter.rect_filled(line, 0.0, INK);
    }
    widgets::focus_ring(ui, &response, rect.shrink(3.0));
    let name = format!("{}: {}", tab.name, tab.value);
    response.widget_info(|| WidgetInfo::selected(Role::Tab, true, is_open, &name));
    if response.clicked() {
        *open = (!is_open).then_some(k);
        response.scroll_to_me(None);
    }
}

/// A short message above the strip.
pub struct Message {
    pub text: String,
    pub can_undo: bool,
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
    // It takes the touches, so that nothing below it is hit.
    ui.interact(rect, ui.scope_id().with("message"), Sense::click());
    ui.painter().rect_filled(rect, 3.0, INK);
    let room = width - if message.can_undo { 100.0 } else { 28.0 };
    let color = Color32::WHITE;
    let text = widgets::elided(ui.painter(), &message.text, sans(15.0), color, room);
    let at = pos2(rect.left() + 14.0, rect.center().y - text.size().y / 2.0);
    ui.painter().galley(at, text, color);
    let label = Rect::from_min_size(rect.min, vec2(room, 46.0));
    ui.interact(label, ui.scope_id().with("message text"), Sense::hover())
        .widget_info(|| WidgetInfo::labeled(Role::Label, true, &message.text));
    if message.can_undo {
        let undo = rect.with_min_x(rect.right() - 74.0);
        let response = ui.interact(undo, ui.scope_id().with("undo"), Sense::click());
        let center = Align2::CENTER_CENTER;
        ui.painter()
            .text(undo.center(), center, "Undo", bold(15.0), color);
        response.widget_info(|| WidgetInfo::labeled(Role::Button, true, "Undo"));
        if response.clicked() {
            cx.act(Action::Undo);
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
        .rect_filled(rect, 0.0, RAIL.gamma_multiply(0.5));
    let done = rect.with_max_x(rect.left() + rect.width() * share.clamp(0.0, 1.0));
    ui.painter().rect_filled(done, 0.0, INK);
    response
}

/// Keys that lead back or to a place.
pub fn keys() -> [(Key, Place); 4] {
    [
        (Key::Num1, Place::LifeList),
        (Key::Num2, Place::Photos),
        (Key::Num3, Place::Series),
        (Key::Num4, Place::Collages),
    ]
}
