//! The film of a series: the shots beside each other, with a bar for the detail of each. A finger that slides along it
//! flips through the shots.

use std::ops::RangeInclusive;

use egui::{pos2, vec2, Align2, CursorIcon, Key, Pos2, Rect, Role, Sense, Ui, WidgetInfo};

use super::row::fade;
use super::{focus_ring, steps, Fate};
use crate::collection::around;
use crate::frame;
use crate::sheets::rules::MOST;
use crate::style::{blue, bold, ink, medium, paper, pencil, rail, sans, BODY, CORNER, SMALL};
use crate::view::Cx;

/// One shot.
pub struct Frame {
    pub photo: usize,
    pub detail: Option<f32>,
    /// What the owner decided, and whether it is kept in the end.
    pub decision: Option<bool>,
    pub is_kept: bool,
    pub is_selected: bool,
    pub name: String,
}

/// What somebody did with the film.
#[derive(Debug, Clone, PartialEq)]
pub enum Did {
    Go(usize),
    /// Selecting: one shot, or all that the finger has passed.
    Toggle(usize),
    Select(Vec<usize>),
    /// The least detail of a shot that is kept, and whether the pointer still holds the limit.
    Limit(Option<f32>, bool),
}

/// The narrowest shot. If there are more, the film scrolls.
const LEAST: f32 = 30.0;
const NUMBER: f32 = 20.0;
const GAP: f32 = 3.0;
/// The room for the handle of the limit on a computer.
const HANDLE: f32 = 104.0;
const HOLD: f64 = 0.42;

#[derive(Default)]
pub struct Film {
    offset: f32,
    /// The shot and the number of shots for which it was scrolled.
    shown: Option<(usize, usize)>,
    press: Option<Press>,
}

struct Press {
    index: usize,
    at: Pos2,
    time: f64,
    is_selecting: bool,
    /// Whether holding has selected it already.
    is_held: bool,
}

/// The height of the bars and of the pictures.
fn heights(frame: frame::Frame) -> [f32; 2] {
    match frame {
        frame::Frame::Hand => [34.0, 46.0],
        frame::Frame::Side => [0.0, 40.0],
        frame::Frame::Desk => [56.0, 76.0],
    }
}

/// How high all of it is.
pub fn height(frame: frame::Frame) -> f32 {
    let [bars, pictures] = heights(frame);
    bars + pictures + NUMBER + 14.0
}

impl Film {
    pub fn show(
        &mut self,
        ui: &mut Ui,
        cx: &mut Cx,
        shots: &[Frame],
        current: usize,
        limit: Option<f32>,
    ) -> Option<Did> {
        let area = ui.available_rect_before_wrap();
        let is_desk = cx.frame.is_desk();
        let [bars_height, picture_height] = heights(cx.frame);
        let margin = cx.frame.margin();
        let mut inner = area.shrink2(vec2(margin, 0.0));
        inner.min.y += 6.0;
        if is_desk {
            inner.min.x += HANDLE;
        }
        // A few shots do not fill all of a computer.
        let most = 1.5 * picture_height;
        let slot = (inner.width() / shots.len() as f32).clamp(LEAST, most.max(LEAST));
        let long = slot * shots.len() as f32;
        let bars = inner.with_max_y(inner.top() + bars_height);
        let pictures = Rect::from_min_max(
            pos2(inner.left(), bars.bottom() + 2.0),
            pos2(inner.right(), bars.bottom() + 2.0 + picture_height),
        );
        let mut did = None;

        // The shot in front stays in view.
        let far = (long - inner.width()).max(0.0);
        if self.shown != Some((current, shots.len())) && self.press.is_none() {
            let middle = (current as f32 + 0.5) * slot;
            self.offset = middle - inner.width() / 2.0;
            self.shown = Some((current, shots.len()));
        }
        self.offset = self.offset.clamp(0.0, far);
        let left = inner.left() - self.offset;
        let place = |k: usize| left + k as f32 * slot;

        let id = ui.scope_id().with("film");
        let response = ui.interact(inner.expand2(vec2(6.0, 6.0)), id, Sense::click_and_drag());
        let index = |at: Pos2| {
            let k = ((at.x - left) / slot).floor().max(0.0) as usize;
            k.min(shots.len() - 1)
        };
        let (time, modifiers, scrolled) = ui.input(|input| {
            let scrolled = input.smooth_scroll_delta();
            (input.time, input.modifiers, scrolled)
        });
        if response.contains_pointer() && far > 0.0 {
            self.offset -= scrolled.x + scrolled.y;
        }
        let is_down = response.is_pointer_button_down_on();
        match response.interact_pointer_pos().filter(|_| is_down) {
            Some(at) => {
                let k = index(at);
                let press = self.press.get_or_insert(Press {
                    index: k,
                    at,
                    time,
                    is_selecting: cx.is_selecting || modifiers.command || modifiers.shift,
                    is_held: false,
                });
                let is_still = (at - press.at).length() < 6.0;
                if !press.is_selecting && is_still && ui.input(|input| input.any_touches()) {
                    let left = press.time + HOLD - time;
                    if left > 0.0 {
                        let left = std::time::Duration::from_secs_f64(left);
                        ui.ctx().request_repaint_after(left);
                    } else {
                        (press.is_selecting, press.is_held) = (true, true);
                        did = Some(Did::Select(vec![k]));
                    }
                }
                if !press.is_selecting && k != current {
                    did = Some(Did::Go(k));
                }
                // At the end of what is visible, it goes on.
                let edge = 20.0;
                let by = match at.x {
                    x if x < inner.left() + edge => -4.0,
                    x if x > inner.right() - edge => 4.0,
                    _ => 0.0,
                };
                let next = (self.offset + by).clamp(0.0, far);
                if next != self.offset && !is_still {
                    self.offset = next;
                    ui.ctx().request_repaint();
                }
            }
            None => {
                if let Some(press) = self.press.take() {
                    let end = ui.input(|input| input.pointer.interact_pos());
                    let end = end.map_or(press.index, index);
                    let range = press.index.min(end)..=press.index.max(end);
                    if press.is_selecting {
                        did = Some(match range.clone().count() {
                            1 if press.is_held => Did::Select(vec![end]),
                            1 if modifiers.shift => {
                                let from = current.min(end)..=current.max(end);
                                Did::Select(from.collect())
                            }
                            1 => Did::Toggle(end),
                            _ => Did::Select(range.collect()),
                        });
                    }
                    self.shown = Some((current, shots.len()));
                }
            }
        }

        // The bars show how the shots differ, so they do not start at 0. If the shots hardly differ, neither do the bars.
        let details = shots.iter().filter_map(|shot| shot.detail);
        let most = details.clone().fold(1.0, f32::max);
        let least = details.fold(most, f32::min);
        let scale = (most - 1.3 * (most - least).max(0.3 * most))..=(most + 0.05 * most);
        let y = |detail: f32| egui::remap_clamp(detail, scale.clone(), bars.bottom()..=bars.top());
        let clip = Rect::from_x_y_ranges(area.x_range(), area.y_range());
        let clip = if far > 0.0 {
            clip.with_min_x(inner.left() - 6.0)
        } else {
            clip
        };
        let painter = ui.painter().with_clip_rect(clip);
        for (k, shot) in shots.iter().enumerate() {
            let column = Rect::from_x_y_ranges(place(k)..=place(k) + slot - GAP, inner.y_range());
            if !column.intersects(clip) {
                continue;
            }
            if bars.height() > 0.0 {
                let color = if shot.is_kept { ink() } else { rail() };
                if let Some(detail) = shot.detail {
                    let bar = Rect::from_x_y_ranges(column.x_range(), y(detail)..=bars.bottom());
                    painter.rect_filled(bar, 0.0, color);
                }
            }
            let picture = Rect::from_x_y_ranges(column.x_range(), pictures.y_range());
            let one = &cx.collection.photos[shot.photo];
            let bird = cx.collection.best_bird_of_series(shot.photo);
            let bird = bird.and_then(|bird| one.birds().get(bird));
            let part = one
                .size()
                .zip(bird)
                .map(|(size, bird)| around(size, bird, false, picture.aspect_ratio(), 0.85));
            ui.scope(|ui| {
                ui.set_clip_rect(clip.intersect(ui.clip_rect()));
                cx.paint(ui, picture, shot.photo, part);
            });
            if let Some(fate) = Fate::of(shot.decision, shot.is_kept) {
                fate.draw(&painter, picture);
            }
            let number = Rect::from_min_size(
                pos2(column.left(), pictures.bottom() + 3.0),
                vec2(column.width(), NUMBER - 2.0),
            );
            let is_current = k == current;
            let (color, font) = match (shot.is_selected, is_current) {
                (true, _) => (egui::Color32::WHITE, bold(SMALL)),
                (_, true) => (paper(), bold(SMALL)),
                _ => (pencil(), sans(SMALL)),
            };
            if shot.is_selected || is_current {
                let fill = if shot.is_selected { blue() } else { ink() };
                painter.rect_filled(number, 3.0, fill);
            }
            // Numbers in between are left out where there is no room.
            if slot >= 24.0 || is_current {
                let text = (k + 1).to_string();
                painter.text(number.center(), Align2::CENTER_CENTER, text, font, color);
            }
            let own = Rect::from_x_y_ranges(column.x_range(), area.y_range());
            let one = ui.interact(own, id.with(("shot", shot.photo)), Sense::hover());
            one.widget_info(|| WidgetInfo::selected(Role::Button, true, is_current, &shot.name));
        }
        fade(&painter, clip, [self.offset, far - self.offset]);
        if is_desk {
            let handle = self.limit(ui, area.left() + margin, bars, scale.clone(), limit);
            did = did.or(handle);
        }
        if let Some(limit) = limit.filter(|_| bars.height() > 0.0) {
            let line = Rect::from_min_max(
                pos2(inner.left().max(area.left()), y(limit) - 1.0),
                pos2(inner.right(), y(limit) + 1.0),
            );
            ui.painter().rect_filled(line, 0.0, blue());
        }
        did
    }

    /// The handle at the left of the bars, which moves the limit up and down.
    fn limit(
        &self,
        ui: &mut Ui,
        left: f32,
        bars: Rect,
        scale: RangeInclusive<f32>,
        limit: Option<f32>,
    ) -> Option<Did> {
        let high = 30.0;
        let heights = bars.bottom()..=bars.top();
        let y = egui::remap_clamp(limit.unwrap_or(0.0), scale.clone(), heights.clone());
        let middle = y.clamp(bars.top() + high / 2.0 - 4.0, bars.bottom() + 6.0);
        let rect = Rect::from_min_max(
            pos2(left, middle - high / 2.0),
            pos2(left + HANDLE - 12.0, middle + high / 2.0),
        );
        let id = ui.scope_id().with("limit");
        let response = ui.interact(rect, id, Sense::click_and_drag());
        let (fill, color) = match limit {
            Some(_) => (blue(), egui::Color32::WHITE),
            None => (crate::style::field(), ink()),
        };
        let painter = ui.painter();
        painter.rect_filled(rect, CORNER, fill);
        let text = match limit {
            Some(_) => "Keep above",
            None => "Sharpness",
        };
        let center = Align2::CENTER_CENTER;
        painter.text(rect.center(), center, text, medium(BODY), color);
        if limit.is_some() {
            let line = Rect::from_min_max(pos2(rect.right(), y - 1.0), pos2(bars.left(), y + 1.0));
            painter.rect_filled(line, 0.0, blue());
        }
        focus_ring(ui, &response, rect);
        let value = f64::from(limit.unwrap_or(0.0));
        response.widget_info(|| WidgetInfo::slider(true, value, "Least detail"));
        let by = steps(
            ui,
            &response,
            [Key::ArrowDown, Key::ArrowLeft],
            [Key::ArrowUp, Key::ArrowRight],
        );
        let new = if by != 0.0 {
            Some((limit.unwrap_or(0.0).max(*scale.start()) + by, false))
        } else {
            let at = response
                .interact_pointer_pos()
                .filter(|_| response.dragged());
            at.map(|at| (egui::remap_clamp(at.y, heights, scale.clone()), true))
        };
        response
            .on_hover_and_drag_cursor(CursorIcon::ResizeVertical)
            .on_hover_text("Drag it up, and beaker keeps every shot above the line");
        let (new, is_held) = new?;
        let new = new.round().min(MOST);
        let least = scale.start().max(1.0);
        Some(Did::Limit(Some(new).filter(|new| *new >= least), is_held))
    }
}
