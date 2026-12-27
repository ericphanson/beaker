//! The index at the right edge, which is also the scroll bar: the groups in a list. On a computer their names are spread
//! over the height, and a click or a drag scrolls there. On a phone there is a mark for each, and the names appear when a
//! finger slides along them or touches them.

use std::ops::Range;

use egui::{pos2, vec2, Id, Key, Rect, Role, Sense, Ui, WidgetInfo};

use super::grid::Layout;
use super::{elided, focus_ring, steps};
use crate::collection::{merged, Group};
use crate::style::{bold, sans, CORNER, INK, LABEL, PAGE, PENCIL, RAIL};

const ROW: f32 = 23.0;
/// The distance between marks on a phone, and the width of the names beside them.
const MARK: f32 = 26.0;
const FAN: f32 = 190.0;

#[derive(Debug, Default)]
pub struct Index {
    /// On a phone: whether the names were opened with a touch.
    is_open: bool,
    /// The group whose name was shown last while a finger slides or the list scrolls, and until when.
    flash: Option<(usize, f64)>,
    /// Where the list was in the last frame.
    before: f32,
}

impl Index {
    /// Shows the index in all of `rect`, for the part of the content that is `visible`. Returns where to scroll to.
    pub fn show(
        &mut self,
        ui: &mut Ui,
        rect: Rect,
        groups: &[Group],
        layout: &Layout,
        visible: &Range<f32>,
    ) -> Option<f32> {
        if super::is_phone(ui) {
            self.marks(ui, rect, groups, layout, visible)
        } else {
            names(ui, rect, groups, layout, visible)
        }
    }

    fn marks(
        &mut self,
        ui: &mut Ui,
        rect: Rect,
        groups: &[Group],
        layout: &Layout,
        visible: &Range<f32>,
    ) -> Option<f32> {
        let before = std::mem::replace(&mut self.before, visible.start);
        if visible.end - visible.start >= layout.height {
            return None;
        }
        // At least 9 points apart, or nobody can hit the right one.
        let list = merged(groups, ((rect.height() - 16.0) / 9.0) as usize);
        if list.len() < 2 {
            return None;
        }
        let pitch = ((rect.height() - 16.0) / list.len() as f32).min(MARK);
        let y = |k: usize| rect.top() + 10.0 + (k as f32 + 0.5) * pitch;
        let at = |pointer: egui::Pos2| {
            let k = (pointer.y - rect.top() - 10.0) / pitch;
            (k.max(0.0) as usize).min(list.len() - 1)
        };
        let seen = seen(&list, layout, visible);
        let id = Id::unique("index").with(ui.scope_id());
        let time = ui.input(|input| input.time);
        let mut goal = None;
        if self.is_open {
            // A touch beside the names closes them.
            let beside = ui.interact(ui.clip_rect(), id.with("beside"), Sense::click_and_drag());
            if beside.clicked() || beside.drag_started() {
                self.is_open = false;
            }
        }
        let fan = Rect::from_min_max(
            pos2(rect.right() - FAN, rect.top()),
            pos2(rect.right(), y(list.len() - 1) + pitch / 2.0 + 8.0),
        );
        let place = if self.is_open { fan } else { rect };
        let response = ui.interact(place, id, Sense::click_and_drag());
        let pointer = response.interact_pointer_pos();
        if let Some(pointer) = pointer.filter(|_| response.dragged()) {
            let k = at(pointer);
            if self.flash.is_none_or(|(last, _)| last != k) {
                crate::buzz(4);
            }
            self.flash = Some((k, time + 0.7));
            self.is_open = false;
            goal = Some(layout.row_top(list[k].start).max(0.1));
        } else if let Some(pointer) = pointer.filter(|_| response.clicked()) {
            if self.is_open {
                goal = Some(layout.row_top(list[at(pointer)].start).max(0.1));
            }
            self.is_open = !self.is_open;
        } else if (visible.start - before).abs() > 60.0 {
            self.flash = Some((seen.start, time + 0.7));
        }
        let step = steps(ui, &response, [Key::ArrowUp], [Key::ArrowDown]);
        if step != 0.0 {
            let next = (seen.start as f32 + step).clamp(0.0, list.len() as f32 - 1.0);
            goal = Some(layout.row_top(list[next as usize].start));
        }
        let title = format!("Index, at {}", list[seen.start].title);
        response.widget_info(|| WidgetInfo::labeled(Role::ScrollBar, true, &title));

        let painter = ui.painter();
        let is_sliding = response.dragged();
        if self.is_open || is_sliding {
            painter.rect_filled(fan, CORNER, LABEL);
            for (k, group) in list.iter().enumerate() {
                let is_here = is_sliding && self.flash.is_some_and(|(here, _)| here == k);
                let row =
                    Rect::from_center_size(pos2(fan.center().x, y(k)), vec2(fan.width(), pitch));
                if is_here {
                    painter.rect_filled(row, 0.0, INK);
                }
                // Where names are closer than their letters are high, only some have room.
                let every = (15.0 / pitch).ceil() as usize;
                if k % every != 0 && !is_here {
                    continue;
                }
                let color = if is_here { PAGE } else { INK };
                let font = if seen.contains(&k) {
                    bold(14.0)
                } else {
                    sans(14.0)
                };
                let text = elided(painter, &group.short, font, color, fan.width() - 52.0);
                let at = pos2(fan.left() + 14.0, row.center().y - text.size().y / 2.0);
                painter.galley(at, text, color);
            }
        } else if let Some((k, _)) = self.flash.filter(|(_, until)| *until > time) {
            // The name of the group stands beside its mark for a moment.
            let k = k.min(list.len() - 1);
            let width = FAN - 40.0;
            let text = elided(painter, &list[k].short, bold(14.0), INK, width);
            let size = text.size() + vec2(20.0, 14.0);
            let label = Rect::from_min_size(
                pos2(rect.right() - 30.0 - size.x, y(k) - size.y / 2.0),
                size,
            );
            painter.rect_filled(label, CORNER, LABEL);
            painter.galley(label.min + vec2(10.0, 7.0), text, INK);
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(100));
        }
        for k in 0..list.len() {
            let (width, height, color) = match seen.contains(&k) {
                true => (20.0, 4.0, INK),
                false => (9.0, 2.0, RAIL),
            };
            let right = rect.right();
            let mark = Rect::from_min_max(
                pos2(right - width, y(k) - height / 2.0),
                pos2(right, y(k) + height / 2.0),
            );
            painter.rect_filled(mark, 0.0, color);
        }
        focus_ring(ui, &response, rect.shrink(2.0));
        goal
    }
}

/// The groups that are in view.
fn seen(list: &[Group], layout: &Layout, visible: &Range<f32>) -> Range<usize> {
    let tiles = layout.tiles_in(visible);
    let of = |tile: usize| list.partition_point(|group| group.start <= tile).max(1) - 1;
    of(tiles.start)..of(tiles.end.max(tiles.start + 1) - 1) + 1
}

fn names(
    ui: &mut Ui,
    rect: Rect,
    groups: &[Group],
    layout: &Layout,
    visible: &Range<f32>,
) -> Option<f32> {
    let height = layout.height;
    let is_all = visible.end - visible.start >= height;
    let list = merged(groups, (rect.height() / ROW) as usize);
    if list.is_empty() || is_all && list.len() < 2 {
        return None;
    }
    let row = (rect.height() / list.len() as f32).min(ROW + 3.0);
    // Where each group begins in the content, and the end of the last one.
    let starts = list.iter().map(|group| layout.place(group.start));
    let starts = starts.chain([height]);
    let starts = Vec::from_iter(starts);
    let place = |y: f32| {
        let k = starts
            .partition_point(|&start| start <= y)
            .clamp(1, list.len())
            - 1;
        let share = (y - starts[k]) / (starts[k + 1] - starts[k]).max(1.0);
        rect.top() + (k as f32 + share.clamp(0.0, 1.0)) * row
    };
    let whole = Rect::from_min_max(
        rect.min,
        pos2(rect.right(), rect.top() + row * list.len() as f32),
    );
    let id = Id::unique("index").with(ui.scope_id());
    let response = ui.interact(whole, id, Sense::click_and_drag());
    let mut view =
        Rect::from_x_y_ranges(whole.x_range(), place(visible.start)..=place(visible.end));
    // Long lists would leave too little of the handle to see.
    const LEAST: f32 = 12.0;
    if view.height() < LEAST {
        let top = view.top().min(whole.bottom() - LEAST);
        view = Rect::from_min_size(pos2(view.left(), top), egui::vec2(view.width(), LEAST));
    }
    let painter = ui.painter().with_clip_rect(rect.expand(2.0));
    // The groups in view are on a light ground, and the dark line is where a scroll bar has its handle.
    let seen = seen(&list, layout, visible);
    let ground = |k: usize| whole.top() + k as f32 * row;
    let ground = Rect::from_x_y_ranges(whole.x_range(), ground(seen.start)..=ground(seen.end));
    painter.rect_filled(ground, 0.0, LABEL);
    painter.rect_filled(view.with_max_x(view.left() + 3.0), 0.0, INK);
    for (k, group) in list.iter().enumerate() {
        let y = whole.top() + (k as f32 + 0.5) * row;
        let is_visible = seen.contains(&k);
        let (font, color) = if is_visible {
            (bold(13.5), INK)
        } else {
            (sans(13.5), INK)
        };
        let count = beaker::watch::grouped(group.len as u64);
        let count = painter.layout_no_wrap(count, sans(13.0), PENCIL);
        let room = whole.width() - 30.0 - count.size().x;
        let text = elided(&painter, &group.short, font, color, room);
        let half = text.size().y / 2.0;
        painter.galley(pos2(whole.left() + 12.0, y - half), text, color);
        let x = whole.right() - 14.0 - count.size().x;
        painter.galley(pos2(x, y - count.size().y / 2.0), count, PENCIL);
    }
    focus_ring(ui, &response, whole.shrink(2.0));
    let here = seen.start;
    response.widget_info(|| {
        let title = format!("Index, at {}", list[here].title);
        WidgetInfo::labeled(Role::ScrollBar, true, &title)
    });

    let step = steps(ui, &response, [Key::ArrowUp], [Key::ArrowDown]);
    if step != 0.0 {
        let next = (here as f32 + step).clamp(0.0, list.len() as f32 - 1.0);
        return Some(layout.row_top(list[next as usize].start));
    }
    let pointer = response
        .interact_pointer_pos()
        .filter(|_| response.is_pointer_button_down_on())?;
    let at = ((pointer.y - whole.top()) / row).clamp(0.0, list.len() as f32 - 0.001);
    let (k, share) = (at as usize, at.fract());
    if response.dragged() {
        // The middle of what is in view follows the pointer.
        let y = starts[k] + share * (starts[k + 1] - starts[k]);
        return Some(y - (visible.end - visible.start) / 2.0);
    }
    Some(layout.row_top(list[k].start))
}
