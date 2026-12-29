//! The index at the right edge, which is also the scroll bar: the groups in a list. On a computer their names are spread
//! over the height, and a click or a drag scrolls there. On a phone there is a handle while the list scrolls, and the name
//! of the group stands beside the finger that drags it.

use std::ops::Range;

use egui::{pos2, vec2, Id, Key, Rect, Role, Sense, Ui, WidgetInfo};

use super::grid::Layout;
use super::{elided, focus_ring, steps};
use crate::collection::{merged, Group};
use crate::style::{bold, ground, hair, ink, paper, pencil, sans, serif, CORNER, SMALL, TITLE};

const ROW: f32 = 25.0;
/// The handle on a phone, how much larger the area is that takes the touch, and how long it stays, in seconds.
const HANDLE: egui::Vec2 = vec2(5.0, 52.0);
const TOUCH: egui::Vec2 = vec2(44.0, 76.0);
const STAYS: f64 = 1.2;

#[derive(Debug, Default)]
pub struct Index {
    /// Until when the handle is there.
    until: f64,
    /// Where the list was in the last frame.
    before: f32,
    /// How far from its middle the finger has touched the handle, and the group whose name it shows.
    grip: Option<(f32, usize)>,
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
            self.handle(ui, rect, groups, layout, visible)
        } else {
            names(ui, rect, groups, layout, visible)
        }
    }

    fn handle(
        &mut self,
        ui: &mut Ui,
        rect: Rect,
        groups: &[Group],
        layout: &Layout,
        visible: &Range<f32>,
    ) -> Option<f32> {
        let time = ui.input(|input| input.time);
        let before = std::mem::replace(&mut self.before, visible.start);
        if (visible.start - before).abs() > 1.0 && before != 0.0 {
            self.until = time + STAYS;
        }
        let most = layout.height - rect.height();
        let id = Id::unique("index").with(ui.scope_id());
        if (time > self.until && self.grip.is_none()) || most <= 0.0 || groups.is_empty() {
            return None;
        }
        let (top, way) = (
            rect.top() + HANDLE.y / 2.0 + 6.0,
            rect.height() - HANDLE.y - 12.0,
        );
        let at = |start: f32| top + way * (start / most).clamp(0.0, 1.0);
        let middle = pos2(rect.right() - HANDLE.x / 2.0 - 3.0, at(visible.start));
        let place = Rect::from_center_size(pos2(rect.right() - TOUCH.x / 2.0, middle.y), TOUCH);
        let response = ui.interact(place, id, Sense::drag());
        let of = |y: f32| {
            let tile = layout.tiles_in(&(y..y + 1.0)).start;
            groups.partition_point(|group| group.start <= tile).max(1) - 1
        };
        let title = format!("Index, at {}", groups[of(visible.start)].title);
        response.widget_info(|| WidgetInfo::labeled(Role::ScrollBar, true, &title));
        let pointer = response
            .interact_pointer_pos()
            .filter(|_| response.is_pointer_button_down_on() || response.dragged());
        let mut goal = None;
        if let Some(pointer) = pointer {
            let grip = self.grip.map_or(pointer.y - middle.y, |(grip, _)| grip);
            let start = ((pointer.y - grip - top) / way).clamp(0.0, 1.0) * most;
            let group = of(start);
            if self.grip.is_some_and(|(_, last)| last != group) {
                crate::buzz(4);
            }
            self.grip = Some((grip, group));
            self.until = time + STAYS;
            goal = Some(start.max(0.1));
        } else {
            self.grip = None;
        }
        let left = std::time::Duration::from_secs_f64((self.until - time).max(0.05));
        ui.ctx().request_repaint_after(left);
        // It fades at the end.
        let opacity = ((self.until - time) / 0.2).clamp(0.0, 1.0) as f32;
        if self.until - time < 0.25 && self.grip.is_none() {
            ui.ctx().request_repaint();
        }
        let painter = ui.painter();
        let size = if self.grip.is_some() {
            HANDLE + vec2(3.0, 0.0)
        } else {
            HANDLE
        };
        let handle = Rect::from_center_size(middle, size);
        painter.rect_filled(
            handle.expand(1.5),
            4.0,
            ground().gamma_multiply(0.8 * opacity),
        );
        painter.rect_filled(handle, 4.0, ink().gamma_multiply(opacity));
        if let Some((_, group)) = self.grip {
            let room = rect.width() - 120.0;
            let text = elided(painter, &groups[group].title, serif(TITLE), paper(), room);
            let size = text.size() + vec2(28.0, 18.0);
            let y = middle
                .y
                .clamp(rect.top() + size.y / 2.0, rect.bottom() - size.y / 2.0);
            let min = pos2(rect.right() - 60.0 - size.x, y - size.y / 2.0);
            let label = Rect::from_min_size(min, size);
            painter.rect_filled(label, CORNER, ink());
            painter.galley(label.min + vec2(14.0, 9.0), text, paper());
        }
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
    // The line is where a scroll bar has its handle.
    painter.rect_filled(whole.with_max_x(whole.left() + 1.0), 0.0, hair());
    let seen = seen(&list, layout, visible);
    // Several days of a month: then the month alone would not say where one is.
    let has_days = list.windows(2).any(|two| two[0].short == two[1].short);
    painter.rect_filled(view.with_max_x(view.left() + 3.0), 0.0, ink());
    for (k, group) in list.iter().enumerate() {
        let y = whole.top() + (k as f32 + 0.5) * row;
        let is_visible = seen.contains(&k);
        let (font, color) = if is_visible {
            (bold(SMALL), ink())
        } else {
            (sans(SMALL), pencil())
        };
        let count = beaker::watch::grouped(group.len as u64);
        let count = painter.layout_no_wrap(count, sans(SMALL), pencil());
        let room = whole.width() - 30.0 - count.size().x;
        let day = group.title.split(',').next().filter(|_| has_days);
        let text = elided(&painter, day.unwrap_or(&group.short), font, color, room);
        let half = text.size().y / 2.0;
        painter.galley(pos2(whole.left() + 12.0, y - half), text, color);
        let x = whole.right() - 14.0 - count.size().x;
        painter.galley(pos2(x, y - count.size().y / 2.0), count, pencil());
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
