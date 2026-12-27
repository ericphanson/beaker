//! The index at the right edge, which is also the scroll bar: the groups in a list, spread over the height. The part
//! that is in view is light. A click or a drag scrolls there.

use std::ops::Range;

use egui::{pos2, Id, Key, Rect, Role, Sense, Ui, WidgetInfo};

use super::grid::Layout;
use super::{elided, focus_ring, steps};
use crate::collection::{merged, Group};
use crate::style::{bold, sans, INK, LABEL, PENCIL};

const ROW: f32 = 23.0;

/// Shows the index in all of `rect`, for the part of the content that is `visible`. Returns where to scroll to.
pub fn index(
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
    let tiles = layout.tiles_in(visible);
    let of = |tile: usize| list.partition_point(|group| group.start <= tile).max(1) - 1;
    let seen = of(tiles.start)..of(tiles.end.max(tiles.start + 1) - 1) + 1;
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
        WidgetInfo::labeled(Role::ScrollBar, true, title)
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
