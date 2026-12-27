//! Bars with a limit that can be dragged.

use egui::{pos2, vec2, Align2, CursorIcon, Key, Rect, Sense, Ui, WidgetInfo};

use super::{focus_ring, steps};
use crate::style::{sans, BLUE, INK, PENCIL, RAIL};

/// Bars for `counts` over the range from 0 to 100. `limit` is the highest value that is let through, or `None` for
/// all. `words` stand below, each at its value. Returns whether the limit changed.
pub fn histogram(
    ui: &mut Ui,
    name: &str,
    counts: &[usize],
    limit: &mut Option<f32>,
    words: &[(f32, &str)],
) -> bool {
    let size = vec2(ui.available_width(), 74.0);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click_and_drag());
    let bars = Rect::from_min_max(
        rect.min + vec2(0.0, 6.0),
        pos2(rect.right(), rect.top() + 50.0),
    );
    let before = *limit;
    if let Some(pointer) = response.interact_pointer_pos() {
        let value = 100.0 * (pointer.x - bars.left()) / bars.width();
        *limit = Some(value.round())
            .filter(|&value| value < 99.0)
            .map(|value| value.max(1.0));
    }
    let step = steps(
        ui,
        &response,
        [Key::ArrowLeft, Key::ArrowDown],
        [Key::ArrowRight, Key::ArrowUp],
    );
    if step != 0.0 {
        let value = limit.unwrap_or(100.0) + 2.0 * step;
        *limit = Some(value.clamp(1.0, 100.0)).filter(|&value| value < 99.0);
    }
    let painter = ui.painter();
    let most = counts.iter().copied().max().unwrap_or(0).max(1) as f32;
    let wide = bars.width() / counts.len() as f32;
    let x = |value: f32| bars.left() + bars.width() * value / 100.0;
    for (k, &count) in counts.iter().enumerate() {
        // The square root keeps small counts visible next to large ones.
        let share = (count as f32 / most).sqrt();
        let height = if count > 0 {
            (44.0 * share).max(2.0)
        } else {
            0.0
        };
        let left = bars.left() + k as f32 * wide;
        let bar = Rect::from_min_max(
            pos2(left, bars.bottom() - height),
            pos2(left + wide - 1.5, bars.bottom()),
        );
        let middle = (k as f32 + 0.5) * 100.0 / counts.len() as f32;
        let is_in = limit.is_none_or(|limit| middle <= limit);
        painter.rect_filled(bar, 0.0, if is_in { INK } else { RAIL });
    }
    super::line(painter, bars.left(), bars.right(), bars.bottom(), INK);
    for &(value, word) in words {
        let align = if value < 5.0 {
            Align2::LEFT_TOP
        } else {
            Align2::CENTER_TOP
        };
        painter.text(
            pos2(x(value), bars.bottom() + 5.0),
            align,
            word,
            sans(13.5),
            PENCIL,
        );
    }
    // Without a limit, the handle waits at the right edge.
    let at = x(limit.unwrap_or(100.0));
    let line = Rect::from_min_max(pos2(at - 1.5, rect.top()), pos2(at + 1.5, bars.bottom()));
    painter.rect_filled(line, 0.0, BLUE);
    painter.rect_filled(
        Rect::from_center_size(pos2(at, rect.top() + 6.5), vec2(14.0, 13.0)),
        2.0,
        BLUE,
    );
    focus_ring(ui, &response, rect.expand(3.0));
    response.widget_info(|| WidgetInfo::slider(true, f64::from(limit.unwrap_or(100.0)), name));
    response.on_hover_and_drag_cursor(CursorIcon::ResizeHorizontal);
    *limit != before
}
