//! Bars with a limit that can be dragged.

use egui::{pos2, vec2, Align2, Color32, CursorIcon, Key, Rect, Sense, Ui, WidgetInfo};

use super::{focus_ring, steps};
use crate::style::{blue, ink, medium, paper, pencil, rail, sans, BODY, CORNER, SMALL};

const BARS: f32 = 70.0;
const HANDLE: f32 = 36.0;

/// Bars for `counts` over the range from 0 to 100. `limit` is the highest value that is let through, or `None` for
/// all. `words` stand below, each at its value. The handle hangs below them, so that a thumb does not cover the bars,
/// and says what is let through: `text`. Returns whether the limit changed.
pub fn histogram(
    ui: &mut Ui,
    name: &str,
    counts: &[usize],
    limit: &mut Option<f32>,
    words: &[(f32, &str)],
    text: &str,
) -> bool {
    let size = vec2(ui.available_width(), BARS + 24.0 + HANDLE);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click_and_drag());
    let bars = rect.with_max_y(rect.top() + BARS);
    let before = *limit;
    let value = limit.unwrap_or(100.0) / 100.0;
    if let Some((value, _)) = super::slide(ui, &response, value, bars.x_range()) {
        *limit = Some((100.0 * value).round())
            .filter(|&value| value < 98.0)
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
        *limit = Some(value.clamp(1.0, 100.0)).filter(|&value| value < 98.0);
    }
    let painter = ui.painter();
    let most = counts.iter().copied().max().unwrap_or(0).max(1) as f32;
    let wide = bars.width() / counts.len() as f32;
    let x = |value: f32| bars.left() + bars.width() * value / 100.0;
    for (k, &count) in counts.iter().enumerate() {
        // The square root keeps small counts visible next to large ones.
        let share = (count as f32 / most).sqrt();
        let height = ((BARS - 6.0) * share).max(if count > 0 { 2.0 } else { 0.0 });
        let left = bars.left() + k as f32 * wide;
        let bar = Rect::from_min_max(
            pos2(left, bars.bottom() - height),
            pos2(left + wide - 1.5, bars.bottom()),
        );
        let middle = (k as f32 + 0.5) * 100.0 / counts.len() as f32;
        let is_in = limit.is_none_or(|limit| middle <= limit);
        painter.rect_filled(bar, 0.0, if is_in { ink() } else { rail() });
    }
    super::line(painter, bars.left(), bars.right(), bars.bottom(), ink());
    for &(value, word) in words {
        let align = match value {
            ..5.0 => Align2::LEFT_TOP,
            95.0.. => Align2::RIGHT_TOP,
            _ => Align2::CENTER_TOP,
        };
        let at = pos2(x(value), bars.bottom() + 3.0);
        painter.text(at, align, word, sans(SMALL), pencil());
    }
    // Without a limit, the handle waits at the right edge.
    let at = x(limit.unwrap_or(100.0));
    // Blue is only for what the owner has chosen.
    let color = if limit.is_some() { blue() } else { ink() };
    let on_it = if limit.is_some() {
        Color32::WHITE
    } else {
        paper()
    };
    let text = painter.layout_no_wrap(text.into(), medium(BODY), on_it);
    let width = (text.size().x + 28.0).max(64.0);
    let left = (at - width / 2.0).clamp(rect.left(), rect.right() - width);
    let min = pos2(left, rect.bottom() - HANDLE);
    let handle = Rect::from_min_size(min, vec2(width, HANDLE));
    let line = Rect::from_min_max(pos2(at - 1.5, rect.top()), pos2(at + 1.5, handle.top()));
    painter.rect_filled(line, 0.0, color);
    painter.rect_filled(handle, CORNER, color);
    painter.galley(handle.center() - text.size() / 2.0, text, on_it);
    focus_ring(ui, &response, rect.expand(3.0));
    response.widget_info(|| WidgetInfo::slider(true, f64::from(limit.unwrap_or(100.0)), name));
    response.on_hover_and_drag_cursor(CursorIcon::ResizeHorizontal);
    *limit != before
}
