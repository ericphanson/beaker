//! A value on a line, with a handle that says what it is.

use egui::{pos2, vec2, CursorIcon, Key, Rect, Sense, Ui, WidgetInfo};

use super::{focus_ring, steps};
use crate::style::{blue, ink, medium, paper, pencil, rail, sans, BODY, CORNER};

/// A value from 0 to 1.
pub struct Slider<'a> {
    /// For screen readers.
    pub name: &'a str,
    pub value: f32,
    /// On the handle, which is blue if the owner has chosen the value.
    pub text: &'a str,
    pub is_own: bool,
    /// How far an arrow key goes.
    pub step: f32,
    /// What is at both ends of the line, while the handle is elsewhere.
    pub ends: [&'a str; 2],
}

impl Slider<'_> {
    /// Returns the new value while it is dragged, and whether the finger still holds it.
    pub fn show(self, ui: &mut Ui) -> Option<(f32, bool)> {
        let Self {
            name,
            value,
            text,
            is_own,
            step,
            ends,
        } = self;
        let height = if ui.ctx().input(|input| input.any_touches()) {
            44.0
        } else {
            super::touch_height(ui)
        };
        let size = vec2(ui.available_width(), height);
        let (rect, response) = ui.allocate_exact_size(size, Sense::click_and_drag());
        let color = if is_own { blue() } else { ink() };
        let on_it = if is_own {
            egui::Color32::WHITE
        } else {
            paper()
        };
        let galley = ui
            .painter()
            .layout_no_wrap(text.into(), medium(BODY), on_it);
        let wide = (galley.size().x + 24.0).max(66.0);
        let way = rect.shrink2(vec2(wide / 2.0, 0.0));
        let mut new = None;
        if let Some(pointer) = response.interact_pointer_pos() {
            let value = ((pointer.x - way.left()) / way.width()).clamp(0.0, 1.0);
            new = Some((value, !response.drag_stopped() && !response.clicked()));
        }
        let by = steps(
            ui,
            &response,
            [Key::ArrowLeft, Key::ArrowDown],
            [Key::ArrowRight, Key::ArrowUp],
        );
        if by != 0.0 {
            new = Some(((value + by * step).clamp(0.0, 1.0), false));
        }
        let shown = new.map_or(value, |(value, _)| value);
        let at = pos2(way.left() + shown * way.width(), rect.center().y);
        let line =
            |from: f32, to: f32| Rect::from_min_max(pos2(from, at.y - 2.0), pos2(to, at.y + 2.0));
        let handle = Rect::from_center_size(at, vec2(wide, height - 6.0));
        let painter = ui.painter();
        let ends = ends.map(|end| if end == text { "" } else { end });
        let [first, last] =
            ends.map(|end| painter.layout_no_wrap(end.into(), sans(BODY), pencil()));
        let mut from = rect.left();
        if first.size().x > 0.0 && from + first.size().x + 8.0 < handle.left() {
            let up = first.size().y / 2.0;
            from += first.size().x + 8.0;
            painter.galley(pos2(rect.left(), at.y - up), first, pencil());
        }
        let mut to = rect.right();
        if last.size().x > 0.0 && to - last.size().x - 8.0 > handle.right() {
            let corner = pos2(to - last.size().x, at.y - last.size().y / 2.0);
            to = corner.x - 8.0;
            painter.galley(corner, last, pencil());
        }
        painter.rect_filled(line(from, to.max(at.x)), 2.0, rail());
        painter.rect_filled(line(from.min(at.x), at.x), 2.0, color);
        painter.rect_filled(handle, CORNER, color);
        painter.galley(at - galley.size() / 2.0, galley, on_it);
        focus_ring(ui, &response, handle);
        response.widget_info(|| WidgetInfo::slider(true, f64::from(shown), name));
        response.on_hover_and_drag_cursor(CursorIcon::ResizeHorizontal);
        new
    }
}
