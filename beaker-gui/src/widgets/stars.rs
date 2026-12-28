//! Five stars to touch.

use egui::{vec2, Color32, Painter, Pos2, Role, Sense, Shape, Stroke, Ui, WidgetInfo};

use super::focus_ring;
use crate::style::{blue, ink, rail};

/// Shows a rating, in blue if it is the owner's. Returns the star that was touched, from 1 to 5.
pub fn stars(ui: &mut Ui, count: u8, is_own: bool, width: f32) -> Option<u8> {
    let mut touched = None;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        let size = vec2(width / 5.0, super::touch_height(ui).max(34.0));
        for k in 1..=5 {
            let (rect, response) = ui.allocate_exact_size(size, Sense::click());
            let color = match (k <= count, is_own) {
                (true, true) => blue(),
                (true, false) => ink(),
                (false, _) => rail(),
            };
            let radius = if response.hovered() { 16.0 } else { 14.5 };
            star(ui.painter(), rect.center(), radius, color, k <= count);
            focus_ring(ui, &response, rect.shrink(3.0));
            let name = beaker::count(k.into(), "star");
            response
                .widget_info(|| WidgetInfo::selected(Role::RadioButton, true, k == count, &name));
            if response.clicked() {
                touched = Some(k);
            }
        }
    });
    touched
}

pub fn star(painter: &Painter, center: Pos2, radius: f32, color: Color32, is_full: bool) {
    let point = |k: usize| {
        let angle = (36.0 * k as f32 - 90.0).to_radians();
        let far = if k.is_multiple_of(2) {
            radius
        } else {
            0.42 * radius
        };
        center + egui::Vec2::angled(angle) * far
    };
    let points = Vec::from_iter((0..10).map(point));
    if is_full {
        // Only convex shapes are filled correctly.
        for k in (0..10).step_by(2) {
            let ray = vec![center, points[(k + 9) % 10], points[k], points[k + 1]];
            painter.add(Shape::convex_polygon(ray, color, Stroke::new(0.5, color)));
        }
    } else {
        painter.add(Shape::closed_line(points, Stroke::new(1.5, color)));
    }
}
