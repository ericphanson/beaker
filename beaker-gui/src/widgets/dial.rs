//! A dial for directions: a rose of how many birds look where, and a sector that is chosen by dragging around it.

use egui::{vec2, Key, Pos2, Role, Sense, Shape, Stroke, Ui, Vec2, WidgetInfo};

use super::{focus_ring, steps};
use crate::collection::direction;
use crate::style::{BLUE, INK, RAIL};

/// `counts` are for steps of the circle, the first centered on 0 degrees, which is right, and so on clockwise. A click
/// chooses 45 degrees, or removes the choice if it is inside it. Returns whether the range changed.
pub fn dial(
    ui: &mut Ui,
    name: &str,
    counts: &[usize],
    range: &mut Option<[f32; 2]>,
    side: f32,
) -> bool {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(side), Sense::click_and_drag());
    let (center, radius) = (rect.center(), side / 2.0 - 2.0);
    let before = *range;
    let angle = |at: Pos2| (at - center).angle().to_degrees().rem_euclid(360.0).round();
    let around = |middle: f32| [middle - 22.5, middle + 22.5].map(|angle| angle.rem_euclid(360.0));
    let is_in = |range: [f32; 2], angle: f32| {
        (angle - range[0]).rem_euclid(360.0) <= (range[1] - range[0]).rem_euclid(360.0)
    };
    if let Some(pointer) = response.interact_pointer_pos() {
        let here = angle(pointer);
        if response.dragged() {
            let start = ui
                .input(|input| input.pointer.press_origin())
                .unwrap_or(pointer);
            let start = angle(start);
            // The shorter way around.
            let turned = (here - start + 180.0).rem_euclid(360.0) - 180.0;
            *range = Some(if turned >= 0.0 {
                [start, here]
            } else {
                [here, start]
            });
        } else if response.clicked() {
            *range = match *range {
                Some(range) if is_in(range, here) => None,
                _ => Some(around(here)),
            };
        }
    }
    let step = steps(
        ui,
        &response,
        [Key::ArrowLeft, Key::ArrowUp],
        [Key::ArrowRight, Key::ArrowDown],
    );
    if step != 0.0 {
        *range = Some(match *range {
            Some(range) => range.map(|angle| (angle + 15.0 * step).rem_euclid(360.0)),
            None => around(0.0),
        });
    }
    if response.has_focus()
        && ui.input_mut(|input| input.consume_key(egui::Modifiers::NONE, Key::Backspace))
    {
        *range = None;
    }

    let painter = ui.painter();
    let at = |angle: f32, radius: f32| center + Vec2::angled(angle.to_radians()) * radius;
    painter.circle(
        center,
        radius,
        egui::Color32::from_gray(0xdc),
        Stroke::new(1.5_f32, INK),
    );
    if let Some([from, to]) = *range {
        let width = (to - from).rem_euclid(360.0);
        let step = |k: i32| at(from + width * k as f32 / 12.0, radius);
        // Narrow pieces, because only convex shapes are filled correctly.
        for k in 0..12 {
            let piece = vec![center, step(k), step(k + 1)];
            painter.add(Shape::convex_polygon(
                piece,
                BLUE.gamma_multiply(0.22),
                Stroke::NONE,
            ));
        }
        for angle in [from, to] {
            painter.line_segment([center, at(angle, radius)], Stroke::new(1.5_f32, BLUE));
        }
    }
    for k in 0..24 {
        let inner = if k % 6 == 0 { 7.0 } else { 4.0 };
        let angle = 15.0 * k as f32;
        painter.line_segment(
            [at(angle, radius), at(angle, radius - inner)],
            Stroke::new(1.0_f32, INK),
        );
    }
    let most = counts.iter().copied().max().unwrap_or(0).max(1) as f32;
    let step = 360.0 / counts.len() as f32;
    for (k, &count) in counts.iter().enumerate().filter(|(_, count)| **count > 0) {
        let (middle, length) = (
            k as f32 * step,
            0.84 * radius * (count as f32 / most).sqrt(),
        );
        let color = match *range {
            Some(range) if !is_in(range, middle) => RAIL,
            _ => INK,
        };
        let half = 0.45 * step;
        let points = vec![center, at(middle - half, length), at(middle + half, length)];
        painter.add(Shape::convex_polygon(points, color, Stroke::NONE));
    }
    focus_ring(ui, &response, rect.expand2(vec2(2.0, 2.0)));
    response.widget_info(|| {
        let chosen = range.map(|[from, to]| from + (to - from).rem_euclid(360.0) / 2.0);
        let text = match chosen {
            Some(middle) => format!("{name}: {}", direction(middle)),
            None => format!("{name}: any direction"),
        };
        WidgetInfo::labeled(Role::Slider, true, text)
    });
    response.on_hover_text("Drag around the dial to choose a direction");
    *range != before
}
