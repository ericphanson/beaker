//! A knob: a circle with an arc that shows its value. It is turned by dragging to the right or up, anywhere on the
//! screen, so that the finger does not hide what changes.

use egui::{
    pos2, vec2, Align2, CursorIcon, Key, Painter, Pos2, Rect, Role, Sense, Shape, Stroke, Ui, Vec2,
    WidgetInfo,
};

use super::{focus_ring, steps};
use crate::style::{blue, bold, field, ink, pencil, rail, sans, BODY, SMALL};

/// How far to drag for the whole range.
const TRAVEL: f32 = 230.0;
/// The arc is open at the bottom. Angles are clockwise from the right.
const FROM: f32 = 135.0;
const ACROSS: f32 = 270.0;
pub const SIZE: Vec2 = vec2(76.0, 74.0);

pub enum Turned {
    /// It is being turned.
    To(f32),
    /// The finger has let go, or a key was pressed.
    Done(f32),
    /// Back to what it was in the beginning.
    Reset,
}

/// `range` is the least and the greatest value, and the step for keys. Somebody has set the value if it `is_own`.
pub fn knob(
    ui: &mut Ui,
    name: &str,
    text: &str,
    value: f32,
    [least, most, step]: [f32; 3],
    is_own: bool,
) -> Option<Turned> {
    let (rect, response) = ui.allocate_exact_size(SIZE, Sense::click_and_drag());
    let id = response.id;
    let mut turned = None;
    let start = |ui: &Ui| ui.data(|data| data.get_temp::<(f32, Pos2)>(id));
    if response.drag_started() {
        let at = ui.input(|input| input.pointer.press_origin());
        let at = at.unwrap_or(rect.center());
        ui.data_mut(|data| data.insert_temp(id, (value, at)));
    }
    if let (true, Some((from, origin)), Some(at)) = (
        response.dragged() || response.drag_stopped(),
        start(ui),
        ui.input(|input| input.pointer.latest_pos()),
    ) {
        let moved = at - origin;
        let to = from + (moved.x - moved.y) / TRAVEL * (most - least);
        let to = to.clamp(least, most);
        turned = Some(if response.drag_stopped() {
            Turned::Done(to)
        } else {
            Turned::To(to)
        });
    }
    if response.double_clicked() && is_own {
        turned = Some(Turned::Reset);
    }
    let count = steps(
        ui,
        &response,
        [Key::ArrowLeft, Key::ArrowDown],
        [Key::ArrowRight, Key::ArrowUp],
    );
    if count != 0.0 {
        turned = Some(Turned::Done((value + count * step).clamp(least, most)));
    }

    let center = pos2(rect.center().x, rect.top() + 27.0);
    let share = ((value - least) / (most - least)).clamp(0.0, 1.0);
    let color = if is_own { blue() } else { ink() };
    let painter = ui.painter();
    painter.circle_filled(center, 26.0, field());
    arc(painter, center, 0.0, 1.0, Stroke::new(3.0_f32, rail()));
    // From zero, if the knob can go to both sides.
    let zero = ((0.0 - least) / (most - least)).clamp(0.0, 1.0);
    arc(
        painter,
        center,
        zero.min(share),
        zero.max(share),
        Stroke::new(3.0_f32, color),
    );
    let hand = Vec2::angled((FROM + ACROSS * share).to_radians()) * 24.5;
    painter.circle_filled(center + hand, 4.5, color);
    let middle = Align2::CENTER_CENTER;
    painter.text(center, middle, text, bold(SMALL), color);
    let below = pos2(center.x, rect.bottom() - 9.0);
    let quiet = if response.dragged() { ink() } else { pencil() };
    painter.text(below, middle, name, sans(BODY - 1.0), quiet);
    focus_ring(
        ui,
        &response,
        Rect::from_center_size(center, Vec2::splat(58.0)),
    );
    response.widget_info(|| WidgetInfo::labeled(Role::Slider, true, format!("{name}: {text}")));
    response
        .on_hover_cursor(CursorIcon::Grab)
        .on_hover_text_at_pointer("Drag to turn it, double-click to put it back");
    turned
}

fn arc(painter: &Painter, center: Pos2, from: f32, to: f32, stroke: Stroke) {
    let count = ((to - from) * 40.0).ceil() as usize;
    if count == 0 {
        return;
    }
    let point = |k: usize| {
        let share = from + (to - from) * k as f32 / count as f32;
        center + Vec2::angled((FROM + ACROSS * share).to_radians()) * 24.5
    };
    painter.add(Shape::line((0..=count).map(point).collect(), stroke));
}
