//! A knob: a circle with an arc that shows its value. It is turned by dragging to the right or up, anywhere on the
//! screen, so that the finger does not hide what changes.

use egui::{
    pos2, vec2, Align2, Color32, CursorIcon, Key, Pos2, Rect, Role, Sense, Shape, Stroke, Ui, Vec2,
    WidgetInfo,
};

use super::{focus_ring, steps};
use crate::style::{blue, bold, field, ink, pencil, rail, sans, BODY, SMALL};

/// How far to drag for the whole range.
const TRAVEL: f32 = 230.0;
/// The arc is open at the bottom. Angles are clockwise from the right.
const FROM: f32 = 135.0;
const ACROSS: f32 = 270.0;
/// The arc of a knob that goes round begins at the bottom, so that zero is at the top.
const BOTTOM: f32 = 90.0;
pub const SIZE: Vec2 = vec2(76.0, 74.0);

pub enum Turned {
    /// It is being turned.
    To(f32),
    /// The finger has let go, or a key was pressed.
    Done(f32),
    /// Back to what it was in the beginning.
    Reset,
}

/// `range` is the least and the greatest value, and the step for keys. A knob that `goes_round` comes from one to the other.
/// Somebody has set the value if it `is_own`.
#[allow(clippy::too_many_arguments)]
pub fn knob(
    ui: &mut Ui,
    width: f32,
    name: &str,
    text: &str,
    value: f32,
    [least, most, step]: [f32; 3],
    goes_round: bool,
    is_own: bool,
) -> Option<Turned> {
    let within = |value: f32| match goes_round {
        true => (value - least).rem_euclid(most - least) + least,
        false => value.clamp(least, most),
    };
    let (rect, response) = ui.allocate_exact_size(vec2(width, SIZE.y), Sense::click_and_drag());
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
        // A finger that lets go has no latest position.
        ui.input(|input| input.pointer.interact_pos()),
    ) {
        let moved = at - origin;
        let to = from + (moved.x - moved.y) / TRAVEL * (most - least);
        let to = within(to);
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
        turned = Some(Turned::Done(within(value + count * step)));
    }

    let center = pos2(rect.center().x, rect.top() + 27.0);
    let share = ((value - least) / (most - least).max(1e-3)).clamp(0.0, 1.0);
    let color = if is_own { blue() } else { ink() };
    let painter = ui.painter();
    painter.circle_filled(center, 26.0, field());
    let angle = |share: f32| match goes_round {
        true => (BOTTOM + 360.0 * share).to_radians(),
        false => (FROM + ACROSS * share).to_radians(),
    };
    let arc = |from: f32, to: f32, color: Color32| {
        let count = ((to - from) * 40.0).ceil() as usize;
        let share = |k: usize| from + (to - from) * k as f32 / count as f32;
        let point = |k: usize| center + Vec2::angled(angle(share(k))) * 24.5;
        let points = (0..=count).filter(|_| count > 0).map(point).collect();
        painter.add(Shape::line(points, Stroke::new(3.0_f32, color)));
    };
    arc(0.0, 1.0, rail());
    // From zero, if the knob can go to both sides.
    let zero = ((0.0 - least) / (most - least)).clamp(0.0, 1.0);
    arc(zero.min(share), zero.max(share), color);
    let hand = Vec2::angled(angle(share)) * 24.5;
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
