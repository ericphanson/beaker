//! Why a bird in an animation moves as it does: a small tag with what is known about it, and the list of reasons.

use std::sync::Arc;

use beaker_animation::{sentences, Reason, Sentence};
use egui::text::LayoutJob;
use egui::{
    pos2, vec2, Color32, CursorIcon, Galley, LayerId, Order, Painter, Rect, RichText, Role, Sense,
    TextFormat, Ui, Vec2, WidgetInfo,
};

use crate::style::{self, ink, medium, pencil, sans, serif, CORNER, NAME, SMALL};

/// Behind tags and reasons.
pub const PLATE: Color32 = Color32::from_rgba_premultiplied(11, 16, 21, 168);
const SHEET: Color32 = Color32::from_rgb(28, 35, 42);
/// The space between a bird and the list of reasons.
const BESIDE: f32 = 8.0;
/// Around the text of a tag, and of the reasons.
const WITHIN: Vec2 = vec2(7.0, 2.0);
const AROUND: f32 = 12.0;
/// The widest list of reasons.
const WIDEST: f32 = 330.0;

fn written(painter: &Painter, text: &str) -> Arc<Galley> {
    painter.layout_no_wrap(text.into(), medium(SMALL - 1.0), Color32::WHITE)
}

/// The size of a tag.
pub fn size(painter: &Painter, text: &str) -> Vec2 {
    written(painter, text).size() + 2.0 * WITHIN
}

/// White on a dark plate with round ends, in the middle of a place that is about as large.
pub fn tag(painter: &Painter, place: Rect, text: &str, opacity: f32) {
    let text = written(painter, text);
    let round = text.size().y / text.rows.len() as f32 / 2.0 + WITHIN.y;
    let place = Rect::from_center_size(place.center(), text.size() + 2.0 * WITHIN);
    painter.rect_filled(place, round, PLATE.gamma_multiply(opacity));
    let color = Color32::WHITE.gamma_multiply(opacity);
    painter.galley_with_override_text_color(place.min + WITHIN, text, color);
}

/// The sentences below each other. Each begins with what one sees.
fn listed(job: &mut LayoutJob, sentences: &[Sentence], color: Color32) {
    let mut add = |text: &str, font| {
        job.append(text, 0.0, TextFormat::simple(font, color));
    };
    for (k, Sentence { bold, rest }) in sentences.iter().enumerate() {
        if k > 0 {
            add("\n\n", sans(6.0));
        }
        add(bold, style::bold(SMALL));
        add(rest, sans(SMALL));
    }
}

/// Why, in the panel beside or below the picture.
pub fn list(ui: &mut Ui, reasons: &[Reason]) {
    let mut job = LayoutJob::default();
    listed(&mut job, &sentences(reasons), ink());
    ui.add(egui::Label::new(job).wrap());
}

/// A quiet sentence in one line that leads to where a person can do something about it. Returns whether it was touched.
pub fn link(ui: &mut Ui, text: &str) -> bool {
    let quiet = RichText::new(text).font(sans(SMALL)).color(pencil());
    let label = egui::Label::new(quiet.underline()).truncate();
    let response = ui.add(label.sense(Sense::click()));
    response.widget_info(|| WidgetInfo::labeled(Role::Link, true, text));
    response.on_hover_cursor(CursorIcon::PointingHand).clicked()
}

/// Lists beside a bird why it moves as it does. It can be larger than the picture, but it stays in `room`, and covers as little
/// of the bird as possible.
pub fn beside(ui: &Ui, bird: Rect, room: Rect, title: &str, reasons: &[Reason]) -> Rect {
    let sentences = sentences(reasons);
    let text = |count: usize| {
        let title = format!("{title}\n");
        let mut job =
            LayoutJob::single_section(title, TextFormat::simple(serif(NAME), Color32::WHITE));
        job.append("\n", 0.0, TextFormat::simple(sans(6.0), Color32::WHITE));
        listed(&mut job, &sentences[..count], Color32::WHITE);
        job.wrap.max_width = WIDEST.min(room.width() - 2.0 * AROUND);
        ui.painter().layout_job(job)
    };
    // If there is not enough room for all of them, the last ones are the least important.
    let counts = (0..=sentences.len()).rev();
    let mut texts = counts.map(text);
    let fits = |text: &Arc<Galley>| text.size().y + 2.0 * AROUND <= room.height();
    let Some(text) = texts.find(fits) else {
        return Rect::NOTHING;
    };
    let size = text.size() + Vec2::splat(2.0 * AROUND);
    let (middle, half) = (bird.center(), size / 2.0);
    let places = [
        pos2(bird.right() + BESIDE + half.x, middle.y),
        pos2(bird.left() - BESIDE - half.x, middle.y),
        pos2(middle.x, bird.bottom() + BESIDE + half.y),
        pos2(middle.x, bird.top() - BESIDE - half.y),
    ];
    let places = places.map(|at| {
        let place = Rect::from_center_size(at, size);
        let [least, most] = [room.min, (room.max - size).max(room.min)];
        Rect::from_min_size(place.min.clamp(least, most), size)
    });
    let covered = |place: &Rect| {
        let both = place.intersect(bird);
        if both.is_positive() {
            both.area()
        } else {
            0.0
        }
    };
    let best = places
        .into_iter()
        .min_by(|a, b| covered(a).total_cmp(&covered(b)));
    let place = best.unwrap_or(Rect::NOTHING);
    let id = ui.scope_id().with("reasons");
    // It can be read, and not touched.
    let response = ui.interact(
        Rect::from_min_size(place.min, Vec2::ZERO),
        id,
        Sense::hover(),
    );
    response.widget_info(|| WidgetInfo::labeled(Role::Label, true, text.text()));
    let painter = ui.ctx().layer_painter(LayerId::new(Order::Tooltip, id));
    painter.rect_filled(place, CORNER, SHEET);
    painter.galley(place.min + Vec2::splat(AROUND), text, Color32::WHITE);
    place
}
