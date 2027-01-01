//! How beaker moves a bird, drawn over it: its bones, a small tag with what is known about it, and the reasons for its
//! motions. The marks are white with a dark edge, like those of `parts` on photos.

use std::sync::Arc;

use beaker::collage::Point;
use beaker_animation::{Bone, Reason, Source};
use egui::text::LayoutJob;
use egui::{
    pos2, vec2, Color32, Galley, LayerId, Order, Painter, Pos2, Rect, Role, Sense, Shape, Stroke,
    TextFormat, Ui, Vec2, WidgetInfo,
};

use crate::style::{ink, medium, pencil, sans, serif, CORNER, NAME, SMALL};
use crate::widgets;

/// The edge of white marks.
const EDGE: Color32 = Color32::from_rgba_premultiplied(10, 14, 19, 153);
const DARK: Color32 = Color32::from_rgb(16, 24, 32);
/// Behind tags and reasons.
const PLATE: Color32 = Color32::from_rgba_premultiplied(11, 16, 21, 168);
const SHEET: Color32 = Color32::from_rgb(28, 35, 42);
const QUIET: Color32 = Color32::from_gray(0xb4);
/// The space between a bird and the list of reasons.
const BESIDE: f32 = 8.0;
/// Around the text of a tag, and of the reasons.
const WITHIN: Vec2 = vec2(7.0, 2.0);
const AROUND: f32 = 12.0;
/// The widest list of reasons.
const WIDEST: f32 = 330.0;

/// Draws the bones of a bird. Joints that the detector has found, or that somebody has put there, are filled, and those that
/// were only guessed from the outline are open. `size` is the length of the bird on the screen: lines are thin on small
/// birds.
pub fn draw(painter: &Painter, bones: &[Bone], size: f32, on_screen: impl Fn(Point) -> Pos2) {
    let width = (size / 110.0).clamp(1.0, 2.0);
    let ends = Vec::from_iter(
        bones
            .iter()
            .map(|bone| bone.ends.map(|end| on_screen(end.at))),
    );
    let joints = bones.iter().zip(&ends).flat_map(|(bone, at)| {
        let is_open = bone.ends.map(|end| end.from == Source::Outline);
        at.iter().copied().zip(is_open)
    });
    let joints = Vec::from_iter(joints);
    for (more, color) in [(1.3, EDGE), (0.0, Color32::WHITE)] {
        let more = more * width.sqrt();
        for ends in &ends {
            let stroke = Stroke::new(width + 2.0 * more, color);
            painter.add(Shape::line(ends.to_vec(), stroke));
        }
        for (at, _) in &joints {
            painter.circle_filled(*at, 1.7 * width + more, color);
        }
    }
    for (at, _) in joints.iter().filter(|(_, is_open)| *is_open) {
        painter.circle_filled(*at, width, DARK);
    }
}

/// What the tag of a bird can say, the longest text first: what it does, and another fact that decides how it moves, unless
/// that was left to chance.
pub fn texts(reasons: &[Reason]) -> Vec<String> {
    let mut known = reasons
        .iter()
        .filter(|reason| reason.from != Source::Chance);
    let Some(first) = known.next() else {
        return Vec::new();
    };
    let more = known
        .next()
        .map(|more| format!("{} · {}", first.known, more.known));
    let texts = [more, Some(first.known.clone())];
    texts.into_iter().flatten().collect()
}

/// Nothing is certain.
fn percent(sure: f32) -> String {
    format!("{:.0}%", (100.0 * sure).clamp(1.0, 99.0))
}

fn written(painter: &Painter, text: &str) -> Arc<Galley> {
    widgets::elided(
        painter,
        text,
        medium(SMALL - 1.0),
        Color32::WHITE,
        f32::INFINITY,
    )
}

/// The size of a tag.
pub fn size(painter: &Painter, text: &str) -> Vec2 {
    written(painter, text).size() + 2.0 * WITHIN
}

/// White on a dark plate with round ends.
pub fn tag(painter: &Painter, place: Rect, text: &str) {
    let text = written(painter, text);
    painter.rect_filled(place, place.height() / 2.0, PLATE);
    painter.galley(place.center() - text.size() / 2.0, text, Color32::WHITE);
}

/// How beaker knows it.
fn origin(reason: &Reason) -> String {
    let from = match reason.from {
        Source::Photo => "from the photo",
        Source::Outline => "from its outline",
        Source::Species => "from its species",
        Source::Stage => "from the background",
        Source::Person => "your choice",
        Source::Chance => "by chance",
    };
    let sure = |sure: f32| format!("{from}, {} sure", percent(sure));
    reason.sure.map_or(from.into(), sure)
}

/// The reasons below each other, `[text, quiet]` are their colors.
fn listed(job: &mut LayoutJob, reasons: &[Reason], [text, quiet]: [Color32; 2]) {
    let mut add = |text: &str, font, color| {
        let format = TextFormat::simple(font, color);
        job.append(text, 0.0, format);
    };
    for (k, reason) in reasons.iter().enumerate() {
        if k > 0 {
            add("\n\n", sans(6.0), text);
        }
        add(&reason.known, medium(SMALL), text);
        let origin = format!("  {}", origin(reason));
        add(&origin, sans(SMALL - 1.0), quiet);
        add("\n", sans(6.0), text);
        add(&reason.so, sans(SMALL), text);
    }
}

/// The reasons in the panel beside or below the picture.
pub fn list(ui: &mut Ui, reasons: &[Reason]) {
    let mut job = LayoutJob::default();
    listed(&mut job, reasons, [ink(), pencil()]);
    ui.add(egui::Label::new(job).wrap());
}

/// Lists beside a bird why it moves as it does. It can be larger than the picture, but it stays in `room`, and covers as little
/// of the bird as possible.
pub fn beside(ui: &Ui, bird: Rect, room: Rect, title: &str, reasons: &[Reason]) -> Rect {
    let text = |count: usize| {
        let title = format!("{title}\n");
        let mut job =
            LayoutJob::single_section(title, TextFormat::simple(serif(NAME), Color32::WHITE));
        job.append("\n", 0.0, TextFormat::simple(sans(6.0), Color32::WHITE));
        listed(&mut job, &reasons[..count], [Color32::WHITE, QUIET]);
        job.wrap.max_width = WIDEST.min(room.width() - 2.0 * AROUND);
        ui.painter().layout_job(job)
    };
    // If there is not enough room for all of them, the last ones are the least important.
    let counts = (0..=reasons.len()).rev();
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
