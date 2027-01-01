//! How beaker moves a bird, drawn over it: its bones, a small tag with what is known about it, and the reasons for its
//! motions. The marks are white with a dark edge, like those of `parts` on photos.

use beaker::collage::Point;
use beaker_animation::{Bone, Reason, Source};
use egui::text::LayoutJob;
use egui::{
    pos2, vec2, Color32, LayerId, Order, Painter, Pos2, Rect, Role, Sense, Shape, Stroke,
    TextFormat, Ui, Vec2, WidgetInfo,
};

use crate::style::{medium, sans, serif, NAME, SMALL};
use crate::widgets;

/// The edge of white marks.
const EDGE: Color32 = Color32::from_rgba_premultiplied(10, 14, 19, 153);
const DARK: Color32 = Color32::from_rgb(16, 24, 32);
const INK: Color32 = Color32::from_gray(0x12);
const QUIET: Color32 = Color32::from_gray(0x5c);
/// The space between a bird and its tag, or the list of reasons.
const BESIDE: f32 = 4.0;
/// Around the text of a tag, and of the reasons.
const WITHIN: Vec2 = vec2(6.0, 2.0);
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

/// A bird that gets a tag, if there is room.
pub struct Tagged {
    pub bird: u32,
    /// The box around the bird as it is in its photo, so that the tag doesn't follow its wings.
    pub bounds: Rect,
    /// What is known about it, the most important fact first.
    pub facts: Vec<String>,
}

/// The facts that decide how a bird moves, in few words, without those that were left to chance.
pub fn facts(reasons: &[Reason]) -> Vec<String> {
    let known = reasons
        .iter()
        .filter(|reason| reason.from != Source::Chance);
    known.map(|reason| reason.known.clone()).take(2).collect()
}

/// A tag in its place.
#[derive(Debug, Clone, PartialEq)]
pub struct Tag {
    pub bird: u32,
    pub text: String,
    pub place: Rect,
}

/// Finds places for tags beside their birds, in `room`. They cover neither the `taken` places, such as heads, nor each other,
/// and `is_free` tells whether another bird is at a point. A bird without room gets none.
pub fn tags(
    painter: &Painter,
    birds: &[Tagged],
    room: Rect,
    taken: &[Rect],
    is_free: impl Fn(u32, Pos2) -> bool,
) -> Vec<Tag> {
    let mut tags: Vec<Tag> = Vec::new();
    for Tagged {
        bird,
        bounds,
        facts,
    } in birds
    {
        // As much as the bird is wide, but at least the first fact.
        let texts = (1..=facts.len())
            .rev()
            .map(|count| (facts[..count].join(" · "), count));
        let found = texts.into_iter().find_map(|(text, count)| {
            let size = written(painter, &text).size() + 2.0 * WITHIN;
            if count > 1 && size.x > 1.1 * bounds.width() {
                return None;
            }
            let aside = 0.5 * (bounds.width() - size.x).max(0.0);
            let heights = [
                bounds.bottom() + BESIDE + size.y / 2.0,
                bounds.top() - BESIDE - size.y / 2.0,
                bounds.bottom() - size.y / 2.0,
            ];
            let mut places = heights.into_iter().flat_map(|y| {
                [0.0, -0.5, 0.5, -1.0, 1.0].map(|part| {
                    let at = pos2(bounds.center().x + part * aside, y);
                    // At the edge of the picture, it is moved a little.
                    let least = room.left() + size.x / 2.0;
                    let most = (room.right() - size.x / 2.0).max(least);
                    Rect::from_center_size(pos2(at.x.clamp(least, most), y), size)
                })
            });
            places
                .find(|place| {
                    let near = place.expand(2.0);
                    let mut covered = taken.iter().chain(tags.iter().map(|tag| &tag.place));
                    let corners = [0.02, 0.5, 0.98]
                        .map(|x| [0.0, 1.0].map(|y| place.lerp_inside(vec2(x, y))));
                    room.contains_rect(*place)
                        && !covered.any(|other| other.intersects(near))
                        && corners.as_flattened().iter().all(|at| is_free(*bird, *at))
                })
                .map(|place| Tag {
                    bird: *bird,
                    text,
                    place,
                })
        });
        tags.extend(found);
    }
    tags
}

fn written(painter: &Painter, text: &str) -> std::sync::Arc<egui::Galley> {
    widgets::elided(painter, text, medium(SMALL - 1.0), INK, f32::INFINITY)
}

impl Tag {
    /// White with square corners, like a label on a photo, so nobody takes it for a button.
    pub fn draw(&self, painter: &Painter) {
        let text = written(painter, &self.text);
        painter.rect_filled(self.place.expand(1.0), 0.0, EDGE);
        painter.rect_filled(self.place, 0.0, Color32::WHITE);
        painter.galley(self.place.center() - text.size() / 2.0, text, INK);
    }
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
    // Nothing is certain.
    let sure = |sure: f32| format!("{from}, {:.0}% sure", (100.0 * sure).clamp(1.0, 99.0));
    reason.sure.map_or(from.into(), sure)
}

/// Lists beside a bird why it moves as it does. It can be larger than the picture, but it stays in `room`, and covers as little
/// of the bird as possible.
pub fn reasons(ui: &Ui, bird: Rect, room: Rect, title: &str, reasons: &[Reason]) -> Rect {
    let text = |count: usize| {
        let mut job = LayoutJob::default();
        let mut add = |text: &str, space: f32, font, color| {
            let format = TextFormat {
                font_id: font,
                color,
                ..TextFormat::default()
            };
            job.append(text, space, format);
        };
        add(title, 0.0, serif(NAME), INK);
        for reason in &reasons[..count] {
            add("\n", 0.0, sans(6.0), INK);
            add("\n", 0.0, sans(6.0), INK);
            add(&reason.known, 0.0, medium(SMALL), INK);
            add(
                &format!("  {}", origin(reason)),
                0.0,
                sans(SMALL - 1.0),
                QUIET,
            );
            add("\n", 0.0, sans(6.0), INK);
            add(&reason.so, 0.0, sans(SMALL), INK);
        }
        job.wrap.max_width = WIDEST.min(room.width() - 2.0 * AROUND);
        ui.painter().layout_job(job)
    };
    // If there is not enough room for all of them, the last ones are the least important.
    let counts = (0..=reasons.len()).rev();
    let mut texts = counts.map(text);
    let fits = |text: &std::sync::Arc<egui::Galley>| text.size().y + 2.0 * AROUND <= room.height();
    let Some(text) = texts.find(fits) else {
        return Rect::NOTHING;
    };
    let size = text.size() + Vec2::splat(2.0 * AROUND);
    let gap = 2.0 * BESIDE;
    let (middle, half) = (bird.center(), size / 2.0);
    let places = [
        pos2(bird.right() + gap + half.x, middle.y),
        pos2(bird.left() - gap - half.x, middle.y),
        pos2(middle.x, bird.bottom() + gap + half.y),
        pos2(middle.x, bird.top() - gap - half.y),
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
    painter.rect_filled(place.expand(1.0), 0.0, EDGE);
    painter.rect_filled(place, 0.0, Color32::WHITE);
    painter.galley(place.min + Vec2::splat(AROUND), text, INK);
    place
}
