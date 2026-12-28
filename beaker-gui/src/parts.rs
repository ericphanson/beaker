//! What beaker found, drawn on a photo: the corners around a bird, the boxes of its head and beak, its eyes, and where
//! head and body point.

use beaker::detector::Bird;
use beaker::geometry::BBox;
use egui::{vec2, Color32, Painter, Pos2, Rect, Shape, Stroke, StrokeKind, Vec2};

/// What to draw.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Parts {
    pub body: bool,
    pub head: bool,
    pub looks: bool,
}

impl Parts {
    pub const ALL: Parts = Parts {
        body: true,
        head: true,
        looks: true,
    };
}

/// White on every photo, because of a dark edge on both sides.
const EDGE: Color32 = Color32::from_black_alpha(110);

fn line(painter: &Painter, points: Vec<Pos2>, width: f32) {
    let shape = |width: f32, color| Shape::line(points.clone(), Stroke::new(width, color));
    painter.extend([shape(width + 2.0, EDGE), shape(width, Color32::WHITE)]);
}

fn arrow(painter: &Painter, from: Pos2, along: Vec2, length: f32) {
    let to = from + along * length;
    let side = along.rot90();
    let tip = (0.16 * length).clamp(6.0, 12.0);
    line(painter, vec![from, to], 2.0);
    let wing = |side: Vec2| to - along * tip + side * 0.62 * tip;
    line(painter, vec![wing(side), to, wing(-side)], 2.0);
}

/// A unit vector for an angle that grows clockwise from the right.
pub fn along(degrees: f32) -> Vec2 {
    Vec2::angled(degrees.to_radians())
}

/// Draws the parts of a bird. `place` is where the whole photo is on the screen, and `scale` the points for each of its
/// pixels. Returns where each of `Parts` is best pointed at: the bird, its head, and the tip of the arrow.
pub fn draw(painter: &Painter, place: Rect, scale: f32, bird: &Bird, what: Parts) -> [Pos2; 3] {
    let at = |(x, y): (f32, f32)| place.min + vec2(x, y) * scale;
    let rect = |bbox: BBox| Rect::from_min_max(at((bbox.x1, bbox.y1)), at((bbox.x2, bbox.y2)));
    let body = rect(bird.body.bbox);
    let head = bird.head.map(|head| rect(head.bbox));
    if what.body {
        let long = (0.12 * body.size().min_elem()).clamp(5.0, 18.0);
        let corners = [
            (body.left_top(), vec2(1.0, 1.0)),
            (body.right_top(), vec2(-1.0, 1.0)),
            (body.right_bottom(), vec2(-1.0, -1.0)),
            (body.left_bottom(), vec2(1.0, -1.0)),
        ];
        for (corner, inward) in corners {
            let [x, y] = [
                corner + vec2(inward.x * long, 0.0),
                corner + vec2(0.0, inward.y * long),
            ];
            line(painter, vec![x, corner, y], 2.0);
        }
    }
    let stroke = |rect: Rect, width: f32| {
        for (width, color) in [(width + 2.0, EDGE), (width, Color32::WHITE)] {
            let stroke = Stroke::new(width, color);
            painter.rect_stroke(rect, 0.0, stroke, StrokeKind::Middle);
        }
    };
    if let Some(head) = head.filter(|_| what.head) {
        stroke(head, 1.5);
        if let Some(beak) = bird.beak {
            stroke(rect(beak.bbox), 1.0);
        }
        for eye in &bird.eyes {
            let eye = rect(eye.bbox);
            let radius = (0.62 * eye.size().max_elem()).max(3.0);
            for (width, color) in [(3.0, EDGE), (1.0, Color32::WHITE)] {
                painter.circle_stroke(eye.center(), radius, Stroke::new(width, color));
            }
        }
    }
    let mut tip = head.unwrap_or(body).center();
    let looks = bird.head.and_then(|head| head.angle_degrees);
    if let Some((head, angle)) = head.zip(looks) {
        let along = along(angle);
        let beak = bird.beak.map(|beak| rect(beak.bbox).center());
        let side = head.size().min_elem();
        let from = beak.unwrap_or(head.center()) + along * 0.25 * side;
        let long = (0.8 * side).clamp(20.0, 90.0);
        tip = from + along * long;
        if what.looks {
            arrow(painter, from, along, long);
        }
    }
    if let Some(angle) = bird.body.angle_degrees.filter(|_| what.looks) {
        let along = along(angle);
        let long = (0.42 * body.size().max_elem()).clamp(24.0, 180.0);
        arrow(painter, body.center() - along * long / 2.0, along, long);
    }
    [
        body.center_bottom(),
        head.map_or(body.right_top(), |head| head.right_center()),
        tip,
    ]
}
