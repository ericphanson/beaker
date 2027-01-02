//! A few small pictures for buttons, drawn with lines so that they are sharp at every size.

use std::f32::consts::PI;

use egui::{pos2, vec2, Color32, Painter, Pos2, Rect, Shape, Stroke, StrokeKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Icon {
    Species,
    Photos,
    Series,
    Collages,
    Games,
    Find,
    More,
    Back,
    Scissors,
    Boxes,
    Why,
    Pause,
    Play,
    Undo,
}

impl Icon {
    /// The width and height of all icons.
    pub const SIDE: f32 = 22.0;

    /// Paints it in one color. The icon of the place that is open is filled.
    pub fn paint(self, painter: &Painter, center: Pos2, color: Color32, is_filled: bool) {
        let stroke = Stroke::new(1.7_f32, color);
        let pixels = painter.pixels_per_point();
        // Straight lines are sharp if they are in the middle of a pixel.
        let snap = |at: f32| ((at * pixels).floor() + 0.5) / pixels;
        let center = pos2(snap(center.x), snap(center.y));
        let at = |x: f32, y: f32| center + vec2(x, y);
        let frame = |rect: Rect, is_filled: bool| {
            if is_filled {
                painter.rect_filled(rect.expand(0.85), 1.5, color);
            } else {
                painter.rect_stroke(rect, 1.5, stroke, StrokeKind::Middle);
            }
        };
        let line = |points: &[Pos2]| {
            painter.add(Shape::line(points.to_vec(), stroke));
        };
        match self {
            Icon::Species => {
                for y in [-4.5, 4.5] {
                    let picture = Rect::from_center_size(at(-5.0, y), vec2(6.0, 6.0));
                    frame(picture, is_filled);
                    line(&[at(2.0, y - 1.7), at(9.5, y - 1.7)]);
                    line(&[at(2.0, y + 1.9), at(6.5, y + 1.9)]);
                }
            }
            Icon::Photos => {
                let rect = Rect::from_min_max(at(-9.0, -7.0), at(9.0, 7.0));
                frame(rect, is_filled);
                let ground = crate::style::ground();
                let inner = if is_filled { ground } else { color };
                painter.circle_filled(at(-4.2, -2.6), 1.8, inner);
                let hill = vec![
                    at(-6.5, 5.0),
                    at(-1.0, 0.5),
                    at(1.6, 2.8),
                    at(4.0, 0.0),
                    at(6.8, 5.0),
                ];
                painter.add(Shape::line(hill, Stroke::new(1.6_f32, inner)));
            }
            Icon::Series => {
                frame(Rect::from_min_max(at(-9.0, -3.0), at(5.0, 8.0)), is_filled);
                line(&[at(-5.8, -6.0), at(8.2, -6.0), at(8.2, 4.8)]);
            }
            Icon::Games => {
                let body = Rect::from_min_max(at(-10., -7.), at(10., 7.));
                let face = if is_filled {
                    painter.rect_filled(body, 5., color);
                    crate::style::ground()
                } else {
                    painter.rect_stroke(body, 5., stroke, StrokeKind::Middle);
                    color
                };
                let cross = Stroke::new(1.7, face);
                painter.line_segment([at(-7., 0.), at(-2., 0.)], cross);
                painter.line_segment([at(-4.5, -2.5), at(-4.5, 2.5)], cross);
                painter.circle_filled(at(3., 1.5), 1.35, face);
                painter.circle_filled(at(6., -1.5), 1.35, face);
            }
            Icon::Collages => {
                let dots = [
                    (-5.0, -4.0, 3.9),
                    (4.2, -5.2, 2.9),
                    (6.2, 3.0, 3.5),
                    (-1.6, 5.6, 3.0),
                ];
                for (x, y, radius) in dots {
                    if is_filled {
                        painter.circle_filled(at(x, y), radius + 0.85, color);
                    } else {
                        painter.circle_stroke(at(x, y), radius, stroke);
                    }
                }
            }
            // The corners around a bird, as `parts` draws them. Without the bird, they would mean the full screen.
            Icon::Boxes => {
                for (x, y) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                    line(&[
                        at(3.5 * x, 7.5 * y),
                        at(8.5 * x, 7.5 * y),
                        at(8.5 * x, 2.5 * y),
                    ]);
                }
                painter.circle_filled(at(0.0, 0.0), 2.6, color);
            }
            // A question mark in a circle.
            Icon::Why => {
                painter.circle_stroke(center, 8.6, stroke);
                let bow = (0..=12).map(|k| {
                    let (sin, cos) = (PI - 1.25 * PI * k as f32 / 12.0).sin_cos();
                    at(2.7 * cos, -2.2 - 2.7 * sin)
                });
                line(&Vec::from_iter(bow.chain([at(0.0, 1.0), at(0.0, 2.0)])));
                painter.circle_filled(at(0.0, 4.7), 1.15, color);
            }
            Icon::Pause => {
                for x in [-5.5, 1.5] {
                    let bar = Rect::from_min_size(at(x, -6.5), vec2(4.0, 13.0));
                    painter.rect_filled(bar, 1.0, color);
                }
            }
            Icon::Play => {
                let play = vec![at(-4.5, -7.0), at(7.0, 0.0), at(-4.5, 7.0)];
                painter.add(Shape::convex_polygon(play, color, Stroke::NONE));
            }
            // An arrow that goes back to the left.
            Icon::Undo => {
                line(&[at(-3.5, -7.5), at(-7.5, -3.5), at(-3.5, 0.5)]);
                let bow = (0..=12).map(|k| {
                    let (sin, cos) = (PI * k as f32 / 12.0).sin_cos();
                    at(2.5 + 5.0 * sin, 1.5 - 5.0 * cos)
                });
                let ends = [at(-7.0, -3.5)].into_iter().chain(bow);
                line(&Vec::from_iter(ends.chain([at(-3.5, 6.5)])));
            }
            Icon::Find => {
                painter.circle_stroke(at(-1.5, -1.5), 5.6, stroke);
                line(&[at(2.7, 2.7), at(7.4, 7.4)]);
            }
            Icon::More => {
                for x in [-6.5, 0.0, 6.5] {
                    painter.circle_filled(at(x, 0.0), 1.9, color);
                }
            }
            Icon::Scissors => {
                for x in [-5.0, 5.0] {
                    painter.circle_stroke(at(x, 6.0), 3.0, stroke);
                    line(&[at(0.75 * x, 3.6), at(-0.9 * x, -9.0)]);
                }
            }
            Icon::Back => {
                let points = vec![at(3.5, -7.5), at(-4.0, 0.0), at(3.5, 7.5)];
                painter.add(Shape::line(points, Stroke::new(2.2_f32, color)));
            }
        }
    }
}
