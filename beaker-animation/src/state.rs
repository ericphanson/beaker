//! How the [`State`] of a bird becomes a place on the canvas. Only the [`Camera`] knows how many pixels a length has.

use beaker_collage::geometry::Point;
pub use beaker_world::{Begun, Gesture, Goes, On, State, USUAL};

use crate::skin::soft;

/// How much of a movement can be seen, from 0 to 1.
pub(crate) fn share(begun: &Begun) -> f32 {
    let [first, last] = begun.ease;
    soft(begun.since / first) * (1.0 - soft((begun.since - begun.long + last) / last))
}

/// What turns places into points of a canvas.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera {
    /// The place in the upper left corner of the canvas.
    pub corner: Point,
    /// How many pixels one length has.
    pub scale: f32,
}

impl Camera {
    /// Shows one length from the upper to the lower edge of a canvas that is so many pixels high.
    pub fn new(height: f32) -> Self {
        Self {
            corner: Point::default(),
            scale: height,
        }
    }

    pub fn to_canvas(&self, place: Point) -> Point {
        (place - self.corner) * self.scale
    }

    pub fn to_place(&self, at: Point) -> Point {
        self.corner + at / self.scale
    }
}
