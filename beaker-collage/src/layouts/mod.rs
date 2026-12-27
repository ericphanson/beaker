//! The layouts, one module each. Each has a function that takes the birds that were chosen, and
//! returns their places and the center. What they share is in [`aim`](crate::aim),
//! [`seats`](crate::seats), [`packing`](crate::packing) and here.

pub(crate) mod packed;
pub(crate) mod ring;

use crate::aim::Look;
use crate::bird::Bird;
use crate::geometry::Point;
use crate::Gaze;

/// The birds of a layout, and the canvas on which to place them.
pub(crate) struct Task<'a> {
    pub birds: Vec<&'a Bird>,
    /// The size that each bird should have, compared with the others. About 1.
    pub weights: Vec<f32>,
    /// The size at which each bird would have to be enlarged, if the canvas keeps its size.
    pub largest: Vec<f32>,
    /// For birds that are cut off, the sides of the canvas at which they have to be.
    pub sides: Vec<Option<Side>>,
    pub canvas: Point,
    pub style: crate::Style,
    /// Called with the fraction that is done. Fails if the caller wants to stop.
    pub progress: &'a (dyn Fn(f32) -> anyhow::Result<()> + Sync),
}

impl Task<'_> {
    /// Where birds look that are arranged around a center. `along` is the direction in degrees of the line
    /// on which a bird stands.
    pub fn look(&self, center: Point, along: f32) -> Look {
        match self.style.gaze {
            Gaze::AsPhotographed => Look::AsPhotographed,
            Gaze::In => Look::At(center),
            Gaze::Out => Look::AwayFrom(center),
            // `arrange` has chosen a side.
            Gaze::Right | Gaze::OneWay => Look::Toward(0.0),
            Gaze::Left => Look::Toward(180.0),
            Gaze::Around => Look::Toward(along),
            Gaze::At(p) => Look::At(Point::new(p.x * self.canvas.x, p.y * self.canvas.y)),
        }
    }
}

/// Where a bird goes that is cut off on one side or in a corner.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Side {
    /// The sides (left, top, right, bottom) of the canvas that it touches.
    pub touches: [bool; 4],
    pub is_mirrored: bool,
}
