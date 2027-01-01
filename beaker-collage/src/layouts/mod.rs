//! The layouts, one module each. Each has a function that takes the birds that were chosen, and
//! returns their places from back to front, the center, and what is drawn besides the birds. What they share is in [`aim`](crate::aim),
//! [`seats`](crate::seats), [`packing`](crate::packing) and here.

pub(crate) mod branch;
pub(crate) mod class;
mod crowd;
pub(crate) mod flock;
pub(crate) mod foot;
pub(crate) mod group;
pub(crate) mod packed;
pub(crate) mod pairs;
pub(crate) mod plate;
pub(crate) mod repeat;
pub(crate) mod ring;
pub(crate) mod shape;
mod spread;
pub(crate) mod stare;
pub(crate) mod wires;

use crate::aim::Look;
use crate::bird::Bird;
use crate::geometry::{median, Point};
use crate::place::Place;
use crate::setting::Setting;
use crate::Gaze;

pub(crate) type Arranged = (Vec<Place>, Point, Setting);

/// What it costs, in square degrees, if a bird that should stay near its place moves as far as it is large.
const AWAY: f32 = 2000.0;

/// The birds of a layout, and the canvas on which to place them.
#[derive(Clone)]
pub(crate) struct Task<'a> {
    pub birds: Vec<&'a Bird>,
    /// The size that each bird should have, compared with the others. About 1.
    pub weights: Vec<f32>,
    /// The size at which each bird would have to be enlarged, if the canvas keeps its size.
    pub largest: Vec<f32>,
    /// The estimated size of a bird with weight 1.
    pub usual: f32,
    /// For birds that are cut off, the sides of the canvas at which they have to be.
    pub sides: Vec<Option<Side>>,
    pub canvas: Point,
    /// Where the birds were before, if they should stay near these places.
    pub near: Option<Vec<Place>>,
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

    /// What it costs, in square degrees, if a bird gets a place here that should stay near the one that it had.
    pub fn away(&self, bird: usize, at: Point) -> f32 {
        let near = self.near.iter().map(|near| near[bird]);
        let sizes = near.map(|place| (place.at - at).length() / place.size);
        sizes.map(|sizes| AWAY * sizes * sizes).sum()
    }
}

impl Task<'_> {
    /// The size of each bird, compared with the others, so that they look alike. Birds with small heads
    /// look small, and all heads have the same size if `heads` is 1. If it is 0, only bodies count. No bird gets so
    /// large that it would have to be enlarged.
    pub fn even(&self, heads: f32) -> Vec<f32> {
        let head = |bird: &Bird| bird.head.map(|(_, size)| size).filter(|size| *size > 0.0);
        let usual = median(self.birds.iter().filter_map(|bird| head(bird))).unwrap_or(1.0);
        let even = |k: usize| {
            let larger = head(self.birds[k]).map_or(1.0, |size| usual / size);
            let even = self.weights[k] * libm::powf(larger.clamp(0.5, 2.0), heads);
            even.min(self.largest[k] / self.usual)
        };
        (0..self.birds.len()).map(even).collect()
    }
}

/// Where a bird goes that is cut off on one side or in a corner.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Side {
    /// The sides (left, top, right, bottom) of the canvas that it touches.
    pub touches: [bool; 4],
    pub is_mirrored: bool,
}
