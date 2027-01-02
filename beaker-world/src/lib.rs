//! What birds do at a moment, and how they react to what people do: food lies on a lawn, and birds come, eat and go home.
//!
//! A [`State`] says in plain numbers what a bird does, and whoever draws birds only reads that. The state comes from a [`Script`],
//! which is a loop that somebody has planned, or from a [`World`]. A world is a pure calculation. It goes on in steps of 1/30 s, and
//! the same [`Record`] (floor, birds, seed, and inputs with their steps) gives the same world on every computer. There is no clock,
//! no thread, no file and no drawing here.
//!
//! [`kit`] tests the rules with random games. `docs/development/world.md` describes how to add a test and how to play a failure
//! again.

mod bird;
mod decide;
pub mod flock;
mod floor;
mod fly;
mod go;
pub mod kit;
pub mod pecking;
mod record;
mod state;
mod visit;
mod world;

#[cfg(test)]
mod tests;

pub use beaker_collage::traits::Offer;
pub use bird::{Bird, Habit, Mind, Script, Taste, Travel};
pub use decide::Reason;
pub use floor::{Area, Floor, Perch, Sizes, Surface};
pub use fly::{Flight, Flyer};
pub use go::{Goal, Motion, TURNS};
pub use record::{Input, Record};
pub use state::{Begun, Gesture, Goes, On, State, USUAL};
pub use visit::Spot;
pub use world::{Actor, Doing, Meet, Thing, World, PECK};

use beaker_collage::geometry::Point;

/// In one second.
pub const STEPS: u32 = 30;

/// The side to which a bird turns that goes this way: -1 (left) or 1 (right). If it goes nearly straight up or down, it stays on the
/// side that it is facing already.
fn side(way: Point, facing: f32) -> f32 {
    let x = if 4.0 * way.x.abs() > way.y.abs() {
        way.x
    } else {
        facing
    };
    if x < 0.0 {
        -1.0
    } else {
        1.0
    }
}
