//! Birds that react to what people do: food lies on a lawn, and birds come, eat and go home.
//!
//! A [`World`] is a pure calculation. It goes on in steps of 1/30 s, and the same [`Record`] (floor, birds, seed, and inputs with
//! their steps) gives the same world on every computer. There is no clock, no thread, no file and no drawing here. Whoever shows a
//! world reads the [`State`] of each bird.
//!
//! [`kit`] tests the rules with random games. `docs/development/world.md` describes how to add a test and how to play a failure
//! again.

mod bird;
mod decide;
mod floor;
pub mod kit;
mod record;
mod world;

#[cfg(test)]
mod tests;

pub use bird::{Bird, Mind, Pose, Script, Way};
pub use decide::Reason;
pub use floor::{Area, Floor, Surface};
pub use record::{Input, Record};
pub use world::{Actor, Doing, Offer, State, Thing, World};

use beaker_collage::geometry::Point;

/// In one second.
pub const STEPS: u32 = 30;

/// How far a bird turns in one step, where 2 is from one side to the other. Binary fractions add up without rounding errors.
pub const TURN: f32 = 0.125;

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
