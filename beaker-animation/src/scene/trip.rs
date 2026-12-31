//! A bird that flies away and comes back later. It needs two photos: one in which it sits, stands or swims, and one in which it
//! flies. The first one crouches and leaps, then the second one takes its place, and when it lands, it is the other way
//! around.

use beaker_collage::geometry::Point;

use super::route::{Body, Spot};
use crate::skin::{smooth, Pose};

/// How long the crouch and the leap before the change take, and the crouch after the landing, in seconds.
const CROUCH: f32 = 0.34;
const LEAP: f32 = 0.09;
const SETTLE: f32 = 0.45;
/// How far the body is off the ground when the photos change, in units.
const HIGH: f32 = 0.22;

/// When a bird is away, in seconds after the beginning of the loop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Away {
    pub leaves: f32,
    pub lands: f32,
}

impl Away {
    pub fn is_at(&self, time: f32) -> bool {
        (self.leaves..self.lands).contains(&time)
    }

    /// Changes the pose of the bird that isn't in the air: just before it leaves, and just after it has landed. Returns how
    /// far it is off the ground, in units.
    ///
    /// This is the place for a real take-off.
    pub fn leap(&self, time: f32, pose: &mut Pose) -> f32 {
        let before = self.leaves - time;
        let after = time - self.lands;
        if (0.0..CROUCH + LEAP).contains(&before) {
            let down = smooth((CROUCH + LEAP - before) / (0.6 * CROUCH));
            let up = smooth((LEAP - before) / LEAP);
            pose.crouch += 0.11 * down * (1.0 - up);
            pose.lean += 7.0 * down - 16.0 * up;
            return HIGH * up;
        }
        if (0.0..SETTLE).contains(&after) {
            let up = 1.0 - smooth(after / (0.25 * SETTLE));
            let down = smooth(after / (0.3 * SETTLE)) * (1.0 - smooth(after / SETTLE * 1.4 - 0.4));
            pose.crouch += 0.09 * down;
            pose.lean += 5.0 * down;
            return HIGH * up;
        }
        0.0
    }
}

/// The way of the bird in the air: up and forward until it is outside of the canvas, and down again from the other side.
#[derive(Debug, Clone)]
pub(crate) struct Trip {
    pub away: Away,
    /// Where the middle of its body is when it is on the ground.
    pub home: Point,
    pub goes_right: bool,
    /// Pixels in a second once it is in full flight.
    pub speed: f32,
    /// How steeply it climbs: height gained for each pixel to the side.
    pub climb: f32,
    /// How far to a side it has to be until it can't be seen any more, in pixels.
    pub outside: [f32; 2],
    /// How far the ground is below its body, in pixels. `None` if it doesn't stand on the ground.
    pub ground: Option<f32>,
    pub near: f32,
}

impl Trip {
    /// How far it is to the side and up a while after it has left the ground, in pixels.
    fn way(&self, gone: f32, size: f32) -> Point {
        /// It takes about this long to get fast.
        const FASTER: f32 = 0.42;
        let far = gone - FASTER * (1.0 - libm::expf(-gone / FASTER));
        // The leap goes up more than forward.
        let leap = 0.75 * size * (1.0 - libm::expf(-gone / 0.28));
        Point::new(
            self.speed * far + 0.25 * leap,
            self.speed * self.climb * far + leap,
        )
    }

    /// Also returns how much effort the wings need, from 0 to 1.
    pub fn spot(&self, time: f32, body: &Body) -> Option<(Spot, f32)> {
        if !self.away.is_at(time) {
            return None;
        }
        let size = body.size * self.near;
        let (since, until) = (time - self.away.leaves, self.away.lands - time);
        let is_back = until < since;
        let gone = if is_back { until } else { since };
        let way = self.way(gone, size);
        let [before, after] = self.outside;
        if way.x > if is_back { before } else { after } {
            return None;
        }
        let side = if self.goes_right { 1.0 } else { -1.0 };
        let forward = if is_back { -way.x } else { way.x };
        let at = self.home + Point::new(side * forward, -way.y - HIGH * size);
        let step = (self.way(gone + 0.02, size) - way) / 0.02;
        // It holds itself more upright while it is slow, also when it lands.
        let steep = libm::atan2f(step.y, step.x.max(1.0)).to_degrees();
        let steep = if is_back {
            let slow = 1.0 - smooth(gone / 0.8);
            -0.45 * steep * (1.0 - slow) + 24.0 * slow
        } else {
            0.62 * steep
        };
        let mut spot = Spot::new(at, self.near);
        spot.width = side;
        spot.turn = side * (-steep.clamp(-20.0, 38.0) - 0.7 * body.pitch.clamp(-40.0, 40.0));
        if let Some(below) = self.ground {
            spot.air = (way.y + below + HIGH * size) / size;
        }
        Some((spot, 1.0 - 0.45 * smooth((gone - 0.7) / 1.2)))
    }
}
