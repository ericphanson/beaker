//! How a bird walks: one leg carries it and stays where it is on the ground, while the other one swings forward.

use beaker_collage::geometry::{wrap, Point};

use crate::skin::{Pose, Skin};

/// How far each leg swings to the front and to the back, and how far the ankle bends on the way to the front, in degrees.
const SWING: f32 = 20.0;
const LIFT: f32 = 45.0;

impl Skin {
    /// The pose of a bird that walks, and how far it has come since `turns` was 0, in units. One turn has a step of each leg.
    /// `None` if the bird can't walk. It walks to where it looks, so it has to be mirrored for the other direction.
    pub fn walk(&self, turns: f32) -> Option<(Pose, Point)> {
        if self.stride() <= 0.0 || self.rig.legs.len() != 2 {
            return None;
        }
        let halves = turns * 2.0;
        let carrying = halves.floor().rem_euclid(2.0) as usize;
        let part = halves - halves.floor();
        // The legs swing around their mean direction, also if one of them is in front in the photo.
        let forward = if self.rig.faces_right { -1.0 } else { 1.0 };
        let angles = [0, 1].map(|k| {
            let leg = &self.rig.legs[k];
            forward * wrap((leg.foot - leg.hip).angle() - 90.0)
        });
        let middle = (angles[0] + angles[1]) / 2.0;
        let pose = |leg: usize, part: f32| {
            let mut pose = Pose::default();
            let back = SWING * (1.0 - 2.0 * part);
            pose.swing[leg] = middle + back - angles[leg];
            pose.swing[1 - leg] = middle - back - angles[1 - leg];
            pose.lift[1 - leg] = LIFT * libm::sinf(part * std::f32::consts::PI);
            pose
        };
        let foot = |leg: usize, part: f32| self.foot(leg, &pose(leg, part)).unwrap_or_default();
        let step = |leg: usize| foot(leg, 0.0).x - foot(leg, 1.0).x;
        let whole = (halves.floor() / 2.0).floor() * (step(0) + step(1));
        let before = if carrying == 1 { step(0) } else { 0.0 };
        let now = foot(carrying, part);
        let at = Point::new(
            whole + before + foot(carrying, 0.0).x - now.x,
            self.rig.legs[carrying].foot.y - now.y,
        );
        Some((pose(carrying, part), at))
    }
}
