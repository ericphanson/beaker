//! How a bird walks: one leg carries it and stays where it is on the ground, while the other one swings forward.

use beaker_collage::geometry::{wrap, Point};

use crate::limbs::Leg;
use crate::skin::{Pose, Skin};

/// How far each leg swings to the front and to the back, and how far the ankle bends on the way to the front, in degrees.
const SWING: f32 = 20.0;
const LIFT: f32 = 45.0;

impl Skin {
    /// The pose of a bird that walks, and how far it has come since `turns` was 0, in units. One turn has a step of each leg.
    /// `None` if the bird can't walk. It walks to where it looks, so it has to be mirrored for the other direction.
    ///
    /// With `stride`, each turn leads so many times as far as usual, and so many units down in the picture. The foot that carries the
    /// bird also stays where it is then, if the bird goes down evenly. What it goes down isn't in the result.
    pub fn walk(&self, turns: f32, stride: Point) -> Option<(Pose, Point)> {
        if self.stride() <= 0.0 {
            return None;
        }
        let halves = turns * 2.0;
        let carrying = halves.floor().rem_euclid(2.0) as usize;
        let part = halves - halves.floor();
        // The legs swing around their mean direction, also if one of them is in front in the photo.
        let angles = self.angles()?;
        let middle = (angles[0] + angles[1]) / 2.0;
        let swing = match stride.x == 1.0 {
            true => SWING,
            false => self.swing(stride.x),
        };
        let pose = |leg: usize, part: f32| {
            let mut pose = Pose::default();
            let back = swing * (1.0 - 2.0 * part);
            pose.swing[leg] = middle + back - angles[leg];
            pose.swing[1 - leg] = middle - back - angles[1 - leg];
            pose.lift[1 - leg] = LIFT * libm::sinf(part * std::f32::consts::PI);
            // The body is above the foot that carries it in the middle of a step.
            pose.down[leg] = stride.y * (0.25 - part / 2.0);
            pose.down[1 - leg] = -pose.down[leg];
            pose
        };
        let foot = |leg: usize, part: f32| self.foot(leg, &pose(leg, part)).unwrap_or_default();
        let step = |leg: usize| foot(leg, 0.0).x - foot(leg, 1.0).x;
        let whole = (halves.floor() / 2.0).floor() * (step(0) + step(1));
        let before = if carrying == 1 { step(0) } else { 0.0 };
        let now = foot(carrying, part);
        let at = Point::new(
            whole + before + foot(carrying, 0.0).x - now.x,
            self.rig.legs[carrying].foot.y + pose(carrying, part).down[carrying] - now.y,
        );
        Some((pose(carrying, part), at))
    }

    /// Which part of a turn the legs have done in the photo. `None` if the bird can't walk, or if they are farther apart than they
    /// ever are on its way.
    pub fn stands(&self) -> Option<f32> {
        let [first, second] = self.angles().filter(|_| self.stride() > 0.0)?;
        let ahead = (first - second) / 2.0 / SWING;
        (ahead.abs() < 1.0).then_some((1.0 - ahead) / 4.0)
    }

    /// How far each of two legs points forward in the photo, in degrees.
    fn angles(&self) -> Option<[f32; 2]> {
        let forward = if self.rig.faces_right { -1.0 } else { 1.0 };
        let [first, second] = &self.rig.legs[..] else {
            return None;
        };
        let angle = |leg: &Leg| forward * wrap((leg.foot - leg.hip).angle() - 90.0);
        Some([angle(first), angle(second)])
    }

    /// How far the legs swing for a step that leads so many times as far as usual.
    fn swing(&self, long: f32) -> f32 {
        let part = self.stride();
        let usual = Point::toward(SWING * part).y;
        libm::asinf((long * usual).clamp(-1.0, 1.0)).to_degrees() / part
    }
}
