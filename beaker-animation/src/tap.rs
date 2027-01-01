//! What a bird does when somebody taps it. It notices that and looks at us, blinks and flicks its tail, and a bird in the air dips a
//! little. Then it goes on with what it does anyway. Nothing else in the picture changes.

use crate::rig::Rig;
use crate::skin::{soft, Pose};

/// A bird that somebody has tapped.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tap {
    /// Its position in the list of birds.
    pub bird: usize,
    /// How long ago that was, in seconds.
    pub since: f32,
}

/// From when to when it does each thing after the tap, in seconds, and how much of that the beginning and the end take.
struct Course {
    from: f32,
    to: f32,
    ease: [f32; 2],
}

const LOOKS: Course = Course {
    from: 0.0,
    to: 1.5,
    ease: [0.35, 0.6],
};
const BLINKS: Course = Course {
    from: 0.45,
    to: 0.7,
    ease: [0.09, 0.14],
};
const FLICKS: Course = Course {
    from: 0.15,
    to: 0.75,
    ease: [0.2, 0.4],
};
const DIPS: Course = Course {
    from: 0.0,
    to: 1.4,
    ease: [0.5, 0.9],
};
/// How far its head turns to us, in degrees, and how far the bill goes up. A bird that looks at us already nods instead.
const TO_US: f32 = 17.0;
const UP: f32 = 4.0;
const NODS: f32 = 7.0;
/// How far its tail goes up, in degrees, how far it crouches if it can't do anything else, and how far it dips, both in units.
const TAIL: f32 = 6.0;
const CROUCHES: f32 = 0.03;
const DEEP: f32 = 0.12;

impl Course {
    /// From 0 to 1 and back.
    fn at(&self, since: f32) -> f32 {
        let [first, last] = self.ease;
        soft((since - self.from) / first) * (1.0 - soft((since - self.to + last) / last))
    }
}

impl Tap {
    /// How long a bird thinks about a tap, in seconds.
    pub const TAKES: f32 = LOOKS.to;
}

/// How far this has come. A second tap doesn't begin it again, but holds it for longer, so nothing jumps.
fn most(taps: &[Tap], bird: usize, course: &Course) -> f32 {
    let its = taps.iter().filter(|tap| tap.bird == bird);
    its.map(|tap| course.at(tap.since)).fold(0.0, f32::max)
}

/// What a bird does after these taps, which can also be on others. Otherwise it would have this `pose`.
pub fn noticed(pose: Pose, taps: &[Tap], bird: usize, rig: &Rig) -> Pose {
    let [looks, blinks, flicks, dips] =
        [LOOKS, BLINKS, FLICKS, DIPS].map(|course| most(taps, bird, &course));
    let mut pose = pose;
    pose.blink = pose.blink.max(blinks);
    if rig.is_flying {
        // In the air, birds keep their heads still.
        pose.hop -= DEEP * dips;
        return pose;
    }
    let to = |from: f32, to: f32| from + (to - from) * looks;
    match rig.head {
        Some(head) => {
            let [turn, nod] = match head.looks_at_us {
                true => [0.0, NODS],
                false => [TO_US, -UP],
            };
            (pose.turn, pose.nod) = (to(pose.turn, turn), to(pose.nod, nod));
        }
        None => pose.crouch += CROUCHES * looks,
    }
    pose.tail += TAIL * flicks;
    pose
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tap_begins_and_ends_softly() {
        for course in [LOOKS, BLINKS, FLICKS, DIPS] {
            let at = |k: i32| course.at(k as f32 * 0.01);
            let last = (100.0 * Tap::TAKES).ceil() as i32;
            assert_eq!((at(0), at(last)), (0.0, 0.0));
            let most = (0..last).map(at).fold(0.0, f32::max);
            assert!((0.9..=1.0).contains(&most), "{most}");
            let fastest = (0..last).map(|k| (at(k + 1) - at(k)).abs());
            assert!(fastest.fold(0.0, f32::max) < 0.25);
        }
        // A second one goes on from there.
        let taps = [0.8, 0.0].map(|since| Tap { bird: 1, since });
        assert_eq!(most(&taps, 1, &LOOKS), LOOKS.at(0.8));
        assert_eq!(most(&taps, 0, &LOOKS), 0.0);
    }
}
