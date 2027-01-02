//! What the body of a bird can do, and how, because of what its photo shows. Whoever moves birds asks here: the planner, also for what
//! somebody wants of a bird, a collage, and a world. They only decide which of it suits the moment.

use beaker_collage::geometry::Point;
use beaker_collage::traits::Flight;

use super::habit::Habit;
use super::{Role, View};
use crate::manner::Picks;
use crate::skin::{Pose, Skin};

#[derive(Debug, Clone, Copy)]
pub(super) struct Able {
    /// It can go to a side. From the front, it would seem to slide, and the legs of birds that overlap don't move.
    pub goes: bool,
    pub looks: bool,
    /// It looks at us, and turns its head to both sides instead of up and down.
    pub looks_at_us: bool,
    /// From the front, its head would only tip to a side.
    pub preens: bool,
    pub flicks: bool,
    /// How it picks something up at its feet. `None` if it can't, because it sleeps or looks back.
    pub picks: Option<Picks>,
    /// It can fly away and come back, also without a photo in which it flies. Birds that overlap would do so as one piece.
    pub leaves: bool,
}

impl Able {
    /// `base` is the point of the bird that is on the ground or on the water, in units.
    pub fn of(skin: &Skin, view: View, role: Role, base: Point, habit: &Habit) -> Self {
        let others = habit.others;
        let rig = &skin.rig;
        let is_side = view != View::Front;
        let looks_at_us = rig.head.is_some_and(|head| head.looks_at_us);
        Self {
            goes: is_side && others == 0,
            looks: rig.head.is_some(),
            looks_at_us,
            preens: is_side && rig.head.is_some() && !looks_at_us,
            flicks: rig.tail.is_some(),
            picks: match others {
                0 => picks(skin, view, role, base),
                // They can't bend down one by one.
                _ => Some(bows(skin)),
            },
            leaves: role != Role::Fly
                && !rig.is_flying
                && others == 0
                && habit.flight() != Some(Flight::Never),
        }
    }
}

/// A bird bends down around its hips until its bill is on the ground, if its photo allows that.
pub(crate) fn picks(skin: &Skin, view: View, role: Role, base: Point) -> Option<Picks> {
    /// The toes are a little nearer to the viewer than what it eats.
    const ABOVE: f32 = 0.04;
    /// A bird whose bill is farther behind than this, in units, sleeps or looks back.
    const BEHIND: f32 = -0.2;
    /// The bill of a bird from the front is on the ground if it comes so close to it, in units.
    const NEAR: f32 = 0.1;
    // A bird on the water only tips a little, because its tail would come out of the water.
    let swims = role == Role::Swim;
    let (bow, crouch) = if swims { (9.0, 0.0) } else { (72.0, 0.1) };
    let goes_right = match view {
        View::Side { goes_right } => goes_right,
        View::Front => skin.rig.faces_right,
    };
    let side = if goes_right { 1.0 } else { -1.0 };
    let most = Pose {
        bow: side * bow,
        nod: 30.0,
        crouch,
        ..Pose::STILL
    };
    let down = skin.bent_down(base.y - ABOVE, &most);
    let bill = skin.bill(&down).unwrap_or(base);
    if view != View::Front && (bill.x - base.x) * side < BEHIND {
        return None;
    }
    // If its bill is above its feet, because it looks toward us or away from us, its breast would be in the ground before its bill.
    let sinks = if swims {
        0.0
    } else {
        skin.sinks(&down, base.y)
    };
    let is_short = swims || base.y - bill.y > ABOVE + NEAR;
    let falls = sinks > SINKS || is_short && (view == View::Front || sinks > SINKS / 2.0);
    if falls || down == Pose::STILL {
        return Some(bows(skin));
    }
    Some(Picks {
        down,
        rises: 0.16,
        pecks: Pose {
            nod: 16.0,
            lean: 13.0,
            ..Pose::STILL
        },
    })
}

/// No part of a bird goes deeper below its feet than this part of its height. `docs/development/scenes.md` has measurements.
pub(crate) const SINKS: f32 = 0.2;

/// Any other bird bows toward the viewer or away, which makes it lower in the picture. Its head alone would go down behind its breast.
fn bows(skin: &Skin) -> Picks {
    let down = Pose {
        stoop: 0.35,
        crouch: if skin.rig.legs.is_empty() { 0.0 } else { 0.1 },
        ..Pose::STILL
    };
    Picks {
        down,
        rises: 0.6,
        pecks: down.times(0.6),
    }
}
