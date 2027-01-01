//! What the birds of a collage do in their places, as a loop: they look around and hold still in between, blink, flick their
//! tails, breathe, shift their weight, beat their wings, and sometimes hop. One after the other does so, as in a scene. The same
//! seed always gives the same loop.

use beaker_collage::geometry::{Dice, Point};
use serde::{Deserialize, Serialize};

use crate::idle::{deal, Can, Idle, Member};
use crate::pace::{Lively, Moments, Wish};
use crate::reason::{Reason, Source};
use crate::rhythm::Rhythm;
use crate::rig::{beats, Joint, Rig};
use crate::skin::Pose;

/// How much of each motion a bird shows. 1 is natural, and 0 is none.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Moves {
    pub nod: f32,
    pub look: f32,
    pub blink: f32,
    pub tail: f32,
    /// Breathing, and small shifts of the weight.
    pub breathe: f32,
    pub hop: f32,
    pub wings: f32,
}

impl Default for Moves {
    fn default() -> Self {
        Self {
            hop: 0.0,
            ..Self::all(1.0)
        }
    }
}

impl Moves {
    pub(crate) fn all(much: f32) -> Self {
        Self {
            nod: much,
            look: much,
            blink: much,
            tail: much,
            breathe: much,
            hop: much,
            wings: much,
        }
    }

    pub(crate) fn times(self, much: f32) -> Self {
        Self {
            nod: self.nod * much,
            look: self.look * much,
            blink: self.blink * much,
            tail: self.tail * much,
            breathe: self.breathe * much,
            hop: self.hop * much,
            wings: self.wings * much,
        }
    }
}

/// A bird of a collage.
#[derive(Debug, Clone, Copy)]
pub struct Part<'a> {
    pub rig: &'a Rig,
    /// Where it is, in units of the longer side of the picture.
    pub at: Point,
    pub wish: Wish,
}

#[derive(Debug, Clone)]
pub struct Act {
    /// The length of the loop.
    pub seconds: f32,
    speed: f32,
    idle: Idle,
    is_cut: bool,
    /// Why it does this.
    pub reasons: Vec<Reason>,
}

impl Act {
    /// For a bird that is alone in its picture.
    pub fn new(rig: &Rig, moves: Moves, seconds: f32, seed: u64) -> Self {
        let part = Part {
            rig,
            at: Point::default(),
            wish: Wish::default(),
        };
        let mut all = Self::all(&[part], moves, Lively::default(), seconds, seed);
        all.remove(0)
    }

    /// For all birds of a picture, in the same order. Something begins every few seconds in the whole picture, no matter how many
    /// birds there are.
    pub fn all(parts: &[Part], moves: Moves, lively: Lively, seconds: f32, seed: u64) -> Vec<Self> {
        let Lively { often, much, speed } = lively.possible();
        let long = seconds * speed;
        let mut dice = Dice::new(seed);
        let member = |part: &Part| {
            let rig = part.rig;
            let moves = moves.times(much * part.wish.much);
            let turns = rig.head.is_some() && !rig.is_flying;
            let looks_at_us = rig.head.is_some_and(|head| head.looks_at_us);
            Member {
                can: Can {
                    look: turns && moves.nod.max(moves.look) > 0.0,
                    looks_at_us,
                    preen: turns && !looks_at_us && moves.nod > 0.0,
                    peck: false,
                    flick: !rig.is_flying && rig.tail.is_some() && moves.tail > 0.0,
                    hop: !rig.is_flying && !rig.is_cut && moves.hop > 0.0,
                    beat: (rig.flaps && moves.wings > 0.0).then(|| Rhythm::of(rig)),
                },
                at: part.at,
                wish: part.wish,
                busy: Vec::new(),
                idle: Idle::new(long, moves, &mut dice.fork()),
            }
        };
        let mut members = Vec::from_iter(parts.iter().map(member));
        let wishes = Vec::from_iter(parts.iter().map(|part| part.wish.often));
        let moments = Moments::new(long, often, &wishes, &[], &mut dice);
        deal(&mut members, moments, &mut dice);
        let act = |(part, member): (&Part, Member)| Self {
            seconds,
            speed,
            is_cut: part.rig.is_cut,
            reasons: reasons(part.rig, moves, &member.can),
            idle: member.idle,
        };
        parts.iter().zip(members).map(act).collect()
    }

    pub fn pose(&self, time: f32) -> Pose {
        let mut pose = self.idle.pose(time.rem_euclid(self.seconds) * self.speed);
        if self.is_cut {
            (pose.lean, pose.crouch, pose.hop) = (0.0, 0.0, 0.0);
        }
        pose
    }
}

fn reasons(rig: &Rig, moves: Moves, can: &Can) -> Vec<Reason> {
    let mut reasons = Vec::new();
    if can.look && can.looks_at_us {
        let so = "Turns its head to both sides";
        reasons.push(Reason::new("Looks at the camera", Source::Photo, so));
    }
    if rig.is_cut {
        let so = "Its body doesn't move, so that the edge stays straight";
        let known = "Cut off by the edge of the photo";
        reasons.push(Reason::new(known, Source::Photo, so));
    }
    if can.flick {
        let (from, so) = (rig.source(Joint::TailTip), "Flicks it now and then");
        reasons.push(Reason::new("Tail visible", from, so));
    }
    if rig.flaps && moves.wings == 0.0 {
        let known = "Motion of wings switched off";
        reasons.push(Reason::new(known, Source::Person, "Glides"));
    }
    if can.beat.is_some() {
        let (rate, reason) = rig.pace();
        let so = beats(rate) + ", and glides in between";
        reasons.push(Reason { so, ..reason });
    }
    reasons
}
