//! What the birds of a collage do in their places, as a loop: they look around and hold still in between, blink, flick their
//! tails, breathe, shift their weight, and sometimes hop. Birds in the air beat their wings once to three times, and hold them as
//! in the photo after that. One after the other does so, as in a scene. The same seed always gives the same loop.

use beaker_collage::geometry::{Point, Rect};
use beaker_collage::Place;
use serde::{Deserialize, Serialize};

use crate::dice::{distinct, For, Own, PICTURE};
use crate::idle::{deal, Can, Idle, Member, SLOWLY};
use crate::manner::Manner;
use crate::pace::{Lively, Moments, Wish, GAP_IN_COLLAGE};
use crate::reason::{Reason, Source};
use crate::rig::{beats, Joint, Rig, WINGS_STILL};
use crate::skin::{Pose, Skin};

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

/// How much of their usual beat the wings can make if the head of a neighbor is near.
const ROOM: [f32; 3] = [1.0, 0.75, 0.5];
/// A bird in the air turns its head less than others.
const IN_THE_AIR: f32 = 0.6;

/// A bird of a collage.
#[derive(Debug, Clone, Copy)]
pub struct Part<'a> {
    /// The [key](crate::key) of the bird.
    pub key: u32,
    pub skin: &'a Skin,
    pub place: Place,
    pub wish: Wish,
}

impl Part<'_> {
    /// Where the head is on the canvas, and its radius.
    fn head(&self) -> Option<(Point, f32)> {
        let head = self.skin.rig.head?;
        let at = self.place.frame().to_canvas(head.middle);
        Some((at, head.radius * self.place.size))
    }

    /// How much of their usual beat the wings can make without covering one of these heads, or 0.
    fn room(&self, heads: &[(Point, f32)]) -> f32 {
        let (skin, frame) = (self.skin, self.place.frame());
        let is_wing = |k: &usize| {
            skin.weights[*k]
                .wings
                .iter()
                .flatten()
                .any(|share| *share > 0.0)
        };
        let wings = Vec::from_iter((0..skin.rest.len()).filter(is_wing));
        let over = |points: &[Point]| {
            let covers = |&(at, radius): &(Point, f32)| {
                let covers = |k: &&usize| (frame.to_canvas(points[**k]) - at).length() < radius;
                wings.iter().filter(covers).count()
            };
            Vec::from_iter(heads.iter().map(covers))
        };
        let before = over(&skin.rest);
        let has_room = |much: &f32| {
            (0..8).all(|k| {
                let mut pose = Pose::default();
                pose.flap(k as f32 / 8.0, *much);
                let after = over(&skin.bent(&pose));
                after
                    .iter()
                    .zip(&before)
                    .all(|(after, before)| after <= before)
            })
        };
        if heads.is_empty() {
            return 1.0;
        }
        ROOM.into_iter().find(has_room).unwrap_or(0.0)
    }
}

#[derive(Debug, Clone)]
pub struct Act {
    /// The length of the loop.
    pub seconds: f32,
    speed: f32,
    idle: Idle,
    manner: Manner,
    is_cut: bool,
    /// Why it does this.
    pub reasons: Vec<Reason>,
}

impl Act {
    /// For a bird that is alone in its picture.
    pub fn new(rig: &Rig, moves: Moves, seconds: f32, seed: u64) -> Self {
        let wish = Wish::default();
        let one = (rig, Point::default(), wish, 1.0);
        let own = Own::new(seed, 0_u32);
        let mut all = Self::plan(&[one], &[own], moves, Lively::default(), seconds, seed);
        all.remove(0)
    }

    /// For all birds of a collage, from back to front. Something begins every few seconds in the whole picture, no matter how
    /// many birds there are.
    pub fn all(parts: &[Part], moves: Moves, lively: Lively, seconds: f32, seed: u64) -> Vec<Self> {
        let heads = Vec::from_iter(parts.iter().map(Part::head));
        let whole = Rect::around(parts.iter().map(|part| part.place.at)).size();
        let longer = whole.x.max(whole.y).max(1.0);
        let all = parts.iter().enumerate().map(|(k, part)| {
            let rig = &part.skin.rig;
            let behind = Vec::from_iter(heads[..k].iter().flatten().copied());
            let room = if rig.flaps { part.room(&behind) } else { 0.0 };
            (rig, part.place.at / longer, lively.allow(part.wish), room)
        });
        let all = Vec::from_iter(all);
        let keys = Vec::from_iter(parts.iter().map(|part| part.key));
        let owns = distinct(&keys, keys.len()).into_iter();
        let owns = Vec::from_iter(owns.map(|key| Own::new(seed, key)));
        Self::plan(&all, &owns, moves, lively, seconds, seed)
    }

    /// Each bird with its place in units of the longer side of the collage, and how far its wings can beat.
    fn plan(
        birds: &[(&Rig, Point, Wish, f32)],
        owns: &[Own],
        moves: Moves,
        lively: Lively,
        seconds: f32,
        seed: u64,
    ) -> Vec<Self> {
        let Lively { often, much, speed } = lively.possible();
        let long = seconds * speed;
        let picture = Own::new(seed, PICTURE);
        let one = |(&(rig, at, wish, room), &own): (&(&Rig, Point, Wish, f32), &Own)| {
            let mut moves = moves.times(much * wish.much);
            moves.wings *= room;
            if rig.is_flying {
                moves.nod *= IN_THE_AIR;
                moves.look *= IN_THE_AIR;
            }
            let turns = rig.head.is_some();
            let looks_at_us = rig.head.is_some_and(|head| head.looks_at_us);
            let (idle, manner) = Idle::new(long, moves, &mut own.dice(For::Body));
            let member = Member {
                own,
                dice: own.dice(For::Does),
                can: Can {
                    look: turns && moves.nod.max(moves.look) > 0.0,
                    looks_at_us,
                    preen: turns && !rig.is_flying && !looks_at_us && moves.nod > 0.0,
                    peck: false,
                    flick: !rig.is_flying && rig.tail.is_some() && moves.tail > 0.0,
                    hop: !rig.is_flying && !rig.is_cut && moves.hop > 0.0,
                    sidle: false,
                    beat: (rig.flaps && moves.wings > 0.0).then(|| rig.beats()),
                    stays: true,
                },
                at,
                wish,
                busy: Vec::new(),
                idle,
                stands: Vec::new(),
                notices: Vec::new(),
                slope: 0.0,
                room: [0.0; 2],
            };
            (member, manner)
        };
        let all = birds.iter().zip(owns).map(one);
        let (mut members, manners): (Vec<_>, Vec<_>) = all.unzip();
        let wishes = Vec::from_iter(birds.iter().map(|(_, _, wish, _)| *wish));
        let mut dice = picture.dice(For::Moments);
        let moments = Moments::new(long, often / GAP_IN_COLLAGE, &wishes, Vec::new(), &mut dice);
        deal(&mut members, moments, picture);
        let bodies = birds.iter().zip(members.into_iter().zip(manners));
        let acts = bodies.map(|((rig, .., room), (member, manner))| Self {
            seconds,
            speed,
            is_cut: rig.is_cut,
            reasons: reasons(rig, moves, &member.can, *room),
            idle: member.idle,
            manner,
        });
        acts.collect()
    }

    /// For a GIF: small movements that never stop go in steps, so that the file stays small.
    pub(crate) fn in_steps(mut self) -> Self {
        self.manner.in_steps();
        self
    }

    pub fn pose(&self, time: f32) -> Pose {
        let (time, idle) = (time.rem_euclid(self.seconds) * self.speed, &self.idle);
        let mut pose = self.manner.pose(time, idle.head(time), &idle.begun(time));
        if self.is_cut {
            (pose.lean, pose.crouch, pose.hop) = (0.0, 0.0, 0.0);
        }
        pose
    }
}

fn reasons(rig: &Rig, moves: Moves, can: &Can, room: f32) -> Vec<Reason> {
    let mut reasons = Vec::new();
    if can.look && can.looks_at_us {
        let so = "Turns its head to both sides";
        let reason = Reason::new("Looks at the camera", Source::Photo, so);
        reasons.push(reason.because("it looks at the camera in your photo"));
    }
    if rig.is_cut {
        let known = "Cut off by the edge of the photo";
        let reason = Reason::new(known, Source::Photo, "Keeps its body still");
        reasons.push(reason.because("the edge of your photo cuts it off"));
    }
    if can.flick {
        let from = rig.source(Joint::TailTip);
        reasons.push(Reason::new("Tail visible", from, "Flicks its tail"));
    }
    if rig.flaps && moves.wings == 0.0 {
        let known = "Motion of wings switched off";
        let reason = Reason::new(known, Source::Person, WINGS_STILL);
        reasons.push(reason.because("you switched off the wing beats"));
    }
    if rig.flaps && moves.wings > 0.0 && room < 1.0 {
        let so = match room > 0.0 {
            true => "Beats its wings only a little",
            false => WINGS_STILL,
        };
        let known = "The head of another bird beside it";
        let reason = Reason::new(known, Source::Outline, so);
        reasons.push(reason.because("they would cover the head of another bird"));
    }
    if can.beat.is_some() {
        let (rate, reason) = rig.pace();
        reasons.push(match &reason.text {
            Some(_) => reason,
            None => reason.so(beats(SLOWLY * rate)),
        });
    }
    reasons
}

#[cfg(test)]
mod tests {
    use beaker_collage::pose::Pose as Seen;
    use beaker_collage::{made_up, Bird};

    use super::*;
    use crate::scene::paint::skin;

    const STEP: f32 = 0.01;

    /// Drawn birds, and some of them fly.
    fn skins(count: usize) -> Vec<Skin> {
        let birds = made_up::birds(count).into_iter().enumerate();
        let skin = |(k, mut bird): (usize, Bird)| {
            bird.about.pose = (k % 4 == 3).then_some(Seen::Flying);
            skin(&bird)
        };
        birds.map(skin).collect()
    }

    /// All of them in a row.
    fn parts(skins: &[Skin]) -> Vec<Part<'_>> {
        let part = |(k, skin)| Part {
            key: k as u32,
            skin,
            place: Place::new(k, Point::new(120.0 * k as f32, 100.0), 50.0),
            wish: Wish::default(),
        };
        skins.iter().enumerate().map(part).collect()
    }

    /// A GIF can have any length, and everything in it can be faster and more frequent.
    #[test]
    fn no_pose_jumps_in_a_loop_of_any_length() {
        let skins = skins(8);
        let parts = parts(&skins);
        let moves = Moves {
            hop: 1.0,
            ..Moves::default()
        };
        for seed in 0..60 {
            let seconds = [2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 12.0, 20.0][seed as usize % 8];
            let lively = Lively {
                often: [1.0, 3.0, 10.0][seed as usize % 3],
                much: 1.0 + 0.1 * (seed % 5) as f32,
                speed: [1.0, 0.5, 1.3, 1.0][seed as usize % 4],
            };
            for act in Act::all(&parts, moves, lively, seconds, seed) {
                let mut last = act.pose(0.0);
                for step in 1..=(seconds / STEP).round() as usize + 1 {
                    let time = step as f32 * STEP;
                    let pose = act.pose(time);
                    let off = pose.off(&last);
                    assert!(
                        off < 1.0,
                        "{off} at {time} of {seconds} s, seed {seed}: {last:?} {pose:?}"
                    );
                    last = pose;
                }
            }
        }
    }
}
