//! What a bird does in a loop: it looks around with quick turns of the head and holds still in between, blinks, flicks its
//! tail, breathes, shifts its weight, and sometimes hops. Every bird does this at other times. The same seed always gives the same loop.

use beaker_collage::geometry::Dice;
use serde::{Deserialize, Serialize};

use crate::reason::{Reason, Source};
use crate::rhythm::Rhythm;
use crate::rig::{Joint, Rig};
use crate::skin::{smooth, Pose};

/// How long a turn of the head, a blink, a flick of the tail and a hop take, in seconds.
const TURN: [f32; 2] = [0.10, 0.18];
const BLINK: f32 = 0.22;
const FLICK: f32 = 0.42;
const HOP: f32 = 0.62;
/// How long a bird holds its head still, in seconds.
const HOLD: [f32; 2] = [0.45, 1.5];
/// Some birds are calmer than others: they hold it this many times as long.
const CALMER: [f32; 2] = [0.75, 1.7];
/// Breaths per second.
const BREATHS: [f32; 2] = [0.7, 1.1];
/// How long it takes to shift the weight, how long a bird stays like that, and how far it leans, in degrees.
const SHIFT: f32 = 0.6;
const STAYS: [f32; 2] = [0.8, 2.4];
const LEAN: [f32; 2] = [1.0, 2.2];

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
            nod: 1.0,
            look: 1.0,
            blink: 1.0,
            tail: 1.0,
            breathe: 1.0,
            hop: 0.0,
            wings: 1.0,
        }
    }
}

/// Where the head goes, and when.
#[derive(Debug, Clone, Copy)]
struct Look {
    at: f32,
    takes: f32,
    nod: f32,
    turn: f32,
    reach: f32,
}

#[derive(Debug, Clone)]
pub struct Act {
    pub seconds: f32,
    /// Where in the loop it begins. Otherwise all birds would look up shortly after the beginning, and back at the end.
    begins: f32,
    moves: Moves,
    looks: Vec<Look>,
    blinks: Vec<f32>,
    flicks: Vec<f32>,
    hops: Vec<f32>,
    breaths: f32,
    /// When it shifts its weight and when it shifts it back, and how far it leans then.
    shift: ([f32; 2], f32),
    /// Where in a breath or a beat of the wings the loop begins, from 0 to 1.
    phase: f32,
    is_flying: bool,
    /// `None` if the wings do not beat.
    rhythm: Option<Rhythm>,
    is_cut: bool,
    /// Why it does this.
    pub reasons: Vec<Reason>,
}

impl Act {
    pub fn new(rig: &Rig, moves: Moves, seconds: f32, seed: u64) -> Self {
        let mut dice = Dice::new(seed);
        let looks_at_us = rig.head.is_some_and(|head| head.looks_at_us);
        let calmer = dice.between(CALMER[0], CALMER[1]);
        let mut reasons = Vec::new();
        let (mut looks, mut blinks) = (Vec::new(), Vec::new());
        let mut at = dice.between(0.1, 0.9);
        let mut last = [0.0; 2];
        while rig.head.is_some() && at < seconds - 0.5 {
            let takes = dice.between(TURN[0], TURN[1]);
            let is_last = at + calmer * HOLD[1] > seconds - 0.4;
            // A bird looks somewhere else each time, and the loop ends as it began.
            let mut next = [0.0; 2];
            for _ in 0..8 {
                next = if looks_at_us {
                    [dice.between(-9.0, 9.0), dice.between(-22.0, 22.0)]
                } else {
                    [dice.between(-17.0, 18.0), dice.between(-16.0, 23.0)]
                };
                if (next[0] - last[0]).abs() + (next[1] - last[1]).abs() > 16.0 {
                    break;
                }
            }
            if is_last {
                next = [0.0; 2];
            }
            let reach = if is_last || looks_at_us {
                0.0
            } else {
                dice.between(-0.02, 0.05)
            };
            looks.push(Look {
                at,
                takes,
                nod: next[0],
                turn: next[1],
                reach,
            });
            // Many birds blink while they turn the head.
            if dice.roll() < 0.4 {
                blinks.push(at);
            }
            if is_last {
                break;
            }
            last = next;
            at += takes + calmer * dice.between(HOLD[0], HOLD[1]);
        }
        if blinks.is_empty() {
            blinks.push(dice.between(0.2, 0.8) * seconds);
        }
        let flicks = if dice.roll() < 0.35 {
            let at = dice.between(0.2, 0.7) * seconds;
            vec![at, at + 0.9 * FLICK]
        } else {
            vec![dice.between(0.1, 0.8) * seconds]
        };
        let stays = dice.between(STAYS[0], STAYS[1]).min(0.4 * seconds);
        let shifts = dice.between(0.0, (seconds - stays - SHIFT).max(0.0));
        let side = if dice.roll() < 0.5 { -1.0 } else { 1.0 };
        let turns = rig.head.is_some() && moves.nod.max(moves.look) > 0.0;
        if turns {
            let [least, most] = HOLD.map(|hold| calmer * hold);
            let so = format!("Looks somewhere else every {least:.1} to {most:.1} seconds");
            reasons.push(Reason::new("No two birds are alike", Source::Chance, so));
        }
        if turns && looks_at_us {
            let so = "Turns its head to both sides";
            reasons.push(Reason::new("Looks at the camera", Source::Photo, so));
        }
        if rig.is_cut {
            let so = "Its body doesn't move, so that the edge stays straight";
            let known = "Cut off by the edge of the photo";
            reasons.push(Reason::new(known, Source::Photo, so));
        }
        if !rig.is_flying && rig.tail.is_some() && moves.tail > 0.0 {
            let (from, so) = (rig.source(Joint::TailTip), "Flicks it now and then");
            reasons.push(Reason::new("Tail found", from, so));
        }
        if rig.flaps && moves.wings == 0.0 {
            let known = "Motion of wings switched off";
            reasons.push(Reason::new(known, Source::Person, "Glides"));
        }
        let rhythm = (rig.flaps && moves.wings > 0.0).then(|| {
            let (_, reason) = rig.pace();
            let rhythm = Rhythm::of(rig).in_loop(seconds);
            let (rate, row, glide) = (rhythm.beats, rhythm.row, rhythm.glide);
            let so = if glide > 0.0 {
                format!("Beats its wings {row:.0} times, {rate:.1} a second, and glides for {glide:.1} seconds")
            } else {
                format!("Beats its wings {rate:.1} times a second")
            };
            reasons.push(Reason { so, ..reason });
            rhythm
        });
        Self {
            reasons,
            seconds,
            begins: dice.roll() * seconds,
            moves,
            looks,
            blinks,
            flicks,
            hops: vec![dice.between(0.15, 0.75) * seconds],
            breaths: dice.between(BREATHS[0], BREATHS[1]),
            shift: (
                [shifts, shifts + stays],
                side * dice.between(LEAN[0], LEAN[1]),
            ),
            phase: dice.roll(),
            is_flying: rig.is_flying,
            rhythm,
            is_cut: rig.is_cut,
        }
    }

    pub fn pose(&self, time: f32) -> Pose {
        let time = (time + self.begins).rem_euclid(self.seconds);
        let moves = &self.moves;
        let mut pose = Pose::default();
        let mut before = Look {
            at: 0.0,
            takes: 1.0,
            nod: 0.0,
            turn: 0.0,
            reach: 0.0,
        };
        for look in &self.looks {
            let share = smooth((time - look.at) / look.takes);
            let between = |a: f32, b: f32| a + (b - a) * share;
            pose.nod = between(before.nod, look.nod);
            pose.turn = between(before.turn, look.turn);
            pose.reach = between(before.reach, look.reach);
            if share < 1.0 {
                break;
            }
            before = *look;
        }
        // Birds in flight hold the head still.
        let still = if self.is_flying { 0.4 } else { 1.0 };
        pose.nod *= still * moves.nod;
        pose.reach *= still * moves.nod;
        pose.turn *= still * moves.look;
        // The body follows a little.
        pose.lean = 0.12 * pose.nod;

        let whole = |per_second: f32| (per_second * self.seconds).round().max(1.0) / self.seconds;
        let breaths = (time * whole(self.breaths) + self.phase) * std::f32::consts::TAU;
        pose.breath = 0.012 * moves.breathe * libm::sinf(breaths);

        let part = |starts: &[f32], takes: f32| {
            let mut parts = starts.iter().map(|start| (time - start) / takes);
            parts.rfind(|part| (0.0..1.0).contains(part))
        };
        if moves.blink > 0.0 {
            // An eye closes faster than it opens.
            pose.blink = part(&self.blinks, BLINK).map_or(0.0, |part| match part < 0.35 {
                true => smooth(part / 0.35),
                false => smooth((1.0 - part) / 0.45),
            });
        }
        if !self.is_flying {
            let ([there, back], lean) = self.shift;
            let share = smooth((time - there) / SHIFT) - smooth((time - back) / SHIFT);
            pose.lean += lean * share * moves.breathe;
            pose.tail = part(&self.flicks, FLICK).map_or(0.0, |part| match part < 0.25 {
                true => 11.0 * smooth(part / 0.25),
                false => 11.0 * smooth((1.0 - part) / 0.75),
            }) * moves.tail;
            if let Some(part) = part(&self.hops, HOP).filter(|_| moves.hop > 0.0) {
                hop(&mut pose, part, moves.hop);
            }
        } else if let Some(rhythm) = self.rhythm {
            let count = time * rhythm.beats + self.phase * rhythm.round();
            rhythm.flap(count, moves.wings, &mut pose);
        }
        if self.is_cut {
            (pose.lean, pose.crouch, pose.hop) = (0.0, 0.0, 0.0);
        }
        pose
    }
}

/// Down, up in an arc, and down again when it lands.
fn hop(pose: &mut Pose, part: f32, height: f32) {
    const PUSH: f32 = 0.28;
    const LAND: f32 = 0.72;
    if part < PUSH {
        pose.crouch += 0.07
            * height
            * smooth(part / (0.6 * PUSH))
            * (1.0 - smooth((part - 0.6 * PUSH) / (0.4 * PUSH)));
    } else if part < LAND {
        let air = (part - PUSH) / (LAND - PUSH);
        pose.hop += 0.20 * height * 4.0 * air * (1.0 - air);
        pose.lean += 2.0 * height * (1.0 - 2.0 * air);
    } else {
        let after = (part - LAND) / (1.0 - LAND);
        pose.crouch += 0.06 * height * smooth(after / 0.3) * (1.0 - smooth((after - 0.3) / 0.7));
    }
}
