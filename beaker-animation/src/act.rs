//! What a bird does in a loop: it looks around with quick turns of the head and holds still in between, blinks, flicks its
//! tail, breathes, and sometimes hops. The same seed always gives the same loop.

use beaker_collage::geometry::Dice;
use serde::{Deserialize, Serialize};

use crate::rig::Rig;
use crate::skin::{smooth, Pose};

/// How long a turn of the head, a blink, a flick of the tail and a hop take, in seconds.
const TURN: [f32; 2] = [0.10, 0.18];
const BLINK: f32 = 0.22;
const FLICK: f32 = 0.42;
const HOP: f32 = 0.62;
/// How long a bird holds its head still, in seconds.
const HOLD: [f32; 2] = [0.45, 1.5];
/// Beats of the wings and breaths per second.
const BEATS: f32 = 2.2;
const BREATHS: f32 = 0.9;

/// How much of each motion a bird shows. 1 is natural, and 0 is none.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Moves {
    pub nod: f32,
    pub look: f32,
    pub blink: f32,
    pub tail: f32,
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
    moves: Moves,
    looks: Vec<Look>,
    blinks: Vec<f32>,
    flicks: Vec<f32>,
    hops: Vec<f32>,
    /// Where in a breath or a beat of the wings the loop begins, from 0 to 1.
    phase: f32,
    is_flying: bool,
    flaps: bool,
    is_cut: bool,
}

impl Act {
    pub fn new(rig: &Rig, moves: Moves, seconds: f32, seed: u64) -> Self {
        let mut dice = Dice::new(seed);
        let looks_at_us = rig.head.is_some_and(|head| head.looks_at_us);
        let (mut looks, mut blinks) = (Vec::new(), Vec::new());
        let mut at = dice.between(0.1, 0.9);
        let mut last = [0.0; 2];
        while rig.head.is_some() && at < seconds - 0.5 {
            let takes = dice.between(TURN[0], TURN[1]);
            let is_last = at + HOLD[1] > seconds - 0.4;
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
            at += takes + dice.between(HOLD[0], HOLD[1]);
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
        Self {
            seconds,
            moves,
            looks,
            blinks,
            flicks,
            hops: vec![dice.between(0.15, 0.75) * seconds],
            phase: dice.roll(),
            is_flying: rig.is_flying,
            flaps: rig.flaps,
            is_cut: rig.is_cut,
        }
    }

    pub fn pose(&self, time: f32) -> Pose {
        let time = time.rem_euclid(self.seconds);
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
        let wave = |per_second: f32, lag: f32| {
            let turns = time * whole(per_second) + self.phase - lag;
            libm::sinf(turns * std::f32::consts::TAU)
        };
        pose.breath = 0.012 * moves.breathe * wave(BREATHS, 0.0);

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
            pose.tail = part(&self.flicks, FLICK).map_or(0.0, |part| match part < 0.25 {
                true => 11.0 * smooth(part / 0.25),
                false => 11.0 * smooth((1.0 - part) / 0.75),
            }) * moves.tail;
            if let Some(part) = part(&self.hops, HOP).filter(|_| moves.hop > 0.0) {
                hop(&mut pose, part, moves.hop);
            }
        } else if self.flaps && moves.wings > 0.0 {
            pose.wings = [wave(BEATS, 0.0), wave(BEATS, 0.13)];
            pose.beat = moves.wings;
            pose.hop = -0.035 * moves.wings * wave(BEATS, 0.05);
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
