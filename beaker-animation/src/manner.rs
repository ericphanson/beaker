//! How a body moves in its place: what it always does, such as breathing, and what each small movement looks like. When a movement
//! begins is decided elsewhere, see [`idle`](crate::idle).

use beaker_collage::geometry::Dice;
use serde::{Deserialize, Serialize};

use crate::gif;
use crate::skin::{smooth, soft, Pose};
use crate::state::{share, Begun, Gesture};

const TAU: f32 = std::f32::consts::TAU;
/// Breaths per second, and how much wider and narrower the chest gets.
const BREATHS: [f32; 2] = [0.27, 0.38];
const BREATH: f32 = 0.03;
/// How a bird sways over its feet while it does nothing else, and how its tail goes up and down. Each of these waves takes about so
/// many seconds, and goes so many degrees to each side.
const SWAYS: [[f32; 2]; 3] = [[9.0, 0.5], [5.5, 0.35], [3.4, 0.2]];
const TAIL: [[f32; 2]; 2] = [[6.5, 0.6], [2.9, 0.5]];
/// How much the strongest gust makes it lean, and how much that lifts its tail, in degrees.
const GUST: [f32; 2] = [0.9, 2.0];
/// How many beats it takes until the wings have left the pose of the photo and beat fully, and until they are in it again.
pub(crate) const SPREADS: f32 = 0.5;
pub(crate) const FLICK: f32 = 0.55;
pub(crate) const HOP: f32 = 0.62;
pub(crate) const BLINK: f32 = 0.24;
/// How high a bird hops on its way to another place, compared with a hop on the spot.
const ASIDE: f32 = 0.6;
/// When a bird leaves the ground in a hop, and when it lands.
const PUSH: f32 = 0.28;
const LAND: f32 = 0.72;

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

/// A wave that never stops: how often it goes to and fro in a second, and which part of it is over at the beginning.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Wave {
    pub rate: f32,
    pub begins: f32,
}

impl Wave {
    /// From -1 to 1.
    pub fn at(&self, clock: f32) -> f32 {
        libm::sinf((self.rate * clock + self.begins) * TAU)
    }
}

/// How the body of a bird picks something up.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Picks {
    /// The pose in which it eats.
    pub down: Pose,
    /// Which part of the way it comes up between two picks.
    pub rises: f32,
    /// If it only picks at the ground now and then, it goes less far down.
    pub pecks: Pose,
}

#[derive(Debug, Clone)]
pub(crate) struct Manner {
    /// How much of each motion it shows.
    moves: Moves,
    breath: Wave,
    sways: [Wave; SWAYS.len()],
    tail: [Wave; TAIL.len()],
    /// Whether it breathes and sways in steps.
    steps: bool,
    /// The edge of its photo cuts it off there, and that edge must not move. So it neither leans nor crouches nor hops.
    pub is_cut: bool,
}

impl Manner {
    /// All waves fit into a loop that takes `long`.
    pub fn new(long: f32, moves: Moves, dice: &mut Dice) -> Self {
        let breaths = (dice.between(BREATHS[0], BREATHS[1]) * long).round();
        let breath = Wave {
            rate: breaths.max(1.0) / long,
            begins: dice.roll(),
        };
        let mut wave = |[takes, _]: [f32; 2]| {
            let times = (long / takes * dice.between(0.85, 1.15)).round();
            Wave {
                rate: times.max(1.0) / long,
                begins: dice.roll(),
            }
        };
        Self {
            moves,
            breath,
            sways: SWAYS.map(&mut wave),
            tail: TAIL.map(&mut wave),
            steps: false,
            is_cut: false,
        }
    }

    /// For a GIF, see [`gif::step`]. What it does now and then stays as it is.
    pub fn in_steps(&mut self) {
        self.steps = true;
    }

    /// The moment whose small movements it shows at this one.
    pub fn step(&self, time: f32) -> f32 {
        match self.steps {
            true => gif::step(time),
            false => time,
        }
    }

    /// The wind pushes it a little, and lifts its tail. `wind` is as in [`Wind::at`](crate::Wind::at), and `forward` is 1 if it
    /// comes from behind, -1 if it comes from the front, and between them while the bird turns around.
    pub fn lean_with(&self, wind: f32, forward: f32, pose: &mut Pose) {
        let wind = wind.clamp(-2.0, 2.0);
        pose.lean += GUST[0] * wind * forward * self.moves.breathe;
        pose.tail += GUST[1] * wind * self.moves.tail;
    }

    /// `clock`, `head` and `begun` are as in [`State`](crate::State).
    pub fn pose(&self, clock: f32, head: [f32; 2], begun: &[Begun]) -> Pose {
        let moves = &self.moves;
        let clock = self.step(clock);
        let sum = |waves: &[Wave], far: &[[f32; 2]]| {
            let waves = waves.iter().zip(far);
            waves
                .map(|(wave, [_, far])| far * wave.at(clock))
                .sum::<f32>()
        };
        let mut pose = Pose {
            lean: sum(&self.sways, &SWAYS) * moves.breathe,
            tail: sum(&self.tail, &TAIL) * moves.tail,
            breath: BREATH * moves.breathe * self.breath.at(clock),
            nod: head[0] * moves.nod,
            turn: head[1] * moves.look,
            ..Pose::default()
        };
        for one in begun {
            self.add(one, &mut pose);
        }
        if self.is_cut {
            (pose.lean, pose.crouch, pose.hop) = (0.0, 0.0, 0.0);
        }
        pose
    }

    /// What a bird that picks something up in this way adds to its pose.
    pub fn picks(&self, picks: &Picks, begun: &[Begun]) -> Pose {
        if self.is_cut {
            return Pose::STILL;
        }
        let poses = begun.iter().map(|one| match one.gesture {
            Gesture::Eat(times) => {
                let up = libm::sinf(one.since / one.long * times * std::f32::consts::PI);
                let down = share(one) * (1.0 - picks.rises * up * up);
                picks.down.times(down)
            }
            Gesture::Peck(times) => {
                let part = (one.since / one.long * times).fract();
                let down = soft(part / 0.4) * (1.0 - soft((part - 0.55) / 0.45));
                picks.pecks.times(down * self.moves.nod)
            }
            _ => Pose::STILL,
        });
        poses.fold(Pose::STILL, |sum, pose| sum.plus(&pose))
    }

    fn add(&self, begun: &Begun, pose: &mut Pose) {
        let moves = &self.moves;
        let (since, share) = (begun.since, share(begun));
        match begun.gesture {
            Gesture::Look { nod, turn, reach } => {
                pose.nod += nod * share * moves.nod;
                pose.reach += reach * share * moves.nod;
                pose.turn += turn * share * moves.look;
                // The body follows a little.
                pose.lean += 0.1 * nod * share * moves.nod;
            }
            Gesture::Glance { nod, turn } => {
                let to = |from: f32, to: f32| from + (to - from) * share;
                pose.nod = to(pose.nod, nod * moves.nod);
                pose.turn = to(pose.turn, turn * moves.look);
                pose.reach = to(pose.reach, 0.03 * moves.nod);
                pose.lean = to(pose.lean, -1.5 * moves.nod);
            }
            Gesture::Preen => {
                // Small movements of the bill, a few at a time.
                let busy = soft(1.5 * libm::sinf(since * 0.45 * TAU) + 0.7);
                let share = share * moves.nod;
                pose.nod += share * (21.0 + 2.0 * busy * libm::sinf(since * 1.3 * TAU));
                pose.turn += 7.0 * share;
                pose.reach -= 0.025 * share;
            }
            // How it does that depends on its body, see `picks`.
            Gesture::Peck(_) | Gesture::Eat(_) => {}
            Gesture::Flick => pose.tail += 7.0 * flick(since / FLICK) * moves.tail,
            Gesture::Hop => hop(pose, since / HOP, moves.hop),
            Gesture::HopAside => hop(pose, since / HOP, ASIDE),
            Gesture::Beat { rate, count } => {
                let (over, rest) = (since * rate, count + SPREADS - since * rate);
                // They get faster at first, and slower at the end.
                let late = |count: f32| {
                    let left = (SPREADS - count).max(0.0);
                    left * left / (2.0 * SPREADS)
                };
                let turns = over - SPREADS / 2.0 + late(over) - late(rest);
                let share = soft(over / SPREADS) * soft(rest / SPREADS);
                pose.flap(turns, moves.wings * share);
            }
            Gesture::Lean(far) => {
                let share = share * moves.breathe;
                pose.lean += far * share;
                pose.crouch += 0.014 * share;
            }
            Gesture::Blink if moves.blink > 0.0 => {
                let part = since / BLINK;
                let shut = match part < 0.35 {
                    // An eye closes faster than it opens.
                    true => smooth(part / 0.35),
                    false => smooth((1.0 - part) / 0.45),
                };
                pose.blink = pose.blink.max(shut);
            }
            Gesture::Blink => {}
        }
    }
}

pub(crate) fn flick(part: f32) -> f32 {
    match part < 0.3 {
        true => soft(part / 0.3),
        false => soft((1.0 - part) / 0.7),
    }
}

/// How much of its way through the air is over, a part of a hop after its beginning.
pub(crate) fn in_the_air(part: f32) -> f32 {
    ((part - PUSH) / (LAND - PUSH)).clamp(0.0, 1.0)
}

/// Down, up in an arc, and down again when it lands.
pub(crate) fn hop(pose: &mut Pose, part: f32, height: f32) {
    if part < PUSH {
        pose.crouch += 0.07
            * height
            * smooth(part / (0.6 * PUSH))
            * (1.0 - smooth((part - 0.6 * PUSH) / (0.4 * PUSH)));
    } else if part < LAND {
        let air = (part - PUSH) / (LAND - PUSH);
        pose.hop += 0.20 * height * 4.0 * air * (1.0 - air);
        pose.lean += 1.5 * height * libm::sinf(air * TAU);
    } else {
        let after = (part - LAND) / (1.0 - LAND);
        pose.crouch += 0.06 * height * smooth(after / 0.3) * (1.0 - smooth((after - 0.3) / 0.7));
    }
}
