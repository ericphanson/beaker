//! What a bird does at a moment, in plain numbers: where it is, how it gets around, and which small movements it has begun. The
//! script of a scene makes a [`State`] for each moment of its loop, and a [`World`](crate::World) makes the next one from the last
//! one. Whoever draws a bird doesn't know who has made its state.
//!
//! Places are in lengths. The height of what a scene shows is one length, its upper left corner is the origin, and y grows
//! downward. What belongs to the body of a bird, such as how far it is above the ground, is in units of this bird, see
//! [`Bird::unit`](beaker_collage::Bird::unit).

use beaker_collage::geometry::Point;
use serde::{Deserialize, Serialize};

use crate::STEPS;

/// What a bird does at a moment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct State {
    /// The place on the ground, on the water or on the perch below it. A bird that has nothing below it is in this place itself.
    pub at: Point,
    /// How far it is above that place, in units of the bird. What its steps and hops add to that isn't included.
    pub up: f32,
    /// How many times as large as usual it looks because of its distance.
    pub near: f32,
    /// The side to which it looks, from -1 (left) to 1 (right). In between, it is turning around.
    pub facing: f32,
    /// By how many degrees it is turned clockwise, like a bird in a ring that looks at its middle.
    pub turn: f32,
    pub on: On,
    pub goes: Goes,
    /// How many seconds have passed for it. What a body always does depends on that, for example its breath.
    pub clock: f32,
    /// How far its head nods and turns while it looks nowhere in particular, in degrees.
    pub head: [f32; 2],
    /// The small movements that have begun and aren't over yet, in the order in which they are applied.
    pub begun: Vec<Begun>,
}

impl State {
    /// A bird that does nothing in its place.
    pub fn new(at: Point, near: f32) -> Self {
        Self {
            at,
            up: 0.0,
            near,
            facing: 1.0,
            turn: 0.0,
            on: On::Air,
            goes: Goes::Stays,
            clock: 0.0,
            head: [0.0; 2],
            begun: Vec::new(),
        }
    }

    /// The place to which the bird belongs: where it is, where it comes from while it flies away, and where it lands.
    pub fn home(&self) -> Point {
        match self.goes {
            Goes::Leaves { from: home, .. } | Goes::Lands { to: home, .. } => home,
            _ => self.at,
        }
    }
}

impl State {
    /// Whether it stays in its place, or only drifts on the water without paddling. What its head does there doesn't matter.
    pub(crate) fn stays(&self) -> bool {
        let stays = match self.goes {
            Goes::Stays => true,
            Goes::Walks { pace, .. } | Goes::Swims { pace, .. } => pace == 0.0,
            _ => false,
        };
        let hops = |one: &Begun| one.gesture == Gesture::HopAside;
        stays && !self.begun.iter().any(hops)
    }

    /// The same for one that doesn't turn around either. This is when a bird can come back to its script.
    pub fn rests(&self) -> bool {
        self.stays() && self.is_level()
    }

    /// Whether it stands or swims, and looks to one side.
    pub(crate) fn is_level(&self) -> bool {
        let is_away = matches!(
            self.goes,
            Goes::Leaves { .. } | Goes::Darts { .. } | Goes::Lands { .. }
        );
        !is_away && self.up == 0.0 && self.facing.abs() == 1.0
    }

    /// Whether none of its small movements has to end before it does something else.
    pub fn is_quiet(&self) -> bool {
        self.begun.iter().all(|begun| begun.gesture.is_slight())
    }

    /// A part of a step later, if this is the next state. Films have moments between two steps of a world.
    pub fn between(&self, next: &Self, part: f32) -> Self {
        let mix = |a: f32, b: f32| a + (b - a) * part;
        let goes = match (self.goes, next.goes) {
            (
                Goes::Walks {
                    steps,
                    pace,
                    stride,
                },
                Goes::Walks {
                    steps: to,
                    pace: later,
                    stride: next,
                },
            ) if steps <= to => Goes::Walks {
                steps: mix(steps, to),
                pace: mix(pace, later),
                stride: if steps == 0.0 { next } else { stride },
            },
            (
                Goes::Darts { way, level },
                Goes::Darts {
                    way: next,
                    level: later,
                },
            ) => Goes::Darts {
                way: way + (next - way) * part,
                level: mix(level, later),
            },
            (goes, _) => goes,
        };
        let whole = 1.0 / STEPS as f32;
        let after = |begun: &Begun, seconds: f32| Begun {
            since: begun.since + seconds,
            ..*begun
        };
        // Some movements end during the step, and others begin.
        let ends = self
            .begun
            .iter()
            .filter(|one| one.since + whole >= one.long);
        let ends = ends.map(|one| after(one, part * whole));
        let begun = next
            .begun
            .iter()
            .map(|one| after(one, (part - 1.0) * whole));
        let begun = ends
            .chain(begun)
            .filter(|one| (0.0..one.long).contains(&one.since));
        Self {
            at: self.at + (next.at - self.at) * part,
            up: mix(self.up, next.up),
            near: mix(self.near, next.near),
            facing: mix(self.facing, next.facing),
            turn: mix(self.turn, next.turn),
            on: self.on,
            goes,
            clock: self.clock + part * whole,
            head: [0, 1].map(|k| mix(self.head[k], next.head[k])),
            begun: begun.collect(),
        }
    }
}

/// What is below a bird.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum On {
    Ground,
    /// It stands on the ground in shallow water.
    Shallows,
    Water,
    /// Something to sit on, by its position in the list of the scene. `None` if somebody has placed the bird where nothing can be
    /// seen.
    Perch(Option<usize>),
    /// Nothing. It is always in the air.
    Air,
    /// The paper of a collage. The bird stays there as if it were glued to it, wherever that is.
    Paper,
}

/// How a bird gets around.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Goes {
    /// It stays in its place, as in its photo.
    Stays,
    /// It walks, runs or hops. After a whole number of `steps`, it stands on both feet. `pace` is its speed compared with the usual
    /// one, from 0 to 1. `stride` is where a step leads, compared with the length of a usual one: to where the bird looks, and
    /// down in the picture. The feet don't slide if the place of the bird moves by that much with each step, and evenly in between.
    Walks {
        steps: f32,
        pace: f32,
        stride: Point,
    },
    /// It swims somewhere. `strokes` counts those of its feet, and `pace` says how strong they are, from 0 to 1. `speed` is how far
    /// it comes to the right in a second, in lengths.
    Swims { strokes: f32, pace: f32, speed: f32 },
    /// It is in the air. `beats` counts those of its wings, and `power` is 1 while they beat and 0 while it glides. `climb` is how
    /// steeply its way leads up, in degrees, and `None` if it stays in one place or comes toward the viewer. `roll` is by how
    /// many degrees it leans to the right.
    Flies {
        beats: f32,
        power: f32,
        climb: Option<f32>,
        roll: f32,
    },
    /// It flies away from a place where it was. `since` counts the seconds from the leap. Before that, it is negative, and the bird
    /// crouches. `climb` is how steeply it climbs in the end, in degrees.
    Leaves { since: f32, climb: f32, from: Point },
    /// It is in the air in the photo in which it sits, because there is no other one. `way` is how far it comes in a second, in
    /// lengths. `level` is how much its body points along its way, from 0 to 1, and not as in its place.
    Darts { way: Point, level: f32 },
    /// It lands in a place, in which it arrives when `since` is 0. After that, it settles. It has come down at an angle of `climb`.
    Lands { since: f32, climb: f32, to: Point },
}

impl Goes {
    /// It stands on both feet.
    pub const STANDS: Self = Self::Walks {
        steps: 0.0,
        pace: 0.0,
        stride: USUAL,
    };
}

/// The [`stride`](Goes::Walks::stride) of a bird that goes straight to where it looks.
pub const USUAL: Point = Point::new(1.0, 0.0);

/// A small movement that a bird has begun.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Begun {
    pub gesture: Gesture,
    /// How many seconds ago it has begun, and how long it takes.
    pub since: f32,
    pub long: f32,
    /// How much of that time the beginning and the end take.
    pub ease: [f32; 2],
}

/// A small movement. Angles are in degrees and lengths in units.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Gesture {
    Look {
        nod: f32,
        turn: f32,
        reach: f32,
    },
    /// It looks up at something in the air, whatever its head does otherwise.
    Glance {
        nod: f32,
        turn: f32,
    },
    Preen,
    /// It picks at the ground this many times.
    Peck(f32),
    /// It bends down until its bill is on the ground, and picks something up this many times.
    Eat(f32),
    /// It flicks its tail.
    Flick,
    Hop,
    /// One hop on its way to another place. [`State::at`] has the way.
    HopAside,
    /// It beats its wings `count` times, `rate` times in a second.
    Beat {
        rate: f32,
        count: f32,
    },
    /// It shifts its weight and leans this far.
    Lean(f32),
    Blink,
}

impl Gesture {
    /// Whether a bird can also do it on its way.
    pub(crate) fn is_slight(self) -> bool {
        matches!(self, Self::Blink | Self::Flick)
    }
}
