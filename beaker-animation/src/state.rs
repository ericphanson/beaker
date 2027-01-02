//! What a bird does at a moment, in plain numbers: where it is, how it gets around, and which small movements it has begun. The
//! script of a [`Scene`](crate::Scene) makes a [`State`] for each moment of its loop, and the body of a bird shows what it
//! looks like then. The body doesn't know who has made the state, so a simulation can move the birds in the same way.
//!
//! Places are in lengths. The height of what a scene shows is one length, its upper left corner is the origin, and y grows
//! downward. Only the [`Camera`] knows how many pixels that is. What belongs to the body of a bird, such as how far it is above the
//! ground, is in units of this bird, see [`Bird::unit`](beaker_collage::Bird::unit).

use beaker_collage::geometry::Point;
use serde::{Deserialize, Serialize};

use crate::skin::soft;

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
    /// How far its head nods and turns while it looks nowhere in particular, in degrees, as in [`Pose`](crate::Pose).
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

/// What is below a bird.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum On {
    Ground,
    /// It stands on the ground in shallow water.
    Shallows,
    Water,
    /// Something to sit on, by its position in [`Scene::perches`](crate::Scene::perches). `None` if somebody has placed the bird where
    /// nothing can be seen.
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
    /// It walks, runs or hops. After a whole number of `steps`, it stands on both feet. Its feet don't slide if its place moves by
    /// the length of its step with each of them, and evenly in between. `pace` is its speed compared with the usual one, from 0
    /// to 1.
    Walks { steps: f32, pace: f32 },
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
    /// It lands in a place, in which it arrives when `since` is 0. After that, it settles. It has come down at an angle of `climb`.
    Lands { since: f32, climb: f32, to: Point },
}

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

impl Begun {
    /// How much of the movement can be seen, from 0 to 1.
    pub(crate) fn share(&self) -> f32 {
        let [first, last] = self.ease;
        soft(self.since / first) * (1.0 - soft((self.since - self.long + last) / last))
    }
}

/// A small movement. Angles are in degrees and lengths in units, as in [`Pose`](crate::Pose).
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

/// What turns places into points of a canvas.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera {
    /// The place in the upper left corner of the canvas.
    pub corner: Point,
    /// How many pixels one length has.
    pub scale: f32,
}

impl Camera {
    /// Shows one length from the upper to the lower edge of a canvas that is so many pixels high.
    pub fn new(height: f32) -> Self {
        Self {
            corner: Point::default(),
            scale: height,
        }
    }

    pub fn to_canvas(&self, place: Point) -> Point {
        (place - self.corner) * self.scale
    }

    pub fn to_place(&self, at: Point) -> Point {
        self.corner + at / self.scale
    }
}
