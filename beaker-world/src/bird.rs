//! What a world is told about a bird, and what a bird does without any input.

use beaker_collage::geometry::Point;
use serde::{Deserialize, Serialize};

use crate::{Floor, STEPS, TURN};

/// What doesn't change about a bird while the world goes on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bird {
    /// No two birds of a world have the same key. It decides who goes first if nothing else does, and what chance decides for this
    /// bird.
    pub key: u32,
    /// Its length at the lower edge of the floor. On the ground, it needs a circle with this diameter.
    pub size: f32,
    /// How many of its own lengths it moves in a second.
    pub speed: f32,
    pub way: Way,
    pub mind: Mind,
    pub script: Script,
}

/// How a bird moves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Way {
    Walk,
    Hop,
    Swim,
    Fly,
    /// It can't leave its place and only looks, for example because it sits on a branch in its photo.
    Look,
}

/// What decides for a bird. Each has its own function in `decide.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mind {
    /// It only follows its script.
    Script,
    /// It goes to food, and follows its script if there is none for it.
    Food,
}

/// Where a bird stands, and how far it has turned.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Pose {
    pub at: Point,
    /// From -1 (left) to 1 (right). In between, the bird is turning around.
    pub facing: f32,
}

/// What a bird does without any input: a loop that only depends on the time, so animated GIFs can show it, too.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Script {
    /// Nobody else eats here, even while the bird is away.
    pub home: Point,
    /// The side to which it faces at home, unless it strolls to the other side.
    pub faces_left: bool,
    /// Where the bird strolls from time to time, if it can go there. It turns around there and comes back.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stroll: Option<Point>,
}

impl Bird {
    fn new(key: u32, way: Way, speed: f32, home: [f32; 2]) -> Self {
        let script = Script {
            home: Point::new(home[0], home[1]),
            faces_left: false,
            stroll: None,
        };
        Self {
            key,
            size: 1.0,
            speed,
            way,
            mind: Mind::Food,
            script,
        }
    }

    pub fn walks(key: u32, home: [f32; 2]) -> Self {
        Self::new(key, Way::Walk, 1.5, home)
    }

    pub fn hops(key: u32, home: [f32; 2]) -> Self {
        Self::new(key, Way::Hop, 2.0, home)
    }

    pub fn swims(key: u32, home: [f32; 2]) -> Self {
        Self::new(key, Way::Swim, 1.0, home)
    }

    pub fn flies(key: u32, home: [f32; 2]) -> Self {
        Self::new(key, Way::Fly, 4.0, home)
    }

    pub fn looks(key: u32, home: [f32; 2]) -> Self {
        Self::new(key, Way::Look, 0.0, home)
    }

    pub fn strolls(mut self, to: [f32; 2]) -> Self {
        self.script.stroll = Some(Point::new(to[0], to[1]));
        self
    }

    /// The radius of the circle that it needs here.
    pub(crate) fn radius(&self, floor: &Floor, at: Point) -> f32 {
        self.size * floor.scale(at) / 2.0
    }

    /// How far it moves from here in one step.
    pub(crate) fn stride(&self, floor: &Floor, at: Point) -> f32 {
        self.speed * self.size * floor.scale(at) / STEPS as f32
    }

    /// Where its script has it at this step: it rests at home, walks away, turns around, comes back, and turns around again.
    pub fn scripted(&self, floor: &Floor, step: u32) -> Pose {
        let home = self.script.home;
        let can = |to: &Point| floor.between(self.way, home, *to).is_some();
        let to = self.script.stroll.filter(can).unwrap_or(home);
        let side = if self.script.faces_left { -1.0 } else { 1.0 };
        let side = crate::side(to - home, side);
        let rest = Pose {
            at: home,
            facing: side,
        };
        // A bird that comes back later can only catch up with its script if the script is slower than the bird
        let stride = 0.5 * self.stride(floor, home).min(self.stride(floor, to));
        if to == home || stride <= 0.0 {
            return rest;
        }
        let walk = ((to - home).length() / stride).ceil() as u32;
        let turn = (2.0 / TURN) as u32;
        let leg = walk + turn;
        let Some(gone) = (step % (REST + 2 * leg)).checked_sub(REST) else {
            return rest;
        };
        let moment = gone % leg;
        let part = moment.min(walk) as f32 / walk as f32;
        let turned = moment.saturating_sub(walk) as f32 * TURN;
        let (from, to, side) = match gone / leg {
            0 => (home, to, side),
            _ => (to, home, -side),
        };
        Pose {
            at: from + (to - from) * part,
            facing: side * (1.0 - turned),
        }
    }
}

/// So many steps a bird rests at home between two strolls.
const REST: u32 = 4 * STEPS;
