//! What a world is told about a bird, and what a bird does without any input.

use beaker_collage::geometry::{Point, Rect};
use serde::{Deserialize, Serialize};

use crate::go::{steep, turning};
use crate::{side, Begun, Floor, Gesture, Goes, On, State, Surface, STEPS, TURNS};

/// What doesn't change about a bird while the world goes on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bird {
    /// No two birds of a world have the same key. It decides who goes first if nothing else does, and what chance decides for this
    /// bird.
    pub key: u32,
    /// How many lengths a unit of the bird has if it is neither near nor far.
    pub size: f32,
    /// How much larger it is than others at its distance. This is 1, unless somebody has chosen its height.
    pub near: f32,
    /// Half of its length, in units. On the floor, it needs a circle with this radius.
    pub half: f32,
    /// How high it is above its feet when it isn't turned, in units.
    pub high: f32,
    /// How far its bill is in front of its feet when it picks something up, in units. It is negative if the bill is behind them, as
    /// for some birds that are seen from the front.
    pub reach: f32,
    pub travel: Travel,
    pub mind: Mind,
    /// Nobody else eats here, even while the bird is away.
    pub home: Point,
    /// Only for [`Mind::Visits`].
    #[serde(default)]
    pub taste: Taste,
}

/// What decides to which places a visitor comes, and how it gets along with others.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Taste {
    /// How much of its food is of each kind, from 0 to 1, in the order of [`Offer::ALL`](crate::Offer::ALL).
    pub likes: [f32; 5],
    /// How much of its food it finds on the ground or on the water, in bushes, and higher up, from 0 to 1.
    pub heights: [f32; 3],
    pub grams: f32,
    /// Birds with the same number are of the same kind.
    pub kind: u32,
    /// How much it lives in groups, from 0 to 1.
    pub company: f32,
    /// Whether it can hold on to a twig. Otherwise, it can only stand on something flat.
    pub grips: bool,
    /// Whether it goes to perches at all.
    pub sits: bool,
    /// Its feet can't be seen in the photo. It can sit on something, but on the ground it would look as if it sank in.
    pub hides_feet: bool,
    /// How far it reaches below its feet, for example with its tail, in units.
    pub below: f32,
}

/// How a bird gets to another place.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Travel {
    /// It walks, runs or hops. A usual step leads so many units forward, and it takes `rate` of them in a second. Its steps can only
    /// begin to lead elsewhere when one leg is below its body, or while it is in the air. That is so after each whole number of
    /// steps and this `phase`, from 0 to 0.5.
    Walks { step: f32, rate: f32, phase: f32 },
    /// It goes so many units in a second.
    Swims { speed: f32 },
    /// It is always in the air, and only passes over things.
    Flies,
    /// It can't leave its place and only looks, for example because it sits on a branch in its photo.
    Stays,
}

impl Travel {
    pub(crate) fn is_on_feet(&self) -> bool {
        matches!(self, Self::Walks { .. })
    }

    /// Whether the bird can go to another place.
    pub fn moves(&self) -> bool {
        matches!(self, Self::Walks { .. } | Self::Swims { .. })
    }
}

/// What decides for a bird. Each has its own function in `decide.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mind {
    /// It only follows its script.
    Script,
    /// It goes to food, and follows its script if there is none for it.
    Food,
    /// It comes if there is something for it, and leaves again. See `visit.rs`.
    Visits,
}

/// What birds do without any input. It only depends on the time, and is repeated after a while, so animated GIFs can show it, too. It
/// has to [rest](State::rests) in at least one step of this loop, because birds that did something else come back to it then.
pub trait Script {
    /// What the bird with this key does at a step. `None` while it is outside of the picture.
    fn state(&self, key: u32, step: u32) -> Option<State>;

    /// How hard it is to see this bird in a part of the world, from 0 to 1. It depends on the picture behind it, which a world doesn't
    /// know.
    fn faint(&self, _key: u32, _area: &Rect) -> f32 {
        0.0
    }
}

/// The script of a bird in a game without a scene. It rests at home.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Habit {
    pub faces_left: bool,
    /// By how many degrees it is turned in its place.
    pub turn: f32,
    /// Where it goes from time to time, if it can. It turns around there and comes back.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strolls: Option<Point>,
    /// For so many steps, at least one, it rests at home before it goes there again.
    #[serde(default = "usual_rest", skip_serializing_if = "is_usual_rest")]
    pub rests: u32,
    /// It begins to preen on its way home, and is still busy with that when it sets off again.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub preens: bool,
}

fn usual_rest() -> u32 {
    4 * STEPS
}

fn is_usual_rest(rests: &u32) -> bool {
    *rests == usual_rest()
}

impl Default for Habit {
    fn default() -> Self {
        Self {
            faces_left: false,
            turn: 0.0,
            strolls: None,
            rests: usual_rest(),
            preens: false,
        }
    }
}

impl Bird {
    fn new(key: u32, travel: Travel, home: [f32; 2]) -> Self {
        Self {
            key,
            size: 0.1,
            near: 1.0,
            half: 0.8,
            high: 1.2,
            reach: 0.6,
            travel,
            mind: Mind::Food,
            home: Point::new(home[0], home[1]),
            taste: Taste::default(),
        }
    }

    pub fn walks(key: u32, home: [f32; 2]) -> Self {
        let travel = Travel::Walks {
            step: 0.8,
            rate: 1.2,
            phase: 0.0,
        };
        Self::new(key, travel, home)
    }

    pub fn swims(key: u32, home: [f32; 2]) -> Self {
        Self::new(key, Travel::Swims { speed: 0.6 }, home)
    }

    pub fn flies(key: u32, home: [f32; 2]) -> Self {
        Self::new(key, Travel::Flies, home)
    }

    pub fn stays(key: u32, home: [f32; 2]) -> Self {
        Self::new(key, Travel::Stays, home)
    }

    /// How much larger than usual it looks here.
    pub fn near(&self, floor: &Floor, at: Point) -> f32 {
        self.near * floor.sizes.at(at.y)
    }

    /// How many lengths one of its units has here.
    pub fn unit(&self, floor: &Floor, at: Point) -> f32 {
        self.size * self.near(floor, at)
    }

    /// Whether it needs its place on the floor.
    pub(crate) fn is_on_floor(&self, floor: &Floor) -> bool {
        self.travel != Travel::Flies
            && (floor.areas.iter()).any(|area| area.rect.contains(self.home))
    }

    /// Where its feet can be so that nothing of it is outside of the picture, if it isn't turned. In a scene, birds only stand
    /// below the horizon, so there is always room above them.
    pub(crate) fn room(&self, floor: &Floor, at: Point) -> Rect {
        let unit = self.unit(floor, at);
        let size = floor.rect.size();
        let side = (self.half * unit).min(size.x / 2.0);
        let above = if floor.is_paper() {
            self.high * unit
        } else {
            0.0
        };
        Rect {
            left: floor.rect.left + side,
            right: floor.rect.right - side,
            top: floor.rect.top + above.min(size.y),
            bottom: floor.rect.bottom,
        }
    }

    /// Whether this point of the paper is about where the bird is at home, so that nobody could see what lies there.
    pub(crate) fn covers(&self, floor: &Floor, at: Point) -> bool {
        let unit = self.unit(floor, self.home);
        let middle = self.home - Point::new(0.0, self.high / 2.0 * unit);
        let radius = self.half.max(self.high / 2.0) * unit;
        floor.is_paper() && (at - middle).length() < radius
    }

    /// The radius of the circle that it needs here.
    pub(crate) fn radius(&self, floor: &Floor, at: Point) -> f32 {
        self.half * self.unit(floor, at)
    }
}

impl Habit {
    /// What the bird does at a step: it rests at home, goes away, turns around, comes back, and turns around again.
    pub fn state(&self, bird: &Bird, floor: &Floor, step: u32) -> State {
        let home = bird.home;
        let can = |to: &Point| floor.between(&bird.travel, home, *to).is_some();
        let to = self.strolls.filter(can).unwrap_or(home);
        let way = to - home;
        let facing = if self.faces_left { -1.0 } else { 1.0 };
        let first = match bird.travel {
            Travel::Walks { .. } if way.x != 0.0 => way.x.signum(),
            _ => side(way, facing),
        };
        // At most as far with each step as it can go where it is smallest
        let least = bird.unit(floor, home).min(bird.unit(floor, to));
        let (count, seconds) = match bird.travel {
            Travel::Walks { step, rate, .. } => {
                let count = (steep(way, step) / (step * least)).ceil();
                (count, count / (0.7 * rate))
            }
            Travel::Swims { speed } => (0.0, way.length() / (0.5 * speed * least)),
            Travel::Flies | Travel::Stays => (0.0, 0.0),
        };
        let takes = (seconds * STEPS as f32).ceil() as u32;
        let leg = takes + TURNS;
        let long = self.rests + 2 * leg;
        let gone = (step % long).checked_sub(self.rests);
        let (goes_back, moment) = match gone {
            Some(gone) if takes > 0 => (gone >= leg, gone % leg),
            _ => (true, leg),
        };
        let part = moment.min(takes) as f32 / takes.max(1) as f32;
        let (from, to, side) = match goes_back {
            false => (home, to, first),
            true => (to, home, -first),
        };
        let at = match part == 1.0 || takes == 0 {
            true => to,
            false => from + (to - from) * part,
        };
        let (facing, up) = turning(moment.saturating_sub(takes) as f32, [side, -side]);
        let unit = bird.unit(floor, at);
        let surface = floor.areas.iter().find(|area| area.rect.contains(at));
        let goes = match bird.travel {
            Travel::Flies => Goes::Flies {
                beats: 0.0,
                power: 1.0,
                climb: Some(0.0),
                roll: 0.0,
            },
            _ if takes == 0 || part == 1.0 => match bird.travel {
                Travel::Walks { .. } => Goes::STANDS,
                _ => Goes::Stays,
            },
            Travel::Walks { step, .. } => {
                let stride = (to - from) / (count * step * unit);
                Goes::Walks {
                    steps: count * part,
                    pace: 1.0,
                    stride: Point::new(side * stride.x, stride.y),
                }
            }
            _ => Goes::Swims {
                strokes: 0.0,
                pace: 1.0,
                speed: (to - from).x / seconds,
            },
        };
        let preens = Begun {
            gesture: Gesture::Preen,
            since: ((step + takes / 2) % long) as f32 / STEPS as f32,
            long: (self.rests + takes) as f32 / STEPS as f32,
            ease: [0.5; 2],
        };
        let begun = (self.preens && takes > 0 && preens.since < preens.long).then_some(preens);
        State {
            facing,
            up,
            turn: self.turn,
            begun: begun.into_iter().collect(),
            on: match (bird.travel, surface.map(|area| area.surface)) {
                (Travel::Flies, _) => On::Air,
                (Travel::Stays, _) => On::Perch(None),
                (_, Some(Surface::Water)) => On::Water,
                (_, Some(Surface::Shallows)) => On::Shallows,
                (_, Some(Surface::Paper)) => On::Paper,
                _ => On::Ground,
            },
            goes,
            clock: step as f32 / STEPS as f32,
            ..State::new(at, bird.near(floor, at))
        }
    }
}
