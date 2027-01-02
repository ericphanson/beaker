//! The state of a world, and what happens in one step.

use beaker_collage::geometry::Point;
use serde::{Deserialize, Serialize};

use crate::{side, Bird, Floor, Input, Pose, Reason, STEPS, TURN};

/// A bird looks at the person who tapped it for so many steps.
const LOOK: u32 = 3 * STEPS / 2;

/// Everything that decides how a world goes on. It can be cloned or saved at any step to go back there later.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct World {
    pub floor: Floor,
    pub seed: u32,
    /// How many steps there have been.
    pub step: u32,
    /// In any order. No rule may depend on it.
    pub birds: Vec<Actor>,
    pub things: Vec<Thing>,
    /// How many things have been put down so far. The next one gets this number as its key.
    pub put: u32,
}

/// A bird in a world.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Actor {
    pub bird: Bird,
    pub state: State,
}

/// What changes about a bird. This is also what a program needs to draw it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct State {
    pub pose: Pose,
    pub doing: Doing,
    /// Why it does that.
    pub why: Reason,
    /// For so many more steps, it stands still and looks at the person who tapped it.
    pub looks: u32,
    /// How many seeds it has eaten.
    pub eaten: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Doing {
    /// It follows its script, or is on the way back to it.
    Script,
    /// It goes to a thing, and eats it as soon as it stands at `spot`, which nobody else uses in the meantime.
    Eat {
        thing: u32,
        spot: Point,
        /// How many more steps it will eat once it is there.
        left: u32,
    },
}

/// Something in the world that isn't a bird.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Thing {
    pub key: u32,
    pub at: Point,
    pub offers: Offer,
}

/// The need of a bird that a thing meets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Offer {
    /// Enough for one bird. The thing is gone afterwards.
    Food,
}

impl World {
    pub fn new(floor: Floor, birds: Vec<Bird>, seed: u32) -> Self {
        let actor = |bird: Bird| {
            let state = State {
                pose: bird.scripted(&floor, 0),
                doing: Doing::Script,
                why: Reason::Script,
                looks: 0,
                eaten: 0,
            };
            Actor { bird, state }
        };
        Self {
            birds: birds.into_iter().map(actor).collect(),
            floor,
            seed,
            step: 0,
            things: Vec::new(),
            put: 0,
        }
    }

    /// Goes on by 1/30 s, after these inputs. All birds decide and move at the same time: each new state only depends on the states
    /// before the step.
    pub fn step(&mut self, inputs: &[Input]) {
        for input in inputs {
            self.take(*input);
        }
        let decided = self.decide();
        let next = self.birds.iter().zip(decided);
        let next = Vec::from_iter(next.map(|(actor, (doing, why))| self.act(actor, doing, why)));
        for (actor, state) in self.birds.iter_mut().zip(next) {
            actor.state = state;
            if let Doing::Eat { thing, left: 0, .. } = actor.state.doing {
                self.things.retain(|other| other.key != thing);
                actor.state.eaten += 1;
                actor.state.doing = Doing::Script;
                actor.state.why = Reason::Script;
            }
        }
        self.step += 1;
    }

    fn take(&mut self, input: Input) {
        match input {
            Input::Food(at) if self.floor.rect.contains(at) => {
                self.things.push(Thing {
                    key: self.put,
                    at,
                    offers: Offer::Food,
                });
                self.put += 1;
            }
            Input::Tap(key) => {
                let tapped = self.birds.iter_mut().filter(|actor| actor.bird.key == key);
                tapped.for_each(|actor| actor.state.looks = LOOK);
            }
            Input::Food(_) => {}
        }
    }

    /// The state of a bird after this step, in which it does `doing`.
    fn act(&self, actor: &Actor, doing: Doing, why: Reason) -> State {
        let before = &actor.state;
        let mut state = State {
            doing,
            why,
            ..before.clone()
        };
        if before.looks > 0 {
            // It may finish its turn, but doesn't walk or eat
            state.looks -= 1;
            state.pose.facing = turned(
                before.pose.facing,
                side(Point::default(), before.pose.facing),
            );
            return state;
        }
        let goal = match doing {
            Doing::Script => actor.bird.scripted(&self.floor, self.step + 1),
            Doing::Eat { thing, spot, .. } => {
                let food = self.things.iter().find(|other| other.key == thing);
                let ahead = food.map_or(Point::default(), |food| food.at - spot);
                Pose {
                    at: spot,
                    facing: side(ahead, before.pose.facing),
                }
            }
        };
        state.pose = self.toward(actor, goal);
        if let (Doing::Eat { left, .. }, true) = (&mut state.doing, before.pose == goal) {
            *left -= 1;
        }
        state
    }

    /// Moves a bird by one step toward a pose. It first turns around if it has to, and then goes.
    fn toward(&self, actor: &Actor, goal: Pose) -> Pose {
        let pose = actor.state.pose;
        let way = goal.at - pose.at;
        let stride = actor.bird.stride(&self.floor, pose.at);
        let near = way.length() <= stride;
        let to = if near {
            goal.facing
        } else {
            side(way, pose.facing)
        };
        let facing = turned(pose.facing, to);
        if near && facing == goal.facing {
            return goal;
        }
        if near || facing != to {
            return Pose { facing, ..pose };
        }
        let ahead = way.unit();
        let ahead = (ahead + self.sideways(actor, ahead)).unit();
        let mut at = pose.at + ahead * stride;
        // Both ends of the way are in the same area, so the nearest point in it is not farther from the goal
        if let Some(area) = self.floor.between(actor.bird.way, pose.at, goal.at) {
            at.x = at.x.clamp(area.left, area.right);
            at.y = at.y.clamp(area.top, area.bottom);
        }
        Pose { at, facing }
    }

    /// Where a bird that goes this way swerves, to pass the nearest bird that is in its way on the left. Since it always goes forward
    /// faster than sideways, it gets closer to its goal in each step, however crowded it is.
    fn sideways(&self, actor: &Actor, ahead: Point) -> Point {
        let (bird, at) = (&actor.bird, actor.state.pose.at);
        let right = Point::new(-ahead.y, ahead.x);
        let others = self.birds.iter().filter(|other| other.bird.key != bird.key);
        let in_way = others.filter_map(|other| {
            let to = other.state.pose.at - at;
            let room =
                bird.radius(&self.floor, at) + other.bird.radius(&self.floor, other.state.pose.at);
            let (far, beside) = (to.dot(ahead), to.dot(right));
            let close = (0.0..2.0 * room).contains(&far) && beside.abs() < room;
            close.then_some((far, other.bird.key, beside))
        });
        let nearest = in_way.min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        nearest.map_or(Point::default(), |(_, _, beside)| {
            right * if beside < 0.0 { SWERVE } else { -SWERVE }
        })
    }
}

/// How far a bird moves sideways while it goes forward by 1. Less than 1, see [`World::sideways`].
const SWERVE: f32 = 0.75;

/// The direction after one step of a bird that turns to this side.
fn turned(facing: f32, side: f32) -> f32 {
    facing + (side - facing).clamp(-TURN, TURN)
}
