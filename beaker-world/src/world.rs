//! What happens in a world in one step.

use beaker_collage::geometry::Point;
use serde::{Deserialize, Serialize};

use crate::decide::pass;
use crate::{Begun, Bird, Floor, Gesture, Goal, Input, Motion, Reason, Script, State, STEPS};

/// A bird looks at the person who tapped it, and at food, for so many steps.
const LOOK: u32 = 2 * STEPS;
/// So many steps it takes to pick something up, and to stand there for a moment afterwards.
pub const PECK: u32 = STEPS;
const AFTER: u32 = STEPS / 2;

/// Everything that decides how a world goes on, apart from the [`Script`] of its birds. It can be cloned or saved at any step to go
/// back there later.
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
    /// Nobody else sets off before this step, so that the birds don't all come at once.
    pub calm: u32,
}

/// A bird in a world.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Actor {
    pub bird: Bird,
    /// All that somebody needs to draw it. `None` while it is outside of the picture. What follows is only for the world.
    pub state: Option<State>,
    pub doing: Doing,
    pub motion: Motion,
    /// The small movements that it has begun by itself, and not because of its script.
    pub begun: Vec<Begun>,
    /// Why it does that.
    pub why: Reason,
    /// For so many more steps, it stands still and looks at the person who tapped it, or has just eaten.
    pub waits: u32,
    /// How many seeds it has eaten.
    pub eaten: u32,
    /// Things with smaller keys have had its attention already, but it couldn't have them.
    pub knows: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Doing {
    /// It follows its script.
    Script,
    /// It looks somewhere for so many more steps, and otherwise follows its script.
    Look(u32),
    /// It is in the air, and has been flying over a thing for so many steps.
    Pass {
        thing: u32,
        since: u32,
        over: Point,
        speed: f32,
    },
    /// It goes to a thing, and picks it up as soon as it is at `goal`, where nobody else goes in the meantime.
    Eat {
        thing: u32,
        goal: Goal,
        /// For how many more steps it will do that once it is there.
        left: u32,
    },
    /// It goes back to its script.
    Back(Option<Meet>),
}

/// Where a bird comes back to its script, and at which step it is there at the latest. The script rests there then.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Meet {
    pub goal: Goal,
    pub until: u32,
}

/// Something in the world that isn't a bird.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Thing {
    pub key: u32,
    pub at: Point,
    /// The step at which it was put down.
    pub since: u32,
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
    pub fn new(floor: Floor, birds: Vec<Bird>, seed: u32, script: &dyn Script) -> Self {
        let actor = |bird: Bird| Actor {
            state: script.state(bird.key, 0),
            doing: Doing::Script,
            motion: Motion::Free,
            begun: Vec::new(),
            why: Reason::Script,
            waits: 0,
            eaten: 0,
            knows: 0,
            bird,
        };
        Self {
            birds: birds.into_iter().map(actor).collect(),
            floor,
            seed,
            step: 0,
            things: Vec::new(),
            put: 0,
            calm: 0,
        }
    }

    /// Goes on by 1/30 s, after these inputs. All birds decide and move at the same time: each new state only depends on the states
    /// before the step.
    pub fn step(&mut self, inputs: &[Input], script: &dyn Script) {
        for input in inputs {
            self.take(*input);
        }
        self.decide(script);
        let next = self.birds.iter().map(|actor| self.act(actor, script));
        let next = Vec::from_iter(next);
        for (actor, mut next) in self.birds.iter_mut().zip(next) {
            if let Doing::Eat { thing, left: 0, .. } = next.doing {
                self.things.retain(|other| other.key != thing);
                next.eaten += 1;
                next.doing = Doing::Back(None);
                next.why = Reason::Script;
                next.waits = next.waits.max(AFTER);
            }
            *actor = next;
        }
        self.step += 1;
    }

    fn take(&mut self, input: Input) {
        match input {
            Input::Food(at) if self.floor.rect.contains(at) => {
                self.things.push(Thing {
                    key: self.put,
                    at,
                    since: self.step,
                    offers: Offer::Food,
                });
                self.put += 1;
            }
            Input::Tap(key) => {
                let tapped = self.birds.iter_mut().filter(|actor| actor.bird.key == key);
                tapped.for_each(Actor::look_up);
            }
            Input::Food(_) => {}
        }
    }

    /// A bird after this step, in which it does what it has decided.
    fn act(&self, actor: &Actor, script: &dyn Script) -> Actor {
        let bird = &actor.bird;
        let scripted = |step: u32| script.state(bird.key, step);
        let (mut next, now) = (actor.clone(), scripted(self.step + 1));
        let (Some(before), Some(now)) = (&actor.state, now) else {
            // It is outside of the picture
            return Actor {
                state: scripted(self.step + 1),
                doing: Doing::Script,
                motion: Motion::Free,
                ..next
            };
        };
        next.begun.retain_mut(|one| {
            one.since += 1.0 / STEPS as f32;
            one.since < one.long
        });
        let is_done = next.begun.is_empty();
        let mut state = now.clone();
        match &mut next.doing {
            Doing::Script => {
                next.state = Some(now);
                return next;
            }
            Doing::Look(left) => {
                *left = left.saturating_sub(1);
                if *left == 0 && is_done {
                    next.doing = Doing::Script;
                }
                state.begun.extend_from_slice(&next.begun);
                next.state = Some(state);
                return next;
            }
            Doing::Pass {
                thing,
                since,
                over,
                speed,
            } => {
                *since += 1;
                if !pass(&mut state, before.at, *since, *over, *speed) {
                    next.knows = *thing + 1;
                    next.doing = Doing::Script;
                    next.why = Reason::Script;
                }
                next.state = Some(state);
                return next;
            }
            Doing::Eat { .. } | Doing::Back(_) => {}
        }
        // It also blinks and flicks its tail as usual
        state.begun.retain(|one| one.gesture.is_slight());
        (state.at, state.up, state.near) = (before.at, before.up, before.near);
        (state.facing, state.turn, state.goes) = (before.facing, before.turn, before.goes);
        let has_peck = (next.begun.iter()).any(|one| matches!(one.gesture, Gesture::Peck(_)));
        let eats = has_peck && matches!(actor.doing, Doing::Eat { .. });
        let waits = actor.waits > 0 && !eats;
        next.waits -= u32::from(waits && !has_peck);
        let goal = match &mut next.doing {
            _ if waits => None,
            Doing::Eat { goal, .. } => Some(*goal),
            Doing::Back(meet) if bird.travel.is_on_feet() => {
                let is_late = meet.is_some_and(|meet| self.step > meet.until);
                if meet.is_none() || is_late && !now.rests() {
                    *meet = self.meet(actor, script);
                }
                meet.map(|meet| meet.goal)
            }
            _ => {
                // The bird swims along with its script, and the distance between them gets smaller
                let (last, near) =
                    scripted(self.step).map_or((now.at, now.near), |last| (last.at, last.near));
                state.at += (now.at - last) * (state.near / near);
                Some(Goal::of(&now))
            }
        };
        let is_there = self.go(actor, goal, &mut state, &mut next.motion) && !waits;
        if let (Doing::Eat { left, .. }, true) = (&mut next.doing, is_there) {
            if !has_peck {
                next.begun.push(Begun {
                    gesture: Gesture::Peck((*left as f32 / PECK as f32).round()),
                    since: 0.0,
                    long: *left as f32 / STEPS as f32,
                    ease: [0.1; 2],
                });
            }
            *left -= 1;
        }
        if let (Doing::Back(_), true) = (next.doing, is_there && is_done) {
            let is_same = Goal::of(&now) == Goal::of(&state);
            let rests = !bird.travel.is_on_feet() || now.rests();
            if is_same && rests && now.is_quiet() {
                next.doing = Doing::Script;
                next.state = Some(now);
                return next;
            }
        }
        state.begun.extend_from_slice(&next.begun);
        next.state = Some(state);
        next
    }

    /// Where a bird on its feet can meet its script: the first place in which the script rests when the bird is there.
    fn meet(&self, actor: &Actor, script: &dyn Script) -> Option<Meet> {
        /// The script has to rest for so many steps at least. It is asked every few steps, and not beyond the longest loop.
        const RESTS: u32 = 2 * STEPS / 3;
        const EVERY: u32 = 5;
        const LONGEST: u32 = 180 * STEPS;
        let from = actor.state.as_ref()?.at;
        let state = |step: u32| script.state(actor.bird.key, step);
        // Others may be in its way
        let takes =
            |to: Point| ((1.2 * self.time(&actor.bird, from, to) + 1.0) * STEPS as f32) as u32;
        let first = self.step + takes(from);
        // The way is longer than it can be in the picture
        let last = self.step + takes(from + self.floor.rect.size()) + LONGEST;
        let mut steps = (first..last).step_by(EVERY as usize);
        steps.find_map(|step| {
            let there = state(step).filter(State::rests)?;
            let goal = Goal::of(&there);
            let until = step + RESTS;
            let stays =
                || state(until).is_some_and(|later| later.rests() && Goal::of(&later) == goal);
            let is_in_time = step >= self.step + takes(there.at);
            (is_in_time && stays()).then_some(Meet { goal, until })
        })
    }
}

impl Goal {
    fn of(state: &State) -> Self {
        Self {
            at: state.at,
            facing: state.facing,
            turn: state.turn,
        }
    }
}

impl Actor {
    /// Somebody has tapped it.
    fn look_up(&mut self) {
        let Some(state) = &self.state else { return };
        // It is turning around or landing, and has no time
        if !state.is_level() || self.waits > 0 {
            return;
        }
        let moves = self.bird.travel.moves();
        match self.doing {
            Doing::Script if moves => {
                self.motion = Motion::of(&self.bird, state);
                self.doing = Doing::Back(None);
                // It ends what it has begun
                let ends = state.begun.iter().filter(|one| !one.gesture.is_slight());
                self.begun = ends.copied().collect();
            }
            Doing::Script => self.doing = Doing::Look(LOOK),
            Doing::Eat { .. } | Doing::Back(_) => {}
            Doing::Look(_) | Doing::Pass { .. } => return,
        }
        if moves {
            self.waits = LOOK;
        }
        self.begun.push(look(0.0, 30.0, LOOK));
    }

    /// It looks at something from where it is.
    pub(crate) fn look_at(&mut self, at: Point) {
        let Some(state) = &self.state else { return };
        let way = at - state.at;
        let (ahead, down) = (way.x * state.facing, way.y / way.length().max(1e-6));
        // What is behind it makes it turn its head.
        let turn = if ahead < 0.0 { 35.0 } else { 0.0 };
        self.begun.push(look(18.0 * down, turn, LOOK));
        self.doing = Doing::Look(LOOK);
    }
}

fn look(nod: f32, turn: f32, steps: u32) -> Begun {
    Begun {
        gesture: Gesture::Look {
            nod,
            turn,
            reach: 0.03,
        },
        since: 0.0,
        long: steps as f32 / STEPS as f32,
        ease: [0.4, 0.5],
    }
}
