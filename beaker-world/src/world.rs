//! What happens in a world in one step.

use beaker_collage::geometry::{median, Dice, Point};
use serde::{Deserialize, Serialize};

use crate::decide::pass;
use crate::fly::Flight;
use crate::visit::Spot;
use crate::{
    Begun, Bird, Floor, Gesture, Goal, Input, Mind, Motion, Offer, Perch, Reason, Script, State,
    Surface, STEPS,
};

/// A bird looks at the person who tapped it for so many steps.
const LOOK: u32 = 2 * STEPS;
/// It lowers its head by so many degrees at most to look at something, and turns it by so many if that is behind it.
const LOOKS: [f32; 2] = [30.0, 38.0];
/// Food falls in so many places at most, so that some birds can eat beside each other, and so far from the first place, in units of
/// a typical bird.
const MOST: usize = 12;
const APART: [f32; 2] = [1.0, 2.0];
/// A bird that has eaten leaves the rest to others for so many steps.
const FULL: u32 = 5 * STEPS;
/// So many steps it takes to pick something up, and to stand there for a moment afterwards.
pub const PECK: u32 = STEPS;
/// How many seconds it takes to bend down, and to come up again.
pub(crate) const BENDS: [f32; 2] = [0.6, 0.7];
pub(crate) const AFTER: u32 = STEPS / 2;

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
    /// Visitors leave, and nobody else comes.
    #[serde(default)]
    pub is_closed: bool,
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
    /// It isn't hungry before this step.
    pub full: u32,
    /// Things with smaller keys have had its attention already.
    pub knows: u32,
    /// The place of a visitor, or the one to which it is on its way. Nobody else takes it, unless this bird gives way.
    pub spot: Option<Spot>,
    /// The step at which it reserved this place or last ate there.
    pub since: u32,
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
    /// It has been back for so many steps, and is where its script says. But what that had begun to do before, such as preening,
    /// the bird leaves out.
    Joins(u32),
    /// A visitor is outside of the picture, and doesn't come before this step.
    Away(u32),
    /// It flies to its place, or out of the picture if it has none.
    Flies(Flight),
    /// It walks or swims there.
    Goes(Goal),
    /// It is in its place, and does nothing else before this step.
    Sits(u32),
    /// It eats in its place, for so many more steps.
    Picks { thing: u32, left: u32 },
}

impl Doing {
    /// Whether it goes to this thing or eats it.
    pub fn eats(&self, key: u32) -> bool {
        matches!(self, Self::Eat { thing, .. } | Self::Picks { thing, .. } if *thing == key)
    }

    /// Whether the world decides where it is, and not its script.
    pub fn goes(&self) -> bool {
        matches!(self, Self::Eat { .. } | Self::Back(_))
    }

    /// Whether it does nothing of its own.
    pub fn follows(&self) -> bool {
        matches!(self, Self::Script | Self::Joins(_))
    }
}

/// Where a bird comes back to its script, which rests there at this step. The bird is there before, and waits.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Meet {
    pub goal: Goal,
    pub at: u32,
}

/// Something in the world that isn't a bird.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Thing {
    pub key: u32,
    pub at: Point,
    /// The step at which it was put down.
    pub since: u32,
    pub offers: Offer,
    /// For how many birds it is enough. Afterwards, it is gone.
    pub left: u32,
    /// The position of the perch in [`Floor::perches`] on which it is. Every bird there can reach it. `None` if it is on the floor.
    pub on: Option<usize>,
    /// It is a part of its perch, for example a berry, so nobody has to draw it.
    #[serde(default)]
    pub grows: bool,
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
            full: 0,
            knows: 0,
            spot: None,
            since: 0,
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
            is_closed: false,
        }
    }

    /// Goes on by 1/30 s, after these inputs. All birds decide and move at the same time: each new state only depends on the states
    /// before the step.
    pub fn step(&mut self, inputs: &[Input], script: &dyn Script) {
        self.take(inputs);
        self.decide(script);
        self.host(script);
        let next = self.birds.iter().map(|actor| self.act(actor, script));
        let next = Vec::from_iter(next);
        for (actor, mut next) in self.birds.iter_mut().zip(next) {
            if let Doing::Picks { thing, left: 0 } = next.doing {
                let eaten = self.things.iter_mut().find(|other| other.key == thing);
                eaten.expect("nobody else takes it").left -= 1;
                next.eaten += 1;
                next.doing = Doing::Sits(self.step + AFTER);
            }
            if let Doing::Eat { thing, left: 0, .. } = next.doing {
                self.things.retain(|other| other.key != thing);
                next.eaten += 1;
                next.full = self.step + FULL;
                next.doing = Doing::Back(None);
                next.why = Reason::Script;
                next.waits = next.waits.max(AFTER);
            }
            *actor = next;
        }
        self.things.retain(|thing| thing.left > 0);
        self.step += 1;
    }

    /// Lets inputs happen before the next step.
    pub fn take(&mut self, inputs: &[Input]) {
        inputs.iter().for_each(|input| self.happens(*input));
    }

    fn happens(&mut self, input: Input) {
        match input {
            Input::Food(at) if self.floor.rect.contains(at) => {
                self.put(at, Offer::Seeds, 1, None);
            }
            Input::Handful(at) if self.floor.rect.contains(at) => self.scatter(at, Offer::Seeds, 3),
            Input::Put { food, at, count } => {
                let Some(at) = at.or_else(|| self.table()) else {
                    return;
                };
                let is_floor = self.floor.areas.iter().any(|area| area.rect.contains(at));
                match self.floor.perch_at(at) {
                    Some((perch, at)) => self.put(at, food, count, Some(perch)),
                    None if is_floor && self.floor.rect.contains(at) => {
                        self.scatter(at, food, count as usize);
                    }
                    None => {}
                }
            }
            Input::Open => self.open(),
            Input::Close => self.is_closed = true,
            Input::Tap(key) => {
                let tapped = self.birds.iter_mut().filter(|actor| actor.bird.key == key);
                tapped.for_each(Actor::look_up);
            }
            Input::Food(_) | Input::Handful(_) => {}
        }
    }

    /// Where food belongs if nobody says where: on the longest perch on which birds can stand, or else on the ground. Of several places
    /// there, it is the one that is the farthest from other food.
    fn table(&self) -> Option<Point> {
        let (rect, perches) = (self.floor.rect, self.floor.perches.iter());
        let longest = perches.max_by(|a, b| {
            let worth = |perch: &Perch| f32::from(perch.is_broad) * 10.0 + perch.length();
            worth(a).total_cmp(&worth(b))
        });
        let mut areas = self.floor.areas.iter();
        let ground = areas.find(|area| area.surface != Surface::Water);
        let places = match (longest, ground) {
            (Some(perch), None) => [0.5, 0.3, 0.7].map(|part| perch.at(part)),
            (Some(perch), _) if perch.is_broad => [0.3, 0.7, 0.5].map(|part| perch.at(part)),
            (_, Some(area)) => {
                let [left, right] = [
                    area.rect.left.max(rect.left),
                    area.rect.right.min(rect.right),
                ];
                let y = (area.rect.top + area.rect.bottom) / 2.0;
                [0.5, 0.3, 0.7].map(|part| Point::new(left + part * (right - left), y))
            }
            (None, None) => return None,
        };
        let far = |at: &Point| {
            let all = self.things.iter().map(|thing| (thing.at - *at).length());
            all.fold(f32::MAX, f32::min)
        };
        // The first one of several that are equally far
        let places = places.into_iter().rev();
        places.max_by(|a, b| far(a).total_cmp(&far(b)))
    }

    pub(crate) fn put(&mut self, at: Point, offers: Offer, left: u32, on: Option<usize>) {
        if left == 0 {
            return;
        }
        self.things.push(Thing {
            key: self.put,
            at,
            since: self.step,
            offers,
            left,
            on,
            grows: false,
        });
        self.put += 1;
    }

    /// Puts down food in so many places around this point, if possible where at least two birds have room to eat it.
    fn scatter(&mut self, at: Point, food: Offer, count: usize) {
        const TRIES: usize = 12;
        self.put(at, food, 1, None);
        let sizes = self.birds.iter().map(|actor| actor.bird.size);
        let unit = median(sizes).unwrap_or(0.1) * self.floor.sizes.at(at.y);
        let mut dice = Dice::new(u64::from(self.put) << 32 | u64::from(self.seed));
        let first = dice.between(0.0, 360.0);
        for k in 1..count.min(MOST) {
            let side = first + 360.0 * k as f32 / (count - 1) as f32;
            let mut place = || {
                let way = Point::toward(side + 90.0 * dice.bell());
                let way = way * (dice.between(APART[0], APART[1]) * unit);
                at + Point::new(way.x, way.y * self.floor.flat)
            };
            let places = Vec::from_iter((0..TRIES).map(|_| place()));
            // The same surface is there
            let is_beside = |to: &&Point| {
                let mut areas = self.floor.areas.iter();
                areas.any(|area| area.rect.contains(at) && area.rect.contains(**to))
            };
            let has_room = |to: &&Point| {
                let birds = || self.birds.iter().map(|actor| &actor.bird);
                if birds().any(|bird| bird.covers(&self.floor, **to)) {
                    return false;
                }
                birds().filter(|bird| self.can_eat(bird, **to)).count() > 1
            };
            let mut beside = places.iter().filter(is_beside);
            let place = beside.clone().find(has_room).or(beside.next());
            if let Some(place) = place.copied() {
                self.put(place, food, 1, None);
            }
        }
    }

    /// A bird after this step, in which it does what it has decided.
    fn act(&self, actor: &Actor, script: &dyn Script) -> Actor {
        let bird = &actor.bird;
        if bird.mind == Mind::Visits {
            return self.visit(actor, script);
        }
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
            Doing::Joins(since) => {
                let since = *since + 1;
                next.join(now, since);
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
            _ => {}
        }
        // It also blinks and flicks its tail as usual
        state.begun.retain(|one| one.gesture.is_slight());
        (state.at, state.up, state.near) = (before.at, before.up, before.near);
        (state.facing, state.turn, state.goes) = (before.facing, before.turn, before.goes);
        let is_down = (next.begun.iter()).any(|one| matches!(one.gesture, Gesture::Eat(_)));
        let eats = is_down && matches!(actor.doing, Doing::Eat { .. });
        let waits = actor.waits > 0 && !eats;
        next.waits -= u32::from(waits && !is_down);
        let goal = match &mut next.doing {
            _ if waits => None,
            Doing::Eat { goal, .. } => Some(*goal),
            Doing::Back(meet) => {
                let rests_there = |meet: Meet| now.rests() && Goal::of(&now) == meet.goal;
                let is_late = meet.is_some_and(|meet| self.step >= meet.at && !rests_there(meet));
                *meet = meet.filter(|_| !is_late);
                if meet.is_none() && now.stays() && !bird.travel.is_on_feet() {
                    // The bird swims along with its script, and the distance between them gets smaller
                    if let Some(last) = scripted(self.step).filter(State::stays) {
                        state.at += (now.at - last.at) * (state.near / last.near);
                    }
                    Some(Goal::of(&now))
                } else {
                    *meet = meet.or_else(|| self.meet(actor, script, is_late));
                    meet.map(|meet| meet.goal)
                }
            }
            _ => None,
        };
        let is_there = self.go(actor, goal, &mut state, &mut next.motion) && !waits;
        if let (Doing::Eat { left, .. }, true) = (&mut next.doing, is_there) {
            if !is_down {
                next.begun.push(Begun {
                    gesture: Gesture::Eat((*left as f32 / PECK as f32).round()),
                    since: 0.0,
                    long: *left as f32 / STEPS as f32,
                    ease: BENDS,
                });
            }
            *left -= 1;
        }
        if let (Doing::Back(_), true) = (next.doing, is_there && is_done) {
            if now.rests() && Goal::of(&now) == Goal::of(&state) {
                next.join(now, 0);
                return next;
            }
        }
        state.begun.extend_from_slice(&next.begun);
        next.state = Some(state);
        next
    }

    /// Where a bird can meet its script: the first place in which the script rests after the bird has come there. How
    /// long it rests doesn't matter. So each script that rests at all can be met once in its loop at least. `None` if it doesn't rest
    /// for a long time, and then the bird asks again in the next step.
    ///
    /// Others may be in the way. If the bird `was_late` because of that, it plans with several times as much time, so this hardly ever
    /// happens twice.
    fn meet(&self, actor: &Actor, script: &dyn Script, was_late: bool) -> Option<Meet> {
        /// How many times as long as usual it takes at most, and how many seconds more.
        const LONGER: [f32; 2] = [1.2, 4.0];
        const MORE: f32 = 1.0;
        /// Most loops are shorter.
        const LONGEST: u32 = 180 * STEPS;
        let here = Goal::of(actor.state.as_ref()?);
        let longer = LONGER[usize::from(was_late)];
        let takes = |to: Point| {
            let seconds = longer * self.time(&actor.bird, here.at, to) + MORE;
            (seconds * STEPS as f32) as u32
        };
        // The way is longer than it can be in the picture
        let last = takes(here.at + self.floor.rect.size()) + LONGEST;
        (1..last).find_map(|passed| {
            let at = self.step + passed;
            let there = script.state(actor.bird.key, at).filter(State::rests)?;
            let goal = Goal::of(&there);
            (goal == here || passed >= takes(goal.at)).then_some(Meet { goal, at })
        })
    }
}

impl Goal {
    pub(crate) fn of(state: &State) -> Self {
        Self {
            at: state.at,
            facing: state.facing,
            turn: state.turn,
        }
    }
}

impl Actor {
    /// It is where its script is `now`, for so many steps already. What the script had begun to do before would begin in the middle, so
    /// the bird leaves it out. If there is nothing like that, it does exactly what the script says from now on.
    fn join(&mut self, mut now: State, since: u32) {
        let passed = (since as f32 + 0.5) / STEPS as f32;
        let can_do = |one: &Begun| one.gesture.is_slight() || one.since < passed;
        self.doing = match now.begun.iter().all(can_do) {
            true => Doing::Script,
            false => Doing::Joins(since),
        };
        now.begun.retain(can_do);
        self.state = Some(now);
    }

    /// Somebody has tapped it.
    fn look_up(&mut self) {
        let Some(state) = &self.state else { return };
        // It is turning around or landing, and has no time
        if !state.is_level() || self.waits > 0 {
            return;
        }
        let moves = self.bird.travel.moves();
        match self.doing {
            Doing::Script | Doing::Joins(_) if moves => {
                self.motion = Motion::of(&self.bird, state);
                self.doing = Doing::Back(None);
                // It ends what it has begun
                let ends = state.begun.iter().filter(|one| !one.gesture.is_slight());
                self.begun = ends.copied().collect();
            }
            Doing::Script => self.doing = Doing::Look(LOOK),
            Doing::Eat { .. } => {}
            // Afterwards, it decides again where it goes
            Doing::Back(_) => self.doing = Doing::Back(None),
            Doing::Sits(_) => {}
            _ => return,
        }
        if moves && self.bird.mind != Mind::Visits {
            self.waits = LOOK;
        }
        self.begun.push(look(0.0, 30.0, LOOK));
    }

    /// It looks at something from where it is, for so many steps.
    pub(crate) fn look_at(&mut self, at: Point, steps: u32) {
        let Some(state) = &self.state else { return };
        let head = state.at - Point::new(0.0, self.bird.high * self.bird.size * state.near);
        let way = at - head;
        let down = way.y / way.length().max(1e-6);
        let is_behind = way.x * state.facing < 0.0;
        let turn = if is_behind { LOOKS[1] } else { 0.0 };
        self.begun.push(look(LOOKS[0] * down, turn, steps));
        self.doing = Doing::Look(steps);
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
