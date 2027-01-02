//! What birds decide to do, and why. Each bird that is free looks at the state before the step and may have a wish. Only the best
//! wish comes true, and nobody else sets off for a moment after that. So the birds come one after the other, and two wishes never
//! exclude each other.
//!
//! Birds go where their needs are met best. Food is the only need so far. A bird reserves the place where it will stand, so nobody
//! ever eats in the place of another bird. A bird that gets nothing goes home, and doesn't wait in front of the food: two birds
//! that wait there could block each other forever. Visitors decide in `visit.rs`.

use std::cmp::Ordering;

use beaker_collage::geometry::{Dice, Point};
use serde::{Deserialize, Serialize};

use crate::{
    Actor, Bird, Doing, Goal, Goes, Mind, Motion, Offer, Script, State, Thing, Travel, World, PECK,
    STEPS,
};

/// Seconds until a bird notices something in front of it, and how many more for each length that it is farther away.
const NOTICES: [f32; 2] = [0.4, 1.4];
const SLOWER: f32 = 1.6;
/// How many seconds it looks at something new before it does anything else.
const LOOKS: [f32; 2] = [1.0, 2.2];
/// So many seconds something is left to the bird that is there first, while this bird still does something else.
const PATIENCE: f32 = 5.0;
/// Seconds between two birds that set off.
const CALM: [f32; 2] = [0.5, 1.6];
/// How often a bird picks at its food.
const PECKS: [u32; 2] = [2, 4];
/// So many steps a bird in the air needs to fly over something and back to its way, how high it is above it, in units, and how far
/// away it is at most, in lengths.
const PASSES: u32 = 6 * STEPS;
const ABOVE: f32 = 1.6;
const FAR: f32 = 1.5;
/// How fast it is there, in lengths per second.
const FAST: [f32; 2] = [0.12, 0.4];

/// Why a bird does what it does.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Reason {
    /// There is nothing else that it wants to do.
    Script,
    /// This thing is new, so it looks at it first.
    New { thing: u32 },
    /// Of everything that it can have, this thing is the best. It gets there in about so many seconds.
    Best { thing: u32, seconds: f32 },
    /// It would like this thing, but the bird with the key `by` has it or is in the way.
    Taken { thing: u32, by: u32 },
    /// It can't get to any of the things, and only looks.
    OutOfReach,
    /// It is in the air, and can't land here.
    InTheAir { thing: u32 },
    /// A visitor comes for this thing, or eats it.
    Likes { thing: u32 },
    /// It waits nearby until the bird with the key `by` leaves this thing to it.
    Waits { thing: u32, by: u32 },
    /// It gives way to a heavier bird.
    GivesWay { to: u32 },
    /// Nothing that it likes is there. This is what it likes best, or `None` if it likes nothing that people put out.
    Misses(Option<Offer>),
    /// There is no free place in which it can sit or stand.
    NoRoom,
    /// Enough others are there.
    Crowded,
    /// The visits are over.
    Closed,
    /// It has eaten enough for now.
    Full,
    /// It has, but nobody else is there, so it stays for a while.
    Alone,
}

/// What a bird wants to do.
struct Wish {
    thing: u32,
    doing: Doing,
    why: Reason,
    /// How well it meets the need of the bird.
    worth: f32,
    /// Whether the bird could set off now. If not, others leave the thing to it for a while.
    is_ready: bool,
}

/// What a bird looks at, and for how many steps.
struct Glance {
    thing: u32,
    at: Point,
    steps: u32,
}

/// The order of wishes: the one that is worth more comes first, and a key decides between equal ones.
pub(crate) fn first(a: (f32, u32), b: (f32, u32)) -> Ordering {
    b.0.total_cmp(&a.0).then(a.1.cmp(&b.1))
}

/// A bird that goes to a thing or eats it, and its place there.
struct Guest<'a> {
    bird: &'a Bird,
    thing: u32,
    at: Point,
}

impl World {
    /// Lets birds decide what they do from this step on.
    pub(crate) fn decide(&mut self, script: &dyn Script) {
        let guests = self.birds.iter().filter_map(|actor| match actor.doing {
            Doing::Eat { thing, goal, .. } => Some(Guest {
                bird: &actor.bird,
                thing,
                at: goal.at,
            }),
            _ => None,
        });
        let guests = Vec::from_iter(guests);
        let looks = Vec::from_iter(self.birds.iter().map(|actor| self.glances(actor, script)));
        let wish = |(actor, look): (&Actor, &Option<Glance>)| match look {
            Some(_) => None,
            None => self.wish(actor, &guests, script),
        };
        let wishes = Vec::from_iter(self.birds.iter().zip(&looks).map(wish));
        let ranks = self.birds.iter().zip(&wishes).filter_map(|(actor, wish)| {
            let Some(Ok(wish)) = wish else { return None };
            Some(((wish.worth, actor.bird.key), wish))
        });
        let mut ranks = Vec::from_iter(ranks);
        ranks.sort_by(|(a, _), (b, _)| first(*a, *b));
        let is_left_to =
            |k: usize, wish: &Wish| ranks[..k].iter().any(|(_, a)| a.thing == wish.thing);
        let mut free = ranks.iter().enumerate();
        let best = free.find(|(k, (_, wish))| wish.is_ready && !is_left_to(*k, wish));
        let best = best.map(|(_, ((_, key), wish))| (*key, wish.thing));
        let best = best.filter(|_| self.step >= self.calm);
        for ((actor, wish), look) in self.birds.iter_mut().zip(wishes).zip(looks) {
            if let Some(Glance { thing, at, steps }) = look {
                actor.knows = self.put;
                actor.why = Reason::New { thing };
                actor.look_at(at, steps);
                continue;
            }
            match (wish, best) {
                (None, _) => {}
                (Some(Ok(wish)), Some((by, _))) if by == actor.bird.key => {
                    let state = actor.state.as_ref().expect("it can be seen");
                    if let Doing::Script = actor.doing {
                        actor.motion = Motion::of(&actor.bird, state);
                        actor.begun.clear();
                    }
                    (actor.doing, actor.why) = (wish.doing, wish.why);
                }
                (Some(Ok(wish)), Some((by, thing))) if wish.thing == thing => {
                    actor.why = Reason::Taken { thing, by };
                }
                (Some(Ok(_)), _) => {}
                (Some(Err(why)), _) => actor.why = why,
            }
        }
        if best.is_some() {
            let mut dice = Dice::new(u64::from(self.step) << 32 | u64::from(self.seed));
            self.calm = self.step + (dice.between(CALM[0], CALM[1]) * STEPS as f32) as u32;
        }
    }

    /// Dice that only depend on the bird and on what it decides, so others don't change its luck, and they don't have to be saved.
    fn dice(&self, bird: &Bird, about: u32) -> Dice {
        let own = u64::from(bird.key) << 32 | u64::from(self.seed);
        Dice::new(Dice::new(own).seed() ^ u64::from(about))
    }

    fn has_noticed(&self, bird: &Bird, thing: &Thing) -> bool {
        let after = self.dice(bird, thing.key).between(NOTICES[0], NOTICES[1])
            + SLOWER * (thing.at - bird.home).length().min(1.0);
        self.step >= thing.since + (after * STEPS as f32) as u32
    }

    /// What a bird wants to do, or the reason why it can't have anything. `None` if it has something else to do.
    fn wish(
        &self,
        actor: &Actor,
        guests: &[Guest],
        script: &dyn Script,
    ) -> Option<Result<Wish, Reason>> {
        let (bird, state) = (&actor.bird, actor.state.as_ref()?);
        let is_busy = matches!(actor.doing, Doing::Eat { .. } | Doing::Pass { .. });
        if bird.mind != Mind::Food || is_busy || actor.waits > 0 || self.step < actor.full {
            return None;
        }
        if self.things.is_empty() {
            return Some(Err(Reason::Script));
        }
        if bird.travel == Travel::Flies {
            return Some(self.pass_over(actor, script).ok_or(Reason::Script));
        }
        if !state.is_level() {
            return None;
        }
        let looks = matches!(actor.doing, Doing::Look(_));
        if state.is_quiet() && actor.begun.is_empty() && !looks {
            return self.food_for(actor, state, guests);
        }
        let is_left = |thing: &Thing| self.step < thing.since + (PATIENCE * STEPS as f32) as u32;
        if !self.things.iter().any(is_left) {
            return None;
        }
        let wish = self.food_for(actor, state, guests)?.ok()?;
        let thing = self.things.iter().find(|thing| thing.key == wish.thing)?;
        is_left(thing).then_some(Ok(Wish {
            is_ready: false,
            ..wish
        }))
    }

    /// The food that is best for a bird.
    fn food_for(
        &self,
        actor: &Actor,
        state: &State,
        guests: &[Guest],
    ) -> Option<Result<Wish, Reason>> {
        let (bird, at) = (&actor.bird, state.at);
        let things = self.things.iter();
        let noticed = Vec::from_iter(things.filter(|thing| self.has_noticed(bird, thing)));
        if noticed.is_empty() {
            return None;
        }
        let on_floor = noticed.into_iter().filter(|thing| thing.on.is_none());
        let offers = on_floor.filter_map(|thing| {
            self.floor.between(&bird.travel, at, thing.at)?;
            let seconds = self.time(bird, at, thing.at);
            Some((1.0 / (1.0 + seconds), seconds, thing))
        });
        let mut offers = Vec::from_iter(offers);
        offers.sort_by(|a, b| first((a.0, a.2.key), (b.0, b.2.key)));
        let mut why = Reason::OutOfReach;
        for (worth, seconds, thing) in offers {
            let guest = guests.iter().find(|guest| guest.thing == thing.key);
            let goal = match guest {
                Some(guest) => Err(Some(guest.bird.key)),
                None => self.spot(bird, at, thing.at, guests),
            };
            let thing = thing.key;
            match goal {
                Ok(goal) => {
                    let times = self.dice(bird, actor.eaten + 1000);
                    let times = { times }.below((PECKS[1] - PECKS[0] + 1) as usize) as u32;
                    return Some(Ok(Wish {
                        thing,
                        doing: Doing::Eat {
                            thing,
                            goal,
                            left: (PECKS[0] + times) * PECK,
                        },
                        why: Reason::Best { thing, seconds },
                        worth,
                        is_ready: true,
                    }));
                }
                Err(Some(by)) if why == Reason::OutOfReach => why = Reason::Taken { thing, by },
                Err(_) => {}
            }
        }
        Some(Err(why))
    }

    /// Whether a bird could come from home and eat here if no other bird did.
    pub(crate) fn can_eat(&self, bird: &Bird, at: Point) -> bool {
        bird.mind == Mind::Food && self.spot(bird, bird.home, at, &[]).is_ok()
    }

    /// Where a bird stands to pick something up: on the nearer side of it, or else on the other one. If others prevent that now, but
    /// not forever, the error is the key of such a bird.
    fn spot(
        &self,
        bird: &Bird,
        from: Point,
        thing: Point,
        guests: &[Guest],
    ) -> Result<Goal, Option<u32>> {
        let reach = bird.reach * bird.unit(&self.floor, thing);
        let first = if thing.x < from.x { -1.0 } else { 1.0 };
        let mut by = None;
        for facing in [first, -first] {
            let at = Point::new(thing.x - facing * reach, thing.y);
            let mut others = self.birds.iter().filter(|other| other.bird.key != bird.key);
            let has_room = bird.room(&self.floor, at).contains(at);
            if !has_room
                || self.floor.between(&bird.travel, from, at).is_none()
                || others.any(|other| self.overlap(bird, at, &other.bird, other.bird.home))
            {
                continue;
            }
            let close = |guest: &&Guest| self.overlap(bird, at, guest.bird, guest.at);
            let neighbors = guests.iter().filter(close);
            match neighbors.map(|guest| guest.bird.key).min() {
                Some(neighbor) => by = by.or(Some(neighbor)),
                None => {
                    return Ok(Goal {
                        at,
                        facing,
                        turn: 0.0,
                    })
                }
            }
        }
        Err(by)
    }

    /// Whether two birds would be in each other's way if they stood at these points. They may touch each other a bit. What is in
    /// the air or on a branch is in nobody's way.
    fn overlap(&self, a: &Bird, at: Point, b: &Bird, there: Point) -> bool {
        let room = a.radius(&self.floor, at) + b.radius(&self.floor, there);
        b.is_on_floor(&self.floor) && self.floor.apart(at, there) < 0.9 * room
    }

    /// Whether a bird looks at something new now, because its script rests meanwhile.
    fn glances(&self, actor: &Actor, script: &dyn Script) -> Option<Glance> {
        let bird = &actor.bird;
        let looks = bird.mind == Mind::Food && bird.travel != Travel::Flies;
        if actor.doing != Doing::Script || !looks {
            return None;
        }
        // While there is other food, more of it is nothing new.
        if self.things.iter().any(|thing| thing.key < actor.knows) {
            return None;
        }
        let mut things = self.things.iter();
        let Thing { key, at, .. } = *things.find(|thing| self.has_noticed(bird, thing))?;
        let has_time = |step: u32| {
            let state = script.state(bird.key, self.step + step);
            state.is_some_and(|state| state.is_quiet() && state.is_level())
        };
        let seconds = self.dice(bird, key + 2000).between(LOOKS[0], LOOKS[1]);
        let steps = (seconds * STEPS as f32) as u32;
        let has_time = (0..=steps).step_by(5).all(has_time);
        has_time.then_some(Glance {
            thing: key,
            at,
            steps,
        })
    }

    /// A bird in the air comes lower and flies over something, if its way doesn't lead out of the picture meanwhile.
    fn pass_over(&self, actor: &Actor, script: &dyn Script) -> Option<Wish> {
        let bird = &actor.bird;
        let state = |step: u32| script.state(bird.key, self.step + step);
        let thing = self
            .things
            .iter()
            .filter(|thing| thing.key >= actor.knows && self.has_noticed(bird, thing));
        let thing = thing.max_by_key(|thing| thing.key)?;
        let [now, later, middle] = [state(0)?, state(STEPS)?, state(PASSES / 2)?];
        let goes = |state: State| matches!(state.goes, Goes::Flies { climb: Some(_), .. });
        let over = thing.at - Point::new(0.0, ABOVE * bird.size * middle.near);
        let speed = (later.at - now.at).x;
        let speed = speed.abs().clamp(FAST[0], FAST[1]) * if speed < 0.0 { -1.0 } else { 1.0 };
        let is_near = (over - middle.at).length() < FAR;
        let mut all = (0..=PASSES)
            .step_by(10)
            .map(|step| state(step).is_some_and(goes));
        let key = thing.key;
        (is_near && all.all(|flies| flies)).then_some(Wish {
            thing: key,
            doing: Doing::Pass {
                thing: key,
                since: 0,
                over,
                speed,
            },
            why: Reason::InTheAir { thing: key },
            worth: 0.1,
            is_ready: true,
        })
    }
}

/// Changes what the script of a bird in the air does at a step, so that the bird flies over a point. `last` is where it was one step
/// before. At the beginning and at the end, it does what the script says. Returns whether that isn't the end.
pub(crate) fn pass(state: &mut State, last: Point, since: u32, over: Point, speed: f32) -> bool {
    if since >= PASSES {
        return false;
    }
    let soft = |x: f32| {
        let x = x.clamp(0.0, 1.0);
        x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)
    };
    let part = since as f32 / PASSES as f32;
    let share = soft(2.2 * part) * soft(2.2 * (1.0 - part));
    let seconds = (since as f32 - PASSES as f32 / 2.0) / STEPS as f32;
    let there = over + Point::new(speed * seconds, 0.0);
    state.at += (there - state.at) * share;
    let way = (state.at - last) * STEPS as f32;
    let share = (3.0 * share).min(1.0);
    let facing = (way.x / (0.6 * speed.abs())).clamp(-1.0, 1.0);
    state.facing += (facing - state.facing) * share;
    if let Goes::Flies {
        climb: Some(climb), ..
    } = &mut state.goes
    {
        let steep = Point::new(way.x.abs().max(0.5 * speed.abs()), -way.y).angle();
        *climb += (steep - *climb) * share;
    }
    true
}
