//! Visitors: birds that come because something is there for them, give way to heavier ones, eat and leave again.
//!
//! There is one rule for all of them. A bird goes to the place where its needs are met best: food that it likes, at the height at
//! which it looks for food, and not too close to a bird to which it gives way. If such a bird has the food, it waits nearby for a
//! while. A heavier bird may choose a place where a lighter one sits, which then leaves it.
//!
//! As in `decide.rs`, all birds look at the state before the step, and at most one of them sets off in a step.

use beaker_collage::geometry::{Dice, Point, Rect};
use serde::{Deserialize, Serialize};

use crate::decide::first;
use crate::fly::LARGE;
use crate::world::BENDS;
use crate::{
    Actor, Begun, Bird, Doing, Flight, Gesture, Goal, Goes, Mind, Motion, Offer, On, Reason,
    Script, State, Surface, Thing, Travel, World, PECK, STEPS, TURNS,
};

/// A bird comes for what is at least the first part of its food. What is less than the second part only attracts it a little,
/// because such numbers are often wrong.
const LIKES: [f32; 2] = [0.1, 0.3];
/// A bird gives way to another one that is so many times as heavy.
const HEAVIER: f32 = 1.25;
/// Two birds overlap if they are nearer than the first number, and are near each other up to the second one. At 1, they touch.
pub(crate) const GAPS: [f32; 2] = [0.85, 1.45];
/// A bird doesn't go nearer than this to a heavier one, and leaves its place if a heavier one comes so near.
const UNEASY: f32 = 1.15;
/// At most this part of all birds is there at the same time, and at most so many.
const GUESTS: (f32, usize) = (0.7, 6);
/// In a design, everybody has a place, and it looks best if most of them are taken. So birds go to their place first, and so many
/// of them stay there until they are hungry again.
const IN_DESIGN: f32 = 0.9;
const STAYS_HOME: f32 = 0.8;
/// How much less a place on a table is worth if the bill is there so many lengths away from the food.
const AWAY_FROM_FOOD: f32 = 4.0;
/// How much less a place is worth in which the bird can't be seen at all.
const FAINT: f32 = 0.6;
/// How much less a place is worth in which one bird is right in front of another one.
const COVERED: f32 = 0.6;
/// Seconds between two birds that come or leave.
const CALM: [f32; 2] = [0.9, 3.0];
/// How many seconds a bird looks around when it has come, and between two bites.
const LOOKS: [f32; 2] = [0.6, 1.8];
/// How many seconds a bird that can't get to the food waits for it, and the last bird for another one.
pub(crate) const PATIENCE: [f32; 2] = [5.0, 11.0];
/// For how many seconds a bird is full, how long it stays there until it leaves, and how long it stays away at least.
const FULL: [f32; 2] = [10.0, 24.0];
const STAYS: [f32; 2] = [1.5, 5.0];
const AWAY: [f32; 2] = [3.0, 7.0];
/// If nobody is there, or all that are there are full, the next bird comes so many seconds earlier, and one that is full itself
/// comes half as many seconds earlier.
const EARLIER: f32 = 20.0;
/// How often a small bird has enough after a bite, and a large one.
const ENOUGH: [f32; 2] = [0.6, 0.35];
const BITES: [u32; 2] = [2, 4];
/// A bird comes on foot if it is large and needs at most so many seconds, and goes to another place on foot if it needs less than
/// the second number.
const ON_FOOT: [f32; 2] = [8.0, 4.5];
/// A small bird lands so far before the food on the floor, in units, and hops there.
const BEFORE: f32 = 1.6;

/// The place of a visitor.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Spot {
    pub goal: Goal,
    /// Its position in [`Floor::perches`](crate::Floor::perches). `None` on the floor.
    pub perch: Option<usize>,
    /// What it can eat there.
    pub thing: Option<u32>,
    /// It is the place of the bird in a design.
    pub is_home: bool,
}

/// What a visitor does next.
enum Plan {
    Move {
        spot: Spot,
        worth: f32,
        is_pushed: bool,
    },
    Leave {
        is_pushed: bool,
    },
    Pick(u32),
    /// Nothing, until so many seconds have passed.
    Wait(f32),
}

impl Bird {
    /// How much it wants this food. `None` if it doesn't.
    fn wants(&self, offer: Offer) -> Option<f32> {
        let part = self.taste.likes[offer as usize];
        match part {
            _ if part >= LIKES[1] => Some(0.7 + 0.3 * part),
            _ if part >= LIKES[0] => Some(0.4),
            _ => None,
        }
    }

    fn gives_way(&self, to: &Self) -> bool {
        let (own, other) = (self.taste, to.taste);
        own.kind != other.kind && other.grams > HEAVIER * own.grams
    }

    fn likes_best(&self) -> Option<Offer> {
        // What it finds without people is a better reason than suet, which comes last. The last one of several is chosen.
        let all = Offer::ALL.into_iter().rev();
        let all = all.filter(|one| self.wants(*one).is_some());
        all.max_by(|a, b| {
            let part = |one: &Offer| self.taste.likes[*one as usize];
            part(a).total_cmp(&part(b))
        })
    }
}

impl World {
    /// The visits begin.
    pub(crate) fn open(&mut self) {
        self.is_closed = false;
        let is_first = self.step == 0;
        let (step, seed) = (self.step, self.seed);
        for actor in &mut self.birds {
            let bird = &mut actor.bird;
            if bird.travel == Travel::Flies || bird.mind == Mind::Visits {
                continue;
            }
            bird.mind = Mind::Visits;
            let mut dice = dice(seed, bird.key, 0);
            actor.doing = match &actor.state {
                Some(state) if !is_first => {
                    actor.spot = Some(Spot {
                        goal: Goal::of(state),
                        perch: None,
                        thing: None,
                        is_home: true,
                    });
                    actor.since = step;
                    Doing::Sits(step + steps(STAYS, &mut dice))
                }
                _ => {
                    actor.state = None;
                    Doing::Away(steps([0.3, 5.0], &mut dice))
                }
            };
        }
        for (k, perch) in self.floor.perches.clone().iter().enumerate() {
            if let Some((offer, count)) = perch.offers {
                self.put(perch.middle(), offer, count, Some(k));
                self.things.last_mut().expect("it was put down").grows = true;
            }
        }
    }

    /// Lets visitors decide what they do from this step on.
    pub(crate) fn host(&mut self, script: &dyn Script) {
        let plans = self.birds.iter().map(|actor| self.plan(actor, script));
        let plans = Vec::from_iter(plans);
        // Somebody who has to go goes first, and doesn't wait until it is calm.
        let rank = |plan: &Plan| match plan {
            Plan::Move {
                worth, is_pushed, ..
            } => Some(worth + 10.0 * f32::from(*is_pushed)),
            Plan::Leave { is_pushed } => Some(0.9 + 10.0 * f32::from(*is_pushed)),
            _ => None,
        };
        let is_calm = self.step >= self.calm;
        let mut moves = Vec::new();
        for (actor, plan) in self.birds.iter().zip(&plans) {
            let rank = plan.as_ref().and_then(|(plan, _)| rank(plan));
            moves.extend(rank.map(|rank| (rank, actor.bird.key)));
        }
        moves.retain(|(rank, _)| is_calm || *rank >= 10.0);
        moves.sort_by(|a, b| first(*a, *b));
        let goes = moves.first().map(|(_, key)| *key);
        // Two birds that reach for the last bite: the one with the smaller key gets it.
        let eaters =
            Vec::from_iter(self.birds.iter().zip(&plans).filter_map(|(actor, plan)| {
                match (plan, actor.doing) {
                    (Some((Plan::Pick(thing), _)), _) => Some((actor.bird.key, *thing)),
                    _ => None,
                }
            }));
        let gets = |key: u32, thing: u32| {
            let before = eaters
                .iter()
                .filter(|(other, its)| *other < key && *its == thing);
            self.left(thing) > before.count() as u32
        };
        let gets = Vec::from_iter(
            eaters
                .iter()
                .filter(|(key, its)| gets(*key, *its))
                .map(|one| one.0),
        );
        let next = self.birds.iter().zip(plans).map(|(actor, plan)| {
            let mut next = actor.clone();
            let (plan, why) = plan?;
            let key = actor.bird.key;
            let mut dice = self.luck(actor, 1);
            match plan {
                Plan::Wait(seconds) => {
                    let until = self.step + (seconds * STEPS as f32) as u32;
                    next.doing = match actor.doing {
                        Doing::Away(_) => Doing::Away(until),
                        _ => Doing::Sits(until),
                    };
                }
                Plan::Pick(thing) if gets.contains(&key) => {
                    let bites = BITES[0] + dice.below((BITES[1] - BITES[0] + 1) as usize) as u32;
                    next.doing = Doing::Picks {
                        thing,
                        left: bites * PECK,
                    };
                }
                Plan::Move { spot, .. } if goes == Some(key) => {
                    next.doing = self.sets_off(actor, &spot, dice);
                    next.spot = Some(spot);
                }
                Plan::Leave { .. } if goes == Some(key) => {
                    next.doing = self.leaves(actor, dice);
                    next.spot = None;
                }
                _ => return None,
            }
            if !matches!(next.doing, Doing::Sits(_) | Doing::Away(_)) {
                next.motion = Motion::Free;
                // What it did as in its script ends softly, too.
                let all = actor.state.iter().flat_map(|state| &state.begun);
                let leans = all.filter(|one| matches!(one.gesture, Gesture::Lean(_)));
                let others = leans.filter(|one| !actor.begun.contains(one));
                next.begun.extend(others.copied());
                next.end_soon();
            }
            next.why = why;
            Some(next)
        });
        let next = Vec::from_iter(next);
        for (actor, next) in self.birds.iter_mut().zip(next) {
            *actor = next.unwrap_or_else(|| actor.clone());
        }
        if goes.is_some() {
            let mut dice = Dice::new(u64::from(self.step) << 32 | u64::from(self.seed));
            // Shorter where there are more birds
            let times = if self.floor.is_paper() { 0.6 } else { 1.0 };
            self.calm = self.step + steps(CALM.map(|seconds| times * seconds), &mut dice);
        }
    }

    /// For how many birds a thing is still enough, apart from those that are eating.
    fn left(&self, key: u32) -> u32 {
        let thing = self.things.iter().find(|thing| thing.key == key);
        let eats =
            |actor: &&Actor| matches!(actor.doing, Doing::Picks { thing, .. } if thing == key);
        let eating = self.birds.iter().filter(eats).count() as u32;
        thing.map_or(0, |thing| thing.left.saturating_sub(eating))
    }

    /// Dice that only depend on the bird and on how often it has eaten and sat down.
    fn luck(&self, actor: &Actor, about: u64) -> Dice {
        let own = u64::from(actor.since) << 32 | u64::from(actor.eaten) << 8 | about;
        dice(self.seed, actor.bird.key, own)
    }

    fn guests(&self) -> usize {
        self.birds
            .iter()
            .filter(|actor| actor.spot.is_some())
            .count()
    }

    /// How many visitors can be there at the same time.
    fn most(&self) -> usize {
        let most = |part: f32| ((part * self.birds.len() as f32).ceil() as usize).max(1);
        match self.floor.is_paper() {
            true => most(IN_DESIGN),
            false => most(GUESTS.0).min(GUESTS.1),
        }
    }

    /// What a visitor does next, and why. `None` if it goes on with what it does.
    fn plan(&self, actor: &Actor, script: &dyn Script) -> Option<(Plan, Reason)> {
        let bird = &actor.bird;
        if bird.mind != Mind::Visits {
            return None;
        }
        let mut dice = self.luck(actor, 2);
        let wants = |thing: &&Thing| self.left(thing.key) > 0 && bird.wants(thing.offers).is_some();
        // It also stops eating for that.
        let rests = matches!(actor.doing, Doing::Sits(_) | Doing::Picks { .. });
        if let Some(to) = self.pushes(actor).filter(|_| rests) {
            let why = Reason::GivesWay { to };
            if let Some(spot) = self.home(actor, script) {
                return Some((
                    Plan::Move {
                        spot,
                        worth: 1.0,
                        is_pushed: true,
                    },
                    why,
                ));
            }
            let place = self.best(actor, Some(to), script).ok();
            // Most birds that have to give way stay near.
            let place = place.filter(|_| actor.full <= self.step && dice.roll() < 0.7);
            let plan = place.map_or(Plan::Leave { is_pushed: true }, |(spot, worth, _)| {
                Plan::Move {
                    spot,
                    worth,
                    is_pushed: true,
                }
            });
            return Some((plan, why));
        }
        match actor.doing {
            Doing::Away(_) if self.is_closed => None,
            Doing::Away(until) => {
                let guests = self.guests();
                let mut birds = self.birds.iter();
                let leaves = |other: &Actor| other.spot.is_none() || other.full > self.step;
                let is_lonely = self.step >= self.calm && birds.all(leaves);
                let earlier = match is_lonely {
                    true => (EARLIER * STEPS as f32) as u32,
                    false => 0,
                };
                if self.step + earlier < until || self.step + earlier / 2 < actor.full {
                    return None;
                }
                let seconds = dice.between(1.5, 3.0);
                let wait = |why| Some((Plan::Wait(seconds), why));
                if !self.things.iter().any(|thing| wants(&thing)) {
                    return wait(Reason::Misses(bird.likes_best()));
                }
                if guests >= self.most() {
                    return wait(Reason::Crowded);
                }
                match self.best(actor, None, script) {
                    Ok((spot, worth, why)) => {
                        // Those that are there eat first.
                        let worth = if spot.is_home { 0.5 } else { worth };
                        Some((
                            Plan::Move {
                                spot,
                                worth,
                                is_pushed: false,
                            },
                            why,
                        ))
                    }
                    Err(why) => wait(why),
                }
            }
            Doing::Sits(until) => {
                // It can lean for a long time, and stop that whenever it wants.
                let ends = |one: &Begun| {
                    matches!(one.gesture, Gesture::Lean(_)) || one.gesture.is_slight()
                };
                if self.step < until || !actor.state.as_ref()?.begun.iter().all(ends) {
                    return None;
                }
                let spot = actor.spot?;
                let is_home = spot.is_home;
                if self.is_closed {
                    return Some((Plan::Leave { is_pushed: false }, Reason::Closed));
                }
                let home = self.home(actor, script);
                let stays = home.is_some() && self.luck(actor, 4).roll() < STAYS_HOME;
                let leave = |why| {
                    let plan = match home {
                        Some(spot) if !is_home => Plan::Move {
                            spot,
                            worth: 1.0,
                            is_pushed: false,
                        },
                        _ if stays => Plan::Wait(1.0),
                        _ => Plan::Leave { is_pushed: false },
                    };
                    Some((plan, why))
                };
                let waits = dice.between(PATIENCE[0], PATIENCE[1]);
                let is_patient = self.step < actor.since + (waits * STEPS as f32) as u32;
                let has_food = self.things.iter().any(|thing| wants(&thing));
                if actor.full > self.step {
                    // Others may only have room when it is gone, so it doesn't wait for them forever.
                    return match has_food && is_patient && self.guests() == 1 {
                        true => Some((Plan::Wait(0.5), Reason::Alone)),
                        false => leave(Reason::Full),
                    };
                }
                let here = self
                    .things
                    .iter()
                    .find(|thing| Some(thing.key) == spot.thing);
                if let Some(Thing { key, .. }) = here.filter(wants) {
                    return Some((Plan::Pick(*key), Reason::Likes { thing: *key }));
                }
                if !has_food {
                    return leave(Reason::Misses(bird.likes_best()));
                }
                let best = self.best(actor, None, script);
                match best {
                    Ok((spot, worth, why)) if spot.thing.is_some() => Some((
                        Plan::Move {
                            spot,
                            worth,
                            is_pushed: false,
                        },
                        why,
                    )),
                    Ok((_, _, why)) | Err(why) if is_patient => Some((Plan::Wait(0.5), why)),
                    Ok((_, _, why)) | Err(why) => leave(why),
                }
            }
            _ => None,
        }
    }

    /// A heavier bird that comes to where this one sits. Nobody has to leave its own place in a design.
    fn pushes(&self, actor: &Actor) -> Option<u32> {
        let has_own = self.floor.is_paper();
        let spot = actor.spot.filter(|spot| !(has_own && spot.is_home))?;
        let others = self.birds.iter().filter(|other| {
            let is_new = matches!(other.doing, Doing::Flies(_) | Doing::Goes(_));
            let overlap = |its: Spot| self.gap(&actor.bird, &spot, &other.bird, &its) < UNEASY;
            is_new && actor.bird.gives_way(&other.bird) && other.spot.is_some_and(overlap)
        });
        others.map(|other| other.bird.key).min()
    }

    /// Its place in a design.
    fn home(&self, actor: &Actor, script: &dyn Script) -> Option<Spot> {
        let state = script.state(actor.bird.key, self.step)?;
        self.floor.is_paper().then(|| Spot {
            goal: Goal::of(&state),
            perch: None,
            thing: None,
            is_home: true,
        })
    }

    /// Where the needs of a bird are met best, how well, and why. `avoids` is a bird that it doesn't want to be near.
    fn best(
        &self,
        actor: &Actor,
        avoids: Option<u32>,
        script: &dyn Script,
    ) -> Result<(Spot, f32, Reason), Reason> {
        let bird = &actor.bird;
        let mut dice = self.luck(actor, 3);
        let liked = self.things.iter().filter(|thing| self.left(thing.key) > 0);
        let liked = liked.filter_map(|thing| Some((thing, bird.wants(thing.offers)?)));
        let liked = Vec::from_iter(liked);
        let most = liked
            .iter()
            .max_by(|a, b| first((b.1, b.0.key), (a.1, a.0.key)));
        let Some((wanted, most)) = most else {
            return Err(Reason::Misses(bird.likes_best()));
        };
        let others = self.birds.iter().filter(|other| other.bird.key != bird.key);
        let others = others.filter_map(|other| Some((other, other.spot?)));
        let mut others = Vec::from_iter(others);
        // The order of the birds in the list must not matter.
        others.sort_unstable_by_key(|(other, _)| other.bird.key);
        let now = actor.state.as_ref().map(|state| state.at);
        // Places with food, and the ones from which it only looks
        let (mut best, mut waits) = (None, None);
        let mut by = None;
        let home = self.home(actor, script).filter(|_| actor.state.is_none());
        for spot in home.into_iter().chain(self.spots(bird, &liked)) {
            let food = liked
                .iter()
                .find(|(thing, _)| Some(thing.key) == spot.thing);
            let worth = food.map_or(0.5 * most, |(_, worth)| *worth) * dice.between(0.8, 1.2);
            let mut worth = if spot.is_home { 2.0 } else { worth };
            let found = bird.taste.heights[self.level(&spot)];
            worth *= 0.45 + 0.55 * (found / 0.4).min(1.0);
            let far = now.map_or(0.0, |now| (now - spot.goal.at).length());
            worth *= 1.0 - 0.25 * far.min(1.0);
            // On a table, the best places are beside the food. What grows on a twig is everywhere on it.
            if let Some((thing, _)) = food.filter(|(thing, _)| thing.on.is_some() && !thing.grows) {
                let reach = bird.reach * bird.size * self.near(bird, &spot);
                let bill = spot.goal.at + Point::new(spot.goal.facing * reach, 0.0);
                worth *= 1.0 - (AWAY_FROM_FOOD * (bill - thing.at).length()).min(0.6);
            }
            worth *= 1.0 - FAINT * script.faint(bird.key, &self.bounds(bird, &spot));
            let taken = others.iter().find_map(|(other, its)| {
                let key = other.bird.key;
                if spot.is_home && its.is_home {
                    return None;
                }
                let gap = self.gap(bird, &spot, &other.bird, its);
                let gives_way = bird.gives_way(&other.bird) || avoids == Some(key);
                if gap > GAPS[0] {
                    let both = [self.bounds(bird, &spot), self.bounds(&other.bird, its)];
                    worth *= 1.0 - COVERED * shared(&both);
                    if gap > GAPS[1] {
                        return None;
                    }
                    let is_friend =
                        bird.taste.kind == other.bird.taste.kind && bird.taste.company > 0.25;
                    worth *= if is_friend { 1.15 } else { 0.8 };
                    return (gives_way && !is_friend && gap < UNEASY).then_some(key);
                }
                worth *= 0.7;
                let rests = matches!(other.doing, Doing::Sits(_) | Doing::Picks { .. })
                    && self.step > other.since + STEPS;
                let can_push = other.bird.gives_way(bird) && rests && food.is_some();
                (!can_push).then_some(key)
            });
            if let Some(key) = taken {
                by = by.or(food.map(|(thing, _)| Reason::Waits {
                    thing: thing.key,
                    by: key,
                }));
                continue;
            }
            let list = if food.is_some() || spot.is_home {
                &mut best
            } else {
                &mut waits
            };
            if list.is_none_or(|(least, _)| worth > least) {
                *list = Some((worth, spot));
            }
        }
        let likes = |thing: Option<u32>| Reason::Likes {
            thing: thing.unwrap_or(wanted.key),
        };
        match (best, by, waits) {
            (Some((worth, spot)), _, _) => Ok((spot, worth, likes(spot.thing))),
            (None, Some(why), Some((worth, spot))) => Ok((spot, worth, why)),
            (None, Some(why), None) => Err(why),
            (None, None, _) => Err(Reason::NoRoom),
        }
    }

    /// All places in which a bird could be, whether they are free or not.
    fn spots(&self, bird: &Bird, liked: &[(&Thing, f32)]) -> Vec<Spot> {
        /// The distance between two of them on a perch, in units, and the most on each.
        const EVERY: f32 = 0.5;
        const MOST: f32 = 9.0;
        let taste = &bird.taste;
        let mut spots = Vec::new();
        for (k, perch) in self.floor.perches.iter().enumerate() {
            let can_hold = taste.grips || perch.is_broad;
            if !taste.sits || !can_hold || taste.grams > perch.holds {
                continue;
            }
            let thing = liked.iter().filter(|(thing, _)| thing.on == Some(k));
            let thing = thing.max_by(|a, b| first((b.1, b.0.key), (a.1, a.0.key)));
            let unit = bird.size * bird.near * perch.near;
            let count = (perch.length() / (EVERY * unit)).ceil().clamp(1.0, MOST) as u32;
            for part in (0..count).map(|k| (k as f32 + 0.5) / count as f32) {
                let (at, perch) = (perch.at(part), Some(k));
                let thing = thing.map(|(thing, _)| thing.key);
                spots.extend([-1.0, 1.0].map(|facing| Spot {
                    goal: Goal {
                        at,
                        facing,
                        turn: 0.0,
                    },
                    perch,
                    thing,
                    is_home: false,
                }));
            }
        }
        let can_stand = self.floor.is_paper() || !taste.hides_feet;
        let on_floor = |(thing, _): &&(&Thing, f32)| can_stand && thing.on.is_none();
        for (thing, _) in liked.iter().filter(on_floor) {
            let reach = bird.reach * bird.unit(&self.floor, thing.at);
            let spot = |facing: f32| Spot {
                goal: Goal {
                    at: thing.at - Point::new(facing * reach, 0.0),
                    facing,
                    turn: 0.0,
                },
                perch: None,
                thing: Some(thing.key),
                is_home: false,
            };
            let carries = |at: Point| {
                let mut areas = self
                    .floor
                    .areas
                    .iter()
                    .filter(|area| area.rect.contains(at));
                areas.any(|area| match bird.travel {
                    Travel::Swims { .. } => area.surface.carries(&bird.travel),
                    _ => area.surface != Surface::Water,
                })
            };
            spots.extend(
                [-1.0, 1.0]
                    .map(spot)
                    .iter()
                    .filter(|spot| carries(spot.goal.at)),
            );
        }
        let rect = self.floor.rect;
        spots.retain(|spot| {
            let own = self.bounds(bird, spot);
            // When it bends down to eat, its tail goes up.
            let top = own.top - 0.5 * f32::from(spot.thing.is_some()) * own.size().y;
            let is_inside = own.left > rect.left
                && own.right < rect.right
                && top > rect.top
                && own.bottom < rect.bottom;
            // Nobody eats in the place of somebody else in a design.
            let is_home = |other: &Actor| {
                let goal = Goal {
                    at: other.bird.home,
                    facing: 1.0,
                    turn: 0.0,
                };
                let home = Spot {
                    goal,
                    perch: None,
                    thing: None,
                    is_home: true,
                };
                self.floor.is_paper() && self.gap(bird, spot, &other.bird, &home) < 0.6
            };
            is_inside && !self.birds.iter().any(is_home)
        });
        spots
    }

    /// The position in [`Taste::heights`](crate::Taste::heights) of a place.
    fn level(&self, spot: &Spot) -> usize {
        let middle = self.floor.rect.center().y;
        match spot.perch {
            None => 0,
            Some(_) if spot.goal.at.y > middle => 1,
            Some(_) => 2,
        }
    }

    /// How many times as large as usual a bird looks there.
    fn near(&self, bird: &Bird, spot: &Spot) -> f32 {
        match spot.perch {
            Some(perch) => bird.near * self.floor.perches[perch].near,
            None => bird.near(&self.floor, spot.goal.at),
        }
    }

    /// The box around a bird in a place.
    fn bounds(&self, bird: &Bird, spot: &Spot) -> Rect {
        let (at, unit) = (spot.goal.at, bird.size * self.near(bird, spot));
        Rect {
            left: at.x - bird.half * unit,
            right: at.x + bird.half * unit,
            top: at.y - bird.high * unit,
            bottom: at.y + bird.taste.below * unit,
        }
    }

    /// How far apart two birds are in these places. At 1, they touch each other.
    pub(crate) fn gap(&self, a: &Bird, at: &Spot, b: &Bird, there: &Spot) -> f32 {
        if at.perch.or(there.perch).is_none() && !self.floor.is_paper() {
            let room = a.radius(&self.floor, at.goal.at) + b.radius(&self.floor, there.goal.at);
            return self.floor.apart(at.goal.at, there.goal.at) / room;
        }
        let [a, b] = [self.bounds(a, at), self.bounds(b, there)];
        let way = a.center() - b.center();
        let room = (a.size() + b.size()) / 2.0;
        (way.x.abs() / room.x).max(way.y.abs() / room.y)
    }

    fn on(&self, spot: &Spot) -> On {
        if let Some(perch) = spot.perch {
            return On::Perch(Some(self.floor.perches[perch].number));
        }
        let mut areas = self.floor.areas.iter();
        let area = areas.find(|area| area.rect.contains(spot.goal.at));
        match area.map(|area| area.surface) {
            Some(Surface::Water) => On::Water,
            Some(Surface::Shallows) => On::Shallows,
            Some(Surface::Paper) => On::Paper,
            _ => On::Ground,
        }
    }

    /// Whether a bird comes and leaves on foot or on the water: those that swim, and large ones that walk.
    fn comes_on_foot(&self, bird: &Bird, spot: &Spot) -> bool {
        let goal = spot.goal;
        let from = self
            .floor
            .outside(bird.flyer(), -goal.facing, self.near(bird, spot), goal.at.y);
        let can = || self.floor.between(&bird.travel, from, goal.at).is_some();
        match bird.travel {
            _ if spot.perch.is_some() || self.floor.is_paper() => false,
            Travel::Swims { .. } => can(),
            Travel::Walks { .. } if bird.taste.grams > LARGE => {
                can() && self.time(bird, from, goal.at) < ON_FOOT[0]
            }
            _ => false,
        }
    }

    /// How a bird gets to a place.
    fn sets_off(&self, actor: &Actor, spot: &Spot, dice: Dice) -> Doing {
        let (bird, goal) = (&actor.bird, spot.goal);
        let (near, on) = (self.near(bird, spot), self.on(spot));
        let is_floor = spot.perch.is_none();
        let Some(state) = &actor.state else {
            if self.comes_on_foot(bird, spot) {
                return Doing::Goes(goal);
            }
            let unit = bird.size * near;
            let before = goal.at - Point::new(goal.facing * BEFORE * unit, 0.0);
            let can_hop = || self.floor.between(&bird.travel, before, goal.at).is_some();
            let lands = match is_floor && !spot.is_home && can_hop() {
                true => Goal { at: before, ..goal },
                false => goal,
            };
            let mut flight = self
                .floor
                .way_in(bird.flyer(), lands, lands.facing, near, on, dice);
            // Whoever sits there has time to leave.
            let others = self.birds.iter().filter(|other| other.bird.key != bird.key);
            let mut others = others.filter_map(|other| Some((other, other.spot?)));
            if others.any(|(other, its)| self.gap(bird, spot, &other.bird, &its) < GAPS[0]) {
                flight.since = -(TURNS as i32 + 8);
            }
            return Doing::Flies(flight);
        };
        let is_near = || self.time(bird, state.at, goal.at) < ON_FOOT[1];
        let from = actor.spot.and_then(|spot| spot.perch);
        let area = self.floor.between(&bird.travel, state.at, goal.at);
        let swims = matches!(bird.travel, Travel::Swims { .. });
        if is_floor && from.is_none() && area.is_some() && (swims || is_near()) {
            return Doing::Goes(goal);
        }
        Doing::Flies(self.floor.way_over(bird.flyer(), state, goal, near, on))
    }

    /// How a bird leaves.
    fn leaves(&self, actor: &Actor, dice: Dice) -> Doing {
        let (bird, state) = (&actor.bird, actor.state.as_ref().expect("it is there"));
        let rect = self.floor.rect;
        let facing = if state.at.x > rect.center().x {
            1.0
        } else {
            -1.0
        };
        let at = self
            .floor
            .outside(bird.flyer(), facing, state.near, state.at.y);
        let goal = Goal {
            at,
            facing,
            turn: 0.0,
        };
        let back = Spot {
            goal: Goal {
                at: state.at,
                facing: -facing,
                turn: 0.0,
            },
            perch: actor.spot.and_then(|spot| spot.perch),
            thing: None,
            is_home: false,
        };
        match self.comes_on_foot(bird, &back) {
            true => Doing::Goes(goal),
            false => Doing::Flies(self.floor.way_out(bird.flyer(), state, dice)),
        }
    }

    /// A visitor after this step, in which it does what it has decided.
    pub(crate) fn visit(&self, actor: &Actor, script: &dyn Script) -> Actor {
        let bird = &actor.bird;
        let mut next = actor.clone();
        next.begun.retain_mut(|one| {
            one.since += 1.0 / STEPS as f32;
            one.since < one.long
        });
        let step = self.step + 1;
        let mut dice = self.luck(actor, 4);
        let usual = script.state(bird.key, step);
        let usual = usual.unwrap_or_else(|| State::new(bird.home, bird.near));
        let mut state = match &actor.state {
            Some(before) => State {
                clock: usual.clock,
                head: usual.head,
                ..before.clone()
            },
            None => match next.doing {
                Doing::Goes(goal) => self.enters(bird, goal, usual.clone()),
                _ => usual.clone(),
            },
        };
        state.begun = usual.begun;
        // While it sits, it also preens and looks around as in its script. It begins nothing of that when it has waited long enough.
        let rests = matches!(next.doing, Doing::Sits(_));
        let can_begin = matches!(next.doing, Doing::Sits(until) if step < until);
        let goes_on = |one: &Begun| {
            const SAME: f32 = 0.5 / STEPS as f32;
            let was = one.since - 1.0 / STEPS as f32;
            let mut before = actor.state.iter().flat_map(|state| &state.begun);
            before.any(|old| old.gesture == one.gesture && (old.since - was).abs() < SAME)
        };
        state.begun.retain(|one| {
            let hops = matches!(one.gesture, Gesture::Hop | Gesture::HopAside);
            let begins = can_begin && one.since * (STEPS as f32) < 1.0;
            one.gesture.is_slight() || rests && !hops && (begins || goes_on(one))
        });
        match &mut next.doing {
            Doing::Flies(flight) => {
                flight.since += 1;
                if actor.state.is_none() && flight.since < 0 {
                    return next;
                }
                flight.carry(bird.size, &mut state);
                let is_over = flight.is_over();
                match next.spot {
                    // It was outside of the picture in the last step
                    None if flight.since > flight.long as i32 => return next.gone(step, dice),
                    Some(spot) if is_over => {
                        let lands = flight.ends[1];
                        (state.at, state.up, state.near) = (lands.at, 0.0, flight.near[1]);
                        (state.facing, state.turn) = (lands.facing, lands.turn);
                        state.goes = bird.rests();
                        next.begun.push(Flight::LANDS);
                        next.since = step;
                        next.doing = match lands.at == spot.goal.at {
                            true => Doing::Sits(step + steps(LOOKS, &mut dice)),
                            false => Doing::Goes(spot.goal),
                        };
                    }
                    _ => {}
                }
            }
            Doing::Goes(goal) => {
                let goal = *goal;
                if self.go(actor, Some(goal), &mut state, &mut next.motion) {
                    let Some(spot) = &mut next.spot else {
                        return next.gone(step, dice);
                    };
                    // Its last step doesn't end exactly there.
                    spot.goal = Goal::of(&state);
                    next.since = step;
                    next.doing = Doing::Sits(step + steps(LOOKS, &mut dice) / 2);
                }
            }
            Doing::Picks { left, .. } => {
                if !next
                    .begun
                    .iter()
                    .any(|one| matches!(one.gesture, Gesture::Eat(_)))
                {
                    next.begun.push(Begun {
                        gesture: Gesture::Eat((*left as f32 / PECK as f32).round()),
                        since: 0.0,
                        long: *left as f32 / STEPS as f32,
                        ease: BENDS,
                    });
                }
                *left -= 1;
                if *left == 0 {
                    next.since = step;
                    if dice.roll() < ENOUGH[usize::from(bird.taste.grams > LARGE)] {
                        next.full = step + steps(FULL, &mut dice);
                    }
                }
            }
            Doing::Sits(_) => {}
            _ => {
                next.state = None;
                return next;
            }
        }
        state.begun.extend_from_slice(&next.begun);
        next.state = Some(state);
        next
    }

    /// A bird on foot or on the water when it comes into the picture.
    fn enters(&self, bird: &Bird, goal: Goal, usual: State) -> State {
        let near = bird.near(&self.floor, goal.at);
        let spot = Spot {
            goal,
            perch: None,
            thing: None,
            is_home: false,
        };
        State {
            at: self
                .floor
                .outside(bird.flyer(), -goal.facing, near, goal.at.y),
            near,
            up: 0.0,
            facing: goal.facing,
            turn: 0.0,
            on: self.on(&spot),
            goes: bird.rests(),
            ..usual
        }
    }
}

impl Bird {
    /// How it is when it doesn't go anywhere.
    fn rests(&self) -> Goes {
        match self.travel {
            Travel::Walks { .. } => Goes::STANDS,
            Travel::Swims { .. } => Goes::Swims {
                strokes: 0.0,
                pace: 0.0,
                speed: 0.0,
            },
            _ => Goes::Stays,
        }
    }
}

impl Actor {
    /// It has left the picture.
    fn gone(self, step: u32, mut dice: Dice) -> Self {
        Self {
            doing: Doing::Away(step + steps(AWAY, &mut dice)),
            motion: Motion::Free,
            state: None,
            begun: Vec::new(),
            ..self
        }
    }

    /// Its small movements end before it leaves.
    fn end_soon(&mut self) {
        for one in &mut self.begun {
            let [_, last] = &mut one.ease;
            *last = last.min(0.3);
            one.long = one.long.min(one.since + *last);
        }
    }
}

/// Which part of the smaller one of two boxes is also in the other one.
fn shared([a, b]: &[Rect; 2]) -> f32 {
    let wide = (a.right.min(b.right) - a.left.max(b.left)).max(0.0);
    let high = (a.bottom.min(b.bottom) - a.top.max(b.top)).max(0.0);
    let area = |r: &Rect| r.size().x * r.size().y;
    wide * high / area(a).min(area(b)).max(f32::MIN_POSITIVE)
}

fn dice(seed: u32, key: u32, about: u64) -> Dice {
    let own = u64::from(key) << 32 | u64::from(seed);
    Dice::new(Dice::new(own).seed() ^ about)
}

/// A random time between two numbers of seconds, in steps.
fn steps([least, most]: [f32; 2], dice: &mut Dice) -> u32 {
    (dice.between(least, most) * STEPS as f32) as u32
}
