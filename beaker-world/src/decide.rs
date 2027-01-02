//! What birds decide to do, and why. Each bird looks at the state before the step and has a wish. If the wishes of two birds can't
//! both come true, the better one wins, and the other bird decides again in the next step.
//!
//! Birds go where their needs are met best. Food is the only need so far. A bird reserves the place where it will stand, so nobody
//! ever eats in the place of another bird. A bird that gets nothing goes home, and doesn't wait in front of the food: two birds
//! that wait there could block each other forever.

use std::cmp::Ordering;

use beaker_collage::geometry::{Dice, Point};
use serde::{Deserialize, Serialize};

use crate::{Actor, Bird, Doing, Mind, Offer, Thing, World, STEPS};

/// Why a bird does what it does.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Reason {
    /// There is nothing else that it wants to do.
    Script,
    /// Of everything that it can have, this thing is the best. It gets there in about so many seconds.
    Best { thing: u32, seconds: f32 },
    /// It would like this thing, but the bird with the key `by` has it or is in the way.
    Taken { thing: u32, by: u32 },
    /// There are things, but it can't get to any of them.
    OutOfReach,
}

/// What a bird wants to do.
struct Wish {
    thing: u32,
    spot: Point,
    seconds: f32,
    /// How well it meets the need of the bird.
    worth: f32,
}

/// The order of wishes: the one that is worth more comes first, and a key decides between equal ones.
fn first(a: (f32, u32), b: (f32, u32)) -> Ordering {
    b.0.total_cmp(&a.0).then(a.1.cmp(&b.1))
}

/// A bird that goes to a thing or eats it, and its place there.
struct Guest<'a> {
    bird: &'a Bird,
    thing: u32,
    spot: Point,
}

impl World {
    /// What each bird does in this step, and why.
    pub(crate) fn decide(&self) -> Vec<(Doing, Reason)> {
        let guests = self.birds.iter().filter_map(|actor| {
            let Doing::Eat { thing, spot, .. } = actor.state.doing else {
                return None;
            };
            let bird = &actor.bird;
            Some(Guest { bird, thing, spot })
        });
        let guests = Vec::from_iter(guests);
        let things = self.things.iter().map(|thing| {
            let guest = guests.iter().find(|guest| guest.thing == thing.key);
            (thing, guest.map(|guest| guest.bird.key))
        });
        let things = Vec::from_iter(things);
        let wish = |actor: &Actor| match (actor.state.doing, actor.bird.mind) {
            // A bird that has chosen a thing sticks to it
            (Doing::Eat { .. }, _) => Err(actor.state.why),
            (Doing::Script, Mind::Script) => Err(Reason::Script),
            (Doing::Script, Mind::Food) => self.food_for(actor, &things, &guests),
        };
        let wishes = Vec::from_iter(self.birds.iter().map(wish));
        let decide = |(actor, wish): (&Actor, &Result<Wish, Reason>)| match wish {
            Err(why) => (actor.state.doing, *why),
            Ok(wish) => match self.rival(actor, wish, &wishes) {
                Some(by) => {
                    let thing = wish.thing;
                    (Doing::Script, Reason::Taken { thing, by })
                }
                None => self.grant(actor, wish),
            },
        };
        self.birds.iter().zip(&wishes).map(decide).collect()
    }

    /// The bird whose wish comes before this one and excludes it.
    fn rival(&self, actor: &Actor, wish: &Wish, wishes: &[Result<Wish, Reason>]) -> Option<u32> {
        let own = (wish.worth, actor.bird.key);
        let others = self.birds.iter().zip(wishes);
        let rivals = others.filter_map(|(other, theirs)| {
            let theirs = theirs.as_ref().ok()?;
            let rank = (theirs.worth, other.bird.key);
            let excludes = || {
                theirs.thing == wish.thing
                    || self.overlap(&actor.bird, wish.spot, &other.bird, theirs.spot)
            };
            (first(rank, own).is_lt() && excludes()).then_some(rank)
        });
        rivals.min_by(|a, b| first(*a, *b)).map(|(_, key)| key)
    }

    fn grant(&self, actor: &Actor, wish: &Wish) -> (Doing, Reason) {
        let &Wish { thing, spot, .. } = wish;
        // These dice only depend on the bird, so others don't change its luck, and they don't have to be saved
        let own = u64::from(actor.bird.key) << 32 | u64::from(self.seed);
        let mut dice = Dice::new(Dice::new(own).seed() ^ u64::from(actor.state.eaten));
        let left = STEPS / 2 + dice.below(STEPS as usize) as u32;
        let seconds = wish.seconds;
        let why = Reason::Best { thing, seconds };
        (Doing::Eat { thing, spot, left }, why)
    }

    /// The food that is best for a bird, or the reason why it can't have any. `things` are all things, with the bird that has them.
    fn food_for(
        &self,
        actor: &Actor,
        things: &[(&Thing, Option<u32>)],
        guests: &[Guest],
    ) -> Result<Wish, Reason> {
        let (bird, at) = (&actor.bird, actor.state.pose.at);
        let offers = things.iter().filter_map(|(thing, by)| {
            self.floor.between(bird.way, at, thing.at)?;
            let steps = (thing.at - at).length() / bird.stride(&self.floor, at);
            let seconds = steps / STEPS as f32;
            let need = match thing.offers {
                Offer::Food => 1.0,
            };
            Some((need / (1.0 + seconds), seconds, thing, by))
        });
        let mut offers = Vec::from_iter(offers);
        offers.sort_by(|a, b| first((a.0, a.2.key), (b.0, b.2.key)));
        let mut why = match self.things.is_empty() {
            true => Reason::Script,
            false => Reason::OutOfReach,
        };
        for (worth, seconds, thing, by) in offers {
            let spot = match by {
                Some(by) => Err(Some(*by)),
                None => self.spot(actor, thing.at, guests),
            };
            let thing = thing.key;
            match spot {
                Ok(spot) => {
                    return Ok(Wish {
                        thing,
                        spot,
                        seconds,
                        worth,
                    })
                }
                Err(Some(by)) if why == Reason::OutOfReach => why = Reason::Taken { thing, by },
                Err(_) => {}
            }
        }
        Err(why)
    }

    /// The nearest place beside a thing where a bird can stand to eat it. If others prevent that now, but not forever, the error
    /// is the key of such a bird.
    fn spot(&self, actor: &Actor, thing: Point, guests: &[Guest]) -> Result<Point, Option<u32>> {
        let (bird, from) = (&actor.bird, actor.state.pose.at);
        let radius = bird.radius(&self.floor, thing);
        let around = (0..8).map(|k| thing + Point::toward(45.0 * k as f32) * radius);
        // Only the homes that are close to the thing matter. This makes the search much faster if there are many birds
        let homes = self.birds.iter().filter(|other| {
            let (other, home) = (&other.bird, other.bird.script.home);
            let close = 2.0 * radius + other.radius(&self.floor, home);
            other.key != bird.key && (home - thing).length() < close
        });
        let homes = Vec::from_iter(homes.map(|other| &other.bird));
        let possible = around.filter(|spot| {
            let mut homes = homes.iter();
            self.floor.between(bird.way, from, *spot).is_some()
                && homes.all(|other| !self.overlap(bird, *spot, other, other.script.home))
        });
        let mut spots = Vec::from_iter(possible);
        spots.sort_by(|a, b| (*a - from).length().total_cmp(&(*b - from).length()));
        let neighbor = |spot: Point| {
            let close = |guest: &&Guest| self.overlap(bird, spot, guest.bird, guest.spot);
            let neighbors = guests.iter().filter(close);
            neighbors.map(|guest| guest.bird.key).min()
        };
        let free = spots.iter().find(|spot| neighbor(**spot).is_none());
        free.copied().ok_or_else(|| neighbor(*spots.first()?))
    }

    /// Whether two birds would be in each other's way if they stood at these points. They may touch each other a bit.
    fn overlap(&self, a: &Bird, at: Point, b: &Bird, there: Point) -> bool {
        let room = a.radius(&self.floor, at) + b.radius(&self.floor, there);
        (at - there).length() < 0.9 * room
    }
}
