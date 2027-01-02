//! Birds that fly away and come back, although no photo shows them in flight. They do so in the same way as the visitors of a
//! [world](beaker_world), in scenes and in collages: [`Floor`] plans their [`Flight`]s. If nobody has chosen such a bird and the picture
//! is lively, beaker chooses one.
//!
//! Nothing of this changes the plan of a scene. All others do the same as without it, except for those that look after the bird.

use beaker_collage::geometry::{Dice, Point, Rect};
use beaker_collage::reason::{Reason, Source};
use beaker_collage::Bird;
use beaker_world::kit::Event;
use beaker_world::{Doing, Flight, Floor, Flyer, STEPS};

use super::explain::shared;
use super::paper::Home;
use super::plan::{self, once, PLACE, SHORTEST_TRIP};
use super::route::{side, Route};
use super::script::{How, Trip};
use super::{Actor, Choice, Role, Scene};
use crate::dice::{For, Own};
use crate::pace::Way;
use crate::skin::Skin;
use crate::state::{On, State};

pub(super) const FLIES_AWAY: &str = "Flies away and comes back";
/// Without a trait, a bird weighs as much as a thrush, in grams.
const GRAMS: f32 = 80.0;
/// So many seconds people can see a bird in the air at most that beaker has chosen. It doesn't move its wings there.
const IN_SIGHT: f32 = 0.5;
/// For how many seconds others look after it.
const LONG: [f32; 2] = [2.0, 5.0];
/// So many birds are tried at most.
const TRIES: usize = 4;

impl Actor {
    pub(super) fn grams(&self) -> f32 {
        self.traits.map_or(GRAMS, |traits| traits.mass)
    }

    fn flyer(&self) -> Flyer {
        Flyer {
            size: self.body.size,
            // It can be turned on its way.
            half: self.body.half.x.max(self.body.half.y),
            grams: self.grams(),
        }
    }

    /// Lets it fly away and come back at these times.
    pub(super) fn leave(&mut self, times: &[[f32; 2]], floor: &Floor, own: Own) {
        if let Route::Sit(sit) = &mut self.script.route {
            // It may not turn around just before it leaves.
            sit.turns.clear();
        }
        for (number, [leaves, lands]) in times.iter().copied().enumerate() {
            let states = [leaves, lands].map(|time| self.script.at_home(time));
            let [Some(from), Some(to)] = states else {
                return;
            };
            let mut ways = flights(self.flyer(), &from, &to, floor, own.again(number));
            // In a very short or slow film, it has less time.
            let most = (lands - leaves) / 2.0 * STEPS as f32;
            for way in &mut ways {
                way.long = way.long.min(most as u32).max(1);
            }
            let how = How::Darts(Box::new(ways));
            let trip = Trip { how, leaves, lands };
            let [begins, ends] = trip.takes();
            self.script.idle.pause(begins, ends - begins);
            self.script.trips.push(trip);
        }
    }

    /// It looks to this place from then on.
    fn looks_after(&mut self, place: Point, time: f32, dice: &mut Dice) {
        let Some(state) = self.script.state(time) else {
            return;
        };
        let way = place - state.at;
        let high = Point::new(way.x.abs(), -way.y).angle().clamp(0.0, 80.0);
        let turn = match self.body.can.looks_at_us {
            true => 14.0 * side(way.x > 0.0),
            // It can't look back in this photo, but a little toward us.
            false if (way.x > 0.0) != (state.facing > 0.0) => 12.0,
            false => 3.0,
        };
        let (long, nod) = (dice.between(LONG[0], LONG[1]), -(5.0 + 0.17 * high));
        self.script.idle.glance(time, long, turn, nod);
        let why = Reason::new("Another bird flies away", Source::Chance, "Looks after it");
        if !self.reasons.iter().any(|one| one.known == why.known) {
            // The first one says what it does all the time.
            let second = self.reasons.len().min(1 + usize::from(self.flaw.is_some()));
            let why = why.says(" when another bird flies away.");
            self.reasons.insert(second, why);
        }
    }

    /// Lets it stay where it is, as if it had never flown away.
    pub(super) fn never_leaves(&mut self) {
        self.script.trips.clear();
        if self.way == Way::Leave {
            let others = self.ways.iter().find(|way| **way != Way::Leave);
            self.way = others.copied().unwrap_or(Way::Stay);
            self.reasons.retain(|why| why.so != FLIES_AWAY);
        }
    }

    /// Whether beaker has chosen it to fly away.
    fn leaves_by_itself(&self) -> bool {
        self.way == Way::Leave && self.reasons[0].from != Source::Person
    }

    /// Says that beaker has chosen it.
    fn why_it_leaves(&mut self) {
        let known = "Small, and near the edge of a lively picture";
        let why = Reason::new(known, Source::Chance, FLIES_AWAY);
        let because =
            "one bird does so in lively pictures, and this one is small and near the edge";
        self.reasons.insert(0, why.because(because));
        // What it does by itself comes first.
        self.ways.retain(|way| *way != Way::Leave);
        self.ways.insert(0, Way::Leave);
    }
}

/// How a bird leaves that is in the first state then, and how it comes back to the second one.
fn flights(bird: Flyer, from: &State, to: &State, floor: &Floor, own: Own) -> [Flight; 2] {
    let mut dice = own.dice(For::Leaves);
    [
        floor.way_out(bird, from, dice.fork()),
        floor.way_back(bird, to, dice),
    ]
}

/// For how many seconds a part of the bird can be seen in the air.
fn in_sight(way: &Flight, bird: Flyer, state: &State, floor: &Floor) -> f32 {
    let is_seen = |since: &u32| {
        let mut state = state.clone();
        way.show(*since as f32, bird.size, &mut state);
        let half = bird.half * bird.size * state.near;
        state.at.x + half > floor.rect.left && state.at.x - half < floor.rect.right
    };
    (0..=way.long).filter(is_seen).count() as f32 / STEPS as f32
}

impl Scene {
    /// Lets a bird of a planned scene fly away if beaker should do so, and others look after all that leave. The plan stays without
    /// the bird that beaker has chosen, so it can choose another one later. `before` is the scene from which this one was made.
    pub(super) fn with_trips(
        mut self,
        birds: &[Bird],
        skins: &[Skin],
        choice: &Choice,
        before: Option<&Self>,
    ) -> Self {
        let has_place = |bird: &usize| {
            let place = choice.places.get(bird);
            place.is_some_and(|place| place.at.is_some()) || choice.deeds.contains_key(bird)
        };
        let has_way =
            |bird: &usize| (choice.wishes.get(bird)).is_some_and(|wish| wish.way.is_some());
        let waits = choice.expected > 0 || !choice.coming.is_empty();
        let mut who = Vec::new();
        if choice.lively.lets_leave() && !waits {
            // The same one as before goes on, so that nothing else changes.
            let last =
                before.and_then(|before| before.actors.iter().find(|a| a.leaves_by_itself()));
            let is_it = |actor: &Actor| last.is_some_and(|last| last.key == actor.key);
            who = self.who_leaves(birds, skins, |actor| {
                !has_place(&actor.bird) && !has_way(&actor.bird)
            });
            who.sort_by_key(|who| !is_it(&self.actors[*who]));
            who.truncate(TRIES);
        }
        for bird in Vec::from_iter(who.iter().map(|who| self.actors[*who].bird)) {
            // This is what happens if somebody chooses it. Its place can be another one then, which may not suit.
            let mut choice = choice.clone();
            choice.wishes.entry(bird).or_default().way = Some(Way::Leave);
            let mut with = plan::fill(&self, birds, skins, &choice);
            let suits = with.actors.len() == self.actors.len();
            let leaver = with.actors.iter().position(|actor| {
                actor.bird == bird
                    && actor.script.darts()
                    && with.cost(actor, birds, skins).is_some()
            });
            if let Some(leaver) = leaver.filter(|_| suits) {
                with.actors[leaver].reasons.remove(0);
                with.actors[leaver].why_it_leaves();
                with.plan = self.plan.take();
                self = with;
                break;
            }
        }
        self.look_after(|actor| !choice.deeds.contains_key(&actor.bird));
        self
    }

    /// The same for a collage.
    pub(super) fn with_trips_on_paper(
        mut self,
        birds: &[Bird],
        skins: &[Skin],
        homes: &[Home],
    ) -> Self {
        let (long, lively) = (self.long(), self.paper.as_ref().map(|paper| paper.lively));
        if long < SHORTEST_TRIP {
            return self;
        }
        let way = |actor: &Actor| homes[actor.bird].wish.way;
        let chosen = (self.actors.iter().enumerate()).filter(|(_, actor)| {
            way(actor) == Some(Way::Leave) && actor.ways.contains(&Way::Leave)
        });
        let mut who = Vec::from_iter(chosen.map(|(k, _)| k));
        let by_itself = who.is_empty() && lively.is_some_and(|lively| lively.lets_leave());
        if by_itself {
            // A bird that has several places would still be there.
            let is_single = |actor: &Actor| {
                let key = homes[actor.bird].key;
                homes.iter().filter(|home| home.key == key).count() == 1
            };
            let all = self.who_leaves(birds, skins, |one| way(one).is_none() && is_single(one));
            who.extend(all.first());
        }
        for who in who {
            let actor = &mut self.actors[who];
            let own = Own::new(self.seed, actor.key);
            let times = once(self.begin, long, &mut own.dice(For::Trip));
            actor.leave(&[times], &self.floor, own);
            actor.way = Way::Leave;
            match by_itself {
                true => actor.why_it_leaves(),
                false => actor.reasons.insert(0, plan::chosen(FLIES_AWAY)),
            }
        }
        self.look_after(|_| true);
        self
    }

    /// The birds that could leave, by their positions among the actors, if nobody else does: the one that suits best is the first.
    /// It is never the only bird.
    fn who_leaves(
        &self,
        birds: &[Bird],
        skins: &[Skin],
        is_open: impl Fn(&Actor) -> bool,
    ) -> Vec<usize> {
        let stays = |actor: &&Actor| actor.role != Role::Fly && !birds[actor.bird].is_decoration;
        let is_alone = self.actors.iter().filter(stays).count() < 2;
        let somebody_leaves = self
            .actors
            .iter()
            .any(|actor| !actor.script.trips.is_empty());
        if is_alone || somebody_leaves || self.long() < SHORTEST_TRIP {
            return Vec::new();
        }
        let all = self.actors.iter().enumerate();
        let all = all.filter(|(_, actor)| is_open(actor) && actor.ways.contains(&Way::Leave));
        let all = all.filter_map(|(k, actor)| Some((self.cost(actor, birds, skins)?, k)));
        let mut all = Vec::from_iter(all);
        all.sort_by(|a, b| a.0.total_cmp(&b.0));
        all.into_iter().map(|(_, k)| k).collect()
    }

    /// How badly this bird suits: a small one near the edge is better than a large one in the middle. `None` if it doesn't at all.
    /// This depends on nobody else, so the same one leaves if another bird has changed.
    fn cost(&self, actor: &Actor, birds: &[Bird], skins: &[Skin]) -> Option<f32> {
        /// How much its height counts, compared with the way to the edge, and how much chance does.
        const SMALL: f32 = 2.0;
        const CHANCE: f32 = 0.4;
        let (bird, skin) = (&birds[actor.bird], &skins[actor.bird]);
        // If the edge of the photo cuts it off, one would see that in the air.
        if actor.is_hidden || actor.flaw.is_some() || skin.rig.is_cut {
            return None;
        }
        let (rect, state) = (self.floor.rect, actor.home()?);
        let far_out = self
            .zones
            .water
            .map(|[far, near]| (far + near) / 2.0 / self.size[1] as f32);
        let is_far = far_out.is_some_and(|line| state.at.y < line);
        if is_far && matches!(state.on, On::Water | On::Shallows) {
            return None;
        }
        let bounds = Rect::around(bird.outline.extremes.iter().copied());
        let shown = actor.body.show(actor.bird, &state, &PLACE, skin);
        let area = shown.bounds(actor.body.half, bounds.center());
        if shared(&area, &rect) < 0.98 {
            return None;
        }
        let (flyer, own) = (actor.flyer(), Own::new(self.seed, actor.key));
        let ways = flights(flyer, &state, &state, &self.floor, own.again(0));
        let is_long =
            |way: &Flight| in_sight(way, flyer, &state, &self.floor) > IN_SIGHT * self.speed;
        if ways.iter().any(is_long) {
            return None;
        }
        let to_edge = (state.at.x - rect.left).min(rect.right - state.at.x);
        let chance = own.dice(For::Leaves).between(0.0, CHANCE);
        Some(2.0 * to_edge / rect.size().x + SMALL * area.size().y + chance)
    }

    /// One or two of the nearest birds look after one that leaves, and one looks up when it comes back. Those that do something else
    /// then are left alone if there are others.
    fn look_after(&mut self, may: impl Fn(&Actor) -> bool) {
        for who in 0..self.actors.len() {
            let own = Own::new(self.seed, self.actors[who].key);
            for (number, trip) in self.actors[who].script.trips.clone().iter().enumerate() {
                let How::Darts(ways) = &trip.how else {
                    continue;
                };
                let mut dice = own.again(number).dice(For::Watches);
                let count = 1 + dice.below(2);
                let [[from, gone], [comes, _]] =
                    [&ways[0], &ways[1]].map(|way| way.ends.map(|end| end.at));
                // They need a moment until they notice it.
                let leaves = trip.leaves + dice.between(0.2, 0.5);
                let others = self.nearest(from, leaves, &may);
                for (number, k) in others.into_iter().take(count).enumerate() {
                    let late = number as f32 * dice.between(0.3, 0.9);
                    self.actors[k].looks_after(gone, leaves + late, &mut dice);
                    // The first one also sees it come back.
                    let lands = trip.lands - 0.2;
                    if number == 0 && self.actors[k].script.idle.is_free(lands, LONG[1]) {
                        self.actors[k].looks_after(comes, lands, &mut dice);
                    }
                }
            }
        }
    }

    /// Those that can look after a bird that leaves this place then. The nearest ones are the first, and those that do something else
    /// then come after all others.
    fn nearest(&self, place: Point, time: f32, may: impl Fn(&Actor) -> bool) -> Vec<usize> {
        let others = self.actors.iter().enumerate().filter(|(_, actor)| {
            actor.body.can.looks && actor.role != Role::Fly && !actor.script.darts() && may(actor)
        });
        let others = others.filter_map(|(k, actor)| {
            let at = actor.script.state(time)?.at;
            let is_busy = !actor.script.idle.is_free(time, LONG[1]);
            Some((is_busy, (at - place).length(), k))
        });
        let mut others = Vec::from_iter(others);
        others.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        others.into_iter().map(|(.., k)| k).collect()
    }

    /// When birds leave and come back in the film, as [events](Self::events).
    pub(super) fn trips(&self) -> Vec<(f32, Event)> {
        let long = self.long();
        let trips = self.actors.iter().enumerate().flat_map(|(k, actor)| {
            let times = actor.script.trips.iter();
            let times =
                times.flat_map(|trip| [(trip.leaves, "flies away"), (trip.lands, "comes back")]);
            times.map(move |(time, text)| (k, actor.key, time, text))
        });
        let trips = trips.map(|(k, key, time, text)| {
            let time = (time - self.begin).rem_euclid(long) / self.speed;
            let event = Event {
                bird: Some(key),
                text: text.into(),
            };
            (k, time, event)
        });
        // A bird that eats instead doesn't leave.
        let follows = |k: usize, time: f32| {
            let world = self.world(time);
            world.is_none_or(|world| world.birds[k].doing == Doing::Script)
        };
        let trips = trips.filter(|(k, time, _)| follows(*k, *time));
        trips.map(|(_, time, event)| (time, event)).collect()
    }
}

impl Actor {
    /// The bird in its place. One that goes around is where it begins.
    fn home(&self) -> Option<State> {
        let state = self.script.at_home(0.0)?;
        let (at, near) = self.script.route.home();
        Some(State {
            facing: side(state.facing > 0.0),
            turn: state.turn,
            on: state.on,
            ..State::new(at, near)
        })
    }
}
