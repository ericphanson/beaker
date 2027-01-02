//! Goes on from a scene that is there. What was decided about a bird stays as long as nobody asks for something else about this bird.
//! So only the gaps are filled: birds that are new or have changed.

use std::collections::BTreeMap;

use beaker_collage::bird::{About, Outline};
use beaker_collage::geometry::Point;
use beaker_collage::reason::{Reason, Source};
use beaker_collage::Bird;

use super::cast::Cast;
use super::{full, once, Plan, Planner, Player, Track, LEFT_OUT, MOMENTS};
use crate::dice::{distinct, For};
use crate::pace::{Way, Wish};
use crate::rig::Rig;
use crate::scene::body::Flight;
use crate::scene::habit::Role;
use crate::scene::route::Route;
use crate::scene::stage::Stage;
use crate::scene::{Actor, Choice, Deed, Scene, Where};
use crate::skin::Skin;

/// All that can be different about one bird in a scene.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Asked {
    about: About,
    outline: Outline,
    rig: Rig,
    wish: Wish,
    place: Option<Where>,
    deeds: Vec<Deed>,
    /// The key of the bird as which it flies away if there is one, and when it does.
    journey: Option<(Option<u32>, Vec<[f32; 2]>)>,
}

/// A bird as beaker had it before somebody has changed it. So it can be exactly that again.
#[derive(Debug, Clone)]
pub(super) struct Kept {
    asked: Asked,
    actor: Actor,
    track: Track,
    /// The loop takes another time since then, or is livelier.
    is_old: bool,
}

/// What was decided about a bird, and what was asked for then.
#[derive(Clone, Copy)]
pub(super) struct Was<'a> {
    asked: &'a Asked,
    pub actor: &'a Actor,
}

impl Asked {
    /// By the keys of the birds.
    pub fn all(
        birds: &[Bird],
        skins: &[Skin],
        choice: &Choice,
        keys: &[u32],
    ) -> BTreeMap<u32, Self> {
        let all = birds.iter().zip(skins).zip(keys).enumerate();
        let all = all.map(|(bird, ((photo, skin), key))| {
            let journey = choice.journeys.get(&bird);
            let key_of = |bird: usize| keys.get(bird).copied();
            let asked = Self {
                about: photo.about.clone(),
                outline: photo.outline.clone(),
                rig: skin.rig.clone(),
                wish: choice.wishes.get(&bird).copied().unwrap_or_default(),
                place: choice.places.get(&bird).cloned(),
                deeds: choice.deeds.get(&bird).cloned().unwrap_or_default(),
                journey: journey.map(|one| (one.flying.and_then(key_of), one.away.clone())),
            };
            (*key, asked)
        });
        all.collect()
    }

    /// Whether beaker decides everything about the bird.
    fn is_open(&self) -> bool {
        let is_asked = self.place.is_some() || !self.deeds.is_empty() || self.journey.is_some();
        self.wish == Wish::default() && !is_asked
    }

    /// Whether this is the same, and only the joints or the species of the bird were not known before.
    fn only_lacked(&self, now: &Self) -> bool {
        let (old, new) = (&self.about, &now.about);
        let has_new = (old.joints.is_none() && new.joints.is_some())
            || (old.names.is_none() && new.names.is_some());
        let known = Self {
            about: About {
                joints: old.joints.or(new.joints),
                names: old.names.clone().or_else(|| new.names.clone()),
                ..old.clone()
            },
            rig: now.rig.clone(),
            ..self.clone()
        };
        has_new && known == *now
    }
}

/// One in so many places is for birds in the air, as long as some can come.
const IN_AIR: usize = 6;

/// Fills the gaps of a scene, see [`Scene::fill`].
pub(in crate::scene) fn fill(
    before: &Scene,
    birds: &[Bird],
    skins: &[Skin],
    choice: &Choice,
) -> Scene {
    let Some(mut old) = before.plan_for(choice).cloned() else {
        return super::plan(birds, skins, choice, before.stage_for(choice), &[]);
    };
    let was_wanted = old.wanted();
    let keys = distinct(&choice.keys, birds.len());
    let asked = Asked::all(birds, skins, choice, &keys);
    let sizes = std::mem::replace(&mut old.choice.sizes, choice.sizes);
    if old.choice == *choice && old.asked == asked && old.keys == keys {
        let mut original = before.plan.as_ref().and_then(|plan| plan.original.clone());
        if sizes != choice.sizes {
            old.choice.sizes = sizes;
            let first = original.get_or_insert_with(|| old.clone().into());
            old = (**first).clone();
            if old.choice.sizes != choice.sizes {
                old.resize(birds, skins, choice);
            }
        }
        let mut scene = old.scene(
            before.wind.clone(),
            before.suiting.clone(),
            before.left_out.clone(),
        );
        if let Some(plan) = &mut scene.plan {
            plan.original = original;
        }
        return scene;
    }
    old.choice.sizes = sizes;
    let moves_otherwise = old.recall(&asked);
    let takes_as_long = choice.lively == old.choice.lively && choice.seconds == old.choice.seconds;
    if !takes_as_long {
        old.stretch(choice.seconds * choice.lively.possible().speed);
    }
    let left_out = old.renumber(keys, &before.left_out);
    let is_same = |bird: usize| {
        let key = &old.keys[bird];
        old.asked.get(key) == asked.get(key) && !moves_otherwise.contains(key)
    };
    let player = |bird: usize| {
        let (photo, skin, key) = (&birds[bird], &skins[bird], old.keys[bird]);
        let mut player = Player::new(bird, photo, skin, key, choice, Some(&old.stage));
        let actor = old.actors.iter().find(|actor| actor.bird == bird);
        player.was = actor.map(|actor| Was {
            asked: &old.asked[&key],
            actor,
        });
        player.is_extra &= player.was.is_none();
        player
    };

    // Nobody else comes because something has changed about one bird.
    let is_called = |player: &Player| {
        player.is_placed() || player.is_wanted && !was_wanted.contains(&player.key)
    };
    // Those that were left out can come if there can be more now, or if nobody waits for better ones any more.
    let waited = old.choice.expected > 0 && choice.expected == 0;
    let has_more = choice.most > old.choice.most || waited;
    let can_come = |player: &Player| {
        let is_known = left_out.contains_key(&player.bird) && is_same(player.bird);
        !is_known || is_called(player) || has_more
    };
    let there = (0..birds.len()).filter(|bird| !choice.coming.contains(bird));
    let all = Vec::from_iter(there.map(player).filter(can_come));
    // Somebody only leaves if the number has changed, and not because a person puts another one in.
    let there = all.iter().filter(|one| one.was.is_some() || is_called(one));
    let most = match choice.most == old.choice.most {
        true => choice.most.max(there.count()),
        false => choice.most,
    };
    let most = Choice {
        most,
        ..choice.clone()
    };
    let mut cast = Cast::new(all, &most, Some(&old.stage), old.in_picture(), &[]);
    let (_, suiting, _) = cast.stage(Some(&old.stage), false);

    let mut planner = old.clone();
    planner.remember(&asked);
    (planner.choice, planner.asked) = (choice.clone(), asked.clone());
    for actor in &old.actors {
        if !cast.players.iter().any(|player| player.bird == actor.bird) {
            planner.take_out(actor.bird);
            planner.kept.remove(&old.keys[actor.bird]);
        }
    }
    if !takes_as_long {
        planner.passes.clear();
        planner.begins.clear();
        planner.set_times(&cast.players);
    }

    // First those that have changed, and then new ones, from the best one.
    let rank = |player: &Player| {
        let rank = cast.ranks.iter().position(|bird| *bird == player.bird);
        rank.filter(|_| player.was.is_none())
    };
    cast.players.sort_by_key(rank);
    let later = cast.later.into_iter().filter(|player| player.was.is_none());
    let mut others = Vec::new();
    let mut gaps = Vec::new();
    for player in cast.players.into_iter().chain(later) {
        if let Some(Was { actor, .. }) = player.was {
            others.push(Player {
                role: actor.role,
                size: actor.body.size,
                ..player.clone()
            });
            let mut flying = actor.body.flight.iter().map(|flight| flight.bird);
            if takes_as_long && is_same(player.bird) && flying.all(is_same) {
                continue;
            }
        }
        gaps.push(player);
    }
    // Birds in the air get the places that were kept for them, and the others share the rest. Somebody's own choice comes first.
    let flies = |role: Role| role == Role::Fly;
    let in_air = planner.actors.iter().filter(|actor| flies(actor.role));
    let mut kept = (cast.most / IN_AIR).saturating_sub(in_air.count());
    let is_new = |player: &Player| player.was.is_none() && flies(player.role);
    let new = Vec::from_iter(gaps.iter().filter(|one| is_new(one)).map(|one| one.bird));
    let first = &new[..kept.min(new.len())];
    gaps.sort_by_key(|one| one.was.is_none() && !is_called(one) && !first.contains(&one.bird));
    if choice.expected == 0 || cast.rests {
        kept = 0;
    }
    let mut reasons = Vec::new();
    for one in gaps {
        let (is_new, in_air) = (one.was.is_none(), flies(one.role));
        let most = cast.most - if in_air || is_called(&one) { 0 } else { kept };
        if is_new && planner.actors.len() >= most {
            reasons.push((one.bird, full(planner.actors.len())));
            continue;
        }
        let bird = one.bird;
        // It moves better once its joints are known. But if it was somewhere else then, it goes on as it is.
        let was = one
            .was
            .filter(|was| was.asked.only_lacked(&asked[&one.key]));
        let before = was.map(|_| (planner.clone(), others.clone()));
        planner.take_out(bird);
        others.retain(|other| other.bird != bird);
        // If nobody was there before, one of the birds can fly away, as in a new scene.
        let pair = cast.journeys.iter().find(|(who, ..)| *who == bird);
        let pair = pair.map(|(_, flying, _)| {
            let mut dice = one.own.dice(For::Trip);
            let away = once(planner.begin, planner.long, &mut dice);
            (flying.as_ref().map(|flying| flying.bird), vec![away])
        });
        let journey = planner.journey(&one).or(pair);
        (planner.away).extend(journey.iter().map(|(_, away)| (bird, away.clone())));
        match planner.come(one, &others) {
            Ok(one) => {
                if let Some((flying, _)) = journey {
                    planner.leave(&one, flying.map(player).as_ref(), None);
                }
                others.push(one);
                kept -= usize::from(is_new && in_air).min(kept);
            }
            Err(why) => reasons.push((bird, why)),
        }
        if let Some(before) = before {
            if !planner.goes_on_as_in(&before.0, bird) {
                (planner, others) = before;
            }
        }
    }

    // What was true before is still true, apart from birds that have been tried again.
    let same = left_out.iter().map(|(bird, why)| (*bird, why.clone()));
    reasons.extend(same.filter(|(bird, _)| is_same(*bird) && !has_more));
    reasons.extend(cast.left_out);
    let is_there = |bird: usize| {
        let is_it = |actor: &Actor| {
            actor.bird == bird || actor.in_flight().is_some_and(|(flying, _)| flying == bird)
        };
        planner.actors.iter().any(is_it)
    };
    let mut left_out = BTreeMap::new();
    for (bird, why) in reasons {
        if !is_there(bird) {
            left_out.entry(bird).or_insert(why);
        }
    }
    let wind = match takes_as_long {
        true => before.wind.clone().with(choice.wind),
        false => planner.wind(),
    };
    if choice.sizes != old.choice.sizes {
        planner.resize(birds, skins, choice);
    }
    planner.scene(wind, suiting, left_out.into_iter().collect())
}

/// Gives new places to the birds of a scene, see [`Scene::rearrange`].
pub(in crate::scene) fn rearrange(
    before: &Scene,
    birds: &[Bird],
    skins: &[Skin],
    choice: &Choice,
) -> Scene {
    let stage = before.stage_for(choice);
    let Some(old) = before.plan_for(choice) else {
        return super::plan(birds, skins, choice, stage, &[]);
    };
    let (keys, was_wanted) = (distinct(&choice.keys, birds.len()), old.wanted());
    let is_called = |bird: &usize| {
        let is_placed = choice.places.get(bird).is_some_and(|one| one.at.is_some());
        is_placed || choice.wanted.contains(bird) && !was_wanted.contains(&keys[*bird])
    };
    let now = |bird: usize| keys.iter().position(|key| *key == old.keys[bird]);
    let there = Vec::from_iter(old.actors.iter().filter_map(|actor| now(actor.bird)));
    let stays = |bird: &usize| there.contains(bird) || is_called(bird);
    let left_out = before.left_out.iter();
    let left_out = left_out.filter_map(|(bird, why)| Some((now(*bird)?, why.clone())));
    let left_out = Vec::from_iter(left_out.filter(|(bird, _)| !is_called(bird)));
    let most = Choice {
        most: (choice.most).max((0..birds.len()).filter(stays).count()),
        squeeze: true,
        ..choice.clone()
    };
    let mut scene = super::plan(birds, skins, &most, stage, &left_out);
    if let Some(Plan { now: planner, .. }) = &mut scene.plan {
        planner.choice = choice.clone();
    }
    scene
}

impl Scene {
    /// Whether birds can keep their places with this choice. Otherwise, [`fill`](Self::fill) plans everything again.
    pub fn suits(&self, choice: &Choice) -> bool {
        self.plan_for(choice).is_some()
    }

    fn plan_for(&self, choice: &Choice) -> Option<&Planner> {
        let planner = &self.plan.as_ref()?.now;
        (planner.has_begun() && planner.suits(choice)).then_some(planner)
    }

    /// The stage of this scene if nobody asks for another one. So birds that have come later don't bring another one when somebody
    /// turns a phone.
    fn stage_for(&self, choice: &Choice) -> Option<&Stage> {
        let planner = &self.plan.as_ref()?.now;
        let what = |choice: &Choice| (choice.stage.clone(), choice.seed, choice.plants.clone());
        let is_same = what(choice) == what(&planner.choice);
        (planner.has_begun() && is_same).then_some(&self.stage)
    }

    /// Whether it is the same place, where most birds that are in both scenes have the same places.
    pub fn has_places_of(&self, other: &Self) -> bool {
        let start = |scene: &Self, key: u32| {
            let Planner { keys, actors, .. } = &scene.plan.as_ref()?.now;
            let actor = actors.iter().find(|actor| keys[actor.bird] == key)?;
            Some(actor.script.route.start())
        };
        let both = self.plan.iter().flat_map(|plan| &plan.now.keys);
        let both = both.filter_map(|key| Some((start(self, *key)?, start(other, *key)?)));
        let (same, others): (Vec<_>, Vec<_>) =
            both.partition(|(one, other)| (*one - *other).length() < 1e-3);
        let is_here = (&self.stage, self.size, self.part) == (&other.stage, other.size, other.part);
        is_here && (others.is_empty() || same.len() > others.len())
    }
}

impl Planner {
    /// The keys of the birds that somebody has chosen one by one.
    fn wanted(&self) -> Vec<u32> {
        let wanted = self.choice.wanted.iter();
        wanted
            .filter_map(|bird| self.keys.get(*bird).copied())
            .collect()
    }

    /// Gives the birds their positions in another list, in which some can be missing, and returns why the others were left out.
    fn renumber(
        &mut self,
        keys: Vec<u32>,
        left_out: &[(usize, Reason)],
    ) -> BTreeMap<usize, Reason> {
        let before = std::mem::replace(&mut self.keys, keys);
        let now = |bird: usize| self.keys.iter().position(|key| *key == before[bird]);
        let mut left_out = Vec::from_iter(left_out.iter().cloned());
        for actor in &self.actors {
            // This is only another photo of a bird that is there.
            let why = Reason::new("In the air in its photo", Source::Photo, LEFT_OUT);
            let why = why.because("it flies in your photo");
            left_out.extend(actor.in_flight().map(|(flying, _)| (flying, why)));
        }
        let renumber = |actor: &mut Actor| {
            let Some(bird) = now(actor.bird) else {
                return false;
            };
            actor.bird = bird;
            let flight = actor.body.flight.take();
            actor.body.flight = flight.and_then(|flight| {
                let bird = now(flight.bird)?;
                Some(Flight { bird, ..flight })
            });
            if actor.body.flight.is_none() && !actor.script.darts() {
                actor.script.trips.clear();
            }
            true
        };
        let all = std::mem::take(&mut self.actors).into_iter();
        for (mut actor, track) in all.zip(std::mem::take(&mut self.tracks)) {
            if renumber(&mut actor) {
                self.actors.push(actor);
                self.tracks.push(track);
            }
        }
        self.kept.retain(|_, kept| renumber(&mut kept.actor));
        let away = self
            .actors
            .iter()
            .filter(|actor| !actor.script.trips.is_empty());
        let away = away.map(|actor| (actor.bird, actor.away()));
        self.away = away.collect();
        let left_out = left_out.into_iter();
        left_out
            .filter_map(|(bird, why)| Some((now(bird)?, why)))
            .collect()
    }

    /// As which bird this one flies away if there is one, and when. If nobody has chosen that, it does so as before.
    fn journey(&self, player: &Player) -> Option<(Option<usize>, Vec<[f32; 2]>)> {
        let Some(journey) = self.choice.journeys.get(&player.bird) else {
            let Was { actor, .. } = player.was.filter(|was| was.asked.journey.is_none())?;
            let flying = actor.in_flight().map(|(flying, _)| flying);
            let goes_on = flying.is_some() || player.leaves && actor.script.darts();
            return goes_on.then(|| (flying, actor.away()));
        };
        let speed = self.choice.lively.possible().speed;
        let away = journey.away.iter().map(|[leaves, lands]| {
            let from = self.time_of(*leaves);
            [from, from + speed * (lands - leaves)]
        });
        let mut away = Vec::from_iter(away);
        if away.is_empty() {
            away.push(once(self.begin, self.long, &mut player.own.dice(For::Trip)));
        }
        Some((journey.flying, away))
    }

    /// Whether there is something that can stay: birds, or the place if some were to come.
    fn has_begun(&self) -> bool {
        !self.actors.is_empty() || self.choice.expected > 0
    }

    /// Whether everything that was decided can stay with this choice.
    fn suits(&self, choice: &Choice) -> bool {
        let old = &self.choice;
        let is_same_stage = choice.stage == old.stage || choice.stage.as_ref() == Some(&self.stage);
        is_same_stage
            && choice.plants == old.plants
            && choice.part == old.part
            && choice.plot == old.plot
            && choice.size == old.size
            && choice.seed == old.seed
    }

    /// Fits everything into a loop that takes so long.
    fn stretch(&mut self, long: f32) {
        let times = long / self.long;
        self.long = long;
        self.begin *= times;
        for actor in &mut self.actors {
            actor.stretch(long);
        }
        for kept in self.kept.values_mut() {
            kept.actor.stretch(long);
            kept.is_old = true;
        }
    }

    /// Keeps the birds about which somebody asks for something for the first time.
    fn remember(&mut self, asked: &BTreeMap<u32, Asked>) {
        for (actor, track) in self.actors.iter().zip(&self.tracks) {
            let key = self.keys[actor.bird];
            let before = &self.asked[&key];
            if before.is_open() && asked.get(&key).is_some_and(|now| !now.is_open()) {
                let kept = Kept {
                    asked: before.clone(),
                    actor: actor.clone(),
                    track: track.clone(),
                    is_old: false,
                };
                self.kept.insert(key, kept);
            }
        }
    }

    /// Lets birds be as beaker had them if nobody asks for anything else any more. Returns the keys of those that have to move in
    /// another way than then.
    fn recall(&mut self, asked: &BTreeMap<u32, Asked>) -> Vec<u32> {
        let is_open = |key: &u32| asked.get(key).is_some_and(Asked::is_open);
        let open = Vec::from_iter(self.kept.keys().copied().filter(is_open));
        let mut old = Vec::new();
        for key in open {
            let Some(kept) = self.kept.remove(&key) else {
                continue;
            };
            self.take_out(kept.actor.bird);
            self.actors.push(kept.actor);
            self.tracks.push(kept.track);
            self.asked.insert(key, kept.asked);
            old.extend(kept.is_old.then_some(key));
        }
        old
    }

    /// Lets a bird stand, sit or fly exactly where it did before. Returns whether it goes the same way in the same size.
    fn goes_on_as_in(&mut self, before: &Self, bird: usize) -> bool {
        let is_it = |actor: &&mut Actor| actor.bird == bird;
        let now = self.actors.iter_mut().find(is_it);
        let old = before.actors.iter().find(|actor| actor.bird == bird);
        let Some((now, old)) = now.zip(old) else {
            return false;
        };
        // Nobody sees such a difference.
        let is_near = |a: f32, b: f32| (a - b).abs() < 0.005;
        let is_same = |time: f32| match (now.script.state(time), old.script.state(time)) {
            (Some(now), Some(old)) => {
                (now.at - old.at).length() < 0.005
                    && is_near(now.near, old.near)
                    && is_near(now.facing, old.facing)
            }
            (now, old) => now.is_none() == old.is_none(),
        };
        let mut times = (0..4 * MOMENTS).map(|k| k as f32 / (4 * MOMENTS) as f32 * self.long);
        let is_same = now.body.view == old.body.view
            && is_near(now.body.size / old.body.size, 1.0)
            && times.all(is_same);
        // Its feet may be a little beside the point where they seemed to be.
        now.body.base = old.body.base;
        is_same
    }

    fn take_out(&mut self, bird: usize) {
        if let Some(number) = self.actors.iter().position(|actor| actor.bird == bird) {
            self.actors.remove(number);
            self.tracks.remove(number);
        }
        self.away.retain(|(who, _)| *who != bird);
    }
}

impl Actor {
    /// Fits everything that it does into a loop that takes so long.
    fn stretch(&mut self, long: f32) {
        let times = long / self.script.long;
        self.script.route.stretch(times, long);
        self.script.long = long;
        for trip in &mut self.script.trips {
            trip.leaves *= times;
            trip.lands *= times;
        }
    }

    /// When it leaves and when it is back.
    fn away(&self) -> Vec<[f32; 2]> {
        let trips = self.script.trips.iter();
        trips.map(|trip| [trip.leaves, trip.lands]).collect()
    }
}

impl<'a> Player<'a> {
    /// Somebody has chosen it, or it is there already.
    pub fn is_sure(&self) -> bool {
        self.is_wanted || self.was.is_some()
    }

    /// What it did before, if it can stay in its place: it still stands, swims, sits or flies, and nobody wants it elsewhere.
    pub fn place_before(&self) -> Option<&'a Actor> {
        let Was { asked, actor } = self.was?;
        let chosen = |place: Option<&Where>| place.map(|place| (place.at, place.on.clone()));
        let chosen = |place| chosen(place).filter(|(at, on)| at.is_some() || on.is_some());
        let (wish, before) = (self.wish, asked.wish);
        let is_same = actor.role == self.role
            && chosen(self.place) == chosen(asked.place.as_ref())
            && (wish.side.is_none() || wish.side == before.side)
            // Each way through the air has its own places.
            && (self.role != Role::Fly || wish.way == before.way);
        is_same.then_some(actor)
    }

    /// Where it was.
    pub fn point_before(&self) -> Option<Point> {
        self.place_before().map(|actor| actor.script.route.start())
    }

    /// To which side it looked there.
    pub fn faced_right(&self) -> Option<bool> {
        match &self.place_before()?.script.route {
            Route::Sit(sit) => Some(sit.goes_right),
            Route::Float(float) => Some(float.goes_right),
            _ => None,
        }
    }

    /// How large it was there, if it still looks the same and nobody wants another size.
    pub fn size_before(&self) -> Option<f32> {
        let (Was { asked, .. }, actor) = (self.was?, self.place_before()?);
        let size = |place: Option<&Where>| place.map(|place| (place.height, place.scale));
        let is_same = asked.about == self.photo.about
            && asked.outline == self.photo.outline
            && size(self.place) == size(asked.place.as_ref());
        is_same.then_some(actor.body.size)
    }

    /// Whether it sat on something, although it stands on the ground in its photo.
    pub fn was_up(&self) -> bool {
        let sat = self.was.is_some_and(|was| was.actor.role == Role::Perch);
        sat && self.role == Role::Walk
    }

    /// Its way through the air or in the pod, if it still does the same.
    pub fn flight_before(&self, way: Way) -> Option<Route> {
        self.flight_as(self.place_before()?, way)
    }

    /// The same way as that of another bird, which may be this one in another place.
    pub fn flight_as(&self, actor: &Actor, way: Way) -> Option<Route> {
        if actor.way != way {
            return None;
        }
        let mut route = actor.script.route.clone();
        match &mut route {
            Route::Pass(passes) => {
                for pass in passes {
                    pass.outside = (self.half().x + 0.3) * self.size * pass.near;
                }
            }
            Route::Circle(_) | Route::Hover(_) | Route::Approach(_) | Route::Swim(_) => {}
            _ => return None,
        }
        Some(route)
    }
}
