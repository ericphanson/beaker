//! Scenes in which people do something: they put food somewhere, or tap a bird. `docs/development/world.md` explains how the birds
//! decide what to do then.

use std::collections::VecDeque;
use std::sync::Arc;

use beaker_collage::geometry::{median, Point, Rect};
use beaker_collage::reason::{Reason, Source};
use beaker_collage::traits::{Foraging, Gait, Life, Offer};
use beaker_collage::Bird;
use beaker_world::kit::{self, Event};
use beaker_world::{Doing, Floor, Goes, Input, Mind, On, Record, Taste, Travel, World, STEPS};

use super::body::Body;
use super::route::rate;
use super::{plan, Actor, Choice, Plant, Role, Scene, Shown};
use crate::skin::Skin;
use crate::state::State;
use crate::sway::{Load, Moved};

/// How fast a bird swims to something, in units per second. This is the speed of those that swim around.
const SWIMS: f32 = 0.9;

/// What happens in a loop from its beginning to its end.
#[derive(Debug, Clone)]
pub(super) struct Play {
    /// Consecutive steps. A film keeps all of them and a game keeps the ones ahead of the screen.
    worlds: Arc<VecDeque<World>>,
    /// The visitors that sit on plants, each with the position of the plant.
    loads: Arc<[(usize, Load)]>,
}

impl Play {
    /// The states of all birds so many seconds of their time after the beginning. `scripts` are those of their scripts at this
    /// moment. A bird that follows its script does exactly what that says, also between two steps.
    pub fn states(
        &self,
        passed: f32,
        scripts: impl Iterator<Item = Option<State>>,
    ) -> Vec<Option<State>> {
        let last = self.worlds.len() - 1;
        let steps = (passed * STEPS as f32 - self.worlds[0].step as f32).clamp(0.0, last as f32);
        let step = steps.floor();
        let [before, after] =
            [0, 1].map(|next| &self.worlds[(step as usize + next).min(last)].birds);
        let birds = before.iter().zip(after).zip(scripts);
        let states = birds.map(|((before, after), script)| {
            if (before.doing, after.doing) == (Doing::Script, Doing::Script) {
                return script;
            }
            match (&before.state, &after.state) {
                (Some(before), Some(after)) => Some(before.between(after, steps - step)),
                // A visitor is outside of the picture then.
                _ if after.bird.mind == Mind::Visits => None,
                _ => script,
            }
        });
        states.collect()
    }

    /// The birds that bend a plant at this moment.
    pub fn loads(&self, plant: usize, passed: f32) -> Vec<&Load> {
        /// So many seconds after a bird has left, nobody can see the plant swing because of it.
        const SWINGS: f32 = 9.0;
        let loads = self.loads.iter().filter(|(its, load)| {
            *its == plant && load.from < passed && passed < load.until + SWINGS
        });
        loads.map(|(_, load)| load).collect()
    }
}

/// A scene that keeps playing across loop boundaries. Times are seconds since playback began.
/// The studio can redraw any frame from the last displayed one onward.
pub struct Game {
    scene: Scene,
    record: Record,
}

impl Game {
    /// Until the first input all birds follow their scripts, so we can start at the current step.
    pub fn new(scene: &Scene, skins: &[Skin], now: f32) -> Self {
        use beaker_world::Script;
        let record = scene.record(skins, Vec::new());
        let mut world = record.world(scene);
        world.step = scene.step(now);
        for actor in &mut world.birds {
            actor.state = scene.state(actor.bird.key, world.step);
        }
        let mut scene = scene.clone();
        scene.play = Some(Play {
            worlds: Arc::new(VecDeque::from([world])),
            loads: Arc::default(),
        });
        Self { scene, record }
    }

    pub fn record(&self) -> &Record {
        &self.record
    }

    /// Keep the world just before this step. Several inputs can arrive for the same step.
    pub fn input(&mut self, time: f32, input: Input) {
        let step = self.scene.step(time);
        let play = self.scene.play.as_mut().unwrap();
        let worlds = Arc::make_mut(&mut play.worlds);
        let index = step - worlds[0].step;
        worlds.truncate(index as usize + 1);
        self.record.inputs.push((step, input));
    }

    /// Forget the past only when the screen catches up. Returns whether playback can resume the ordinary loop.
    pub fn shown(&mut self, time: f32) -> bool {
        let step = self.scene.step(time);
        let play = self.scene.play.as_mut().unwrap();
        let worlds = Arc::make_mut(&mut play.worlds);
        while worlds.len() > 1 && worlds[0].step < step {
            worlds.pop_front();
        }
        let world = &worlds[0];
        world.step >= self.record.end()
            && world.things.is_empty()
            && world.birds.iter().all(|actor| actor.doing == Doing::Script)
    }

    /// Advance through the next step so the same interpolation works for live playback and films.
    pub fn at(&mut self, time: f32) -> &Scene {
        let step = self.scene.step(time);
        let mut play = self.scene.play.take().unwrap();
        let worlds = Arc::make_mut(&mut play.worlds);
        while worlds.back().unwrap().step <= step {
            let mut world = worlds.back().unwrap().clone();
            world.step(&self.record.at(world.step), &self.scene);
            worlds.push_back(world);
        }
        self.scene.play = Some(play);
        &self.scene
    }
}

/// A step of the world is 1/30 s of the time of the birds.
impl beaker_world::Script for Scene {
    fn state(&self, key: u32, step: u32) -> Option<State> {
        let actor = self.actors.iter().find(|actor| actor.key == key)?;
        actor.script.state(self.begin + step as f32 / STEPS as f32)
    }

    fn faint(&self, key: u32, area: &Rect) -> f32 {
        let mut actors = self.actors.iter();
        let own = actors.find(|actor| actor.key == key);
        let own = own.map_or(0.0, |actor| actor.lightness);
        let camera = self.camera();
        let corners = [[area.left, area.top], [area.right, area.bottom]];
        let corners = corners.map(|[x, y]| camera.to_canvas(Point::new(x, y)));
        let [width, height] = self.size.map(|side| side as f32);
        let area = Rect::around(corners);
        self.tones
            .faint(own, &area, Point::new(width, height), &self.part)
    }
}

impl Scene {
    /// A scene for [visitors](Input::Open). They take turns, so there are also those for which there is no room beside the others.
    pub fn for_visitors(birds: &[Bird], skins: &[Skin], choice: &Choice) -> Self {
        /// More of them are never there at the same time, so they don't have to be smaller.
        const TOGETHER: usize = 6;
        let first = Choice {
            most: choice.most.min(TOGETHER),
            ..choice.clone()
        };
        let mut scene = plan::plan(birds, skins, &first, None, &[]);
        // The others come to the same place
        let mut choice = Choice {
            stage: Some(scene.stage.clone()),
            part: Some(scene.part),
            ..choice.clone()
        };
        let most = choice.most;
        let mut flying = Vec::new();
        loop {
            let (fly, rest) = std::mem::take(&mut scene.actors)
                .into_iter()
                .partition(|actor| actor.role == Role::Fly);
            scene.actors = rest;
            flying.extend(Vec::from_iter(fly).iter().map(|actor: &Actor| {
                let why = Reason::new("It flies in its photo", Source::Photo, "Left out");
                (actor.bird, why.because("visitors sit, stand or swim"))
            }));
            choice.most = most.saturating_sub(scene.actors.len()).min(TOGETHER);
            let there = scene.actors.iter().map(|actor| {
                let why = actor.reasons.first().cloned();
                (actor.bird, why.expect("there is one for its role"))
            });
            let there = Vec::from_iter(there.chain(flying.iter().cloned()));
            let others = match choice.most {
                0 => None,
                _ => Some(plan::plan(birds, skins, &choice, None, &there)),
            };
            let Some(others) = others.filter(|others| !others.actors.is_empty()) else {
                let is_there = |bird: usize| scene.actors.iter().any(|actor| actor.bird == bird);
                let is_other = |bird: usize| flying.iter().all(|(other, _)| *other != bird);
                scene
                    .left_out
                    .retain(|(bird, _)| !is_there(*bird) && is_other(*bird));
                scene.left_out.extend(flying);
                return scene;
            };
            // Birds are smaller if many of them have to fit beside each other
            let times = scene.scale().zip(others.scale());
            let times = times.map_or(1.0, |(here, there)| here / there);
            scene.actors.extend(others.actors.into_iter().map(|actor| {
                let size = times * actor.body.size;
                let body = Body { size, ..actor.body };
                Actor { body, ..actor }
            }));
        }
    }

    /// How large birds are here, compared with their true sizes.
    fn scale(&self) -> Option<f32> {
        self.scale_of(|_| true)
    }

    /// The same for some of them.
    fn scale_of(&self, which: impl Fn(&Actor) -> bool) -> Option<f32> {
        let actors = self.actors.iter().filter(|actor| which(actor));
        median(actors.filter_map(|actor| {
            let size = actor.traits?.size(false);
            Some(actor.body.size / size.sqrt())
        }))
    }

    /// The same scene, in which people do this. Each input has the step of the world at which it happens: see [`Scene::step`].
    pub fn with_inputs(mut self, skins: &[Skin], inputs: Vec<(u32, Input)>) -> Self {
        if inputs.iter().any(|(_, input)| *input == Input::Open) {
            self.floor = self.with_perches();
            for actor in &mut self.actors {
                // Visitors decide for themselves when they come and go.
                actor.never_leaves();
                // Birds that only sit in the scene can also stand on the ground.
                actor.body.has_shadow |= actor.role == Role::Perch && self.paper.is_none();
            }
        }
        let record = self.record(skins, inputs);
        let mut world = record.world(&self);
        world.take(&record.at(0));
        let count = (self.long() * STEPS as f32).ceil() as u32;
        let mut worlds = vec![world.clone()];
        for step in 0..count.max(1) {
            let inputs = if step > 0 {
                record.at(step)
            } else {
                Vec::new()
            };
            world.step(&inputs, &self);
            worlds.push(world.clone());
        }
        self.play = Some(Play {
            loads: self.loads(&worlds).into(),
            worlds: Arc::new(worlds.into()),
        });
        self
    }

    /// Where birds can go.
    pub fn floor(&self) -> &Floor {
        &self.floor
    }

    /// What happens, each with the second of the film: who flies away and comes back, and what birds do because of the inputs. Birds
    /// have the names of their species there.
    pub fn events(&self) -> Vec<(f32, Event)> {
        let worlds = self
            .play
            .iter()
            .flat_map(|play| play.worlds.iter().zip(play.worlds.iter().skip(1)));
        let name = |key: u32| {
            let actor = self.actors.iter().find(|actor| actor.key == key);
            // The names of groups are plural.
            let actor = actor.filter(|actor| actor.is_species);
            let name = actor.and_then(|actor| actor.name.clone());
            name.unwrap_or_else(|| "another bird".into())
        };
        let events = worlds.flat_map(|(before, after)| {
            let time = after.step as f32 / (self.speed * STEPS as f32);
            let events = kit::tell(before, after, name);
            events.into_iter().map(move |event| (time, event))
        });
        let events = events.chain(self.trips());
        let mut events = Vec::from_iter(events.filter(|(time, _)| *time < self.seconds));
        events.sort_by(|a, b| a.0.total_cmp(&b.0));
        events
    }

    /// The step of the world at a moment of the film.
    pub fn step(&self, time: f32) -> u32 {
        (time * self.speed * STEPS as f32) as u32
    }

    /// The world at a moment of the film. `None` without [inputs](Self::with_inputs).
    pub fn world(&self, time: f32) -> Option<&World> {
        let worlds = &self.play.as_ref()?.worlds;
        let index = self.step(time).checked_sub(worlds.front()?.step)?;
        worlds.get(index as usize).or(worlds.back())
    }

    /// How many birds are still on their way at the end. They jump when the film begins again.
    pub fn away(&self) -> usize {
        let world = self.world(self.seconds);
        let birds = world.iter().flat_map(|world| &world.birds);
        let is_away = |actor: &&beaker_world::Actor| match actor.bird.mind {
            Mind::Visits => actor.state.is_some(),
            _ => actor.doing.goes(),
        };
        birds.filter(is_away).count()
    }

    /// Everything that decides what happens in the world of this scene, apart from the scripts of the birds.
    pub fn record(&self, skins: &[Skin], inputs: Vec<(u32, Input)>) -> Record {
        let birds = self
            .actors
            .iter()
            .map(|actor| self.bird(actor, &skins[actor.bird]));
        let has_visits = inputs.iter().any(|(_, input)| *input == Input::Open);
        Record {
            birds: birds.collect(),
            seed: if has_visits { self.seed as u32 } else { 0 },
            inputs,
            ..Record::on(self.floor.clone())
        }
    }

    /// What the world has to know about a bird.
    fn bird(&self, actor: &Actor, skin: &Skin) -> beaker_world::Bird {
        let body = &actor.body;
        let side = if body.looks_right() { 1.0 } else { -1.0 };
        let bill = body.can.picks.and_then(|picks| skin.bill(&picks.down));
        let reach = bill.map_or(body.half.x, |bill| (bill.x - body.base.x) * side);
        let travel = match actor.role {
            Role::Fly => Travel::Flies,
            _ if !actor.can_go || body.can.picks.is_none() => Travel::Stays,
            Role::Swim => Travel::Swims { speed: SWIMS },
            _ => {
                let stands = body.stand(skin);
                Travel::Walks {
                    step: body.step(skin),
                    rate: rate(body.gait, stands.is_some(), actor.role == Role::Wade),
                    // The body is above one foot after a quarter of a step, and above the other one after three quarters.
                    phase: stands.map_or(0.0, |stands| (0.25 - stands).rem_euclid(0.5)),
                }
            }
        };
        let home = actor.script.at_home(self.begin);
        let (at, near) = home.map_or((Point::default(), 1.0), |state| (state.at, state.near));
        let usual = match actor.role {
            Role::Perch => self.near_perch(actor.perch),
            _ => self.floor.sizes.at(at.y),
        };
        beaker_world::Bird {
            key: actor.key,
            size: body.size,
            near: near / usual,
            half: body.half.x,
            high: body.base.y + body.half.y,
            reach,
            travel,
            mind: Mind::Food,
            home: at,
            taste: self.taste(actor, skin),
        }
    }

    /// What the world has to know about a visitor.
    fn taste(&self, actor: &Actor, skin: &Skin) -> Taste {
        /// Without a trait, a bird eats a little of everything.
        const SOME: f32 = 0.2;
        let traits = actor.traits.as_ref();
        let diet = traits.and_then(|traits| traits.diet);
        let foraging = traits.and_then(|traits| traits.foraging);
        let heights = foraging.map_or([33; 3], |found: Foraging| {
            let high = found.midstory + found.canopy + found.air;
            [found.ground + found.water, found.understory, high]
        });
        // Birds that hop live in bushes and trees, too.
        let grips = traits.map_or(actor.role == Role::Perch, |traits| {
            matches!(traits.life, Life::Percher | Life::Mixed)
                || matches!(traits.gait, Gait::Hops | Gait::Climbs)
        });
        let mut others = self.actors.iter();
        let same = others.position(|other| other.name.is_some() && other.name == actor.name);
        let body = &actor.body;
        Taste {
            likes: Offer::ALL.map(|offer| diet.map_or(SOME, |diet| diet.part(offer))),
            heights: heights.map(|part| f32::from(part) / 100.0),
            grams: actor.grams(),
            kind: same.map_or(actor.key, |same| self.actors[same].key),
            company: traits.map_or(0.0, |traits| traits.company),
            grips,
            sits: matches!(actor.role, Role::Perch | Role::Walk),
            hides_feet: actor.role != Role::Swim && skin.rig.legs.is_empty(),
            below: body.half.y - body.base.y,
        }
    }

    /// The floor with what birds can sit on. Those that come on foot or swim can begin their way outside of the picture.
    fn with_perches(&self) -> Floor {
        const OUTSIDE: f32 = 0.5;
        /// Birds on a perch are at most so many times as large as on most others.
        const NEARER: f32 = 1.6;
        /// A perch about which nothing is known holds every bird, also an ostrich.
        const ANY: f32 = 1e6;
        let mut floor = self.floor.clone();
        let (rect, edge) = (floor.rect, 0.02);
        for area in &mut floor.areas {
            if area.rect.left < rect.left + edge {
                area.rect.left = rect.left - OUTSIDE;
            }
            if area.rect.right > rect.right - edge {
                area.rect.right = rect.right + OUTSIDE;
            }
        }
        let camera = self.camera();
        let perches = self.perches.iter().enumerate().map(|(number, perch)| {
            let plant = self.plant_of(number).map(|plant| &self.plants[plant]);
            beaker_world::Perch {
                number,
                line: perch.line.iter().map(|at| camera.to_place(*at)).collect(),
                holds: perch.holds.unwrap_or(ANY),
                is_broad: perch.kind.is_broad(),
                near: self.near_perch(Some(number)),
                offers: plant.and_then(|plant| plant.planted.decoration.origin().offers),
            }
        });
        floor.perches = perches.collect();
        // A twig right in front of the camera would make a tit as large as a goose
        let usual = median(floor.perches.iter().map(|perch| perch.near));
        let usual = usual.unwrap_or(1.0);
        floor.perches.retain(|perch| perch.near < NEARER * usual);
        floor
    }

    /// How many times as large as usual birds are on a perch: as those that sit there. If nobody does, as on the others, and larger
    /// if this one is nearer. A stump can be right in front of the camera, and the ground behind it far away.
    fn near_perch(&self, perch: Option<usize>) -> f32 {
        let sits = self.scale_of(|actor| actor.role == Role::Perch);
        let stands = self.scale_of(|actor| !matches!(actor.role, Role::Perch | Role::Fly));
        let nearer = match self.paper {
            None => sits.zip(stands).map_or(1.0, |(sits, stands)| sits / stands),
            Some(_) => 1.0,
        };
        nearer * self.near_others(perch)
    }

    /// The same, compared with other birds that sit.
    fn near_others(&self, perch: Option<usize>) -> f32 {
        let meter = |perch: usize| self.perches[perch].meter.map(|[left, right]| left + right);
        let sits = self.actors.iter().filter(|actor| actor.role == Role::Perch);
        let near = sits.filter_map(|actor| {
            let state = actor.script.at_home(self.begin)?;
            let both = actor.perch.and_then(meter).zip(perch.and_then(meter));
            let nearer = both.map_or(1.0, |(there, here)| here / there);
            Some((actor.perch == perch, state.near * nearer))
        });
        let near = Vec::from_iter(near);
        let here = median(near.iter().filter(|(is_here, _)| *is_here).map(|one| one.1));
        let usual = || median(near.iter().map(|one| one.1));
        let edge = self.floor.rect.bottom;
        here.or_else(usual)
            .unwrap_or_else(|| self.floor.sizes.at(edge))
    }

    /// When which visitor sits on which plant.
    fn loads(&self, worlds: &[World]) -> Vec<(usize, Load)> {
        /// A heavier bird than a twig holds doesn't bend it much more.
        const HEAVIEST: f32 = 1.5;
        let mut loads = Vec::new();
        for actor in 0..self.actors.len() {
            let on = |world: &World| {
                let bird = &world.birds[actor];
                let state = bird.state.as_ref()?;
                let is_in_air = matches!(state.goes, Goes::Darts { .. });
                let visits = bird.bird.mind == Mind::Visits && !is_in_air;
                let perch = match state.on {
                    On::Perch(Some(perch)) if visits => perch,
                    _ => return None,
                };
                Some((perch, state.at, bird.bird.taste.grams))
            };
            let mut before = None;
            // Where its load is in the list
            let mut last = None;
            for world in worlds {
                let now = on(world);
                if now == before {
                    continue;
                }
                before = now;
                let time = world.step as f32 / STEPS as f32;
                if let Some(last) = last.take() {
                    let (_, load): &mut (usize, Load) = &mut loads[last];
                    load.until = time;
                }
                let Some((perch, at, grams)) = now else {
                    continue;
                };
                let Some(plant) = self.plant_of(perch) else {
                    continue;
                };
                let Plant { planted, twigs } = &self.plants[plant];
                let bough = planted.decoration.origin().bough.as_ref();
                let twig = bough.and_then(|bough| bough.perches.get(perch - twigs.start));
                let weight = twig.map_or(0.0, |twig| (grams / twig.holds).min(HEAVIEST));
                let at = self.camera().to_canvas(at);
                last = Some(loads.len());
                loads.push((plant, self.swaying[plant].load(at, weight, time)));
            }
        }
        loads
    }

    /// The bird at a moment, if it is a visitor.
    pub(super) fn visitor(&self, actor: usize, time: f32) -> Option<&beaker_world::Actor> {
        let actor = &self.world(time)?.birds[actor];
        (actor.bird.mind == Mind::Visits).then_some(actor)
    }

    /// How far a plant in the wind carries a visitor that sits on it. In the air, it does so less and less.
    pub(super) fn carried(
        &self,
        shown: &Shown,
        state: Option<&State>,
        plants: &[Vec<Moved>],
    ) -> Option<Point> {
        let state = state?;
        let On::Perch(Some(perch)) = state.on else {
            return None;
        };
        let plant = self.plant_of(perch)?;
        let held = self.swaying[plant].hold(shown.base);
        Some(held.off(&plants[plant]) * holds(state))
    }
}

/// How much what a bird sits on carries it along. In the air, it does so less and less.
pub(super) fn holds(state: &State) -> f32 {
    match state.goes {
        Goes::Darts { level, .. } => 1.0 - level,
        _ => 1.0,
    }
}
