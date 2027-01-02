//! Scenes in which people do something: they put food somewhere, or tap a bird. `docs/development/world.md` explains how the birds
//! decide what to do then.

use std::sync::Arc;

use beaker_collage::geometry::Point;
use beaker_world::{Doing, Floor, Input, Mind, Record, Travel, World, STEPS};

use super::route::rate;
use super::{Actor, Role, Scene};
use crate::skin::Skin;
use crate::state::State;

/// How fast a bird swims to something, in units per second. This is the speed of those that swim around.
const SWIMS: f32 = 0.9;

/// What happens in a loop from its beginning to its end: the world before the first step, and after each one.
#[derive(Debug, Clone)]
pub(super) struct Play(Arc<[World]>);

impl Play {
    /// The states of all birds so many seconds of their time after the beginning. `scripts` are those of their scripts at this
    /// moment. A bird that follows its script does exactly what that says, also between two steps.
    pub fn states(
        &self,
        passed: f32,
        scripts: impl Iterator<Item = Option<State>>,
    ) -> Vec<Option<State>> {
        let steps = (passed * STEPS as f32).clamp(0.0, (self.0.len() - 2) as f32);
        let step = steps.floor();
        let [before, after] = [0, 1].map(|next| &self.0[step as usize + next].birds);
        let birds = before.iter().zip(after).zip(scripts);
        let states = birds.map(|((before, after), script)| {
            if (before.doing, after.doing) == (Doing::Script, Doing::Script) {
                return script;
            }
            match (&before.state, &after.state) {
                (Some(before), Some(after)) => Some(before.between(after, steps - step)),
                _ => script,
            }
        });
        states.collect()
    }
}

/// A step of the world is 1/30 s of the time of the birds.
impl beaker_world::Script for Scene {
    fn state(&self, key: u32, step: u32) -> Option<State> {
        let actor = self.actors.iter().find(|actor| actor.key == key)?;
        actor.script.state(self.begin + step as f32 / STEPS as f32)
    }
}

impl Scene {
    /// The same scene, in which people do this. Each input has the step of the world at which it happens: see [`Scene::step`].
    pub fn with_inputs(mut self, skins: &[Skin], inputs: Vec<(u32, Input)>) -> Self {
        let record = self.record(skins, inputs);
        let mut world = record.world(&self);
        let count = (self.long() * STEPS as f32).ceil() as u32;
        let mut worlds = vec![world.clone()];
        for step in 0..count.max(1) {
            world.step(&record.at(step), &self);
            worlds.push(world.clone());
        }
        self.play = Some(Play(worlds.into()));
        self
    }

    /// Where birds can go.
    pub fn floor(&self) -> &Floor {
        &self.floor
    }

    /// The step of the world at a moment of the film.
    pub fn step(&self, time: f32) -> u32 {
        (time * self.speed * STEPS as f32) as u32
    }

    /// The world at a moment of the film. `None` without [inputs](Self::with_inputs).
    pub fn world(&self, time: f32) -> Option<&World> {
        let Play(worlds) = self.play.as_ref()?;
        worlds.get(self.step(time) as usize).or(worlds.last())
    }

    /// How many birds are still on their way at the end. They jump when the film begins again.
    pub fn away(&self) -> usize {
        let world = self.world(self.seconds);
        let birds = world.iter().flat_map(|world| &world.birds);
        birds.filter(|actor| actor.doing.goes()).count()
    }

    /// Everything that decides what happens in the world of this scene, apart from the scripts of the birds.
    pub fn record(&self, skins: &[Skin], inputs: Vec<(u32, Input)>) -> Record {
        let birds = self
            .actors
            .iter()
            .map(|actor| self.bird(actor, &skins[actor.bird]));
        Record {
            birds: birds.collect(),
            inputs,
            ..Record::on(self.floor.clone())
        }
    }

    /// What the world has to know about a bird.
    fn bird(&self, actor: &Actor, skin: &Skin) -> beaker_world::Bird {
        /// A bird whose bill is farther behind than this, in units, sleeps or looks back, so it can't eat.
        const BEHIND: f32 = -0.2;
        let body = &actor.body;
        let side = if body.looks_right() { 1.0 } else { -1.0 };
        let bill = skin.bill(&body.eats(skin));
        let reach = bill.map_or(body.half.x, |bill| (bill.x - body.base.x) * side);
        let travel = match actor.role {
            Role::Fly => Travel::Flies,
            _ if !actor.can_go || reach < BEHIND => Travel::Stays,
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
        let home = actor.script.state(self.begin);
        let (at, near) = home.map_or((Point::default(), 1.0), |state| (state.at, state.near));
        beaker_world::Bird {
            key: actor.key,
            size: body.size,
            near: near / self.floor.sizes.at(at.y),
            half: body.half.x,
            high: body.base.y + body.half.y,
            reach: reach.max(0.0),
            travel,
            mind: Mind::Food,
            home: at,
        }
    }
}
