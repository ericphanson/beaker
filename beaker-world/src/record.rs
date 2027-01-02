//! Everything that a world needs to happen again in the same way.

use std::collections::BTreeMap;

use beaker_collage::geometry::Point;
use serde::{Deserialize, Serialize};

use crate::{Bird, Floor, Habit, Offer, Script, State, World, STEPS};

/// What a person does. A world ignores an input that is impossible, such as food outside of the floor. So a record stays valid if
/// somebody takes birds or inputs out of it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Input {
    /// Puts down a seed, which is enough for one bird.
    Food(Point),
    /// Puts down a handful of seeds, which fall around this point and are enough for three birds.
    Handful(Point),
    /// From now on, birds are visitors. Those that are there stay for a while, and if this is the first step, nobody is there.
    Open,
    /// Nobody else comes, and the visitors leave one after the other.
    Close,
    /// Puts down food that is enough for so many visits: on the perch at this point, or on the floor. Without a point, it lies where
    /// people would put it, for example on a stump.
    Put {
        food: Offer,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        at: Option<Point>,
        count: u32,
    },
    /// Taps on the bird with this key, which stops for a moment and looks at the person.
    Tap(u32),
}

/// A game, as people save it and as a failed test prints it. It is also the [`Script`] of its birds, unless they are in a scene,
/// which has one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Record {
    pub floor: Floor,
    pub birds: Vec<Bird>,
    /// What these birds do without any input, by their keys. The others rest at home.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub habits: BTreeMap<u32, Habit>,
    pub seed: u32,
    /// Each with the step before which it happens, in the order of the steps.
    pub inputs: Vec<(u32, Input)>,
}

impl Record {
    pub fn on(floor: Floor) -> Self {
        Self {
            floor,
            birds: Vec::new(),
            habits: BTreeMap::new(),
            seed: 0,
            inputs: Vec::new(),
        }
    }

    pub fn bird(mut self, bird: Bird) -> Self {
        self.birds.push(bird);
        self
    }

    /// The last bird goes there from time to time.
    pub fn strolls(mut self, to: [f32; 2]) -> Self {
        let strolls = Some(Point::new(to[0], to[1]));
        let key = self.birds.last().map(|bird| bird.key);
        self.habits.extend(key.map(|key| {
            let habit = Habit::default();
            (key, Habit { strolls, ..habit })
        }));
        self
    }

    /// Adds an input after this many seconds. The inputs have to be added in their order.
    pub fn input(mut self, seconds: f32, input: Input) -> Self {
        self.inputs.push(((seconds * STEPS as f32) as u32, input));
        self
    }

    pub fn food(self, seconds: f32, at: [f32; 2]) -> Self {
        self.input(seconds, Input::Food(Point::new(at[0], at[1])))
    }

    pub fn tap(self, seconds: f32, bird: u32) -> Self {
        self.input(seconds, Input::Tap(bird))
    }

    /// The world before its first step.
    pub fn world(&self, script: &dyn Script) -> World {
        World::new(self.floor.clone(), self.birds.clone(), self.seed, script)
    }

    /// The inputs of a step.
    pub fn at(&self, step: u32) -> Vec<Input> {
        let now = self.inputs.iter().filter(|(when, _)| *when == step);
        now.map(|(_, input)| *input).collect()
    }

    /// The step after the last input.
    pub fn end(&self) -> u32 {
        let steps = self.inputs.iter().map(|(step, _)| step + 1);
        steps.max().unwrap_or(0)
    }

    /// The world after this many seconds, if the birds have no scene.
    pub fn after(&self, seconds: f32) -> World {
        let mut world = self.world(self);
        while world.step < (seconds * STEPS as f32) as u32 {
            world.step(&self.at(world.step), self);
        }
        world
    }
}

impl Script for Record {
    fn state(&self, key: u32, step: u32) -> Option<State> {
        let bird = self.birds.iter().find(|bird| bird.key == key)?;
        let usual = Habit::default();
        let habit = self.habits.get(&key).unwrap_or(&usual);
        Some(habit.state(bird, &self.floor, step))
    }
}
