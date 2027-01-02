//! Everything that a world needs to happen again in the same way.

use beaker_collage::geometry::Point;
use serde::{Deserialize, Serialize};

use crate::{Bird, Floor, World, STEPS};

/// What a person does. A world ignores an input that is impossible, such as food outside of the floor. So a record stays valid if
/// somebody takes birds or inputs out of it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Input {
    /// Puts down a seed, which is enough for one bird.
    Food(Point),
    /// Taps on the bird with this key, which stops for a moment and looks at the person.
    Tap(u32),
}

/// A game, as people save it and as a failed test prints it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Record {
    pub floor: Floor,
    pub birds: Vec<Bird>,
    pub seed: u32,
    /// Each with the step before which it happens, in the order of the steps.
    pub inputs: Vec<(u32, Input)>,
}

impl Record {
    pub fn on(floor: Floor) -> Self {
        Self {
            floor,
            birds: Vec::new(),
            seed: 0,
            inputs: Vec::new(),
        }
    }

    pub fn bird(mut self, bird: Bird) -> Self {
        self.birds.push(bird);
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
    pub fn world(&self) -> World {
        World::new(self.floor.clone(), self.birds.clone(), self.seed)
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

    /// The world after this many seconds.
    pub fn after(&self, seconds: f32) -> World {
        let mut world = self.world();
        while world.step < (seconds * STEPS as f32) as u32 {
            world.step(&self.at(world.step));
        }
        world
    }
}
