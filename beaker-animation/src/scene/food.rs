//! What lies in a scene because somebody has put it there.

use beaker_collage::geometry::{median, Dice, Point};
use beaker_world::{Gesture, Thing, World, STEPS};

use super::paint::Layer;
use super::{Scene, Shown};

/// A bird finds so many seeds in one place, and needs a few picks for them.
const SEEDS: usize = 7;
/// How large they are, and how far from the middle of their place, in units of a typical bird.
const SIZE: f32 = 0.055;
const AROUND: f32 = 0.45;
/// Nobody would see smaller ones, in pixels.
const LEAST: f32 = 2.2;
/// How long a seed falls, in seconds, how much later the next one falls, and from how high, in lengths.
const FALLS: f32 = 0.45;
const LATER: f32 = 0.05;
const HIGH: f32 = 0.25;
const SEED: [u8; 3] = [214, 170, 96];
const EDGE: [u8; 3] = [74, 48, 22];

impl Scene {
    /// The layers of the food that lies there at a moment, each with the actor of the hindmost bird in front of it. `shown` are the
    /// birds from back to front.
    pub(super) fn food(&self, time: f32, shown: &[Shown]) -> Vec<(Option<usize>, [Layer; 2])> {
        let Some(world) = self.world(time) else {
            return Vec::new();
        };
        let clock = time * self.speed;
        let size = median(self.actors.iter().map(|actor| self.usual(actor))).unwrap_or_default();
        let things = world.things.iter().map(|thing| {
            let unit = size * self.floor.sizes.at(thing.at.y);
            let at = self.camera().to_canvas(thing.at);
            // Nothing is near or far on paper. Food falls on birds there, but those that go to food or come back walk over it.
            let is_in_front = |shown: &&Shown| match self.paper {
                Some(_) => world.birds[shown.actor].doing.goes(),
                None => shown.depth > 1.0 + at.y - 0.05 * unit,
            };
            let bird = shown.iter().find(is_in_front).map(|shown| shown.actor);
            let age = clock - thing.since as f32 / STEPS as f32;
            (bird, self.seeds(thing, left(world, thing), age, at, unit))
        });
        things.collect()
    }

    fn seeds(&self, thing: &Thing, left: usize, age: f32, at: Point, unit: f32) -> [Layer; 2] {
        let mut dice = Dice::new(u64::from(thing.key) + 1);
        let radius = (SIZE * unit).max(LEAST);
        let flat = self.floor.flat;
        let mut layers = [EDGE, SEED].map(Layer::plain);
        for k in 0..SEEDS {
            let off =
                Point::toward(dice.between(0.0, 360.0)) * (dice.roll().sqrt() * AROUND * unit);
            let size = dice.between(0.8, 1.2);
            let fallen = ((age - k as f32 * LATER) / FALLS).clamp(0.0, 1.0);
            if k >= left || fallen == 0.0 {
                continue;
            }
            // Seen from the side, it comes from above, and seen from above, from the viewer.
            let high = 1.0 - fallen * fallen;
            let up = HIGH * (1.0 - flat) * high * self.camera().scale;
            let radius = radius * size * (1.0 + 1.5 * flat * high);
            let at = at + Point::new(off.x, flat * off.y - up);
            let opacity = (4.0 * fallen).min(1.0);
            let [edge, seed] = &mut layers;
            edge.dot(
                at + Point::new(0.0, 0.25 * radius),
                1.5 * radius,
                0.6 * opacity,
            );
            seed.dot(at, 1.1 * radius, opacity);
        }
        layers
    }
}

/// How many seeds a bird has left of a thing. Some are gone each time its bill is down.
fn left(world: &World, thing: &Thing) -> usize {
    let eats = world.birds.iter().find(|actor| actor.doing.eats(thing.key));
    let picks = eats.and_then(|actor| {
        actor.begun.iter().find_map(|one| match one.gesture {
            Gesture::Eat(times) => Some((one.since / one.long * times).floor() / (times - 1.0)),
            _ => None,
        })
    });
    let gone = picks.unwrap_or_default() * SEEDS as f32;
    SEEDS - (gone.round() as usize).min(SEEDS)
}
