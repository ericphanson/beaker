//! What lies in a scene because somebody has put it there.

use beaker_collage::geometry::{median, Dice, Point};
use beaker_world::{Gesture, Mind, Offer, On, Thing, World, STEPS};

use super::paint::Layer;
use super::{Scene, Shown};

/// A bird finds so many seeds or berries in one place, and needs a few picks for them. Nobody can count more than so many on a perch.
const SEEDS: usize = 7;
const MOST: usize = 42;
/// How far they are from the middle of their place, in units of a typical bird, and how flat they lie on a perch.
const AROUND: f32 = 0.45;
const ON_PERCH: f32 = 0.16;
/// More food needs more room, but on a perch not more than this part of it.
const MOST_OF_PERCH: f32 = 0.3;
/// Nobody would see smaller ones, in pixels.
const LEAST: f32 = 2.2;
/// How long a seed falls, in seconds, how much later the next one falls, and from how high, in lengths.
const FALLS: f32 = 0.45;
const LATER: f32 = 0.05;
const HIGH: f32 = 0.25;

/// How food looks: the radius of a piece in units of a typical bird, its color, and that of its edge.
struct Piece {
    size: f32,
    colors: [[u8; 3]; 2],
}

impl Piece {
    const fn of(offer: Offer) -> Self {
        let (size, edge, color) = match offer {
            Offer::Seeds => (0.055, [74, 48, 22], [214, 170, 96]),
            Offer::Fruit => (0.085, [84, 14, 22], [186, 38, 44]),
            Offer::Nectar => (0.06, [150, 96, 10], [244, 196, 60]),
            Offer::Insects => (0.05, [58, 36, 20], [168, 112, 62]),
            Offer::Suet => (0.1, [150, 132, 104], [238, 226, 200]),
        };
        let colors = [edge, color];
        Self { size, colors }
    }
}

impl Scene {
    /// The layers of the food that lies there at a moment, each with the actor of the hindmost bird in front of it. `shown` are the
    /// birds from back to front.
    pub(super) fn food(&self, time: f32, shown: &[Shown]) -> Vec<(Option<usize>, [Layer; 2])> {
        let Some(world) = self.world(time) else {
            return Vec::new();
        };
        let clock = time * self.speed;
        let size = median(self.actors.iter().map(|actor| self.usual(actor))).unwrap_or_default();
        let things = world.things.iter().filter(|thing| !thing.grows);
        let things = things.map(|thing| {
            let perch = thing.on.map(|perch| &self.floor.perches[perch]);
            let near = perch.map_or_else(|| self.floor.sizes.at(thing.at.y), |perch| perch.near);
            let (unit, at) = (size * near, self.camera().to_canvas(thing.at));
            // Nothing is near or far on paper. Food falls on birds there, but those that go to food or come back walk over it.
            let is_in_front = |shown: &&Shown| match self.paper {
                Some(_) => {
                    let actor = &world.birds[shown.actor];
                    actor.doing.goes() || actor.bird.mind == Mind::Visits
                }
                None => match perch {
                    // Whoever sits on a perch is in front of what is on it.
                    Some(perch) => {
                        let state = world.birds[shown.actor].state.as_ref();
                        state.is_some_and(|state| state.on == On::Perch(Some(perch.number)))
                    }
                    None => shown.depth > 1.0 + at.y - 0.05 * unit,
                },
            };
            let bird = shown.iter().find(is_in_front).map(|shown| shown.actor);
            let age = clock - thing.since as f32 / STEPS as f32;
            (bird, self.seeds(thing, left(world, thing), age, at, unit))
        });
        things.collect()
    }

    fn seeds(&self, thing: &Thing, left: usize, age: f32, at: Point, unit: f32) -> [Layer; 2] {
        let piece = Piece::of(thing.offers);
        let mut dice = Dice::new(u64::from(thing.key) + 1);
        let radius = (piece.size * unit).max(LEAST);
        let on_perch = thing.on.is_some();
        let flat = if on_perch { ON_PERCH } else { self.floor.flat };
        let perch = thing.on.map(|perch| self.floor.perches[perch].length());
        let most = perch.map_or(0.0, |long| MOST_OF_PERCH * long * self.camera().scale);
        let mut layers = piece.colors.map(Layer::plain);
        for k in 0..left.min(MOST) {
            let wider = (1.0 + (k / SEEDS) as f32).sqrt();
            let wider = wider.min(most / (AROUND * unit)).max(1.0);
            let off = Point::toward(dice.between(0.0, 360.0))
                * (dice.roll().sqrt() * AROUND * unit * wider);
            let size = dice.between(0.8, 1.2);
            let fallen = ((age - k as f32 * LATER) / FALLS).clamp(0.0, 1.0);
            if fallen == 0.0 {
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

/// How many pieces are left of a thing. Some are gone each time the bill of a bird is down.
fn left(world: &World, thing: &Thing) -> usize {
    let eats = world
        .birds
        .iter()
        .filter(|actor| actor.doing.eats(thing.key));
    let picks = eats.filter_map(|actor| {
        actor.begun.iter().find_map(|one| match one.gesture {
            Gesture::Eat(times) => Some((one.since / one.long * times).floor() / (times - 1.0)),
            _ => None,
        })
    });
    let gone = picks.sum::<f32>() * SEEDS as f32;
    (SEEDS * thing.left as usize).saturating_sub(gone.round() as usize)
}
