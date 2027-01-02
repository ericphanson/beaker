//! The plants of a collage [on a branch](beaker_collage::Layout::Branch) in the wind, and the birds that go along with them.

use beaker_collage::bough::Planted;
use beaker_collage::geometry::{Dice, Point};
use beaker_collage::Place;

use crate::sway::{Held, Moved, Swaying};
use crate::wind::Wind;

/// A bird sits on a twig if its feet are at most this far from it, in units. Somebody can also have put it elsewhere.
const NEAR: f32 = 0.35;
/// The usual strength of the wind, compared with a scene. A plant is as large as the whole collage, and at 1, its outer leaves went
/// 30 pixels to and fro on a canvas that is 960 pixels wide.
const GENTLE: f32 = 0.6;

pub struct Boughs {
    pub plants: Vec<Swaying>,
    /// The plant of each twig, and the line along it.
    twigs: Vec<(usize, Vec<Point>)>,
}

impl Boughs {
    /// `wide` is the width of the canvas, and `long` the length of the loop in seconds. 1 is the usual `strength` of the wind.
    pub fn new(planted: &[Planted], wide: f32, strength: f32, long: f32, seed: u64) -> Self {
        let mut dice = Dice::new(seed.wrapping_mul(0x2f0b_4c47).wrapping_add(5));
        let wind = Wind::new(long, GENTLE * strength, &[], &[], &mut dice);
        let plants = planted.iter();
        let plants = plants.map(|one| Swaying::new(one, &wind, wide, long, dice.seed()));
        let twigs = planted.iter().enumerate().flat_map(|(plant, one)| {
            let twigs = one.perches().into_iter();
            twigs.map(move |twig| (plant, twig.line))
        });
        Self {
            plants: plants.collect(),
            twigs: twigs.collect(),
        }
    }

    /// The plant on which the bird at this place sits, and the point at which it holds on, if it sits on one. The
    /// [`foot`](beaker_collage::foot) is in units of the bird.
    pub fn hold(&self, foot: Point, place: &Place) -> Option<(usize, Held)> {
        let feet = place.frame().to_canvas(foot);
        let near = self.twigs.iter().map(|(plant, line)| {
            let near = nearest(line, feet);
            (*plant, near, (near - feet).length())
        });
        let (plant, near, far) = near.min_by(|a, b| a.2.total_cmp(&b.2))?;
        (far < NEAR * place.size).then(|| (plant, self.plants[plant].hold(near)))
    }

    /// How the plants are bent at a moment of the loop.
    pub fn at(&self, time: f32) -> Vec<Vec<Moved>> {
        self.plants.iter().map(|plant| plant.at(time)).collect()
    }
}

/// The point of a line that is nearest to another point.
fn nearest(line: &[Point], to: Point) -> Point {
    let near = line.windows(2).map(|ends| {
        let way = ends[1] - ends[0];
        let part = (to - ends[0]).dot(way) / way.dot(way).max(1e-9);
        ends[0] + way * part.clamp(0.0, 1.0)
    });
    let far = |at: &Point| (*at - to).length();
    let near = near.min_by(|a, b| far(a).total_cmp(&far(b)));
    near.or(line.first().copied()).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use beaker_collage::bough::stand;
    use beaker_collage::Decoration;

    use super::*;

    #[test]
    fn birds_move_with_the_twig_at_their_feet() {
        for plant in [Decoration::Larch, Decoration::Ardisia, Decoration::Apple] {
            let planted = stand(&[plant], Point::new(900.0, 600.0), 1);
            let boughs = Boughs::new(&planted, 900.0, 1.0, 12.0, 0);
            let hold = |at| boughs.hold(Point::default(), &Place::new(0, at, 60.0));
            assert!(hold(Point::new(-200.0, -200.0)).is_none());
            let swaying = &boughs.plants[0];
            let rest = swaying.rest();
            for twig in planted[0].perches() {
                let at = twig.line[twig.line.len() / 2];
                let (_, held) = hold(at - Point::new(0.0, 5.0)).unwrap();
                let far = |k: &usize| (rest[*k] - at).length();
                let near = (0..rest.len()).min_by(|a, b| far(a).total_cmp(&far(b)));
                let near = near.unwrap();
                for moment in 0..48 {
                    let moved = &boughs.at(moment as f32 / 4.0)[0];
                    let goes = swaying.points(moved)[near] - rest[near];
                    let off = (held.off(moved) - goes).length();
                    assert!(off < 3.0, "{plant}: {off} beside {}", goes.length());
                }
            }
        }
    }
}
