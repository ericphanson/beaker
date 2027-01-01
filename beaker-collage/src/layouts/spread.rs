//! First places for birds that fill a shape: evenly spread, larger where the shape has room for larger
//! ones. From there, [`grow`](crate::packing::grow) lets them grow until they fill it.

use super::Task;
use crate::aim::Look;
use crate::bird::Outline;
use crate::geometry::{Dice, Point};
use crate::place::Place;
use crate::seats::seat;

/// Points per bird that stand for the shape, and the most in all.
const POINTS: f32 = 90.0;
const MOST: f32 = 9000.0;
/// Rounds in which each place moves to the middle of the points that are nearer to it than to others
/// (Lloyd's algorithm).
const ROUNDS: usize = 30;
/// The part of the shape that birds of the expected size cover.
const COVERED: f32 = 0.7;
/// What it costs, in degrees, to give a place to a bird that has only half the pixels for its size.
const HALF_THE_PIXELS: f32 = 40.0;
/// Places next to each place, for telling birds of the same color apart.
const NEIGHBORS: usize = 5;

/// Spreads the birds over a shape. `weight` is how large a bird should be at a point of the canvas,
/// compared with others, and 0 where none should be. `look` says where it looks from there.
pub(super) fn spread(
    task: &Task,
    shape: &Outline,
    weight: &dyn Fn(Point) -> f32,
    look: &dyn Fn(Point) -> Look,
) -> Vec<Place> {
    let count = task.birds.len();
    let Point { x: wide, y: high } = task.canvas;
    let points = |each: f32| {
        let (columns, rows) = ((wide / each) as usize, (high / each) as usize);
        let point = move |k: usize| {
            let (x, y) = ((k % columns) as f32, (k / columns) as f32);
            Point::new(x + 0.5, y + 0.5) * each
        };
        let points = (0..columns * rows).map(point);
        let weighed = points.map(|p| (p, weight(p)));
        let is_in = |(p, weight): &(Point, f32)| *weight > 0.0 && shape.distance(*p) < 0.0;
        Vec::from_iter(weighed.filter(is_in))
    };
    // First only a few, to measure the area.
    let coarse = (wide * high / 2500.0).sqrt();
    let share = (points(coarse).len() as f32 / 2500.0).max(0.02);
    let each = (share * wide * high / (POINTS * count as f32).clamp(900.0, MOST)).sqrt();
    let mut points = points(each);
    if points.is_empty() {
        points.push((task.canvas / 2.0, 1.0));
    }

    // Where birds are smaller, there are more of them.
    let mut dice = Dice::new(task.style.seed);
    let density = |weight: f32| 1.0 / (weight * weight);
    let all = points
        .iter()
        .map(|(_, weight)| density(*weight))
        .sum::<f32>();
    let first = dice.roll();
    let mut nearest = Vec::with_capacity(count);
    let mut sum = 0.0;
    for (p, weight) in &points {
        sum += density(*weight) / all * count as f32;
        if nearest.len() < count && sum > nearest.len() as f32 + first {
            nearest.push(*p);
        }
    }
    while nearest.len() < count {
        nearest.push(points[dice.below(points.len())].0);
    }
    // Along the rows of points they would start in lines.
    for place in &mut nearest {
        *place += Point::toward(360.0 * dice.roll()) * each;
    }
    let owner = |places: &[Point], p: Point| {
        let square = |place: &Point| (*place - p).dot(*place - p);
        let nearer = |a: &usize, b: &usize| square(&places[*a]).total_cmp(&square(&places[*b]));
        (0..count).min_by(nearer).unwrap_or(0)
    };
    for _ in 0..ROUNDS {
        let mut sums = vec![(Point::default(), 0.0); count];
        for (p, weight) in &points {
            let (sum, mass) = &mut sums[owner(&nearest, *p)];
            *sum += *p * density(*weight);
            *mass += density(*weight);
        }
        for (place, (sum, mass)) in nearest.iter_mut().zip(sums) {
            if mass > 0.0 {
                *place = sum / mass;
            }
        }
    }
    // The middle of a bent part can be outside of the shape.
    let places = Vec::from_iter(nearest.iter().map(|place| {
        let far = |(p, _): &(Point, f32)| (*p - *place).length();
        let nearer = |a: &&(Point, f32), b: &&(Point, f32)| far(a).total_cmp(&far(b));
        *points.iter().min_by(nearer).expect("there is a point")
    }));

    let area = points.len() as f32 * each * each;
    let squares = places
        .iter()
        .map(|(_, weight)| weight * weight)
        .sum::<f32>();
    let usual = (COVERED * area / squares).sqrt();
    let aiming = task.style.aiming();
    let costs = places.iter().map(|(p, weight)| {
        let direction = look(*p).from(*p);
        let cost = |(k, bird): (usize, &&crate::Bird)| {
            let misfit = direction.map_or(0.0, |direction| aiming.misfit(bird, direction));
            let enlarged = (usual * weight * task.weights[k] / task.largest[k]).max(1.0);
            let blurred = HALF_THE_PIXELS * libm::log2f(enlarged);
            misfit + blurred * blurred + task.away(k, *p)
        };
        Vec::from_iter(task.birds.iter().enumerate().map(cost))
    });
    let costs = Vec::from_iter(costs);
    let neighbors = Vec::from_iter((0..count).map(|k| {
        let far = |other: &usize| (places[*other].0 - places[k].0).length();
        let mut others = Vec::from_iter((0..count).filter(|other| *other != k));
        others.sort_by(|a, b| far(a).total_cmp(&far(b)));
        others.truncate(NEIGHBORS);
        others
    }));
    let seats = seat(&costs, &task.birds, &neighbors, &mut dice);
    let place = |(&bird, (p, weight)): (&usize, &(Point, f32))| {
        let place = Place::new(bird, *p, usual * weight * task.weights[bird]);
        aiming.aim(task.birds[bird], place, look(*p), 0.0).place
    };
    let mut placed = Vec::from_iter(seats.iter().zip(&places).map(place));
    placed.sort_by_key(|place| place.bird);
    placed
}
