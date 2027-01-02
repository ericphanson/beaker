//! A flock that comes along a curve, small and far away at its start, and large and near at its end.

use std::array::from_fn;

use anyhow::Result;

use super::spread::spread;
use super::{Arranged, Task};
use crate::bird::Outline;
use crate::geometry::{on_curve, Point};
use crate::packing::{grow, Room};
use crate::setting::Setting;
use crate::{Dial, Dials};

/// The control points of the curve that people see first, in fractions of the canvas: an S from the upper
/// left to the right.
pub(crate) const CURVE: [Point; 4] = [
    Point::new(-0.02, 0.22),
    Point::new(0.34, -0.02),
    Point::new(0.52, 1.02),
    Point::new(1.03, 0.56),
];

/// The size of the first birds, compared with that of the last, and half the width of the flock at its
/// end, as a fraction of the shorter side of the canvas, for so many birds or more, and for so many or
/// less.
const NUMBERS: [f32; 2] = [40.0, 8.0];
const SMALL: [f32; 2] = [0.30, 0.46];
const HALF: [f32; 2] = [0.36, 0.40];
/// Birds grow a little faster toward the end.
const POWER: f32 = 1.1;
/// Points that stand for the curve.
const STEPS: usize = 80;
/// The space at the edges of the canvas, as a fraction of its shorter side.
const MARGIN: f32 = 0.015;

pub(crate) fn arrange(task: &Task, curve: &[Point; 4]) -> Result<Arranged> {
    let canvas = task.canvas;
    let short = canvas.x.min(canvas.y);
    let few = (NUMBERS[0] - task.birds.len() as f32) / (NUMBERS[0] - NUMBERS[1]);
    let between = |[many, few_]: [f32; 2]| many + (few_ - many) * few.clamp(0.0, 1.0);
    let depth = task.style.dials.get(Dial::Depth);
    let small = depth.map_or(between(SMALL), |depth| 1.0 - depth);
    let half = between(HALF) * short;
    let curve = curve.map(|p| Point::new(p.x * canvas.x, p.y * canvas.y));
    let steps = Vec::from_iter((0..=STEPS).map(|k| {
        let part = k as f32 / STEPS as f32;
        let growth = small + (1.0 - small) * libm::powf(part, POWER);
        (on_curve(&curve, part), growth)
    }));
    // The step of the curve that is nearest to a point, and how far it is. Finding the least distance and then the step is
    // faster than comparing one step with the next, and it is done for each cell of the canvas.
    let nearest = |p: Point| {
        let squares: [f32; STEPS + 1] = from_fn(|k| (steps[k].0 - p).dot(steps[k].0 - p));
        let least = (squares.iter()).fold(f32::INFINITY, |a, b| if *b < a { *b } else { a });
        let step = squares.iter().position(|square| *square == least);
        (step.unwrap_or(0), least.sqrt())
    };
    let growth = |p: Point| steps[nearest(p).0].1;
    let along = |p: Point| {
        let (step, _) = nearest(p);
        let ((before, _), (after, _)) = (steps[step.max(1) - 1], steps[(step + 1).min(STEPS)]);
        (after - before).angle()
    };
    let margin = MARGIN * short;
    let band = Outline::on_canvas(canvas, |p| {
        let edge = p.x.min(p.y).min(canvas.x - p.x).min(canvas.y - p.y);
        let (step, far) = nearest(p);
        (far - half * steps[step].1).max(margin - edge)
    });
    let center = canvas / 2.0;
    let look = |at: Point| task.look(center, along(at));
    let first = spread(task, &band, &growth, &look);
    let places = grow(task, Room::Within(&band), &look, &first)?;
    let setting = Setting {
        dials: Dials::from_iter([(Dial::Depth, (100.0 * (1.0 - small)).round())]),
        ..Setting::default()
    };
    let looks = places.iter().map(|place| Some(look(place.at))).collect();
    Ok(Arranged {
        places,
        center,
        setting,
        looks,
        ..Arranged::default()
    })
}
