//! Where a bird holds on to a wire or a bough, or stands on an edge.

use std::iter::once;

use crate::bird::{pieces, Bird};
use crate::distance::distances;
use crate::geometry::{Point, Rect};

/// Cells along the longer side of a bird, for finding its feet.
const CELLS: f32 = 96.0;
/// The detector is right about a foot if it is as sure as this, also if feathers or a branch hide it. The feet of a bird that
/// swims are so unlikely to be seen that they don't count.
const SURE: f32 = 0.5;
const UNSEEN: f32 = -2.0;
/// Legs are thin, so a foot that is so far beside them belongs to them, in units.
const BESIDE: f32 = 0.05;
/// A bird lifts a leg if its foot is so far above the other one, in units.
const LIFTED: f32 = 0.25;

/// The feet whose places the detector knows, in units.
pub(crate) fn feet(bird: &Bird) -> Vec<Point> {
    let legs = bird.about.joints.iter().flat_map(|joints| joints.legs);
    let feet = legs
        .map(|[.., foot]| foot)
        .filter(|foot| foot.seen > UNSEEN && foot.sure > SURE);
    feet.map(|foot| bird.to_units(foot.at)).collect()
}

/// How far apart a bird's feet are from left to right, in units. 0 if only one is known.
pub(super) fn stance(bird: &Bird) -> f32 {
    match feet(bird)[..] {
        [one, other] => (one.x - other.x).abs(),
        _ => 0.0,
    }
}

/// The point with which a bird holds on, in units.
pub fn foot(bird: &Bird) -> Point {
    let feet = Vec::from_iter(feet(bird).iter().filter_map(|foot| visible(bird, *foot)));
    let Some(low) = feet.iter().copied().max_by(|a, b| a.y.total_cmp(&b.y)) else {
        return lowest(bird);
    };
    // Without a leg that it lifts.
    let standing = Vec::from_iter(feet.iter().filter(|foot| low.y - foot.y < LIFTED));
    let sum = standing
        .iter()
        .fold(Point::default(), |sum, foot| sum + **foot);
    sum / standing.len() as f32
}

/// Feet that a branch hid in the photo are missing in the cutout. Then the bird sits on the lowest point above them.
fn visible(bird: &Bird, foot: Point) -> Option<Point> {
    let beside = |p: &Point| bird.outline.distance(*p).max(0.0);
    if beside(&foot) < BESIDE {
        return Some(foot);
    }
    let top = bird.outline.extremes.iter().map(|p| p.y);
    let top = top.fold(f32::INFINITY, f32::min);
    let above = (1..=CELLS as usize).map(|k| {
        let y = foot.y + (top - foot.y) * (k as f32 / CELLS);
        Point::new(foot.x, y)
    });
    let mut above = above.skip_while(|p| beside(p) >= BESIDE);
    // The first point of these is still below the bird, or beside a leg.
    let low = above.next()?;
    let near = once(low).chain(above.take_while(|p| low.y - p.y < BESIDE));
    near.min_by(|a, b| beside(a).total_cmp(&beside(b)))
}

/// The lowest part on the belly's side of the line from its tail to its
/// head. Legs may point anywhere on that side, and a tail that hangs down is no foot.
fn lowest(bird: &Bird) -> Point {
    let bounds = Rect::around(bird.outline.extremes.iter().copied());
    let size = bounds.size();
    let each = size.x.max(size.y) / CELLS;
    // With a cell around the bird.
    let [columns, rows] = [size.x, size.y].map(|side| (side / each).ceil() as usize + 2);
    let point = |k: usize| {
        let (x, y) = ((k % columns) as f32 - 0.5, (k / columns) as f32 - 0.5);
        Point::new(bounds.left + x * each, bounds.top + y * each)
    };
    let mut depths = Vec::from_iter((0..columns * rows).map(|k| -bird.outline.distance(point(k))));
    // A piece of its perch that hangs in the air below the bird isn't a part of it.
    let is_in = Vec::from_iter(depths.iter().map(|depth| *depth > 0.0));
    let mut pieces = pieces(&is_in, columns);
    pieces.sort_by_key(Vec::len);
    pieces.pop();
    pieces.iter().flatten().for_each(|k| depths[*k] = 0.0);
    let deepest = |a: &usize, b: &usize| depths[*a].total_cmp(&depths[*b]);
    let belly = (0..depths.len()).max_by(deepest).unwrap_or(0);
    let (belly, thick) = (point(belly), depths[belly]);
    let head = bird
        .head
        .map_or(Point::new(0.0, -1.0), |(center, _)| center);
    let along = match bird.about.body_angle {
        Some(angle) => Point::toward(angle),
        None => (head - belly).unit(),
    };
    // The belly of an upright bird is on the side to which it looks.
    let across = Point::new(-along.y, along.x);
    let faces_right = if along.x.abs() > 0.25 {
        along.x > 0.0
    } else {
        bird.gaze.is_none_or(|gaze| Point::toward(gaze).x > 0.0)
    };
    let across = if faces_right { across } else { -across };

    // What is left of the bird without its thin parts.
    let thin = 0.15 * thick;
    let body = distances(depths.iter().map(|depth| *depth > thin), columns);
    let is_belly = |k: &usize| {
        let from = point(*k) - belly;
        let (forward, out) = (from.dot(along), from.dot(across));
        let is_thin = body[*k] * each > thin + each;
        depths[*k] > 0.0
            && out > 0.3 * thick
            && forward < 1.3 * thick
            && (out > -0.4 * forward || is_thin && out > -0.15 * forward)
    };
    let feet = Vec::from_iter((0..depths.len()).filter(is_belly).map(point));
    let lowest = feet.iter().map(|p| p.y).fold(f32::NEG_INFINITY, f32::max);
    if feet.is_empty() {
        return Point::new(0.0, bounds.bottom);
    }
    let near = feet
        .iter()
        .filter(|p| p.y > lowest - (0.12 * thick).max(2.0 * each));
    let (sum, count) = near.fold((0.0, 0.0), |(sum, count), p| (sum + p.x, count + 1.0));
    Point::new(sum / count, lowest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bird::About;
    use crate::joints::{Joints, Mark};
    use image::{Rgba, RgbaImage};

    fn is_body(x: u32, y: u32) -> bool {
        (Point::new(x as f32, y as f32) - Point::new(100.0, 80.0)).length() < 60.0
    }

    /// A round body around (100, 80) with a long tail below it, and a piece of its perch farther down.
    fn on_a_perch(x: u32, y: u32) -> bool {
        let is_tail = (130..145).contains(&x) && (80..220).contains(&y);
        let is_perch = (60..120).contains(&x) && (270..290).contains(&y);
        is_body(x, y) || is_tail || is_perch
    }

    /// The same body on two thin legs.
    fn on_two_legs(x: u32, y: u32) -> bool {
        let is_leg = (70..74).contains(&x) || (126..130).contains(&x);
        is_body(x, y) || is_leg && (80..200).contains(&y)
    }

    /// Where a bird holds on whose feet the detector has found here.
    fn found(is_bird: fn(u32, u32) -> bool, feet: &[(f32, f32)]) -> Point {
        let pixels = RgbaImage::from_fn(200, 300, |x, y| {
            Rgba([90, 90, 90, if is_bird(x, y) { 255 } else { 0 }])
        });
        let mut joints = Joints::default();
        for (leg, (x, y)) in joints.legs.iter_mut().zip(feet) {
            leg[2] = Mark {
                at: Point::new(*x, *y),
                seen: 1.0,
                sure: 0.9,
            };
        }
        let about = About {
            joints: (!feet.is_empty()).then_some(joints),
            ..About::default()
        };
        let bird = Bird::new(pixels, about).unwrap();
        // `Bird::new` has cut off the empty rim.
        foot(&bird) * bird.unit + bird.middle + Point::new(41.0, 21.0)
    }

    #[test]
    fn a_bird_holds_on_with_its_feet() {
        // Feathers hide this foot, and a branch hid that one.
        let in_feathers = found(on_a_perch, &[(90.0, 125.0)]);
        assert!((in_feathers - Point::new(90.0, 125.0)).length() < 1.0);
        let behind_a_branch = found(on_a_perch, &[(100.0, 160.0)]);
        assert!(
            (behind_a_branch - Point::new(100.0, 140.0)).length() < 5.0,
            "{behind_a_branch:?}"
        );
    }

    #[test]
    fn a_piece_of_a_perch_is_no_foot() {
        assert!(found(on_a_perch, &[]).y < 230.0);
    }

    #[test]
    fn a_bird_stands_on_both_feet() {
        // The middle between them is in the air, and so is a mark beside a thin leg.
        let both = found(on_two_legs, &[(77.0, 197.0), (128.0, 197.0)]);
        assert!((both - Point::new(102.5, 197.0)).length() < 1.0, "{both:?}");
        let other_is_lifted = found(on_two_legs, &[(72.0, 197.0), (128.0, 150.0)]);
        assert!(
            (other_is_lifted - Point::new(72.0, 197.0)).length() < 1.0,
            "{other_is_lifted:?}"
        );
    }
}
