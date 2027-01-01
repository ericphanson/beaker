//! Where a bird holds on to a wire or a bough, or stands on an edge.

use crate::bird::{pieces, Bird};
use crate::distance::distances;
use crate::geometry::{Point, Rect};

/// Cells along the longer side of a bird, for finding its feet.
const CELLS: f32 = 96.0;
/// The detector is right about a foot if it is as sure as this, also if feathers or a branch hide it. The feet of a bird that
/// swims are so unlikely to be seen that they don't count.
const SURE: f32 = 0.5;
const UNSEEN: f32 = -2.0;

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
    let feet = feet(bird);
    if feet.is_empty() {
        return lowest(bird);
    }
    let sum = feet.iter().fold(Point::default(), |sum, foot| sum + *foot);
    let foot = sum / feet.len() as f32;
    // Feet that a branch hid in the photo are missing in the cutout. Then the bird sits on the lowest point above them.
    let top = bird.outline.extremes.iter().map(|p| p.y);
    let top = top.fold(f32::INFINITY, f32::min);
    let above = (0..=CELLS as usize).map(|k| {
        let y = foot.y + (top - foot.y) * (k as f32 / CELLS);
        Point::new(foot.x, y)
    });
    let mut inside = above.filter(|p| bird.outline.distance(*p) < 0.0);
    inside.next().unwrap_or_else(|| lowest(bird))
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

    /// A round body around (100, 80) with a long tail below it, and a piece of its perch farther down.
    fn bird(foot: Option<(f32, f32)>) -> Bird {
        let pixels = RgbaImage::from_fn(200, 300, |x, y| {
            let from = Point::new(x as f32 - 100.0, y as f32 - 80.0);
            let is_body = from.length() < 60.0;
            let is_tail = (130..145).contains(&x) && (80..220).contains(&y);
            let is_perch = (60..120).contains(&x) && (270..290).contains(&y);
            Rgba([
                90,
                90,
                90,
                if is_body || is_tail || is_perch {
                    255
                } else {
                    0
                },
            ])
        });
        let joints = foot.map(|(x, y)| {
            let foot = Mark {
                at: Point::new(x, y),
                seen: 1.0,
                sure: 0.9,
            };
            let mut joints = Joints::default();
            joints.legs[0][2] = foot;
            joints
        });
        let about = About {
            joints,
            ..About::default()
        };
        Bird::new(pixels, about).unwrap()
    }

    fn found(foot: Option<(f32, f32)>) -> Point {
        let bird = bird(foot);
        // `Bird::new` has cut off the empty rim.
        super::foot(&bird) * bird.unit + bird.middle + Point::new(41.0, 21.0)
    }

    #[test]
    fn a_bird_holds_on_with_its_feet() {
        // Feathers hide this foot, and a branch hid that one.
        let in_feathers = found(Some((90.0, 125.0)));
        assert!((in_feathers - Point::new(90.0, 125.0)).length() < 1.0);
        let behind_a_branch = found(Some((100.0, 160.0)));
        assert!(
            (behind_a_branch - Point::new(100.0, 140.0)).length() < 5.0,
            "{behind_a_branch:?}"
        );
    }

    #[test]
    fn a_piece_of_a_perch_is_no_foot() {
        assert!(found(None).y < 230.0);
    }
}
