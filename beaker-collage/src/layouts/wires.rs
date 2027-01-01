//! Birds on wires, in small parties that look at each other.

use anyhow::Result;

use super::{Arranged, Task};
use crate::aim::Look;
use crate::bird::Bird;
use crate::distance::distances;
use crate::geometry::{Dice, Point, Rect};
use crate::place::{Place, Posed};
use crate::setting::{Setting, Wire};
use crate::{Dial, Dials, Gaze};

/// How much heads count for the sizes of the birds.
const HEADS: f32 = 0.4;
/// The most wires, and with fewer of them a picture is calmer, so that birds can be a little smaller.
const WIRES: usize = 9;
const NEARLY: f32 = 0.8;
/// With more wires than usual that somebody has chosen, birds have at least this fraction of their usual size.
const KEPT: f32 = 0.5;
/// The most that birds cover of the length of a wire, and of the space between two wires (four of five
/// birds with half of what hangs down).
const COVERED: f32 = 0.70;
const HIGH: f32 = 1.12;
/// How far wires sag, and how much one end is higher than the other, as fractions of the height of the
/// canvas.
const SAG: [f32; 2] = [0.02, 0.035];
const TILT: f32 = 0.012;
const THICK: f32 = 0.0022;
/// How many birds sit together.
const PARTY: [usize; 6] = [1, 2, 2, 3, 3, 4];
/// The least space at the ends of a wire, as a fraction of its length.
const END: f32 = 0.025;
/// Arrangements to choose from. If birds cover each other even in the best one, which then is worse than `GOOD`, all birds
/// become smaller for the next round, which ends with the first good one.
const TRIES: usize = 80;
const ROUNDS: usize = 6;
const GOOD: f32 = 0.15;
const SMALLER: f32 = 0.92;
/// Cells along the longer side of a bird, for finding its feet.
const CELLS: f32 = 96.0;

pub(crate) fn arrange(task: &Task) -> Result<Arranged> {
    let canvas = task.canvas;
    let feet = Vec::from_iter(task.birds.iter().map(|bird| foot(bird)));
    let even = task.even(HEADS);
    let reach = Vec::from_iter((0..even.len()).map(|k| {
        let bounds = Rect::around(task.birds[k].outline.extremes.iter().copied());
        // Up, down, and across.
        let up = feet[k].y - bounds.top;
        let down = bounds.bottom - feet[k].y;
        [up, down, bounds.size().x].map(|length| length * even[k])
    }));
    let size = |wires: usize| {
        let step = canvas.y / (wires as f32 + 0.45);
        let wide = reach.iter().map(|[_, _, wide]| wide).sum::<f32>();
        let high = part(reach.iter().map(|[up, down, _]| up + 0.5 * down), 0.8);
        let up = part(reach.iter().map(|[up, ..]| *up), 0.75);
        let along = COVERED * wires as f32 * canvas.x / wide.max(1e-3);
        let widest = reach.iter().map(|[_, _, wide]| *wide).fold(1e-3, f32::max);
        let one = (1.0 - 2.0 * END) * canvas.x / widest;
        along.min(one).min(HIGH * step / high).min(0.94 * step / up)
    };
    let largest = (1..=WIRES).map(size).fold(0.0, f32::max);
    let count = (1..=WIRES).find(|wires| size(*wires) >= NEARLY * largest);
    let usual = count.unwrap_or(1);
    // Somebody can choose another number. All birds on a single wire are a picture of its own.
    let most = (usual..=WIRES.min(even.len().max(usual)))
        .take_while(|wires| size(*wires) >= KEPT * size(usual))
        .last();
    let most = most.unwrap_or(usual);
    let own = task.style.dials.count(Dial::Wires);
    let count = own.map_or(usual, |own| own.clamp(1, most));
    let size = size(count);
    let step = canvas.y / (count as f32 + 0.45);

    // Following the outline of a bird takes much longer than moving it.
    let posed = |bird| Posed::new(bird, Place::new(0, Point::default(), 1.0), 0.0);
    let mut posed = Vec::from_iter(task.birds.iter().map(|bird| posed(bird)));
    let mut best: Option<(f32, Vec<Place>, Vec<Wire>)> = None;
    for k in 0..ROUNDS * TRIES {
        let (round, k) = (k / TRIES, k % TRIES);
        (task.progress)(k as f32 / TRIES as f32)?;
        if round > 0 && best.as_ref().is_some_and(|(bad, ..)| *bad <= GOOD) {
            break;
        }
        let size = size * libm::powf(SMALLER, round as f32);
        let seed = task.style.seed.wrapping_mul(TRIES as u64);
        let mut dice = Dice::new(seed.wrapping_add(k as u64));
        let wire = |k: usize| {
            let y = step * (0.94 + k as f32);
            let sag = dice.between(SAG[0], SAG[1]) * canvas.y;
            let tilt = dice.between(-TILT, TILT) * canvas.y;
            let points = [
                Point::new(0.0, y - tilt),
                Point::new(canvas.x / 2.0, y + 2.0 * sag),
                Point::new(canvas.x, y + tilt),
            ];
            Wire(points, THICK * canvas.x.min(canvas.y))
        };
        let wires = Vec::from_iter((0..count).map(wire));
        let sizes = Vec::from_iter(even.iter().map(|even| even * size));
        let places = perched(task, &sizes, &feet, &wires, &mut dice);
        let bad = badness(canvas, &mut posed, &places);
        if best.as_ref().is_none_or(|(least, ..)| bad < *least) {
            best = Some((bad, places, wires));
        }
    }
    let (_, places, wires) = best.expect("there are some tries");
    let setting = Setting {
        wires,
        dials: Dials::from_iter([(Dial::Wires, count as f32)]),
        limits: vec![(Dial::Wires, [1.0, most as f32])],
        ..Setting::default()
    };
    Ok((places, canvas / 2.0, setting))
}

/// The value below which there is this part of the others.
fn part(values: impl Iterator<Item = f32>, part: f32) -> f32 {
    let mut values = Vec::from_iter(values);
    values.sort_by(f32::total_cmp);
    let last = values.len().saturating_sub(1);
    values
        .get((last as f32 * part).round() as usize)
        .copied()
        .unwrap_or(1.0)
}

/// Distributes the birds over the wires, in parties with random gaps between them.
fn perched(
    task: &Task,
    sizes: &[f32],
    feet: &[Point],
    wires: &[Wire],
    dice: &mut Dice,
) -> Vec<Place> {
    let length = task.canvas.x;
    let count = sizes.len();
    let across = |k: usize| {
        let bounds = Rect::around(task.birds[k].outline.extremes.iter().copied());
        [bounds.left, bounds.right].map(|x| x * sizes[k])
    };
    let wide = |k: usize| across(k)[1] - across(k)[0];
    // The wide ones first, each on the wire that has most room.
    let mut order = Vec::from_iter(0..count);
    order.sort_by(|a, b| wide(*b).total_cmp(&wide(*a)));
    let mut on = vec![Vec::new(); wires.len()];
    let mut used = vec![0.0; wires.len()];
    for k in order {
        let load = |wire: usize| used[wire] + 0.02 * length * dice.roll();
        let loads = Vec::from_iter((0..wires.len()).map(load));
        let least = |a: &usize, b: &usize| loads[*a].total_cmp(&loads[*b]);
        let wire = (0..wires.len()).min_by(least).unwrap_or(0);
        on[wire].push(k);
        used[wire] += wide(k);
    }
    let aiming = task.style.aiming();
    let usual = part(sizes.iter().copied(), 0.5);
    let near = task.style.spacing.max(-0.5) * usual;
    let mut places = Vec::new();
    for (wire, birds) in wires.iter().zip(&mut on) {
        for k in (1..birds.len()).rev() {
            birds.swap(k, dice.below(k + 1));
        }
        let mut parties = Vec::new();
        let mut left = &birds[..];
        while !left.is_empty() {
            let party = PARTY[dice.below(PARTY.len())].min(left.len());
            let (party, others) = left.split_at(party);
            parties.push(party);
            left = others;
        }
        let inside = birds.iter().map(|k| wide(*k)).sum::<f32>()
            + near * (birds.len() - parties.len()) as f32;
        let spare = (length * (1.0 - 2.0 * END) - inside).max(0.0);
        let shares = Vec::from_iter((0..=parties.len()).map(|_| 0.4 + dice.roll()));
        let all = shares.iter().sum::<f32>();
        let mut x = END * length + spare * shares[0] / all;
        for (party, share) in parties.iter().zip(&shares[1..]) {
            let party_wide = party.iter().map(|k| wide(*k) + near).sum::<f32>() - near;
            let middle = x + party_wide / 2.0;
            for &k in *party {
                let bird = task.birds[k];
                let center = x + wide(k) / 2.0;
                let is_left = if party.len() == 1 {
                    center < length / 2.0
                } else {
                    center < middle
                };
                let look = match task.style.gaze {
                    Gaze::In | Gaze::Around => Look::Toward(if is_left { 0.0 } else { 180.0 }),
                    Gaze::Out => Look::Toward(if is_left { 180.0 } else { 0.0 }),
                    _ => task.look(task.canvas / 2.0, 0.0),
                };
                let place = Place::new(k, Point::new(center, wire.0[1].y), sizes[k]);
                let mut place = aiming.aim(bird, place, look, 0.0).place;
                let bounds = place.bounds(bird);
                place.at.x += x - bounds.left;
                // The feet are on the wire, or a hair below its upper edge.
                let feet = place.frame().to_canvas(feet[k]);
                let on_wire = wire.at(feet.x / length);
                place.at.y += on_wire.y - feet.y + wire.1;
                x += wide(k) + near;
                places.push(place);
            }
            x += spare * share / all - near;
        }
    }
    places
}

/// How much birds touch each other or leave the canvas, in sizes (of the smaller one).
fn badness(canvas: Point, posed: &mut [Posed], places: &[Place]) -> f32 {
    for place in places {
        posed[place.bird].put(*place);
    }
    let mut bad = 0.0;
    for (k, place) in places.iter().enumerate() {
        let (one, size) = (&posed[place.bird], place.size);
        let gap = 0.05 * size;
        for two in &places[..k] {
            let apart = one.gap(&posed[two.bird], gap).distance;
            bad += (gap - apart).max(0.0) / size.min(two.size);
        }
        let bounds = place.bounds(one.bird);
        let outside = [-bounds.top, bounds.bottom - canvas.y];
        bad += outside.map(|by| by.max(0.0) / size).iter().sum::<f32>();
    }
    bad
}

/// Where a bird holds on, in units: the lowest part on the belly's side of the line from its tail to its
/// head. Legs may point anywhere on that side, and a tail that hangs down is no foot.
fn foot(bird: &Bird) -> Point {
    let bounds = Rect::around(bird.outline.extremes.iter().copied());
    let size = bounds.size();
    let each = size.x.max(size.y) / CELLS;
    // With a cell around the bird.
    let [columns, rows] = [size.x, size.y].map(|side| (side / each).ceil() as usize + 2);
    let point = |k: usize| {
        let (x, y) = ((k % columns) as f32 - 0.5, (k / columns) as f32 - 0.5);
        Point::new(bounds.left + x * each, bounds.top + y * each)
    };
    let depths = Vec::from_iter((0..columns * rows).map(|k| -bird.outline.distance(point(k))));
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
