//! Birds close together, like a band in a photo. The lower edge of the canvas cuts them off, so nobody
//! misses the ground on which they stand.
//!
//! The birds are placed from front to back. Each is tried everywhere, also mirrored, and gets the place
//! that costs least: near the middle, looking where it should, its face free and its feet hidden.

use anyhow::Result;
use rayon::prelude::*;

use super::crowd::{Front, Stamp};
use super::{Arranged, Task};
use crate::aim::{Aiming, Look};
use crate::geometry::{median, wrap, Dice, Point, Rect};
use crate::place::Place;
use crate::Gaze;

/// Cells per size of the usual bird.
const CELLS: f32 = 10.0;
/// How much heads count for the sizes of the birds, and by how much sizes differ at random.
const HEADS: f32 = 0.5;
const VARIETY: f32 = 0.05;
/// How much larger the birds at the back are, because they hide more.
const BACK: f32 = 1.12;
/// The space at the sides and at the top, as fractions of the width and the height of the canvas.
const MARGINS: [f32; 2] = [0.05, 0.08];
/// The most attempts to match the shape of the group to that of the canvas.
const TRIES: usize = 6;
/// Large groups need fewer.
const LARGE_TRIES: usize = 3;
/// A bird in a large group shows less of itself. These are the numbers of birds between which that
/// changes, and what they show at least, how far their heads are apart in sizes, and how round the group is
/// (2 is an ellipse, and with more it becomes a rectangle).
const NUMBERS: [f32; 2] = [16.0, 40.0];
const VISIBLE: [f32; 2] = [0.42, 0.30];
const APART: [f32; 2] = [0.10, 0.05];
const ROUND: [f32; 2] = [2.5, 6.0];
/// The search for a place first looks at every such row and column of cells.
const COARSE: usize = 4;
/// How much of a bird the lower edge cuts off, in sizes.
const CROPPED: f32 = 0.35;
/// Birds look up or down only a little, or they would have to lean. This is the part of the rise that is
/// left when they look outward or inward.
const FLAT: f32 = 0.35;
/// The least and the largest ratio of the width of a group to its height, whatever the canvas is like.
const ASPECTS: [f32; 2] = [0.3, 6.0];
/// The height of the point from which they look away, as a fraction of the height of the group.
const FOCUS: f32 = 0.3;

/// A bird in the group. Its place is in cells, from the middle of the lower edge.
struct Member {
    place: Place,
    bounds: Rect,
    /// How much its feet seem to hang in the air.
    air: f32,
    /// The direction in which it should look.
    look: Option<f32>,
}

struct Group<'a> {
    task: &'a Task<'a>,
    aiming: Aiming,
    /// From 0 for a small group to 1 for a large one.
    large: f32,
}

/// Half the width of the group, and its height, in cells.
#[derive(Clone, Copy)]
struct Extent {
    half: f32,
    high: f32,
}

pub(crate) fn arrange(task: &Task) -> Result<Arranged> {
    let canvas = task.canvas;
    let count = task.birds.len() as f32;
    let group = Group {
        task,
        aiming: task.style.aiming(),
        large: ((count - NUMBERS[0]) / (NUMBERS[1] - NUMBERS[0])).clamp(0.0, 1.0),
    };
    let room = Point::new(
        canvas.x * (1.0 - 2.0 * MARGINS[0]),
        canvas.y * (1.0 - MARGINS[1]),
    );
    let mut aspect = (room.x / room.y * 0.8).clamp(ASPECTS[0], ASPECTS[1]);
    let mut best: Option<(f32, f32, Rect, Extent, Vec<Member>)> = None;
    let tries = if group.large < 1.0 {
        TRIES
    } else {
        LARGE_TRIES
    };
    for k in 0..tries {
        (task.progress)(k as f32 / tries as f32)?;
        let seed = task.style.seed.wrapping_mul(TRIES as u64);
        let mut dice = Dice::new(seed.wrapping_add(k as u64));
        let (members, extent) = group.gathered(aspect, &mut dice);
        let corners = members.iter().flat_map(|member| member.bounds.corners());
        let bounds = Rect::around(corners);
        let size = Point::new(bounds.size().x, -bounds.top);
        let zoom = (room.x / size.x).min(room.y / size.y);
        let air = members.iter().map(|member| member.air).sum::<f32>() / count;
        let score = zoom * (1.0 - 0.5 * air);
        aspect *= libm::powf(room.x / room.y * size.y / size.x, 0.8);
        aspect = aspect.clamp(ASPECTS[0], ASPECTS[1]);
        if best.as_ref().is_none_or(|(most, ..)| score > *most) {
            best = Some((score, zoom, bounds, extent, members));
        }
    }
    let Some((_, zoom, bounds, extent, members)) = best else {
        return Ok(Arranged {
            center: canvas / 2.0,
            ..Arranged::default()
        });
    };
    let origin = Point::new(canvas.x / 2.0 - bounds.center().x * zoom, canvas.y);
    let place = |member: &Member| Place {
        at: origin + member.place.at * zoom,
        size: member.place.size * zoom,
        ..member.place
    };
    let looks = members.iter().rev().map(|member| member.look);
    Ok(Arranged {
        places: members.iter().rev().map(place).collect(),
        center: origin + Point::new(0.0, -FOCUS * extent.high) * zoom,
        looks: looks.map(|look| look.map(Look::Toward)).collect(),
        ..Arranged::default()
    })
}

impl Group<'_> {
    fn between(&self, [small, large]: [f32; 2]) -> f32 {
        small + (large - small) * self.large
    }

    /// The birds from front to back, in a group with about this ratio of width to height.
    fn gathered(&self, aspect: f32, dice: &mut Dice) -> (Vec<Member>, Extent) {
        let task = self.task;
        let count = task.birds.len();
        let even = task.even(HEADS).into_iter();
        let mut sizes =
            Vec::from_iter(even.map(|size| size * CELLS * (1.0 + dice.between(-VARIETY, VARIETY))));

        // Small birds stand in front, and those whose faces nobody can see at the back.
        let tall = |k: usize| {
            let bird = task.birds[k];
            let bounds = Place::new(k, Point::default(), sizes[k]).bounds(bird);
            let head = bird.head.map_or(0.0, |(head, _)| head.y * sizes[k]);
            bounds.bottom - head
        };
        let tall = Vec::from_iter((0..count).map(tall));
        let usual = median(tall.iter().copied()).unwrap_or(1.0);
        let rank = |k: usize| {
            let bird = task.birds[k];
            tall[k] / usual + if bird.hides_face() { 0.4 } else { 0.0 } + dice.between(-0.1, 0.1)
        };
        let rank = Vec::from_iter((0..count).map(rank));
        let mut order = Vec::from_iter(0..count);
        order.sort_by(|a, b| rank[*a].total_cmp(&rank[*b]));
        for (position, &k) in order.iter().enumerate() {
            let back = position as f32 / (count.max(2) - 1) as f32;
            sizes[k] *= 1.0 + (BACK - 1.0) * back;
        }

        let stamp =
            |&k: &usize| Stamp::new(task.birds[k], Place::new(k, Point::default(), sizes[k]));
        let area = order.iter().map(|k| stamp(k).all.count as f32).sum::<f32>();
        let half = (0.5 * area * aspect).sqrt() / 2.0;
        let extent = Extent {
            half,
            high: 2.0 * half / aspect,
        };
        let mut front = Front::new(1.3 * half + 4.0 * CELLS, 1.5 * extent.high + 4.0 * CELLS);
        let mut heads = Vec::new();
        let mut members = Vec::new();
        for &k in &order {
            let (member, stamp) = self.placed(k, sizes[k], extent, &front, &heads);
            let at = member.place.at;
            heads.push((at + stamp.head.0, stamp.head.1));
            front.cover(&stamp, [at.x as i32, at.y as i32]);
            members.push(member);
        }
        (members, extent)
    }

    /// Where a bird looks with its head here, or `None` if it stays as it was photographed.
    fn target(&self, head: Point, extent: Extent) -> Option<f32> {
        let Point { x, y } = Point::new(head.x / extent.half, head.y / extent.high);
        let outward = Point::new(x, (y + FOCUS) * FLAT);
        match self.task.style.gaze {
            Gaze::AsPhotographed => None,
            Gaze::Out => Some(outward.angle()),
            Gaze::In => Some((-outward).angle()),
            Gaze::Left => Some(180.0),
            Gaze::Right | Gaze::OneWay | Gaze::Around => Some(0.0),
            Gaze::At(p) => {
                let point = Point::new((p.x - 0.5) * 2.0 * extent.half, (p.y - 1.0) * extent.high);
                Some((point - head).angle())
            }
        }
    }

    /// The best place for a bird behind those that are in front.
    fn placed(
        &self,
        k: usize,
        size: f32,
        extent: Extent,
        front: &Front,
        heads: &[(Point, f32)],
    ) -> (Member, Stamp) {
        let bird = self.task.birds[k];
        let Extent { half, high } = extent;
        let spread = self.task.style.spacing + 0.4;
        let visible = (self.between(VISIBLE) + 1.45 * spread).clamp(0.1, 1.0);
        let apart = (self.between(APART) + spread).max(0.0) * CELLS;
        let round = self.between(ROUND);
        // What the edge of the photo cut off has to be out of sight.
        let hang = if bird.is_cut[3] { 3.0 } else { 1.0 };
        let gaze = bird
            .gaze
            .filter(|_| self.task.style.gaze != Gaze::AsPhotographed);
        let is_star = bird.looks_at_us();
        let sides: &[bool] = if gaze.is_some() && self.aiming.may_mirror {
            &[false, true]
        } else {
            &[false]
        };
        let mut best = (f32::INFINITY, Place::new(k, Point::default(), size), 0.0);
        for &is_mirrored in sides {
            let place = Place {
                is_mirrored,
                ..Place::new(k, Point::default(), size)
            };
            let stamp = Stamp::new(bird, place);
            let (head, head_size) = stamp.head;
            let height = stamp.bounds.size().y;
            let gaze = gaze.map(|gaze| place.direction(gaze));
            let part = |far: f32| libm::powf(far.max(0.0), round);
            let [left, right] = [-1.3 * half - head.x, 1.3 * half - head.x].map(|x| x as i32);
            let [top, bottom] = [-1.5 * high - head.y, -head.y].map(|y| y as i32);
            let row = |y: i32, step: usize, mut best: (f32, Place, f32)| {
                let up = part(-(y as f32 + head.y) / high);
                let near = |(other, other_size): &&(Point, f32)| {
                    1.15 * (y as f32 + head.y - other.y).abs()
                        < 0.95 * (head_size + other_size) + apart
                };
                let near = Vec::from_iter(heads.iter().filter(near));
                for x in (left..=right).step_by(step) {
                    let at = Point::new(x as f32, y as f32);
                    let head = at + head;
                    let aside = head.x.abs() / half;
                    // First what is quick to compute, because most places are too far from the middle.
                    let mut cost = libm::powf(part(aside) + up, 1.0 / round);
                    if heads.is_empty() {
                        cost += 3.0 * aside;
                    }
                    if is_star {
                        cost += 0.8 * aside;
                    }
                    if cost >= best.0 {
                        continue;
                    }
                    if let Some((gaze, target)) = gaze.zip(self.target(head, extent)) {
                        let past = wrap(target - gaze).abs();
                        let miss = past - self.aiming.max_turn_of(bird) - self.aiming.slack;
                        cost += 1.2 * miss.max(0.0) / 90.0;
                    }
                    let below = at.y + stamp.bounds.bottom;
                    let lift = if below > 0.0 {
                        (CROPPED - below / CELLS).max(0.0) + (below - 0.5 * height).max(0.0) / CELLS
                    } else {
                        CROPPED
                    };
                    cost += 0.5 * lift;
                    if cost >= best.0 {
                        continue;
                    }
                    let crowded = |(other, other_size): &&(Point, f32)| {
                        let between = Point::new(head.x - other.x, 1.15 * (head.y - other.y));
                        let near = between.length() / (0.95 * (head_size + other_size) + apart);
                        (1.0 - near).max(0.0) * (1.0 - near).max(0.0)
                    };
                    cost += 2.5 * near.iter().map(crowded).sum::<f32>();
                    if cost >= best.0 {
                        continue;
                    }
                    let at = [x, y];
                    // Better a bird that is hidden a little too much than one without a place.
                    let too_much = |hidden: f32, most: f32| 100.0 * (hidden - most).max(0.0);
                    cost += too_much(front.hidden(&stamp.face, at), 0.03);
                    if cost >= best.0 {
                        continue;
                    }
                    let hidden = front.hidden(&stamp.all, at);
                    cost += too_much(front.hidden(&stamp.near, at), 0.30)
                        + too_much(hidden, 1.0 - visible)
                        + 0.1 * hidden;
                    if !heads.is_empty() && visible < 0.7 {
                        cost += 2.5 * (0.10 - hidden).max(0.0);
                    }
                    if cost >= best.0 {
                        continue;
                    }
                    let feet = front.hidden(&stamp.feet, at);
                    let feet = feet.min(front.hidden(&stamp.low, at) / 0.6);
                    let held = front.hidden(&stamp.under, at);
                    let air = 3.0 * (0.85 - feet).max(0.0) + 0.5 * (1.0 - held);
                    cost += air * hang;
                    if cost < best.0 {
                        let at = Point::new(x as f32, y as f32);
                        best = (cost, Place { at, ..place }, air);
                    }
                }
                best
            };
            // A good place that is found early rules out most others quickly.
            let rows = top..=bottom.max(top);
            for y in rows.clone().step_by(COARSE) {
                best = row(y, COARSE, best);
            }
            let found = Vec::from_par_iter(rows.into_par_iter().map(|y| row(y, 1, best)));
            best = found
                .into_iter()
                .fold(best, |a, b| if b.0 < a.0 { b } else { a });
        }
        let (_, mut place, air) = best;
        let head = bird.head.map_or(Point::default(), |(center, _)| center);
        let held = place.frame().to_canvas(head);
        let look = self.target(held, extent);
        if let Some((gaze, target)) = gaze.zip(look) {
            place.turn = self.aiming.turn(bird, target - place.direction(gaze));
            // The head stays where it is.
            place.at += held - place.frame().to_canvas(head);
        }
        place.at = Point::new(place.at.x.round(), place.at.y.round());
        let member = Member {
            place,
            bounds: place.bounds(bird),
            air,
            look,
        };
        (member, Stamp::new(bird, place))
    }
}
