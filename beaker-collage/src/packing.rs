//! Packs birds closely by their outlines.
//!
//! The birds are placed one after the other, large ones first, each as near to the center as it can
//! be, and preferably where it looks the right way without being turned much. The largest size at which
//! all find room is found by trial. Then each bird in turn grows a little, if there is room, and moves
//! to where its neighbors press on it least, a few times over. All of this is done several times with
//! slightly different sizes, and the best arrangement wins.
//!
//! [`grow`] and [`settle`] do only the second part, for birds that already are about where they should be.

use std::array::from_fn;
use std::cell::OnceCell;

use anyhow::Result;
use rayon::prelude::*;

use crate::aim::{Aiming, Look};
use crate::bird::{Bird, Outline};
use crate::distance::distances;
use crate::geometry::{median, wrap, Dice, Point, Rect};
use crate::layouts::Task;
use crate::place::Place;

/// Cells along the side of the square that each bird has on average, and the fewest along that of the
/// canvas, and the most in all.
const CELLS: [f32; 2] = [50.0, 165.0];
const MOST_CELLS: f32 = 1e6;
/// The space at the edges of the canvas, as a fraction of its shorter side. It is at least twice the gap
/// between birds.
const MARGIN: f32 = 0.02;
const MOST_MARGIN: f32 = 0.05;
/// Arrangements to choose from, and how much the sizes differ between them.
const TRIES: u64 = 4;
const VARIETY: f32 = 0.1;
/// How often the size is halved in the search for the largest at which all birds have room.
const HALVINGS: usize = 7;

/// Directions that are told apart when a bird looks for a place, which it does in steps of so many cells.
const DIRECTIONS: usize = 36;
const STRIDE: usize = 2;
/// What a square degree of [misfit](Aiming::misfit) costs, compared with distance from the center, which
/// is 1 at the edges of the canvas. Missing by 45 degrees is worth 0.6.
const MISFIT: f32 = 0.0003;
/// The same for a bird that is not turned and looks to the outside, compared with looking inward.
const OUTWARD: f32 = 0.6;

/// Rounds of growth, the size of a step, and how much more than the others a bird may grow in all.
const ROUNDS: usize = 12;
const GROWTH: f32 = 1.03;
const EXTRA: f32 = 1.35;
/// A bird that looks this many degrees better in another pose gets smaller by up to this factor so that it
/// has room for it.
const WORTH: f32 = 10.0;
const SHRINKAGE: f32 = 1.1;
/// How far a bird moves at once, in cells, and how much the center attracts it. The nearest neighbors
/// push it away with about 1.
const STEP: i32 = 5;
const PULL: f32 = 0.05;
/// A bird with a larger weight than this gets its place first.
const STAR: f32 = 1.25;
/// How many degrees better the other side must be before a bird that has a place is mirrored.
const LOYALTY: f32 = 12.0;
/// How much of the canvas a miss of one degree, on average, outweighs in the choice between
/// arrangements.
const MISSED: f32 = 0.004;

/// Rounds in which birds grow that are given with their places, the size at which they start, as a
/// fraction of the given one, and the size at which they stop.
const GROWING: usize = 100;
const FIRST: f32 = 0.4;
/// When birds have no more room, all shrink a little after so many rounds, up to a last time. Then they
/// move to the middle of the space that they have, and can grow larger than before.
const SHAKING: usize = 12;
const LAST_SHAKE: usize = 84;
const SHAKEN: f32 = 0.88;
const LAST: f32 = 1.9;

/// Where birds can be.
pub(crate) enum Room<'a> {
    /// On the canvas, and as near to this point as possible.
    Around(Point),
    /// In a shape on the canvas, of which this is the outline.
    Within(&'a Outline),
    /// On a canvas that continues at the opposite edge.
    Endless,
}

/// Packs the birds of a layout. `look` says where a bird looks from a point of the canvas.
pub(crate) fn pack(
    task: &Task,
    room: Room,
    look: &(dyn Fn(Point) -> Look + Sync),
) -> Result<Vec<Place>> {
    let table = Table::new(task, room, look);
    let tries = (0..TRIES).into_par_iter().map(|k| {
        let seed = task.style.seed.wrapping_mul(TRIES).wrapping_add(k);
        table.attempt(Dice::new(seed))
    });
    let tries: Vec<(f32, Vec<Place>)> = tries.collect::<Result<_>>()?;
    let best = tries
        .into_iter()
        .reduce(|a, b| if b.0 > a.0 { b } else { a });
    Ok(best.expect("there are some tries").1)
}

/// Lets birds grow from about these places and to about these sizes until they have no more room. They
/// move a little to make the most of it.
pub(crate) fn grow(
    task: &Task,
    room: Room,
    look: &(dyn Fn(Point) -> Look + Sync),
    places: &[Place],
) -> Result<Vec<Place>> {
    let table = Table::new(task, room, look);
    let common = median(places.iter().map(|place| place.size)).unwrap_or(1.0);
    let gap = table.gap(common);
    let small = |place: &Place| {
        let size = place.size * FIRST;
        let stamp = table.stamp(place.bird, Place { size, ..*place }, gap);
        let at = [place.at.x, place.at.y].map(|at| (at / table.cell) as i32);
        Packed { stamp, at }
    };
    let birds = places.iter().map(small).collect();
    let most = |place: &Place| (place.size * LAST).min(task.largest[place.bird]);
    let most = Vec::from_iter(places.iter().map(most));
    let done = |part| (task.progress)(part);
    let (birds, _) = table.settled(birds, &most, gap, GROWING, &done)?;
    let places = birds.iter().enumerate();
    Ok(places.map(|(k, bird)| table.place(k, bird)).collect())
}

/// Like [`grow`], for birds that had to be small in the place of another one. Now each gets its own size.
pub(crate) fn settle(
    task: &Task,
    room: Room,
    look: &(dyn Fn(Point) -> Look + Sync),
    places: &[Place],
) -> Result<Vec<Place>> {
    let common = median(
        places
            .iter()
            .map(|place| place.size / task.weights[place.bird]),
    );
    let own = |place: &Place| Place {
        size: common.unwrap_or(1.0) * task.weights[place.bird],
        ..*place
    };
    grow(task, room, look, &Vec::from_iter(places.iter().map(own)))
}

/// The canvas as a grid of cells, and what is the same for all attempts.
struct Table<'a> {
    task: &'a Task<'a>,
    room: Room<'a>,
    look: &'a (dyn Fn(Point) -> Look + Sync),
    aiming: Aiming,
    /// Birds in the order in which they are placed.
    order: Vec<usize>,
    /// Side of a cell in pixels.
    cell: f32,
    columns: i32,
    rows: i32,
    /// Cells where no bird can be.
    blocked: Vec<bool>,
    /// The space at the edges, in pixels.
    margin: f32,
    /// Where birds can be, from the center outward.
    spots: Vec<Spot>,
    /// About the size at which the birds just have room.
    guess: f32,
}

struct Spot {
    at: [i32; 2],
    /// From the center of the canvas, where the edges are at 1.
    distance: f32,
    /// The direction in which a bird should look from here, in steps.
    direction: usize,
}

/// The cells that a bird covers, counted from its middle.
#[derive(Clone)]
struct Stamp {
    /// With the size, side and turn of the bird.
    place: Place,
    cells: Vec<[i32; 2]>,
    /// Cells of the outline, and some inside, that stand for all when distances are measured.
    probes: Vec<[i32; 2]>,
    /// Where its middle can be: the first and last column, and the first and last row.
    room: [[i32; 2]; 2],
}

/// A bird on the table.
#[derive(Clone)]
struct Packed {
    stamp: Stamp,
    at: [i32; 2],
}

impl<'a> Table<'a> {
    fn new(task: &'a Task<'a>, room: Room<'a>, look: &'a (dyn Fn(Point) -> Look + Sync)) -> Self {
        let Point { x, y } = task.canvas;
        let area = x * y;
        let share = (area / task.birds.len() as f32).sqrt().min(x).min(y);
        let cell = (share / CELLS[0]).min(area.sqrt() / (CELLS[0] * 3.3));
        let cell = cell.max((area / MOST_CELLS).sqrt());
        let [columns, rows] = [x, y].map(|side| ((side / cell).round() as i32).max(1));

        let mut order = Vec::from_iter(0..task.birds.len());
        order.sort_by(|&a, &b| task.weights[b].total_cmp(&task.weights[a]));
        // First come birds with little choice, and then those that look at us, which suit the center.
        let looks_ahead = |k: usize| task.birds[k].gaze.is_none();
        let is_star = |k: usize| task.weights[k] > STAR;
        order.sort_by_key(|&k| (task.sides[k].is_none(), !is_star(k), !looks_ahead(k)));

        let weights = task.weights.iter().map(|weight| weight * weight);
        // Birds cover about so much of the canvas, by their number.
        let cover = (0.55 - 0.35 / (order.len() as f32).sqrt()).max(0.3);
        let margin = match room {
            Room::Around(_) => MARGIN * x.min(y),
            Room::Within(_) | Room::Endless => 0.0,
        };
        let mut table = Self {
            task,
            room,
            look,
            aiming: task.style.aiming(),
            order,
            cell,
            columns,
            rows,
            margin,
            blocked: vec![false; (columns * rows) as usize],
            spots: Vec::new(),
            guess: (cover * area / weights.sum::<f32>()).sqrt(),
        };
        if let Room::Within(shape) = table.room {
            let cells = (0..rows).flat_map(|y| (0..columns).map(move |x| [x, y]));
            let is_out = |at| shape.distance(table.point(at)) > 0.0;
            table.blocked = cells.map(is_out).collect();
        }
        let across = (0..columns).step_by(STRIDE);
        let spots = across.flat_map(|x| (0..rows).step_by(STRIDE).map(move |y| [x, y]));
        table.spots = spots.map(|at| table.spot(at)).collect();
        table
            .spots
            .sort_by(|a, b| a.distance.total_cmp(&b.distance));
        table
    }

    /// The middle of a cell in pixels.
    fn point(&self, [x, y]: [i32; 2]) -> Point {
        Point::new(x as f32 + 0.5, y as f32 + 0.5) * self.cell
    }

    /// From the point around which the birds are, where the edges are at 1.
    fn distance(&self, at: [i32; 2]) -> f32 {
        let half = self.task.canvas / 2.0;
        let middle = match self.room {
            Room::Around(middle) => middle,
            Room::Within(_) | Room::Endless => half,
        };
        let from_middle = self.point(at) - middle;
        Point::new(from_middle.x / half.x, from_middle.y / half.y).length()
    }

    fn spot(&self, at: [i32; 2]) -> Spot {
        let point = self.point(at);
        // Birds that stay as they were should at least not look away from the others.
        let inward = (self.task.canvas / 2.0 - point).angle();
        let direction = (self.look)(point).from(point).unwrap_or(inward);
        let step = 360.0 / DIRECTIONS as f32;
        Spot {
            at,
            distance: self.distance(at),
            direction: ((direction + 180.0) / step) as usize % DIRECTIONS,
        }
    }

    fn attempt(&self, mut dice: Dice) -> Result<(f32, Vec<Place>)> {
        let task = self.task;
        let weights = task.weights.iter();
        let varied = weights.map(|w| w * (1.0 + dice.between(-VARIETY, VARIETY)));
        let weights = Vec::from_iter(varied);
        let (mut common, mut step) = (0.0, self.guess);
        let mut birds = None;
        for halving in 0..HALVINGS {
            (task.progress)(0.5 * halving as f32 / HALVINGS as f32)?;
            if let Some(packed) = self.packed(&weights, common + step) {
                (common, birds) = (common + step, Some(packed));
            }
            step /= 2.0;
        }
        // Even dots may not have room, for example long birds that were cut off at the same side.
        let birds = birds.unwrap_or_else(|| self.piled(&weights, step));

        let gap = self.gap(common);
        let most = |k: usize| (common * weights[k] * EXTRA).min(task.largest[k]);
        let most = Vec::from_iter((0..birds.len()).map(most));
        let done = |part: f32| (task.progress)(0.5 + 0.5 * part);
        let (birds, taken) = self.settled(birds, &most, gap, ROUNDS, &done)?;
        let covered = taken.iter().filter(|taken| **taken).count() as f32 / taken.len() as f32;
        let places = birds.iter().enumerate();
        let places = Vec::from_iter(places.map(|(k, bird)| self.place(k, bird)));
        let missed = places.iter().map(|place| self.missed(place)).sum::<f32>();
        Ok((covered - MISSED * missed / places.len() as f32, places))
    }

    /// Lets birds grow up to these sizes, and move, as long as there is room. Also returns which cells are
    /// taken.
    fn settled(
        &self,
        mut birds: Vec<Packed>,
        most: &[f32],
        gap: f32,
        rounds: usize,
        done: &dyn Fn(f32) -> Result<()>,
    ) -> Result<(Vec<Packed>, Vec<bool>)> {
        let mut taken = self.blocked.clone();
        birds
            .iter()
            .for_each(|bird| self.mark(&mut taken, bird, true));
        for round in 0..rounds {
            done(round as f32 / rounds as f32)?;
            // Birds that were packed already have room.
            if (3 * SHAKING..=LAST_SHAKE).contains(&round) && round % SHAKING == 0 {
                for (k, bird) in birds.iter_mut().enumerate() {
                    self.mark(&mut taken, bird, false);
                    let size = bird.stamp.place.size * SHAKEN;
                    let place = Place {
                        size,
                        ..bird.stamp.place
                    };
                    bird.stamp = self.stamp(k, place, gap);
                    self.mark(&mut taken, bird, true);
                }
            }
            for &k in &self.order {
                self.mark(&mut taken, &birds[k], false);
                let now = birds[k].stamp.place;
                let grown = (now.size * GROWTH).min(most[k]);
                let near = |stamp| self.fit(stamp, birds[k].at, &taken, gap);
                let sized = |place: Place, size| near(self.stamp(k, Place { size, ..place }, gap));
                // If there is no room to grow or to look the right way, it at least moves.
                let better = self.better_aimed(k, &birds[k]).and_then(|(aimed, gain)| {
                    let smaller = now.size / if gain > WORTH { SHRINKAGE } else { 1.0 };
                    let mut sizes = [grown, now.size, smaller].into_iter();
                    sizes.find_map(|size| sized(aimed, size))
                });
                let better = better
                    .or_else(|| (grown > now.size).then(|| sized(now, grown))?)
                    .or_else(|| near(birds[k].stamp.clone()));
                let Packed { stamp, at } = &birds[k];
                let is_taken = |[x, y]: &[i32; 2]| {
                    let cell = self.index([x + at[0], y + at[1]]);
                    cell.is_some_and(|cell| taken[cell])
                };
                if let Some(better) = better {
                    birds[k] = better;
                } else if stamp.probes.iter().any(is_taken) {
                    let size = now.size / SHRINKAGE;
                    birds[k].stamp = self.stamp(k, Place { size, ..now }, gap);
                }
                self.mark(&mut taken, &birds[k], true);
            }
        }
        Ok((birds, taken))
    }

    /// Places the birds at this common size as if the table were empty. `None` if there is no room for one
    /// of them.
    fn packed(&self, weights: &[f32], common: f32) -> Option<Vec<Packed>> {
        let gap = self.gap(common);
        let reach = (gap + 1.0).ceil() as i32;
        let around = (-reach..=reach).flat_map(|y| (-reach..=reach).map(move |x| [x, y]));
        let is_near = |[x, y]: &[i32; 2]| ((x * x + y * y) as f32) < (gap + 1.0) * (gap + 1.0);
        let near = Vec::from_iter(around.filter(is_near));

        // Cells on birds or too near to them.
        let mut taken = self.blocked.clone();
        let mut packed = vec![None; weights.len()];
        for &k in &self.order {
            let bird = self.nearest(k, weights[k] * common, gap, &taken)?;
            for [x, y] in &bird.stamp.probes {
                for [dx, dy] in &near {
                    if let Some(cell) = self.index([x + dx + bird.at[0], y + dy + bird.at[1]]) {
                        taken[cell] = true;
                    }
                }
            }
            packed[k] = Some(bird);
        }
        packed.into_iter().collect()
    }

    /// All birds in the middle.
    fn piled(&self, weights: &[f32], common: f32) -> Vec<Packed> {
        let pile = |(k, weight): (usize, &f32)| {
            let stamp = self.stamp(k, self.unturned(k, weight * common), 0.0);
            let at = stamp.room.map(|[first, last]| (first + last) / 2);
            Packed { stamp, at }
        };
        weights.iter().enumerate().map(pile).collect()
    }

    /// The gap between birds of this size, in cells.
    fn gap(&self, common: f32) -> f32 {
        self.task.style.spacing.max(0.0) * common / self.cell
    }

    fn index(&self, [mut x, mut y]: [i32; 2]) -> Option<usize> {
        if matches!(self.room, Room::Endless) {
            (x, y) = (x.rem_euclid(self.columns), y.rem_euclid(self.rows));
        }
        let is_on = (0..self.columns).contains(&x) && (0..self.rows).contains(&y);
        is_on.then_some((y * self.columns + x) as usize)
    }

    fn mark(&self, taken: &mut [bool], bird: &Packed, value: bool) {
        for [x, y] in &bird.stamp.cells {
            if let Some(cell) = self.index([x + bird.at[0], y + bird.at[1]]) {
                taken[cell] = value || self.blocked[cell];
            }
        }
    }

    /// A bird as it was, or mirrored if it was cut off on the other side.
    fn unturned(&self, k: usize, size: f32) -> Place {
        Place {
            is_mirrored: self.task.sides[k].is_some_and(|side| side.is_mirrored),
            ..Place::new(k, Point::default(), size)
        }
    }

    /// The free place that suits a bird of this size best.
    fn nearest(&self, k: usize, size: f32, gap: f32, taken: &[bool]) -> Option<Packed> {
        let bird = self.task.birds[k];
        let unturned = self.unturned(k, size);
        let is_pinned = self.task.sides[k].is_some();
        let is_aimed = !is_pinned && (self.look)(Point::default()) != Look::AsPhotographed;
        // The poses that the bird can have, and for each direction one of them and what it costs. It is turned
        // in steps for now, because each pose takes time.
        let step = self.aiming.max_turn_of(bird) / 2.0;
        let mut poses: Vec<(Place, OnceCell<Stamp>)> = Vec::new();
        let choices: [_; DIRECTIONS] = from_fn(|direction| {
            let direction = (direction as f32 + 0.5) * 360.0 / DIRECTIONS as f32 - 180.0;
            let mut pose = unturned;
            let cost = if is_aimed {
                pose = self
                    .aiming
                    .aim(bird, pose, Look::Toward(direction), 0.0)
                    .place;
                pose.turn = (pose.turn / step.max(1.0)).round() * step;
                MISFIT * self.aiming.misfit(bird, direction)
            } else {
                let inward = bird.gaze.filter(|_| !is_pinned).map_or(1.0, |gaze| {
                    Point::toward(pose.direction(gaze)).dot(Point::toward(direction))
                });
                OUTWARD * (1.0 - inward) / 2.0
            };
            let known = poses.iter().position(|(known, _)| *known == pose);
            let which = known.unwrap_or_else(|| {
                poses.push((pose, OnceCell::new()));
                poses.len() - 1
            });
            (which, cost)
        });
        let mut best: Option<(f32, usize, [i32; 2])> = None;
        for spot in &self.spots {
            let least = best.map_or(f32::INFINITY, |(cost, ..)| cost);
            if spot.distance >= least {
                break;
            }
            let (which, more) = choices[spot.direction];
            let cost = spot.distance + more;
            if cost >= least {
                continue;
            }
            let (pose, stamp) = &poses[which];
            let stamp = stamp.get_or_init(|| self.stamp(k, *pose, gap));
            let at = if is_pinned {
                from_fn(|axis| spot.at[axis].clamp(stamp.room[axis][0], stamp.room[axis][1]))
            } else {
                spot.at
            };
            let has_room = (0..2).all(|axis| {
                let [first, last] = stamp.room[axis];
                (first..=last).contains(&at[axis])
            });
            let is_taken = |[x, y]: &[i32; 2]| {
                let cell = self.index([x + at[0], y + at[1]]);
                cell.is_some_and(|cell| taken[cell])
            };
            if has_room && !stamp.probes.iter().any(is_taken) {
                best = Some((cost, which, at));
            }
        }
        let (_, which, at) = best?;
        let stamp = poses.swap_remove(which).1.into_inner()?;
        Some(Packed { stamp, at })
    }

    /// The pose in which a bird looks where it should from where it is, and how many degrees better that
    /// is. `None` if it hardly differs.
    fn better_aimed(&self, k: usize, packed: &Packed) -> Option<(Place, f32)> {
        let now = packed.stamp.place;
        if self.task.sides[k].is_some() {
            return None;
        }
        let at = self.point(packed.at);
        let place = Place { at, ..now };
        let bird = self.task.birds[k];
        let aimed = self.aiming.aim(bird, place, (self.look)(at), LOYALTY);
        let pose = aimed.place;
        let differs = pose.is_mirrored != now.is_mirrored || (pose.turn - now.turn).abs() > 1.0;
        differs.then(|| (pose, self.missed(&place) - aimed.miss))
    }

    /// The cells under a bird. It gets smaller if it is larger than the canvas.
    fn stamp(&self, k: usize, mut place: Place, gap: f32) -> Stamp {
        let bird = self.task.birds[k];
        // As much as between birds, but a few large birds should not shrink for it.
        let short = self.task.canvas.x.min(self.task.canvas.y);
        let margin = (2.0 * gap * self.cell).min(MOST_MARGIN * short);
        let margin = margin.max(self.margin);
        place.at = Point::default();
        let bounds = place.bounds(bird);
        let room = self.task.canvas - Point::new(margin, margin) * 2.0;
        let fits = (room.x / bounds.size().x).min(room.y / bounds.size().y);
        place.size *= fits.clamp(1e-3, 1.0);
        let bounds = place.bounds(bird).map(|p| p / self.cell);

        let inset = (-self.task.style.spacing / 2.0).max(0.0);
        let frame = place.frame();
        // A cell that the bird only touches counts, too, so that thin legs are not lost.
        let touched = 0.5 * self.cell / place.size;
        let is_on = |x: i32, y: i32| {
            let p = frame.to_bird(Point::new(x as f32, y as f32) * self.cell);
            let distance = bird.outline.distance(p);
            distance + inset < touched
                || inset > 0.0 && distance < inset && bird.is_near_face(p, inset)
        };
        let [left, top] = [bounds.left, bounds.top].map(|side| side.floor() as i32 - 1);
        let [right, bottom] = [bounds.right, bounds.bottom].map(|side| side.ceil() as i32 + 1);
        let (wide, high) = ((right - left + 1) as usize, (bottom - top + 1) as usize);
        let all = (top..=bottom).flat_map(|y| (left..=right).map(move |x| [x, y]));
        let grid = Vec::from_iter(all.clone().map(|[x, y]| is_on(x, y)));
        let is_probe = |k: usize, [x, y]: [i32; 2]| {
            let (column, row) = (k % wide, k / wide);
            let is_edge = column == 0 || column + 1 == wide || row == 0 || row + 1 == high;
            let is_inside = || grid[k - 1] && grid[k + 1] && grid[k - wide] && grid[k + wide];
            x % 4 == 0 && y % 4 == 0 || is_edge || !is_inside()
        };
        let on = all.enumerate().filter(|(k, _)| grid[*k]);
        let probes = on.clone().filter(|(k, at)| is_probe(*k, *at));
        let probes = Vec::from_iter(probes.map(|(_, at)| at));
        Stamp {
            place,
            cells: on.map(|(_, at)| at).collect(),
            // Something must stand for a bird that is smaller than a cell.
            probes: if probes.is_empty() {
                vec![[0, 0]]
            } else {
                probes
            },
            room: self.room(k, bounds, margin / self.cell),
        }
    }

    /// Where the middle of a bird with these bounds can be. All is in cells.
    fn room(&self, k: usize, bounds: Rect, margin: f32) -> [[i32; 2]; 2] {
        if matches!(self.room, Room::Endless) {
            return [[i32::MIN / 4, i32::MAX / 4]; 2];
        }
        let touches = self.task.sides[k].map_or([false; 4], |side| side.touches);
        let size = self.task.canvas / self.cell;
        let along = |low: f32, high: f32, size: f32, touches: [bool; 2]| {
            let (first, last) = (-low - 0.5, size - high - 0.5);
            let [first, last] = match touches {
                [true, _] => [first, first],
                [_, true] => [last, last],
                _ => [first + margin, last - margin],
            };
            let middle = ((first + last) / 2.0).round() as i32;
            let (first, last) = (first.ceil() as i32, last.floor() as i32);
            if first <= last {
                [first, last]
            } else {
                [middle, middle]
            }
        };
        let [left, top, right, bottom] = touches;
        [
            along(bounds.left, bounds.right, size.x, [left, right]),
            along(bounds.top, bounds.bottom, size.y, [top, bottom]),
        ]
    }

    /// Finds the place near `at` where the other birds press least on this one. `None` if they are too
    /// near everywhere.
    fn fit(&self, stamp: Stamp, at: [i32; 2], taken: &[bool], gap: f32) -> Option<Packed> {
        let spans: [[i32; 2]; 2] = from_fn(|axis| {
            let [first, last] = stamp.room[axis];
            let at = at[axis].clamp(first, last);
            [(at - STEP).max(first), (at + STEP).min(last)]
        });
        let reach = (gap * 3.0).ceil() as i32 + 1;
        let [xs, ys] = from_fn(|axis| {
            let along = stamp.cells.iter().map(|cell| cell[axis]);
            let (low, high) = along.fold((0, 0), |(low, high), at| (low.min(at), high.max(at)));
            [spans[axis][0] + low - reach, spans[axis][1] + high + reach]
        });
        let columns = (xs[1] - xs[0] + 1) as usize;
        let cells = (ys[0]..=ys[1]).flat_map(|y| (xs[0]..=xs[1]).map(move |x| [x, y]));
        let is_taken = |at| self.index(at).is_some_and(|cell| taken[cell]);
        // From the edge of one cell to that of the other.
        let mut free = distances(cells.map(is_taken), columns);
        free.iter_mut().for_each(|distance| *distance -= 0.5);
        let probes = |[x, y]: [i32; 2]| {
            let (x, y) = (x - xs[0], y - ys[0]);
            let probes = stamp.probes.iter();
            probes.map(move |[dx, dy]| (y + dy) as usize * columns + (x + dx) as usize)
        };
        let wide = gap.max(2.0);
        let press = |free: &f32| {
            let near = wide / (free.max(0.0) + wide / 2.0);
            near * near + if *free < 0.0 { 20.0 } else { 0.0 }
        };
        let press = Vec::from_iter(free.iter().map(press));
        let pull = match self.room {
            Room::Around(_) => PULL,
            Room::Within(_) | Room::Endless => 0.0,
        };
        let cost = |at: [i32; 2]| {
            let sum: f32 = probes(at).map(|k| press[k]).sum();
            sum / stamp.probes.len() as f32 + pull * self.distance(at)
        };
        let [[left, right], [top, bottom]] = spans;
        let near = (top..=bottom).flat_map(|y| (left..=right).map(move |x| [x, y]));
        let costs = near.map(|at| (cost(at), at));
        let (_, at) = costs.min_by(|a, b| a.0.total_cmp(&b.0))?;
        let nearest = probes(at).map(|k| free[k]).fold(f32::INFINITY, f32::min);
        (nearest >= gap).then_some(Packed { stamp, at })
    }

    /// The place on the canvas, exactly at the edge if the bird is cut off there.
    fn place(&self, k: usize, packed: &Packed) -> Place {
        let mut place = Place {
            at: self.point(packed.at),
            ..packed.stamp.place
        };
        if let Some(side) = self.task.sides[k] {
            let bounds = place.bounds(self.task.birds[k]);
            let [left, top, right, bottom] = side.touches;
            let Point { x, y } = self.task.canvas;
            let along = |[first, last]: [bool; 2], low: f32, high: f32| match (first, last) {
                (true, _) => -low,
                (_, true) => high,
                _ => 0.0,
            };
            place.at += Point::new(
                along([left, right], bounds.left, x - bounds.right),
                along([top, bottom], bounds.top, y - bounds.bottom),
            );
        }
        place
    }

    /// By how many degrees a bird looks past its target.
    fn missed(&self, place: &Place) -> f32 {
        let bird: &Bird = self.task.birds[place.bird];
        let Some((gaze, (head, _))) = bird.gaze.zip(bird.head) else {
            return 0.0;
        };
        let target = (self.look)(place.at).from(place.frame().to_canvas(head));
        target.map_or(0.0, |target| wrap(target - place.direction(gaze)).abs())
    }
}
