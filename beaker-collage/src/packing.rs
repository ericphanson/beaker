//! Packs birds closely by their outlines.
//!
//! The birds are placed one after the other, large ones first, each as near to the center as it can
//! be, and preferably where it looks the right way without being turned much. The largest size at which
//! all find room is found by trial. Then each bird in turn grows a little, if there is room, and moves
//! to where its neighbors press on it least, a few times over. All of this is done several times with
//! slightly different sizes, and the best arrangement wins.
//!
//! [`grow`] does only the second part, for birds that already are about where they should be. [`grow_between`] lets single birds fill
//! the room beside them, while nobody else moves.

use std::array::from_fn;
use std::cell::{Cell, OnceCell};
use std::ops::Range;
use std::rc::Rc;

use anyhow::Result;
use rayon::prelude::*;

use crate::aim::{Aiming, Look};
use crate::bird::{Bird, Outline};
use crate::distance::{from_square, squares_in_columns, Nearest};
use crate::geometry::{median, wrap, Dice, Point, Rect};
use crate::layouts::Task;
use crate::place::{Frame, Place};
use crate::Style;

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
pub(crate) const EXTRA: f32 = 1.35;
/// A bird that looks this many degrees better in another pose gets smaller by up to this factor so that it
/// has room for it.
const WORTH: f32 = 10.0;
const SHRINKAGE: f32 = 1.1;
/// How far a bird moves at once, in cells, and how much the center attracts it. The nearest neighbors
/// push it away with about 1.
const STEP: i32 = 5;
const PULL: f32 = 0.05;
/// So many places next to each other are judged at once. It is at least the number of steps to both sides.
const AT_ONCE: usize = 12;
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
/// Rounds in which birds only fill the room between others that stay. Nobody shrinks in them.
const FILLING: usize = 3 * SHAKING;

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
        let stamp = table
            .stamp(place.bird, Place { size, ..*place }, gap)
            .into();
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

/// Lets some of these birds grow where they are, as far as the others leave them room, which stay exactly as they are. `sizes` says for
/// the position of a place at which size its bird starts and at which it stops, or `None` if it stays. Its middle moves by at most
/// `nudge` to the side, up or down, in diagonals of the canvas.
pub(crate) fn grow_between(
    birds: &[&Bird],
    canvas: Point,
    style: &Style,
    room: Room,
    places: &[Place],
    sizes: &dyn Fn(usize) -> Option<[f32; 2]>,
    nudge: f32,
) -> Vec<Place> {
    let task = Task {
        birds: birds.to_vec(),
        weights: vec![1.0; birds.len()],
        sizes: vec![1.0; birds.len()],
        largest: vec![f32::INFINITY; birds.len()],
        usual: median(places.iter().map(|place| place.size)).unwrap_or(1.0),
        sides: vec![None; birds.len()],
        canvas,
        style: style.clone(),
        progress: &|_| Ok(()),
    };
    let look = |_: Point| Look::AsPhotographed;
    let mut table = Table::new(&task, room, &look);
    let far = nudge * canvas.length();
    let cell = |at: f32| (at / table.cell) as i32;
    let home = |place: &Place| [place.at.x, place.at.y].map(|at| [cell(at - far), cell(at + far)]);
    table.homes = places.iter().map(home).collect();
    let gap = table.gap(task.usual);
    let sizes = Vec::from_iter((0..places.len()).map(sizes));
    table.order.retain(|k| sizes[*k].is_some());
    let put = |(k, place): (usize, &Place)| {
        let size = sizes[k].map_or(place.size, |[first, _]| first);
        let stamp = table.stamp(k, Place { size, ..*place }, gap).into();
        let at = [place.at.x, place.at.y].map(|at| (at / table.cell) as i32);
        Packed { stamp, at }
    };
    let first = Vec::from_iter(places.iter().enumerate().map(put));
    let most = Vec::from_iter(
        sizes
            .iter()
            .map(|sizes| sizes.map_or(0.0, |[_, most]| most)),
    );
    let found = table.settled(first.clone(), &most, gap, FILLING, &|_| Ok(()));
    let (packed, _) = found.expect("nobody stops it");
    let place = |(k, bird): (usize, &Packed)| Place {
        // A place on the grid is not exactly where the bird was.
        at: match bird.at == first[k].at {
            true => places[k].at,
            false => table.place(k, bird).at,
        },
        size: bird.stamp.place.size,
        ..places[k]
    };
    packed.iter().enumerate().map(place).collect()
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
    /// The areas that the middles of the birds may not leave, across and down. Empty if they can be everywhere.
    homes: Vec<Area>,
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

/// The first and last column, and the first and last row, of some cells.
type Area = [[i32; 2]; 2];

/// The cells that a bird covers, counted from its middle.
#[derive(PartialEq)]
struct Stamp {
    /// With the size, side and turn of the bird.
    place: Place,
    /// The covered cells: a row, and the first and last column of a piece of it.
    pieces: Vec<(i32, [i32; 2])>,
    /// Around all of them, and the middle.
    area: Area,
    /// Cells of the outline, and some inside, that stand for all when distances are measured.
    probes: Vec<[i32; 2]>,
    /// Where its middle can be.
    room: Area,
}

/// A bird on the table.
#[derive(Clone, PartialEq)]
struct Packed {
    stamp: Rc<Stamp>,
    at: [i32; 2],
}

/// A bird with its size, side and turn on the grid, for finding out which cells are on it.
struct Pose<'a> {
    bird: &'a Bird,
    place: Place,
    frame: Frame,
    /// Side of a cell in pixels.
    cell: f32,
    /// How deep others may come over the edge, in units.
    inset: f32,
    /// A cell counts up to so far from the edge, in units. The bird only touches it then, but thin legs should not be lost.
    touched: f32,
    /// A cell nearer to the inside than the first distance is surely on the bird, and one beyond the second surely not. In
    /// between, it depends on the face.
    sure: [f32; 2],
    /// Over so many cells in a row, the distance from the edge surely changes by less than a unit. In each of the two
    /// directions of the outline's own grid, it changes by no more than one goes.
    same: f32,
    /// All cells outside of this are not on the bird.
    area: Area,
    /// Where its middle can be.
    room: Area,
}

impl Pose<'_> {
    /// Whether a cell is on the bird, and for how many cells to the right this is surely the same, this one included.
    fn is_on(&self, x: i32, y: i32) -> (bool, i32) {
        let at = Point::new(x as f32, y as f32) * self.cell;
        let p = self.frame.to_bird(at);
        let distance = self.bird.outline.distance(p);
        let is_on = distance + self.inset < self.touched
            || distance < self.inset && self.bird.is_near_face(p, self.inset);
        let [inner, outer] = self.sure;
        let from_edge = match distance < inner {
            true => inner - distance,
            false => distance - outer,
        };
        (is_on, 1 + ((from_edge * self.same) as i32).max(0))
    }

    /// Whether a cell that is on the bird, and not at its edge, is one of the [probes](Stamp::probes).
    fn is_probe(x: i32, y: i32) -> bool {
        x % 4 == 0 && y % 4 == 0
    }

    /// Those probes that are not chosen because they are at the edge. They are found much sooner than all.
    fn some_probes(&self) -> Vec<[i32; 2]> {
        let [[left, right], [top, bottom]] = self.area;
        let mut probes = Vec::new();
        for y in (top..=bottom).filter(|y| Self::is_probe(0, *y)) {
            let mut x = left;
            while x <= right {
                // The next one in this row
                x += (-x).rem_euclid(4);
                let (is_on, same) = self.is_on(x, y);
                let next = x + same;
                while x < next.min(right + 1) {
                    probes.extend(is_on.then_some([x, y]));
                    x += 4;
                }
            }
        }
        probes
    }

    fn stamp(&self) -> Stamp {
        let [[left, right], [top, bottom]] = self.area;
        let (wide, high) = ((right - left + 1) as usize, (bottom - top + 1) as usize);
        let mut grid = vec![false; wide * high];
        let mut pieces: Vec<(i32, [i32; 2])> = Vec::new();
        for (y, row) in (top..).zip(grid.chunks_exact_mut(wide)) {
            let mut x = left;
            while x <= right {
                let (is_on, same) = self.is_on(x, y);
                let next = (x + same).min(right + 1);
                if is_on {
                    row[(x - left) as usize..(next - left) as usize].fill(true);
                    match pieces.last_mut() {
                        Some((row, [_, last])) if (*row, *last) == (y, x - 1) => *last = next - 1,
                        _ => pieces.push((y, [x, next - 1])),
                    }
                }
                x = next;
            }
        }
        let mut probes = Vec::new();
        for (y, [first, last]) in &pieces {
            let row = (y - top) as usize;
            for x in *first..=*last {
                let k = row * wide + (x - left) as usize;
                let is_edge = || x == left || x == right || row == 0 || row + 1 == high;
                let is_inside = || x > *first && x < *last && grid[k - wide] && grid[k + wide];
                if Self::is_probe(x, *y) || is_edge() || !is_inside() {
                    probes.push([x, *y]);
                }
            }
        }
        // Something must stand for a bird that is smaller than a cell.
        if probes.is_empty() {
            probes.push([0, 0]);
        }
        let point = |(y, columns): &(i32, [i32; 2])| [*columns, [*y; 2]];
        Stamp {
            place: self.place,
            area: pieces.iter().map(point).fold([[0; 2]; 2], around),
            pieces,
            probes,
            room: self.room,
        }
    }
}

/// A pose that was tried in [`Table::nearest`], with the cells under some of its probes, and under all of them if that wasn't
/// enough for finding out that there is no room. They are counted from that under the middle.
struct Tried<'a> {
    pose: Pose<'a>,
    some: Vec<isize>,
    all: OnceCell<(Stamp, Vec<isize>)>,
}

/// What a bird has seen when it looked for a better place and stayed as it was. It stays again while this is the same.
struct Seen {
    area: Area,
    is_taken: Vec<bool>,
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
            homes: Vec::new(),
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
        let mut seen = Vec::from_iter(birds.iter().map(|_| None::<Seen>));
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
                    bird.stamp = self.stamp(k, place, gap).into();
                    self.mark(&mut taken, bird, true);
                    seen[k] = None;
                }
            }
            for &k in &self.order {
                self.mark(&mut taken, &birds[k], false);
                let is_same = |seen: &Seen| self.window(&taken, seen.area) == seen.is_taken;
                if !seen[k].as_ref().is_some_and(is_same) {
                    let (bird, area) = self.moved(k, &birds[k], most[k], &taken, gap);
                    let is_taken = (bird == birds[k]).then(|| self.window(&taken, area));
                    seen[k] = is_taken.map(|is_taken| Seen { area, is_taken });
                    birds[k] = bird;
                }
                self.mark(&mut taken, &birds[k], true);
            }
        }
        Ok((birds, taken))
    }

    /// A bird after one step: larger or turned the right way if there is room for that, and where the others press least on
    /// it. Also returns which part of the table this depends on.
    fn moved(
        &self,
        k: usize,
        bird: &Packed,
        most: f32,
        taken: &[bool],
        gap: f32,
    ) -> (Packed, Area) {
        let now = bird.stamp.place;
        let grown = (now.size * GROWTH).min(most);
        let here = from_fn(|axis| bird.stamp.area[axis].map(|cell| cell + bird.at[axis]));
        let seen = Cell::new(here);
        let near = |stamp: Rc<Stamp>| {
            if !self.is_at_home(k, &stamp) {
                return None;
            }
            let (spans, area) = self.reach(&stamp, bird.at, gap);
            seen.set(around(seen.get(), area));
            self.fit(stamp, spans, area, taken, gap)
        };
        let sized = |place: Place, size| near(self.stamp(k, Place { size, ..place }, gap).into());
        // If there is no room to grow or to look the right way, it at least moves.
        let better = self.better_aimed(k, bird).and_then(|(aimed, gain)| {
            let smaller = now.size / if gain > WORTH { SHRINKAGE } else { 1.0 };
            let mut sizes = [grown, now.size, smaller].into_iter();
            sizes.find_map(|size| sized(aimed, size))
        });
        let better = better
            .or_else(|| (grown > now.size).then(|| sized(now, grown))?)
            .or_else(|| near(bird.stamp.clone()));
        let is_taken = |[x, y]: &[i32; 2]| {
            let cell = self.index([x + bird.at[0], y + bird.at[1]]);
            cell.is_some_and(|cell| taken[cell])
        };
        let bird = better.unwrap_or_else(|| {
            let mut bird = bird.clone();
            if bird.stamp.probes.iter().any(is_taken) {
                let size = now.size / SHRINKAGE;
                bird.stamp = self.stamp(k, Place { size, ..now }, gap).into();
            }
            bird
        });
        (bird, seen.get())
    }

    /// Places the birds at this common size as if the table were empty. `None` if there is no room for one
    /// of them.
    fn packed(&self, weights: &[f32], common: f32) -> Option<Vec<Packed>> {
        let gap = self.gap(common);
        let reach = (gap + 1.0).ceil() as i32;
        let is_near = |x: i32, y: i32| ((x * x + y * y) as f32) < (gap + 1.0) * (gap + 1.0);
        let wide = |y: i32| (0..=reach).rfind(|&x| is_near(x, y)).map(|x| (y, x));
        let near = Vec::from_iter((-reach..=reach).filter_map(wide));

        // Cells on birds or too near to them.
        let mut taken = self.blocked.clone();
        let mut packed = vec![None; weights.len()];
        for &k in &self.order {
            let bird = self.nearest(k, weights[k] * common, gap, &taken)?;
            for [x, y] in &bird.stamp.probes {
                let [x, y] = [x + bird.at[0], y + bird.at[1]];
                for (dy, wide) in &near {
                    for (_, cells) in self.cells(y + dy, [x - wide, x + wide]) {
                        taken[cells].fill(true);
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
            let stamp = Rc::new(self.stamp(k, self.unturned(k, weight * common), 0.0));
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

    /// Where the cells of a row from the first to the last of these columns are in the grid, and the column in which each part
    /// starts. Those outside of the canvas are nowhere, unless it continues at the opposite edge.
    fn cells(
        &self,
        mut y: i32,
        [mut x, mut last]: [i32; 2],
    ) -> impl Iterator<Item = (i32, Range<usize>)> {
        let (columns, rows) = (self.columns, self.rows);
        if matches!(self.room, Room::Endless) {
            y = y.rem_euclid(rows);
        } else {
            (x, last) = (x.max(0), last.min(columns - 1));
        }
        if !(0..rows).contains(&y) {
            last = x - 1;
        }
        std::iter::from_fn(move || {
            (x <= last).then(|| {
                let (start, first) = (x, x.rem_euclid(columns));
                let count = (last - x + 1).min(columns - first);
                x += count;
                let cell = (y * columns + first) as usize;
                (start, cell..cell + count as usize)
            })
        })
    }

    /// Which cells of an area are taken, row by row.
    fn window(&self, taken: &[bool], [[left, right], [top, bottom]]: Area) -> Vec<bool> {
        let columns = (right - left + 1) as usize;
        let mut window = vec![false; columns * (bottom - top + 1) as usize];
        for (y, row) in (top..).zip(window.chunks_exact_mut(columns)) {
            for (x, cells) in self.cells(y, [left, right]) {
                let first = (x - left) as usize;
                row[first..first + cells.len()].copy_from_slice(&taken[cells]);
            }
        }
        window
    }

    fn mark(&self, taken: &mut [bool], bird: &Packed, value: bool) {
        for (y, columns) in &bird.stamp.pieces {
            let columns = columns.map(|x| x + bird.at[0]);
            for (_, cells) in self.cells(y + bird.at[1], columns) {
                if value {
                    taken[cells].fill(true);
                } else {
                    taken[cells.clone()].copy_from_slice(&self.blocked[cells]);
                }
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
        let mut poses: Vec<(Place, OnceCell<Tried>)> = Vec::new();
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
        // The table, and around it as much as a bird can reach over its edges.
        let points = bird.outline.extremes.iter().map(|p| p.length());
        let far = (points.fold(0.0, f32::max) * size / self.cell) as i32 + 4;
        let around = [[-far, self.columns + far], [-far, self.rows + far]];
        let taken = self.window(taken, around);
        let columns = (self.columns + 2 * far + 1) as isize;
        let cell = |[x, y]: [i32; 2]| y as isize * columns + x as isize;
        let corner = cell([far, far]);
        // Not in their order, so that a cell that is taken is found soon.
        let cells = |probes: &[[i32; 2]]| {
            let parts = (0..16).map(|k| 7 * k % 16);
            let probes = parts.flat_map(|first| probes.iter().skip(first).step_by(16));
            Vec::from_iter(probes.map(|probe| cell(*probe)))
        };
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
            let (place, tried) = &poses[which];
            let Tried { pose, some, all } = tried.get_or_init(|| {
                let pose = self.pose(k, *place, gap);
                let some = cells(&pose.some_probes());
                let all = OnceCell::new();
                Tried { pose, some, all }
            });
            let at = if is_pinned {
                from_fn(|axis| spot.at[axis].clamp(pose.room[axis][0], pose.room[axis][1]))
            } else {
                spot.at
            };
            let has_room = (0..2).all(|axis| {
                let [first, last] = pose.room[axis];
                (first..=last).contains(&at[axis])
            });
            let middle = corner + cell(at);
            let are_free = |probes: &[isize]| {
                let mut probes = probes.iter();
                !probes.any(|probe| taken[(middle + probe) as usize])
            };
            let all = || {
                let all = all.get_or_init(|| {
                    let stamp = pose.stamp();
                    let probes = cells(&stamp.probes);
                    (stamp, probes)
                });
                &all.1
            };
            if has_room && are_free(some) && are_free(all()) {
                best = Some((cost, which, at));
            }
        }
        let (_, which, at) = best?;
        let (stamp, _) = poses.swap_remove(which).1.into_inner()?.all.into_inner()?;
        let stamp = stamp.into();
        Some(Packed { stamp, at })
    }

    /// The pose in which a bird looks where it should from where it is, and how many degrees better that
    /// is. `None` if it hardly differs.
    fn better_aimed(&self, k: usize, packed: &Packed) -> Option<(Place, f32)> {
        let now = packed.stamp.place;
        // Birds that stay about where they are also keep their pose.
        if self.task.sides[k].is_some() || !self.homes.is_empty() {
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

    /// A bird like this on the grid. It gets smaller if it is larger than the canvas.
    fn pose(&self, k: usize, mut place: Place, gap: f32) -> Pose<'a> {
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
        let side = |low: f32, high: f32| [low.floor() as i32 - 1, high.ceil() as i32 + 1];
        let inset = (-self.task.style.spacing / 2.0).max(0.0);
        let touched = 0.5 * self.cell / place.size;
        let Point { x: cos, y: sin } = Point::toward(place.turn);
        Pose {
            bird,
            place,
            frame: place.frame(),
            cell: self.cell,
            inset,
            touched,
            sure: [touched - inset, inset.max(touched - inset)],
            same: 0.95 * place.size / (self.cell * (cos.abs() + sin.abs())),
            area: [
                side(bounds.left, bounds.right),
                side(bounds.top, bounds.bottom),
            ],
            room: self.room(k, bounds, margin / self.cell),
        }
    }

    fn stamp(&self, k: usize, place: Place, gap: f32) -> Stamp {
        self.pose(k, place, gap).stamp()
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
        let mut room = [
            along(bounds.left, bounds.right, size.x, [left, right]),
            along(bounds.top, bounds.bottom, size.y, [top, bottom]),
        ];
        if let Some(home) = self.homes.get(k) {
            for ([first, last], home) in room.iter_mut().zip(home) {
                [*first, *last] = home.map(|at| at.clamp(*first, *last));
            }
        }
        room
    }

    /// Whether a bird of this size has room on the canvas without leaving the area in which it has to stay.
    fn is_at_home(&self, k: usize, stamp: &Stamp) -> bool {
        self.homes.get(k).is_none_or(|home| {
            let mut axes = stamp.room.iter().zip(home);
            axes.all(|([at, _], [first, last])| (first..=last).contains(&at))
        })
    }

    /// The places near `at` to which a bird can move, and the area that has to be known for choosing one.
    fn reach(&self, stamp: &Stamp, at: [i32; 2], gap: f32) -> (Area, Area) {
        let spans: Area = from_fn(|axis| {
            let [first, last] = stamp.room[axis];
            let at = at[axis].clamp(first, last);
            [(at - STEP).max(first), (at + STEP).min(last)]
        });
        let reach = (gap * 3.0).ceil() as i32 + 1;
        let area = from_fn(|axis| {
            let ([first, last], [low, high]) = (spans[axis], stamp.area[axis]);
            [first + low - reach, last + high + reach]
        });
        (spans, area)
    }

    /// Finds the place where the other birds press least on this one. `None` if they are too near there.
    fn fit(
        &self,
        stamp: Rc<Stamp>,
        spans: Area,
        area: Area,
        taken: &[bool],
        gap: f32,
    ) -> Option<Packed> {
        let [[left, right], [top, bottom]] = spans;
        let window = self.window(taken, area).into_iter();
        let columns = (area[0][1] - area[0][0] + 1) as usize;
        let mut squares = squares_in_columns(window, columns);
        // From here on, only the cells matter on which the bird can be, and in their rows, what is beside them.
        let from = |axis: usize| (spans[axis][0] + stamp.area[axis][0] - area[axis][0]) as usize;
        let count = |axis: usize| {
            let ([first, last], [low, high]) = (spans[axis], stamp.area[axis]);
            (last - first + high - low + 1) as usize
        };
        let ([beside, above], [wide, high]) = ([from(0), from(1)], [count(0), count(1)]);
        squares.truncate((above + high) * columns);
        squares.drain(..above * columns);
        let mut nearest = Nearest::new(&squares, columns, beside..beside + wide);

        // Where the cells of the bird are if its middle is in the first column and at the top.
        let cell = |[x, y]: &[i32; 2]| {
            let (x, y) = (x - stamp.area[0][0], y - stamp.area[1][0]);
            y as usize * wide + x as usize
        };
        let probes = Vec::from_iter(stamp.probes.iter().map(cell));
        // From the edge of one cell to that of the other.
        let free = |square: f32| from_square(square) - 0.5;
        // Often there is no room anywhere, which is found out sooner than where there is most.
        nearest.widen(gap as usize + 2);
        let is_free = Vec::from_iter(nearest.squares.iter().map(|square| free(*square) >= gap));
        let (across, down) = ((right - left) as usize, (bottom - top) as usize);
        let mut places = (0..=down).flat_map(|y| (0..=across).map(move |x| y * wide + x));
        if !places.any(|place| probes.iter().all(|probe| is_free[place + probe])) {
            return None;
        }

        nearest.widen(columns);
        let pressed = gap.max(2.0);
        let press = |square: &f32| {
            let free = free(*square);
            let near = pressed / (free.max(0.0) + pressed / 2.0);
            near * near + if free < 0.0 { 20.0 } else { 0.0 }
        };
        let after = [0.0; AT_ONCE];
        let press = Vec::from_iter(nearest.squares.iter().map(press).chain(after));
        let pull = match self.room {
            Room::Around(_) => PULL,
            Room::Within(_) | Room::Endless => 0.0,
        };
        let mut best = (f32::INFINITY, [left, top]);
        for y in top..=bottom {
            let row = (y - top) as usize * wide;
            let mut sums = [0.0; AT_ONCE];
            for probe in &probes {
                let press = &press[row + probe..][..AT_ONCE];
                sums.iter_mut()
                    .zip(press)
                    .for_each(|(sum, press)| *sum += press);
            }
            for (x, sum) in (left..=right).zip(sums) {
                let cost = sum / probes.len() as f32 + pull * self.distance([x, y]);
                if cost < best.0 {
                    best = (cost, [x, y]);
                }
            }
        }
        let (_, at) = best;
        let place = (at[1] - top) as usize * wide + (at[0] - left) as usize;
        let has_room = probes.iter().all(|probe| is_free[place + probe]);
        has_room.then_some(Packed { stamp, at })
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

/// The smallest area with both of these.
fn around(a: Area, b: Area) -> Area {
    from_fn(|axis| [a[axis][0].min(b[axis][0]), a[axis][1].max(b[axis][1])])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{made_up, Layout, Style};

    #[test]
    fn a_stamp_has_exactly_the_cells_on_the_bird() {
        let birds = made_up::birds(8);
        for spacing in [0.05, -0.4] {
            let task = Task {
                birds: birds.iter().collect(),
                weights: vec![1.0; birds.len()],
                sizes: vec![1.0; birds.len()],
                largest: vec![f32::INFINITY; birds.len()],
                usual: 100.0,
                sides: vec![None; birds.len()],
                canvas: Point::new(900.0, 600.0),
                style: Style {
                    spacing,
                    ..Style::of(Layout::Packed)
                },
                progress: &|_| Ok(()),
            };
            let table = Table::new(&task, Room::Endless, &|_| Look::AsPhotographed);
            for k in 0..birds.len() {
                // The last one is larger than the canvas.
                for (size, turn) in [(20.0, 0.0), (110.0, 30.0), (170.0, -100.0), (2000.0, 45.0)] {
                    let place = Place {
                        turn,
                        is_mirrored: k % 2 == 1,
                        ..Place::new(k, Point::default(), size)
                    };
                    let pose = table.pose(k, place, 2.0);
                    let [[left, right], [top, bottom]] = pose.area;
                    let cells = (top..=bottom).flat_map(|y| (left..=right).map(move |x| [x, y]));
                    let wanted = Vec::from_iter(cells.filter(|[x, y]| pose.is_on(*x, *y).0));
                    let stamp = pose.stamp();
                    let pieces = stamp.pieces.iter();
                    let cells = pieces.flat_map(|(y, [a, b])| (*a..=*b).map(move |x| [x, *y]));
                    assert_eq!(Vec::from_iter(cells), wanted);
                    let is_probe = |probe: &[i32; 2]| stamp.probes.contains(probe);
                    assert!(pose.some_probes().iter().all(is_probe));
                }
            }
        }
    }
}
