//! Birds that interlock: one to four birds, repeated as densely as possible while they keep some distance from each
//! other.
//!
//! The search first tries every way in which coarse outlines touch each other, and then moves the best of
//! them in small random steps at finer sizes. Lengths are in units of the birds, which are all of the same
//! size to the eye.

use anyhow::{ensure, Result};
use image::{Rgba, RgbaImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::{best, canvas, Layer};
use crate::bird::{Bird, Outline};
use crate::distance::distances;
use crate::draw::{Finish, Sticker};
use crate::geometry::{wrap, Dice, Point, Rect};
use crate::ground::{lab, suiting};
use crate::place::Place;

/// The most birds in a repeat, and how many there are unless a person chooses.
pub const MOST: usize = 4;
pub const BIRDS: usize = 3;
/// The part of a bird that others may cover, because outlines are only known to a pixel.
const ALLOWED: f32 = 0.002;
/// The sizes at which outlines are compared, in pixels per unit: for one or two birds and for more, and then
/// for polishing, with the number of moves.
const COARSE: [f32; 2] = [10.0, 8.0];
const FINE: [(f32, usize); 2] = [(30.0, 3000), (60.0, 3000)];
/// How much it counts that different birds alternate. Without it, the densest arrangement often has a row for each
/// bird, which looks like stripes. With twice as much, there are holes.
const MIXED: f32 = 0.15;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Fit {
    /// Positions of the birds that are repeated, one to four.
    pub birds: Vec<usize>,
    /// By how many degrees a bird may be turned, up to 180.
    pub turn: f32,
    pub may_mirror: bool,
    /// The distance between the birds, as a fraction of their size. If it is negative, birds overlap by as much, and
    /// thinner parts such as legs disappear behind neighbors.
    pub space: f32,
}

/// Birds that stay nearly upright. `of` adds the birds.
impl Default for Fit {
    fn default() -> Self {
        Self {
            birds: Vec::new(),
            turn: 12.0,
            may_mirror: true,
            space: 0.12,
        }
    }
}

/// How the birds are shown. It can change without a new search.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Look {
    /// About how many birds the picture has.
    pub count: usize,
    /// Whether the background around each bird gets a tone of its own. If there are two birds in a repeat,
    /// one is on a light tone and the other on a dark one.
    pub has_tones: bool,
}

impl Default for Look {
    fn default() -> Self {
        Self {
            count: 24,
            has_tones: false,
        }
    }
}

/// Birds that cover the plane if they are repeated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Repeat {
    /// The two steps from a bird to its copies.
    pub steps: [Point; 2],
    /// With one pixel per unit. The first is at the origin.
    pub places: Vec<Place>,
    /// The fraction of the plane that the birds and the space around them cover, and up to a fifth more if different
    /// birds alternate.
    pub merit: f32,
}

impl Fit {
    /// The best birds: up to three, or up to this many.
    pub fn of(birds: &[Bird], count: Option<usize>) -> Self {
        Self {
            birds: best(birds, count.unwrap_or(BIRDS).clamp(1, MOST)),
            ..Self::default()
        }
    }

    /// One bird that looks up and down, with nothing overlapping, as in the prints of M. C. Escher.
    pub fn alternating(bird: usize) -> (Self, Look) {
        let fit = Self {
            birds: vec![bird],
            turn: 180.0,
            may_mirror: true,
            space: 0.15,
        };
        let look = Look {
            has_tones: true,
            ..Look::default()
        };
        (fit, look)
    }

    /// Searches for a dense arrangement in which different birds alternate. Each better one is given to `tell` together
    /// with the fraction of the work that is done, and `tell` is also called from time to time in between. The search
    /// stops with the best one so far if it returns `false`.
    pub fn search(
        &self,
        birds: &[Bird],
        seed: u64,
        tell: &mut dyn FnMut(f32, &Repeat) -> bool,
    ) -> Result<Repeat> {
        let mut search = self.start(birds, seed)?;
        loop {
            let goes_on = search.step();
            let best = search.best();
            if !tell(search.done(), &best) || !goes_on {
                return Ok(best);
            }
        }
    }

    /// Begins a search of which the caller does one step after the other.
    pub fn start(&self, birds: &[Bird], seed: u64) -> Result<Search> {
        ensure!(
            (1..=MOST).contains(&self.birds.len()),
            "a pattern of interlocking birds has 1 to {MOST} different birds, not {}",
            self.birds.len()
        );
        for bird in &self.birds {
            ensure!(*bird < birds.len(), "there is no bird number {bird}");
        }
        let bodies = self.birds.iter();
        let bodies = Vec::from_iter(bodies.map(|bird| Body::new(&birds[*bird], self.space)));
        let mut dice = Dice::new(seed);
        let motifs = self.motifs(&mut dice);
        let mut search = Search {
            fit: self.clone(),
            best: self.side_by_side(&bodies),
            bodies,
            motifs,
            dice,
            pool: Vec::new(),
            shown: 0.0,
            round: 0,
            jobs: Vec::new(),
            tried: Vec::new(),
        };
        search.begin_round();
        Ok(search)
    }

    /// The groups of turned and mirrored birds to try.
    fn motifs(&self, dice: &mut Dice) -> Vec<Vec<Place>> {
        let limit = self.turn.clamp(0.0, 180.0);
        let place = |bird: usize, turn: f32, is_mirrored: bool| Place {
            turn: wrap(turn),
            is_mirrored,
            ..Place::new(bird, Point::default(), 1.0)
        };
        let count = self.birds.len();
        if count == 1 {
            // The bird alone, and together with a copy.
            let (step, limit, is_free) = match limit {
                limit if limit >= 90.0 => (15.0, 180.0, true),
                limit => (10.0, 2.0 * limit, false),
            };
            let steps = (limit / step) as i32;
            let mut motifs = vec![vec![place(0, 0.0, false)]];
            for step in (-steps..=steps).map(|k| k as f32 * step) {
                for is_mirrored in [false, true] {
                    let is_same = !is_mirrored && step == 0.0 || step <= -180.0;
                    if is_same || is_mirrored && !self.may_mirror {
                        continue;
                    }
                    let [one, other] = if is_free {
                        [0.0, step]
                    } else {
                        [-step / 2.0, step / 2.0]
                    };
                    motifs.push(vec![place(0, one, false), place(0, other, is_mirrored)]);
                }
            }
            return motifs;
        }
        let motif = |k: usize| {
            let turned = (0..count).map(|bird| {
                let is_mirrored = self.may_mirror && dice.roll() < 0.5;
                let turn = if k == 0 {
                    0.0
                } else {
                    dice.between(-limit, limit)
                };
                place(bird, turn, is_mirrored)
            });
            Vec::from_iter(turned)
        };
        (0..[44, 12, 7][count - 2]).map(motif).collect()
    }

    /// All birds in a row, far enough from each other. This always fits.
    fn side_by_side(&self, bodies: &[Body]) -> Repeat {
        let far = bodies.iter().map(|body| body.reach).fold(0.1, f32::max) * 2.0;
        let count = self.birds.len();
        let place = |k: usize| Place::new(k, Point::new(far * k as f32, 0.0), 1.0);
        Repeat {
            steps: [Point::new(far * count as f32, 0.0), Point::new(0.0, far)],
            places: (0..count).map(place).collect(),
            merit: 0.0,
        }
    }
}

/// A search for a dense arrangement, which can rest after each step.
///
/// It has rounds of jobs that don't depend on each other. A step does as many of them as there are threads, which does not
/// change the result.
pub struct Search {
    fit: Fit,
    bodies: Vec<Body>,
    /// The groups of birds to try in the first rounds.
    motifs: Vec<Vec<Place>>,
    dice: Dice,
    /// The best of them, in order.
    pool: Vec<Rough>,
    /// The merit of the last one that was polished at once.
    shown: f32,
    best: Repeat,
    round: usize,
    /// What is left to do in this round, and what it has found so far.
    jobs: Vec<Job>,
    tried: Vec<Tried>,
}

enum Job {
    /// Finds the best arrangements of the motif with this number.
    Try(usize),
    /// Improves one of the pool.
    Polish(usize, Dice),
    /// Changes the turns of the best one by about so many degrees.
    Nudge(f32, Dice),
}

enum Tried {
    Rough(Option<Box<Rough>>),
    Repeat(Repeat),
}

impl Search {
    /// Motifs that are compared at the same time. This must not depend on the number of threads.
    const AT_ONCE: usize = 8;
    const POOL: usize = 4;
    const NUDGES: usize = 3;
    /// The fraction of the work that the motifs are, and the same with polishing.
    const DONE: [f32; 2] = [0.6, 0.9];

    /// Does a part of the work. Returns whether something is left.
    pub fn step(&mut self) -> bool {
        if !self.jobs.is_empty() {
            let count = self.jobs.len().min(rayon::current_num_threads());
            let jobs = Vec::from_iter(self.jobs.drain(..count));
            let tried = jobs.into_par_iter().map(|job| self.work(job));
            let tried = Vec::from_par_iter(tried);
            self.tried.extend(tried);
            if self.jobs.is_empty() {
                self.end_round();
                self.round += 1;
                self.begin_round();
            }
        }
        !self.jobs.is_empty()
    }

    /// The fraction of the work that is done.
    pub fn done(&self) -> f32 {
        if self.jobs.is_empty() {
            return 1.0;
        }
        let part = self.tried.len() as f32 / (self.jobs.len() + self.tried.len()) as f32;
        let [first, second] = Self::DONE;
        match self.round.checked_sub(self.tries()) {
            None => first * (self.round as f32 + part) / self.tries() as f32,
            Some(0) => first + (second - first) * part,
            Some(nudge) => {
                second + (1.0 - second) * ((nudge - 1) as f32 + part) / Self::NUDGES as f32
            }
        }
    }

    /// The best arrangement so far, with positions in the list of all birds instead of in that of the pattern.
    pub fn best(&self) -> Repeat {
        let mut repeat = self.best.clone();
        for place in &mut repeat.places {
            place.bird = self.fit.birds[place.bird];
        }
        repeat
    }

    /// The number of rounds in which motifs are tried.
    fn tries(&self) -> usize {
        self.motifs.len().div_ceil(Self::AT_ONCE)
    }

    fn begin_round(&mut self) {
        let first = self.round * Self::AT_ONCE;
        let can_turn = self.best.places.len() > 1 && self.fit.turn > 0.0;
        self.jobs = match self.round.checked_sub(self.tries()) {
            None => {
                let last = (first + Self::AT_ONCE).min(self.motifs.len());
                (first..last).map(Job::Try).collect()
            }
            Some(0) if self.pool.is_empty() => {
                self.round += 1;
                return self.begin_round();
            }
            Some(0) => {
                let pool = 0..self.pool.len();
                pool.map(|k| Job::Polish(k, self.dice.fork())).collect()
            }
            Some(nudge) if nudge <= Self::NUDGES && can_turn => {
                let wide = 5.0 / (1.0 + (nudge - 1) as f32 / 2.0);
                let nudge = |_| Job::Nudge(wide, self.dice.fork());
                (0..Self::POOL).map(nudge).collect()
            }
            Some(_) => {
                // Whoever keeps the search only needs the best one.
                self.pool = Vec::new();
                Vec::new()
            }
        };
    }

    fn work(&self, job: Job) -> Tried {
        let bodies = &self.bodies;
        match job {
            Job::Try(motif) => {
                let coarse = COARSE[usize::from(bodies.len() > 2)];
                Tried::Rough(Rough::new(bodies, &self.motifs[motif], coarse).map(Box::new))
            }
            Job::Polish(rough, dice) => Tried::Repeat(self.pool[rough].polished(bodies, dice)),
            Job::Nudge(wide, mut dice) => {
                let (mut nudged, limit) = (self.best.clone(), self.fit.turn);
                for place in &mut nudged.places {
                    place.turn = wrap(place.turn + wide * dice.bell());
                    if limit < 180.0 {
                        place.turn = place.turn.clamp(-limit, limit);
                    }
                }
                let shapes = shapes(bodies, &nudged.places, FINE[0].0);
                let tables = Tables::new(&shapes, FINE[0].0, None);
                Tried::Repeat(polish(&tables, &nudged, 3500, 2.5, &mut dice))
            }
        }
    }

    fn end_round(&mut self) {
        let is_nudged = self.round > self.tries();
        for tried in std::mem::take(&mut self.tried) {
            match tried {
                Tried::Rough(rough) => self.pool.extend(rough.map(|rough| *rough)),
                Tried::Repeat(repeat) => {
                    let least = self.best.merit + if is_nudged { 0.002 } else { 0.0 };
                    if repeat.merit > least {
                        self.best = repeat;
                    }
                }
            }
        }
        if self.round >= self.tries() {
            return;
        }
        self.pool.sort_by(|a, b| b.merit.total_cmp(&a.merit));
        self.pool.truncate(Self::POOL);
        // The first of each clearly better kind is polished at once, so that there is something to see.
        let first = self.pool.first();
        if let Some(first) = first.filter(|first| first.merit > self.shown + 0.03) {
            self.shown = first.merit;
            let polished = first.polished(&self.bodies, self.dice.fork());
            if polished.merit > self.best.merit {
                self.best = polished;
            }
        }
    }
}

/// The area of the cell of a repeat, which counts less if different birds alternate: copies of a bird are far from each
/// other then.
fn cost([a, b]: [Point; 2], count: usize) -> f32 {
    let cell = (a.x * b.y - a.y * b.x).abs();
    if count < 2 {
        return cell;
    }
    cell - MIXED * nearest([a, b])
}

/// The square of the distance from a bird to the nearest copy, by Gauss's reduction of the steps.
fn nearest([mut a, mut b]: [Point; 2]) -> f32 {
    // Steps in use need a few rounds. Without a limit, steps of the same length could change places forever, because
    // of rounding errors.
    for _ in 0..10 {
        if a.dot(a) > b.dot(b) {
            std::mem::swap(&mut a, &mut b);
        }
        b = b - a * (a.dot(b) / a.dot(a)).round_ties_even();
    }
    a.dot(a).min(b.dot(b))
}

/// What must not overlap of a bird.
struct Body {
    outline: Outline,
    reach: f32,
}

impl Body {
    fn new(bird: &Bird, space: f32) -> Self {
        let mut outline = bird.outline.clone();
        // Something has to be left of thin birds, or others would cover them.
        let around = (space / 2.0).max(-outline.depth() / 3.0);
        outline.grow(around);
        let reach = bird.outline.extremes.iter().map(|point| point.length());
        Self {
            reach: reach.fold(0.1, f32::max) + around,
            outline,
        }
    }
}

/// A turned bird on a grid, as spans of cells on each row, around its middle.
struct Shape {
    rows: Vec<Vec<[i32; 2]>>,
    half: i32,
    area: i32,
}

/// The shapes of some birds, with this many cells per unit.
fn shapes(bodies: &[Body], places: &[Place], fine: f32) -> Vec<Shape> {
    let shape = |place: &Place| {
        let body = &bodies[place.bird];
        let place = Place {
            at: Point::default(),
            ..*place
        };
        let frame = place.frame();
        let half = (body.reach * fine).ceil() as i32 + 1;
        let row = |y: i32| {
            let is_in = |x: i32| {
                let at = Point::new(x as f32, y as f32) / fine;
                x <= half && body.outline.distance(frame.to_bird(at)) < 0.0
            };
            let mut spans = Vec::new();
            let mut start = None;
            for x in -half..=half + 1 {
                match (is_in(x), start) {
                    (true, None) => start = Some(x),
                    (false, Some(first)) => {
                        spans.push([first, x]);
                        start = None;
                    }
                    _ => {}
                }
            }
            spans
        };
        let rows = Vec::from_iter((-half..=half).map(row));
        let area = rows.iter().flatten().map(|[start, end]| end - start).sum();
        Shape { rows, half, area }
    };
    places.par_iter().map(shape).collect()
}

/// Tells for shifts of up to `half` cells whether something is in the way.
struct Table {
    half: i32,
    hits: Vec<bool>,
}

impl Table {
    fn new(half: i32) -> Self {
        let side = (2 * half + 1) as usize;
        Self {
            half,
            hits: vec![false; side * side],
        }
    }

    fn side(&self) -> usize {
        (2 * self.half + 1) as usize
    }

    fn is_hit(&self, x: i32, y: i32) -> bool {
        let half = self.half;
        let is_near = x.abs() <= half && y.abs() <= half;
        is_near && self.hits[(y + half) as usize * self.side() + (x + half) as usize]
    }

    /// Whether the second shape overlaps the first after each shift. `before` is the table for a coarser size,
    /// and how many of these cells one of its cells has.
    fn between(one: &Shape, other: &Shape, half: i32, before: Option<(&Self, f32)>) -> Self {
        let most = (ALLOWED * one.area.min(other.area) as f32) as i32;
        let known = before.map(|(before, zoom)| (before.sure(), before, zoom));
        let mut table = Self::new(half);
        let side = table.side();
        let on_row = |(y, row): (usize, &mut [bool])| {
            let dy = y as i32 - half;
            for (x, is_hit) in row.iter_mut().enumerate() {
                let dx = x as i32 - half;
                if let Some((sure, before, zoom)) = &known {
                    let [x, y] = [dx, dy].map(|by| (by as f32 / zoom).round() as i32);
                    if x.abs() > before.half || y.abs() > before.half {
                        continue;
                    }
                    let at =
                        (y + before.half) as usize * before.side() + (x + before.half) as usize;
                    if let Some(known) = sure[at] {
                        *is_hit = known;
                        continue;
                    }
                }
                *is_hit = overlap(one, other, [dx, dy], most) > most;
            }
        };
        table.hits.par_chunks_mut(side).enumerate().for_each(on_row);
        table
    }

    /// Where all neighbors agree, a finer table will say the same.
    fn sure(&self) -> Vec<Option<bool>> {
        let side = self.side() as i32;
        let is_sure = |k: usize| {
            let (x, y) = (k as i32 % side - self.half, k as i32 / side - self.half);
            let is_hit = self.hits[k];
            let mut near = (-2..=2).flat_map(|dy| (-2..=2).map(move |dx| (x + dx, y + dy)));
            near.all(|(x, y)| self.is_hit(x, y) == is_hit)
                .then_some(is_hit)
        };
        (0..self.hits.len()).into_par_iter().map(is_sure).collect()
    }

    /// The free shifts right next to a hit, where birds touch each other.
    fn border(&self) -> Vec<[i32; 2]> {
        let side = self.side();
        let mut border = Vec::new();
        for y in 1..side - 1 {
            for x in 1..side - 1 {
                let k = y * side + x;
                let near = [k - 1, k + 1, k - side, k + side];
                if !self.hits[k] && near.iter().any(|k| self.hits[*k]) {
                    border.push([x as i32 - self.half, y as i32 - self.half]);
                }
            }
        }
        border
    }

    /// The pairs of steps with the lowest cost for so many birds, among all pairs of steps to a touching copy. Only
    /// those below `limit` count. The result has the cost and the steps, one for each first step, or only the best of
    /// all.
    fn lattices(
        &self,
        least: i32,
        limit: f32,
        count: usize,
        has_all: bool,
    ) -> Vec<(f32, [[i32; 2]; 2])> {
        let border = self.border();
        let mut found = Vec::new();
        let mut best = limit;
        for [ax, ay] in border.iter().copied() {
            let is_other_half = ay < 0 || ay == 0 && ax < 0;
            if is_other_half || self.is_hit(2 * ax, 2 * ay) || self.is_hit(3 * ax, 3 * ay) {
                continue;
            }
            let (mut smallest, mut steps) = (if has_all { limit } else { best }, None);
            let to_point = |x: i32, y: i32| Point::new(x as f32, y as f32);
            for [bx, by] in border.iter().copied() {
                let cell = ax * by - ay * bx;
                // The square of the distance to the nearest copy is at most 1.155 times the cell.
                if cell < least || cell as f32 * (1.0 - 1.16 * MIXED) >= smallest {
                    continue;
                }
                let cost = cost([to_point(ax, ay), to_point(bx, by)], count);
                if cost >= smallest {
                    continue;
                }
                let mut near = (1..=3).flat_map(|j| (-4..=4).map(move |i| (i, j)));
                if near.all(|(i, j)| !self.is_hit(j * bx + i * ax, j * by + i * ay)) {
                    smallest = cost;
                    steps = Some([[ax, ay], [bx, by]]);
                }
            }
            if let Some(steps) = steps {
                found.push((smallest, steps));
                best = best.min(smallest);
            }
        }
        found.sort_by(|a, b| a.0.total_cmp(&b.0));
        found
    }
}

/// How many cells two shapes share, or any number above `most` if it is more.
fn overlap(one: &Shape, other: &Shape, [dx, dy]: [i32; 2], most: i32) -> i32 {
    let mut sum = 0;
    let (first, last) = (one.half.min(other.half - dy), one.half.min(other.half + dy));
    for y in -first..=last {
        let row = &one.rows[(y + one.half) as usize];
        let below = &other.rows[(y - dy + other.half) as usize];
        for [start, end] in row {
            for [from, to] in below {
                sum += (*end.min(&(to + dx)) - *start.max(&(from + dx))).max(0);
            }
        }
        if sum > most {
            break;
        }
    }
    sum
}

/// For each pair of some birds, which shifts of the second do not work.
struct Tables {
    fine: f32,
    /// The area of all birds, in cells.
    area: f32,
    count: usize,
    /// Row by row for each first bird. Only pairs in which the second is not before the first are filled.
    pairs: Vec<Table>,
}

impl Tables {
    fn new(shapes: &[Shape], fine: f32, before: Option<&Self>) -> Self {
        let count = shapes.len();
        let half = 2 * shapes.iter().map(|shape| shape.half).max().unwrap_or(0) + 1;
        let table = |k: usize| {
            let (one, other) = (k / count, k % count);
            if other < one {
                return Table::new(0);
            }
            let before = before.map(|before| (&before.pairs[k], fine / before.fine));
            Table::between(&shapes[one], &shapes[other], half, before)
        };
        Self {
            fine,
            area: shapes.iter().map(|shape| shape.area as f32).sum(),
            count,
            pairs: (0..count * count).map(table).collect(),
        }
    }

    /// Whether bird `other`, shifted by this against bird `one`, overlaps it.
    fn is_hit(&self, one: usize, other: usize, [x, y]: [i32; 2]) -> bool {
        if other < one {
            self.pairs[other * self.count + one].is_hit(-x, -y)
        } else {
            self.pairs[one * self.count + other].is_hit(x, y)
        }
    }

    /// Which shifts of a table do not work if birds are at some places, and `shift` tells between which birds
    /// and at which shift to look.
    fn merged(&self, pairs: &[(usize, usize, [i32; 2])]) -> Table {
        let mut merged = Table::new(2 * self.pairs[0].half + 1);
        let (half, side) = (merged.half, merged.side());
        for (one, other, [x, y]) in pairs {
            let is_swapped = other < one;
            let (first, second) = if is_swapped {
                (other, one)
            } else {
                (one, other)
            };
            let table = &self.pairs[first * self.count + second];
            let wide = table.side();
            for (row, hits) in table.hits.chunks_exact(wide).enumerate() {
                let dy = row as i32 - table.half;
                let to = if is_swapped { -dy } else { dy } + y + half;
                if to < 0 || to >= side as i32 {
                    continue;
                }
                let line = &mut merged.hits[to as usize * side..][..side];
                let start = x + half - table.half;
                let mut put = |k: usize, is_hit: bool| {
                    let at = start + k as i32;
                    if is_hit && (0..side as i32).contains(&at) {
                        line[at as usize] = true;
                    }
                };
                if is_swapped {
                    hits.iter()
                        .rev()
                        .enumerate()
                        .for_each(|(k, is_hit)| put(k, *is_hit));
                } else {
                    hits.iter()
                        .enumerate()
                        .for_each(|(k, is_hit)| put(k, *is_hit));
                }
            }
        }
        merged
    }

    /// Whether copies of birds overlap. The first two points are the steps, and then come the birds, all in
    /// cells.
    fn fits(&self, points: &[Point]) -> bool {
        let (steps, birds) = points.split_at(2);
        for one in 0..self.count {
            for other in one..self.count {
                let from = birds[other] - birds[one];
                for i in -3..=3 {
                    for j in -3..=3 {
                        if one == other && (i < 0 || i == 0 && j <= 0) {
                            continue;
                        }
                        let by = from + steps[0] * i as f32 + steps[1] * j as f32;
                        if self.is_hit(one, other, [by.x.round() as i32, by.y.round() as i32]) {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }
}

/// The best arrangements of one motif at the coarse size.
struct Rough {
    tables: Tables,
    /// All places are at the origin.
    motif: Vec<Place>,
    /// Steps and places in cells, the best first.
    found: Vec<(f32, Vec<[i32; 2]>)>,
    merit: f32,
}

impl Rough {
    fn new(bodies: &[Body], motif: &[Place], fine: f32) -> Option<Self> {
        /// How many arrangements of the first birds are kept while the next is added.
        const KEPT: usize = 24;
        const TRIED: usize = 3;
        let shapes = shapes(bodies, motif, fine);
        let tables = Tables::new(&shapes, fine, None);
        let origin = [0, 0];
        let mut found: Vec<(f32, Vec<[i32; 2]>)> = Vec::new();
        if motif.len() == 1 {
            let lattices = tables.pairs[0].lattices(shapes[0].area, f32::INFINITY, 1, true);
            let lattices = lattices.into_iter().take(10);
            found.extend(lattices.map(|(cost, [a, b])| (cost, vec![a, b, origin])));
        }
        for next in 1..motif.len() {
            let least = shapes[..=next].iter().map(|shape| shape.area).sum();
            let before = std::mem::take(&mut found);
            let before = before
                .into_iter()
                .take(TRIED)
                .map(|(_, points)| points[2..].to_vec());
            let before = if next == 1 {
                vec![vec![origin]]
            } else {
                before.collect()
            };
            let mut limit = f32::INFINITY;
            for places in before {
                let pairs = places.iter().enumerate().map(|(one, at)| (one, next, *at));
                let touching = tables.merged(&Vec::from_iter(pairs)).border();
                // With more birds there are too many places to try all.
                for at in touching.into_iter().step_by(next) {
                    let mut places = places.clone();
                    places.push(at);
                    let pairs = (0..places.len()).flat_map(|one| {
                        let places = &places;
                        (0..places.len()).map(move |other| {
                            let ([ax, ay], [bx, by]) = (places[one], places[other]);
                            (one, other, [ax - bx, ay - by])
                        })
                    });
                    let group = tables.merged(&Vec::from_iter(pairs));
                    if let Some((cost, [a, b])) =
                        group.lattices(least, limit, next + 1, false).first()
                    {
                        let points = [*a, *b].into_iter().chain(places).collect();
                        found.push((*cost, points));
                        found.sort_by(|a, b| a.0.total_cmp(&b.0));
                        found.truncate(KEPT);
                        if found.len() == KEPT {
                            limit = found[KEPT - 1].0;
                        }
                    }
                }
            }
        }
        let (cost, _) = found.first()?;
        Some(Self {
            merit: tables.area / *cost,
            motif: motif.to_vec(),
            found,
            tables,
        })
    }

    /// The best arrangement after small moves at finer sizes.
    fn polished(&self, bodies: &[Body], mut dice: Dice) -> Repeat {
        const TRIED: usize = 4;
        const KEPT: [usize; 2] = [2, 1];
        let start = |(_, points): &(f32, Vec<[i32; 2]>)| {
            let points = points.iter().map(|[x, y]| Point::new(*x as f32, *y as f32));
            let points = Vec::from_iter(points.map(|point| point / self.tables.fine));
            repeat_of(&points, &self.motif, 0.0)
        };
        let mut list = Vec::from_iter(self.found.iter().take(TRIED).map(start));
        let mut before = None;
        for ((fine, moves), kept) in FINE.into_iter().zip(KEPT) {
            let shapes = shapes(bodies, &self.motif, fine);
            let tables = Tables::new(&shapes, fine, Some(before.as_ref().unwrap_or(&self.tables)));
            for repeat in &mut list {
                *repeat = polish(&tables, repeat, moves, fine * 0.05, &mut dice);
            }
            list.sort_by(|a, b| b.merit.total_cmp(&a.merit));
            list.truncate(kept);
            before = Some(tables);
        }
        list.swap_remove(0)
    }
}

fn repeat_of(points: &[Point], motif: &[Place], merit: f32) -> Repeat {
    let place = |(place, at): (&Place, &Point)| Place {
        at: *at - points[2],
        ..*place
    };
    Repeat {
        steps: [points[0], points[1]],
        places: motif.iter().zip(&points[2..]).map(place).collect(),
        merit,
    }
}

/// Lowers the cost of a repeat by random moves, of which a few that raise it are accepted at the
/// beginning (simulated annealing). `wide` is the size of the first moves, in cells.
fn polish(tables: &Tables, start: &Repeat, moves: usize, wide: f32, dice: &mut Dice) -> Repeat {
    let places = start.places.iter().map(|place| &place.at);
    let points = start
        .steps
        .iter()
        .chain(places)
        .map(|point| *point * tables.fine);
    let mut points = Vec::from_iter(points);
    // Finer outlines may touch where coarse ones did not.
    let mut grown = 0;
    while !tables.fits(&points) {
        points.iter_mut().for_each(|point| *point = *point * 1.01);
        grown += 1;
        if grown > 60 {
            return Repeat {
                merit: 0.0,
                ..start.clone()
            };
        }
    }
    let count = tables.count;
    let cost = |points: &[Point]| cost([points[0], points[1]], count);
    let mut now = cost(&points);
    let mut best = (now, points.clone());
    for step in 0..moves {
        let cool = 1.0 - step as f32 / moves as f32;
        let far = 0.35 + wide * cool * cool;
        let mut moved = points.clone();
        let which = ((2 + count) as f32 * dice.roll()) as usize;
        if which > count {
            for point in &mut moved {
                *point += Point::new(dice.bell(), dice.bell()) * (0.6 * far);
            }
        } else {
            // One of the steps, or one of the birds after the first.
            let which = if which < 2 { which } else { which + 1 };
            moved[which] += Point::new(dice.bell(), dice.bell()) * far;
        }
        let new = cost(&moved);
        let worse = (new / now - 1.0) / (0.004 * cool);
        if (new <= now || dice.roll() < libm::expf(-worse)) && tables.fits(&moved) {
            points = moved;
            now = new;
            if now < best.0 {
                best = (now, points.clone());
            }
        }
    }
    let (cost, points) = best;
    let points = Vec::from_iter(points.iter().map(|point| *point / tables.fine));
    repeat_of(&points, &start.places, tables.area / cost)
}

/// A bird on the canvas and its tone.
type Copy = (Place, usize);

impl Repeat {
    /// Fills a picture with copies. Faces lie on everything.
    pub fn picture(
        &self,
        birds: &[Bird],
        size: [u32; 2],
        look: &Look,
        finish: &Finish,
    ) -> RgbaImage {
        self.drawn(birds, size, look, finish).0
    }

    /// The same with the places of the birds, unless there are tones between them, which are no objects.
    pub(super) fn drawn(
        &self,
        birds: &[Bird],
        size: [u32; 2],
        look: &Look,
        finish: &Finish,
    ) -> (RgbaImage, Option<Layer>) {
        let mut picture = canvas(size, finish);
        let unit = self.unit(size, look);
        if !unit.is_finite() || self.places.iter().any(|place| place.bird >= birds.len()) {
            return (picture, None);
        }
        let shift = self.shift(birds, size, look) * unit;
        let copies = self.copies(birds, size, unit, shift);
        if look.has_tones {
            if let Some(first) = self.places.first() {
                let tones = self.tones(&birds[first.bird], finish);
                fill_gaps(&mut picture, birds, &copies, &tones);
            }
        }
        for is_face in [false, true] {
            // Each bird is drawn once and then copied.
            let sticker = |place: &Place| {
                let mut bird = birds[place.bird].clone();
                bird.shrink((bird.unit / (2.0 * unit)).max(1.0));
                let place = Place {
                    bird: 0,
                    at: Point::default(),
                    size: unit,
                    ..*place
                };
                if is_face {
                    fade(&mut bird, on_face);
                }
                let finish = if is_face { Finish::PLAIN } else { *finish };
                Sticker::new(&bird, &place, unit, &finish)
            };
            let mut stickers = Vec::from_par_iter(self.places.par_iter().map(sticker));
            let corners = Vec::from_iter(stickers.iter().map(|sticker| sticker.corner));
            for (place, tone) in &copies {
                let which = tone % self.places.len();
                let [left, top] = corners[which];
                let at = [
                    left + place.at.x.round() as i32,
                    top + place.at.y.round() as i32,
                ];
                stickers[which].corner = at;
                stickers[which].put_on(&mut picture);
            }
        }
        let layer = (!look.has_tones).then(|| Layer {
            ground: None,
            places: copies.iter().map(|(place, _)| *place).collect(),
            ring: None,
        });
        (picture, layer)
    }

    /// The size of a bird in pixels.
    fn unit(&self, [width, height]: [u32; 2], look: &Look) -> f32 {
        let [a, b] = self.steps;
        let cell = (a.x * b.y - a.y * b.x).abs() / self.places.len().max(1) as f32;
        let area = width as f32 * height as f32;
        let unit = (area / (look.count.max(1) as f32 * cell)).sqrt();
        // Not more than can be seen.
        unit.clamp(4.0, 4.0 * width.max(height).max(1) as f32)
    }

    /// How far the pattern is moved, in units, so that the edge of the picture cuts as few heads as possible.
    fn shift(&self, birds: &[Bird], [width, height]: [u32; 2], look: &Look) -> Point {
        const TRIED: usize = 8;
        // The screen has whole pixels, so its shape is not quite that of the file. Shapes that differ by less than about
        // 1% are treated as the same, because the picture would jump otherwise.
        let shape = (50.0 * libm::logf(height as f32 / width as f32)).round_ties_even() / 50.0;
        let size = [1000, (1000.0 * libm::expf(shape)) as u32];
        let [right, bottom] = size.map(|side| side as f32);
        let unit = self.unit(size, look);
        let cut = |(place, _): &Copy| {
            let Some((center, head)) = birds[place.bird].head else {
                return 0.0;
            };
            let Point { x, y } = place.frame().to_canvas(center);
            let from_edge = x.min(right - x).min(y).min(bottom - y).abs();
            (1.0 - from_edge / (FACE * head * unit)).max(0.0)
        };
        let shifts = (0..TRIED * TRIED).map(|k| {
            let [i, j] = [k % TRIED, k / TRIED].map(|k| k as f32 / TRIED as f32);
            let shift = self.steps[0] * i + self.steps[1] * j;
            let copies = self.copies(birds, size, unit, shift * unit);
            (copies.iter().map(cut).sum::<f32>(), shift)
        });
        let least = shifts.min_by(|a, b| a.0.total_cmp(&b.0));
        least.map_or(Point::default(), |(_, shift)| shift)
    }

    /// All birds that reach into the picture, from top to bottom. The number of a tone is that of the bird in
    /// the repeat, plus a multiple of their number if there is only one.
    fn copies(
        &self,
        birds: &[Bird],
        [width, height]: [u32; 2],
        unit: f32,
        shift: Point,
    ) -> Vec<Copy> {
        let [a, b] = self.steps.map(|step| step * unit);
        let area = a.x * b.y - a.y * b.x;
        let canvas = Rect {
            left: 0.0,
            top: 0.0,
            right: width as f32,
            bottom: height as f32,
        };
        let in_steps = |corner: Point| {
            let from = corner - canvas.center();
            Point::new(from.x * b.y - from.y * b.x, a.x * from.y - a.y * from.x) / area
        };
        let range = Rect::around(canvas.corners().map(in_steps));
        /// Birds can reach over their own cells.
        const MORE: f32 = 4.0;
        let from_to =
            |low: f32, high: f32| (low - MORE).floor() as i32..=(high + MORE).ceil() as i32;
        let mut copies = Vec::new();
        for j in from_to(range.top, range.bottom) {
            for i in from_to(range.left, range.right) {
                for (k, place) in self.places.iter().enumerate() {
                    let from = a * i as f32 + b * j as f32 + place.at * unit + shift;
                    let place = Place {
                        at: canvas.center() + from,
                        size: unit,
                        ..*place
                    };
                    let bounds = place.bounds(&birds[place.bird]);
                    let is_in = bounds.right > -unit
                        && bounds.bottom > -unit
                        && bounds.left < canvas.right + unit
                        && bounds.top < canvas.bottom + unit;
                    if is_in {
                        let tone = if self.places.len() == 1 {
                            (i - j).rem_euclid(3)
                        } else {
                            k as i32
                        };
                        copies.push((place, tone as usize));
                    }
                }
            }
        }
        copies.sort_by(|a, b| a.0.at.y.total_cmp(&b.0.at.y));
        copies
    }

    /// The colors around the birds.
    fn tones(&self, bird: &Bird, finish: &Finish) -> Vec<[u8; 3]> {
        /// Two colors whose lightness differs by this much, of 100, are light and dark.
        const APART: f32 = 38.0;
        let suiting = suiting(&[bird]);
        let first = finish.ground.unwrap_or(suiting[0]);
        let lightness = |color: [u8; 3]| lab(color)[0];
        let mixed = |part: f32, with: f32| {
            first.map(|value| (f32::from(value) + part * (with - f32::from(value))).round() as u8)
        };
        let [black, white] = [0.0, 255.0];
        if self.places.len() == 2 {
            let is_apart = |color: &&[u8; 3]| (lightness(**color) - lightness(first)).abs() > APART;
            let far = if lightness(first) > 50.0 {
                black
            } else {
                white
            };
            let other = suiting.iter().find(is_apart).copied();
            return vec![first, other.unwrap_or(mixed(0.6, far))];
        }
        if lightness(first) > 60.0 {
            vec![
                first,
                mixed(0.22, black),
                mixed(0.4, white),
                mixed(0.42, black),
            ]
        } else {
            vec![
                first,
                mixed(0.22, white),
                mixed(0.35, black),
                mixed(0.42, white),
            ]
        }
    }
}

fn fade(bird: &mut Bird, opacity: impl Fn(&Bird, Point) -> f32) {
    let mut pixels = RgbaImage::clone(&bird.pixels);
    for (x, y, pixel) in pixels.enumerate_pixels_mut() {
        let at = bird.to_units(Point::new(x as f32 + 0.5, y as f32 + 0.5));
        let opacity = opacity(bird, at).clamp(0.0, 1.0);
        pixel.0[3] = (f32::from(pixel.0[3]) * opacity).round() as u8;
    }
    bird.pixels = pixels.into();
}

/// The radius of a face, as a multiple of the size of the head.
const FACE: f32 = 0.61;

/// 1 on the face, and less at its edge.
fn on_face(bird: &Bird, point: Point) -> f32 {
    let Some((center, size)) = bird.head else {
        return 0.0;
    };
    5.0 * (1.0 - (point - center).length() / (FACE * size))
}

/// Gives each pixel the tone of the nearest bird.
fn fill_gaps(picture: &mut RgbaImage, birds: &[Bird], copies: &[Copy], tones: &[[u8; 3]]) {
    /// Distances change slowly. They are measured on a picture with about this side.
    const SIDE: f32 = 800.0;
    let (width, height) = picture.dimensions();
    let scale = (SIDE / width.max(height) as f32).min(1.0);
    let small = [width, height].map(|side| (side as f32 * scale).ceil().max(2.0) as u32);
    let count = copies
        .iter()
        .map(|(_, tone)| tone + 1)
        .max()
        .unwrap_or(1)
        .min(tones.len());
    let distance = |tone: usize| {
        let mine = copies.iter().filter(|copy| copy.1 == tone);
        let mine = Vec::from_iter(mine.map(|(place, _)| Place {
            at: place.at * scale,
            size: place.size * scale,
            ..*place
        }));
        let mut is_in = vec![false; (small[0] * small[1]) as usize];
        for place in &mine {
            let (bird, frame) = (&birds[place.bird], place.frame());
            let bounds = place.bounds(bird);
            let to = |at: f32, side: u32| (at.max(0.0) as u32).min(side);
            for y in to(bounds.top, small[1])..to(bounds.bottom + 1.0, small[1]) {
                for x in to(bounds.left, small[0])..to(bounds.right + 1.0, small[0]) {
                    let at = frame.to_bird(Point::new(x as f32 + 0.5, y as f32 + 0.5));
                    is_in[(y * small[0] + x) as usize] |= bird.outline.distance(at) < 0.0;
                }
            }
        }
        distances(is_in.into_iter(), small[0] as usize)
    };
    let distances = Vec::from_par_iter((0..count).into_par_iter().map(distance));
    let color = |x: u32, y: u32| {
        let place = |at: u32, side: u32| {
            let at = ((at as f32 + 0.5) * scale - 0.5).clamp(0.0, side as f32 - 1.001);
            (at as usize, at.fract())
        };
        let ((x, right), (y, down)) = (place(x, small[0]), place(y, small[1]));
        let at = y * small[0] as usize + x;
        let far = |distances: &Vec<f32>| {
            let row = |at: usize| distances[at] * (1.0 - right) + distances[at + 1] * right;
            row(at) * (1.0 - down) + row(at + small[0] as usize) * down
        };
        let mut nearest = Vec::from_iter(distances.iter().map(far).zip(tones));
        nearest.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (first, second) = (nearest[0], nearest[1 % nearest.len()]);
        // The border between two tones is smooth.
        let mix = (0.5 - (second.0 - first.0) / scale / 2.0).clamp(0.0, 0.5);
        let mixed = |k: usize| {
            let (one, other) = (f32::from(first.1[k]), f32::from(second.1[k]));
            (one + mix * (other - one)).round() as u8
        };
        Rgba([mixed(0), mixed(1), mixed(2), 255])
    };
    let bytes: &mut [u8] = picture;
    let rows = bytes.par_chunks_exact_mut(4 * width as usize).enumerate();
    rows.for_each(|(y, row)| {
        for (x, pixel) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            *pixel = color(x as u32, y as u32).0;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::super::{points, GRAIN};
    use super::*;
    use crate::made_up;

    /// The fraction of the plane that some birds cover, and the fraction that more than one covers.
    fn coverage(repeat: &Repeat, birds: &[Bird]) -> [f32; 2] {
        const SIDE: u32 = 60;
        let copies = repeat.copies(birds, [SIDE, SIDE], 20.0, Point::default());
        let frames = copies
            .iter()
            .map(|(place, _)| (&birds[place.bird], place.frame()));
        let frames = Vec::from_iter(frames);
        let on = |at: Point| {
            let is_on = |(bird, frame): &&(&Bird, crate::place::Frame)| {
                bird.outline.distance(frame.to_bird(at)) < 0.0
            };
            frames.iter().filter(is_on).count()
        };
        let [a, b] = repeat.steps;
        let mut counts = [0.0; 2];
        for k in 0..2500 {
            let (i, j) = ((k % 50) as f32 / 50.0, (k / 50) as f32 / 50.0);
            let on = on(Point::new(30.0, 30.0) + (a * i + b * j) * 20.0);
            counts[0] += f32::from(on > 0) / 2500.0;
            counts[1] += f32::from(on > 1) / 2500.0;
        }
        counts
    }

    #[test]
    fn discs_find_their_densest_packing() {
        let birds = [made_up::disc(50.0)];
        let fit = Fit {
            may_mirror: false,
            turn: 0.0,
            space: 0.0,
            ..Fit::of(&birds, None)
        };
        let found = fit.search(&birds, 0, &mut |_, _| true).unwrap();
        // In hexagons, it is 90.7 %, and a little overlap is allowed.
        assert!((0.89..0.95).contains(&found.merit), "{}", found.merit);
        let [covered, twice] = coverage(&found, &birds);
        assert!(covered > 0.88 && twice < 0.04, "{covered} {twice}");
    }

    #[test]
    fn each_answer_is_better_and_birds_do_not_overlap() {
        let birds = made_up::birds(2);
        let fit = Fit {
            birds: vec![0, 1],
            space: 0.0,
            ..Fit::of(&birds, None)
        };
        let mut told = Vec::new();
        let found = fit.search(&birds, 3, &mut |done, repeat| {
            told.push((done, repeat.merit));
            true
        });
        let found = found.unwrap();
        assert!(
            told.is_sorted_by(|a, b| a.0 <= b.0 && a.1 <= b.1),
            "{told:?}"
        );
        let [covered, twice] = coverage(&found, &birds);
        assert!(covered > 0.6 && twice < 0.03, "{covered} {twice}");
        // Because they alternate, it counts a little more.
        let more = found.merit / covered;
        assert!((1.02..1.25).contains(&more), "{more}");
        let stopped = fit.search(&birds, 3, &mut |_, _| false).unwrap();
        assert!(stopped.merit < found.merit);
    }

    #[test]
    fn birds_keep_their_distance_and_alternate() {
        let birds = made_up::birds(3);
        let search = |space: f32| {
            let fit = Fit {
                space,
                ..Fit::of(&birds, None)
            };
            fit.search(&birds, 0, &mut |_, _| true).unwrap()
        };
        let (far, near) = (search(0.12), search(-0.2));
        let mut grown = birds.clone();
        for bird in &mut grown {
            bird.outline.grow(0.05);
        }
        assert!(coverage(&far, &grown)[1] < 0.02);
        assert!(coverage(&near, &birds)[1] > 0.05);
        let cell = |[a, b]: [Point; 2]| (a.x * b.y - a.y * b.x).abs();
        assert!(nearest(far.steps) > 0.6 * cell(far.steps), "{far:?}");
        // Something of each bird can be seen, however much they overlap.
        let points = birds.iter().map(|bird| points(bird).len()).sum::<usize>();
        let nearest = cell(search(-1.0).steps) / (points as f32 * GRAIN * GRAIN);
        assert!(nearest > 0.4, "{nearest}");
    }

    #[test]
    fn the_nearest_copy_is_found_with_any_steps() {
        let steps = |a: [f32; 2], b: [f32; 2]| [a, b].map(|[x, y]| Point::new(x, y));
        assert_eq!(nearest(steps([3.0, 0.0], [0.0, 2.0])), 4.0);
        assert_eq!(nearest(steps([3.0, 0.0], [30.0, 2.0])), 4.0);
        // Both are equally long, and their projections on each other are just over a half.
        let equal = nearest(steps([1.0, 0.0], [0.500_000_1, 0.866_025_3]));
        assert!((equal - 1.0).abs() < 1e-5);
    }

    #[test]
    fn the_screen_shows_the_same_part_as_the_file() {
        let birds = made_up::birds(3);
        let fit = Fit::of(&birds, None);
        let first = std::cell::Cell::new(true);
        let found = fit.search(&birds, 0, &mut |_, _| first.replace(false));
        let found = found.unwrap();
        let shift = |size: [u32; 2]| found.shift(&birds, size, &Look::default());
        for [width, height] in [[2400, 3000], [3000, 2000], [2480, 3508], [3840, 2160]] {
            for screen in [195_u32, 360, 390, 1200] {
                let row = (screen * height).div_euclid(width);
                for row in [row, row + 1] {
                    assert_eq!(
                        shift([screen, row]),
                        shift([width, height]),
                        "{screen} {row}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_picture_is_full_of_birds() {
        let birds = made_up::birds(1);
        let (fit, look) = Fit::alternating(0);
        let first = std::cell::Cell::new(true);
        let found = fit
            .search(&birds, 0, &mut |_, _| first.replace(false))
            .unwrap();
        let picture = found.picture(&birds, [300, 200], &look, &Finish::PLAIN);
        assert!(picture.pixels().all(|pixel| pixel.0[3] == 255));
        assert!(Fit {
            birds: vec![],
            ..fit.clone()
        }
        .search(&birds, 0, &mut |_, _| true)
        .is_err());
        assert!(Fit {
            birds: vec![1],
            ..fit
        }
        .search(&birds, 0, &mut |_, _| true)
        .is_err());
    }
}
