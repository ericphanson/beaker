//! The shortest path through dots that can be found, without crossing itself.

use std::collections::{BinaryHeap, VecDeque};

/// The dots of a path in their order.
pub type Points = [[f64; 2]];

use anyhow::Result;
use image::RgbaImage;

use super::dots::{distance, neighbors, NONE};
use crate::geometry::Dice;

/// Dots that are tried as the next one.
const NEAR: usize = 9;
/// Steps longer than this are checked for leaving the bird, and cost up to this many times more there.
const LONG: f64 = 7.0;
const OUTSIDE: f64 = 4.0;

/// Where the birds are, on which a line should stay.
#[derive(Clone)]
pub(super) struct Mask {
    width: usize,
    height: usize,
    is_in: Vec<bool>,
}

impl Mask {
    pub fn new(pixels: &RgbaImage) -> Self {
        Self {
            width: pixels.width() as usize,
            height: pixels.height() as usize,
            is_in: pixels.pixels().map(|pixel| pixel.0[3] > 100).collect(),
        }
    }

    pub fn block(&mut self, pixel: usize) {
        self.is_in[pixel] = false;
    }

    fn has(&self, x: f64, y: f64) -> bool {
        let (x, y) = (x.max(0.0) as usize, y.max(0.0) as usize);
        x < self.width && y < self.height && self.is_in[y * self.width + x]
    }
}

pub(super) struct Path<'a> {
    dots: Vec<[f64; 2]>,
    mask: &'a Mask,
    /// The dots in their order. It is a ring, in which the last and the first dot stay next to each other.
    order: Vec<u32>,
    /// Where each dot is in the order.
    places: Vec<u32>,
    first: u32,
    last: u32,
    near: Vec<[u32; NEAR]>,
    /// Dots whose steps have changed.
    queue: VecDeque<u32>,
    is_waiting: Vec<bool>,
}

impl<'a> Path<'a> {
    pub fn new(dots: Vec<[f64; 2]>, first: usize, last: usize, mask: &'a Mask) -> Self {
        let side = mask.width.max(mask.height) as f64;
        let key = |k: &usize| hilbert(dots[*k].map(|at| (at / side).clamp(0.0, 1.0)));
        let mut between = Vec::from_iter((0..dots.len()).filter(|k| *k != first && *k != last));
        between.sort_by_cached_key(key);
        let order = [vec![first], between, vec![last]].concat();
        Self::through(dots, order, first, last, mask)
    }

    fn through(
        dots: Vec<[f64; 2]>,
        order: Vec<usize>,
        first: usize,
        last: usize,
        mask: &'a Mask,
    ) -> Self {
        let mut places = vec![0; dots.len()];
        for (place, dot) in order.iter().enumerate() {
            places[*dot] = place as u32;
        }
        let order = Vec::from_iter(order.into_iter().map(|dot| dot as u32));
        Self {
            near: neighbors(&dots, [mask.width, mask.height]),
            is_waiting: vec![true; dots.len()],
            queue: order.iter().copied().collect(),
            order,
            places,
            first: first as u32,
            last: last as u32,
            dots,
            mask,
        }
    }

    /// The dots in their order, from the first to the last.
    pub fn points(&self) -> Vec<[f64; 2]> {
        self.sorted()
            .into_iter()
            .map(|dot| self.dots[dot as usize])
            .collect()
    }

    fn sorted(&self) -> Vec<u32> {
        let mut order = self.order.clone();
        order.rotate_left(self.places[self.first as usize] as usize);
        if order.get(1) == Some(&self.last) {
            order[1..].reverse();
        }
        order
    }

    fn next(&self, dot: u32) -> u32 {
        let place = self.places[dot as usize] as usize + 1;
        self.order[if place == self.order.len() { 0 } else { place }]
    }

    fn before(&self, dot: u32) -> u32 {
        let place = self.places[dot as usize] as usize;
        self.order[if place == 0 { self.order.len() } else { place } - 1]
    }

    fn neighbor(&self, dot: u32, is_backward: bool) -> u32 {
        if is_backward {
            self.before(dot)
        } else {
            self.next(dot)
        }
    }

    /// What a step costs: its length, or more if it leaves the bird.
    fn cost(&self, one: u32, two: u32) -> f64 {
        if [(one, two), (two, one)].contains(&(self.first, self.last)) {
            return -1e7;
        }
        // In a fixed order, because rounding must not make one way cheaper than the other. Then the search
        // would go in circles.
        let [[x, y], [u, v]] = [one.min(two), one.max(two)].map(|dot| self.dots[dot as usize]);
        let long = distance([x, y], [u, v]);
        if long < LONG {
            return long;
        }
        let steps = ((long / 4.0) as i32).min(24);
        let is_outside = |k: &i32| {
            let part = f64::from(*k) / f64::from(steps);
            !self.mask.has(x + (u - x) * part, y + (v - y) * part)
        };
        let outside = (1..steps).filter(is_outside).count();
        long * (1.0 + OUTSIDE * outside as f64 / f64::from(steps.max(1)))
    }

    fn distance(&self, one: u32, two: u32) -> f64 {
        distance(self.dots[one as usize], self.dots[two as usize])
    }

    /// Turns the part between two places of the ring around, or the rest, if that is shorter.
    fn reverse(&mut self, first: u32, last: u32) {
        let count = self.order.len();
        let (mut i, mut j) = (first as usize, last as usize);
        let mut long = (j + count - i) % count + 1;
        if long * 2 > count {
            (i, j) = ((j + 1) % count, (i + count - 1) % count);
            long = count - long;
        }
        for _ in 0..long / 2 {
            self.order.swap(i, j);
            self.places[self.order[i] as usize] = i as u32;
            self.places[self.order[j] as usize] = j as u32;
            i = if i + 1 == count { 0 } else { i + 1 };
            j = if j == 0 { count - 1 } else { j - 1 };
        }
    }

    /// Replaces the steps from a to b and from c to d by those from a to c and from b to d. If b follows a, then
    /// d follows c, and otherwise it is the other way round for both.
    fn swap(&mut self, a: u32, b: u32, c: u32, d: u32) {
        if a == c || b == d {
            return;
        }
        let place = |dot: u32| self.places[dot as usize];
        let (a_, b_, c_, d_) = (place(a), place(b), place(c), place(d));
        if b_ == (a_ + 1) % self.order.len() as u32 {
            self.reverse(b_, c_);
        } else {
            self.reverse(a_, d_);
        }
    }

    fn look_again(&mut self, dots: impl IntoIterator<Item = u32>) {
        for dot in dots {
            if !self.is_waiting[dot as usize] {
                self.is_waiting[dot as usize] = true;
                self.queue.push_back(dot);
            }
        }
    }

    /// Makes the path shorter until no small change helps anymore.
    pub fn shorten(&mut self, tell: &mut dyn FnMut(f32, &Points) -> Result<()>) -> Result<()> {
        /// Changes between two pictures of the unfinished line.
        const TURNS: usize = 60_000;
        let start = self.queue.len().max(1) as f32;
        let mut turns = 0;
        while let Some(dot) = self.queue.pop_front() {
            self.is_waiting[dot as usize] = false;
            if self.improve(dot) {
                self.look_again([dot]);
            }
            turns += 1;
            if turns % TURNS == 0 {
                tell(
                    1.0 - (self.queue.len() as f32 / start).min(1.0),
                    &self.points(),
                )?;
            }
        }
        Ok(())
    }

    /// Tries to make the path shorter near a dot, first by turning a part around (2-opt), and then by moving up
    /// to three dots elsewhere (or-opt).
    fn improve(&mut self, a: u32) -> bool {
        for is_backward in [false, true] {
            let b = self.neighbor(a, is_backward);
            let old = self.cost(a, b);
            for c in self.near[a as usize] {
                if c == NONE {
                    break;
                }
                let gain = old - self.cost(a, c);
                if gain <= 0.0 {
                    if self.distance(a, c) >= old {
                        break;
                    }
                    continue;
                }
                let d = self.neighbor(c, is_backward);
                if c == b || d == a {
                    continue;
                }
                if gain + self.cost(c, d) - self.cost(b, d) > 1e-6 {
                    self.swap(a, b, c, d);
                    self.look_again([b, c, d]);
                    return true;
                }
            }
        }
        (1..=3).any(|count| {
            [false, true]
                .into_iter()
                .any(|way| self.move_dots(a, count, way))
        })
    }

    /// Tries to move this many dots, of which `a` is at one end, between two others.
    fn move_dots(&mut self, a: u32, count: usize, is_backward: bool) -> bool {
        let e = (1..count).fold(a, |dot, _| self.neighbor(dot, is_backward));
        let (low, high) = if is_backward { (e, a) } else { (a, e) };
        let (before, after) = (self.before(low), self.next(high));
        if before == after || before == high {
            return false;
        }
        let saved = self.cost(before, low) + self.cost(high, after) - self.cost(before, after);
        if saved <= 1e-6 {
            return false;
        }
        let all = self.order.len();
        let start = self.places[low as usize] as usize;
        for c in self.near[a as usize] {
            if c == NONE || self.distance(a, c) >= saved {
                break;
            }
            let is_moved = |path: &Self, dot: u32| {
                (path.places[dot as usize] as usize + all - start) % all < count
            };
            if is_moved(self, c) {
                continue;
            }
            for z in [self.next(c), self.before(c)] {
                if is_moved(self, z) {
                    continue;
                }
                if saved - self.cost(c, a) - self.cost(e, z) + self.cost(c, z) > 1e-6 {
                    let is_next = z == self.next(c);
                    let (c0, z0) = if is_next { (c, z) } else { (z, c) };
                    let joins = if c0 == c { a } else { e };
                    self.swap(before, low, c0, z0);
                    if before != c0 {
                        self.swap(before, c0, after, high);
                    }
                    if joins == low && low != high {
                        self.swap(c0, high, low, z0);
                    }
                    self.look_again([before, after, c, z, e]);
                    return true;
                }
            }
        }
        false
    }

    /// Replaces steps longer than `longest` by detours through the bird, with dots about `step` apart. They
    /// become a part of the drawing. `false` if there are none.
    pub fn mend(&mut self, longest: f64, step: f64, seed: u64) -> bool {
        let order = self.sorted();
        let ways = Ways::new(self.mask);
        let mut dice = Dice::new(seed);
        let mut dots = std::mem::take(&mut self.dots);
        let mut mended = Vec::with_capacity(order.len());
        for pair in order.windows(2) {
            let [one, two] = [pair[0] as usize, pair[1] as usize];
            mended.push(one);
            if distance(dots[one], dots[two]) < longest {
                continue;
            }
            let mut along = 0.0;
            let way = ways.between(dots[one], dots[two]);
            for pair in way.windows(2).take(way.len().saturating_sub(2)) {
                along += distance(pair[0], pair[1]);
                if along >= step {
                    along = 0.0;
                    mended.push(dots.len());
                    dots.push(pair[1].map(|at| at + 2.0 * (f64::from(dice.roll()) - 0.5)));
                }
            }
        }
        mended.extend(order.last().map(|dot| *dot as usize));
        let has_new = mended.len() > order.len();
        *self = Self::through(
            dots,
            mended,
            self.first as usize,
            self.last as usize,
            self.mask,
        );
        has_new
    }

    /// Turns the part between two steps that cross each other around, until no two do. That always makes the
    /// path shorter, so it comes to an end. Steps can cross because those outside the bird cost more.
    pub fn uncross(&mut self) {
        /// More than ever happened.
        const PASSES: usize = 400;
        for _ in 0..PASSES {
            let points = self.points();
            let order = self.sorted();
            let steps = Vec::from_iter(points.windows(2).map(|step| [step[0], step[1]]));
            let mut found = false;
            for (one, two) in crossings(&steps) {
                let [mut a, mut b] = [order[one], order[one + 1]];
                let [mut c, mut d] = [order[two], order[two + 1]];
                // An earlier turn may have replaced one of them, or turned it around.
                if self.next(a) != b {
                    (a, b) = (b, a);
                }
                if self.next(c) != d {
                    (c, d) = (d, c);
                }
                if self.next(a) == b && self.next(c) == d {
                    self.swap(a, b, c, d);
                    found = true;
                }
            }
            if !found {
                return;
            }
        }
    }
}

/// The position along a curve that fills a square.
fn hilbert([x, y]: [f64; 2]) -> u64 {
    let [mut x, mut y] = [x, y].map(|at| (at * 65535.0) as u64);
    let mut position = 0;
    let mut side = 1 << 15;
    while side > 0 {
        let (is_right, is_low) = (u64::from(x & side > 0), u64::from(y & side > 0));
        position += side * side * ((3 * is_right) ^ is_low);
        if is_low == 0 {
            if is_right == 1 {
                (x, y) = (65535 - x, 65535 - y);
            }
            (x, y) = (y, x);
        }
        side /= 2;
    }
    position
}

/// Pairs of steps that cross each other. Those that only touch do not count.
fn crossings(steps: &[[[f64; 2]; 2]]) -> Vec<(usize, usize)> {
    let long = |[from, to]: &[[f64; 2]; 2]| distance(*from, *to);
    let mean = steps.iter().map(long).sum::<f64>() / steps.len().max(1) as f64;
    let side = (1.5 * mean).max(1.0);
    // Each square with the steps in it.
    let mut squares = Vec::new();
    for (k, [[x, y], [u, v]]) in steps.iter().enumerate() {
        let range =
            |a: f64, b: f64| (a.min(b) / side).floor() as i32..=(a.max(b) / side).floor() as i32;
        for row in range(*y, *v) {
            squares.extend(range(*x, *u).map(|column| ((row, column), k)));
        }
    }
    squares.sort_unstable();
    let mut found = Vec::new();
    for square in squares.chunk_by(|a, b| a.0 == b.0) {
        for (k, (_, two)) in square.iter().enumerate() {
            for (_, one) in &square[..k] {
                if cross(steps[*one], steps[*two]) {
                    found.push((*one, *two));
                }
            }
        }
    }
    found.sort_unstable();
    found.dedup();
    found
}

fn cross([a, b]: [[f64; 2]; 2], [c, d]: [[f64; 2]; 2]) -> bool {
    let side = |[a, b]: [[f64; 2]; 2], c: [f64; 2]| {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    side([a, b], c) * side([a, b], d) < 0.0 && side([c, d], a) * side([c, d], b) < 0.0
}

/// Whether any of these steps cross each other.
pub(super) fn touches(steps: &[[[f64; 2]; 2]]) -> bool {
    !crossings(steps).is_empty()
}

/// Ways through the birds, on a grid of cells. The outline is cheap, so that a line that must go somewhere
/// draws the contour on its way.
struct Ways {
    columns: usize,
    rows: usize,
    prices: Vec<f64>,
}

impl Ways {
    const CELL: usize = 4;
    const OUTLINE: f64 = 0.22;
    const OUTSIDE: f64 = 9.0;

    fn new(mask: &Mask) -> Self {
        let [columns, rows] = [mask.width, mask.height].map(|side| side.div_ceil(Self::CELL));
        let is_in = |x: i64, y: i64| {
            let at = |k: i64| (k * Self::CELL as i64) as f64 + 2.0;
            x >= 0 && y >= 0 && mask.has(at(x), at(y))
        };
        // Uneven prices inside make a way look drawn by hand.
        let mut dice = Dice::new(9);
        let uneven = Vec::from_iter((0..64 * 64).map(|_| dice.between(0.55, 1.45)));
        let price = |k: usize| {
            let (x, y) = (k % columns, k / columns);
            let (i, j) = (x as i64, y as i64);
            let sides = [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)];
            if !is_in(i, j) {
                Self::OUTSIDE
            } else if sides.iter().all(|(x, y)| is_in(*x, *y)) {
                f64::from(uneven[(y / 4 % 64) * 64 + x / 4 % 64])
            } else {
                Self::OUTLINE
            }
        };
        Self {
            columns,
            rows,
            prices: (0..columns * rows).map(price).collect(),
        }
    }

    /// The cheapest way between two points.
    fn between(&self, from: [f64; 2], to: [f64; 2]) -> Vec<[f64; 2]> {
        let Self { columns, rows, .. } = *self;
        let cell = |[x, y]: [f64; 2]| {
            let at = |at: f64, count: usize| ((at.max(0.0) as usize) / Self::CELL).min(count - 1);
            at(y, rows) * columns + at(x, columns)
        };
        let (start, end) = (cell(from), cell(to));
        let mut costs = vec![f64::INFINITY; columns * rows];
        let mut back = vec![usize::MAX; columns * rows];
        let mut heap = BinaryHeap::from([Reached(0.0, start)]);
        costs[start] = 0.0;
        while let Some(Reached(cost, cell)) = heap.pop() {
            if cell == end {
                break;
            }
            if cost > costs[cell] {
                continue;
            }
            let (x, y) = (cell % columns, cell / columns);
            for (dx, dy) in [
                (1, 0),
                (-1, 0),
                (0, 1),
                (0, -1),
                (1, 1),
                (-1, 1),
                (1, -1),
                (-1, -1),
            ] {
                let (x, y) = (x as i64 + dx, y as i64 + dy);
                if x < 0 || y < 0 || x >= columns as i64 || y >= rows as i64 {
                    continue;
                }
                let next = y as usize * columns + x as usize;
                let long = if dx * dy == 0 {
                    1.0
                } else {
                    std::f64::consts::SQRT_2
                };
                let cost = cost + long * (self.prices[cell] + self.prices[next]) / 2.0;
                if cost < costs[next] {
                    (costs[next], back[next]) = (cost, cell);
                    heap.push(Reached(cost, next));
                }
            }
        }
        let center = |cell: usize| {
            [cell % columns, cell / columns].map(|at| (at as f64 + 0.5) * Self::CELL as f64)
        };
        let cells = std::iter::successors(Some(end), |cell| {
            Some(back[*cell]).filter(|k| *k != usize::MAX)
        });
        let mut way = Vec::from_iter(cells.map(center));
        way.reverse();
        let last = way.len() - 1;
        way[0] = from;
        way[last] = to;
        for _ in 0..5 {
            let old = way.clone();
            for k in 1..last {
                way[k] = [0, 1].map(|c| (old[k - 1][c] + old[k][c] + old[k + 1][c]) / 3.0);
            }
        }
        way
    }
}

/// A cell and what it costs to get there. The cheapest is the greatest.
#[derive(PartialEq)]
struct Reached(f64, usize);

impl Eq for Reached {}

impl Ord for Reached {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other.0.total_cmp(&self.0).then(other.1.cmp(&self.1))
    }
}

impl PartialOrd for Reached {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    fn random_dots(count: usize) -> Vec<[f64; 2]> {
        let mut dice = Dice::new(5);
        let mut coordinate = || f64::from(dice.between(0.0, 200.0));
        Vec::from_iter((0..count).map(|_| [coordinate(), coordinate()]))
    }

    fn length(points: &[[f64; 2]]) -> f64 {
        points
            .windows(2)
            .map(|step| distance(step[0], step[1]))
            .sum()
    }

    #[test]
    fn a_path_gets_short_visits_all_dots_and_does_not_cross_itself() {
        // The bird has a hole, around which the path has to go.
        let mask = Mask::new(&RgbaImage::from_fn(200, 200, |x, y| {
            let is_hole = (60..140).contains(&x) && (60..140).contains(&y);
            Rgba([0, 0, 0, if is_hole { 0 } else { 255 }])
        }));
        let is_on_bird = |dot: &[f64; 2]| mask.has(dot[0], dot[1]);
        let dots = Vec::from_iter(random_dots(1500).into_iter().filter(is_on_bird));
        let count = dots.len();
        let (first, last) = (dots[3], dots[8]);
        let mut path = Path::new(dots, 3, 8, &mask);
        let before = length(&path.points());
        path.shorten(&mut |_, _| Ok(())).unwrap();
        path.uncross();
        let points = path.points();
        // A short path is .7124 * sqrt(count * area) long.
        let best = 0.7124 * (count as f64 * 200.0 * 200.0 * 0.84).sqrt();
        assert!(
            length(&points) < 1.12 * best,
            "{before} {}",
            length(&points)
        );
        assert_eq!((points[0], points[count - 1]), (first, last));
        let mut sorted = points.clone();
        sorted.sort_by(|a, b| a[0].total_cmp(&b[0]));
        sorted.dedup();
        assert_eq!(sorted.len(), count);
        let steps = Vec::from_iter(points.windows(2).map(|step| [step[0], step[1]]));
        assert!(!touches(&steps));
    }

    #[test]
    fn long_steps_go_through_the_bird() {
        // Two patches of dots at the ends of a horseshoe.
        let mask = Mask::new(&RgbaImage::from_fn(200, 200, |x, y| {
            let is_gap = (60..140).contains(&x) && y < 140;
            Rgba([0, 0, 0, if is_gap { 0 } else { 255 }])
        }));
        let is_at_end = |dot: &[f64; 2]| (dot[0] < 60.0 || dot[0] >= 140.0) && dot[1] < 60.0;
        let dots = Vec::from_iter(random_dots(1500).into_iter().filter(is_at_end));
        let count = dots.len();
        let mut path = Path::new(dots, 0, 1, &mask);
        path.shorten(&mut |_, _| Ok(())).unwrap();
        assert!(path.mend(20.0, 8.0, 1));
        assert!(!path.mend(20.0, 8.0, 1));
        let points = path.points();
        assert!(points.len() > count + 20);
        let is_near = |[x, y]: &[f64; 2]| mask.has(*x, *y) || mask.has(*x, y + 3.0);
        assert!(points.iter().all(is_near));
    }

    #[test]
    fn hilbert_neighbors_are_close() {
        let mut cells = Vec::from_iter((0..256_i32).map(|k| [k % 16, k / 16]));
        cells.sort_by_key(|cell| hilbert(cell.map(|at| (f64::from(at) + 0.5) / 16.0)));
        for pair in cells.windows(2) {
            let apart = (pair[0][0] - pair[1][0]).abs() + (pair[0][1] - pair[1][1]).abs();
            assert_eq!(apart, 1, "{pair:?}");
        }
    }
}
