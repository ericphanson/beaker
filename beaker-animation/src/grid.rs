//! Values on a grid of cells over a bird, for example how much each part of it belongs to the head.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use beaker_collage::geometry::{Point, Rect};

/// Cells along the longer side of the area.
const CELLS: f32 = 112.0;
/// Steps of the solver, and how far each goes beyond the average of the neighbors. More steps change the weights by less
/// than a hundredth.
const STEPS: usize = 260;
const BEYOND: f32 = 1.9;

/// A grid that covers an area, in units of the bird.
#[derive(Debug, Clone)]
pub struct Grid {
    corner: Point,
    /// The length of a cell, in units.
    pub cell: f32,
    pub columns: usize,
    pub rows: usize,
}

impl Grid {
    pub fn over(area: &Rect) -> Self {
        let size = area.size();
        let cell = size.x.max(size.y) / CELLS;
        let [columns, rows] = [size.x, size.y].map(|side| (side / cell).ceil().max(2.0) as usize);
        Self {
            corner: Point::new(area.left, area.top),
            cell,
            columns,
            rows,
        }
    }

    pub fn len(&self) -> usize {
        self.columns * self.rows
    }

    pub fn center(&self, k: usize) -> Point {
        let (x, y) = (k % self.columns, k / self.columns);
        self.corner + Point::new(x as f32 + 0.5, y as f32 + 0.5) * self.cell
    }

    /// The cell that a point is in.
    pub fn cell_at(&self, point: Point) -> Option<usize> {
        let at = (point - self.corner) / self.cell;
        let (x, y) = (at.x.floor(), at.y.floor());
        let is_in = (0.0..self.columns as f32).contains(&x) && (0.0..self.rows as f32).contains(&y);
        is_in.then_some(y as usize * self.columns + x as usize)
    }

    /// All eight cells around one.
    pub fn touching(&self, k: usize) -> impl Iterator<Item = usize> + '_ {
        let (x, y) = (k % self.columns, k / self.columns);
        let rows = y.saturating_sub(1)..=(y + 1).min(self.rows - 1);
        let all = rows.flat_map(move |v| {
            let columns = x.saturating_sub(1)..=(x + 1).min(self.columns - 1);
            columns.map(move |u| v * self.columns + u)
        });
        all.filter(move |&next| next != k)
    }

    /// The cells to the left, to the right, above and below.
    pub fn around(&self, k: usize) -> impl Iterator<Item = usize> {
        let (x, y) = (k % self.columns, k / self.columns);
        let left = (x > 0).then(|| k - 1);
        let right = (x + 1 < self.columns).then_some(k + 1);
        let above = (y > 0).then(|| k - self.columns);
        let below = (y + 1 < self.rows).then_some(k + self.columns);
        [left, right, above, below].into_iter().flatten()
    }

    /// The value at any point, between those of the cells.
    pub fn at(&self, values: &[f32], point: Point) -> f32 {
        let at = (point - self.corner) / self.cell - Point::new(0.5, 0.5);
        let x = at.x.clamp(0.0, (self.columns - 1) as f32);
        let y = at.y.clamp(0.0, (self.rows - 1) as f32);
        let column = (x as usize).min(self.columns - 2);
        let row = (y as usize).min(self.rows - 2);
        let (right, down) = (x - column as f32, y - row as f32);
        let first = row * self.columns + column;
        let between = |k: usize| values[k] + (values[k + 1] - values[k]) * right;
        let (top, bottom) = (between(first), between(first + self.columns));
        top + (bottom - top) * down
    }

    /// The length of the shortest path to each cell that stays on the bird, from any of these cells. Infinite for cells in
    /// other pieces.
    pub fn paths(&self, is_in: &[bool], from: &[usize]) -> Vec<f32> {
        let mut lengths = vec![f32::INFINITY; self.len()];
        let mut open = BinaryHeap::new();
        for &k in from {
            lengths[k] = 0.0;
            open.push(Reverse((0_u32, k)));
        }
        while let Some(Reverse((bits, k))) = open.pop() {
            // The bits of positive numbers are in the same order as the numbers.
            let length = f32::from_bits(bits);
            if length > lengths[k] {
                continue;
            }
            for next in self.touching(k) {
                let step = (self.center(next) - self.center(k)).length();
                if is_in[next] && length + step < lengths[next] {
                    lengths[next] = length + step;
                    open.push(Reverse((lengths[next].to_bits(), next)));
                }
            }
        }
        lengths
    }

    /// The number of the piece that each cell is in, from 0, and the number of cells in each piece.
    pub fn pieces(&self, is_in: &[bool]) -> (Vec<Option<usize>>, Vec<usize>) {
        let (mut piece, mut sizes) = (vec![None; self.len()], Vec::new());
        for first in 0..self.len() {
            if !is_in[first] || piece[first].is_some() {
                continue;
            }
            let number = sizes.len();
            sizes.push(0);
            piece[first] = Some(number);
            let mut open = vec![first];
            while let Some(k) = open.pop() {
                sizes[number] += 1;
                for next in self.touching(k) {
                    if is_in[next] && piece[next].is_none() {
                        piece[next] = Some(number);
                        open.push(next);
                    }
                }
            }
        }
        (piece, sizes)
    }

    /// Fills the cells of the bird that are not `fixed` as smoothly as possible: each gets the average of its neighbors
    /// (harmonic weights). What is outside of `is_in` does not connect its parts, and gets the values of the nearest cells,
    /// so that a border around the bird moves along.
    pub fn filled(&self, is_in: &[bool], fixed: &[Option<f32>]) -> Vec<f32> {
        let mut values = Vec::from_iter(fixed.iter().map(|value| value.unwrap_or(0.5)));
        let inside = Vec::from_iter((0..self.len()).filter(|&k| is_in[k] && fixed[k].is_none()));
        for _ in 0..STEPS {
            for &k in &inside {
                let near = self.around(k).filter(|&next| is_in[next]);
                let (sum, count) = near.fold((0.0, 0), |(sum, count), next| {
                    (sum + values[next], count + 1)
                });
                if count > 0 {
                    values[k] += BEYOND * (sum / count as f32 - values[k]);
                }
            }
        }
        // Outward from the bird, one row of cells after the other.
        let mut is_done = Vec::from_iter((0..self.len()).map(|k| is_in[k] || fixed[k].is_some()));
        let mut rim = Vec::from_iter((0..self.len()).filter(|&k| is_done[k]));
        while !rim.is_empty() {
            let next = rim.iter().flat_map(|&k| self.around(k));
            let mut next = Vec::from_iter(next.filter(|&k| !is_done[k]));
            next.sort_unstable();
            next.dedup();
            let mean = |&k: &usize| {
                let near = self.around(k).filter(|&near| is_done[near]);
                let (sum, count) =
                    near.fold((0.0, 0), |(sum, count), k| (sum + values[k], count + 1));
                sum / count.max(1) as f32
            };
            let means = Vec::from_iter(next.iter().map(mean));
            for (&k, mean) in next.iter().zip(means) {
                values[k] = mean.clamp(0.0, 1.0);
                is_done[k] = true;
            }
            rim = next;
        }
        values
    }
}
