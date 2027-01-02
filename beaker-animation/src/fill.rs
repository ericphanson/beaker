//! Values between those of some cells of a grid.

use beaker_collage::geometry::Point;

use crate::grid::Grid;

/// Steps of the solver, and how far each goes beyond the average of the neighbors. More steps change the weights by less
/// than a hundredth.
const STEPS: usize = 260;
const BEYOND: f32 = 1.9;

impl Grid {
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

    /// Fills the cells of the bird that are not `fixed` as smoothly as possible: each gets the average of its neighbors
    /// (harmonic weights). What is outside of `is_in` does not connect its parts, and gets the values of the nearest cells,
    /// so that a border around the bird moves along.
    pub fn filled(&self, is_in: &[bool], fixed: &[Option<f32>]) -> Vec<f32> {
        let mut values = Vec::from_iter(fixed.iter().map(|value| value.unwrap_or(0.5)));
        // The same neighbors contribute in the same order on every step.
        let inside = (0..self.len()).filter(|&k| is_in[k] && fixed[k].is_none());
        let cells = inside.filter_map(|k| {
            let mut neighbors = [0; 4];
            let mut count = 0;
            for next in self.around(k).filter(|&next| is_in[next]) {
                neighbors[count] = next;
                count += 1;
            }
            (count > 0).then_some((k, neighbors, count))
        });
        let cells = Vec::from_iter(cells);
        for _ in 0..STEPS {
            for &(k, neighbors, count) in &cells {
                let sum = neighbors[..count]
                    .iter()
                    .map(|&next| values[next])
                    .sum::<f32>();
                values[k] += BEYOND * (sum / count as f32 - values[k]);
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
