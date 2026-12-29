//! Spreading dots so that the line through them covers what it should.

use rayon::prelude::*;

use super::super::field::Field;
use crate::geometry::Dice;

/// A short path through dots with a density of d is this times the root of d long, per area.
const LENGTH: f64 = 0.7124;
/// Where the line should cover less than this, it does not go.
const FAINTEST: f32 = 0.045;
/// How often dots are moved to the middle of their cells.
const ROUNDS: usize = 18;

pub(super) struct Dots(pub Vec<[f64; 2]>);

impl Dots {
    /// Dots for a line of this width that should cover some fraction of each pixel. `None` if there is
    /// almost nothing to cover.
    pub fn spread(amount: &Field, pen: f64, seed: u64) -> Option<Self> {
        let size = [amount.width() as usize, amount.height() as usize];
        let density = |amount: &f32| match amount {
            amount if *amount > FAINTEST => (f64::from(*amount) / (LENGTH * pen)).powi(2),
            _ => 0.0,
        };
        let density = Vec::from_iter(amount.iter().map(density));
        let count = density.iter().sum::<f64>().round() as usize;
        if count < 4 {
            return None;
        }
        let mut dice = Dice::new(seed);
        let mut dots = Vec::with_capacity(count);
        let (mut sum, mut next) = (0.0, f64::from(dice.roll()));
        let covered = Vec::from_iter((0..density.len()).filter(|k| density[*k] > 0.0));
        for &k in &covered {
            sum += density[k];
            while sum > next {
                let [x, y] = [k % size[0], k / size[0]].map(|at| at as f64);
                dots.push([x + f64::from(dice.roll()), y + f64::from(dice.roll())]);
                next += 1.0;
            }
        }
        // Dots in the middle of their cells (Lloyd) are only as dense as the root of the weight.
        let mut owners = vec![0_u32; covered.len()];
        for round in 0..ROUNDS {
            let area = covered.len() as f64 / dots.len() as f64;
            let near = Buckets::new(&dots, size, (1.1 * area.sqrt()).max(2.0));
            let owner = |(owner, k): (&mut u32, &usize)| {
                let center = [k % size[0], k / size[0]].map(|at| at as f64 + 0.5);
                let guess = (round > 0).then_some(*owner as usize);
                *owner = near.nearest(&dots, center, guess) as u32;
            };
            owners.par_iter_mut().zip(&covered).for_each(owner);
            let mut sums = vec![[0.0; 3]; dots.len()];
            for (owner, &k) in owners.iter().zip(&covered) {
                let weight = density[k] * density[k];
                let [x, y] = [k % size[0], k / size[0]].map(|at| at as f64 + 0.5);
                let sum = &mut sums[*owner as usize];
                *sum = [sum[0] + weight * x, sum[1] + weight * y, sum[2] + weight];
            }
            for (dot, [x, y, weight]) in dots.iter_mut().zip(sums) {
                if weight > 0.0 {
                    *dot = [x / weight, y / weight];
                }
            }
        }
        Some(Self(dots))
    }

    /// Leaves out groups of fewer than `least` dots that are farther than `reach` from all others.
    pub fn drop_patches(&mut self, size: [usize; 2], reach: f64, least: usize) {
        let near = neighbors::<8>(&self.0, size);
        let mut roots = Vec::from_iter(0..self.0.len());
        fn root(roots: &mut [usize], mut k: usize) -> usize {
            while roots[k] != k {
                roots[k] = roots[roots[k]];
                k = roots[k];
            }
            k
        }
        for (k, near) in near.iter().enumerate() {
            for &other in near.iter().filter(|other| **other != NONE) {
                if distance(self.0[k], self.0[other as usize]) < reach {
                    let (one, two) = (root(&mut roots, k), root(&mut roots, other as usize));
                    roots[one] = two;
                }
            }
        }
        let groups = Vec::from_iter((0..self.0.len()).map(|k| root(&mut roots, k)));
        let mut sizes = vec![0; self.0.len()];
        groups.iter().for_each(|group| sizes[*group] += 1);
        let kept = self.0.iter().zip(&groups);
        let kept = kept.filter(|(_, group)| sizes[**group] >= least);
        let kept = Vec::from_iter(kept.map(|(dot, _)| *dot));
        if kept.len() >= 4 {
            self.0 = kept;
        }
    }

    /// Adds three dots at this distance from a point, on the side of the closest dot: where nothing else is, a line needs
    /// them to get there.
    pub fn add_beside(&mut self, at: [f64; 2], radius: f64, step: f64) {
        let far = |dot: &[f64; 2]| distance(*dot, at);
        let closest = self.0.iter().min_by(|a, b| far(a).total_cmp(&far(b)));
        let [x, y] = at;
        let middle = closest.map_or(0.0, |[u, v]| libm::atan2(v - y, u - x));
        self.0.extend([-1.0, 0.0, 1.0].map(|k| {
            let angle = middle + k * step / radius;
            [x + radius * libm::cos(angle), y + radius * libm::sin(angle)]
        }));
    }
}

pub(super) fn distance([x, y]: [f64; 2], [u, v]: [f64; 2]) -> f64 {
    ((x - u) * (x - u) + (y - v) * (y - v)).sqrt()
}

/// Stands for a missing neighbor.
pub(super) const NONE: u32 = u32::MAX;

/// Dots by the square in which they are.
struct Buckets {
    columns: usize,
    rows: usize,
    side: f64,
    /// Where the dots of each square start in `dots`.
    starts: Vec<u32>,
    dots: Vec<u32>,
}

impl Buckets {
    fn new(dots: &[[f64; 2]], [width, height]: [usize; 2], side: f64) -> Self {
        let [columns, rows] = [width, height].map(|length| (length as f64 / side) as usize + 1);
        let mut found = Self {
            columns,
            rows,
            side,
            starts: vec![0; columns * rows + 1],
            dots: vec![0; dots.len()],
        };
        let squares = dots.iter().map(|dot| {
            let [column, row] = found.square(*dot);
            row * columns + column
        });
        let squares = Vec::from_iter(squares);
        for square in &squares {
            found.starts[square + 1] += 1;
        }
        for k in 0..columns * rows {
            found.starts[k + 1] += found.starts[k];
        }
        let mut next = found.starts.clone();
        for (dot, square) in squares.into_iter().enumerate() {
            found.dots[next[square] as usize] = dot as u32;
            next[square] += 1;
        }
        found
    }

    fn square(&self, [x, y]: [f64; 2]) -> [usize; 2] {
        let at = |at: f64, count: usize| ((at / self.side).max(0.0) as usize).min(count - 1);
        [at(x, self.columns), at(y, self.rows)]
    }

    /// Calls a function for all dots in the squares that are `ring` squares away. `false` if there are no
    /// such squares.
    fn each_in_ring(
        &self,
        [column, row]: [usize; 2],
        ring: usize,
        mut act: impl FnMut(u32),
    ) -> bool {
        let (left, right) = (column as i64 - ring as i64, column + ring);
        let (top, bottom) = (row as i64 - ring as i64, row + ring);
        let mut squares = |columns: std::ops::RangeInclusive<usize>, row: usize| {
            if columns.is_empty() {
                return;
            }
            let first = self.starts[row * self.columns + columns.start()] as usize;
            let last = self.starts[row * self.columns + columns.end() + 1] as usize;
            self.dots[first..last].iter().for_each(|dot| act(*dot));
        };
        let columns = left.max(0) as usize..=right.min(self.columns - 1);
        for row in top.max(0) as usize..=bottom.min(self.rows - 1) {
            if row as i64 == top || row == bottom {
                squares(columns.clone(), row);
                continue;
            }
            if left >= 0 {
                squares(left as usize..=left as usize, row);
            }
            if right < self.columns {
                squares(right..=right, row);
            }
        }
        left >= 0 || top >= 0 || right < self.columns || bottom < self.rows
    }

    fn nearest(&self, dots: &[[f64; 2]], at: [f64; 2], guess: Option<usize>) -> usize {
        let square = self.square(at);
        let mut best = guess.map_or((f64::INFINITY, 0), |k| (distance(dots[k], at), k));
        for ring in 0.. {
            if (ring as f64 - 1.0) * self.side > best.0 {
                break;
            }
            let is_left = self.each_in_ring(square, ring, |dot| {
                let distance = distance(dots[dot as usize], at);
                if distance < best.0 {
                    best = (distance, dot as usize);
                }
            });
            if !is_left {
                break;
            }
        }
        best.1
    }
}

/// The nearest dots of each dot, the nearest first. If there are fewer, the rest is [`NONE`].
pub(super) fn neighbors<const COUNT: usize>(
    dots: &[[f64; 2]],
    size: [usize; 2],
) -> Vec<[u32; COUNT]> {
    let area = size[0] as f64 * size[1] as f64 / dots.len() as f64;
    let near = Buckets::new(dots, size, 0.7 * area.sqrt() + 1.0);
    let of_dot = |(k, at): (usize, &[f64; 2])| {
        let mut found = [(f64::INFINITY, NONE); COUNT];
        let square = near.square(*at);
        for ring in 0.. {
            let (farthest, _) = found[COUNT - 1];
            if (ring as f64 - 1.0) * near.side > farthest {
                break;
            }
            let is_left = near.each_in_ring(square, ring, |dot| {
                let distance = distance(dots[dot as usize], *at);
                if dot as usize == k || distance >= found[COUNT - 1].0 {
                    return;
                }
                let place = found.partition_point(|(other, _)| *other <= distance);
                found[place..].rotate_right(1);
                found[place] = (distance, dot);
            });
            if !is_left {
                break;
            }
        }
        found.map(|(_, dot)| dot)
    };
    dots.par_iter().enumerate().map(of_dot).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    #[test]
    fn dots_are_as_dense_as_they_should_be() {
        let amount = Field::from_fn(300, 200, |x, _| Luma([if x < 150 { 0.4 } else { 0.2 }]));
        let Dots(dots) = Dots::spread(&amount, 2.0, 7).unwrap();
        let left = dots.iter().filter(|[x, _]| *x < 150.0).count() as f64;
        let expected = 150.0 * 200.0 * (0.4_f32 / (0.7124 * 2.0)).powi(2) as f64;
        assert!((left / expected - 1.0).abs() < 0.05, "{left} {expected}");
        let right = dots.len() as f64 - left;
        assert!((left / right - 4.0).abs() < 0.4, "{left} {right}");
    }

    #[test]
    fn neighbors_are_the_nearest() {
        let mut dice = Dice::new(1);
        let mut coordinate = || f64::from(dice.between(0.0, 100.0));
        let dots = Vec::from_iter((0..200).map(|_| [coordinate(), coordinate()]));
        let near = neighbors::<9>(&dots, [100, 100]);
        for (k, near) in near.iter().enumerate() {
            let mut all = Vec::from_iter((0..200).filter(|other| *other != k));
            all.sort_by(|a, b| distance(dots[*a], dots[k]).total_cmp(&distance(dots[*b], dots[k])));
            assert_eq!(near.map(|dot| dot as usize), all[..9]);
        }
    }

    #[test]
    fn small_patches_go() {
        let patch =
            |x: f64, count: usize| (0..count).map(move |k| [x + (k % 5) as f64, (k / 5) as f64]);
        let mut dots = Dots(patch(0.0, 40).chain(patch(50.0, 3)).collect());
        dots.drop_patches([60, 20], 3.0, 6);
        assert_eq!(dots.0.len(), 40);
    }
}
