//! How a mesh moves, as a few shapes. The vertices of a bird don't go their own ways: where all of them are at a moment is nearly the
//! sum of a few shapes, each times a number for this moment. The shapes are the same all the time, so that only these numbers have to
//! be stored for each moment: about 20 instead of more than 1,000. This is a principal component analysis, in which the first three
//! shapes are given: a constant and the two coordinates of each vertex in its picture. With these alone, the whole picture can be
//! anywhere, and turned and stretched in any way.

use beaker_collage::geometry::Point;
use rayon::prelude::*;

/// Coordinates in a picture are whole numbers, and the whole picture has so many.
pub(super) const GRID: i32 = 4096;
/// At most so many shapes, as a graphics card takes 16 lists of four numbers for each vertex.
const MOST: usize = 56;
/// A shape may be wrong by this much because it has whole numbers, in the unit of the points.
const ROUGH: f64 = 0.06;

/// Vertices, one of their coordinates or their opacities at a moment.
pub(super) type Row = Vec<f32>;

pub(super) struct Shapes {
    /// A whole number for each vertex. The first three shapes are the given ones.
    pub numbers: Vec<Vec<i32>>,
    /// Each shape has to be divided by 2 to the power of this.
    pub bits: Vec<u32>,
    /// The same as fractions.
    shapes: Vec<Row>,
    /// Makes the shares from the products with all shapes.
    inverse: Vec<Vec<f64>>,
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    let pairs = a.iter().zip(b);
    pairs.map(|(a, b)| f64::from(*a) * f64::from(*b)).sum()
}

fn take_away(row: &mut [f32], shape: &[f32]) {
    let share = dot(row, shape) as f32;
    for (value, shape) in row.iter_mut().zip(shape) {
        *value -= share * shape;
    }
}

/// Makes its length 1. `None` if it has none.
fn unit(mut row: Row) -> Option<Row> {
    let length = dot(&row, &row).sqrt();
    (length > 1e-9).then(|| {
        for value in &mut row {
            *value = (f64::from(*value) / length) as f32;
        }
        row
    })
}

pub(super) fn largest(row: &[f32]) -> f32 {
    row.iter().fold(0.0, |most, value| most.max(value.abs()))
}

/// Looks for the shapes of a mesh, one at a time, because all of them can take seconds.
pub(super) struct Search {
    places: Vec<Point>,
    /// What the shapes so far leave of each row.
    rows: Vec<Row>,
    /// The shapes so far, each with a length of 1 and without any part of the others.
    units: Vec<Row>,
    /// Those after the first three, and how far a vertex goes because of them.
    found: Vec<(Row, f64)>,
}

impl Search {
    pub fn new(places: &[Point], mut rows: Vec<Row>) -> Self {
        let given = [
            vec![1.0; places.len()],
            Vec::from_iter(places.iter().map(|p| p.x)),
            Vec::from_iter(places.iter().map(|p| p.y)),
        ];
        let mut units: Vec<Row> = Vec::new();
        for mut row in given {
            units.iter().for_each(|unit| take_away(&mut row, unit));
            units.extend(unit(row));
        }
        rows.par_iter_mut()
            .for_each(|row| units.iter().for_each(|unit| take_away(row, unit)));
        Self {
            places: places.to_vec(),
            rows,
            units,
            found: Vec::new(),
        }
    }

    /// Finds the next shape. `false` if none is needed, because the rows are sums of the others, except for at most `close` at a
    /// vertex.
    pub fn go_on(&mut self, close: f32) -> bool {
        /// More don't make a shape better, because what is left goes into the next ones.
        const ROUNDS: usize = 3;
        let (rows, units, count) = (&mut self.rows, &mut self.units, self.places.len());
        if self.found.len() == MOST {
            return false;
        }
        let most = Vec::from_par_iter(rows.par_iter().map(|row| largest(row)));
        let worst = (0..rows.len()).max_by(|&a, &b| most[a].total_cmp(&most[b]));
        let worst = worst.filter(|&worst| most[worst] > close);
        let Some(mut shape) = worst.and_then(|worst| unit(rows[worst].clone())) else {
            return false;
        };
        for _ in 0..ROUNDS {
            // In the same groups on every computer, so that the sum is the same.
            let sums = rows.par_chunks(32).map(|rows| {
                let mut sum = vec![0.0; count];
                for row in rows {
                    let share = dot(row, &shape) as f32;
                    for (sum, value) in sum.iter_mut().zip(row) {
                        *sum += share * value;
                    }
                }
                sum
            });
            let mut next = vec![0.0; count];
            for sum in Vec::from_par_iter(sums) {
                for (next, sum) in next.iter_mut().zip(sum) {
                    *next += sum;
                }
            }
            units.iter().for_each(|unit| take_away(&mut next, unit));
            let Some(next) = unit(next) else { break };
            shape = next;
        }
        let goes = rows.par_iter().map(|row| dot(row, &shape).abs());
        let goes = Vec::from_par_iter(goes).into_iter().fold(0.0, f64::max);
        rows.par_iter_mut().for_each(|row| take_away(row, &shape));
        let size = largest(&shape);
        let scaled = Vec::from_iter(shape.iter().map(|value| value / size));
        self.found.push((scaled, goes * f64::from(size)));
        units.push(shape);
        true
    }

    /// About how much of it is done, from 0 to 1. Nobody knows how many shapes there will be, but most birds need about 10.
    pub fn share(&self) -> f32 {
        let found = self.found.len() as f32;
        found / (found + 10.0)
    }

    pub fn shapes(self) -> Shapes {
        let (places, count) = (&self.places, self.places.len());
        let whole = |value: f32| (value * GRID as f32).round() as i32;
        let mut numbers = vec![
            vec![1; count],
            Vec::from_iter(places.iter().map(|p| whole(p.x))),
            Vec::from_iter(places.iter().map(|p| whole(p.y))),
        ];
        let mut bits = vec![0, GRID.ilog2(), GRID.ilog2()];
        for (shape, goes) in self.found {
            let steps = (1..14).find(|bits| goes / f64::from(2 << bits) <= ROUGH);
            let steps = steps.unwrap_or(14);
            let scale = (1 << steps) as f32;
            let shape = shape.iter().map(|value| (value * scale).round() as i32);
            numbers.push(shape.collect());
            bits.push(steps);
        }
        let shapes = numbers.iter().zip(&bits).map(|(numbers, bits)| {
            let scale = (1 << bits) as f32;
            Row::from_iter(numbers.iter().map(|number| *number as f32 / scale))
        });
        let shapes = Vec::from_iter(shapes);
        let products = shapes
            .iter()
            .map(|a| Vec::from_iter(shapes.iter().map(|b| dot(a, b))));
        Shapes {
            numbers,
            bits,
            inverse: inverse(products.collect()),
            shapes,
        }
    }
}

impl Shapes {
    /// How much of each shape is in a row, and how far their sum is from it at most.
    pub fn shares(&self, row: &[f32]) -> (Vec<f32>, f32) {
        let products = Vec::from_iter(self.shapes.iter().map(|shape| dot(row, shape)));
        let shares = self.inverse.iter().map(|line| {
            let pairs = line.iter().zip(&products);
            pairs.map(|(a, b)| a * b).sum::<f64>() as f32
        });
        let shares = Vec::from_iter(shares);
        let mut rest = self.sum(&shares);
        for (rest, value) in rest.iter_mut().zip(row) {
            *rest -= value;
        }
        (shares, largest(&rest))
    }

    pub fn sum(&self, shares: &[f32]) -> Row {
        let mut sum = vec![0.0; self.shapes[0].len()];
        for (share, shape) in shares.iter().zip(&self.shapes) {
            for (sum, value) in sum.iter_mut().zip(shape) {
                *sum += share * value;
            }
        }
        sum
    }
}

/// Gauss-Jordan elimination. A shape that is the sum of others, such as in a mesh without a width, gets no share.
fn inverse(mut left: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let count = left.len();
    let mut right = vec![vec![0.0; count]; count];
    for (k, row) in right.iter_mut().enumerate() {
        row[k] = 1.0;
    }
    let least = 1e-9 * (0..count).map(|k| left[k][k]).fold(0.0, f64::max);
    for k in 0..count {
        let pivot = left[k][k];
        if pivot.abs() <= least {
            for row in 0..count {
                left[row][k] = 0.0;
                right[row][k] = 0.0;
            }
            left[k] = vec![0.0; count];
            right[k] = vec![0.0; count];
            continue;
        }
        for value in left[k].iter_mut().chain(&mut right[k]) {
            *value /= pivot;
        }
        let (first, second) = (left[k].clone(), right[k].clone());
        for row in (0..count).filter(|row| *row != k) {
            let share = left[row][k];
            if share == 0.0 {
                continue;
            }
            for (value, first) in left[row].iter_mut().zip(&first) {
                *value -= share * first;
            }
            for (value, second) in right[row].iter_mut().zip(&second) {
                *value -= share * second;
            }
        }
    }
    right
}
