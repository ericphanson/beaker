//! Distances to the edge of a shape.

use std::ops::Range;

const FAR: f32 = 1e12;

/// For each pixel its distance to the edge of a shape, negative inside, in pixels. `is_in` has one
/// entry per pixel, row by row.
pub(crate) fn signed_distances(is_in: &[bool], columns: usize) -> Vec<f32> {
    let outside = distances(is_in.iter().copied(), columns);
    let inside = distances(is_in.iter().map(|is_in| !is_in), columns);
    outside
        .iter()
        .zip(&inside)
        .map(|(out, inner)| out - inner)
        .collect()
}

/// For each pixel its distance to the edge of a shape, or 0 inside.
pub(crate) fn distances(is_in: impl Iterator<Item = bool>, columns: usize) -> Vec<f32> {
    if columns == 0 {
        return Vec::new();
    }
    let mut squares = squares_in_columns(is_in, columns);
    finish_squares(&mut squares, columns);
    for square in &mut squares {
        *square = from_square(*square);
    }
    squares
}

/// The distance to the edge that belongs to the squared distance to the nearest pixel of the shape. The edge lies between
/// two pixels, half a pixel from the center of each.
pub(crate) fn from_square(square: f32) -> f32 {
    (square.sqrt() - 0.5).max(0.0)
}

/// The mean over 3 x 3 pixels, which hides that the distances were measured from whole pixels.
pub(crate) fn smoothed(values: Vec<f32>, columns: usize) -> Vec<f32> {
    let mean = |values: &[f32], step: usize| {
        let count = values.len();
        let around = |k: usize| {
            let (before, after) = (k.saturating_sub(step), (k + step).min(count - 1));
            (values[before] + values[k] + values[after]) / 3.0
        };
        Vec::from_iter((0..count).map(around))
    };
    mean(&mean(&values, 1), columns)
}

/// For each pixel the squared distance to the nearest pixel of the shape in the same column.
pub(crate) fn squares_in_columns(is_in: impl Iterator<Item = bool>, columns: usize) -> Vec<f32> {
    let mut values = Vec::from_iter(is_in.map(|is_in| if is_in { 0.0 } else { FAR }));
    let rows = values.len() / columns;
    // Whole rows at a time, first from the top to the bottom, and then back.
    let step = |values: &mut [f32], [from, to]: [usize; 2]| {
        let (low, high) = values.split_at_mut(from.max(to) * columns);
        let (before, row) = match from < to {
            true => (&low[from * columns..], high),
            false => (&*high, &mut low[to * columns..]),
        };
        for (value, before) in row[..columns].iter_mut().zip(before) {
            *value = lesser(*value, before + 1.0);
        }
    };
    (1..rows).for_each(|y| step(&mut values, [y - 1, y]));
    (1..rows).rev().for_each(|y| step(&mut values, [y, y - 1]));
    for value in &mut values {
        *value = lesser(*value * *value, FAR);
    }
    values
}

/// The squared distances that [`finish_squares`] finds, for some of the columns. They are found by comparing each pixel with
/// those beside it, farther and farther away. This is as fast if no pixel is far from the shape, and it can stop early.
pub(crate) struct Nearest {
    /// For each pixel in these columns, row by row. Those up to the square of the distance so far are right, and others are
    /// at least that large.
    pub squares: Vec<f32>,
    wide: usize,
    /// The distances within each column. On both sides of a row, there is empty space for one pixel more than it has.
    rows: Vec<f32>,
    columns: usize,
    /// Where the first pixel is that matters, in a row with this space.
    first: usize,
    /// How far away the next pixels are.
    apart: usize,
}

impl Nearest {
    /// `squares` are those within each column.
    pub(crate) fn new(squares: &[f32], columns: usize, shown: Range<usize>) -> Self {
        let (high, space) = (squares.len() / columns, columns + 1);
        let mut rows = vec![FAR; high * (columns + 2 * space)];
        let mut nearest = Vec::with_capacity(high * shown.len());
        let padded = rows.chunks_exact_mut(columns + 2 * space);
        for (from, to) in squares.chunks_exact(columns).zip(padded) {
            to[space..space + columns].copy_from_slice(from);
            nearest.extend_from_slice(&from[shown.clone()]);
        }
        Self {
            squares: nearest,
            wide: shown.len(),
            rows,
            columns,
            first: space + shown.start,
            apart: 1,
        }
    }

    /// Compares each pixel also with those up to this far away.
    pub(crate) fn widen(&mut self, farthest: usize) {
        let (wide, first) = (self.wide, self.first);
        // Two steps at once, because most of the time goes into reading and writing the result.
        let steps = (self.apart..=farthest.min(self.columns)).step_by(2);
        let rows = self.rows.chunks_exact(3 * self.columns + 2);
        for (row, nearest) in rows.zip(self.squares.chunks_exact_mut(wide)) {
            for apart in steps.clone() {
                let [one, two] = [apart, apart + 1].map(|apart| (apart * apart) as f32);
                // Then those that are left are too far away.
                if nearest.iter().all(|square| *square <= one) {
                    break;
                }
                let at = |first: usize| &row[first..first + wide];
                let (before, after) = (at(first - apart), at(first + apart));
                let (before_it, after_it) = (at(first - apart - 1), at(first + apart + 1));
                for (k, nearest) in nearest.iter_mut().enumerate() {
                    let beside = lesser(before[k], after[k]) + one;
                    let beyond = lesser(before_it[k], after_it[k]) + two;
                    *nearest = lesser(*nearest, lesser(beside, beyond));
                }
            }
        }
        self.apart = farthest.max(self.apart) + 1;
    }
}

/// Turns squared distances within each column into those to the nearest pixel of the whole shape: each value becomes the
/// least sum of a value in its row and the squared distance to it, in linear time (Felzenszwalb and Huttenlocher, "Distance
/// Transforms of Sampled Functions").
fn finish_squares(squares: &mut [f32], columns: usize) {
    let mut line = Line::new(columns);
    for row in squares.chunks_exact_mut(columns) {
        line.transform(row);
    }
}

/// Unlike `f32::min`, this is a single instruction, because it doesn't care about NaN.
fn lesser(a: f32, b: f32) -> f32 {
    if b < a {
        b
    } else {
        a
    }
}

/// Memory for the transform of one row.
struct Line {
    before: Vec<f32>,
    /// The parabolas that are lowest somewhere, and from where on each of them is.
    lowest: Vec<usize>,
    from: Vec<f32>,
}

impl Line {
    fn new(length: usize) -> Self {
        Self {
            before: vec![0.0; length],
            lowest: vec![0; length],
            from: vec![0.0; length],
        }
    }

    fn transform(&mut self, values: &mut [f32]) {
        let before = &mut self.before[..values.len()];
        before.copy_from_slice(values);
        let mut count = 0;
        for (q, value) in before.iter().enumerate() {
            if *value >= FAR {
                continue;
            }
            let mut from = f32::NEG_INFINITY;
            while count > 0 {
                let p = self.lowest[count - 1];
                let (a, b) = (p as f32, q as f32);
                from = ((value - before[p]) / (b - a) + a + b) / 2.0;
                if from > self.from[count - 1] {
                    break;
                }
                count -= 1;
                from = f32::NEG_INFINITY;
            }
            (self.lowest[count], self.from[count]) = (q, from);
            count += 1;
        }
        if count == 0 {
            return;
        }
        let mut k = 0;
        for (q, value) in values.iter_mut().enumerate() {
            while k + 1 < count && self.from[k + 1] < q as f32 {
                k += 1;
            }
            let apart = q as f32 - self.lowest[k] as f32;
            *value = apart * apart + before[self.lowest[k]];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distances_match_the_definition() {
        let (columns, rows) = (37, 23);
        let inside = |x: usize, y: usize| (x * 7 + y * 13) % 31 < 3 || (x > 20 && y > 12);
        let is_in = Vec::from_iter((0..columns * rows).map(|k| inside(k % columns, k / columns)));
        let found = signed_distances(&is_in, columns);
        for (k, distance) in found.iter().enumerate() {
            let others = (0..is_in.len()).filter(|&other| is_in[other] != is_in[k]);
            let square = |other: usize| {
                let across = (k % columns).abs_diff(other % columns);
                let down = (k / columns).abs_diff(other / columns);
                across * across + down * down
            };
            let least = (others.map(square).min().unwrap() as f32).sqrt() - 0.5;
            let expected = if is_in[k] { -least } else { least };
            assert!(
                (distance - expected).abs() < 1e-3,
                "{k}: {distance}, {expected}"
            );
        }
    }

    #[test]
    fn looking_farther_and_farther_finds_the_same() {
        let (columns, rows) = (37, 23);
        for every in [7, 50, 400, 10_000] {
            let is_in = (0..columns * rows).map(|k| (k * k + 11) % every == 0);
            let in_columns = squares_in_columns(is_in, columns);
            let mut all = in_columns.clone();
            finish_squares(&mut all, columns);
            let shown = 5..31;
            let wanted = all
                .chunks_exact(columns)
                .flat_map(|row| &row[shown.clone()]);
            let wanted = Vec::from_iter(wanted.copied());
            let mut nearest = Nearest::new(&in_columns, columns, shown);
            for farthest in [3, 4, 11] {
                nearest.widen(farthest);
                let least = (farthest * farthest) as f32;
                for (found, wanted) in nearest.squares.iter().zip(&wanted) {
                    let is_far = *found >= least && *wanted >= least;
                    assert!(found == wanted || is_far, "{found}, {wanted}");
                }
            }
            nearest.widen(columns);
            assert_eq!(nearest.squares, wanted);
        }
    }

    #[test]
    fn a_picture_without_an_edge_is_far_from_one() {
        assert!(signed_distances(&[false; 12], 4).iter().all(|d| *d > 1e5));
        assert!(signed_distances(&[true; 12], 4).iter().all(|d| *d < -1e5));
        assert!(signed_distances(&[], 4).is_empty());
    }
}
