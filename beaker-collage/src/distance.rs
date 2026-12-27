//! Distances to the edge of a shape.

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
    let mut squares = Vec::from_iter(is_in.map(|is_in| if is_in { 0.0 } else { FAR }));
    squared_distances(&mut squares, columns);
    // The edge lies between two pixels, half a pixel from the center of each.
    for square in &mut squares {
        *square = (square.sqrt() - 0.5).max(0.0);
    }
    squares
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

/// Replaces each value by the least sum of a value and the squared distance to it, in linear time
/// (Felzenszwalb and Huttenlocher, "Distance Transforms of Sampled Functions").
fn squared_distances(values: &mut [f32], columns: usize) {
    if values.is_empty() {
        return;
    }
    let rows = values.len() / columns;
    let mut line = Line::new(columns.max(rows));
    // Several columns at a time, because walking down a wide picture is slow.
    const BLOCK: usize = 16;
    let mut block = vec![0.0; rows * BLOCK];
    for first in (0..columns).step_by(BLOCK) {
        let width = BLOCK.min(columns - first);
        for (y, row) in values.chunks_exact(columns).enumerate() {
            for (k, value) in row[first..first + width].iter().enumerate() {
                block[k * rows + y] = *value;
            }
        }
        for column in block.chunks_exact_mut(rows).take(width) {
            line.transform(column);
        }
        for (y, row) in values.chunks_exact_mut(columns).enumerate() {
            for (k, value) in row[first..first + width].iter_mut().enumerate() {
                *value = block[k * rows + y];
            }
        }
    }
    for row in values.chunks_exact_mut(columns) {
        line.transform(row);
    }
}

/// Memory for the transform of one row or column.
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
    fn a_picture_without_an_edge_is_far_from_one() {
        assert!(signed_distances(&[false; 12], 4).iter().all(|d| *d > 1e5));
        assert!(signed_distances(&[true; 12], 4).iter().all(|d| *d < -1e5));
        assert!(signed_distances(&[], 4).is_empty());
    }
}
