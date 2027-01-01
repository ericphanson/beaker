//! Lines on which birds can sit, such as wires.

use crate::geometry::{on_curve, Point};

/// Something on which birds sit, in pixels or in any other unit.
#[derive(Debug, Clone, PartialEq)]
pub struct Perch {
    /// Where the feet are, from the left end to the right one. In between, a bough can also turn back a little. A single point
    /// has room for one bird.
    pub line: Vec<Point>,
}

impl Perch {
    /// A wire that sags: a quadratic curve with these control points.
    pub fn wire(points: [Point; 3]) -> Self {
        const PIECES: u32 = 48;
        let at = |k| on_curve(&points, k as f32 / PIECES as f32);
        Self {
            line: (0..=PIECES).map(at).collect(),
        }
    }

    pub fn length(&self) -> f32 {
        let pieces = self.line.windows(2);
        pieces.map(|ends| (ends[1] - ends[0]).length()).sum()
    }

    /// The point at this distance from the left end, along the line. What is beyond an end counts as the end.
    pub fn at(&self, mut along: f32) -> Point {
        for ends in self.line.windows(2) {
            let piece = ends[1] - ends[0];
            let length = piece.length();
            if along < length {
                return ends[0] + piece * (along / length).max(0.0);
            }
            along -= length;
        }
        self.line.last().copied().unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_distance_along_a_line_is_a_point_on_it() {
        let corner = Perch {
            line: [(0.0, 0.0), (3.0, 4.0), (3.0, 10.0)]
                .map(|(x, y)| Point::new(x, y))
                .into(),
        };
        assert_eq!(corner.length(), 11.0);
        for (along, x, y) in [
            (-1.0, 0.0, 0.0),
            (2.5, 1.5, 2.0),
            (7.0, 3.0, 6.0),
            (99.0, 3.0, 10.0),
        ] {
            assert!(
                (corner.at(along) - Point::new(x, y)).length() < 1e-5,
                "{along}"
            );
        }
        let post = Perch {
            line: vec![Point::new(2.0, 1.0)],
        };
        assert_eq!((post.length(), post.at(0.5)), (0.0, Point::new(2.0, 1.0)));
    }
}
