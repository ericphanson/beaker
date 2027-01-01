//! Places in a picture where birds can sit or stand above the ground, such as wires, walls and boughs.

use serde::{Deserialize, Serialize};

use crate::geometry::{on_curve, Point};

/// What a bird sits on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Wire,
    Bough,
    Fence,
    Railing,
    /// Also other things on which there is room for one bird, such as an antenna.
    Post,
    Bench,
    Wall,
    Bridge,
    Roof,
}

impl Kind {
    /// Its name in a sentence.
    pub fn name(self) -> &'static str {
        match self {
            Self::Wire => "wire",
            Self::Bough => "bough",
            Self::Fence => "fence",
            Self::Railing => "railing",
            Self::Post => "post",
            Self::Bench => "bench",
            Self::Wall => "wall",
            Self::Bridge => "bridge",
            Self::Roof => "roof",
        }
    }

    /// Whether the feet are flat on it, and not around it.
    pub fn is_broad(self) -> bool {
        matches!(self, Self::Bench | Self::Wall | Self::Bridge | Self::Roof)
    }
}

/// Something on which birds sit, in pixels or in any other unit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Perch {
    pub kind: Kind,
    /// Where the feet are, from the left end to the right one. In between, a bough can also turn back a little. A single point
    /// has room for one bird.
    #[serde(with = "pairs")]
    pub line: Vec<Point>,
    /// The height in the picture at which it stands on the ground, or at which the ground below it is. This shows how far away it
    /// is. It can be below the picture, for example for a bough in front of everything.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stands: Option<f32>,
    /// It isn't in the picture, so beaker draws it.
    #[serde(default, rename = "drawn", skip_serializing_if = "is_false")]
    pub is_drawn: bool,
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_false(it: &bool) -> bool {
    !it
}

/// A line as a list of pairs, `[[x, y], …]`.
mod pairs {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    use super::Point;

    pub fn serialize<S: Serializer>(line: &[Point], to: S) -> Result<S::Ok, S::Error> {
        let pairs = line.iter().map(|at| [at.x, at.y]);
        Vec::from_iter(pairs).serialize(to)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(from: D) -> Result<Vec<Point>, D::Error> {
        let pairs = Vec::<[f32; 2]>::deserialize(from)?;
        Ok(pairs.into_iter().map(|[x, y]| Point::new(x, y)).collect())
    }
}

impl Perch {
    /// A wire that sags: a quadratic curve with these control points.
    pub fn wire(points: [Point; 3]) -> Self {
        const PIECES: u32 = 48;
        let at = |k| on_curve(&points, k as f32 / PIECES as f32);
        Self {
            kind: Kind::Wire,
            line: (0..=PIECES).map(at).collect(),
            stands: None,
            is_drawn: true,
        }
    }

    pub fn length(&self) -> f32 {
        let pieces = self.line.windows(2);
        pieces.map(|ends| (ends[1] - ends[0]).length()).sum()
    }

    /// Whether there is room for only one bird, as on the top of a post.
    pub fn is_point(&self) -> bool {
        self.line.len() < 2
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

    /// The same in other units. `to` gives the new place of a point.
    pub fn mapped(&self, to: impl Fn(Point) -> Point) -> Self {
        Self {
            line: self.line.iter().map(|at| to(*at)).collect(),
            stands: self.stands.map(|y| to(Point::new(0.0, y)).y),
            ..*self
        }
    }

    /// The part of it from `left` to `right`. `None` if nothing is there.
    pub fn between(&self, left: f32, right: f32) -> Option<Self> {
        let is_in = |at: &Point| (left..=right).contains(&at.x);
        let mut line = Vec::new();
        line.extend(self.line.first().filter(|at| is_in(at)));
        for ends in self.line.windows(2) {
            let [from, to] = [ends[0], ends[1]];
            let along = |x: f32| (x - from.x) / (to.x - from.x);
            let cuts = [left, right].map(along);
            let mut cuts = Vec::from_iter(cuts.into_iter().filter(|cut| *cut > 0.0 && *cut < 1.0));
            cuts.sort_by(f32::total_cmp);
            line.extend(cuts.into_iter().map(|cut| from + (to - from) * cut));
            line.extend(Some(to).filter(is_in));
        }
        (!line.is_empty()).then_some(Self { line, ..*self })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn perch(line: &[(f32, f32)]) -> Perch {
        Perch {
            kind: Kind::Wall,
            line: line.iter().map(|(x, y)| Point::new(*x, *y)).collect(),
            stands: Some(12.0),
            is_drawn: false,
        }
    }

    #[test]
    fn a_distance_along_a_line_is_a_point_on_it() {
        let corner = perch(&[(0.0, 0.0), (3.0, 4.0), (3.0, 10.0)]);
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
        let post = perch(&[(2.0, 1.0)]);
        assert_eq!((post.length(), post.at(0.5)), (0.0, Point::new(2.0, 1.0)));
    }

    #[test]
    fn a_part_of_a_line_ends_at_the_edges() {
        let line = perch(&[(0.0, 0.0), (4.0, 4.0), (10.0, 4.0)]);
        let part = line.between(2.0, 7.0).unwrap();
        assert_eq!(part, perch(&[(2.0, 2.0), (4.0, 4.0), (7.0, 4.0)]));
        assert_eq!(line.between(0.0, 10.0).unwrap(), line);
        assert_eq!(
            line.between(5.0, 6.0),
            Some(perch(&[(5.0, 4.0), (6.0, 4.0)]))
        );
        assert_eq!(line.between(11.0, 12.0), None);
        let larger = part.mapped(|at| Point::new(10.0 * at.x, 2.0 * at.y));
        assert_eq!(
            (larger.line[0], larger.stands),
            (Point::new(20.0, 4.0), Some(24.0))
        );
    }

    #[test]
    fn a_perch_can_be_written_down() {
        let text = r#"{"kind":"bench","line":[[0.125,0.75],[0.25,0.75]],"stands":0.875}"#;
        let bench: Perch = serde_json::from_str(text).unwrap();
        assert_eq!((bench.kind, bench.stands), (Kind::Bench, Some(0.875)));
        assert_eq!(
            bench.line,
            [Point::new(0.125, 0.75), Point::new(0.25, 0.75)]
        );
        assert_eq!(serde_json::to_string(&bench).unwrap(), text);
    }
}
