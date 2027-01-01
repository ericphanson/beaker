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
    Log,
    Stump,
    Rock,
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
            Self::Log => "log",
            Self::Stump => "stump",
            Self::Rock => "rock",
        }
    }

    /// Whether the feet are flat on it, and not around it.
    pub fn is_broad(self) -> bool {
        !matches!(
            self,
            Self::Wire | Self::Bough | Self::Fence | Self::Railing | Self::Post
        )
    }
}

/// Something on which birds sit, in pixels or in any other unit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Perch {
    /// What people call it, such as "low bough". No other perch in the picture has the same name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub kind: Kind,
    /// Where the feet are, from the left end to the right one. In between, a bough can also turn back a little. A single point
    /// has room for one bird.
    #[serde(with = "pairs")]
    pub line: Vec<Point>,
    /// The height in the picture at which it stands on the ground, or at which the ground below it is. This shows how far away it
    /// is. It can be below the picture, for example for a bough in front of everything.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stands: Option<f32>,
    /// How long one meter is at the left end and at the right end, in the unit of `line` from left to right. In JSON, one number is
    /// enough if both are the same.
    #[serde(default, with = "ends", skip_serializing_if = "Option::is_none")]
    pub meter: Option<[f32; 2]>,
    /// The mass of the heaviest bird that it holds, in grams. A crow doesn't sit on a thin twig.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub holds: Option<f32>,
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

/// One number for both ends, or one for each.
mod ends {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    #[serde(untagged)]
    enum Ends {
        Same(f32),
        Two([f32; 2]),
    }

    pub fn serialize<S: Serializer>(ends: &Option<[f32; 2]>, to: S) -> Result<S::Ok, S::Error> {
        let ends = ends.map(|[left, right]| match left == right {
            true => Ends::Same(left),
            false => Ends::Two([left, right]),
        });
        ends.serialize(to)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(from: D) -> Result<Option<[f32; 2]>, D::Error> {
        let ends = Option::<Ends>::deserialize(from)?;
        Ok(ends.map(|ends| match ends {
            Ends::Same(meter) => [meter, meter],
            Ends::Two(ends) => ends,
        }))
    }
}

impl Perch {
    /// A wire that sags: a quadratic curve with these control points.
    pub fn wire(points: [Point; 3]) -> Self {
        const PIECES: u32 = 48;
        let at = |k| on_curve(&points, k as f32 / PIECES as f32);
        Self {
            name: None,
            kind: Kind::Wire,
            line: (0..=PIECES).map(at).collect(),
            stands: None,
            meter: None,
            holds: None,
            is_drawn: true,
        }
    }

    /// What it is called in a sentence: its name, or that of its kind.
    pub fn called(&self) -> &str {
        self.name.as_deref().unwrap_or(self.kind.name())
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

    /// The distance from the left end of the point on the line that is nearest to this one.
    pub fn nearest(&self, to: Point) -> f32 {
        let mut best = (f32::MAX, 0.0);
        let mut along = 0.0;
        for ends in self.line.windows(2) {
            let (piece, length) = (ends[1] - ends[0], (ends[1] - ends[0]).length());
            let part = (to - ends[0]).dot(piece.unit()).clamp(0.0, length);
            let far = (ends[0] + piece.unit() * part - to).length();
            if far < best.0 {
                best = (far, along + part);
            }
            along += length;
        }
        best.1
    }

    /// How long one meter is at this distance from the left end.
    pub fn meter_at(&self, along: f32) -> Option<f32> {
        let [left, right] = self.meter?;
        let part = match self.length() {
            0.0 => 0.0,
            length => (along / length).clamp(0.0, 1.0),
        };
        Some(left + (right - left) * part)
    }

    /// The same in other units. `to` gives the new place of a point.
    pub fn mapped(&self, to: impl Fn(Point) -> Point) -> Self {
        let wide = |x: f32| to(Point::new(x, 0.0)).x - to(Point::default()).x;
        Self {
            name: self.name.clone(),
            line: self.line.iter().map(|at| to(*at)).collect(),
            stands: self.stands.map(|y| to(Point::new(0.0, y)).y),
            meter: self.meter.map(|ends| ends.map(wide)),
            ..*self
        }
    }

    /// The part of it from `left` to `right`. `None` if nothing is there.
    pub fn between(&self, left: f32, right: f32) -> Option<Self> {
        let is_in = |at: &Point| (left..=right).contains(&at.x);
        // Points with their distances from the left end.
        let mut part = Vec::new();
        let first = self.line.first().filter(|at| is_in(at));
        part.extend(first.map(|at| (*at, 0.0)));
        let mut along = 0.0;
        for ends in self.line.windows(2) {
            let [from, to] = [ends[0], ends[1]];
            let length = (to - from).length();
            let cuts = [left, right].map(|x| (x - from.x) / (to.x - from.x));
            let mut cuts = Vec::from_iter(cuts.into_iter().filter(|cut| *cut > 0.0 && *cut < 1.0));
            cuts.sort_by(f32::total_cmp);
            let cuts = cuts.into_iter();
            part.extend(cuts.map(|cut| (from + (to - from) * cut, along + cut * length)));
            along += length;
            part.extend(Some(to).filter(is_in).map(|to| (to, along)));
        }
        let ends = [part.first()?.1, part.last()?.1];
        let meter = self
            .meter
            .map(|_| ends.map(|along| self.meter_at(along).unwrap_or_default()));
        let line = part.into_iter().map(|(at, _)| at).collect();
        Some(Self {
            name: self.name.clone(),
            line,
            meter,
            ..*self
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn perch(line: &[(f32, f32)]) -> Perch {
        Perch {
            name: None,
            kind: Kind::Wall,
            line: line.iter().map(|(x, y)| Point::new(*x, *y)).collect(),
            stands: Some(12.0),
            meter: None,
            holds: None,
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
        for (x, y, along) in [(-3.0, 0.0, 0.0), (4.0, 7.0, 8.0), (3.0, 99.0, 11.0)] {
            assert_eq!(corner.nearest(Point::new(x, y)), along);
        }
        let post = perch(&[(2.0, 1.0)]);
        assert_eq!((post.length(), post.at(0.5)), (0.0, Point::new(2.0, 1.0)));
        assert_eq!(post.nearest(Point::new(5.0, 5.0)), 0.0);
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
    fn a_roof_is_smaller_where_it_is_farther_away() {
        let mut roof = perch(&[(0.0, 0.0), (10.0, 0.0)]);
        assert_eq!(roof.meter_at(5.0), None);
        roof.meter = Some([1.0, 2.0]);
        let meters = [-1.0, 0.0, 5.0, 10.0, 11.0].map(|along| roof.meter_at(along).unwrap());
        assert_eq!(meters, [1.0, 1.0, 1.5, 2.0, 2.0]);
        assert_eq!(roof.between(2.0, 4.0).unwrap().meter, Some([1.2, 1.4]));
        let larger = roof.mapped(|at| Point::new(3.0 * at.x + 7.0, 5.0 * at.y));
        assert_eq!(larger.meter, Some([3.0, 6.0]));
        let text = serde_json::to_string(&roof).unwrap();
        assert!(text.contains(r#""meter":[1.0,2.0]"#), "{text}");
        assert_eq!(serde_json::from_str::<Perch>(&text).unwrap(), roof);
    }

    #[test]
    fn a_perch_can_be_written_down() {
        let text = r#"{"name":"old bench","kind":"bench","line":[[0.125,0.75],[0.25,0.75]],"stands":0.875,"meter":0.25,"holds":700.0}"#;
        let bench: Perch = serde_json::from_str(text).unwrap();
        assert_eq!((bench.kind, bench.stands), (Kind::Bench, Some(0.875)));
        assert_eq!(bench.called(), "old bench");
        assert_eq!(
            (bench.meter, bench.holds),
            (Some([0.25, 0.25]), Some(700.0))
        );
        assert_eq!(
            bench.line,
            [Point::new(0.125, 0.75), Point::new(0.25, 0.75)]
        );
        assert_eq!(serde_json::to_string(&bench).unwrap(), text);
        let typo = serde_json::from_str::<Perch>(&text.replace("holds", "hold")).unwrap_err();
        assert!(typo.to_string().contains("unknown field `hold`"), "{typo}");
    }
}
