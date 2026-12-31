//! More that can be known about a bird in a photo: from where it is seen, what it touches, what it does, where the light comes
//! from, and which part of the picture shows which part of the bird. No model has to know any of it, so everything that uses
//! it needs something else to do without it.

use serde::{Deserialize, Serialize};

use crate::geometry::{Point, Rect};

fn certain() -> f32 {
    1.0
}

/// From where the photo shows the bird.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct View {
    /// From -1 for a bird that is seen from behind, over 0 for one from the side, to 1 for one that points at the camera.
    pub toward: f32,
    /// From -1 if only the belly shows, over 0 for a level view, to 1 if only the back shows.
    pub above: f32,
    #[serde(default = "certain")]
    pub confidence: f32,
}

/// How a bird touches the water or what it stands on.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Contact {
    pub kind: ContactKind,
    /// The two ends of the water line on the bird, or of the edge on which it stands or clings, in pixels of its picture. They
    /// can be outside of it, and the line can have any slope.
    #[serde(default, with = "ends")]
    pub line: Option<[Point; 2]>,
    #[serde(default = "certain")]
    pub confidence: f32,
}

/// Points of a line are pairs of numbers in files.
mod ends {
    use super::{Deserialize, Point, Serialize};
    use serde::{Deserializer, Serializer};

    pub fn serialize<S: Serializer>(line: &Option<[Point; 2]>, to: S) -> Result<S::Ok, S::Error> {
        line.map(|line| line.map(|end| [end.x, end.y]))
            .serialize(to)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(from: D) -> Result<Option<[Point; 2]>, D::Error> {
        let line = Option::<[[f32; 2]; 2]>::deserialize(from)?;
        Ok(line.map(|line| line.map(|[x, y]| Point::new(x, y))))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContactKind {
    Swimming,
    /// It stands in water.
    Wading,
    /// On the ground, a branch or anything else.
    Standing,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Activity {
    pub kind: ActivityKind,
    #[serde(default = "certain")]
    pub confidence: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActivityKind {
    Resting,
    /// Its bill is open.
    Singing,
    Eating,
    /// It has something in its bill or its feet.
    Carrying,
    Preening,
    Sleeping,
    TakingOff,
    Landing,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Light {
    /// The direction in the picture from which the light comes, in degrees like [`About::head_angle`](crate::About). `None`
    /// if it comes from the camera or from behind the bird. It means little if the light is soft.
    #[serde(default)]
    pub from: Option<f32>,
    /// From -1 if it comes from behind the bird to 1 if it comes from the camera.
    pub toward: f32,
    /// From 0 for an overcast sky to 1 for hard shadows.
    pub hardness: f32,
    #[serde(default = "certain")]
    pub confidence: f32,
}

/// A small map of the parts of a bird.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Parts {
    /// The part of the picture that the map covers, in pixels.
    pub area: Rect,
    pub columns: usize,
    /// Row by row, a position in [`BodyPart::ALL`] for each cell. Other numbers are not the bird.
    pub cells: Vec<u8>,
    #[serde(default = "certain")]
    pub confidence: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BodyPart {
    /// With the bill.
    Head,
    Body,
    NearWing,
    FarWing,
    Tail,
    Legs,
}

impl BodyPart {
    /// In the order of the numbers in [`Parts::cells`].
    pub const ALL: [Self; 6] = [
        Self::Head,
        Self::Body,
        Self::NearWing,
        Self::FarWing,
        Self::Tail,
        Self::Legs,
    ];
}

impl Parts {
    /// The part at a point of the picture.
    pub fn at(&self, point: Point) -> Option<BodyPart> {
        let size = self.area.size();
        let x = (point.x - self.area.left) / size.x;
        let y = (point.y - self.area.top) / size.y;
        if !(0.0..1.0).contains(&x) || !(0.0..1.0).contains(&y) || self.columns == 0 {
            return None;
        }
        let rows = self.cells.len() / self.columns;
        let (column, row) = (x * self.columns as f32, y * rows as f32);
        let cell = row as usize * self.columns + column as usize;
        BodyPart::ALL
            .get(usize::from(*self.cells.get(cell)?))
            .copied()
    }
}

/// What is known about a species, and not about a single bird.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Traits {
    /// In grams.
    pub mass: Option<f32>,
    /// The length of the folded wing, in millimeters.
    pub wing: Option<f32>,
    pub lifestyle: Option<Lifestyle>,
}

/// Where a bird spends most of its time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Lifestyle {
    /// In the air.
    Aerial,
    /// On the ground.
    Terrestrial,
    /// On branches and other perches.
    Insessorial,
    /// On the water.
    Aquatic,
    /// In several of these places.
    Generalist,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_map_says_which_part_is_where() {
        let parts = Parts {
            area: Rect {
                left: 10.0,
                top: 0.0,
                right: 30.0,
                bottom: 20.0,
            },
            columns: 2,
            cells: vec![255, 0, 4, 1],
            confidence: 1.0,
        };
        let at = |x, y| parts.at(Point::new(x, y));
        assert_eq!(at(12.0, 3.0), None);
        assert_eq!(at(25.0, 3.0), Some(BodyPart::Head));
        assert_eq!(at(12.0, 15.0), Some(BodyPart::Tail));
        assert_eq!(at(29.9, 19.9), Some(BodyPart::Body));
        assert_eq!(at(30.0, 3.0), None);
    }
}
