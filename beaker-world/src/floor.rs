//! Where birds can go, and how large they are there.

use beaker_collage::geometry::{Point, Rect};
use serde::{Deserialize, Serialize};

use crate::Travel;

/// What birds walk or swim on, as the picture shows it. Places are in lengths, as in a [`State`](crate::State).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Floor {
    /// Everything that the picture shows.
    pub rect: Rect,
    pub sizes: Sizes,
    /// How high a circle on the floor is in the picture, compared with its width. It is 1 on paper, which is seen from above.
    pub flat: f32,
    /// Birds stay in their area.
    pub areas: Vec<Area>,
}

/// How much larger birds are where they are nearer. The true size grows evenly with the distance below the horizon.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Sizes {
    /// `None` if all birds have the same size.
    pub horizon: Option<f32>,
    /// A height at which birds have the size `at_edge`.
    pub edge: f32,
    pub at_edge: f32,
    /// The true ratio of two sizes is raised to this power.
    pub power: f32,
}

/// A bird can go from any point of the box to any other one in a straight line.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Area {
    pub surface: Surface,
    pub rect: Rect,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Surface {
    Ground,
    /// Water in which birds can stand.
    Shallows,
    Water,
    /// The background of a collage, where all birds can move.
    Paper,
}

impl Surface {
    pub fn carries(self, travel: &Travel) -> bool {
        match travel {
            Travel::Walks { .. } => self != Self::Water,
            Travel::Swims { .. } => matches!(self, Self::Water | Self::Paper),
            Travel::Flies | Travel::Stays => false,
        }
    }
}

impl Sizes {
    /// Birds have the same size everywhere.
    pub const SAME: Self = Self {
        horizon: None,
        edge: 1.0,
        at_edge: 1.0,
        power: 1.0,
    };

    /// How many times as large as usual a bird is at this height of the picture.
    pub fn at(&self, y: f32) -> f32 {
        let Some(horizon) = self.horizon else {
            return 1.0;
        };
        let ratio = ((y - horizon) / (self.edge - horizon)).max(0.01);
        self.at_edge * libm::powf(ratio, self.power)
    }
}

impl Floor {
    /// How flat circles on the ground and on the water look.
    pub const FLAT: f32 = 0.3;

    fn of(surface: Surface, width: f32, sizes: Sizes, flat: f32) -> Self {
        let rect = Rect::of_size(Point::new(width, 1.0));
        Self {
            rect,
            sizes,
            flat,
            areas: vec![Area { surface, rect }],
        }
    }

    /// A sheet of paper that is so many times as wide as it is high.
    pub fn paper(width: f32) -> Self {
        Self::of(Surface::Paper, width, Sizes::SAME, 1.0)
    }

    /// A lawn on which birds are half as large at the upper edge as at the lower edge.
    pub fn lawn(width: f32) -> Self {
        let sizes = Sizes {
            horizon: Some(-1.0),
            ..Sizes::SAME
        };
        Self::of(Surface::Ground, width, sizes, Self::FLAT)
    }

    /// Adds a brook that crosses the whole floor between these two distances from the left edge.
    pub fn brook(mut self, left: f32, right: f32) -> Self {
        let beside = |area: Area| {
            let (mut before, mut after) = (area.clone(), area);
            before.rect.right = left;
            after.rect.left = right;
            [before, after]
        };
        let water = Area {
            surface: Surface::Water,
            rect: Rect {
                left,
                right,
                ..self.rect
            },
        };
        self.areas = self.areas.into_iter().flat_map(beside).collect();
        self.areas.push(water);
        self
    }

    pub fn is_paper(&self) -> bool {
        self.areas.iter().any(|area| area.surface == Surface::Paper)
    }

    /// The box in which a bird can go from one point to the other. `None` if it can't.
    pub fn between(&self, travel: &Travel, from: Point, to: Point) -> Option<Rect> {
        let both = |area: &&Area| area.rect.contains(from) && area.rect.contains(to);
        let mut areas = (self.areas.iter()).filter(|area| area.surface.carries(travel));
        areas.find(both).map(|area| area.rect)
    }

    /// How far two points of the floor are from each other if somebody looks at it from above.
    pub fn apart(&self, a: Point, b: Point) -> f32 {
        Point::new(a.x - b.x, (a.y - b.y) / self.flat).length()
    }
}
