//! Where birds can go, and how large they are there.

use beaker_collage::geometry::{Point, Rect};
use serde::{Deserialize, Serialize};

use crate::Way;

/// The ground of a place. All lengths are in the same unit, which each place chooses for itself. They are not in pixels, because a
/// place can be larger than the picture that shows it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Floor {
    /// The whole floor. Birds that fly can go anywhere on it.
    pub rect: Rect,
    /// The size of a bird at the upper edge, relative to its size at the lower edge: 1 without perspective.
    pub far: f32,
    /// Birds that don't fly stay in their area.
    pub areas: Vec<Area>,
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
    Water,
    /// The background of a collage, where all birds can move.
    Paper,
}

impl Surface {
    pub fn carries(self, way: Way) -> bool {
        match way {
            Way::Walk | Way::Hop => self != Self::Water,
            Way::Swim => self != Self::Ground,
            Way::Fly => true,
            Way::Look => false,
        }
    }
}

impl Floor {
    fn of(surface: Surface, size: Point, far: f32) -> Self {
        let rect = Rect::of_size(size);
        let areas = vec![Area { surface, rect }];
        Self { rect, far, areas }
    }

    /// A sheet of paper, without perspective.
    pub fn paper(width: f32, height: f32) -> Self {
        Self::of(Surface::Paper, Point::new(width, height), 1.0)
    }

    /// A lawn on which birds are half as large at the upper edge as at the lower edge.
    pub fn lawn(width: f32, height: f32) -> Self {
        Self::of(Surface::Ground, Point::new(width, height), 0.5)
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

    /// The size of a bird here, relative to its size at the lower edge.
    pub fn scale(&self, at: Point) -> f32 {
        let Rect { top, bottom, .. } = self.rect;
        let near = ((at.y - top) / (bottom - top)).clamp(0.0, 1.0);
        self.far + (1.0 - self.far) * near
    }

    /// The box in which a bird can go from one point to the other. `None` if it can't.
    pub fn between(&self, way: Way, from: Point, to: Point) -> Option<Rect> {
        let both = |rect: &Rect| rect.contains(from) && rect.contains(to);
        if way == Way::Fly {
            return Some(self.rect).filter(both);
        }
        let mut areas = self.areas.iter().filter(|area| area.surface.carries(way));
        areas.find(|area| both(&area.rect)).map(|area| area.rect)
    }
}
