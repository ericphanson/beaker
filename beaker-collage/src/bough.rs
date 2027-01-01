//! Plants on which birds can sit: where that is, and where such a plant is on the canvas.

use crate::bird::Bird;
use crate::decor::Decoration;
use crate::geometry::{Point, Rect};
use crate::place::Place;

/// The most birds for which there is room on one or two plants.
pub const MOST: usize = 7;

/// What a [`Decoration`] has on which birds can sit. Lengths are in widths of its picture, from the top left corner.
#[derive(Debug)]
pub struct Bough {
    /// The height of the picture.
    pub height: f32,
    /// How it looks good on a canvas that is a little wider than high. Other canvases begin with this.
    pub stand: Stand,
    pub perches: &'static [Twig],
}

/// A place for a plant on a canvas. It can also be mirrored.
#[derive(Debug, Clone, Copy)]
pub struct Stand {
    /// Where its [pivot](crate::decor::Origin::pivot) is, as fractions of the width and the height of the canvas.
    pub at: [f32; 2],
    /// The width of the picture, compared with the side of a square that is as large as the canvas.
    pub width: f32,
    /// In degrees, clockwise.
    pub turn: f32,
}

/// A part of a plant that birds can hold.
#[derive(Debug)]
pub struct Twig {
    /// Its upper edge, from left to right.
    pub line: &'static [[f32; 2]],
    /// The mass of the heaviest bird that it holds, in grams. A crow doesn't sit on a thin twig.
    pub holds: f32,
}

/// A plant at its place on a canvas, which is known before somebody has its picture.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Planted {
    pub decoration: Decoration,
    /// Where its pivot is, in pixels.
    pub at: Point,
    /// The width of the picture in pixels.
    pub width: f32,
    pub turn: f32,
    pub is_mirrored: bool,
}

impl Planted {
    /// The point of the canvas for a point of the picture, in widths of the picture.
    pub fn to_canvas(&self, bough: &Bough, [x, y]: [f32; 2]) -> Point {
        let [across, down] = self.decoration.origin().pivot;
        let from = Point::new(x - across, y - down * bough.height) * self.width;
        let from = Point::new(if self.is_mirrored { -from.x } else { from.x }, from.y);
        let Point { x: cos, y: sin } = Point::toward(self.turn);
        self.at + Point::new(cos * from.x - sin * from.y, sin * from.x + cos * from.y)
    }

    /// The box around the turned picture.
    pub fn bounds(&self, bough: &Bough) -> Rect {
        let corners = [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, bough.height],
            [0.0, bough.height],
        ];
        Rect::around(corners.map(|corner| self.to_canvas(bough, corner)))
    }

    /// The place of its cutout, which is at the position `cutout` in the list of birds.
    pub fn place(&self, cutout: usize, bird: &Bird) -> Place {
        let size = [bird.pixels.width(), bird.pixels.height()].map(|side| side as f32);
        let [across, down] = self.decoration.origin().pivot;
        let place = Place {
            turn: self.turn,
            is_mirrored: self.is_mirrored,
            ..Place::new(cutout, Point::default(), self.width / size[0] * bird.unit)
        };
        let pivot = bird.to_units(Point::new(across * size[0], down * size[1]));
        Place {
            at: self.at - place.frame().to_canvas(pivot),
            ..place
        }
    }
}
