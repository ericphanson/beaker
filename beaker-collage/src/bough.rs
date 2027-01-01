//! Plants on which birds can sit: where that is, and where such a plant is on the canvas.

use serde::{Deserialize, Serialize};

use crate::bird::Bird;
use crate::decor::Decoration;
use crate::geometry::{Dice, Point, Rect};
use crate::layouts::branch;
pub use crate::layouts::branch::{room_on as room, seats, size_on as size, suiting};
use crate::perch::{Kind, Perch};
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
    /// Its bones, each after the one from which it grows. The wind moves them. A log has none.
    pub limbs: &'static [Limb],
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
    /// No other twig of the plant has the same name.
    pub name: &'static str,
    /// Its upper edge, from left to right.
    pub line: &'static [[f32; 2]],
    /// The mass of the heaviest bird that it holds, in grams. A crow doesn't sit on a thin twig.
    pub holds: f32,
}

/// A bone of a plant: a part of a branch, a leaf or a fruit.
#[derive(Debug)]
pub struct Limb {
    /// Where it ends. It begins at the end of the one from which it grows.
    pub at: [f32; 2],
    /// The position of that one in the list. The first one is the root, which is only a point.
    pub from: usize,
    /// A fruit that hangs keeps its direction while its twig turns.
    pub hangs: bool,
    /// Another one that it touches or crosses in the picture. Together with the whole leaf or branch to which it belongs, it goes along
    /// with that one, which comes before them in the list.
    pub on: Option<usize>,
}

/// A plant at its place on a canvas, which is known before somebody has its picture.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Planted {
    pub decoration: Decoration,
    /// Where its pivot is, in pixels.
    pub at: Point,
    /// The width of the picture in pixels.
    pub width: f32,
    pub turn: f32,
    pub is_mirrored: bool,
}

/// A bird on a plant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Seat {
    pub place: Place,
    /// Where its feet are.
    pub at: Point,
    /// The position in the list of all twigs of the plants.
    pub twig: usize,
}

/// So many places are tried for each plant.
const TRIES: usize = 50;

/// These plants on a canvas of this size, each at a place that suits it. They come in from different sides, and the seed decides
/// which one is on the left. Those on which birds can't sit have no place.
pub fn stand(plants: &[Decoration], canvas: Point, seed: u64) -> Vec<Planted> {
    let mut dice = Dice::new(seed.wrapping_mul(0x2545_f491));
    let is_right = dice.roll() < 0.5;
    let boughs = plants.iter().filter_map(|plant| {
        let bough = plant.origin().bough.as_ref()?;
        Some((*plant, bough))
    });
    let boughs = Vec::from_iter(boughs);
    let is_alone = boughs.len() == 1;
    let mut standing: Vec<(Planted, &Bough)> = Vec::new();
    for (k, plant) in boughs.iter().enumerate() {
        let is_right = is_right == (k % 2 == 0);
        let mut best: Option<(f32, Planted)> = None;
        for k in 0..TRIES {
            let part = k as f32 / TRIES as f32;
            let planted = branch::planted(*plant, canvas, 1.0, is_right, is_alone, part, &mut dice);
            let one = (planted, plant.1);
            // Nobody sees the cut end, and the plants aren't in front of each other.
            let bad = branch::ends(&one, canvas) + branch::crossing(&one, &standing, canvas);
            if best.as_ref().is_none_or(|(least, _)| bad < *least) {
                best = Some((bad, planted));
            }
            if bad <= 0.0 {
                break;
            }
        }
        standing.extend(best.map(|(_, planted)| (planted, plant.1)));
    }
    standing.into_iter().map(|(planted, _)| planted).collect()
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

    /// The corners of the turned picture: those that are top left, top right, bottom right and bottom left in it.
    pub fn corners(&self, bough: &Bough) -> [Point; 4] {
        let down = bough.height;
        [[0.0, 0.0], [1.0, 0.0], [1.0, down], [0.0, down]].map(|p| self.to_canvas(bough, p))
    }

    /// The box around the turned picture.
    pub fn bounds(&self, bough: &Bough) -> Rect {
        Rect::around(self.corners(bough))
    }

    /// What birds can sit on, in pixels. The names are those of the plant and of the twig, such as `ardisia/low`.
    pub fn perches(&self) -> Vec<Perch> {
        let origin = self.decoration.origin();
        let kind = match self.decoration {
            Decoration::Log => Kind::Log,
            Decoration::Stump => Kind::Stump,
            Decoration::Rock => Kind::Rock,
            _ => Kind::Bough,
        };
        let perches = origin.bough.iter().flat_map(|bough| {
            bough.perches.iter().map(move |twig| {
                let line = twig.line.iter().map(|p| self.to_canvas(bough, *p));
                let mut line = Vec::from_iter(line);
                // Mirrored ones go from right to left.
                if line.first().map(|p| p.x) > line.last().map(|p| p.x) {
                    line.reverse();
                }
                Perch {
                    name: Some(format!("{}/{}", self.decoration.name(), twig.name)),
                    kind,
                    line,
                    stands: None,
                    meter: None,
                    holds: Some(twig.holds),
                    is_drawn: false,
                }
            })
        });
        perches.collect()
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
