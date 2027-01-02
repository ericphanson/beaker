//! Where a bird is on the canvas, and how far two birds are apart.

use serde::{Deserialize, Serialize};

use crate::bird::Bird;
use crate::geometry::{Point, Rect};

/// Where and how a bird is shown. A program that draws by itself needs nothing else.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Place {
    /// Position in the list of birds.
    pub bird: usize,
    /// Where the middle of the bird is, in pixels of the canvas.
    pub at: Point,
    /// Size to the eye: how many pixels of the canvas a [unit](crate::bird) of the bird has.
    pub size: f32,
    /// By how many degrees the bird is turned clockwise around its middle, after mirroring.
    pub turn: f32,
    /// Whether left and right are swapped.
    pub is_mirrored: bool,
}

/// How a person has turned a bird. Both are as in [`Place`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Stance {
    pub turn: f32,
    pub is_mirrored: bool,
}

impl Stance {
    /// As in the photo.
    pub const AS_IT_IS: Self = Self {
        turn: 0.0,
        is_mirrored: false,
    };
}

impl Place {
    pub fn stance(&self) -> Stance {
        Stance {
            turn: self.turn,
            is_mirrored: self.is_mirrored,
        }
    }

    /// The bird in the same place, but turned like this.
    pub fn with(self, stance: Stance) -> Self {
        Self {
            turn: stance.turn,
            is_mirrored: stance.is_mirrored,
            ..self
        }
    }

    /// The bird as it was photographed.
    pub fn new(bird: usize, at: Point, size: f32) -> Self {
        Self {
            bird,
            at,
            size,
            turn: 0.0,
            is_mirrored: false,
        }
    }

    pub fn frame(&self) -> Frame {
        Frame {
            at: self.at,
            across: Point::toward(self.turn) * self.size,
            is_mirrored: self.is_mirrored,
        }
    }

    /// The direction on the canvas of what points to `angle` in the photo.
    pub fn direction(&self, angle: f32) -> f32 {
        let angle = if self.is_mirrored {
            180.0 - angle
        } else {
            angle
        };
        crate::geometry::wrap(angle + self.turn)
    }

    /// The box around what can be seen of the bird.
    pub fn bounds(&self, bird: &Bird) -> Rect {
        let frame = self.frame();
        Rect::around(bird.outline.extremes.iter().map(|p| frame.to_canvas(*p)))
    }

    /// Keeps a bird in its row, so that it covers no name above or below. A bird that turns, or whose cutout has changed,
    /// may need more room than the layout gave it. It moves up or down then, and gets smaller if that is not enough.
    /// `self.at` has to be where the layout put it. Without [rows](crate::Setting::rows), nothing changes.
    pub fn in_row(mut self, bird: &Bird, rows: &[[f32; 2]]) -> Self {
        let off = |[top, bottom]: &[f32; 2]| (top - self.at.y).max(self.at.y - bottom);
        let row = rows.iter().min_by(|a, b| off(a).total_cmp(&off(b)));
        let Some([top, bottom]) = row else {
            return self;
        };
        self.size *= ((bottom - top) / self.bounds(bird).size().y).min(1.0);
        let bounds = self.bounds(bird);
        self.at.y += (top - bounds.top).max(0.0) - (bounds.bottom - bottom).max(0.0);
        self
    }

    /// The corners of the bird's picture on the canvas (top left, top right, bottom right and bottom left
    /// of the picture), for drawing it as a textured quad.
    pub fn corners(&self, bird: &Bird) -> [Point; 4] {
        let frame = self.frame();
        let (width, height) = bird.pixels.dimensions();
        let picture = Rect {
            left: 0.0,
            top: 0.0,
            right: width as f32,
            bottom: height as f32,
        };
        let corners = picture.corners();
        corners.map(|corner| frame.to_canvas(bird.to_units(corner)))
    }
}

/// Converts between units of a bird and pixels of the canvas.
#[derive(Debug, Clone, Copy)]
pub struct Frame {
    at: Point,
    /// Where one unit to the right in the bird leads on the canvas, before mirroring.
    across: Point,
    is_mirrored: bool,
}

impl Frame {
    pub fn to_canvas(&self, p: Point) -> Point {
        let x = if self.is_mirrored { -p.x } else { p.x };
        let Point { x: cos, y: sin } = self.across;
        self.at + Point::new(cos * x - sin * p.y, sin * x + cos * p.y)
    }

    pub fn to_bird(&self, p: Point) -> Point {
        let p = p - self.at;
        let Point { x: cos, y: sin } = self.across;
        let square = self.across.dot(self.across);
        let x = (cos * p.x + sin * p.y) / square;
        let y = (cos * p.y - sin * p.x) / square;
        Point::new(if self.is_mirrored { -x } else { x }, y)
    }
}

/// A bird at a place, with its outline on the canvas, for measuring gaps.
#[derive(Debug, Clone)]
pub struct Posed<'a> {
    pub bird: &'a Bird,
    pub place: Place,
    frame: Frame,
    /// How deep others may come over the edge, in units. They may not come over the face.
    inset: f32,
    /// In units.
    rim: Vec<Point>,
    /// Points on the canvas that stand for the outline, without what others may cover.
    pub outline: Vec<Point>,
    face: Vec<Point>,
    /// The distance of the farthest point of the rim from the middle, in units.
    reach: f32,
}

impl<'a> Posed<'a> {
    /// With an `inset`, neighbors may overlap by twice as much, and thin parts such as legs may lie
    /// across each other. Faces always stay free.
    pub fn new(bird: &'a Bird, place: Place, inset: f32) -> Self {
        let rim = bird.outline.rim(inset);
        let far = rim.iter().chain(&bird.face).map(|p| p.length());
        let mut posed = Self {
            bird,
            place,
            frame: place.frame(),
            inset,
            reach: far.fold(0.0, f32::max),
            outline: rim.clone(),
            face: Vec::new(),
            rim,
        };
        posed.put(place);
        posed
    }

    pub fn put(&mut self, place: Place) {
        self.place = place;
        self.frame = place.frame();
        for (now, p) in self.outline.iter_mut().zip(&self.rim) {
            *now = self.frame.to_canvas(*p);
        }
        // Without an inset, the rim protects the face as well.
        if self.inset > 0.0 {
            self.face.clear();
            let face = self.bird.face.iter().map(|p| self.frame.to_canvas(*p));
            self.face.extend(face);
        }
    }

    /// The gap between the circles around two birds, in pixels. That between the birds is at least as large.
    fn between_circles(&self, other: &Self) -> f32 {
        let between = other.place.at - self.place.at;
        between.length() - self.reach * self.place.size - other.reach * other.place.size
    }

    /// How far the points of another bird are from this one, in pixels. Those that are farther away than `enough` can be
    /// missing. The rim of one counts against the inside of the other, both without what may overlap, and
    /// the face against all of the other.
    fn distances<'b>(&'b self, other: &'b Self, enough: f32) -> impl Iterator<Item = f32> + 'b {
        let near = self.reach * self.place.size + enough.max(0.0);
        let rim = other.outline.iter().map(|p| (*p, self.inset));
        let points = rim.chain(other.face.iter().map(|p| (*p, 0.0)));
        points.filter_map(move |(p, inset)| {
            let from_middle = p - self.place.at;
            (from_middle.dot(from_middle) <= near * near).then(|| {
                let distance = self.bird.outline.distance(self.frame.to_bird(p));
                (distance + inset) * self.place.size
            })
        })
    }

    /// Whether the [gap](Self::gap) to another bird is at least this large, which is found out sooner than the gap.
    pub fn has_gap(&self, other: &Self, least: f32) -> bool {
        let is_apart = |distance| distance >= least;
        self.between_circles(other) > least
            || self.distances(other, least).all(is_apart)
                && other.distances(self, least).all(is_apart)
    }

    /// The gap to another bird in pixels. If they overlap, it is negative: by how much one of them has to move. If it is larger
    /// than `enough`, it is only estimated.
    pub fn gap(&self, other: &Self, enough: f32) -> f32 {
        let apart = self.between_circles(other);
        if apart > enough {
            return apart;
        }
        let least = self.distances(other, enough).fold(f32::INFINITY, f32::min);
        other.distances(self, enough).fold(least, f32::min)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::made_up;

    #[test]
    fn frames_go_there_and_back() {
        let place = Place {
            bird: 0,
            at: Point::new(300.0, 200.0),
            size: 70.0,
            turn: 35.0,
            is_mirrored: true,
        };
        let frame = place.frame();
        let p = Point::new(0.7, -1.2);
        assert!((frame.to_bird(frame.to_canvas(p)) - p).length() < 1e-4);
        // The direction of a line on the bird is that of the line on the canvas.
        let line = frame.to_canvas(Point::toward(20.0)) - place.at;
        assert!((line.angle() - place.direction(20.0)).abs() < 1e-3);
    }

    #[test]
    fn gaps_are_those_between_outlines() {
        let disc = made_up::disc(100.0);
        // A unit of a disc is its radius, times a little less than the root of pi.
        let radius = 100.0 / disc.unit;
        let at = |x: f32, inset| Posed::new(&disc, Place::new(0, Point::new(x, 0.0), 50.0), inset);
        for apart in [90.0, 120.0, 150.0] {
            let gap = at(0.0, 0.0).gap(&at(apart, 0.0), f32::INFINITY);
            assert!((gap - (apart - 2.0 * radius * 50.0)).abs() < 1.5, "{gap}");
            // With an inset, each gives way by as much.
            let closer = at(0.0, 0.1).gap(&at(apart, 0.1), f32::INFINITY);
            assert!((closer - gap - 10.0).abs() < 1.5);
        }
    }

    #[test]
    fn a_gap_is_there_if_it_is_large_enough() {
        let birds = made_up::birds(6);
        for (k, [one, two]) in birds.as_chunks().0.iter().enumerate() {
            for inset in [0.0, 0.2] {
                for apart in (0..200).step_by(7) {
                    let first = Place::new(0, Point::default(), 50.0);
                    let second = Place {
                        turn: 40.0 * k as f32,
                        ..Place::new(1, Point::new(apart as f32, 20.0), 70.0)
                    };
                    let (one, two) = (
                        Posed::new(one, first, inset),
                        Posed::new(two, second, inset),
                    );
                    for least in [-10.0, 0.0, 15.0] {
                        let gap = one.gap(&two, least);
                        assert_eq!(one.has_gap(&two, least), gap >= least, "{gap} {least}");
                    }
                }
            }
        }
    }
}
