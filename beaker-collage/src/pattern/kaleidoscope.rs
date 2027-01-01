//! Flowers and wallpaper from a piece of a photo. A piece is repeated by mirroring and turning it, in the
//! ways in which a plane can be tiled. From afar it is an ornament, from close by it is a bird, if each
//! piece has its eye.
//!
//! Unlike the other patterns, this needs the photo itself and not only the cutout, because the leaves and
//! the sky around the head become part of the ornament. If there is no photo, or if its background is
//! dull, [`Source::on_plain`] puts the bird on a plain color.
//!
//! All lengths are fractions of the width of the photo, so a piece stays the same in a smaller copy of the
//! photo, in a crop and on a plain color.

use std::sync::Arc;

use image::imageops::overlay;
use image::{Rgb, RgbImage, Rgba, RgbaImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::Choices;
use crate::bird::{About, Bird};
use crate::dial::Dial;
use crate::geometry::{mirrored, wrap, Dice, Point, Rect};
use crate::ground::{lab, liveliness};

/// The root of 3, and one divided by it.
const R3: f32 = 1.732_050_8;
const T3: f32 = 1.0 / R3;

/// The least side of a proposal, in pixels of the photo. Less is only blur.
const LEAST: f32 = 40.0;
/// Below this score, a proposal is dull. Then a [flower](Kaleidoscope::flower) or a plain background is
/// better. In a blind comparison of 48 photos, only 3 proposals were dull, all with less than this.
pub const DULL: f32 = 0.35;

/// The head of a bird in a photo.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Head {
    pub eye: Point,
    /// The root and the tip of the bill.
    pub bill: [Point; 2],
    /// The direction in which the bill points.
    pub angle: f32,
    /// About the distance from the eye to the tip of the bill.
    pub reach: f32,
}

impl Head {
    /// The head of a bird in its photo, or where it could be if the eye or the bill was not found.
    pub fn in_photo(bird: &Bird) -> Self {
        let (width, height) = bird.pixels.dimensions();
        let whole = Rect::of_size(Point::new(width as f32, height as f32));
        let part = bird.part();
        let scale = part.size().x / width as f32;
        let corner = Point::new(part.left, part.top);
        Self::guess(&bird.about, whole).moved(corner / scale, scale)
    }

    /// The head, or if the eye or the bill was not found, the middle of the head, or of the bird in this box.
    pub fn guess(about: &About, bird: Rect) -> Self {
        Self::of(about).unwrap_or_else(|| {
            let (middle, reach) = match about.head {
                Some(head) => (head.area.center(), 0.5 * head.area.side()),
                None => (bird.center(), 0.2 * bird.side()),
            };
            Self {
                eye: middle,
                bill: [middle; 2],
                angle: about.head_angle.or(about.body_angle).unwrap_or(0.0),
                reach: reach.max(1.0),
            }
        })
    }

    /// The head in the units of `about`. `None` if the eye or the bill was not found.
    pub fn of(about: &About) -> Option<Self> {
        let (eye, bill, angle) = (about.eyes.first()?, about.bill?, about.head_angle?);
        let along = Point::toward(angle);
        // The bill goes from side to side of its box.
        let half = bill.area.size() / 2.0;
        let half = (half.x / along.x.abs().max(1e-3)).min(half.y / along.y.abs().max(1e-3));
        let (eye, middle) = (eye.area.center(), bill.area.center());
        let tip = middle + along * half;
        Some(Self {
            eye,
            bill: [middle - along * half, tip],
            angle,
            reach: (tip - eye).length().max(1.5 * half).max(1.0),
        })
    }

    /// The box around everything that the flower and most proposals need.
    pub fn surroundings(&self) -> Rect {
        let far = Point::new(1.0, 1.0) * (FLOWER * 1.5 * self.reach);
        Rect::around([self.bill[1] - far, self.bill[1] + far])
    }

    /// The same head after moving the origin and changing the scale.
    pub fn moved(&self, by: Point, scale: f32) -> Self {
        let moved = |point: Point| (point + by) * scale;
        Self {
            eye: moved(self.eye),
            bill: self.bill.map(moved),
            angle: self.angle,
            reach: self.reach * scale,
        }
    }
}

/// The ways to try for wallpaper, and how good they are. Those that please most are tried more often.
const WAYS: [(Way, f32); 7] = [
    (Way::P6m, 1.0),
    (Way::P6m, 1.0),
    (Way::P4m, 0.92),
    (Way::P6, 0.95),
    (Way::P4g, 0.85),
    (Way::P31m, 0.7),
    (Way::P3m1, 0.9),
];

/// How a piece is repeated. All but the flower are wallpaper, and have the names of their groups in
/// crystallography. `P6m`, with six mirrored petals, pleases most.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Way {
    /// One flower with this many petals.
    Flower(u32),
    /// Mirrored in hexagons.
    P6m,
    /// Mirrored in squares.
    P4m,
    /// Mirrored in triangles.
    P3m1,
    /// Turned in triangles, then mirrored.
    P31m,
    /// Turned in squares, then mirrored.
    P4g,
    /// Turned in hexagons.
    P6,
    /// Turned in squares.
    P4,
    /// Turned by thirds.
    P3,
    /// Mirrored in diamonds.
    Cmm,
    /// Mirrored in boxes.
    Pmm,
}

impl Way {
    /// Whether the piece is also repeated with left and right swapped.
    pub fn is_mirrored(self) -> bool {
        !matches!(self, Self::P6 | Self::P4 | Self::P3)
    }

    /// All ways to make wallpaper, the best first.
    pub const WALLPAPER: [Self; 10] = [
        Self::P6m,
        Self::P6,
        Self::P4m,
        Self::P3m1,
        Self::P4g,
        Self::P31m,
        Self::P4,
        Self::P3,
        Self::Cmm,
        Self::Pmm,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Flower(_) => "flower",
            Self::P6m => "p6m",
            Self::P4m => "p4m",
            Self::P3m1 => "p3m1",
            Self::P31m => "p31m",
            Self::P4g => "p4g",
            Self::P6 => "p6",
            Self::P4 => "p4",
            Self::P3 => "p3",
            Self::Cmm => "cmm",
            Self::Pmm => "pmm",
        }
    }
}

fn chosen_way(choices: &Choices) -> Option<Way> {
    choices
        .dials
        .choice(Dial::Symmetry)
        .map(|k| Way::WALLPAPER[k])
}

/// Which piece of the photo is repeated, and how.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Kaleidoscope {
    pub way: Way,
    /// The point in the photo that becomes the middle of a flower.
    pub at: Point,
    /// The length of a petal in the photo.
    pub side: f32,
    /// The direction in which a petal lies in the photo.
    pub angle: f32,
    /// The length of a petal of the wallpaper, as a fraction of the width of the picture, from 0.01 to 1.
    /// One flower fills the picture.
    pub scale: f32,
}

/// The length of a petal of the flower, as a multiple of the reach of the head.
const FLOWER: f32 = 2.6;
/// The usual number of petals.
const PETALS: u32 = 9;
/// The usual [`Kaleidoscope::scale`].
const SCALE: f32 = 1.0 / 7.0;
/// Along edges that are joined by turning, both sides are mixed over a strip of this width, on both sides
/// of the edge, so that no seam shows.
const SOFT: f32 = 0.13;

impl Kaleidoscope {
    /// A flower of heads: their bills meet in the middle, and each has its eye.
    pub fn flower(head: &Head) -> Self {
        Self {
            way: Way::Flower(PETALS),
            at: head.bill[1],
            side: FLOWER * head.reach,
            angle: wrap(head.angle + 180.0),
            scale: 1.0,
        }
    }

    /// The same piece as wallpaper with so many flowers from side to side, or as a flower with so many petals, and in the
    /// symmetry that a person has chosen.
    pub fn repeated(self, is_wallpaper: bool, choices: &Choices) -> Self {
        let copies = choices.copies.map(|copies| copies.clamp(1, 1000));
        let (way, scale) = match self.way {
            // Each flower is two petals wide.
            way if is_wallpaper => (
                chosen_way(choices).unwrap_or(way),
                copies.map_or(SCALE, |copies| 0.5 / copies as f32),
            ),
            _ => (
                Way::Flower(copies.map_or(PETALS, |copies| copies as u32)),
                1.0,
            ),
        };
        Self { way, scale, ..self }
    }

    /// The corners of the piece in the photo, to show it there. The first is the middle of the flower.
    pub fn corners(&self) -> Vec<Point> {
        let in_photo = |[u, v]: [f32; 2]| self.in_photo(u, v);
        match Tiling::new(self.way) {
            Some(tiling) => tiling.corners.iter().copied().map(in_photo).collect(),
            None => {
                let Point { x, y } = Point::toward(180.0 / self.petals() as f32);
                [[0.0, 0.0], [1.0, 0.0], [x, y]].map(in_photo).to_vec()
            }
        }
    }

    /// The middle of the piece in the photo.
    pub fn middle(&self) -> Point {
        let corners = self.corners();
        let count = corners.len() as f32;
        let sum = corners
            .into_iter()
            .fold(Point::default(), |sum, at| sum + at);
        sum / count
    }

    /// The same piece with its middle at another point of the photo.
    pub fn moved_to(self, middle: Point) -> Self {
        let at = self.at + middle - self.middle();
        Self { at, ..self }
    }

    /// The part of the photo that a picture of this size shows. It can reach beyond the edges of the photo, where the
    /// photo is mirrored: see [`Rect::folded`].
    pub fn area(&self, [width, height]: [u32; 2]) -> Rect {
        let points = if let Some(tiling) = Tiling::new(self.way) {
            let piece = Rect::around(tiling.corners.iter().map(|[u, v]| Point::new(*u, *v)));
            Vec::from(piece.grown(SOFT).corners())
        } else {
            let half = Point::new(width as f32, height as f32) / 2.0;
            let far = half.length() / half.x.min(half.y).max(0.5);
            let wide = 180.0 / self.petals() as f32;
            let rim = (0..=8).map(|k| Point::toward(k as f32 / 8.0 * wide) * far);
            rim.chain([Point::default()]).collect()
        };
        Rect::around(points.iter().map(|point| self.in_photo(point.x, point.y)))
    }

    /// The length of a petal in a picture of this size, in pixels.
    pub fn petal(&self, [width, height]: [u32; 2]) -> f32 {
        match self.way {
            Way::Flower(_) => width.min(height) as f32 / 2.0,
            _ => (self.scale.clamp(0.01, 1.0) * width as f32)
                .max(8.0)
                .round(),
        }
    }

    /// How many pixels per width of the photo a picture of this size needs. With more, it only takes longer.
    pub fn density(&self, size: [u32; 2]) -> f32 {
        1.2 * self.petal(size) / self.side
    }

    fn petals(&self) -> u32 {
        if let Way::Flower(petals) = self.way {
            petals.clamp(2, 60)
        } else {
            1
        }
    }

    /// From coordinates along and across the petal, in petals.
    fn in_photo(&self, u: f32, v: f32) -> Point {
        let along = Point::toward(self.angle) * self.side;
        self.at + along * u + Point::new(-along.y, along.x) * v
    }

    fn in_petals(&self, point: Point) -> [f32; 2] {
        let along = Point::toward(self.angle);
        let from = (point - self.at) / self.side;
        [from.dot(along), along.x * from.y - along.y * from.x]
    }
}

/// Maps coordinates `[u, v]` to `[a * u + b * v + e, c * u + d * v + f]`, with a, b, c, d, e, f in this order.
type Map = [f32; 6];

fn turned(degrees: f32) -> Map {
    let Point { x, y } = Point::toward(degrees);
    [x, -y, y, x, 0.0, 0.0]
}

/// Mirrored at a line through the origin, or through a point.
fn reflected(degrees: f32, [x, y]: [f32; 2]) -> Map {
    let Point { x: cos, y: sin } = Point::toward(2.0 * degrees);
    let (across, down) = (cos * x + sin * y, sin * x - cos * y);
    [cos, sin, sin, -cos, x - across, y - down]
}

fn both(a: &Map, b: &Map) -> Map {
    let [e, f] = apply(a, [b[4], b[5]]);
    [
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
        e,
        f,
    ]
}

fn apply([a, b, c, d, e, f]: &Map, [u, v]: [f32; 2]) -> [f32; 2] {
    [a * u + b * v + e, c * u + d * v + f]
}

/// One of the ways to cover a plane. Lengths are in petals.
struct Tiling {
    /// The rectangle that repeats.
    repeat: [f32; 2],
    /// Where copies start inside it.
    starts: Vec<[f32; 2]>,
    /// What makes a flower of a piece.
    maps: Vec<Map>,
    /// The corners of the piece. The first is the middle of the flower.
    corners: Vec<[f32; 2]>,
    /// Whether each edge, from each corner to the next, is a mirror. At the others, the piece is joined to a
    /// turned one.
    mirrors: Vec<bool>,
    /// The edges far from the middle of the flower.
    far: Vec<usize>,
}

impl Tiling {
    fn new(way: Way) -> Option<Self> {
        const ORIGIN: [f32; 2] = [0.0, 0.0];
        let turns = |count: u32, mirror: Option<Map>| {
            let turns = (0..count).map(|k| turned(360.0 / count as f32 * k as f32));
            let each = turns.flat_map(|turn| {
                let mirror = mirror.map(|mirror| both(&turn, &mirror));
                std::iter::once(turn).chain(mirror)
            });
            Vec::from_iter(each)
        };
        let mirror = Some(reflected(0.0, ORIGIN));
        let (squares, hexagons) = ([2.0, 2.0], [2.0, 2.0 * R3]);
        let in_hexagons = vec![ORIGIN, [1.0, R3]];
        let square = vec![ORIGIN, [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        /// The side of the triangles of `p31m`.
        const WIDE: f32 = 1.7;
        let all = |is_mirror: bool, corners: &[[f32; 2]]| vec![is_mirror; corners.len()];
        let (repeat, starts, maps, corners, mirrors) = match way {
            Way::Flower(_) => return None,
            Way::P6m => {
                let corners = vec![ORIGIN, [1.0, 0.0], [1.0, T3]];
                (
                    hexagons,
                    in_hexagons,
                    turns(6, mirror),
                    corners,
                    vec![true; 3],
                )
            }
            Way::P4m => {
                let corners = vec![ORIGIN, [1.0, 0.0], [1.0, 1.0]];
                (
                    squares,
                    vec![ORIGIN],
                    turns(4, mirror),
                    corners,
                    vec![true; 3],
                )
            }
            Way::P3m1 => {
                let starts = vec![ORIGIN, [1.5, R3 / 2.0]];
                let corners = vec![ORIGIN, [1.0, 0.0], [0.5, R3 / 2.0]];
                ([3.0, R3], starts, turns(3, mirror), corners, vec![true; 3])
            }
            Way::P31m => {
                let (half, down) = (WIDE / 2.0, WIDE * T3 / 2.0);
                let starts = vec![ORIGIN, [half, half * R3]];
                let maps = turns(3, Some(reflected(0.0, [0.0, down])));
                let corners = vec![ORIGIN, [half, down], [-half, down]];
                (
                    [WIDE, WIDE * R3],
                    starts,
                    maps,
                    corners,
                    vec![false, true, false],
                )
            }
            Way::P4g => {
                let maps = turns(4, Some(reflected(-45.0, [0.5, 0.5])));
                let corners = vec![ORIGIN, [1.0, 0.0], [0.0, 1.0]];
                (
                    squares,
                    vec![ORIGIN],
                    maps,
                    corners,
                    vec![false, true, false],
                )
            }
            Way::P6 => {
                let corners = vec![ORIGIN, [1.0, -T3], [1.0, T3]];
                (
                    hexagons,
                    in_hexagons,
                    turns(6, None),
                    corners,
                    vec![false; 3],
                )
            }
            Way::P4 => {
                let mirrors = all(false, &square);
                (squares, vec![ORIGIN], turns(4, None), square, mirrors)
            }
            Way::P3 => {
                let corners = vec![ORIGIN, [1.0, -T3], [1.0, T3], [0.0, 2.0 * T3]];
                (
                    hexagons,
                    in_hexagons,
                    turns(3, None),
                    corners,
                    vec![false; 4],
                )
            }
            Way::Cmm => {
                let corners = vec![ORIGIN, [1.0, 0.0], [0.0, 1.0]];
                let starts = vec![ORIGIN, [1.0, 1.0]];
                (
                    squares,
                    starts,
                    turns(2, mirror),
                    corners,
                    vec![true, false, true],
                )
            }
            Way::Pmm => {
                let mirrors = all(true, &square);
                (squares, vec![ORIGIN], turns(2, mirror), square, mirrors)
            }
        };
        let far = if corners.len() == 4 {
            vec![1, 2]
        } else {
            vec![1]
        };
        Some(Self {
            repeat,
            starts,
            maps,
            corners,
            mirrors,
            far,
        })
    }

    /// The edges as `[a, b, c]`: the distance of a point from an edge is `a * u + b * v + c`, and positive
    /// inside of the piece.
    fn edges(&self) -> Vec<[f32; 3]> {
        let count = self.corners.len();
        let pairs = (0..count).map(|k| [self.corners[k], self.corners[(k + 1) % count]]);
        let pairs = Vec::from_iter(pairs);
        let area: f32 = pairs.iter().map(|[p, q]| p[0] * q[1] - q[0] * p[1]).sum();
        let edge = |[p, q]: &[[f32; 2]; 2]| {
            let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
            let long = Point::new(dx, dy).length() * area.signum();
            [-dy / long, dx / long, (dy * p[0] - dx * p[1]) / long]
        };
        pairs.iter().map(edge).collect()
    }

    /// One repeat, in which a petal has this many pixels.
    fn cell(&self, side: f32, color: impl Fn(f32, f32) -> [f32; 3] + Sync) -> RgbImage {
        /// What rounding may cut off at a mirror.
        const SLACK: f32 = 1e-4;
        let [width, height] = self.repeat.map(|long| (long * side).round().max(2.0));
        let (across, down) = (self.repeat[0] / width, self.repeat[1] / height);
        let edges = self.edges();
        let piece = Rect::around(self.corners.iter().map(|[u, v]| Point::new(*u, *v)));
        let mut copies = Vec::new();
        for map in &self.maps {
            let corners = piece.corners().map(|corner| {
                let out = corner - piece.center();
                let soft = SOFT + SLACK;
                let [u, v] = [
                    corner.x + soft * out.x.signum(),
                    corner.y + soft * out.y.signum(),
                ];
                let [x, y] = apply(map, [u, v]);
                Point::new(x, y)
            });
            let bounds = Rect::around(corners);
            for [x, y] in &self.starts {
                let [wide, high] = self.repeat;
                let first = [(-bounds.right - x) / wide, (-bounds.bottom - y) / high];
                let last = [
                    (wide - bounds.left - x) / wide,
                    (high - bounds.top - y) / high,
                ];
                let [columns, rows] =
                    [0, 1].map(|k| first[k].floor() as i32..=last[k].ceil() as i32);
                for row in rows {
                    for column in columns.clone() {
                        let by = Point::new(x + column as f32 * wide, y + row as f32 * high);
                        copies.push((*map, by, bounds.map(|corner| corner + by)));
                    }
                }
            }
        }
        let mut cell = RgbImage::new(width as u32, height as u32);
        let bytes: &mut [u8] = &mut cell;
        let rows = bytes.par_chunks_exact_mut(3 * width as usize).enumerate();
        rows.for_each(|(row, line)| {
            let y = (row as f32 + 0.5) * down;
            let here = |copy: &&(Map, Point, Rect)| copy.2.top <= y && y <= copy.2.bottom;
            let copies = Vec::from_iter(copies.iter().filter(here));
            for (column, pixel) in line.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let x = (column as f32 + 0.5) * across;
                let (mut sum, mut total) = ([0.0; 3], 0.0);
                for (map, by, bounds) in &copies {
                    if x < bounds.left || x > bounds.right {
                        continue;
                    }
                    let (x, y) = (x - by.x - map[4], y - by.y - map[5]);
                    let (u, v) = (map[0] * x + map[2] * y, map[1] * x + map[3] * y);
                    let mut weight = 1.0;
                    for ([a, b, c], is_mirror) in edges.iter().zip(&self.mirrors) {
                        let inside = a * u + b * v + c;
                        weight *= if *is_mirror {
                            f32::from(inside >= -SLACK)
                        } else {
                            let part = ((inside + SOFT) / (2.0 * SOFT)).clamp(0.0, 1.0);
                            part * part * (3.0 - 2.0 * part)
                        };
                    }
                    if weight > 0.004 {
                        let color = color(u, v);
                        (0..3).for_each(|k| sum[k] += weight * color[k]);
                        total += weight;
                    }
                }
                *pixel = sum.map(|value| (value / f32::max(total, 1e-6)).round() as u8);
            }
        });
        cell
    }
}

/// A picture of a part of a photo, ready for sampling pieces of any size.
#[derive(Debug)]
pub struct Layer {
    /// The picture and smaller copies, each half as large.
    levels: Vec<RgbImage>,
    area: Rect,
}

impl Layer {
    /// `pixels` are in sRGB, and show this area of the photo.
    pub fn new(pixels: RgbImage, area: Rect) -> Self {
        /// The smallest copy.
        const SMALLEST: u32 = 48;
        let pixels = if pixels.width().min(pixels.height()) < 2 {
            RgbImage::new(2, 2)
        } else {
            pixels
        };
        let mut levels = vec![pixels];
        while let Some(last) = levels.last() {
            if last.width().min(last.height()) < SMALLEST {
                break;
            }
            levels.push(halved(last));
        }
        Self { levels, area }
    }

    pub fn pixels(&self) -> &RgbImage {
        &self.levels[0]
    }

    pub fn area(&self) -> Rect {
        self.area
    }

    /// Pixels per width of the photo, from side to side and from top to bottom.
    fn density(&self) -> Point {
        let (size, (width, height)) = (self.area.size(), self.pixels().dimensions());
        Point::new(width as f32 / size.x, height as f32 / size.y)
    }

    /// The layer in the size that suits a petal with this many pixels.
    fn view(&self, side: f32, pixels: f32) -> View<'_> {
        /// A petal that is enlarged by more than this needs a sharper filter.
        const ENLARGED: f32 = 0.8;
        let density = self.density();
        let shrunk = density.x * side / pixels.max(1.0);
        let level = libm::log2f(shrunk.max(1.0)).round() as usize;
        let level = level.min(self.levels.len() - 1);
        View {
            photo: &self.levels[level],
            area: self.area,
            scale: density / (1_u32 << level) as f32,
            is_enlarged: shrunk < ENLARGED,
        }
    }
}

/// A photo from which pieces are cut.
#[derive(Debug, Clone)]
pub struct Source {
    layers: Vec<Arc<Layer>>,
    /// The color around a bird that is not on its photo.
    plain: Option<[u8; 3]>,
    pub head: Head,
}

/// A piece that the search proposes. The [score](Self::score) is from 0 to 1.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Proposal {
    pub kaleidoscope: Kaleidoscope,
    /// Less than [`DULL`] is dull.
    pub score: f32,
}

impl Source {
    /// From pictures of the same photo. Of those that show a place, the last one is used, so the sharpest comes last.
    /// What is outside of the first is mirrored. It should show the [surroundings](Head::surroundings) of the head.
    pub fn new(layers: Vec<Arc<Layer>>, head: Head) -> Self {
        assert!(!layers.is_empty(), "a photo has pixels");
        Self {
            layers,
            plain: None,
            head,
        }
    }

    /// A bird on a plain color instead of its photo. This looks like printed cloth.
    pub fn on_plain(bird: &Bird, plain: [u8; 3]) -> Self {
        /// Pixels around the bird, so that its edge is soft in the smaller copies too.
        const MARGIN: u32 = 32;
        let (width, height) = bird.pixels.dimensions();
        let size = [width, height].map(|side| side + 2 * MARGIN);
        let [r, g, b] = plain;
        let mut picture = RgbaImage::from_pixel(size[0], size[1], Rgba([r, g, b, 255]));
        overlay(&mut picture, &*bird.pixels, MARGIN.into(), MARGIN.into());
        let photo = RgbImage::from_fn(size[0], size[1], |x, y| {
            let [r, g, b, _] = picture.get_pixel(x, y).0;
            Rgb([r, g, b])
        });
        let part = bird.part();
        let area = part.grown(part.size().x / width as f32 * MARGIN as f32);
        Self {
            plain: Some(plain),
            ..Self::new(vec![Layer::new(photo, area).into()], Head::in_photo(bird))
        }
    }

    /// The piece for the flower, or for the best wallpaper, with what a person chose.
    pub fn piece(&self, is_wallpaper: bool, choices: &Choices) -> Kaleidoscope {
        let flower = Kaleidoscope::flower(&self.head);
        // A piece for hexagons has about the shape of a petal.
        let ways = if is_wallpaper { &WAYS[..] } else { &WAYS[..1] };
        let search = || {
            let best = self.search(ways, 1, choices.seed, &[]);
            best.first().map(|best| best.kaleidoscope)
        };
        let piece = match choices.piece {
            Some(piece) => piece,
            None if choices.seed == 0 && !is_wallpaper => flower,
            None => search().unwrap_or(Kaleidoscope {
                way: Way::P6m,
                ..flower
            }),
        };
        piece.repeated(is_wallpaper, choices)
    }

    /// How good the flower or the wallpaper of a piece is, from 0 to 1, for choosing among photos.
    pub fn score(&self, piece: &Kaleidoscope) -> f32 {
        if let Way::Flower(_) = piece.way {
            return 0.3 + 0.7 * liveliness(&self.picture(piece, [120, 80]));
        }
        let liking = WAYS.iter().find(|(way, _)| *way == piece.way);
        Judge::new(piece.way, liking.map_or(0.7, |(_, liking)| *liking)).score(self, piece)
    }

    /// Draws a kaleidoscope. All pixels are opaque.
    pub fn picture(&self, kaleidoscope: &Kaleidoscope, [width, height]: [u32; 2]) -> RgbaImage {
        let mut picture = RgbaImage::new(width, height);
        if width == 0 || height == 0 {
            return picture;
        }
        let half = Point::new(width as f32, height as f32) / 2.0;
        let bytes: &mut [u8] = &mut picture;
        let rows = bytes.par_chunks_exact_mut(4 * width as usize).enumerate();
        if let Some(tiling) = Tiling::new(kaleidoscope.way) {
            let side = kaleidoscope.petal([width, height]);
            let sampler = self.sampler(kaleidoscope, side);
            let cell = tiling.cell(side, |u, v| sampler.color(kaleidoscope.in_photo(u, v)));
            let (columns, lines) = cell.dimensions();
            // The middle of a flower is in the middle of the picture.
            let start = [width / 2, height / 2];
            let place = |at: u32, start: u32, count: u32| (at + count - start % count) % count;
            rows.for_each(|(y, row)| {
                let y = place(y as u32, start[1], lines);
                for (x, pixel) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let Rgb([r, g, b]) = *cell.get_pixel(place(x as u32, start[0], columns), y);
                    *pixel = [r, g, b, 255];
                }
            });
        } else {
            let radius = half.x.min(half.y);
            let sampler = self.sampler(kaleidoscope, radius);
            let petal = 360.0 / kaleidoscope.petals() as f32;
            let color_at = |around: f32, far: f32| {
                let at = Point::toward(around) * far;
                let color = sampler.color(kaleidoscope.in_photo(at.x, at.y));
                color.map(|value| value.round() as u8)
            };
            // Beyond the first ring without a bird are only scraps of it, not petals.
            let end = self.plain.and_then(|plain| {
                let mut rings = (10..80).map(|ring| ring as f32 / 40.0);
                rings.find(|far| {
                    let mut around = (0..=40).map(|k| k as f32 / 40.0 * petal / 2.0);
                    around.all(|around| color_at(around, *far) == plain)
                })
            });
            let outside = self.plain.zip(end);
            rows.for_each(|(y, row)| {
                let row = row.as_chunks_mut::<4>().0;
                let (left, right) = row.split_at_mut((width as usize).div_ceil(2));
                for (x, pixel) in left.iter_mut().enumerate() {
                    let from = (Point::new(x as f32 + 0.5, y as f32 + 0.5) - half) / radius;
                    // One petal points up.
                    let around = (from.angle() + 90.0).rem_euclid(petal);
                    let far = from.length();
                    let [r, g, b] = match outside {
                        Some((plain, end)) if far > end => plain,
                        _ => color_at(around.min(petal - around), far),
                    };
                    *pixel = [r, g, b, 255];
                }
                // Both sides of the flower are the same.
                for (pixel, other) in right.iter_mut().rev().zip(left) {
                    *pixel = *other;
                }
            });
        }
        picture
    }

    /// Reads the photo for a petal with this many pixels.
    fn sampler(&self, kaleidoscope: &Kaleidoscope, pixels: f32) -> Sampler<'_> {
        let layers = self.layers.iter().rev();
        let views = layers.map(|layer| layer.view(kaleidoscope.side, pixels));
        Sampler {
            views: views.collect(),
            whole: self.layers[0].area,
            plain: self.plain,
        }
    }

    /// Finds up to `count` pieces that make good wallpaper, the best first. They differ from each other and
    /// from those to `avoid`. Another seed gives others.
    pub fn propose(&self, count: usize, seed: u64, avoid: &[Kaleidoscope]) -> Vec<Proposal> {
        self.search(&WAYS, count, seed, avoid)
    }

    fn search(
        &self,
        ways: &[(Way, f32)],
        count: usize,
        seed: u64,
        avoid: &[Kaleidoscope],
    ) -> Vec<Proposal> {
        const TRIED: usize = 1500;
        /// How far from the eye and the bill the middle of a flower is, in reaches.
        const NEAR: f32 = 0.06;
        /// The sides to try, in reaches.
        const SIDES: [f32; 2] = [0.6, 2.4];
        /// By how many degrees a petal differs from the direction of the bill, at most.
        const ASIDE: f32 = 74.485;
        const MOVES: usize = 50;
        let judges = Vec::from_iter(ways.iter().map(|(way, liking)| Judge::new(*way, *liking)));
        let Head {
            eye,
            bill: [root, tip],
            angle,
            reach,
        } = self.head;
        let middle = (root + tip) / 2.0;
        let density = self.layers.iter().map(|layer| layer.density().x);
        let least = (LEAST / density.fold(0.0, f32::max)).max(0.42 * reach);
        let value = |judge: &Judge, piece: &Kaleidoscope| {
            let has_head = [middle, eye].iter().any(|part| judge.holds(piece, *part));
            if piece.side < least || !has_head {
                return 0.0;
            }
            judge.score(self, piece)
        };
        let mut dice = Dice::new(seed);
        let mut tries = Vec::with_capacity(TRIED);
        for _ in 0..TRIED {
            let place = (4.0 * dice.roll()) as usize;
            let at = [eye, root, middle, tip][place.min(3)];
            let at = at + Point::new(dice.bell(), dice.bell()) * (NEAR * reach);
            let side = SIDES[0] * libm::powf(SIDES[1] / SIDES[0], dice.roll());
            let back = if place == 3 { 180.0 } else { 0.0 };
            let piece = Kaleidoscope {
                way: Way::P6m,
                at,
                side: reach * side,
                angle: angle + back + (2.0 * dice.roll() - 1.0) * ASIDE,
                scale: SCALE,
            };
            let way = (ways.len() as f32 * dice.roll()) as usize;
            let way = way.min(ways.len() - 1);
            tries.push((
                way,
                Kaleidoscope {
                    way: ways[way].0,
                    ..piece
                },
            ));
        }
        let score =
            |(way, piece): &(usize, Kaleidoscope)| (value(&judges[*way], piece), *way, *piece);
        let mut found = Vec::from_par_iter(tries.par_iter().map(score));
        found.retain(|(score, ..)| *score > 0.0);
        found.sort_by(|a, b| b.0.total_cmp(&a.0));

        let mut kept: Vec<Proposal> = Vec::new();
        for (score, way, piece) in found {
            if kept.len() >= count {
                break;
            }
            let same = kept
                .iter()
                .filter(|other| other.kaleidoscope.way == piece.way);
            let mut known = kept.iter().map(|kept| &kept.kaleidoscope).chain(avoid);
            if same.count() >= count.div_ceil(2) || known.any(|known| is_like(&piece, known)) {
                continue;
            }
            let mut best = Proposal {
                kaleidoscope: piece,
                score,
            };
            for step in 0..MOVES {
                let wide = 1.0 - step as f32 / MOVES as f32;
                let now = best.kaleidoscope;
                let by = Point::new(dice.bell(), dice.bell());
                let moved = Kaleidoscope {
                    at: now.at + by * (0.06 * wide * now.side),
                    side: now.side * libm::expf(0.08 * wide * dice.bell()),
                    angle: now.angle + (0.1 * wide * dice.bell()).to_degrees(),
                    ..now
                };
                let score = value(&judges[way], &moved);
                if score > best.score {
                    best = Proposal {
                        kaleidoscope: moved,
                        score,
                    };
                }
            }
            kept.push(best);
        }
        kept.sort_by(|a, b| b.score.total_cmp(&a.score));
        kept
    }
}

/// Whether two pieces would give nearly the same wallpaper.
fn is_like(one: &Kaleidoscope, other: &Kaleidoscope) -> bool {
    one.way == other.way
        && (one.at - other.at).length() < 0.35 * other.side
        && libm::logf(one.side / other.side).abs() < 0.35
        && Point::toward(one.angle).dot(Point::toward(other.angle)) > 0.9
}

fn halved(photo: &RgbImage) -> RgbImage {
    let (width, height) = photo.dimensions();
    RgbImage::from_fn(width.div_ceil(2), height.div_ceil(2), |x, y| {
        let (right, down) = ((2 * x + 1).min(width - 1), (2 * y + 1).min(height - 1));
        let four = [(2 * x, 2 * y), (right, 2 * y), (2 * x, down), (right, down)];
        let four = four.map(|(x, y)| photo.get_pixel(x, y).0.map(u16::from));
        let mean = |k: usize| ((four.iter().map(|pixel| pixel[k]).sum::<u16>() + 2) / 4) as u8;
        Rgb([mean(0), mean(1), mean(2)])
    })
}

struct Sampler<'a> {
    /// The sharpest first.
    views: Vec<View<'a>>,
    whole: Rect,
    plain: Option<[u8; 3]>,
}

impl Sampler<'_> {
    fn view(&self, at: Point) -> Option<&View<'_>> {
        self.views.iter().find(|view| view.area.contains(at))
    }

    /// The color at a point of the photo. Outside, the photo is mirrored.
    fn color(&self, at: Point) -> [f32; 3] {
        match (self.view(at), self.plain) {
            (Some(view), _) => view.color(at),
            (None, Some(plain)) => plain.map(f32::from),
            (None, None) => {
                let corner = Point::new(self.whole.left, self.whole.top);
                let size = self.whole.size();
                let from = at - corner;
                let at = corner + Point::new(mirrored(from.x, size.x), mirrored(from.y, size.y));
                self.view(at).unwrap_or(&self.views[0]).color(at)
            }
        }
    }

    /// The nearest pixel. `None` outside of the photo.
    fn pixel(&self, at: Point) -> Option<[u8; 3]> {
        self.view(at).map(|view| view.pixel(at)).or(self.plain)
    }
}

/// A layer in a certain size.
struct View<'a> {
    photo: &'a RgbImage,
    area: Rect,
    /// Pixels of `photo` per width of the whole photo.
    scale: Point,
    is_enlarged: bool,
}

impl View<'_> {
    /// Where a point is in the picture.
    fn place(&self, at: Point) -> Point {
        Point::new(
            (at.x - self.area.left) * self.scale.x,
            (at.y - self.area.top) * self.scale.y,
        )
    }

    fn pixel(&self, at: Point) -> [u8; 3] {
        let (at, (width, height)) = (self.place(at), self.photo.dimensions());
        let (x, y) = ((at.x as u32).min(width - 1), (at.y as u32).min(height - 1));
        self.photo.get_pixel(x, y).0
    }

    fn color(&self, at: Point) -> [f32; 3] {
        let (at, (width, height)) = (self.place(at), self.photo.dimensions());
        let near = |at: f32, count: u32| {
            let at = (at - 0.5).clamp(0.0, (count - 1) as f32);
            let first = (at as u32).min(count - 2);
            (first, at - first as f32)
        };
        let ((x, right), (y, down)) = (near(at.x, width), near(at.y, height));
        if self.is_enlarged {
            return self.sharp([x, y], [right, down]);
        }
        let mut sum = [0.0; 3];
        for (y, down) in [(y, 1.0 - down), (y + 1, down)] {
            for (x, right) in [(x, 1.0 - right), (x + 1, right)] {
                let pixel = self.photo.get_pixel(x, y).0;
                (0..3).for_each(|k| sum[k] += right * down * f32::from(pixel[k]));
            }
        }
        sum
    }

    /// With the cubic filter of Catmull and Rom.
    fn sharp(&self, [x, y]: [u32; 2], [right, down]: [f32; 2]) -> [f32; 3] {
        let weights = |t: f32| {
            let (square, cube) = (t * t, t * t * t);
            [
                (-cube + 2.0 * square - t) / 2.0,
                (3.0 * cube - 5.0 * square + 2.0) / 2.0,
                (-3.0 * cube + 4.0 * square + t) / 2.0,
                (cube - square) / 2.0,
            ]
        };
        let (across, along) = (weights(right), weights(down));
        let (width, height) = self.photo.dimensions();
        let near = |first: u32, k: usize, count: u32| (first + k as u32).clamp(1, count) - 1;
        let mut sum = [0.0; 3];
        for (row, along) in along.iter().enumerate() {
            for (column, across) in across.iter().enumerate() {
                let pixel = self
                    .photo
                    .get_pixel(near(x, column, width), near(y, row, height));
                (0..3).for_each(|k| sum[k] += along * across * f32::from(pixel.0[k]));
            }
        }
        sum.map(|value| value.clamp(0.0, 255.0))
    }
}

/// Tells how good the wallpaper from a piece will be. It looks only at the piece, because there is nothing
/// else on the wall.
///
/// A good flower is a figure in one color on a calm background in another. It covers about half of the wall,
/// has a simple outline and strong colors, and is not cut off at the edge of the piece.
struct Judge {
    liking: f32,
    edges: Vec<[f32; 3]>,
    /// Points on a grid over the piece, row by row. `None` outside of it. The number is 0 in the middle of the
    /// flower, and 1 at the far edge.
    points: Vec<Option<([f32; 2], f32)>>,
}

impl Judge {
    /// Points across a piece.
    const COLUMNS: usize = 26;

    fn new(way: Way, liking: f32) -> Self {
        let tiling = Tiling::new(way).unwrap_or_else(|| Tiling::new(Way::P6m).expect("has tiles"));
        let edges = tiling.edges();
        let bounds = Rect::around(tiling.corners.iter().map(|[u, v]| Point::new(*u, *v)));
        let step = bounds.size().x / Self::COLUMNS as f32;
        let rows = (bounds.size().y / step - 1e-3).ceil() as usize;
        let point = |k: usize| {
            let (column, row) = (k % Self::COLUMNS, k / Self::COLUMNS);
            let u = bounds.left + (column as f32 + 0.5) * step;
            let v = bounds.top + (row as f32 + 0.5) * step;
            let inside = |[a, b, c]: &[f32; 3]| a * u + b * v + c;
            let far = |edge: &usize| 1.0 - inside(&edges[*edge]) / edges[*edge][2];
            let far = tiling.far.iter().map(far).fold(0.0, f32::max);
            let is_in = edges.iter().all(|edge| inside(edge) > 0.0);
            is_in.then_some(([u, v], far))
        };
        let points = (0..rows * Self::COLUMNS).map(point).collect();
        Self {
            liking,
            edges,
            points,
        }
    }

    fn holds(&self, piece: &Kaleidoscope, point: Point) -> bool {
        let [u, v] = piece.in_petals(point);
        self.edges.iter().all(|[a, b, c]| a * u + b * v + c > 0.0)
    }

    /// 0 if a part of the piece is outside of the photo.
    fn score(&self, source: &Source, piece: &Kaleidoscope) -> f32 {
        let sampler = source.sampler(piece, Self::COLUMNS as f32);
        let mut colors = vec![[0.0; 3]; self.points.len()];
        let mut mean = [0.0; 3];
        for (color, point) in colors.iter_mut().zip(&self.points) {
            let Some(([u, v], _)) = point else {
                continue;
            };
            let Some(pixel) = sampler.pixel(piece.in_photo(*u, *v)) else {
                return 0.0;
            };
            *color = lab(pixel);
            (0..3).for_each(|k| mean[k] += color[k]);
        }
        let count = self.points.iter().flatten().count() as f32;
        let mean = mean.map(|sum| sum / count);
        let axis = main_axis(self.inside(&colors), mean, count);
        // The figure and the background are two tones along the axis on which the colors differ most.
        let tone = |color: &[f32; 3]| (0..3).map(|k| (color[k] - mean[k]) * axis[k]).sum::<f32>();
        let tones = Vec::from_iter(colors.iter().map(tone));
        let (threshold, contrast) = two_tones(self.inside(&tones));
        let far = |from: f32| {
            let is_far = move |(_, point): &(&f32, &Option<_>)| {
                point.is_some_and(|(_, far): ([f32; 2], f32)| far > from)
            };
            let far = tones.iter().zip(&self.points).filter(is_far);
            let is_high = Vec::from_iter(far.map(|(tone, _)| *tone > threshold));
            let high = is_high.iter().filter(|is_high| **is_high).count();
            high as f32 / is_high.len().max(1) as f32
        };
        // The background is what there is most of, far from the middle of the flower.
        let is_ground_high = far(0.75) > 0.5;
        let high_at_rim = far(0.9);
        let ground_at_rim = if is_ground_high {
            high_at_rim
        } else {
            1.0 - high_at_rim
        };

        let is_ground = |k: usize| (tones[k] > threshold) == is_ground_high;
        let (mut figure, mut chroma, mut border) = (0.0, 0.0, 0.0);
        // The steps between neighbors in the background and in the figure, and their number.
        let mut steps = [[0.0_f32; 2]; 2];
        for (k, _) in self
            .points
            .iter()
            .enumerate()
            .filter(|(_, point)| point.is_some())
        {
            figure += f32::from(!is_ground(k));
            chroma += Point::new(colors[k][1], colors[k][2]).length();
            let right = (k % Self::COLUMNS + 1 < Self::COLUMNS).then_some(k + 1);
            for other in right.into_iter().chain([k + Self::COLUMNS]) {
                if self.points.get(other).is_none_or(Option::is_none) {
                    continue;
                }
                if is_ground(k) != is_ground(other) {
                    border += 1.0;
                    continue;
                }
                let apart = |c: usize| colors[k][c] - colors[other][c];
                let step = (0..3).map(|c| apart(c) * apart(c)).sum::<f32>().sqrt();
                let sum = &mut steps[usize::from(!is_ground(k))];
                *sum = [sum[0] + step, sum[1] + 1.0];
            }
        }
        let [noise, detail] = steps.map(|[sum, count]| sum / count.max(1.0));
        let (figure, chroma, border) = (figure / count, chroma / count, border / count.sqrt());
        let uneven = ((figure - 0.45).abs() - 0.17).max(0.0);
        self.liking
            * (contrast.min(60.0) / 60.0)
            * libm::expf(-uneven * uneven / 0.02)
            * libm::expf(-(noise - 1.5).max(0.0) / 5.0)
            * libm::expf(-(border - 2.6).max(0.0) / 1.5)
            * (0.55 + 0.45 * ground_at_rim)
            * (0.72 + 0.28 * chroma.min(35.0) / 35.0)
            * (0.6 + 0.4 * detail.min(9.0) / 9.0)
    }

    /// The values at the points of the piece.
    fn inside<'a, T: Copy>(&'a self, values: &'a [T]) -> impl Iterator<Item = T> + Clone + 'a {
        let pairs = values.iter().zip(&self.points);
        pairs
            .filter(|(_, point)| point.is_some())
            .map(|(value, _)| *value)
    }
}

/// The direction in which some colors differ most, found by applying their covariance again and again.
fn main_axis(colors: impl Iterator<Item = [f32; 3]>, mean: [f32; 3], count: f32) -> [f32; 3] {
    let mut covariance = [[0.0; 3]; 3];
    for color in colors {
        for (a, row) in covariance.iter_mut().enumerate() {
            for (b, value) in row.iter_mut().enumerate() {
                *value += (color[a] - mean[a]) * (color[b] - mean[b]) / count;
            }
        }
    }
    let mut axis = [1.0, 0.3, 0.3];
    for _ in 0..12 {
        let next = covariance.map(|row| (0..3).map(|k| row[k] * axis[k]).sum::<f32>());
        let long = next.iter().map(|value| value * value).sum::<f32>().sqrt() + 1e-9;
        axis = next.map(|value| value / long);
    }
    axis
}

/// Splits values in two groups that differ as much as possible (N. Otsu's method). Returns the threshold and the
/// distance between the means of the groups.
fn two_tones(values: impl Iterator<Item = f32> + Clone) -> (f32, f32) {
    const BINS: usize = 32;
    let low = values.clone().fold(f32::INFINITY, f32::min);
    let high = values.clone().fold(f32::NEG_INFINITY, f32::max);
    let step = (high - low + 1e-6) / BINS as f32;
    // The number of values in each bin, and their sum.
    let mut bins = [[0.0_f32; 2]; BINS];
    for value in values {
        let bin = &mut bins[(((value - low) / step) as usize).min(BINS - 1)];
        *bin = [bin[0] + 1.0, bin[1] + value];
    }
    let sum = |bins: &[[f32; 2]]| {
        bins.iter()
            .fold([0.0, 0.0], |a, b| [a[0] + b[0], a[1] + b[1]])
    };
    let (mut best, mut found) = (-1.0, (low, 0.0));
    for cut in 1..BINS {
        let ([one, below], [other, above]) = (sum(&bins[..cut]), sum(&bins[cut..]));
        if one == 0.0 || other == 0.0 {
            continue;
        }
        let apart = below / one - above / other;
        let between = one * other * apart * apart;
        if between > best {
            best = between;
            found = (low + cut as f32 * step, apart.abs());
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::made_up;

    /// Smooth, so that small errors of the position do not matter.
    fn smooth(area: Rect) -> Layer {
        let pixels = RgbImage::from_fn(
            (200.0 * area.size().x).round() as u32,
            (200.0 * area.size().y).round() as u32,
            |x, y| {
                let [x, y] =
                    [(x, area.left), (y, area.top)].map(|(at, from)| at as f32 + from * 200.0);
                Rgb([x, y, 100.0 + x / 2.0 - y / 4.0].map(|value| value as u8))
            },
        );
        Layer::new(pixels, area)
    }

    fn source() -> Source {
        let whole = Rect::of_size(Point::new(1.0, 0.8));
        Source::new(vec![smooth(whole).into()], HEAD)
    }

    const HEAD: Head = Head {
        eye: Point::new(0.5, 0.4),
        bill: [Point::new(0.55, 0.41), Point::new(0.65, 0.42)],
        angle: 5.0,
        reach: 0.15,
    };

    #[test]
    fn wallpaper_has_no_holes_and_no_seams() {
        let source = source();
        for way in Way::WALLPAPER {
            let piece = Kaleidoscope {
                way,
                at: HEAD.eye,
                side: 0.2,
                angle: 20.0,
                scale: 0.2,
            };
            let picture = source.picture(&piece, [240, 200]);
            let mut steepest = 0;
            for (x, y, pixel) in picture.enumerate_pixels() {
                assert_eq!(pixel.0[3], 255);
                assert!(pixel.0[0] > 20, "{way:?} has a hole at {x}, {y}");
                for next in [(x + 1, y), (x, y + 1)] {
                    if let Some(next) = picture.get_pixel_checked(next.0, next.1) {
                        let step = (0..3).map(|k| pixel.0[k].abs_diff(next.0[k])).max();
                        steepest = steepest.max(step.unwrap_or(0));
                    }
                }
            }
            // Without mixing, the two sides of a joined edge differ by up to 60.
            assert!(steepest < 25, "{way:?} has a seam: {steepest}");
        }
    }

    #[test]
    fn a_flower_has_petals_around_its_middle() {
        let source = source();
        let mut flower = Kaleidoscope::flower(&HEAD);
        flower.way = Way::Flower(4);
        let picture = source.picture(&flower, [100, 100]);
        for (x, y) in [(20, 30), (48, 3), (70, 60)] {
            assert_eq!(picture.get_pixel(x, y), picture.get_pixel(99 - x, y));
            assert_eq!(picture.get_pixel(x, y), picture.get_pixel(y, x));
        }
        // The petal that points up shows what is behind the tip of the bill.
        let eye = flower.in_petals(HEAD.eye)[0];
        assert!((0.1..0.9).contains(&eye), "{eye}");
    }

    #[test]
    fn nothing_is_around_a_flower_on_a_plain_color() {
        let bird = made_up::birds(1).remove(0);
        let plain = [1, 2, 3];
        let source = Source::on_plain(&bird, plain);
        let flower = source.piece(false, &Choices::default());
        let picture = source.picture(&flower, [900, 200]);
        let is_plain = |x: u32| picture.get_pixel(x, 100).0[..3] == plain;
        assert!((0..150).chain(750..900).all(is_plain));
        assert!(!(350..550).all(is_plain));
    }

    #[test]
    fn proposals_hold_the_head_and_differ() {
        let birds = made_up::birds(12);
        let mut found = 0;
        for bird in birds.iter().filter(|bird| Head::of(&bird.about).is_some()) {
            let source = Source::on_plain(bird, [240, 230, 200]);
            let proposals = source.propose(4, 1, &[]);
            assert_eq!(proposals, source.propose(4, 1, &[]));
            assert!(proposals
                .windows(2)
                .all(|pair| pair[0].score >= pair[1].score));
            for Proposal { kaleidoscope, .. } in &proposals {
                let judge = Judge::new(kaleidoscope.way, 1.0);
                let [root, tip] = source.head.bill;
                let parts = [source.head.eye, (root + tip) / 2.0];
                assert!(parts.iter().any(|part| judge.holds(kaleidoscope, *part)));
            }
            found += proposals.len();
        }
        assert!(found > 8, "{found}");
    }

    #[test]
    fn odd_photos_do_no_harm() {
        for size in [[0, 0], [1, 50], [3, 3], [49, 2]] {
            let photo = RgbImage::from_pixel(size[0], size[1], Rgb([9, 9, 9]));
            let layer = Layer::new(photo, Rect::of_size(Point::new(1.0, 0.8)));
            let source = Source::new(vec![layer.into()], HEAD);
            assert!(source.propose(3, 0, &[]).is_empty());
            for size in [[0, 0], [1, 1], [40, 7]] {
                source.picture(&Kaleidoscope::flower(&HEAD), size);
            }
        }
    }
    #[test]
    fn a_picture_needs_only_the_area_of_its_piece() {
        let whole = Rect::of_size(Point::new(1.0, 0.8));
        for way in [Way::Flower(3), Way::P6m, Way::P4, Way::P31m] {
            for (x, y, side) in [(0.5, 0.4, 0.1), (0.95, 0.05, 0.2), (0.1, 0.7, 0.3)] {
                let piece = Kaleidoscope {
                    way,
                    at: Point::new(x, y),
                    side,
                    angle: 200.0,
                    scale: 0.2,
                };
                // Nothing in it is from the first layer, which is black.
                let black = Layer::new(RgbImage::new(200, 160), whole);
                let area = piece.area([90, 60]).folded(whole.size()).grown(0.01);
                let layers = vec![black.into(), smooth(area).into()];
                let picture = Source::new(layers, HEAD).picture(&piece, [90, 60]);
                assert!(picture.pixels().all(|pixel| pixel.0[2] > 50), "{piece:?}");
            }
        }
    }

    #[test]
    fn a_piece_is_the_same_on_a_plain_color() {
        let mut bird = made_up::birds(1).remove(0);
        bird.about.part = None;
        // The bird is a small part of its photo.
        let mut far = bird.clone();
        let part = Rect {
            left: 0.5,
            top: 0.2,
            right: 0.6,
            bottom: 0.2 + 0.1 * bird.part().size().y,
        };
        far.about.part = Some(part);
        let [near, far] = [bird, far].map(|bird| Source::on_plain(&bird, [9, 9, 9]));
        let piece = Kaleidoscope::flower(&far.head);
        assert!((piece.side * 10.0 - Kaleidoscope::flower(&near.head).side).abs() < 1e-3);
        assert!(part.contains(far.head.eye));
        let mean = |source: &Source, head: &Head| {
            let picture = source.picture(&Kaleidoscope::flower(head), [60, 60]);
            picture
                .pixels()
                .map(|pixel| u32::from(pixel.0[0]))
                .sum::<u32>()
        };
        let [near, far] = [mean(&near, &near.head), mean(&far, &far.head)];
        assert!(near.abs_diff(far) < near / 50, "{near} {far}");
    }

    #[test]
    fn another_seed_gives_another_flower() {
        let bird = made_up::birds(1).remove(0);
        let source = Source::on_plain(&bird, [240, 230, 200]);
        let flower = |seed| {
            let choices = Choices {
                seed,
                copies: Some(7),
                ..Choices::default()
            };
            source.piece(false, &choices)
        };
        assert_eq!(flower(0).at, Kaleidoscope::flower(&source.head).at);
        assert_ne!(flower(1).at, flower(0).at);
        assert_ne!(flower(1).at, flower(2).at);
        assert!((0..3).all(|seed| flower(seed).way == Way::Flower(7)));
    }
}
