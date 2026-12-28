//! Flowers and wallpaper from a piece of a photo. A piece is repeated by mirroring and turning it, in the
//! ways in which a plane can be tiled. From afar it is an ornament, from close by it is a bird, if each
//! piece has its eye.
//!
//! Unlike the other patterns, this needs the photo itself and not only the cutout, because the leaves and
//! the sky around the head become part of the ornament. A crop with a margin is enough. If there is no
//! photo, or if its background is dull, [`Source::on_plain`] puts the bird on a plain color.

use image::imageops::overlay;
use image::{Rgb, RgbImage, Rgba, RgbaImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::Choices;
use crate::bird::{About, Bird};
use crate::geometry::{wrap, Dice, Point, Rect};
use crate::ground::{lab, liveliness};

/// The root of 3, and one divided by it.
const R3: f32 = 1.732_050_8;
const T3: f32 = 1.0 / R3;

/// The least side of a piece, in pixels of the photo. Less is only blur.
const LEAST: f32 = 40.0;
/// Below this score, a proposal is dull. Then a [flower](Kaleidoscope::flower) or a plain background is
/// better. In a blind comparison of 48 photos, only 3 proposals were dull, all with less than this.
pub const DULL: f32 = 0.35;

/// The head of a bird in a photo. Lengths are in pixels.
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
    /// `None` if the eye or the bill was not found.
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
}

/// Which piece of the photo is repeated, and how.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Kaleidoscope {
    pub way: Way,
    /// The point in the photo that becomes the middle of a flower.
    pub at: Point,
    /// The length of a petal in the photo, in pixels.
    pub side: f32,
    /// The direction in which a petal lies in the photo.
    pub angle: f32,
    /// The length of a petal of the wallpaper, as a fraction of the width of the picture, from 0.01 to 1.
    /// One flower fills the picture.
    pub scale: f32,
}

/// The length of a petal of the flower, as a multiple of the reach of the head.
const FLOWER: f32 = 2.6;
/// The usual [`Kaleidoscope::scale`].
const SCALE: f32 = 1.0 / 7.0;
/// Along edges that are joined by turning, both sides are mixed over a strip of this width, on both sides
/// of the edge, so that no seam shows.
const SOFT: f32 = 0.13;

impl Kaleidoscope {
    /// A flower of heads: their bills meet in the middle, and each has its eye.
    pub fn flower(head: &Head) -> Self {
        Self {
            way: Way::Flower(9),
            at: head.bill[1],
            side: FLOWER * head.reach,
            angle: wrap(head.angle + 180.0),
            scale: 1.0,
        }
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
fn mirrored(degrees: f32, [x, y]: [f32; 2]) -> Map {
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
        let mirror = Some(mirrored(0.0, ORIGIN));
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
                let maps = turns(3, Some(mirrored(0.0, [0.0, down])));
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
                let maps = turns(4, Some(mirrored(-45.0, [0.5, 0.5])));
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

/// A photo, ready for sampling pieces of any size.
pub struct Source {
    /// The photo and smaller copies, each half as large.
    levels: Vec<RgbImage>,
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
    /// `photo` is in sRGB. It should show the [surroundings](Head::surroundings) of the head. What is outside of
    /// it is mirrored.
    pub fn new(photo: RgbImage, head: Head) -> Self {
        /// The smallest copy.
        const SMALLEST: u32 = 48;
        let photo = if photo.width().min(photo.height()) < 2 {
            RgbImage::new(2, 2)
        } else {
            photo
        };
        let mut levels = vec![photo];
        while let Some(last) = levels.last() {
            if last.width().min(last.height()) < SMALLEST {
                break;
            }
            levels.push(halved(last));
        }
        Self {
            levels,
            plain: None,
            head,
        }
    }

    /// A bird on a plain color instead of its photo. This looks like printed cloth. `None` if the eye or the
    /// bill was not found.
    pub fn on_plain(bird: &Bird, [r, g, b]: [u8; 3]) -> Option<Self> {
        let head = Head::of(&bird.about)?;
        let (width, height) = bird.pixels.dimensions();
        let far = head.surroundings();
        let margin = |far: f32| far.max(0.0).ceil().min(4096.0) as u32;
        let [left, top] = [margin(-far.left), margin(-far.top)];
        let right = margin(far.right - width as f32);
        let bottom = margin(far.bottom - height as f32);
        let size = [width + left + right, height + top + bottom];
        let mut picture = RgbaImage::from_pixel(size[0], size[1], Rgba([r, g, b, 255]));
        overlay(&mut picture, &*bird.pixels, left.into(), top.into());
        let photo = RgbImage::from_fn(size[0], size[1], |x, y| {
            let [r, g, b, _] = picture.get_pixel(x, y).0;
            Rgb([r, g, b])
        });
        let head = head.moved(Point::new(left as f32, top as f32), 1.0);
        Some(Self {
            plain: Some([r, g, b]),
            ..Self::new(photo, head)
        })
    }

    /// The flower, or the best wallpaper, with what a person chose. The number tells how good it is, from 0 to 1.
    pub fn pattern(&self, is_wallpaper: bool, choices: &Choices) -> (Kaleidoscope, f32) {
        let flower = Kaleidoscope::flower(&self.head);
        let copies = choices.copies.map(|copies| copies.max(1) as f32);
        if !is_wallpaper {
            let petals = choices.copies.unwrap_or(9).min(60) as u32;
            let flower = Kaleidoscope {
                way: Way::Flower(petals),
                ..flower
            };
            let score = 0.3 + 0.7 * liveliness(&self.picture(&flower, [120, 80]));
            return (flower, score);
        }
        // Each flower is two petals wide.
        let scale = copies.map_or(SCALE, |copies| 0.5 / copies);
        let best = self.propose(1, choices.seed, &[]).first().copied();
        let best = best.unwrap_or(Proposal {
            kaleidoscope: Kaleidoscope {
                way: Way::P6m,
                ..flower
            },
            score: 0.0,
        });
        let kaleidoscope = Kaleidoscope {
            scale,
            ..best.kaleidoscope
        };
        (kaleidoscope, best.score)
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
            let side = (kaleidoscope.scale.clamp(0.01, 1.0) * width as f32).max(8.0);
            let sampler = self.sampler(kaleidoscope, side.round());
            let cell = tiling.cell(side.round(), |u, v| {
                sampler.color(kaleidoscope.in_photo(u, v))
            });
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
                for (x, pixel) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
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
            });
        }
        picture
    }

    /// Reads the photo for a petal with this many pixels.
    fn sampler(&self, kaleidoscope: &Kaleidoscope, pixels: f32) -> Sampler<'_> {
        /// A petal that is enlarged by more than this needs a sharper filter.
        const ENLARGED: f32 = 0.8;
        let shrunk = kaleidoscope.side / pixels.max(1.0);
        let level = self.level(shrunk);
        Sampler {
            photo: &self.levels[level],
            scale: 1.0 / (1_u32 << level) as f32,
            is_enlarged: shrunk < ENLARGED,
        }
    }

    /// The level at which so many pixels of the photo are about one.
    fn level(&self, pixels: f32) -> usize {
        let level = libm::log2f(pixels.max(1.0)).round() as usize;
        level.min(self.levels.len() - 1)
    }

    /// Finds up to `count` pieces that make good wallpaper, the best first. They differ from each other and
    /// from those to `avoid`. Another seed gives others.
    pub fn propose(&self, count: usize, seed: u64, avoid: &[Kaleidoscope]) -> Vec<Proposal> {
        /// The ways to try, and how good they are. Those that please most are tried more often.
        const WAYS: [(Way, f32); 7] = [
            (Way::P6m, 1.0),
            (Way::P6m, 1.0),
            (Way::P4m, 0.92),
            (Way::P6, 0.95),
            (Way::P4g, 0.85),
            (Way::P31m, 0.7),
            (Way::P3m1, 0.9),
        ];
        const TRIED: usize = 1500;
        /// How far from the eye and the bill the middle of a flower is, in reaches.
        const NEAR: f32 = 0.06;
        /// The sides to try, in reaches.
        const SIDES: [f32; 2] = [0.6, 2.4];
        /// By how many degrees a petal differs from the direction of the bill, at most.
        const ASIDE: f32 = 74.485;
        const MOVES: usize = 50;
        let judges = WAYS.map(|(way, liking)| Judge::new(way, liking));
        let Head {
            eye,
            bill: [root, tip],
            angle,
            reach,
        } = self.head;
        let middle = (root + tip) / 2.0;
        let least = LEAST.max(0.42 * reach);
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
            let way = (WAYS.len() as f32 * dice.roll()) as usize;
            let way = way.min(WAYS.len() - 1);
            tries.push((
                way,
                Kaleidoscope {
                    way: WAYS[way].0,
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
    photo: &'a RgbImage,
    /// Pixels of `photo` per pixel of the original.
    scale: f32,
    is_enlarged: bool,
}

impl Sampler<'_> {
    /// The color at a point of the original. Outside, the photo is mirrored.
    fn color(&self, at: Point) -> [f32; 3] {
        let (width, height) = self.photo.dimensions();
        let place = |at: f32, count: u32| {
            let last = (count - 1) as f32;
            let at = (at * self.scale - 0.5).rem_euclid(2.0 * last);
            let at = at.min(2.0 * last - at);
            let first = (at as u32).min(count - 2);
            (first, at - first as f32)
        };
        let ((x, right), (y, down)) = (place(at.x, width), place(at.y, height));
        if self.is_enlarged && width > 3 && height > 3 {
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
        let level = source.level(piece.side / Self::COLUMNS as f32);
        let (photo, scale) = (&source.levels[level], 1.0 / (1_u32 << level) as f32);
        let mut colors = vec![[0.0; 3]; self.points.len()];
        let mut mean = [0.0; 3];
        for (color, point) in colors.iter_mut().zip(&self.points) {
            let Some(([u, v], _)) = point else {
                continue;
            };
            let at = piece.in_photo(*u, *v) * scale;
            if at.x <= -1.0 || at.y <= -1.0 {
                return 0.0;
            }
            let Some(pixel) = photo.get_pixel_checked(at.x as u32, at.y as u32) else {
                return 0.0;
            };
            *color = lab(pixel.0);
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
    fn smooth() -> RgbImage {
        RgbImage::from_fn(200, 160, |x, y| {
            Rgb([x as u8, y as u8, (100 + x / 2 - y / 4) as u8])
        })
    }

    const HEAD: Head = Head {
        eye: Point::new(100.0, 80.0),
        bill: [Point::new(110.0, 82.0), Point::new(130.0, 84.0)],
        angle: 5.0,
        reach: 30.0,
    };

    #[test]
    fn wallpaper_has_no_holes_and_no_seams() {
        let source = Source::new(smooth(), HEAD);
        for way in Way::WALLPAPER {
            let piece = Kaleidoscope {
                way,
                at: HEAD.eye,
                side: 40.0,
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
        let source = Source::new(smooth(), HEAD);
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
        let source = Source::on_plain(&bird, plain).unwrap();
        let (flower, _) = source.pattern(false, &Choices::default());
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
            let source = Source::on_plain(bird, [240, 230, 200]).unwrap();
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
            let source = Source::new(photo, HEAD);
            assert!(source.propose(3, 0, &[]).is_empty());
            for size in [[0, 0], [1, 1], [40, 7]] {
                source.picture(&Kaleidoscope::flower(&HEAD), size);
            }
        }
    }
}
