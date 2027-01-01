//! What the wind does to the picture of the stage: grass and leaves go a little to and fro, and clouds drift. A small map says what
//! moves and how far, and a mesh over the whole picture follows it. Who can draw a bird can also draw this.

use beaker_collage::geometry::{Dice, Point, Rect};
use beaker_collage::image::{RgbImage, Rgba, RgbaImage};
use beaker_collage::Scenery;

use super::paint::{Layer, Look};
use super::route::Route;
use super::{Scene, Shown};
use crate::draw::FINER;
use crate::gif;
use crate::skin::smooth;

const TAU: f32 = std::f32::consts::TAU;

/// Points of the mesh along the longer side of the canvas. With more than twice as many, nobody sees a difference.
const POINTS: f32 = 72.0;
/// Full scale of the map: how far something goes in the strongest usual gust, and how fast clouds drift at most, in a second. Both
/// are parts of the height of the picture.
const SWAYS: f32 = 0.01;
const DRIFTS: f32 = 0.0022;
/// What the map has as the direction of a place that stays still, and how far from it is still nothing.
const STILL: f32 = 128.0;
const NOTHING: f32 = 1.0;
/// Where the third number of the map is greater than this, something drifts, and elsewhere it sways.
const IS_CLOUD: f32 = 64.0;
/// Leaves that are about this close to each other sway together. In heights of the picture.
const CLUMP: f32 = 0.1;
/// How long it takes to go to and fro, in seconds. Each clump has its own mixture of these.
const SWINGS: [f32; 4] = [3.5, 2.6, 2.0, 1.6];
/// How far everything leans away from the wind, and how far a clump goes by itself, along the wind and across it.
const LEANS: f32 = 0.6;
const ALONG: f32 = 0.5;
const ACROSS: f32 = 0.25;
/// Leaves are never quite still: a clump always goes as far by itself as in a wind of this strength, in addition to the real one. So
/// something moves at any time, by a few points on the screen of a phone.
const STIRS: f32 = 0.3;
/// Nothing goes farther than in a wind that is so many times as strong as usual, or it would look like rubber.
const MOST: f32 = 2.0;
/// Each triangle of the mesh keeps at least this part of its area. Below 0, it would be folded.
const LEAST: f32 = 0.15;
/// After so many seconds at most, clouds are where they were.
const BACK: f32 = 60.0;
/// The movement ends at the edges of the canvas, because there is nothing behind them. So wide is the strip in which it gets less, in
/// heights of the canvas.
const EDGE: f32 = 0.08;

/// What moves in the picture of a stage.
#[derive(Debug, Clone)]
pub struct Air {
    places: Vec<Place>,
    /// For each of [`Scene::actors`], the place where it sits, if that is in the picture.
    seats: Vec<Option<Place>>,
    /// Where each point of the mesh is in the picture behind the birds, as fractions of its size.
    pub uv: Vec<Point>,
    pub triangles: Vec<[u32; 3]>,
    /// Whether it moves in steps.
    steps: bool,
}

/// A point of the mesh.
#[derive(Debug, Clone)]
struct Place {
    at: Point,
    /// How far it goes at most, in pixels, or how far it drifts in a second. The wind comes from the left in this.
    far: Point,
    drifts: bool,
    /// Near the edges, it moves less toward them.
    free: Point,
    swings: Swings,
}

/// How much of each of the [`SWINGS`] a place has: along the wind, and across it, each from two beginnings.
type Swings = [[f32; 4]; SWINGS.len()];

impl Air {
    /// `maps` is the decoded [`WIND`](beaker_collage::backdrop::WIND). Each pixel of a map is a part of the whole picture of the
    /// stage. Its red and its green say where this place goes, to the right and down, and its blue says how: see [`IS_CLOUD`]. `None`
    /// if nothing behind the birds moves, or there is no wind.
    pub fn new(scene: &Scene, maps: &RgbImage) -> Option<Self> {
        let scenery = scene.stage.scenery?;
        let number = Scenery::ALL.iter().position(|one| *one == scenery)?;
        if scene.wind.strength == 0.0 {
            return None;
        }
        let map = Map {
            maps,
            high: maps.height() as usize / Scenery::ALL.len(),
            number,
        };
        let size = Point::new(scene.size[0] as f32, scene.size[1] as f32);
        let cell = size.x.max(size.y) / (POINTS - 1.0);
        let [across, down] = [size.x, size.y].map(|side| (side / cell).round().max(1.0));
        let (part, whole) = (scene.part, scene.part.size());
        // The whole picture would be this high on the canvas.
        let high = size.y / whole.y;
        let clumps = Clumps::new(size.x / whole.x / high);
        let count = (across as usize + 1, down as usize + 1);
        let uv = (0..count.0 * count.1).map(|k| {
            let (x, y) = (k % count.0, k / count.0);
            Point::new(x as f32 / across, y as f32 / down)
        });
        let uv = Vec::from_iter(uv);
        let place = |uv: Point| {
            let at = Point::new(uv.x * size.x, uv.y * size.y);
            let (x, y) = (part.left + uv.x * whole.x, part.top + uv.y * whole.y);
            let (way, drifts) = map.at(x, y);
            let room = EDGE * size.y;
            Place {
                at,
                far: way * (high * if drifts { DRIFTS } else { SWAYS }),
                drifts,
                free: Point::new(
                    smooth(at.x.min(size.x - at.x) / room),
                    smooth(at.y.min(size.y - at.y) / room),
                ),
                swings: clumps.at(x, y),
            }
        };
        let places = Vec::from_iter(uv.iter().copied().map(place));
        let mut moving = (places.iter()).filter(|place| place.far != Point::default());
        moving.next()?;
        let seats = scene.actors.iter().map(|actor| {
            let perch = &scene.perches[actor.perch?];
            let Route::Sit(sit) = &actor.route else {
                return None;
            };
            let uv = Point::new(sit.at.x / size.x, sit.at.y / size.y);
            // A plant in front isn't a part of the picture.
            let is_in_picture = !perch.is_drawn && !actor.is_in_front;
            is_in_picture.then(|| place(uv))
        });
        let seats = seats.collect();
        let corners = (0..count.1 - 1).flat_map(|y| (0..count.0 - 1).map(move |x| [x, y]));
        let triangles = corners.flat_map(|[x, y]| {
            let first = (y * count.0 + x) as u32;
            let below = first + count.0 as u32;
            [[first, first + 1, below], [first + 1, below + 1, below]]
        });
        Some(Self {
            places,
            seats,
            uv,
            triangles: triangles.collect(),
            steps: false,
        })
    }

    /// Where these places are at a moment.
    fn points<'a>(
        scene: &'a Scene,
        time: f32,
        places: impl Iterator<Item = &'a Place> + 'a,
    ) -> impl Iterator<Item = Point> + 'a {
        let long = scene.long();
        let turn = |times: f32| {
            let part = (scene.begin + time * scene.speed) / long;
            libm::sincosf(TAU * (times * part).fract())
        };
        let swings = SWINGS.map(|takes| turn((long / takes).round().max(1.0)));
        // Clouds go one way, and then back.
        let times = (long / BACK).ceil();
        let drifted = limited(scene.wind.strength) * turn(times).0 * long / times / TAU;
        let side = scene.wind.side();
        let stirs = STIRS * limited(scene.wind.strength);
        let off = move |place: &Place| {
            let Point { x, y } = place.far;
            if place.drifts {
                return Point::new(side * x, y) * drifted;
            }
            let wind = limited(scene.wind(time, place.at.x));
            let (mut along, mut across) = (0.0, 0.0);
            for ((sin, cos), [a, b, c, d]) in swings.iter().zip(place.swings) {
                along += sin * a + cos * b;
                across += sin * c + cos * d;
            }
            let own = wind.abs() + stirs;
            let along = LEANS * wind + ALONG * own * along;
            let across = ACROSS * own * across;
            Point::new(side * (x * along - y * across), y * along + x * across)
        };
        places.map(move |place| {
            let Point { x, y } = off(place);
            place.at + Point::new(x * place.free.x, y * place.free.y)
        })
    }

    /// For a GIF, see [`gif::step`].
    pub(super) fn in_steps(self) -> Self {
        Self {
            steps: true,
            ..self
        }
    }

    /// The moment whose picture it shows at this one.
    pub(super) fn step(&self, time: f32) -> f32 {
        match self.steps {
            true => gif::step(time),
            false => time,
        }
    }

    /// Birds on a twig go to and fro with it.
    pub(super) fn carry(&self, scene: &Scene, time: f32, shown: &mut [Shown]) {
        if self.seats.iter().all(Option::is_none) {
            return;
        }
        let time = self.step(time);
        let share = self.moved(scene, time).1;
        for bird in shown {
            let Some(seat) = &self.seats[bird.actor] else {
                continue;
            };
            for now in Self::points(scene, time, std::iter::once(seat)) {
                let off = (now - seat.at) * share;
                bird.at += off;
                bird.base += off;
            }
        }
    }

    /// Where the points of the mesh are at a moment, and how much of their movement that is. It is less than 1 if a triangle would
    /// fold otherwise. Everything moves less then, so that nothing is pressed together in one place.
    fn moved(&self, scene: &Scene, time: f32) -> (Vec<Point>, f32) {
        let mut points = Vec::from_iter(Self::points(scene, time, self.places.iter()));
        let cross = |a: Point, b: Point| a.x * b.y - a.y * b.x;
        let most = |triangle: &[u32; 3]| {
            let [a, b, c] = triangle.map(|k| {
                let (rest, now) = (self.places[k as usize].at, points[k as usize]);
                (rest, now - rest)
            });
            let (b, c) = ((b.0 - a.0, b.1 - a.1), (c.0 - a.0, c.1 - a.1));
            // With a share `s` of the movement, the area minus the least one is `whole + first * s + second * s * s`.
            let whole = (1.0 - LEAST) * cross(b.0, c.0);
            let first = cross(b.0, c.1) + cross(b.1, c.0);
            let second = cross(b.1, c.1);
            if whole + first + second >= 0.0 {
                return 1.0;
            }
            2.0 * whole / ((first * first - 4.0 * second * whole).sqrt() - first)
        };
        let share = self.triangles.iter().map(most).fold(1.0, f32::min);
        if share < 1.0 {
            for (now, place) in points.iter_mut().zip(&self.places) {
                *now = place.at + (*now - place.at) * share;
            }
        }
        (points, share)
    }

    /// The picture of the stage at a moment, for those who draw it with a GPU.
    pub fn layer(&self, scene: &Scene, time: f32) -> Layer {
        Layer {
            points: self.moved(scene, time).0,
            ..Layer::new(Look::Stage)
        }
    }

    /// The canvas at a moment, without the birds. `picture` is what is behind them, or the part of it that is in front of some of
    /// them, in the size that [`finer`] gives.
    pub(super) fn draw(&self, scene: &Scene, time: f32, picture: &RgbaImage) -> RgbaImage {
        let [width, height] = scene.size;
        let mut canvas = RgbaImage::new(width, height);
        let points = self.moved(scene, time).0;
        let size = Point::new(picture.width() as f32, picture.height() as f32);
        let cross = |a: Point, b: Point| a.x * b.y - a.y * b.x;
        let pixels = |from: f32, to: f32, count: u32| {
            let first = (from - 0.5).ceil().max(0.0) as u32;
            first..((to + 0.5).floor().max(0.0) as u32).min(count)
        };
        for triangle in &self.triangles {
            let corners = triangle.map(|k| points[k as usize]);
            let [from, right, down] = triangle.map(|k| {
                let uv = self.uv[k as usize];
                Point::new(uv.x * size.x - 0.5, uv.y * size.y - 0.5)
            });
            let (right, down) = (right - from, down - from);
            let (ahead, aside) = (corners[1] - corners[0], corners[2] - corners[0]);
            let whole = 1.0 / cross(ahead, aside);
            let bounds = Rect::around(corners);
            for y in pixels(bounds.top, bounds.bottom, height) {
                for x in pixels(bounds.left, bounds.right, width) {
                    let at = Point::new(x as f32 + 0.5, y as f32 + 0.5) - corners[0];
                    let (b, c) = (cross(at, aside) * whole, cross(ahead, at) * whole);
                    // Pixels on an edge belong to both triangles, and none is left out.
                    const MORE: f32 = 1e-4;
                    if b >= -MORE && c >= -MORE && b + c <= 1.0 + MORE {
                        canvas.put_pixel(x, y, between(picture, from + right * b + down * c));
                    }
                }
            }
        }
        canvas
    }
}

/// The mean of the four pixels around a point, where whole numbers are the centers of pixels.
fn between(picture: &RgbaImage, at: Point) -> Rgba<u8> {
    /// A pixel has so many steps. Whole numbers are faster than fractions.
    const STEPS: u32 = 256;
    let (width, pixels) = (picture.width(), picture.as_chunks::<4>().0);
    let near = |at: f32, count: u32| {
        let at = (at.clamp(0.0, (count - 1) as f32) * STEPS as f32) as u32;
        let first = at / STEPS;
        (first, (first + 1).min(count - 1), at % STEPS)
    };
    let (left, right, x) = near(at.x, width);
    let (top, bottom, y) = near(at.y, picture.height());
    let pixel = |x: u32, y: u32| pixels[(y * width + x) as usize].map(u32::from);
    let (a, b) = (pixel(left, top), pixel(right, top));
    let (c, d) = (pixel(left, bottom), pixel(right, bottom));
    Rgba(std::array::from_fn(|k| {
        let above = a[k] * (STEPS - x) + b[k] * x;
        let below = c[k] * (STEPS - x) + d[k] * x;
        ((above * (STEPS - y) + below * y + STEPS * STEPS / 2) / (STEPS * STEPS)) as u8
    }))
}

/// Hardly changes a usual wind.
fn limited(wind: f32) -> f32 {
    let square = (wind / MOST) * (wind / MOST);
    wind / (1.0 + square * square).sqrt().sqrt()
}

/// How large the picture behind the birds has to be if it moves, on a canvas of `size`, so that it doesn't get blurred: larger than
/// the canvas, but not larger than in the file, which has `picture` pixels. Where the canvas has two pixels per point or more, nobody
/// sees the difference, and `size` is enough.
pub fn finer(scene: &Scene, picture: [u32; 2], size: [u32; 2]) -> [u32; 2] {
    let part = scene.part.size();
    let has = [part.x * picture[0] as f32, part.y * picture[1] as f32];
    let times = [0, 1].map(|k| has[k] / size[k] as f32);
    let times = times[0].min(times[1]).clamp(1.0, FINER);
    size.map(|side| (side as f32 * times).round() as u32)
}

/// The map of one picture.
struct Map<'a> {
    maps: &'a RgbImage,
    high: usize,
    number: usize,
}

impl Map<'_> {
    /// Where a place of the picture goes, compared with the farthest way that is possible, and whether it drifts.
    fn at(&self, x: f32, y: f32) -> (Point, bool) {
        let wide = self.maps.width() as usize;
        let near = |part: f32, count: usize| {
            let at = (part * count as f32 - 0.5).clamp(0.0, (count - 1) as f32);
            (at as usize, (at as usize + 1).min(count - 1), at.fract())
        };
        let (left, right, x) = near(x, wide);
        let (top, bottom, y) = near(y, self.high);
        let pixel = |x: usize, y: usize| {
            let y = self.number * self.high + y;
            self.maps.get_pixel(x as u32, y as u32).0.map(f32::from)
        };
        let [red, green, blue] = std::array::from_fn(|k| {
            let row = |at: usize| pixel(left, at)[k] * (1.0 - x) + pixel(right, at)[k] * x;
            row(top) * (1.0 - y) + row(bottom) * y
        });
        let way = Point::new(red - STILL, green - STILL);
        let way = if way.length() < NOTHING {
            Point::default()
        } else {
            way
        };
        (way / 127.0, blue > IS_CLOUD)
    }
}

/// Smooth random patterns over the whole picture, which are the same in every scene.
struct Clumps {
    /// The width of the picture in heights of it.
    ratio: f32,
    across: usize,
    loose: Vec<Swings>,
}

impl Clumps {
    fn new(ratio: f32) -> Self {
        let mut dice = Dice::new(1);
        let count = |side: f32| (side / CLUMP) as usize + 4;
        let across = count(ratio);
        let loose = (0..across * count(1.0))
            .map(|_| [(); SWINGS.len()].map(|()| [(); 4].map(|()| dice.between(-1.0, 1.0))));
        Self {
            ratio,
            across,
            loose: loose.collect(),
        }
    }

    /// Cubic splines, which have no edges.
    fn at(&self, x: f32, y: f32) -> Swings {
        /// So that they go up to about 1.
        const LARGER: f32 = 1.6;
        let (x, y) = (x * self.ratio / CLUMP, y / CLUMP);
        let shares = |at: f32| {
            let (b, a) = (at.fract(), 1.0 - at.fract());
            let inner = |x: f32| (3.0 * x * x * x - 6.0 * x * x + 4.0) / 6.0;
            [a * a * a / 6.0, inner(b), inner(a), b * b * b / 6.0]
        };
        let (across, down) = (shares(x), shares(y));
        let mut sum = Swings::default();
        for k in 0..16 {
            let (column, row) = (k % 4, k / 4);
            let near = self.loose[(y as usize + row) * self.across + x as usize + column];
            let share = LARGER * across[column] * down[row];
            for (sum, near) in sum.iter_mut().flatten().zip(near.iter().flatten()) {
                *sum += share * near;
            }
        }
        sum
    }
}
