//! What the wind does to the picture of the stage: grass and leaves go a little to and fro, clouds drift, and there are low waves on
//! water. A small map says what moves and how far, and a mesh over the whole picture follows it. Who can draw a bird can also draw
//! this.

use beaker_collage::geometry::{Dice, Point, Rect};
use beaker_collage::image::{RgbImage, Rgba, RgbaImage};

use super::paint::{Layer, Look};
use super::{Scene, Shown};
use crate::draw::FINER;
use crate::gif;
use crate::skin::smooth;
use crate::state::{On, State};

const TAU: f32 = std::f32::consts::TAU;

/// Points of the mesh along the longer side of the canvas. With more than twice as many, nobody sees a difference.
const POINTS: f32 = 72.0;
/// Full scale of the map: how far something goes in the strongest usual gust, and how fast clouds drift at most, in a second. Both
/// are parts of the height of the picture.
const SWAYS: f32 = 0.01;
const DRIFTS: f32 = 0.0044;
/// What the map has as the direction of a place that stays still, and how far from it is still nothing.
const STILL: f32 = 128.0;
const NOTHING: f32 = 1.0;
/// The third number of the map for what drifts, and for water. Everything else sways.
const CLOUD: u8 = 128;
const WATER: u8 = 255;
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
const BACK: f32 = 40.0;
/// The waves on water: how close together they are, how much they slant, and how many seconds they take. They are higher in the
/// picture where the water is near, and the first number is for how many radians they have until it is e times as near.
const WAVES: [[f32; 3]; 8] = [
    [13.1, 4.9, 2.5],
    [-11.2, 2.3, 2.9],
    [9.7, -3.7, 3.2],
    [8.2, 3.9, 3.5],
    [7.1, -1.2, 3.9],
    [-6.0, -2.6, 4.3],
    [5.2, 1.7, 4.7],
    [4.4, -2.0, 5.1],
];
/// How far water goes up and down because of each wave on average, in heights of the picture, and how far it goes to the side compared
/// with that. Short waves are lower: one as close as this is as high as the average.
const RISES: f32 = 0.0013;
const USUAL: f32 = 7.2;
const ASIDE: f32 = 0.25;
/// Farther away than this, waves are lower, or they would fold. This is how far below the horizon the water is, in heights of the
/// picture.
const IS_FAR: f32 = 0.12;
/// The same for the place nearest to the horizon, where waves would otherwise be too small to be seen.
const FARTHEST: f32 = 0.012;
/// Far water needs more rows of the mesh, at most so many instead of one. They should be this far apart, compared with how far below
/// the horizon they are.
const ROWS: f32 = 4.0;
const APART: f32 = 0.06;
/// How much of its movement water has without any wind, how much a gust adds, and how many seconds later. With more than the last
/// number, waves would fold.
const CALM: f32 = 0.8;
const GUST: f32 = 0.9;
const LATE: f32 = 1.4;
const HIGHEST: f32 = 1.4;
/// The movement ends at the edges of the canvas, because there is nothing behind them. So wide is the strip in which it gets less, in
/// heights of the canvas.
const EDGE: f32 = 0.08;

/// What moves in the picture of a stage.
#[derive(Debug, Clone)]
pub struct Air {
    places: Vec<Place>,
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
    how: How,
    /// Near the edges, it moves less toward them.
    free: Point,
}

#[derive(Debug, Clone)]
enum How {
    Sways(Swings),
    Drifts,
    /// How much of the sine and the cosine of each of the [`WAVES`] this place has.
    Waves([[f32; 2]; WAVES.len()]),
}

/// How much of each of the [`SWINGS`] a place has: along the wind, and across it, each from two beginnings.
type Swings = [[f32; 4]; SWINGS.len()];

impl Air {
    /// `map` is the decoded [`Origin::wind`](beaker_collage::backdrop::Origin::wind) of the picture behind the birds. Each of its
    /// pixels is a part of the whole picture. Its red and its green say where this place goes, to the right and down, and its blue
    /// says how: 128 is for clouds, 255 for water, and 0 for everything else. For water, only the green counts. `None` if nothing
    /// behind the birds moves, or there is no wind.
    pub fn new(scene: &Scene, map: &RgbImage) -> Option<Self> {
        if scene.wind.strength == 0.0 {
            return None;
        }
        let size = Point::new(scene.size[0] as f32, scene.size[1] as f32);
        let cell = size.x.max(size.y) / (POINTS - 1.0);
        let [across, down] = [size.x, size.y].map(|side| (side / cell).round().max(1.0));
        let (part, whole) = (scene.part, scene.part.size());
        // The whole picture would be this high on the canvas.
        let high = size.y / whole.y;
        let ratio = size.x / whole.x / high;
        let clumps = Clumps::new(ratio);
        let horizon = scene.stage.horizon.unwrap_or(0.0);
        // How far below the horizon a place is.
        let near = |y: f32| (y - horizon).max(0.0) + FARTHEST;
        let columns = Vec::from_iter((0..=across as usize).map(|x| x as f32 / across));
        let rows = (0..down as usize).flat_map(|row| {
            let [here, next] = [row, row + 1].map(|row| part.top + row as f32 / down * whole.y);
            let is_wet = [here, next].into_iter().any(|y| {
                let mut kinds = columns
                    .iter()
                    .map(|x| moves(map, part.left + x * whole.x, y).1);
                kinds.any(|kind| kind == WATER)
            });
            let more = if is_wet {
                ((next - here) / (APART * near(here)))
                    .ceil()
                    .clamp(1.0, ROWS)
            } else {
                1.0
            };
            (0..more as usize)
                .map(move |k| ((row as f32 + k as f32 / more) / down, 1.0 / more / down))
        });
        // Each with its distance to the next one.
        let rows = Vec::from_iter(rows.chain([(1.0, 1.0 / down)]));
        let count = (columns.len(), rows.len());
        let all = rows
            .iter()
            .flat_map(|(y, apart)| columns.iter().map(move |x| (Point::new(*x, *y), *apart)));
        let place = |(uv, apart): (Point, f32)| {
            let at = Point::new(uv.x * size.x, uv.y * size.y);
            let (x, y) = (part.left + uv.x * whole.x, part.top + uv.y * whole.y);
            let (way, kind) = moves(map, x, y);
            let room = EDGE * size.y;
            let (far, how) = match kind {
                CLOUD => (way * DRIFTS, How::Drifts),
                WATER => {
                    let near = near(y);
                    let up = RISES * way.y * (near / IS_FAR).min(1.0);
                    let waves = waves((x - 0.5) * ratio, near, apart * whole.y);
                    (Point::new(ASIDE * up, up), How::Waves(waves))
                }
                _ => (way * SWAYS, How::Sways(clumps.at(x, y))),
            };
            Place {
                at,
                far: far * high,
                how,
                free: Point::new(
                    smooth(at.x.min(size.x - at.x) / room),
                    smooth(at.y.min(size.y - at.y) / room),
                ),
            }
        };
        let places = Vec::from_iter(all.clone().map(place));
        let mut moving = (places.iter()).filter(|place| place.far != Point::default());
        moving.next()?;
        let corners = (0..count.1 - 1).flat_map(|y| (0..count.0 - 1).map(move |x| [x, y]));
        let triangles = corners.flat_map(|[x, y]| {
            let first = (y * count.0 + x) as u32;
            let below = first + count.0 as u32;
            [[first, first + 1, below], [first + 1, below + 1, below]]
        });
        Some(Self {
            places,
            uv: all.map(|(uv, _)| uv).collect(),
            triangles: triangles.collect(),
            steps: false,
        })
    }

    /// Whether anything moves in a picture with this map while there is wind.
    pub fn can_move(map: &RgbImage) -> bool {
        map.pixels().any(|pixel| {
            let [right, down, _] = pixel.0.map(|value| f32::from(value) - STILL);
            Point::new(right, down).length() >= NOTHING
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
        let turns = |takes: f32| turn((long / takes).round().max(1.0));
        let (swings, rolls) = (SWINGS.map(turns), WAVES.map(|[.., takes]| turns(takes)));
        // Clouds go one way, and then back.
        let times = (long / BACK).ceil();
        let usual = limited(scene.wind.strength, MOST);
        let drifted = usual * turn(times).0 * long / times / TAU;
        let side = scene.wind.side();
        let off = move |place: &Place| {
            let Point { x, y } = place.far;
            let swings = match &place.how {
                How::Sways(its) => swings.iter().zip(its),
                How::Drifts => return Point::new(side * x, y) * drifted,
                How::Waves(its) => {
                    let wave = |((sin, cos), [a, b]): (&(f32, f32), &[f32; 2])| sin * a + cos * b;
                    let wind = limited(scene.wind(time - LATE, place.at.x), MOST).max(0.0);
                    let strong = limited(CALM * usual + GUST * wind, HIGHEST);
                    return place.far * (strong * rolls.iter().zip(its).map(wave).sum::<f32>());
                }
            };
            let wind = limited(scene.wind(time, place.at.x), MOST);
            let (mut along, mut across) = (0.0, 0.0);
            for ((sin, cos), [a, b, c, d]) in swings {
                along += sin * a + cos * b;
                across += sin * c + cos * d;
            }
            let own = wind.abs() + STIRS * usual;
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
    pub(super) fn carry(
        &self,
        scene: &Scene,
        time: f32,
        states: &[Option<State>],
        shown: &mut [Shown],
    ) {
        // A plant in front isn't a part of the picture.
        let sits = |state: &State| match state.on {
            On::Perch(Some(perch)) => {
                !scene.perches[perch].is_drawn && scene.plant_of(perch).is_none()
            }
            _ => false,
        };
        if !states.iter().flatten().any(sits) {
            return;
        }
        let points = self.moved(scene, self.step(time));
        for bird in shown {
            let Some(state) = states[bird.actor].as_ref().filter(|state| sits(state)) else {
                continue;
            };
            // Also where it sat before it flew away.
            let off = self.moved_at(scene.camera().to_canvas(state.home()), &points);
            bird.at += off;
            bird.base += off;
        }
    }

    /// How far the picture has moved in this place if its mesh has these points.
    fn moved_at(&self, at: Point, points: &[Point]) -> Point {
        /// So that no bird is between two triangles.
        const ALMOST: f32 = -1e-3;
        let cross = |a: Point, b: Point| a.x * b.y - a.y * b.x;
        let mut all = self.triangles.iter().filter_map(|triangle| {
            let corners = triangle.map(|k| k as usize);
            let [a, b, c] = corners.map(|k| self.places[k].at);
            let (b, c, at) = (b - a, c - a, at - a);
            let [b, c] = [cross(at, c), cross(b, at)].map(|part| part / cross(b, c));
            // The closer a corner is, the greater is its share.
            let shares = [1.0 - b - c, b, c];
            if shares.iter().any(|share| *share < ALMOST) {
                return None;
            }
            let off = corners.map(|k| points[k] - self.places[k].at);
            Some(off[0] * shares[0] + off[1] * shares[1] + off[2] * shares[2])
        });
        all.next().unwrap_or_default()
    }

    /// Where the points of the mesh are at a moment. Everything moves less if a triangle would fold otherwise, so that nothing is pressed
    /// together in one place.
    fn moved(&self, scene: &Scene, time: f32) -> Vec<Point> {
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
        points
    }

    /// The picture of the stage at a moment, for those who draw it with a GPU.
    pub fn layer(&self, scene: &Scene, time: f32) -> Layer {
        Layer {
            points: self.moved(scene, time),
            ..Layer::new(Look::Stage)
        }
    }

    /// The stage at a moment in this size, without the birds. `picture` is what is behind them, or the part of it that is in front of
    /// some of them, in the size that [`finer`] gives.
    pub(super) fn draw(
        &self,
        scene: &Scene,
        time: f32,
        picture: &RgbaImage,
        [width, height]: [u32; 2],
    ) -> RgbaImage {
        let mut canvas = RgbaImage::new(width, height);
        let points = scene.larger(&self.moved(scene, time), [width, height]);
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

/// Hardly changes a usual wind, but it never gets stronger than `most`.
fn limited(wind: f32, most: f32) -> f32 {
    let square = (wind / most) * (wind / most);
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

/// Where a place of the picture goes, compared with the farthest way that is possible, and what it is.
fn moves(map: &RgbImage, x: f32, y: f32) -> (Point, u8) {
    let near = |part: f32, count: u32| {
        let at = (part * count as f32 - 0.5).clamp(0.0, (count - 1) as f32);
        let share = at.fract();
        [
            (at as u32, 1.0 - share),
            ((at as u32 + 1).min(count - 1), share),
        ]
    };
    let (across, down) = (near(x, map.width()), near(y, map.height()));
    let pixels = [0, 1, 2, 3].map(|k| {
        let ((x, a), (y, b)) = (across[k % 2], down[k / 2]);
        (map.get_pixel(x, y).0, a * b)
    });
    let nearest = (pixels.iter()).max_by(|a, b| a.1.total_cmp(&b.1));
    let kind = nearest.map_or(0, |(pixel, _)| pixel[2]);
    // What is beside it and moves in another way stays still, as far as this place is concerned.
    let same = pixels.iter().filter(|(pixel, _)| pixel[2] == kind);
    let way = same.fold(Point::default(), |sum, ([red, green, _], share)| {
        sum + Point::new(f32::from(*red) - STILL, f32::from(*green) - STILL) * *share
    });
    let way = if way.length() < NOTHING {
        Point::default()
    } else {
        way
    };
    (way / 127.0, kind)
}

/// How much of each of the [`WAVES`] a place has, so far to the right of the middle of the picture and so far below the horizon, in
/// heights of the picture. Those that are too small for a mesh whose rows are this far apart are left out.
fn waves(x: f32, near: f32, apart: f32) -> [[f32; 2]; WAVES.len()] {
    /// A wave needs so many rows, and with twice as many it is complete.
    const NEEDS: f32 = 2.5;
    let mut begins = 0.0;
    WAVES.map(|[close, slants, _]| {
        begins += 0.382;
        let high = TAU * near / close.abs();
        let share = smooth(high / (NEEDS * apart) - 1.0) * (USUAL / close.abs()).sqrt();
        let at = slants * x + close * libm::logf(near) + TAU * begins;
        let (sin, cos) = libm::sincosf(at);
        [share * cos, share * sin]
    })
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
