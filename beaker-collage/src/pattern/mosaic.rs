//! A bird made of birds. The photo of the large one only says where each small one goes: none of it is in the picture,
//! and every small bird keeps the colors of its own photo.
//!
//! [`Large`] has the colors that the picture should have, brought into the range of those that the small birds have. Then
//! each place gets the bird that looks most like it, in the direction in which it fits best: a dark head lies on a dark
//! stripe, and a slim bird along the bill. They lie like feathers, from the tail to the head, and are smaller where there
//! is more to see.

use std::collections::{BTreeMap, BTreeSet};

use image::imageops::fast_blur;
use image::{ImageBuffer, Luma, Rgba, RgbaImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::{best, canvas, sprawl};
use crate::bird::{averaged, resized, Bird, Part};
use crate::distance::{distances, signed_distances};
use crate::draw::Finish;
use crate::geometry::{wrap, Dice, Point};
use crate::ground::lab;

/// The picture is planned in cells. This many are along its longer side.
const CELLS: f32 = 360.0;
/// How far the plan goes beyond the picture, in cells, for birds that the edge cuts off.
const MARGIN: f32 = 24.0;
/// The longer side of the pictures from which the small birds are measured.
const SMALL: f32 = 160.0;
/// The part of the canvas that the whole bird takes, that the head takes in a portrait, and that it takes at most in width
/// or height.
const ROOM: f32 = 0.89;
const HEAD: f32 = 0.56;
const LONGEST: f32 = 0.74;
/// How large the small birds are, compared with their distance.
const FILL: f32 = 1.4;
/// How much a difference in color counts, compared with one in lightness.
const COLOR: f32 = 0.75;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mosaic {
    /// Position of the large bird.
    pub bird: usize,
    /// About how many small birds there are.
    pub count: usize,
    /// How much smaller the birds on the face are, from 0 for the same size to 1.
    pub face: f32,
    /// From 0 for the whole bird to 1 for a portrait.
    pub close: f32,
    /// Whether left and right may be swapped in small birds.
    pub may_mirror: bool,
    /// Changes where the small birds are.
    pub seed: u64,
}

impl Mosaic {
    pub const USUAL: usize = 600;

    /// A portrait of this bird, or of the one whose markings all of them can show best, if it has a head.
    pub fn of(birds: &[Bird], bird: Option<usize>) -> Self {
        let bird = bird.filter(|bird| *bird < birds.len());
        let bird = bird.or_else(|| best_portrait(birds));
        let bird = bird.unwrap_or_else(|| best(birds, 1).first().copied().unwrap_or(0));
        let has_head = birds.get(bird).is_some_and(|bird| bird.head.is_some());
        Self {
            bird,
            count: Self::USUAL,
            face: 0.72,
            close: f32::from(has_head),
            may_mirror: true,
            seed: 0,
        }
    }

    /// Draws the large bird, and says which birds are in the picture: the large one, and the others that help to make it. Only
    /// a single bird is made of itself.
    pub fn picture(
        &self,
        birds: &[Bird],
        size @ [width, height]: [u32; 2],
        finish: &Finish,
    ) -> (RgbaImage, Vec<usize>) {
        let mut picture = canvas(size, finish);
        let Some(bird) = birds.get(self.bird).filter(|_| width > 0 && height > 0) else {
            return (picture, Vec::new());
        };
        let others = (0..birds.len()).filter(|other| *other != self.bird || birds.len() == 1);
        let others = Vec::from_iter(others);
        let small = Vec::from_par_iter(others.par_iter().map(|other| Small::new(&birds[*other])));
        let large = Large::new(bird, size, self, &mut Tones::of(&small));
        let laid = self.lay(&large, &small);
        let others = Vec::from_iter(others.into_iter().map(|other| (other, &birds[other])));
        draw(&mut picture, &laid, &large, &others, &small);
        let mut cover = Cover::new(&large);
        let from_top = laid.iter().rev();
        let seen = from_top.filter(|one| cover.add(one, &small) > 0);
        let mut shown = BTreeSet::from_iter(seen.map(|one| others[one.bird].0));
        shown.insert(self.bird);
        (picture, shown.into_iter().collect())
    }

    /// The ways round in which there can be a small bird.
    fn ways(&self) -> &'static [bool] {
        if self.may_mirror {
            &[false, true]
        } else {
            &[false]
        }
    }

    /// The small birds, those that lie below others first.
    fn lay(&self, large: &Large, small: &[Small]) -> Vec<Laid> {
        let mut dice = Dice::new(self.seed);
        let base = large.base(self.count.max(1) as f32);
        let inside = (0..large.is_in.len()).filter(|cell| large.is_in[*cell]);
        let mut inside = Vec::from_iter(inside);
        for k in (1..inside.len()).rev() {
            inside.swap(k, dice.below(k + 1));
        }
        // Places are chosen at random and kept if they are far enough from all others.
        let mut grid = Grid::new(large.columns, large.rows, 6);
        let mut places: Vec<Place> = Vec::new();
        for &cell in &inside {
            let at = large.center(cell);
            let apart = large.size(cell, base);
            let is_free = |other: usize| {
                let other: &Place = &places[other];
                (other.at - at).length() >= apart.min(other.apart)
            };
            if grid.near(at, apart).all(is_free) {
                grid.add(at, places.len());
                places.push(Place { at, apart, cell });
            }
        }
        // Those on the face lie above the others, and each head above the tail of the bird before it. So one sees all heads.
        let depth = |place: &Place, roll: f32| {
            let near_face = 1.0 - large.from_face[place.cell];
            place.at.dot(Point::toward(large.angle)) + roll * place.apart
                - 0.3 * large.rows as f32 * near_face
        };
        let mut ranked = Vec::from_iter(places.into_iter().map(|place| {
            let depth = depth(&place, dice.roll());
            (depth, place)
        }));
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));

        // Few birds have a strong color, so each may be there more often.
        let varied = |place: &Place| 1.0 - 0.35 * large.strong[place.cell];
        // From the top to the bottom, so that only what can be seen of a bird matters.
        let mut chosen = Chosen::new(large, small.len());
        let mut cover = Cover::new(large);
        let mut laid = Vec::new();
        for (_, place) in &ranked {
            /// A bird of which less can be seen is left out.
            const SEEN: f32 = 0.12;
            let wishes = large.wishes(place, small, self.ways(), &cover);
            let best = chosen.choose(place, &wishes, small, varied(place), self.seed);
            if best.seen > SEEN {
                laid.push(chosen.take(place, best, &mut cover, small));
            }
        }
        // No paper shines through.
        for &cell in &inside {
            if !cover.is_covered[cell] {
                let place = Place {
                    at: large.center(cell),
                    apart: large.size(cell, base),
                    cell,
                };
                let wishes = large.wishes(&place, small, self.ways(), &cover);
                let best = chosen.choose(&place, &wishes, small, varied(&place), self.seed);
                laid.push(chosen.take(&place, best, &mut cover, small));
            }
        }
        laid.reverse();
        for eye in &large.eyes {
            laid.extend(eye.birds(small, self.ways()));
        }
        laid
    }
}

/// The bird that suits a portrait best, if one has a head and does not spread its wings, because nobody would recognize a part
/// of a wing.
fn best_portrait(birds: &[Bird]) -> Option<usize> {
    /// See `sprawl`.
    const COMPACT: f32 = 2.0;
    let colors = Vec::from_iter(birds.iter().map(|bird| look(bird.color)));
    let portraits = birds.iter().enumerate();
    let portraits = portraits.filter(|(_, bird)| bird.head.is_some() && sprawl(bird) < COMPACT);
    let scores = portraits.map(|(k, bird)| {
        let others = colors.iter().enumerate().filter(|(other, _)| *other != k);
        (suits(bird, others.map(|(_, color)| *color)), k)
    });
    // Of equal ones, the first.
    let best = scores.reduce(|a, b| if b.0 > a.0 { b } else { a });
    best.map(|(_, bird)| bird)
}

/// How well a portrait of a bird can be made of others: it has markings on its head in colors that they have, and everything
/// that a face needs.
fn suits(bird: &Bird, others: impl Iterator<Item = [f32; 3]> + Clone) -> f32 {
    /// The points from side to side of the head, and what is enough contrast.
    const POINTS: i32 = 14;
    const ENOUGH: f32 = 24.0;
    let about = &bird.about;
    let Some(head) = about.head else {
        return 0.0;
    };
    let (size, center) = (head.area.size() * 1.5, head.area.center());
    let all = (0..POINTS * POINTS).map(|k| Point::new((k % POINTS) as f32, (k / POINTS) as f32));
    let colors = all.filter_map(|at| {
        let part = (at + Point::new(0.5, 0.5)) / POINTS as f32 - Point::new(0.5, 0.5);
        let at = center + Point::new(part.x * size.x, part.y * size.y);
        let is_there = at.x >= 0.0 && at.y >= 0.0;
        let pixel = bird.pixels.get_pixel_checked(at.x as u32, at.y as u32);
        let [r, g, b, opacity] = pixel.filter(|_| is_there)?.0;
        (opacity > 128).then(|| look([r, g, b].map(f32::from)))
    });
    let colors = Vec::from_iter(colors);
    let count = colors.len().max(1) as f32;
    let nearest = |color: &[f32; 3]| {
        let apart = others.clone().map(|other| apart(other, *color));
        apart.fold(f32::INFINITY, f32::min)
    };
    let unlike = colors.iter().map(nearest).sum::<f32>() / count;
    let mean = [0, 1, 2].map(|c| colors.iter().map(|color| color[c]).sum::<f32>() / count);
    let squares = colors.iter().map(|color| {
        let [l, a, b] = [0, 1, 2].map(|c| color[c] - mean[c]);
        l * l + 0.5 * (a * a + b * b)
    });
    let contrast = (squares.sum::<f32>() / count).sqrt();
    let flaws = [
        bird.is_cut.contains(&true),
        bird.is_torn(),
        about.others > 0,
        about.eyes.is_empty(),
        // From the front, one sees little of the shape of the bill.
        about.bill.is_none() || bird.looks_at_us(),
        // A small copy of a bird knows its real size.
        bird.head.is_none_or(|(_, size)| size * bird.unit < 40.0),
    ];
    let flaws = flaws.into_iter().filter(|has| *has).count();
    (contrast / ENOUGH).min(1.0) * libm::expf(-unlike / 22.0) * libm::powf(0.4, flaws as f32)
}

/// A small bird on the plan.
#[derive(Clone, Copy)]
struct Laid {
    at: Point,
    /// The root of its area, in cells.
    size: f32,
    bird: usize,
    /// The direction of its picture's upper edge.
    along: Point,
    is_mirrored: bool,
}

impl Laid {
    /// Where a point of the bird is, which is in roots of its area.
    fn on_plan(&self, point: Point) -> Point {
        let along = self.along;
        let x = if self.is_mirrored { -point.x } else { point.x };
        let turned = Point::new(
            along.x * x - along.y * point.y,
            along.y * x + along.x * point.y,
        );
        self.at + turned * self.size
    }

    /// The point of the bird that is at this point of the plan.
    fn on_bird(&self, at: Point) -> Point {
        let (along, from) = (self.along, (at - self.at) / self.size);
        let x = along.x * from.x + along.y * from.y;
        Point::new(
            if self.is_mirrored { -x } else { x },
            along.x * from.y - along.y * from.x,
        )
    }
}

struct Place {
    at: Point,
    /// The least distance to others.
    apart: f32,
    cell: usize,
}

/// A way to put a bird in a place, and how badly it fits.
#[derive(Clone, Copy)]
struct Wish {
    cost: f32,
    /// The part of the bird that no other one covers.
    seen: f32,
    /// Whether it does not reach beyond the large bird.
    is_within: bool,
    /// How far it lies across the direction of the feathers, in degrees.
    across: f32,
    laid: Laid,
}

/// Which birds are where, so that neighbors differ.
struct Chosen {
    grid: Grid,
    all: Vec<(Point, usize)>,
    times: Vec<f32>,
}

impl Chosen {
    fn new(large: &Large, birds: usize) -> Self {
        Self {
            grid: Grid::new(large.columns, large.rows, 6),
            all: Vec::new(),
            times: vec![0.0; birds],
        }
    }

    /// The bird that fits best, or one that fits about as well if it is not beside its like.
    fn choose(
        &self,
        place: &Place,
        wishes: &[Wish],
        small: &[Small],
        varied: f32,
        seed: u64,
    ) -> Wish {
        let reach = 2.4 * place.apart;
        let mut same = vec![0.0_f32; self.times.len()];
        for other in self.grid.near(place.at, reach) {
            let (at, bird) = self.all[other];
            let near = 1.0 - (at - place.at).length() / reach;
            same[bird] += near.max(0.0);
        }
        let most = self.times.iter().copied().fold(1.0, f32::max);
        let seed = Dice::new(seed ^ place.cell as u64).seed();
        let cost = |wish: &Wish| {
            let bird = wish.laid.bird;
            let often = self.times[bird] / most;
            let roll = Dice::new(seed ^ small[bird].mark).roll();
            let again = 6.0 * same[bird].min(2.0) + 3.0 * often;
            wish.cost + again * varied + 2.0 * roll
        };
        let costs = wishes.iter().map(|wish| (cost(wish), wish));
        let best = costs.reduce(|a, b| if b.0 < a.0 { b } else { a });
        *best.expect("there are birds").1
    }

    fn take(&mut self, place: &Place, wish: Wish, cover: &mut Cover, small: &[Small]) -> Laid {
        let Wish { laid, .. } = wish;
        self.times[laid.bird] += 1.0;
        self.grid.add(place.at, self.all.len());
        self.all.push((place.at, laid.bird));
        cover.add(&laid, small);
        cover.is_covered[place.cell] = true;
        laid
    }
}

/// Whether a column or a row of the plan is in the picture, if there are `count`.
fn is_shown(at: usize, count: usize) -> bool {
    let edge = MARGIN as usize;
    (edge..count - edge).contains(&at)
}

/// Which cells lie below a bird.
struct Cover {
    is_covered: Vec<bool>,
    columns: usize,
    rows: usize,
}

impl Cover {
    fn new(large: &Large) -> Self {
        Self {
            is_covered: vec![false; large.is_in.len()],
            columns: large.columns,
            rows: large.rows,
        }
    }

    /// Returns in how many cells of the picture one sees the bird.
    fn add(&mut self, one: &Laid, small: &[Small]) -> usize {
        let bird = &small[one.bird];
        let reach = bird.reach * one.size + 1.0;
        let range = |at: f32, count: usize| {
            let to = |at: f32| (at.max(0.0) as usize).min(count);
            to(at - reach)..to(at + reach + 1.0)
        };
        let mut seen = 0;
        for row in range(one.at.y, self.rows) {
            for column in range(one.at.x, self.columns) {
                let at = Point::new(column as f32 + 0.5, row as f32 + 0.5);
                if bird.covers(one.on_bird(at)) {
                    let was_covered =
                        std::mem::replace(&mut self.is_covered[row * self.columns + column], true);
                    let is_shown = is_shown(column, self.columns) && is_shown(row, self.rows);
                    seen += usize::from(is_shown && !was_covered);
                }
            }
        }
        seen
    }
}

/// Finds points that are near others.
struct Grid {
    side: usize,
    columns: usize,
    rows: usize,
    cells: Vec<Vec<usize>>,
}

impl Grid {
    fn new(width: usize, height: usize, side: usize) -> Self {
        let [columns, rows] = [width, height].map(|long| long / side + 1);
        Self {
            side,
            columns,
            rows,
            cells: vec![Vec::new(); columns * rows],
        }
    }

    fn cell(&self, at: Point) -> [usize; 2] {
        let to = |at: f32, count: usize| (at.max(0.0) as usize / self.side).min(count - 1);
        [to(at.x, self.columns), to(at.y, self.rows)]
    }

    fn add(&mut self, at: Point, number: usize) {
        let [column, row] = self.cell(at);
        self.cells[row * self.columns + column].push(number);
    }

    fn near(&self, at: Point, radius: f32) -> impl Iterator<Item = usize> + '_ {
        let by = Point::new(radius, radius);
        let ([left, top], [right, bottom]) = (self.cell(at - by), self.cell(at + by));
        let cells = (top..=bottom).flat_map(move |y| (left..=right).map(move |x| (x, y)));
        cells.flat_map(|(x, y)| self.cells[y * self.columns + x].iter().copied())
    }
}

/// A color for comparing: [`lab`], in which differences in color count less.
fn look(color: [f32; 3]) -> [f32; 3] {
    let [lightness, a, b] = lab(color.map(|value| value.round() as u8));
    [lightness, COLOR * a, COLOR * b]
}

/// How much two colors differ.
fn apart(a: [f32; 3], b: [f32; 3]) -> f32 {
    let squares = (0..3).map(|c| (a[c] - b[c]) * (a[c] - b[c]));
    squares.sum::<f32>().sqrt()
}

/// What a small bird looks like at a glance. Lengths are in roots of its area.
struct Small {
    /// The root of its area, in pixels of its picture.
    root: f32,
    /// How far it reaches from its middle: 0.6 for a disc, and much more for a slim bird.
    reach: f32,
    /// The direction from the tail to the head.
    angle: f32,
    mean: [f32; 3],
    /// Chance depends on it, so that it does not change when there are more birds.
    mark: u64,
    /// Points spread evenly over it, and the colors around them.
    spots: Vec<(Point, [f32; 3])>,
    /// Whether something is there, in `columns` columns, where the middle of the bird is, and how many there are in a root.
    is_in: Vec<bool>,
    columns: usize,
    middle: Point,
    scale: f32,
}

impl Small {
    fn new(bird: &Bird) -> Self {
        /// About how many points there are.
        const SPOTS: f32 = 26.0;
        let (width, height) = bird.pixels.dimensions();
        let scale = (SMALL / width.max(height) as f32).min(1.0);
        let [columns, rows] =
            [width, height].map(|side| ((side as f32 * scale).round() as u32).max(1));
        let pixels = resized(&bird.pixels, columns, rows);
        let is_in = Vec::from_iter(pixels.pixels().map(|pixel| pixel.0[3] > 128));
        let count = is_in.iter().filter(|is_in| **is_in).count().max(1) as f32;
        let root = count.sqrt() / scale;
        let step = ((count / SPOTS).sqrt().round() as u32).max(1);
        let middle = bird.middle * scale;
        let (mut spots, mut sum, mut all) = (Vec::new(), [0.0; 3], 0.0);
        for top in (0..rows).step_by(step as usize) {
            for left in (0..columns).step_by(step as usize) {
                let (mut color, mut at, mut count) = ([0.0; 3], Point::default(), 0.0);
                for y in top..(top + step).min(rows) {
                    for x in left..(left + step).min(columns) {
                        let pixel = pixels.get_pixel(x, y).0;
                        if pixel[3] > 128 {
                            (0..3).for_each(|c| color[c] += f32::from(pixel[c]));
                            at += Point::new(x as f32 + 0.5, y as f32 + 0.5);
                            count += 1.0;
                        }
                    }
                }
                (0..3).for_each(|c| sum[c] += color[c]);
                all += count;
                if count > 0.3 * (step * step) as f32 || step == 1 && count > 0.0 {
                    let at = (at / count - middle) / (root * scale);
                    spots.push((at, look(color.map(|value| value / count))));
                }
            }
        }
        let far = bird.outline.extremes.iter().map(|point| point.length());
        let bits = spots.iter().flat_map(|(_, color)| color.map(f32::to_bits));
        Self {
            mark: bits.fold(0, |mark, bits| Dice::new(mark ^ u64::from(bits)).seed()),
            root,
            reach: far.fold(0.0, f32::max) * bird.unit / root,
            angle: direction(bird),
            mean: look(sum.map(|value| value / f32::max(all, 1.0))),
            spots,
            is_in,
            columns: columns as usize,
            middle,
            scale: root * scale,
        }
    }

    fn covers(&self, point: Point) -> bool {
        let at = point * self.scale + self.middle;
        let (column, row) = (at.x as usize, at.y as usize);
        let is_there = at.x >= 0.0 && at.y >= 0.0 && column < self.columns;
        is_there && self.is_in.get(row * self.columns + column) == Some(&true)
    }
}

/// The direction from the tail to the head. If it is not known, it is where the bird looks.
fn direction(bird: &Bird) -> f32 {
    let looks_left = bird.gaze.is_some_and(|gaze| gaze.abs() > 90.0);
    bird.about
        .body_angle
        .unwrap_or(if looks_left { 180.0 } else { 0.0 })
}

/// The colors that the small birds have.
struct Tones {
    /// The lightness of the darkest and the lightest one.
    lightness: [f32; 2],
    /// How far their colors are from gray.
    chroma: f32,
    /// The lightness of the large bird, and how much paler its colors have to be.
    from: [f32; 2],
    pale: f32,
}

fn chroma([_, a, b]: [f32; 3]) -> f32 {
    (a * a + b * b).sqrt()
}

/// The value below which this part of them is.
fn quantile(values: &mut [f32], part: f32) -> f32 {
    values.sort_by(f32::total_cmp);
    let last = values.len().saturating_sub(1);
    values
        .get((part * last as f32).round() as usize)
        .copied()
        .unwrap_or(0.0)
}

impl Tones {
    fn of(small: &[Small]) -> Self {
        let lightness = small.iter().map(|small| small.mean[0]);
        let low = lightness.clone().fold(f32::INFINITY, f32::min);
        let high = lightness.fold(f32::NEG_INFINITY, f32::max);
        // The belly of a bird may be red although all of it is not.
        let strongest = small.iter().map(|small| {
            let mut all = Vec::from_iter(small.spots.iter().map(|(_, color)| chroma(*color)));
            quantile(&mut all, 0.8)
        });
        Self {
            lightness: [low, high],
            chroma: strongest.fold(0.0, f32::max),
            from: [0.0, 100.0],
            pale: 1.0,
        }
    }

    /// Measures the large bird.
    fn measure(&mut self, colors: &[[f32; 3]], is_in: &[bool]) {
        let inner = || colors.iter().zip(is_in).filter(|(_, is_in)| **is_in);
        let mut lightness = Vec::from_iter(inner().map(|(color, _)| color[0]));
        let mut chromas = Vec::from_iter(inner().map(|(color, _)| chroma(*color)));
        let low = quantile(&mut lightness, 0.03);
        self.from = [low, quantile(&mut lightness, 0.97).max(low + 1.0)];
        self.pale = (self.chroma / quantile(&mut chromas, 0.95).max(1.0)).min(1.0);
    }

    /// Brings a color of the large bird into the range of the small ones. What is darker than the rest stays darker.
    fn fitted(&self, [lightness, a, b]: [f32; 3]) -> [f32; 3] {
        let ([least, most], [low, high]) = (self.lightness, self.from);
        let wide = (high - low).min(most - least);
        let first = low.min(most - wide).max(least);
        let last = high.min(most).max(first + wide);
        let to = first + (lightness - low) * (last - first) / (high - low);
        [
            to.max(least - 5.0).min(most + 5.0),
            a * self.pale,
            b * self.pale,
        ]
    }
}

/// What is read from the large bird, for each cell of the plan.
struct Large {
    columns: usize,
    rows: usize,
    /// Pixels of the picture in a cell.
    cell: f32,
    /// The colors that the picture should have, see [`look`].
    goal: Vec<[f32; 3]>,
    is_in: Vec<bool>,
    /// The distance to the outline, negative inside.
    edge: Vec<f32>,
    /// How small the birds should be, from 0 to 1, and how large they may be at the most, in cells.
    fine: Vec<f32>,
    thick: Vec<f32>,
    /// How strong the colors of the photo are, from 0 for none to 1.
    strong: Vec<f32>,
    /// The direction of the feathers.
    along: Vec<f32>,
    /// From 0 at the eye and the bill to 1 far from the head.
    from_face: Vec<f32>,
    /// The direction of the body.
    angle: f32,
    eyes: Vec<Eye>,
}

impl Large {
    fn new(bird: &Bird, [width, height]: [u32; 2], mosaic: &Mosaic, tones: &mut Tones) -> Self {
        let size = Point::new(width as f32, height as f32);
        let cell = size.x.max(size.y) / CELLS;
        let whole = Point::new(bird.pixels.width() as f32, bird.pixels.height() as f32);
        let close = mosaic.close.clamp(0.0, 1.0);

        // How the large bird is placed in the picture, in pixels.
        let fitting = ROOM * (size.x / whole.x).min(size.y / whole.y);
        let about = &bird.about;
        let head = about.head.map_or(whole / 2.0, |head| head.area.center());
        let near = about.head.map_or(1.9 * fitting, |head| {
            let long = head.area.size();
            let most = (size.x / long.x.max(1.0)).min(size.y / long.y.max(1.0));
            let usual = size.x.min(size.y) / head.area.side().max(1.0);
            (HEAD * usual).min(LONGEST * most)
        });
        let scale = fitting * libm::powf((near / fitting).max(1.0), close);
        let centered = (size - whole * scale) / 2.0;
        // A portrait leaves some space in front of the bird.
        let bill = about.bill.map(|bill| bill.area.center());
        let looks = bill.map_or(0.0, |bill| (bill.x - head.x).signum());
        let on_head = Point::new(size.x * (0.5 - 0.06 * looks), size.y * 0.4) - head * scale;
        let corner = centered + (on_head - centered) * (1.4 * close).min(1.0);

        // The same in cells.
        let (scale, corner) = (scale / cell, corner / cell + Point::new(MARGIN, MARGIN));
        let [columns, rows] = [size.x, size.y].map(|side| (side / cell + 2.0 * MARGIN) as usize);
        let [wide, high] =
            [whole.x, whole.y].map(|side| ((side * scale).round() as u32).clamp(1, 4000));
        let pixels = resized(&bird.pixels, wide, high);
        let on_plan = |k: usize| Point::new((k % columns) as f32, (k / columns) as f32);
        let pixel = |k: usize| {
            let at = on_plan(k) - corner;
            let is_there = at.x >= 0.0 && at.y >= 0.0;
            let pixel = pixels.get_pixel_checked(at.x as u32, at.y as u32);
            pixel.filter(|_| is_there).map_or([0; 4], |pixel| pixel.0)
        };
        let pixels = Vec::from_iter((0..columns * rows).map(pixel));
        let is_in = Vec::from_iter(pixels.iter().map(|pixel| pixel[3] > 128));
        let outside = [60.0, 0.0, 0.0];
        let mut goal = Vec::from_par_iter(pixels.par_iter().map(|[r, g, b, opacity]| {
            if *opacity > 128 {
                look([r, g, b].map(|value| f32::from(*value)))
            } else {
                outside
            }
        }));
        let size = [columns, rows];
        let light = |goal: &[[f32; 3]]| Vec::from_iter(goal.iter().map(|color| color[0] / 100.0));

        // The feathers run along the lines in the picture. The brightness changes most across them.
        let bright = light(&goal);
        let slope = |k: usize| {
            let (x, y) = (k % columns, k / columns);
            let is_inner = x > 0 && y > 0 && x + 1 < columns && y + 1 < rows;
            let around = || [k, k - 1, k + 1, k - columns, k + columns];
            if !is_inner || !around().iter().all(|k| is_in[*k]) {
                return [0.0; 2];
            }
            [
                bright[k + 1] - bright[k - 1],
                bright[k + columns] - bright[k - columns],
            ]
        };
        let slopes = Vec::from_iter((0..is_in.len()).map(slope));
        let product = |a: usize, b: usize| {
            let products = slopes.iter().map(|slope| slope[a] * slope[b]);
            blurred(products.collect(), size, 7.0)
        };
        let (across, both, down) = (product(0, 0), product(0, 1), product(1, 1));
        let angle = direction(bird);
        let body = Point::toward(angle);
        let lines = |k: usize| {
            if !is_in[k] {
                return Point::default();
            }
            let (apart, both) = (across[k] - down[k], 2.0 * both[k]);
            let strongest = Point::new(apart, both).angle() / 2.0;
            let line = Point::toward(strongest + 90.0);
            let line = if line.dot(body) < 0.0 { -line } else { line };
            let clear = Point::new(apart, both).length() / (across[k] + down[k] + 1e-9);
            line * clear + body * 0.3
        };
        let lines = Vec::from_iter((0..is_in.len()).map(lines));
        let [x, y] = [
            blurred(lines.iter().map(|line| line.x).collect(), size, 9.0),
            blurred(lines.iter().map(|line| line.y).collect(), size, 9.0),
        ];
        let along = x.iter().zip(&y);
        let along = along.map(|(x, y)| Point::new(*x, *y).angle()).collect();

        // Markings are a little stronger than they are, so that they survive.
        let weight = Vec::from_iter(is_in.iter().map(|is_in| f32::from(*is_in)));
        let blur = |values: Vec<f32>, sigma: f32| {
            let values = values
                .iter()
                .zip(&weight)
                .map(|(value, weight)| value * weight);
            let values = blurred(values.collect(), size, sigma);
            let weight = blurred(weight.clone(), size, sigma);
            let both = values.iter().zip(&weight);
            Vec::from_iter(both.map(|(value, weight)| value / weight.max(1e-3)))
        };
        let (fine, mild) = (blur(light(&goal), 2.0), blur(light(&goal), 14.0));
        for (k, color) in goal.iter_mut().enumerate() {
            color[0] += 100.0 * 0.4 * (fine[k] - mild[k]);
        }
        // Where light and dark meet.
        let contrast = blur(
            (0..is_in.len())
                .map(|k| (fine[k] - mild[k]).abs())
                .collect(),
            5.0,
        );

        let strong = goal.iter().map(|color| (chroma(*color) - 18.0) / 22.0);
        let strong = Vec::from_iter(strong.map(|strong| strong.clamp(0.0, 1.0)));
        tones.measure(&goal, &is_in);
        goal.iter_mut()
            .for_each(|color| *color = tones.fitted(*color));
        let tones = &*tones;

        let to_plan = |point: Point| corner + point * scale;
        let center = |part: Part| to_plan(part.area.center());
        let head = about
            .head
            .map(|head| (center(head), head.area.side() * scale));
        let bill = about.bill.map(center);
        let from_face = |k: usize| {
            let Some((head, size)) = head else {
                return 1.0;
            };
            let at = on_plan(k);
            let far = |part: Point| (at - part).length() / size.max(1.0);
            let eyes = about.eyes.iter().map(|eye| far(center(*eye)) / 1.3);
            let bill = bill.map(|bill| far(bill) / 1.5 + 0.12);
            eyes.chain(bill)
                .fold(1.0, f32::min)
                .min(far(head) / 1.7 + 0.25)
        };
        let from_face = Vec::from_iter((0..is_in.len()).map(from_face));
        let face = mosaic.face.clamp(0.0, 1.0);
        let fine = from_face
            .iter()
            .zip(&contrast)
            .map(|(from_face, contrast)| {
                let on_face = 1.0 - face + face * (0.15 + 0.85 * from_face);
                on_face * (1.0 - 0.45 * (contrast / 0.12).min(1.0))
            });
        let edge = signed_distances(&is_in, columns);
        Self {
            fine: fine.collect(),
            thick: thickness(&edge, columns),
            eyes: Eye::all(bird, tones, to_plan, scale),
            columns,
            rows,
            cell,
            goal,
            is_in,
            edge,
            strong,
            along,
            from_face,
            angle,
        }
    }

    fn center(&self, cell: usize) -> Point {
        let (x, y) = (cell % self.columns, cell / self.columns);
        Point::new(x as f32 + 0.5, y as f32 + 0.5)
    }

    fn cell(&self, at: Point) -> Option<usize> {
        let (x, y) = (at.x as usize, at.y as usize);
        let is_there = at.x >= 0.0 && at.y >= 0.0 && x < self.columns && y < self.rows;
        is_there.then(|| y * self.columns + x)
    }

    /// The least distance between birds in a place, if it is usually `base`.
    fn size(&self, cell: usize, base: f32) -> f32 {
        (base * self.fine[cell])
            .min(1.1 * self.thick[cell])
            .max(1.8)
    }

    /// The usual distance between birds with which there are this many in the picture.
    fn base(&self, count: f32) -> f32 {
        /// How many there are in a square with the distance as its side.
        const DENSE: f32 = 1.5;
        let shown = (0..self.is_in.len()).filter(|cell| {
            let (x, y) = (cell % self.columns, cell / self.columns);
            is_shown(x, self.columns) && is_shown(y, self.rows) && self.is_in[*cell]
        });
        let shown = Vec::from_iter(shown);
        let (mut low, mut high) = (1.0_f32, 200.0);
        for _ in 0..14 {
            let base = (low * high).sqrt();
            let sizes = shown.iter().map(|cell| self.size(*cell, base));
            let all = sizes.map(|size| DENSE / (size * size)).sum::<f32>();
            if all > count {
                low = base;
            } else {
                high = base;
            }
        }
        high
    }

    /// The best way to put each bird in a place, below those that are there. If there are many, only of those that may fit.
    fn wishes(&self, place: &Place, small: &[Small], ways: &[bool], cover: &Cover) -> Vec<Wish> {
        /// How far birds may lie across the direction of the feathers, in degrees.
        const ACROSS: [f32; 5] = [0.0, -18.0, 18.0, -38.0, 38.0];
        /// A bird may also be this much smaller.
        const SMALLER: f32 = 0.75;
        /// For how many birds all ways are tried.
        const MANY: usize = 24;
        let along = self.along[place.cell];
        let wish = |bird: usize, is_mirrored: bool, across: f32, shrunk: f32| {
            let angle = small[bird].angle;
            let angle = if is_mirrored { 180.0 - angle } else { angle };
            let turn = wrap(along - angle + across);
            let laid = Laid {
                at: place.at,
                size: FILL * place.apart * shrunk,
                bird,
                along: Point::toward(turn),
                is_mirrored,
            };
            let (unlike, seen, is_within) = self.unlike(&laid, &small[bird], cover);
            // Nobody likes to be upside down.
            let lies = 0.1 * (turn.abs() - 80.0).max(0.0);
            Wish {
                cost: unlike + lies + 0.05 * across.abs() + 4.0 * (1.0 - shrunk),
                seen,
                is_within,
                across,
                laid,
            }
        };
        let better = |a: Wish, b: Wish| if b.cost < a.cost { b } else { a };
        let best = |bird: usize| {
            let wishes = ways.iter().map(|&is_mirrored| {
                let all = |shrunk: f32| {
                    let ways = ACROSS.map(|across| wish(bird, is_mirrored, across, shrunk));
                    ways.into_iter().reduce(better).expect("there are ways")
                };
                let best = all(1.0);
                // Inside of the large bird, a smaller one rarely fits better.
                let smaller = if best.is_within {
                    wish(bird, is_mirrored, best.across, SMALLER)
                } else {
                    all(SMALLER)
                };
                better(best, smaller)
            });
            wishes.reduce(better).expect("there are ways")
        };
        let mut birds = Vec::from_iter(0..small.len());
        if birds.len() > MANY {
            let cost = |bird: usize| {
                let costs = ways.iter().map(|way| wish(bird, *way, 0.0, 1.0).cost);
                (costs.fold(f32::INFINITY, f32::min), bird)
            };
            let costs = birds.par_iter().with_min_len(64).map(|bird| cost(*bird));
            let mut costs = Vec::from_par_iter(costs);
            costs.sort_by(|a, b| a.0.total_cmp(&b.0));
            birds = costs.iter().take(MANY).map(|(_, bird)| *bird).collect();
        }
        let birds = birds.into_par_iter().with_min_len(8);
        birds.map(best).collect()
    }

    /// How much a bird differs from what should be in its place, how much of it can be seen, and whether it does not reach
    /// beyond the large one.
    fn unlike(&self, laid: &Laid, small: &Small, cover: &Cover) -> (f32, f32, bool) {
        let (mut mean, mut squares, mut count) = ([0.0; 3], 0.0, 0.0);
        let mut compare = |color: &[f32; 3], cell: usize| {
            // For a red face, a darker red is better than brown.
            let strong = self.strong[cell];
            let weights = [1.0 - 0.6 * strong, 1.0 + strong];
            for (c, mean) in mean.iter_mut().enumerate() {
                let apart = (color[c] - self.goal[cell][c]) * weights[c.min(1)];
                *mean += apart;
                squares += apart * apart;
            }
            count += 1.0;
        };
        // In a narrow gap, no other point may be seen.
        if let Some(cell) = self.cell(laid.at) {
            compare(&small.mean, cell);
        }
        let (mut out, mut seen) = (0.0, 0.0);
        for (spot, color) in &small.spots {
            let Some(cell) = self.cell(laid.on_plan(*spot)) else {
                continue;
            };
            if !self.is_in[cell] {
                out += (0.35 + 1.5 * self.edge[cell] / laid.size).min(1.5);
                continue;
            }
            if cover.is_covered[cell] {
                continue;
            }
            compare(color, cell);
            seen += 1.0;
        }
        let all = small.spots.len().max(1) as f32;
        let count = f32::max(count, 1.0);
        let mean = mean.iter().map(|mean| mean * mean).sum::<f32>() / (count * count);
        let unlike = (0.55 * mean + 0.45 * squares / count).sqrt();
        (unlike + 75.0 * out / all, seen / all, out == 0.0)
    }
}

/// For each cell how wide the bird is there: the radius of the largest disc inside of it that covers the cell.
fn thickness(edge: &[f32], columns: usize) -> Vec<f32> {
    let mut thick = Vec::from_iter(edge.iter().map(|edge| (-edge).max(0.0)));
    let mut radius = 2.0;
    while radius < 80.0 {
        let far = distances(edge.iter().map(|edge| -edge >= radius), columns);
        for (thick, far) in thick.iter_mut().zip(far) {
            if far <= radius {
                *thick = thick.max(radius);
            }
        }
        radius *= 1.3;
    }
    thick
}

/// Blurs values from -1 to 1.
fn blurred(values: Vec<f32>, [width, height]: [usize; 2], sigma: f32) -> Vec<f32> {
    // The blur clamps values to the range from 0 to 1.
    let values = values
        .into_iter()
        .map(|value| (value + 1.0) / 2.0)
        .collect();
    let field = ImageBuffer::<Luma<f32>, _>::from_raw(width as u32, height as u32, values);
    let field = field.expect("there is a value for each pixel");
    let blurred = fast_blur(&field, sigma).into_raw().into_iter();
    blurred.map(|value| 2.0 * value - 1.0).collect()
}

/// An eye of the large bird on the plan, of a few tiny birds: a disc, and a ring around it.
struct Eye {
    at: Point,
    radius: f32,
    disc: [f32; 3],
    /// The color of the ring, if there is one.
    ring: Option<[f32; 3]>,
    /// The direction in which light is reflected, if it is.
    glint: Option<Point>,
}

/// What is seen of an eye in the photo: the colors of the middle, of a ring around it, and beside the eye.
struct Gaze {
    colors: [[f32; 3]; 3],
    /// See [`circle`].
    circle: Option<(Point, f32)>,
    /// Whether the circle is a light iris with a dark pupil. Otherwise the iris is dark, or cannot be told apart.
    is_light: bool,
    glint: Option<Point>,
}

impl Gaze {
    fn new(bird: &Bird, eye: &Part) -> Self {
        let (center, radius) = (eye.area.center(), (eye.area.side() / 2.0).max(0.5));
        // The pixels at some distance from the middle, in radii, from dark to light.
        let pixels = |low: f32, high: f32| {
            let reach = (radius * high).ceil() as i32;
            let all = (-reach..=reach).flat_map(move |y| (-reach..=reach).map(move |x| (x, y)));
            let found = all.filter_map(|(x, y)| {
                let off = Point::new(x as f32, y as f32);
                let at = center + off;
                let is_there = at.x >= 0.0 && at.y >= 0.0;
                let pixel = bird.pixels.get_pixel_checked(at.x as u32, at.y as u32);
                let [r, g, b, opacity] = pixel.filter(|_| is_there)?.0;
                let is_near = (low..=high).contains(&(off.length() / radius));
                (is_near && opacity > 128).then(|| (off, look([r, g, b].map(f32::from))))
            });
            let mut found = Vec::from_iter(found);
            found.sort_by(|a, b| a.1[0].total_cmp(&b.1[0]));
            found
        };
        // The mean of this part of them.
        let usual = |found: &[(Point, [f32; 3])], [low, high]: [f32; 2]| {
            let to = |part: f32| (part * found.len() as f32) as usize;
            let some = &found[to(low)..to(high).max(to(low) + 1).min(found.len())];
            let sum = |c: usize| some.iter().map(|(_, color)| color[c]).sum::<f32>();
            [0, 1, 2].map(|c| sum(c) / some.len().max(1) as f32)
        };
        let circle = circle(&around(bird, eye));
        let wide = circle.map_or(1.0, |(_, radius)| radius);
        let light = [
            usual(&pixels(0.0, 0.35 * wide), [0.0, 0.4]),
            usual(&pixels(0.5 * wide, 0.95 * wide), [0.4, 0.8]),
            usual(&pixels(1.2 * wide, 1.7 * wide), [0.3, 0.7]),
        ];
        let [pupil, iris, beside] = light;
        let is_light = circle.is_some()
            && iris[0] > pupil[0].max(beside[0]) + 10.0
            && apart(iris, beside) > 14.0;
        let colors = if is_light {
            light
        } else {
            [
                usual(&pixels(0.0, 0.45), [0.2, 0.7]),
                // Often a lid or a shadow hides a part of it.
                usual(&pixels(0.5, 0.95), [0.55, 0.85]),
                usual(&pixels(1.15, 1.7), [0.3, 0.7]),
            ]
        };
        let inner = pixels(0.0, 0.55 * wide);
        let brightest = inner.last();
        let brightest = brightest.filter(|(_, color)| {
            let usual = if is_light { iris } else { colors[0] };
            color[0] > usual[0] + 30.0
        });
        Self {
            colors,
            circle,
            is_light,
            glint: brightest.map(|(off, _)| off.unit()),
        }
    }
}

/// How large the disc inside of a ring is.
const INSIDE: f32 = 0.72;

impl Eye {
    /// The eyes of a bird, which look alike.
    fn all(bird: &Bird, tones: &Tones, to_plan: impl Fn(Point) -> Point, scale: f32) -> Vec<Self> {
        let eyes = &bird.about.eyes;
        let gazes = Vec::from_iter(eyes.iter().map(|eye| Gaze::new(bird, eye)));
        let mean = |part: usize| {
            let sum = |c: usize| gazes.iter().map(|gaze| gaze.colors[part][c]).sum::<f32>();
            tones.fitted([0, 1, 2].map(|c| sum(c) / gazes.len() as f32))
        };
        let [disc, iris, around] = [0, 1, 2].map(mean);
        let apart = (0..3).map(|c| (iris[c] - disc[c]) * (iris[c] - disc[c]));
        let is_light = gazes.iter().all(|gaze| gaze.is_light);
        let ring = if is_light {
            // It stays clear if all small birds are dark.
            Some([iris[0].max(disc[0] + 30.0), iris[1], iris[2]])
        } else if apart.sum::<f32>() > 20.0 * 20.0 {
            Some(iris)
        } else if around[0] - disc[0] < 25.0 {
            // Dark on dark. Only the ring shows that there is an eye.
            Some([disc[0] + 30.0, around[1], around[2]])
        } else {
            None
        };
        // Brown would be as good as black only from close by.
        let is_dark = disc[0] + 12.0 < ring.unwrap_or(around)[0];
        let both = eyes.iter().zip(&gazes).map(|(eye, gaze)| {
            /// Below this radius, in cells, one does not see of what the eye is made.
            const LEAST: f32 = 11.0;
            let found = 1.05 * eye.area.side() / 2.0 * scale;
            // The ring is either inside of the circle or around it.
            let size = gaze.circle.map_or(1.0, |(_, radius)| match ring {
                Some(_) if radius < 0.65 && !is_light => radius / INSIDE,
                _ => radius,
            });
            let radius = (1.1 * size * found).max(LEAST).min(found);
            let middle = gaze.circle.map_or(Point::default(), |(middle, _)| middle);
            Self {
                at: to_plan(eye.area.center() + middle * (eye.area.side() / 2.0)),
                radius,
                disc: if is_dark { [0.0; 3] } else { disc },
                ring,
                glint: gaze.glint,
            }
        });
        both.collect()
    }

    fn birds(&self, small: &[Small], ways: &[bool]) -> Vec<Laid> {
        /// How many there are in the ring.
        const AROUND: usize = 14;
        let radius = self.radius;
        // The bird in a color that fits best between two distances from the middle, turned in one of these directions.
        let fitting =
            |at: Point, size: f32, turns: &[f32], goal: [f32; 3], [low, high]: [f32; 2]| {
                let (at, size) = (self.at + at * radius, size * radius);
                let is_black = goal == [0.0; 3];
                let cost = |laid: &Laid, one: &Small| {
                    let (mut unlike, mut out) = (0.0, 0.0);
                    for (spot, color) in &one.spots {
                        let far = (laid.on_plan(*spot) - self.at).length() / radius;
                        out += (far - high).max(low - far).max(0.0);
                        let apart = [0, 1, 2].map(|c| (color[c] - goal[c]) * (color[c] - goal[c]));
                        let colorful = apart[1] + apart[2];
                        unlike += apart[0] + colorful * if is_black { 0.5 } else { 1.8 };
                    }
                    let count = one.spots.len().max(1) as f32;
                    // Slim birds would fit best into a ring, but leave gaps in it.
                    let slim = if low > 0.0 {
                        (200.0 * (one.reach - 1.35)).clamp(0.0, 10.0)
                    } else {
                        0.0
                    };
                    (unlike / count).sqrt() + 300.0 * out / count + slim
                };
                let all = small.iter().enumerate().flat_map(|(bird, one)| {
                    let all = ways.iter().flat_map(move |&is_mirrored| {
                        let angle = if is_mirrored {
                            180.0 - one.angle
                        } else {
                            one.angle
                        };
                        turns.iter().map(move |turn| Laid {
                            at,
                            size,
                            bird,
                            along: Point::toward(turn - angle),
                            is_mirrored,
                        })
                    });
                    all.map(|laid| (cost(&laid, one), laid))
                });
                let best = all.reduce(|a, b| if b.0 < a.0 { b } else { a });
                best.expect("there are birds").1
            };
        let around = |count: usize| {
            let angles = (0..count).map(move |k| 360.0 * k as f32 / count as f32);
            angles.map(|angle| (angle, Point::toward(angle)))
        };
        let mut all = Vec::new();
        let disc = if self.ring.is_some() { INSIDE } else { 1.0 };
        if let Some(ring) = self.ring {
            let all_around = around(AROUND)
                .map(|(angle, out)| fitting(out * 0.87, 0.34, &[angle + 90.0], ring, [0.68, 1.08]));
            all.extend(all_around);
        }
        let inside = [0.0, 1.03 * disc];
        let rim = around(7).map(|(angle, out)| {
            fitting(
                out * 0.55 * disc,
                0.72 * disc,
                &[angle + 90.0],
                self.disc,
                inside,
            )
        });
        all.extend(rim);
        let inner = around(5).map(|(angle, out)| {
            fitting(
                out * 0.25 * disc,
                0.72 * disc,
                &[angle, angle + 90.0],
                self.disc,
                inside,
            )
        });
        all.extend(inner);
        let middle = [0.0, 45.0, 90.0, 135.0];
        all.push(fitting(
            Point::default(),
            0.9 * disc,
            &middle,
            self.disc,
            inside,
        ));
        if let Some(glint) = self.glint {
            let white = [100.0, 0.0, 0.0];
            all.push(fitting(
                glint * 0.4 * disc,
                0.33 * disc,
                &[0.0, 180.0],
                white,
                inside,
            ));
        }
        all
    }
}

/// Colors around the middle of an eye, and where they are, in radii of the area that the detector found.
fn around(bird: &Bird, eye: &Part) -> Vec<(Point, [f32; 3])> {
    /// From the middle to one side.
    const POINTS: i32 = 24;
    let (center, unit) = (eye.area.center(), (eye.area.side() / 2.0).max(0.5));
    let step = REACH / POINTS as f32;
    let all = (-POINTS..POINTS).flat_map(|y| (-POINTS..POINTS).map(move |x| (x, y)));
    let colors = all.filter_map(|(x, y)| {
        let from = Point::new(x as f32 + 0.5, y as f32 + 0.5) * step;
        // Several pixels of a large photo lie between two points.
        let apart = step * unit;
        let fine = (apart.ceil() as i32).clamp(1, 4);
        let (mut sum, mut count) = ([0.0; 3], 0.0);
        for k in 0..fine * fine {
            let part = Point::new((k % fine) as f32 + 0.5, (k / fine) as f32 + 0.5);
            let part = part / fine as f32 - Point::new(0.5, 0.5);
            let at = center + from * unit + part * apart;
            if at.x < 0.0 || at.y < 0.0 {
                continue;
            }
            let pixel = bird.pixels.get_pixel_checked(at.x as u32, at.y as u32);
            if let Some(Rgba([r, g, b, 129..=255])) = pixel {
                let color = [*r, *g, *b].map(f32::from);
                (0..3).for_each(|c| sum[c] += color[c]);
                count += 1.0;
            }
        }
        (count > 0.0).then(|| (from, look(sum.map(|value| value / count))))
    });
    colors.collect()
}

/// How far the colors around the middle of an eye are measured, in radii of its area, in how many rings, and in how many
/// directions.
const REACH: f32 = 1.7;
const STEPS: usize = 17;
const WAYS: usize = 8;

/// The colors around a point, by their distance and direction.
#[derive(Clone)]
struct Rings {
    /// The sum of the colors, and how many there are.
    parts: [[([f32; 3], f32); WAYS]; STEPS],
}

impl Rings {
    fn new(colors: &[(Point, [f32; 3])], middle: Point) -> Self {
        let mut parts = [[([0.0; 3], 0.0); WAYS]; STEPS];
        for (at, color) in colors {
            let from = *at - middle;
            let way = (from.angle() + 180.0) / 360.0 * WAYS as f32;
            if let Some(ring) = parts.get_mut((from.length() / REACH * STEPS as f32) as usize) {
                let (sum, count) = &mut ring[way as usize % WAYS];
                (0..3).for_each(|c| sum[c] += color[c]);
                *count += 1.0;
            }
        }
        Self { parts }
    }

    /// How much the colors change after this many rings. Only a change in most directions is an eye: a stripe beside it is
    /// not.
    fn contrast(&self, step: usize) -> f32 {
        let mean = |rings: std::ops::Range<usize>, ways: std::ops::Range<usize>| {
            let some = self.parts[rings]
                .iter()
                .flat_map(|ring| &ring[ways.clone()]);
            let (sum, count) = some.fold(([0.0; 3], 0.0), |(all, number), (sum, count)| {
                ([0, 1, 2].map(|c| all[c] + sum[c]), number + count)
            });
            (count > 0.0).then(|| sum.map(|sum| sum / count))
        };
        let Some(inside) = mean(step - 2..step, 0..WAYS) else {
            return 0.0;
        };
        let outside = (0..WAYS).filter_map(|way| mean(step..step + 2, way..way + 1));
        let mut changes = Vec::from_iter(outside.map(|outside| apart(inside, outside)));
        quantile(&mut changes, 0.3)
    }
}

/// The middle and the radius of the circle across which the colors change the most, if they do. The area that the detector
/// found is not always centered on the eye, and often larger than it.
fn circle(colors: &[(Point, [f32; 3])]) -> Option<(Point, f32)> {
    /// Less contrast than this is hard to see.
    const CLEAR: f32 = 14.0;
    let middles = (0..9).map(|k| Point::new((k % 3) as f32 - 1.0, (k / 3) as f32 - 1.0) * 0.1);
    let circles = middles.flat_map(|middle| {
        let rings = Rings::new(colors, middle);
        (3..12).map(move |step| (rings.contrast(step), middle, step))
    });
    let clear = circles.filter(|(contrast, ..)| *contrast > CLEAR);
    let clear = clear
        .map(|(contrast, middle, step)| (contrast * (1.0 - 0.5 * middle.length()), middle, step));
    let best = clear.reduce(|a, b| if b.0 > a.0 { b } else { a });
    best.map(|(_, middle, step)| (middle, step as f32 * REACH / STEPS as f32))
}

/// Draws the small birds in the colors that they have.
fn draw(
    picture: &mut RgbaImage,
    laid: &[Laid],
    large: &Large,
    birds: &[(usize, &Bird)],
    small: &[Small],
) {
    // In a few sizes, so that each picture is used many times.
    let sprite_of = |one: &Laid| {
        let size = one.size * large.cell;
        let step = libm::powf(2.0, (libm::log2f(size.max(1.0)) * 3.0).round() / 3.0);
        ((one.bird, step.round().max(4.0) as u32), size)
    };
    let needed = BTreeMap::from_iter(laid.iter().map(|one| (sprite_of(one).0, ())));
    let sprites = needed.into_par_iter().map(|((bird, size), ())| {
        let scale = size as f32 / small[bird].root;
        let pixels = &birds[bird].1.pixels;
        let [width, height] = [pixels.width(), pixels.height()]
            .map(|side| ((side as f32 * scale).round() as u32).max(3));
        let sprite = Sprite {
            pixels: averaged(pixels, width, height),
            middle: birds[bird].1.middle * scale,
        };
        ((bird, size), sprite)
    });
    let sprites = BTreeMap::from_iter(Vec::from_par_iter(sprites));
    let drawn = Vec::from_iter(laid.iter().map(|one| {
        let (key, size) = sprite_of(one);
        Drawn {
            sprite: &sprites[&key],
            at: (one.at - Point::new(MARGIN, MARGIN)) * large.cell,
            along: Point::new(one.along.x, -one.along.y) * (key.1 as f32 / size),
            is_mirrored: one.is_mirrored,
            reach: small[one.bird].reach * size + 1.0,
        }
    }));
    /// Rows that are drawn at the same time. Each part draws all birds that reach into it in the same order.
    const ROWS: usize = 32;
    let row_length = 4 * picture.width() as usize;
    let bytes: &mut [u8] = picture;
    let parts = bytes.par_chunks_mut(ROWS * row_length).enumerate();
    parts.for_each(|(part, rows)| {
        for one in &drawn {
            one.draw(rows, row_length, (part * ROWS) as i32);
        }
    });
}

/// A small bird in one size.
struct Sprite {
    pixels: RgbaImage,
    middle: Point,
}

/// A small bird on the canvas.
struct Drawn<'a> {
    sprite: &'a Sprite,
    at: Point,
    /// A step to the right on the canvas, in pixels of the sprite.
    along: Point,
    is_mirrored: bool,
    reach: f32,
}

impl Drawn<'_> {
    /// Draws the part that is on some rows, the first of which is `top`.
    fn draw(&self, rows: &mut [u8], row_length: usize, top: i32) {
        let Self {
            sprite,
            at,
            along,
            reach,
            ..
        } = self;
        let count = (rows.len() / row_length) as i32;
        let first = ((at.y - reach).floor() as i32).max(top);
        let last = ((at.y + reach).ceil() as i32).min(top + count - 1);
        let left = ((at.x - reach).floor() as i32).max(0);
        let right = ((at.x + reach).ceil() as i32).min(row_length as i32 / 4 - 1);
        let (width, height) = sprite.pixels.dimensions();
        for y in first..=last {
            for x in left..=right {
                let from = Point::new(x as f32 + 0.5, y as f32 + 0.5) - *at;
                let across = along.x * from.x - along.y * from.y;
                let u = if self.is_mirrored { -across } else { across };
                let u = u + sprite.middle.x - 0.5;
                let v = along.y * from.x + along.x * from.y + sprite.middle.y - 0.5;
                if u < 0.0 || v < 0.0 || u >= (width - 1) as f32 || v >= (height - 1) as f32 {
                    continue;
                }
                let (column, row) = (u as usize, v as usize);
                let (right, down) = (u - column as f32, v - row as f32);
                let weights = [
                    ((0, 0), (1.0 - right) * (1.0 - down)),
                    ((1, 0), right * (1.0 - down)),
                    ((0, 1), (1.0 - right) * down),
                    ((1, 1), right * down),
                ];
                // The color times the opacity, and the opacity.
                let mut sum = [0.0; 4];
                for ((dx, dy), weight) in weights {
                    let place = (row + dy) * width as usize + column + dx;
                    let pixel = &sprite.pixels.as_raw()[4 * place..][..4];
                    let alpha = f32::from(pixel[3]) / 255.0 * weight;
                    (0..3).for_each(|c| sum[c] += alpha * f32::from(pixel[c]));
                    sum[3] += alpha;
                }
                let opacity = sum[3];
                if opacity < 0.02 {
                    continue;
                }
                let pixel = &mut rows[(y - top) as usize * row_length + 4 * x as usize..][..4];
                blend(pixel, [0, 1, 2].map(|c| sum[c] / opacity), opacity);
            }
        }
    }
}

/// Puts a color on a pixel, which may be transparent.
fn blend(pixel: &mut [u8], color: [f32; 3], opacity: f32) {
    let below = f32::from(pixel[3]) / 255.0 * (1.0 - opacity);
    let both = opacity + below;
    if both <= 0.0 {
        return;
    }
    for (value, color) in pixel.iter_mut().zip(color) {
        *value = ((color * opacity + f32::from(*value) * below) / both).round() as u8;
    }
    pixel[3] = (255.0 * both).round() as u8;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::made_up;

    #[test]
    fn small_birds_make_a_large_one() {
        let birds = made_up::birds(8);
        let mosaic = Mosaic {
            close: 0.0,
            ..Mosaic::of(&birds, None)
        };
        let finish = Finish {
            ground: Some([255, 0, 255]),
            ..Finish::PLAIN
        };
        let (picture, shown) = mosaic.picture(&birds, [300, 300], &finish);
        assert!(!shown.is_empty());
        // Where the large bird is, and where small birds are.
        let bird = &birds[mosaic.bird];
        let scale = ROOM * 300.0 / bird.pixels.width().max(bird.pixels.height()) as f32;
        let middle = Point::new(bird.pixels.width() as f32, bird.pixels.height() as f32) / 2.0;
        let (mut right, mut wrong) = (0, 0);
        for (x, y, pixel) in picture.enumerate_pixels() {
            let from = Point::new(x as f32 - 149.5, y as f32 - 149.5);
            let is_bird = bird.outline.distance(bird.to_units(from / scale + middle)) < 0.0;
            let is_covered = pixel.0 != [255, 0, 255, 255];
            if is_bird == is_covered {
                right += 1;
            } else {
                wrong += 1;
            }
        }
        assert!(wrong * 20 < right, "{wrong} of {right}");
        assert_eq!(picture, mosaic.picture(&birds, [300, 300], &finish).0);
    }

    #[test]
    fn small_birds_are_only_mirrored_if_they_may() {
        let birds = made_up::birds(8);
        let small = Vec::from_iter(birds[1..].iter().map(Small::new));
        for may_mirror in [true, false] {
            let mosaic = Mosaic {
                may_mirror,
                ..Mosaic::of(&birds, Some(0))
            };
            let large = Large::new(&birds[0], [200, 200], &mosaic, &mut Tones::of(&small));
            let laid = mosaic.lay(&large, &small);
            assert_eq!(laid.iter().any(|one| one.is_mirrored), may_mirror);
        }
    }

    /// A made-up bird in a single color.
    fn plain(number: usize, color: [u8; 3]) -> Bird {
        let Bird { pixels, about, .. } = made_up::birds(number + 1).remove(number);
        let mut pixels = RgbaImage::clone(&pixels);
        let paint = |pixel: &mut Rgba<u8>| pixel.0[..3].copy_from_slice(&color);
        pixels.pixels_mut().for_each(paint);
        Bird::new(pixels, about).unwrap()
    }

    #[test]
    fn small_birds_keep_their_colors() {
        // All of them have as much green, and also as much red and blue together.
        let birds = [[200, 60, 60], [60, 60, 200], [130, 60, 130]];
        let birds = Vec::from_iter((0..3).map(|k| plain(k, birds[k])));
        for (bird, close) in [(0, 0.0), (1, 1.0), (2, 0.5)] {
            let mosaic = Mosaic {
                close,
                ..Mosaic::of(&birds, Some(bird))
            };
            let (picture, _) = mosaic.picture(&birds, [200, 200], &Finish::PLAIN);
            let there = picture.pixels().filter(|pixel| pixel.0[3] > 200);
            assert!(there.clone().count() > 5000);
            let is_known = |Rgba([r, g, b, _]): &&Rgba<u8>| {
                let both = i32::from(*r) + i32::from(*b);
                g.abs_diff(60) < 4 && (both - 260).abs() < 9
            };
            // Scaling changes some pixels at the edges a little.
            let (known, all) = (there.clone().filter(is_known).count(), there.count());
            assert!(known * 100 > all * 97, "{known} of {all}");
        }
    }

    #[test]
    fn birds_that_do_not_help_are_left_out() {
        let colors = [
            [40, 40, 40],
            [90, 80, 70],
            [60, 50, 40],
            [70, 70, 70],
            [0, 255, 0],
        ];
        let birds = colors.into_iter().enumerate();
        let birds = Vec::from_iter(birds.map(|(k, color)| plain(k, color)));
        let (picture, shown) =
            Mosaic::of(&birds, Some(0)).picture(&birds, [200, 200], &Finish::PLAIN);
        assert!(!shown.contains(&4) && shown.len() > 1, "{shown:?}");
        assert!(picture.pixels().all(|pixel| pixel.0[1] < 200));
    }

    #[test]
    fn the_large_bird_is_not_a_small_one() {
        let colors = [[200, 200, 200], [20, 20, 20], [0, 255, 0], [120, 120, 120]];
        let birds = Vec::from_iter((0..4).map(|k| plain(k, colors[k])));
        let green = Mosaic::of(&birds, Some(2));
        assert_eq!(green.bird, 2);
        let (picture, shown) = green.picture(&birds, [200, 200], &Finish::PLAIN);
        assert!(shown.len() > 1 && shown.contains(&2), "{shown:?}");
        assert!(picture.pixels().all(|pixel| pixel.0[1] < 220));
        // There is no other bird to make it of.
        let (_, shown) =
            Mosaic::of(&birds[2..3], None).picture(&birds[2..3], [200, 200], &Finish::PLAIN);
        assert_eq!(shown, [0]);
    }

    /// Photos are added while one looks at the picture.
    #[test]
    fn more_birds_do_not_move_the_large_one() {
        let birds = made_up::birds(12);
        let covered = |count: usize| {
            let mosaic = Mosaic::of(&birds[..count], Some(3));
            let (picture, _) = mosaic.picture(&birds[..count], [200, 200], &Finish::PLAIN);
            Vec::from_iter(picture.pixels().map(|pixel| pixel.0[3] > 128))
        };
        let (few, many) = (covered(8), covered(12));
        let changed = few.iter().zip(&many).filter(|(few, many)| few != many);
        assert!(changed.count() < few.len() / 25);
    }

    #[test]
    fn a_portrait_works_with_any_bird() {
        let birds = [made_up::disc(20.0)];
        let mosaic = Mosaic {
            close: 1.0,
            ..Mosaic::of(&birds, None)
        };
        for size in [[0, 0], [1, 1], [90, 40]] {
            mosaic.picture(&birds, size, &Finish::PLAIN);
        }
        mosaic.picture(&[], [20, 20], &Finish::PLAIN);
    }
}
