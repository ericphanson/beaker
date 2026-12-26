//! Arranging birds on a canvas by their outlines.
//!
//! The birds are packed round the centre, large ones first. Then all grow together, and after each
//! step every bird moves to where its neighbours press on it least, until no more growth is
//! possible. What is left of the free space goes to the birds next to it. This is done several
//! times with slightly different sizes, and the fullest canvas wins.

use std::cmp::Reverse;

use image::{GrayImage, Luma};
use imageproc::region_labelling::{connected_components, Connectivity};
use rayon::prelude::*;

use crate::geometry::PixelRect;

/// The space between birds, as a share of the side of the square that each bird has on average.
const GAP: f32 = 0.05;
/// Grid cells along the side of that square, and the fewest along that of the canvas.
const CELLS: (f32, f32) = (60.0, 200.0);
/// How far a bird moves at once, in cells.
const STEP: i32 = 5;
/// Arrangements to choose from, and how much sizes differ between them.
const TRIES: u64 = 8;
const VARIETY: f32 = 0.1;
/// How much a bird is drawn to the side from which it looks inwards.
const INWARD: f32 = 0.3;
/// A bird may grow by this much more than the others to fill a hole.
const EXTRA: f32 = 1.35;
/// One step of growth.
const GROWTH: f32 = 1.03;
/// How often all birds may move without making room for the next step.
const PATIENCE: i32 = 12;
/// A bird that would have to be enlarged by more than this to match the others is left out.
const TOO_SMALL: f32 = 2.5;

/// Longest side of `Shape::mask`.
const OUTLINE: u32 = 256;
/// Opacity that counts as part of a bird.
const VISIBLE: u8 = 40;
/// Below the first opacity there is haze, not bird, and above the second there is only bird.
const LEVELS: (f32, f32) = (0.35, 0.8);
/// A piece that stands apart and has less than this share of the whole is no part of the bird.
const SPECK: f32 = 0.08;
/// Along the edge of the photo, a bird with this share of its length is cut off.
const CUT_AT_EDGE: f32 = 0.05;
/// So is one that ends in a straight line of this share elsewhere: the model saw no more of it.
const CUT_ELSEWHERE: f32 = 0.35;
/// What fills more than this share of its box is a piece of the photo: an ellipse fills 0.79.
const BOX: f32 = 0.85;

/// A bird to place.
#[derive(Debug, Clone)]
pub struct Shape {
    /// Not 0 where the bird is. A reduced picture.
    mask: GrayImage,
    /// Width and height of the bird in pixels. It never gets larger than this.
    pub size: (u32, u32),
    /// From -1, looking left, to 1, looking right.
    pub facing: f32,
    /// Where it is cut off: left, top, right, bottom.
    pub cut: [bool; 4],
    /// Pixels of the bird.
    area: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeftOut {
    /// It has too few pixels.
    Small,
    /// It is cut off, and there is no room at that edge of the canvas.
    Cut,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Collage {
    /// As asked for, or smaller if the birds have too few pixels.
    pub size: (u32, u32),
    /// Where each shape goes.
    pub places: Vec<Result<PixelRect, LeftOut>>,
}

/// Clears haze, and specks that stand apart.
pub fn tidy(alpha: &mut GrayImage) {
    let (dark, light) = LEVELS;
    for a in alpha.iter_mut() {
        *a = ((f32::from(*a) / 255.0 - dark) / (light - dark) * 255.0) as u8;
    }
    let small = reduced(alpha);
    let pieces = connected_components(&small, Connectivity::Eight, Luma([0]));
    let mut sizes = vec![0; pieces.iter().max().map_or(0, |last| *last as usize + 1)];
    pieces.iter().for_each(|&piece| sizes[piece as usize] += 1);
    let least = SPECK * sizes.iter().skip(1).sum::<i32>() as f32;
    let (width, height) = alpha.dimensions();
    for (x, y, a) in alpha.enumerate_pixels_mut() {
        let piece = pieces.get_pixel(x * small.width() / width, y * small.height() / height);
        if piece.0[0] == 0 || (sizes[piece.0[0] as usize] as f32) < least {
            a.0[0] = 0;
        }
    }
}

/// A small picture of where the bird is, with its thin parts.
fn reduced(alpha: &GrayImage) -> GrayImage {
    let (width, height) = alpha.dimensions();
    let share = (OUTLINE as f32 / width.max(height) as f32).min(1.0);
    let side = |side: u32| ((side as f32 * share).ceil() as u32).max(1);
    let mut small = GrayImage::new(side(width), side(height));
    for (x, y, a) in alpha.enumerate_pixels() {
        if a.0[0] >= VISIBLE {
            let (x, y) = (x * small.width() / width, y * small.height() / height);
            small.put_pixel(x, y, Luma([255]));
        }
    }
    small
}

impl Shape {
    /// `alpha` is the mask trimmed to the bird, and `at_edge` says on which sides it touches the
    /// edge of the photo.
    pub fn new(alpha: &GrayImage, at_edge: [bool; 4], facing: f32) -> Self {
        let (width, height) = alpha.dimensions();
        let solid = |x: u32, y: u32| alpha.get_pixel(x, y).0[0] >= 128;
        let column = |x: u32| (0..height).filter(|&y| solid(x, y)).count();
        let row = |y: u32| (0..width).filter(|&x| solid(x, y)).count();
        // The outermost pixels may be soft.
        let lines = [
            column(2.min(width - 1)),
            row(2.min(height - 1)),
            column(width.saturating_sub(3)),
            row(height.saturating_sub(3)),
        ];
        let length = width.max(height) as f32;
        let area = alpha.iter().filter(|&&a| a >= VISIBLE).count();
        Self {
            mask: reduced(alpha),
            size: (width, height),
            facing,
            cut: std::array::from_fn(|side| {
                let least = [CUT_ELSEWHERE, CUT_AT_EDGE][usize::from(at_edge[side])];
                lines[side] as f32 > least * length
            }),
            area: area as f32,
        }
    }

    /// How large it looks, as a length in its pixels. Long tails and wings count, but not in full.
    fn look(&self) -> f32 {
        let longest = self.size.0.max(self.size.1) as f32;
        self.area.sqrt().powf(0.6) * (longest / 2.0).powf(0.4)
    }

    /// Whether it is rather a piece of the photo than a bird.
    pub fn is_box(&self) -> bool {
        self.area > BOX * self.size.0 as f32 * self.size.1 as f32
    }
}

/// Finds a place for each shape. The same arguments give the same places; another `seed` gives
/// others.
pub fn arrange(shapes: &[Shape], canvas: (u32, u32), seed: u64) -> Collage {
    let mut places = vec![Err(LeftOut::Small); shapes.len()];
    let mut chosen: Vec<usize> = (0..shapes.len()).collect();

    // The scale of each bird that makes it as large as it should be, up to a common factor.
    let usual = median(chosen.iter().map(|&k| shapes[k].look()).collect());
    let even = |k: usize| {
        let look = shapes[k].look();
        (look / usual).sqrt().clamp(0.7, 1.5) / look
    };
    let area = |k: usize| shapes[k].area * even(k) * even(k);
    let cover = (0.52 - 0.35 / (chosen.len() as f32).sqrt()).max(0.3);
    let canvas_area = canvas.0 as f32 * canvas.1 as f32;
    let common = (cover * canvas_area / chosen.iter().map(|&k| area(k)).sum::<f32>()).sqrt();
    // At least half of the birds must have enough pixels.
    let shrink = (1.0 / median(chosen.iter().map(|&k| even(k) * common).collect())).min(1.0);
    let common = common * shrink;
    chosen.retain(|&k| even(k) * common <= TOO_SMALL);
    let size = (canvas.0 as f32 * shrink, canvas.1 as f32 * shrink);
    chosen.sort_by(|&a, &b| area(b).total_cmp(&area(a)));
    let mut edges = Edges::default();
    chosen.retain(|&k| {
        let scale = (even(k) * common).min(1.0);
        let (width, height) = shapes[k].size;
        let shares = (
            width as f32 * scale / size.0,
            height as f32 * scale / size.1,
        );
        let fits = edges.take(shapes[k].cut, shares);
        if !fits {
            places[k] = Err(LeftOut::Cut);
        }
        fits
    });

    let share = (size.0 * size.1 / chosen.len() as f32).sqrt();
    let cell = (share / CELLS.0).min((size.0 * size.1).sqrt() / CELLS.1);
    let count = |side: f32| ((side / cell).round() as i32).max(1);
    let table = Table::new((count(size.0), count(size.1)), GAP * share / cell);
    let cells = (table.size.0 as f32 / size.0, table.size.1 as f32 / size.1);
    let birds: Vec<Bird> = chosen
        .iter()
        .map(|&k| Bird::new(&shapes[k], cells, even(k), &table))
        .collect();
    let best = (0..TRIES)
        .into_par_iter()
        .map(|k| {
            let dice = Dice(seed.wrapping_mul(TRIES).wrapping_add(k));
            attempt(table.clone(), birds.clone(), common, dice)
        })
        .collect::<Vec<_>>()
        .into_iter()
        .reduce(|a, b| if b.0 > a.0 { b } else { a });
    let birds = best.expect("there is more than one try").1;

    // The cover was a guess: the canvas may be larger if no bird is as large as it could be.
    let largest = birds.iter().map(|bird| bird.scale).fold(1e-3, f32::max);
    let zoom = (1.0 / largest).min(1.0 / shrink).max(1.0);
    let round = |side: f32| ((side * zoom).round() as u32).max(1);
    let size = (round(size.0), round(size.1));
    for (&k, bird) in chosen.iter().zip(&birds) {
        let [left, top, right, bottom] = bird.shape.cut;
        let scale = bird.scale * zoom;
        let span = |at: i32, cells: f32, side: u32, all: u32, start: bool, end: bool| {
            let side = ((side as f32 * scale) as u32).clamp(1, all);
            let at = match (start, end) {
                (true, _) => 0,
                (_, true) => all,
                _ => (at as f32 / cells * zoom).round() as u32,
            };
            (at.min(all - side), side)
        };
        let (x, width) = span(bird.at.0, cells.0, bird.shape.size.0, size.0, left, right);
        let (y, height) = span(bird.at.1, cells.1, bird.shape.size.1, size.1, top, bottom);
        places[k] = Ok(PixelRect {
            x,
            y,
            width,
            height,
        });
    }
    Collage { size, places }
}

fn median(mut values: Vec<f32>) -> f32 {
    values.sort_by(f32::total_cmp);
    values[values.len() / 2]
}

/// What cut birds take up of the edges of the canvas: left, top, right, bottom.
#[derive(Default)]
struct Edges {
    used: [f32; 4],
    corners: Vec<[bool; 4]>,
}

impl Edges {
    /// Whether there is room for one more bird, with its width and height as shares of the canvas.
    fn take(&mut self, cut: [bool; 4], (width, height): (f32, f32)) -> bool {
        let lengths = [height, width, height, width];
        let is_corner = cut.iter().filter(|&&cut| cut).count() > 1;
        let fits = !(cut[0] && cut[2] || cut[1] && cut[3])
            && !(is_corner && self.corners.contains(&cut))
            && (0..4).all(|side| !cut[side] || self.used[side] + lengths[side] < 0.95);
        if fits {
            (0..4)
                .filter(|&side| cut[side])
                .for_each(|side| self.used[side] += lengths[side]);
            if is_corner {
                self.corners.push(cut);
            }
        }
        fits
    }
}

/// Moves all birds together to the middle, unless some belong at an edge.
fn center(birds: &mut [Bird], size: (i32, i32)) {
    let is_cut = |side: usize| birds.iter().any(|bird| bird.shape.cut[side]);
    let off = |spans: Vec<Span>, all: i32| {
        let first = spans.iter().map(|span| span.0).min().unwrap_or(0);
        let last = spans
            .iter()
            .map(|span| span.0 + span.1)
            .max()
            .unwrap_or(all);
        (all - last - first) / 2
    };
    let mut by = (0, 0);
    if !is_cut(0) && !is_cut(2) {
        by.0 = off(
            birds.iter().map(|b| (b.at.0, b.stamp.size.0)).collect(),
            size.0,
        );
    }
    if !is_cut(1) && !is_cut(3) {
        by.1 = off(
            birds.iter().map(|b| (b.at.1, b.stamp.size.1)).collect(),
            size.1,
        );
    }
    for bird in birds {
        bird.at = (bird.at.0 + by.0, bird.at.1 + by.1);
    }
}

/// One arrangement and how good it is.
fn attempt<'a>(
    mut table: Table,
    mut birds: Vec<Bird<'a>>,
    guess: f32,
    mut dice: Dice,
) -> (f32, Vec<Bird<'a>>) {
    for bird in &mut birds {
        bird.even *= 1.0 + VARIETY * (2.0 * dice.roll() - 1.0);
    }
    let cut = |bird: &Bird| bird.shape.cut.contains(&true);
    let mut order: Vec<usize> = (0..birds.len()).collect();
    order.sort_by_key(|&k| Reverse(cut(&birds[k])));

    let (mut small, mut large) = (0.0, 1.6 * guess);
    let mut packed = None;
    while packed.is_none() || large - small > 0.02 * large {
        let common = (small + large) / 2.0;
        if table.pack(&mut birds, &order, common) {
            small = common;
            packed = Some(birds.clone());
        } else {
            large = common;
        }
    }
    let mut best = packed.expect("the loop ends with it");
    best.iter().for_each(|bird| table.put(bird));
    birds = best.clone();

    let (mut common, mut patience) = (small, 0);
    while patience < PATIENCE {
        table.settle_all(&mut birds, &order);
        if table.settle_all(&mut birds, &order) >= table.gap {
            best = birds.clone();
            common *= GROWTH;
            patience = 0;
            if birds.iter().all(|bird| bird.scale >= bird.most) {
                break;
            }
            for bird in &mut birds {
                table.lift(bird);
                bird.resize(common, &table);
                table.put(bird);
            }
        } else {
            patience += 1;
        }
    }
    birds.iter().for_each(|bird| table.lift(bird));
    birds = best;
    birds.iter().for_each(|bird| table.put(bird));

    common = birds.iter().map(|b| b.scale / b.even).fold(0.0, f32::max);
    let mut any = true;
    while any {
        any = false;
        for &k in &order {
            let bird = &mut birds[k];
            if bird.scale >= bird.most || bird.scale * GROWTH > common * bird.even * EXTRA {
                continue;
            }
            let before = bird.clone();
            table.lift(bird);
            bird.resize(bird.scale / bird.even * GROWTH, &table);
            table.put(bird);
            if table.settle(bird) >= table.gap {
                any = true;
            } else {
                table.lift(bird);
                *bird = before;
                table.put(bird);
            }
        }
    }
    let score = table.score(&birds);
    center(&mut birds, table.size);
    (score, birds)
}

/// The cells of a bird at some size.
#[derive(Debug, Clone, Default)]
struct Stamp {
    size: (i32, i32),
    cells: Vec<(i32, i32)>,
    /// Cells of the outline, and some inside, that stand for all when distances are measured.
    probes: Vec<(i32, i32)>,
}

impl Stamp {
    /// Covers each cell that the bird touches.
    fn new(mask: &GrayImage, (width, height): (f32, f32)) -> Self {
        let size = (width.ceil().max(1.0) as i32, height.ceil().max(1.0) as i32);
        let mut on = vec![false; (size.0 * size.1) as usize];
        let (across, down) = (width / mask.width() as f32, height / mask.height() as f32);
        let touched = |k: u32, share: f32, most: i32| {
            let last = ((k + 1) as f32 * share - 1e-3) as i32;
            (k as f32 * share) as i32..=last.min(most - 1)
        };
        for (x, y, _) in mask.enumerate_pixels().filter(|(_, _, p)| p.0[0] > 0) {
            for row in touched(y, down, size.1) {
                for column in touched(x, across, size.0) {
                    on[(row * size.0 + column) as usize] = true;
                }
            }
        }
        let is_on = |x: i32, y: i32| {
            (0..size.0).contains(&x) && (0..size.1).contains(&y) && on[(y * size.0 + x) as usize]
        };
        let all = (0..size.1).flat_map(|y| (0..size.0).map(move |x| (x, y)));
        let cells: Vec<_> = all.filter(|&(x, y)| is_on(x, y)).collect();
        let is_inside = |x: i32, y: i32| {
            is_on(x - 1, y) && is_on(x + 1, y) && is_on(x, y - 1) && is_on(x, y + 1)
        };
        let is_probe = |&(x, y): &(i32, i32)| !is_inside(x, y) || x % 4 == 0 && y % 4 == 0;
        let probes = cells.iter().copied().filter(is_probe).collect();
        Self {
            size,
            cells,
            probes,
        }
    }
}

/// A bird on the table.
#[derive(Clone)]
struct Bird<'a> {
    shape: &'a Shape,
    /// Its size in cells at scale 1.
    full: (f32, f32),
    /// Scale at which it looks as large as the others, up to a common factor.
    even: f32,
    /// The largest scale: that of the photo, or what fits on the table.
    most: f32,
    scale: f32,
    stamp: Stamp,
    /// The cell of its top left corner.
    at: (i32, i32),
}

impl<'a> Bird<'a> {
    fn new(shape: &'a Shape, cells: (f32, f32), even: f32, table: &Table) -> Self {
        let full = (shape.size.0 as f32 * cells.0, shape.size.1 as f32 * cells.1);
        let room = |side: i32| (side as f32 - 4.0 * table.gap).max(1.0);
        let fits = (room(table.size.0) / full.0).min(room(table.size.1) / full.1);
        Bird {
            shape,
            full,
            even,
            most: fits.min(1.0),
            scale: 0.0,
            stamp: Stamp::default(),
            at: (0, 0),
        }
    }

    /// Gives it a new size, with its centre or cut side where it was.
    fn resize(&mut self, common: f32, table: &Table) {
        self.scale = (common * self.even).min(self.most);
        let old = self.stamp.size;
        let size = (self.full.0 * self.scale, self.full.1 * self.scale);
        self.stamp = Stamp::new(&self.shape.mask, size);
        let (xs, ys) = table.room(self);
        self.at = (
            (self.at.0 + (old.0 - self.stamp.size.0) / 2).clamp(xs.0, xs.1),
            (self.at.1 + (old.1 - self.stamp.size.1) / 2).clamp(ys.0, ys.1),
        );
    }

    /// How far it is from the centre, as if at `at`: 1 at the middle of an edge.
    fn off_center(&self, at: (i32, i32), table: &Table) -> (f32, f32) {
        let off = |at: i32, size: i32, all: i32| (2 * at + size) as f32 / all as f32 - 1.0;
        (
            off(at.0, self.stamp.size.0, table.size.0),
            off(at.1, self.stamp.size.1, table.size.1),
        )
    }
}

/// The canvas as a grid of cells.
#[derive(Clone)]
struct Table {
    size: (i32, i32),
    /// Free cells between birds, and at the edges.
    gap: f32,
    /// How many birds are on each cell.
    covered: Vec<u8>,
}

type Span = (i32, i32);

/// The distance to the nearest bird or edge in a part of the table.
struct Distances {
    left: i32,
    top: i32,
    columns: i32,
    values: Vec<f32>,
}

impl Distances {
    fn index(&self, x: i32, y: i32) -> i32 {
        (y - self.top) * self.columns + x - self.left
    }
}

impl Table {
    fn new(size: (i32, i32), gap: f32) -> Self {
        Self {
            size,
            gap,
            covered: vec![0; (size.0 * size.1) as usize],
        }
    }

    /// Where the bird's left and top may be.
    fn room(&self, bird: &Bird) -> (Span, Span) {
        let span = |length: i32, size: i32, at_start: bool, at_end: bool| {
            let last = (length - size).max(0);
            match (at_start, at_end) {
                (true, _) => (0, 0),
                (_, true) => (last, last),
                _ => {
                    let first = (self.gap as i32 * 2).min(last / 2);
                    (first, last - first)
                }
            }
        };
        let [left, top, right, bottom] = bird.shape.cut;
        (
            span(self.size.0, bird.stamp.size.0, left, right),
            span(self.size.1, bird.stamp.size.1, top, bottom),
        )
    }

    fn put(&mut self, bird: &Bird) {
        self.change(bird, |count| count + 1);
    }

    fn lift(&mut self, bird: &Bird) {
        self.change(bird, |count| count - 1);
    }

    fn change(&mut self, bird: &Bird, change: impl Fn(u8) -> u8) {
        for (x, y) in &bird.stamp.cells {
            let cell = (y + bird.at.1) * self.size.0 + x + bird.at.0;
            let count = &mut self.covered[cell as usize];
            *count = change(*count);
        }
    }

    /// Places all birds on the empty table, each as near to the centre as it can be, and says
    /// whether that was possible. The table stays empty.
    fn pack(&self, birds: &mut [Bird], order: &[usize], common: f32) -> bool {
        // Cells on birds or too near to them.
        let mut taken = vec![false; self.covered.len()];
        let mut table = Table::new(self.size, self.gap);
        order.iter().all(|&k| {
            let bird = &mut birds[k];
            bird.resize(common, self);
            let (xs, ys) = self.room(bird);
            let mut best = None;
            for y in (ys.0..=ys.1).step_by(2) {
                for x in (xs.0..=xs.1).step_by(2) {
                    let off = bird.off_center((x, y), self);
                    let cost =
                        (off.0 * off.0 + off.1 * off.1).sqrt() + INWARD * off.0 * bird.shape.facing;
                    let start = y * self.size.0 + x;
                    let is_free =
                        |(x, y): &(i32, i32)| !taken[(start + y * self.size.0 + x) as usize];
                    if best.is_none_or(|(least, _)| cost < least)
                        && bird.stamp.probes.iter().all(is_free)
                    {
                        best = Some((cost, (x, y)));
                    }
                }
            }
            let Some((_, at)) = best else {
                return false;
            };
            bird.at = at;
            table.put(bird);
            let reach = self.gap.ceil() as i32;
            let columns = (
                (at.0 - reach).max(0),
                (at.0 + bird.stamp.size.0 + reach).min(self.size.0),
            );
            let rows = (
                (at.1 - reach).max(0),
                (at.1 + bird.stamp.size.1 + reach).min(self.size.1),
            );
            let distances = table.distances(columns, rows, [true; 4]);
            for y in rows.0..rows.1 {
                for x in columns.0..columns.1 {
                    if distances.values[distances.index(x, y) as usize] < self.gap {
                        taken[(y * self.size.0 + x) as usize] = true;
                    }
                }
            }
            table.lift(bird);
            true
        })
    }

    /// Distances in whole steps along rows, columns and diagonals, at most 8 % off. The margin
    /// counts as covered, but not on the sides where the bird is `cut`.
    fn distances(&self, xs: Span, ys: Span, cut: [bool; 4]) -> Distances {
        const DIAGONAL: f32 = std::f32::consts::SQRT_2;
        let columns = (xs.1 - xs.0) as usize;
        let inside = |length: i32, at_start: bool, at_end: bool| {
            let margin = self.gap as i32;
            let first = if at_start { i32::MIN } else { margin };
            first..if at_end { i32::MAX } else { length - margin }
        };
        let (inside_x, inside_y) = (
            inside(self.size.0, cut[0], cut[2]),
            inside(self.size.1, cut[1], cut[3]),
        );
        let mut values = vec![1e3_f32; columns * (ys.1 - ys.0) as usize];
        for (y, row) in (ys.0..).zip(values.chunks_mut(columns)) {
            let covered = (0..self.size.1).contains(&y).then(|| {
                let start = (y * self.size.0) as usize;
                &self.covered[start..start + self.size.0 as usize]
            });
            let row_is_inside = inside_y.contains(&y);
            for (x, value) in (xs.0..).zip(row) {
                let count = covered.and_then(|row| row.get(x as usize));
                if !row_is_inside || !inside_x.contains(&x) || count.is_some_and(|&n| n > 0) {
                    *value = 0.0;
                }
            }
        }
        // From the top left, and then the same from the bottom right.
        for _ in 0..2 {
            for start in (0..values.len()).step_by(columns) {
                let (above, row) = values.split_at_mut(start);
                let row = &mut row[..columns];
                if start > 0 {
                    let above = &above[start - columns..];
                    for (value, near) in row[1..].iter_mut().zip(above.windows(3)) {
                        let across = near[0].min(near[2]) + DIAGONAL;
                        *value = value.min(near[1] + 1.0).min(across);
                    }
                }
                let mut last = f32::INFINITY;
                for value in row {
                    *value = value.min(last + 1.0);
                    last = *value;
                }
            }
            values.reverse();
        }
        Distances {
            left: xs.0,
            top: ys.0,
            columns: columns as i32,
            values,
        }
    }

    /// Moves each bird a little and returns the smallest distance between any two.
    fn settle_all(&mut self, birds: &mut [Bird], order: &[usize]) -> f32 {
        let distances = order.iter().map(|&k| self.settle(&mut birds[k]));
        distances.fold(f32::INFINITY, f32::min)
    }

    /// Moves a bird a little, to where its neighbours press on it least, and returns its distance
    /// to the nearest one.
    fn settle(&mut self, bird: &mut Bird) -> f32 {
        self.lift(bird);
        let room = self.room(bird);
        let near = |at: i32, room: Span| ((at - STEP).max(room.0), (at + STEP).min(room.1));
        let (xs, ys) = (near(bird.at.0, room.0), near(bird.at.1, room.1));
        let reach = (self.gap * 3.0) as i32;
        let distances = self.distances(
            (xs.0 - reach, xs.1 + bird.stamp.size.0 + reach),
            (ys.0 - reach, ys.1 + bird.stamp.size.1 + reach),
            bird.shape.cut,
        );
        let push = |&distance: &f32| {
            let near = self.gap / (distance + self.gap / 2.0);
            near * near + if distance < 1.0 { 20.0 } else { 0.0 }
        };
        let push: Vec<f32> = distances.values.iter().map(push).collect();
        let probes: Vec<i32> = bird
            .stamp
            .probes
            .iter()
            .map(|(x, y)| y * distances.columns + x)
            .collect();
        let mut best = (f32::INFINITY, bird.at);
        for y in ys.0..=ys.1 {
            for x in xs.0..=xs.1 {
                let start = distances.index(x, y);
                let sum: f32 = probes.iter().map(|k| push[(start + k) as usize]).sum();
                let inward = INWARD / 2.0 * bird.off_center((x, y), self).0 * bird.shape.facing;
                let cost = sum / probes.len() as f32 + inward;
                if cost < best.0 {
                    best = (cost, (x, y));
                }
            }
        }
        bird.at = best.1;
        self.put(bird);
        let start = distances.index(bird.at.0, bird.at.1);
        probes
            .iter()
            .map(|k| distances.values[(start + k) as usize])
            .fold(f32::INFINITY, f32::min)
    }

    /// Higher for a fuller table with smaller holes and birds that look inwards.
    fn score(&self, birds: &[Bird]) -> f32 {
        let covered = self.covered.iter().filter(|&&count| count > 0).count();
        let distances = self.distances((0, self.size.0), (0, self.size.1), [false; 4]);
        let hole = distances.values.iter().copied().fold(0.0, f32::max) / self.gap;
        let inward = birds
            .iter()
            .map(|bird| -bird.off_center(bird.at, self).0 * bird.shape.facing);
        covered as f32 / self.covered.len() as f32 - 0.01 * hole
            + 0.05 * inward.sum::<f32>() / birds.len() as f32
    }
}

/// Numbers that look random and are the same in each run (SplitMix64).
struct Dice(u64);

impl Dice {
    /// From 0 to 1.
    fn roll(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 40) as f32 / (1_u32 << 24) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CANVAS: (u32, u32) = (900, 600);

    /// A leaning bird with a round body and a thin tail to the left.
    fn bird(length: u32, facing: f32) -> Shape {
        let size = length as f32;
        let alpha = GrayImage::from_fn(length, length * 2 / 3, |x, y| {
            let (x, y) = (x as f32 / size, y as f32 / size);
            let body = (x - 0.7).hypot((y - 0.3) * 1.2) < 0.3;
            let tail = x < 0.7 && (y - (0.6 - x * 0.4)).abs() < 0.04;
            Luma([if body || tail { 255 } else { 0 }])
        });
        Shape::new(&alpha, [false; 4], facing)
    }

    /// Checks what holds for every collage and returns the places.
    fn places(shapes: &[Shape], canvas: (u32, u32)) -> Vec<PixelRect> {
        let collage = arrange(shapes, canvas, 0);
        assert_eq!(collage, arrange(shapes, canvas, 0));
        let mut covered = GrayImage::new(collage.size.0, collage.size.1);
        let mut places = Vec::new();
        for (shape, place) in shapes.iter().zip(&collage.places) {
            let place = place.unwrap();
            assert!(place.width <= shape.size.0, "enlarged");
            for y in 0..place.height {
                for x in 0..place.width {
                    let (width, height) = shape.mask.dimensions();
                    let (u, v) = (x * width / place.width, y * height / place.height);
                    if shape.mask.get_pixel(u, v).0[0] > 0 {
                        let pixel = covered.get_pixel_mut(place.x + x, place.y + y);
                        assert_eq!(pixel.0[0], 0, "birds overlap at {x}, {y} of {place:?}");
                        pixel.0[0] = 255;
                    }
                }
            }
            places.push(place);
        }
        places
    }

    #[test]
    fn birds_fill_the_canvas_and_never_overlap() {
        for (count, least) in [(1, 0.2), (2, 0.2), (5, 0.25), (40, 0.4)] {
            let shapes: Vec<Shape> = (0..count).map(|k| bird(900 + k * 20, 0.0)).collect();
            let places = places(&shapes, CANVAS);
            let area = |(place, shape): (&PixelRect, &Shape)| {
                shape.area * (place.width as f32 / shape.size.0 as f32).powi(2)
            };
            let covered: f32 = places.iter().zip(&shapes).map(area).sum();
            let share = covered / (CANVAS.0 * CANVAS.1) as f32;
            assert!(share > least, "{count} birds cover {share}");
            for place in places {
                assert!(place.x > 5 && place.x + place.width < CANVAS.0 - 5);
                assert!(place.y > 5 && place.y + place.height < CANVAS.1 - 5);
            }
        }
    }

    #[test]
    fn another_seed_gives_another_collage() {
        let shapes = vec![bird(800, 0.0); 6];
        assert_ne!(arrange(&shapes, CANVAS, 0), arrange(&shapes, CANVAS, 1));
    }

    #[test]
    fn the_canvas_shrinks_rather_than_birds_grow() {
        let shapes = vec![bird(60, 0.0); 6];
        assert!(places(&shapes, CANVAS).iter().any(|place| place.width > 50));
        let (width, height) = arrange(&shapes, CANVAS, 0).size;
        assert!(width < 300);
        assert!((width as f32 / height as f32 - 1.5).abs() < 0.02);
    }

    #[test]
    fn a_tiny_bird_is_left_out_and_the_others_are_not() {
        let mut shapes = vec![bird(800, 0.0); 6];
        shapes.push(bird(20, 0.0));
        let places = arrange(&shapes, CANVAS, 0).places;
        assert_eq!(places[6], Err(LeftOut::Small));
        assert!(places[..6].iter().all(|place| place.is_ok()));
    }

    #[test]
    fn birds_look_inwards() {
        let shapes = [bird(800, -1.0), bird(800, 1.0)];
        let places = places(&shapes, CANVAS);
        assert!(places[0].x > places[1].x);
    }

    #[test]
    fn cut_birds_sit_at_the_edge_that_cut_them() {
        let mut shapes = vec![bird(800, 0.0); 9];
        shapes[1].cut = [false, false, false, true];
        shapes[2].cut = [true, false, false, false];
        shapes[3].cut = [false, false, true, false];
        shapes[4].cut = [true, true, false, false];
        let placed = places(&shapes, CANVAS);
        assert_eq!(placed[1].y + placed[1].height, CANVAS.1);
        assert_eq!(placed[2].x, 0);
        assert_eq!(placed[3].x + placed[3].width, CANVAS.0);
        assert_eq!((placed[4].x, placed[4].y), (0, 0));
        // One bird to a corner, and none that is cut on opposite sides.
        shapes[5].cut = [true, true, false, false];
        shapes[6].cut = [true, false, true, false];
        let places = arrange(&shapes, CANVAS, 0).places;
        let left_out = places.iter().filter(|place| **place == Err(LeftOut::Cut));
        assert_eq!(left_out.count(), 2);
        assert_eq!(places[6], Err(LeftOut::Cut));
    }

    #[test]
    fn haze_and_specks_go() {
        let mut alpha = GrayImage::from_fn(600, 400, |x, y| {
            let in_box = |left, top, side| {
                (left..left + side).contains(&x) && (top..top + side).contains(&y)
            };
            Luma([match () {
                () if in_box(100, 100, 200) => 250,
                () if in_box(450, 100, 100) => 250,
                () if in_box(580, 380, 15) => 250,
                () if x < 100 => 70,
                () => 0,
            }])
        });
        tidy(&mut alpha);
        let at = |x, y| alpha.get_pixel(x, y).0[0];
        assert_eq!((at(150, 150), at(500, 150)), (255, 255));
        assert_eq!((at(50, 150), at(585, 385)), (0, 0));
    }

    #[test]
    fn straight_lines_are_cuts() {
        let half = GrayImage::from_fn(200, 100, |x, y| {
            let distance = (x as f32 - 100.0).hypot(y as f32 - 100.0);
            Luma([if distance < 100.0 { 255 } else { 0 }])
        });
        let shape = Shape::new(&half, [false; 4], 0.0);
        assert_eq!(shape.cut, [false, false, false, true]);
        assert!(!shape.is_box());
        assert!(Shape::new(&GrayImage::from_pixel(9, 9, Luma([255])), [false; 4], 0.0).is_box());
        // The end of a tail is a cut only where the photo ends.
        assert_eq!(bird(200, 0.0).cut, [false; 4]);
    }
}
