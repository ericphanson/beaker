//! Arranging birds on a canvas by their outlines.
//!
//! The birds are packed round the centre, large ones first. Then each in turn grows a little, if
//! there is room, and moves to where its neighbours press on it least, until none can grow. This is
//! done several times with slightly different sizes, and the fullest canvas wins.
//!
//! Pairs are `[across, down]`; the four sides are left, top, right and bottom, so that the sides of
//! `axis` are `axis` and `axis + 2`.

use std::array::from_fn;

use image::{GrayImage, Luma, RgbaImage};
use imageproc::distance_transform::Norm;
use imageproc::morphology::dilate;
use imageproc::region_labelling::{connected_components, Connectivity};
use rayon::prelude::*;

use crate::geometry::PixelRect;

/// The space between birds, as a share of the side of the square that each bird has on average, or
/// of the shorter side of the canvas if that is less.
const GAP: f32 = 0.05;
/// Grid cells along the side of that square, and the fewest along that of the canvas.
const CELLS: [f32; 2] = [60.0, 200.0];
/// How far a bird moves at once, in cells.
const STEP: i32 = 5;
/// Arrangements to choose from, and how much the sizes differ between them.
const TRIES: u64 = 8;
const VARIETY: f32 = 0.1;
/// How much a bird is drawn to the side from which it looks inwards.
const INWARD: f32 = 0.3;
/// One step of growth, and how much more than the others a bird may grow to fill a hole.
const GROWTH: f32 = 1.03;
const EXTRA: f32 = 1.35;
/// A bird that would have to be enlarged by more than this to match the others is left out.
const TOO_SMALL: f32 = 2.5;

/// Opacity that counts as part of a bird: a tenth can hardly be seen.
pub const VISIBLE: u8 = 25;
/// Longest side of `Shape::mask`.
const OUTLINE: u32 = 256;
/// Below the first opacity there is haze, not bird, and above the second there is only bird.
const LEVELS: [f32; 2] = [0.35, 0.8];
/// A piece that stands apart and has less than this share of the whole is no part of the bird.
const SPECK: f32 = 0.15;
/// How far soft edges reach out from solid parts, in pixels of the reduced picture.
const SOFT: u8 = 3;
/// Along the edge of the photo, a bird is cut off over more than this share of its length.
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
    /// Pixels of the bird.
    area: f32,
    /// Width and height of the bird in pixels. It never gets larger than this.
    pub size: [u32; 2],
    /// From -1, looking left, to 1, looking right.
    pub facing: f32,
    /// The sides on which it is cut off.
    pub cut: [bool; 4],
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
    pub size: [u32; 2],
    /// Where each shape goes.
    pub places: Vec<Result<PixelRect, LeftOut>>,
}

/// Clears haze, and specks that stand apart.
pub fn tidy(alpha: &mut GrayImage) {
    let [dark, light] = LEVELS;
    for a in alpha.iter_mut() {
        *a = ((f32::from(*a) / 255.0 - dark) / (light - dark) * 255.0) as u8;
    }
    let (width, height) = alpha.dimensions();
    let solid = reduced([width, height], |x, y| alpha.get_pixel(x, y).0[0] >= 128);
    let pieces = connected_components(&solid, Connectivity::Eight, Luma([0]));
    let mut sizes = vec![0; pieces.iter().max().map_or(0, |last| *last as usize) + 1];
    pieces.iter().for_each(|&piece| sizes[piece as usize] += 1);
    sizes[0] = 0;
    let least = SPECK * sizes.iter().sum::<i32>() as f32;
    let bird = GrayImage::from_fn(solid.width(), solid.height(), |x, y| {
        let size = sizes[pieces.get_pixel(x, y).0[0] as usize];
        Luma([if size as f32 > least { 255 } else { 0 }])
    });
    let near = dilate(&bird, Norm::LInf, SOFT);
    for (x, y, a) in alpha.enumerate_pixels_mut() {
        let (x, y) = (x * near.width() / width, y * near.height() / height);
        a.0[0] = a.0[0].min(near.get_pixel(x, y).0[0]);
    }
}

/// A small picture of where the bird is, with its thin parts.
fn reduced([width, height]: [u32; 2], is_bird: impl Fn(u32, u32) -> bool) -> GrayImage {
    let share = (OUTLINE as f32 / width.max(height) as f32).min(1.0);
    let side = |side: u32| ((side as f32 * share).ceil() as u32).max(1);
    let mut small = GrayImage::new(side(width), side(height));
    for y in 0..height {
        for x in (0..width).filter(|&x| is_bird(x, y)) {
            let (x, y) = (x * small.width() / width, y * small.height() / height);
            small.put_pixel(x, y, Luma([255]));
        }
    }
    small
}

impl Shape {
    /// `cutout` is trimmed to the bird, and `at_edge` says on which sides that is the edge of the
    /// photo.
    pub fn new(cutout: &RgbaImage, at_edge: [bool; 4], facing: f32) -> Self {
        let size = [cutout.width(), cutout.height()];
        let opacity = |x: u32, y: u32| cutout.get_pixel(x, y).0[3];
        // Solid pixels along each side; the outermost ones may be soft.
        let line = |side: usize| {
            let last = size[side % 2] - 1;
            let at = if side < 2 {
                2.min(last)
            } else {
                last.saturating_sub(2)
            };
            let solid = |&along: &u32| match side % 2 {
                0 => opacity(at, along) >= 128,
                _ => opacity(along, at) >= 128,
            };
            (0..size[1 - side % 2]).filter(solid).count() as f32
        };
        let longest = size[0].max(size[1]) as f32;
        Self {
            mask: reduced(size, |x, y| opacity(x, y) >= VISIBLE),
            area: cutout.pixels().filter(|p| p.0[3] >= VISIBLE).count() as f32,
            size,
            facing,
            cut: from_fn(|side| {
                line(side) > longest * [CUT_ELSEWHERE, CUT_AT_EDGE][usize::from(at_edge[side])]
            }),
        }
    }

    /// Whether it is rather a piece of the photo than a bird.
    pub fn is_box(&self) -> bool {
        self.area > BOX * self.size[0] as f32 * self.size[1] as f32
    }

    /// How large it looks, as a length in its pixels. Long tails and wings count, but not in full.
    fn look(&self) -> f32 {
        let longest = self.size[0].max(self.size[1]) as f32;
        self.area.sqrt().powf(0.6) * (longest / 2.0).powf(0.4)
    }
}

/// Finds a place for each shape. The same arguments give the same places; another `seed` gives
/// others.
pub fn arrange(shapes: &[Shape], canvas: [u32; 2], seed: u64) -> Collage {
    if shapes.is_empty() {
        return Collage {
            size: canvas,
            places: Vec::new(),
        };
    }
    let looks: Vec<f32> = shapes.iter().map(Shape::look).collect();
    let usual = median(&looks);
    // The scale of each bird that makes it as large as it should be, up to a common factor.
    let even: Vec<f32> = looks
        .iter()
        .map(|look| (look / usual).sqrt().clamp(0.7, 1.5) / look)
        .collect();
    let areas: Vec<f32> = shapes
        .iter()
        .zip(&even)
        .map(|(s, e)| s.area * e * e)
        .collect();
    // A guess at how much of the canvas birds will cover, by their number.
    let cover = (0.52 - 0.35 / (shapes.len() as f32).sqrt()).max(0.3);
    let canvas = canvas.map(|side| side as f32);
    let common = (cover * canvas[0] * canvas[1] / areas.iter().sum::<f32>()).sqrt();
    // At least half of the birds must have enough pixels.
    let shrink = (1.0 / (common * median(&even))).min(1.0);
    let (common, size) = (common * shrink, canvas.map(|side| side * shrink));

    let mut places = vec![Err(LeftOut::Small); shapes.len()];
    let mut chosen: Vec<usize> = (0..shapes.len())
        .filter(|&k| even[k] * common <= TOO_SMALL)
        .collect();
    chosen.sort_by(|&a, &b| areas[b].total_cmp(&areas[a]));
    let (mut used, mut corners) = ([0.0; 4], Vec::new());
    chosen.retain(|&k| {
        let Shape {
            cut, size: full, ..
        } = shapes[k];
        let scale = (even[k] * common).min(1.0);
        let along: [f32; 4] =
            from_fn(|side| full[1 - side % 2] as f32 * scale / size[1 - side % 2]);
        let is_corner = (cut[0] || cut[2]) && (cut[1] || cut[3]);
        let fits = !(cut[0] && cut[2] || cut[1] && cut[3] || is_corner && corners.contains(&cut))
            && (0..4).all(|side| !cut[side] || used[side] + along[side] < 0.95);
        if fits {
            (0..4)
                .filter(|&side| cut[side])
                .for_each(|side| used[side] += along[side]);
            corners.push(cut);
        } else {
            places[k] = Err(LeftOut::Cut);
        }
        fits
    });
    // Those with the least choice come first.
    chosen.sort_by_key(|&k| shapes[k].cut == [false; 4]);

    let share = (size[0] * size[1] / chosen.len().max(1) as f32).sqrt();
    let share = share.min(size[0]).min(size[1]);
    let cell = (share / CELLS[0]).min((size[0] * size[1]).sqrt() / CELLS[1]);
    let table = Table::new(
        size.map(|side| (side / cell).round() as i32),
        GAP * share / cell,
    );
    let cells: [f32; 2] = from_fn(|axis| table.size[axis] as f32 / size[axis]);
    let birds: Vec<Bird> = chosen
        .iter()
        .map(|&k| Bird::new(&shapes[k], even[k], cells, &table))
        .collect();
    let tries: Vec<_> = (0..TRIES)
        .into_par_iter()
        .map(|k| {
            attempt(
                &table,
                &birds,
                common,
                Dice(seed.wrapping_mul(TRIES).wrapping_add(k)),
            )
        })
        .collect();
    let best = tries
        .into_iter()
        .reduce(|a, b| if b.0 > a.0 { b } else { a });
    let birds = best.map_or(Vec::new(), |best| best.1);

    // The cover was a guess: the canvas may be larger if no bird is as large as it could be.
    let largest = birds.iter().map(|bird| bird.scale).fold(1e-3, f32::max);
    let zoom = (1.0 / largest).min(1.0 / shrink).max(1.0);
    let size = size.map(|side| ((side * zoom).round() as u32).max(1));
    for (&k, bird) in chosen.iter().zip(&birds) {
        let Shape {
            cut, size: full, ..
        } = shapes[k];
        let [(x, width), (y, height)] = from_fn(|axis| {
            let side = ((full[axis] as f32 * bird.scale * zoom) as u32).clamp(1, size[axis]);
            let at = match (cut[axis], cut[axis + 2]) {
                (true, _) => 0,
                (_, true) => size[axis],
                _ => (bird.at[axis] as f32 / cells[axis] * zoom).round() as u32,
            };
            (at.min(size[axis] - side), side)
        });
        places[k] = Ok(PixelRect {
            x,
            y,
            width,
            height,
        });
    }
    Collage { size, places }
}

fn median(values: &[f32]) -> f32 {
    let mut values = values.to_vec();
    values.sort_by(f32::total_cmp);
    values[values.len() / 2]
}

/// One arrangement and how good it is.
fn attempt<'a>(
    table: &Table,
    birds: &[Bird<'a>],
    guess: f32,
    mut dice: Dice,
) -> (f32, Vec<Bird<'a>>) {
    let (mut table, mut birds) = (table.clone(), birds.to_vec());
    for bird in &mut birds {
        bird.even *= 1.0 + VARIETY * (2.0 * dice.roll() - 1.0);
    }
    // The largest common scale at which there is room for all.
    let (mut fits, mut too_large) = (0.0, 1.6 * guess);
    let mut packed = None;
    while packed.is_none() || too_large - fits > 0.02 * too_large {
        let common = (fits + too_large) / 2.0;
        if table.pack(&mut birds, common) {
            (fits, packed) = (common, Some(birds.clone()));
        } else {
            too_large = common;
        }
    }
    birds = packed.unwrap_or_default();
    birds.iter().for_each(|bird| table.change(bird, 1));

    // Rounding may leave a bird just below its largest scale.
    let is_full = |bird: &Bird| bird.scale > 0.999 * bird.most;
    let mut growing = true;
    while growing {
        growing = false;
        let others = birds.iter().filter(|bird| !is_full(bird));
        let least = others
            .map(|bird| bird.scale / bird.even)
            .fold(f32::INFINITY, f32::min);
        for bird in &mut birds {
            let common = bird.scale / bird.even;
            let may_grow = !is_full(bird) && common * GROWTH <= least * EXTRA;
            if may_grow && table.fit(bird, common * GROWTH) {
                growing = true;
            } else {
                table.fit(bird, common);
            }
        }
    }
    let score = table.score(&birds);
    table.center(&mut birds);
    (score, birds)
}

/// The cells of a bird at some size.
#[derive(Debug, Clone, Default)]
struct Stamp {
    size: [i32; 2],
    cells: Vec<[i32; 2]>,
    /// Cells of the outline, and some inside, that stand for all when distances are measured.
    probes: Vec<[i32; 2]>,
}

impl Stamp {
    /// Covers each cell that the bird touches.
    fn new(mask: &GrayImage, size: [f32; 2]) -> Self {
        let share = [
            size[0] / mask.width() as f32,
            size[1] / mask.height() as f32,
        ];
        let size = size.map(|side| side.ceil().max(1.0) as i32);
        let mut on = vec![false; (size[0] * size[1]) as usize];
        let touched = |k: u32, axis: usize| {
            let last = ((k + 1) as f32 * share[axis] - 1e-3) as i32;
            (k as f32 * share[axis]) as i32..=last.min(size[axis] - 1)
        };
        for (x, y, _) in mask.enumerate_pixels().filter(|(_, _, p)| p.0[0] > 0) {
            for row in touched(y, 1) {
                for column in touched(x, 0) {
                    on[(row * size[0] + column) as usize] = true;
                }
            }
        }
        let is_on = |x: i32, y: i32| {
            (0..size[0]).contains(&x) && (0..size[1]).contains(&y) && on[(y * size[0] + x) as usize]
        };
        let is_probe = |&[x, y]: &[i32; 2]| {
            let around = [[x - 1, y], [x + 1, y], [x, y - 1], [x, y + 1]];
            x % 4 == 0 && y % 4 == 0 || !around.iter().all(|&[x, y]| is_on(x, y))
        };
        let all = (0..size[1]).flat_map(|y| (0..size[0]).map(move |x| [x, y]));
        let cells: Vec<[i32; 2]> = all.filter(|&[x, y]| is_on(x, y)).collect();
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
    full: [f32; 2],
    /// The scale at which it looks as large as the others, up to a common factor.
    even: f32,
    /// The largest scale: that of the photo, or what fits on the table.
    most: f32,
    scale: f32,
    stamp: Stamp,
    /// The cell of its top left corner.
    at: [i32; 2],
}

impl<'a> Bird<'a> {
    fn new(shape: &'a Shape, even: f32, cells: [f32; 2], table: &Table) -> Self {
        let full: [f32; 2] = from_fn(|axis| shape.size[axis] as f32 * cells[axis]);
        let fits = |axis| (table.size[axis] as f32 - 4.0 * table.gap).max(1.0) / full[axis];
        Bird {
            shape,
            full,
            even,
            most: fits(0).min(fits(1)).min(1.0),
            scale: 0.0,
            stamp: Stamp::default(),
            at: [0; 2],
        }
    }

    /// Gives it a new size, with its centre where it was, if there is room.
    fn resize(&mut self, common: f32, table: &Table) {
        self.scale = (common * self.even).min(self.most);
        let old = self.stamp.size;
        self.stamp = Stamp::new(&self.shape.mask, self.full.map(|side| side * self.scale));
        let room = table.room(self);
        self.at = from_fn(|axis| {
            let at = self.at[axis] + (old[axis] - self.stamp.size[axis]) / 2;
            at.clamp(room[axis][0], room[axis][1])
        });
    }

    /// How far to the outside it looks, and how far it is from the centre, if it is at `at`. Both
    /// are 1 at the middle of an edge.
    fn outward(&self, at: [i32; 2], table: &Table) -> (f32, f32) {
        let [x, y]: [f32; 2] = from_fn(|axis| {
            (2 * at[axis] + self.stamp.size[axis]) as f32 / table.size[axis] as f32 - 1.0
        });
        (x * self.shape.facing, (x * x + y * y).sqrt())
    }
}

/// The canvas as a grid of cells.
#[derive(Clone)]
struct Table {
    size: [i32; 2],
    /// Free cells between birds. There are at least twice as many at the edges.
    gap: f32,
    /// How many birds are on each cell.
    covered: Vec<u8>,
}

/// First and last.
type Span = [i32; 2];

impl Table {
    fn new(size: [i32; 2], gap: f32) -> Self {
        let covered = vec![0; (size[0] * size[1]) as usize];
        Self { size, gap, covered }
    }

    /// Where the left and the top of a bird may be.
    fn room(&self, bird: &Bird) -> [Span; 2] {
        from_fn(|axis| {
            let last = (self.size[axis] - bird.stamp.size[axis]).max(0);
            let margin = (self.gap as i32 * 2).min(last / 2);
            match (bird.shape.cut[axis], bird.shape.cut[axis + 2]) {
                (true, _) => [0, 0],
                (_, true) => [last, last],
                _ => [margin, last - margin],
            }
        })
    }

    /// Puts a bird on the table (1) or takes it off (-1).
    fn change(&mut self, bird: &Bird, by: i8) {
        for [x, y] in &bird.stamp.cells {
            let cell = (y + bird.at[1]) * self.size[0] + x + bird.at[0];
            let count = &mut self.covered[cell as usize];
            *count = count.wrapping_add_signed(by);
        }
    }

    /// Places all birds, each as near to the centre as it can be, as if the table were empty, and
    /// says whether that was possible.
    fn pack(&self, birds: &mut [Bird], common: f32) -> bool {
        let [columns, rows] = self.size;
        // Cells on birds or too near to them.
        let mut taken = vec![false; self.covered.len()];
        let reach = self.gap.ceil() as i32;
        let near: Vec<[i32; 2]> = (-reach..=reach)
            .flat_map(|y| (-reach..=reach).map(move |x| [x, y]))
            .filter(|[x, y]| ((x * x + y * y) as f32) < self.gap * self.gap)
            .collect();
        birds.iter_mut().all(|bird| {
            bird.resize(common, self);
            let [xs, ys] = self.room(bird);
            let mut best = (f32::INFINITY, [0; 2]);
            for y in (ys[0]..=ys[1]).step_by(2) {
                for x in (xs[0]..=xs[1]).step_by(2) {
                    let (outward, distance) = bird.outward([x, y], self);
                    let cost = distance + INWARD * outward;
                    let start = y * columns + x;
                    let is_free = |[x, y]: &[i32; 2]| !taken[(start + y * columns + x) as usize];
                    if cost < best.0 && bird.stamp.probes.iter().all(is_free) {
                        best = (cost, [x, y]);
                    }
                }
            }
            bird.at = best.1;
            for [x, y] in &bird.stamp.probes {
                for [dx, dy] in &near {
                    let (x, y) = (x + dx + bird.at[0], y + dy + bird.at[1]);
                    if (0..columns).contains(&x) && (0..rows).contains(&y) {
                        taken[(y * columns + x) as usize] = true;
                    }
                }
            }
            best.0 < f32::INFINITY
        })
    }

    /// Resizes a bird and moves it a little, to where its neighbours press on it least. If they are
    /// too near there, all stays as it was.
    fn fit(&mut self, bird: &mut Bird, common: f32) -> bool {
        self.change(bird, -1);
        let mut new = bird.clone();
        new.resize(common, self);
        let fits = self.settle(&mut new) >= self.gap;
        if fits {
            *bird = new;
        }
        self.change(bird, 1);
        fits
    }

    /// Moves a bird that is not on the table, and returns its distance to the nearest neighbour.
    fn settle(&self, bird: &mut Bird) -> f32 {
        let room = self.room(bird);
        let [xs, ys]: [Span; 2] = from_fn(|axis| {
            let [first, last] = room[axis];
            [
                (bird.at[axis] - STEP).max(first),
                (bird.at[axis] + STEP).min(last),
            ]
        });
        let reach = (self.gap * 3.0) as i32;
        let window = |span: Span, size: i32| [span[0] - reach, span[1] + size + reach];
        let [across, down] = [
            window(xs, bird.stamp.size[0]),
            window(ys, bird.stamp.size[1]),
        ];
        let distances = self.distances(across, down, bird.shape.cut);
        let push = |&distance: &f32| {
            let near = self.gap / (distance + self.gap / 2.0);
            near * near + if distance < 1.0 { 20.0 } else { 0.0 }
        };
        let push: Vec<f32> = distances.iter().map(push).collect();
        let columns = across[1] - across[0];
        let index = |x: i32, y: i32| (y - down[0]) * columns + x - across[0];
        let probes = bird.stamp.probes.iter().map(|[x, y]| y * columns + x);
        let probes: Vec<i32> = probes.collect();
        let mut best = (f32::INFINITY, bird.at);
        for y in ys[0]..=ys[1] {
            for x in xs[0]..=xs[1] {
                let start = index(x, y);
                let sum: f32 = probes.iter().map(|k| push[(start + k) as usize]).sum();
                let outward = bird.outward([x, y], self).0;
                let cost = sum / probes.len() as f32 + INWARD / 2.0 * outward;
                if cost < best.0 {
                    best = (cost, [x, y]);
                }
            }
        }
        bird.at = best.1;
        let start = index(bird.at[0], bird.at[1]);
        let distances = probes.iter().map(|k| distances[(start + k) as usize]);
        distances.fold(f32::INFINITY, f32::min)
    }

    /// The distance from each cell in a part of the table, row by row, to the nearest bird, or to
    /// the margin on the sides where this bird is not `cut`. It is measured in whole steps along
    /// rows, columns and diagonals, which is at most 8 % off.
    fn distances(&self, xs: Span, ys: Span, cut: [bool; 4]) -> Vec<f32> {
        const DIAGONAL: f32 = std::f32::consts::SQRT_2;
        let margin = self.gap as i32;
        let is_free = |at: i32, axis: usize| {
            (cut[axis] || at >= margin) && (cut[axis + 2] || at < self.size[axis] - margin)
        };
        let columns = (xs[1] - xs[0]) as usize;
        let mut values = vec![1e3_f32; columns * (ys[1] - ys[0]) as usize];
        for (y, row) in (ys[0]..).zip(values.chunks_mut(columns)) {
            let in_table = (0..self.size[1]).contains(&y);
            for (x, value) in (xs[0]..).zip(row) {
                let covered = in_table
                    && (0..self.size[0]).contains(&x)
                    && self.covered[(y * self.size[0] + x) as usize] > 0;
                if covered || !is_free(x, 0) || !is_free(y, 1) {
                    *value = 0.0;
                }
            }
        }
        // From the top left, and then the same from the bottom right.
        for _ in 0..2 {
            for start in (0..values.len()).step_by(columns) {
                let (above, row) = values.split_at_mut(start);
                let above = &above[start.saturating_sub(columns)..];
                for (value, near) in row[1..columns].iter_mut().zip(above.windows(3)) {
                    let across = near[0].min(near[2]) + DIAGONAL;
                    *value = value.min(near[1] + 1.0).min(across);
                }
                let mut last = f32::INFINITY;
                for value in &mut row[..columns] {
                    *value = value.min(last + 1.0);
                    last = *value;
                }
            }
            values.reverse();
        }
        values
    }

    /// Higher for a fuller table without large holes, and for birds that look inwards.
    fn score(&self, birds: &[Bird]) -> f32 {
        let covered = self.covered.iter().filter(|&&count| count > 0).count();
        let [columns, rows] = self.size;
        let distances = self.distances([0, columns], [0, rows], [false; 4]);
        let hole = distances.into_iter().fold(0.0, f32::max) / self.gap;
        let outward: f32 = birds.iter().map(|bird| bird.outward(bird.at, self).0).sum();
        covered as f32 / self.covered.len() as f32
            - 0.01 * hole
            - 0.05 * outward / birds.len() as f32
    }

    /// Moves all birds together to the middle, except towards edges where some must stay.
    fn center(&self, birds: &mut [Bird]) {
        for axis in 0..2 {
            let is_cut = |bird: &Bird| bird.shape.cut[axis] || bird.shape.cut[axis + 2];
            if !birds.iter().any(is_cut) {
                let first = birds.iter().map(|bird| bird.at[axis]).min();
                let last = birds
                    .iter()
                    .map(|bird| bird.at[axis] + bird.stamp.size[axis])
                    .max();
                let by = (self.size[axis] - last.unwrap_or(0) - first.unwrap_or(0)) / 2;
                birds.iter_mut().for_each(|bird| bird.at[axis] += by);
            }
        }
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
    use image::Rgba;

    const CANVAS: [u32; 2] = [900, 600];

    /// A leaning bird with a round body and a thin tail to the left.
    fn bird(length: u32, facing: f32) -> Shape {
        let size = length as f32;
        let cutout = RgbaImage::from_fn(length, length * 2 / 3, |x, y| {
            let (x, y) = (x as f32 / size, y as f32 / size);
            let body = (x - 0.7).hypot((y - 0.3) * 1.2) < 0.3;
            let tail = x < 0.7 && (y - (0.6 - x * 0.4)).abs() < 0.04;
            Rgba([0, 0, 0, if body || tail { 255 } else { 0 }])
        });
        Shape::new(&cutout, [false; 4], facing)
    }

    /// Checks what holds for every collage and returns the places.
    fn places(shapes: &[Shape], canvas: [u32; 2]) -> Vec<PixelRect> {
        let collage = arrange(shapes, canvas, 0);
        assert_eq!(collage, arrange(shapes, canvas, 0));
        let mut covered = GrayImage::new(collage.size[0], collage.size[1]);
        let mut places = Vec::new();
        for (shape, place) in shapes.iter().zip(&collage.places) {
            let place = place.unwrap();
            assert!(place.width <= shape.size[0], "enlarged");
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
                shape.area * (place.width as f32 / shape.size[0] as f32).powi(2)
            };
            let covered: f32 = places.iter().zip(&shapes).map(area).sum();
            let share = covered / (CANVAS[0] * CANVAS[1]) as f32;
            assert!(share > least, "{count} birds cover {share}");
            for place in places {
                assert!(place.x > 5 && place.x + place.width < CANVAS[0] - 5);
                assert!(place.y > 5 && place.y + place.height < CANVAS[1] - 5);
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
        let [width, height] = arrange(&shapes, CANVAS, 0).size;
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
        assert_eq!(placed[1].y + placed[1].height, CANVAS[1]);
        assert_eq!(placed[2].x, 0);
        assert_eq!(placed[3].x + placed[3].width, CANVAS[0]);
        assert_eq!((placed[4].x, placed[4].y), (0, 0));
        // One bird to a corner, and none that is cut on opposite sides.
        shapes[5].cut = [true, true, false, false];
        shapes[6].cut = [true, false, true, false];
        let places = arrange(&shapes, CANVAS, 0).places;
        let left_out = places.iter().filter(|place| **place == Err(LeftOut::Cut));
        assert_eq!(left_out.count(), 2);
        assert_eq!(places[6], Err(LeftOut::Cut));
        // Nor does it matter if no bird is left.
        let places = arrange(&shapes[6..7], CANVAS, 0).places;
        assert_eq!(places, [Err(LeftOut::Cut)]);
    }

    #[test]
    fn birds_fit_on_a_narrow_canvas() {
        for count in [1, 3] {
            for place in places(&vec![bird(800, 0.0); count], [6000, 100]) {
                assert!(place.height > 50, "{place:?}");
            }
        }
    }

    #[test]
    fn haze_and_specks_go() {
        // A large and a small piece, a speck, thick haze round it, and thin haze.
        let mut alpha = GrayImage::from_fn(600, 400, |x, y| {
            let in_box = |left, top, side| {
                (left..left + side).contains(&x) && (top..top + side).contains(&y)
            };
            Luma([match () {
                () if in_box(100, 100, 200) => 250,
                () if in_box(450, 100, 100) => 250,
                () if in_box(580, 380, 15) => 250,
                () if in_box(450, 250, 150) => 140,
                () if x < 100 => 70,
                () => 0,
            }])
        });
        tidy(&mut alpha);
        let at = |x, y| alpha.get_pixel(x, y).0[0];
        assert_eq!((at(150, 150), at(500, 150)), (255, 255));
        assert_eq!((at(50, 150), at(585, 385), at(500, 320)), (0, 0, 0));
    }

    #[test]
    fn straight_lines_are_cuts() {
        let half = RgbaImage::from_fn(200, 100, |x, y| {
            let distance = (x as f32 - 100.0).hypot(y as f32 - 100.0);
            Rgba([0, 0, 0, if distance < 100.0 { 255 } else { 0 }])
        });
        let shape = Shape::new(&half, [false; 4], 0.0);
        assert_eq!(shape.cut, [false, false, false, true]);
        assert!(!shape.is_box());
        let full = RgbaImage::from_pixel(9, 9, Rgba([255; 4]));
        assert!(Shape::new(&full, [false; 4], 0.0).is_box());
        // The end of a tail is a cut only where the photo ends.
        assert_eq!(bird(200, 0.0).cut, [false; 4]);
    }
}
