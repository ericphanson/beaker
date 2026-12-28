//! A bird made of birds. They lie like feathers: along the lines in the plumage, and from the tail to the
//! head. Each has the color of its place, and those on the face are smaller. Only the eye is from the photo.

use std::collections::BTreeMap;

use image::imageops::fast_blur;
use image::{ImageBuffer, Luma, RgbaImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::{best, canvas, sprawl};
use crate::bird::{resized, Bird};
use crate::distance::distances;
use crate::draw::Finish;
use crate::geometry::{wrap, Dice, Point};
use crate::ground::lab;

/// The longer side of the picture of the large bird from which colors and directions are read.
const SIDE: f32 = 330.0;
/// The longer side of the pictures from which the small birds are measured.
const SMALL: f32 = 160.0;
/// The part of the canvas that the whole bird takes.
const ROOM: f32 = 0.89;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mosaic {
    /// Position of the large bird.
    pub bird: usize,
    /// The usual size of the small birds, in percent of that of the large one, from 2 to 25.
    pub size: f32,
    /// How much smaller the birds on the face are, from 0 for the same size to 1.
    pub face: f32,
    /// From 0, where all small birds have their own colors, to 1, where they have those of the large bird.
    pub tint: f32,
    /// From 0, where all small birds are upright, to 1, where they lie like feathers.
    pub follow: f32,
    /// From 0 for the whole bird to 1 for a portrait.
    pub close: f32,
    /// Changes where the small birds are.
    pub seed: u64,
}

impl Mosaic {
    /// A portrait of the best bird that has a head and does not spread its wings, because nobody would recognize a
    /// part of a wing.
    pub fn of(birds: &[Bird]) -> Self {
        /// See `sprawl`.
        const COMPACT: f32 = 2.0;
        let all = best(birds, birds.len());
        let is_portrait = |bird: &&usize| {
            let bird = &birds[**bird];
            bird.head.is_some() && sprawl(bird) < COMPACT
        };
        let portrait = all.iter().find(is_portrait);
        let bird = portrait.or(all.first()).copied().unwrap_or(0);
        let has_head = portrait.is_some();
        Self {
            bird,
            size: 5.5,
            face: 0.72,
            tint: 0.72,
            follow: 1.0,
            close: f32::from(has_head),
            seed: 0,
        }
    }

    /// The [size](Self::size) at which a portrait has about this many small birds.
    pub fn size_for(count: usize) -> f32 {
        /// At the usual size.
        const USUAL: f32 = 660.0;
        5.5 * (USUAL / count.max(1) as f32).sqrt()
    }

    /// Draws the large bird with all birds as small ones.
    pub fn picture(
        &self,
        birds: &[Bird],
        size @ [width, height]: [u32; 2],
        finish: &Finish,
    ) -> RgbaImage {
        let Some(bird) = birds.get(self.bird) else {
            return canvas(size, finish);
        };
        let mut picture = canvas(size, finish);
        if width == 0 || height == 0 {
            return picture;
        }
        let small = Vec::from_par_iter(birds.par_iter().map(Small::new));
        let plumage = Plumage::new(bird);
        let feathers = self.feathers(&plumage, &small);

        // How the plumage is placed on the canvas.
        let close = self.close.clamp(0.0, 1.0);
        let canvas_size = Point::new(width as f32, height as f32);
        let whole = Point::new(plumage.width as f32, plumage.height as f32);
        let fitting = (canvas_size.x / whole.x).min(canvas_size.y / whole.y);
        let scale = fitting * ROOM * (1.0 + 1.1 * close);
        let centered = (canvas_size - whole * scale) / 2.0;
        // A portrait leaves some space in front of the bird.
        let bill = bird
            .about
            .bill
            .map(|bill| bird.to_units(bill.area.center()));
        let looks = bill
            .zip(bird.head)
            .map_or(0.0, |(bill, (head, _))| (bill.x - head.x).signum());
        let on_head = Point::new(canvas_size.x * (0.5 + 0.06 * looks), canvas_size.y * 0.3);
        let on_head = on_head - plumage.head * scale;
        let corner = centered + (on_head - centered) * (1.4 * close).min(1.0);

        self.draw_under(&mut picture, bird, corner, whole * scale);
        // Small birds in a few sizes, so that each picture is used many times.
        let sprite_of = |feather: &Feather| {
            let size = feather.radius * scale * FILL * feather.shrunk;
            let step = libm::powf(2.0, (libm::log2f(size.max(1.0)) * 3.0).round() / 3.0);
            ((feather.bird, step.round().max(4.0) as u32), size)
        };
        let needed = BTreeMap::from_iter(feathers.iter().map(|feather| (sprite_of(feather).0, ())));
        let sprites = needed.into_par_iter().map(|((bird, size), ())| {
            let sprite = Sprite::new(&birds[bird], &small[bird], size as f32);
            ((bird, size), sprite)
        });
        let sprites = BTreeMap::from_iter(Vec::from_par_iter(sprites));
        let laid = Vec::from_iter(feathers.iter().map(|feather| {
            let (key, size) = sprite_of(feather);
            Laid {
                feather,
                sprite: &sprites[&key],
                at: corner + feather.at * scale,
                zoom: key.1 as f32 / size,
                reach: small[feather.bird].reach * size + 1.0,
            }
        }));
        /// Rows that are drawn at the same time. Each part draws all birds that reach into it in the same order.
        const ROWS: usize = 32;
        let bytes: &mut [u8] = &mut picture;
        let row_length = 4 * width as usize;
        let parts = bytes.par_chunks_mut(ROWS * row_length).enumerate();
        parts.for_each(|(part, rows)| {
            for laid in &laid {
                laid.draw(
                    rows,
                    row_length,
                    (part * ROWS) as i32,
                    self.tint.clamp(0.0, 1.0),
                );
            }
        });
        draw_eyes(&mut picture, bird, corner, scale * plumage.width as f32);
        picture
    }

    /// The large bird, dark, under the small ones, so that no background shines through.
    fn draw_under(&self, picture: &mut RgbaImage, bird: &Bird, corner: Point, size: Point) {
        /// A little smaller, so that it does not show at the edges.
        const SMALLER: f32 = 0.97;
        let [width, height] = [size.x, size.y].map(|side| ((side * SMALLER) as u32).max(1));
        let under = resized(&bird.pixels, width, height);
        let corner = corner + size * ((1.0 - SMALLER) / 2.0);
        let [left, top] = [corner.x, corner.y].map(|at| at.round() as i64);
        for (x, y, pixel) in picture.enumerate_pixels_mut() {
            let (x, y) = (i64::from(x) - left, i64::from(y) - top);
            if x < 0 || y < 0 || x >= i64::from(width) || y >= i64::from(height) {
                continue;
            }
            let [r, g, b, alpha] = under.get_pixel(x as u32, y as u32).0;
            let opacity = (f32::from(alpha) - 150.0).max(0.0) / 105.0;
            blend(
                &mut pixel.0,
                [r, g, b].map(|value| f32::from(value) * 0.5),
                opacity,
            );
        }
    }

    /// The small birds, those that lie below others first.
    fn feathers(&self, plumage: &Plumage, small: &[Small]) -> Vec<Feather> {
        const PASSES: usize = 14;
        /// The distance to the nearest neighbor, in sizes.
        const APART: f32 = 0.55;
        let face = self.face.clamp(0.0, 1.0);
        let (width, height) = (plumage.width as f32, plumage.height as f32);
        let base = self.size.clamp(2.0, 25.0) / 100.0 * (width * height).sqrt();
        let size =
            |place: usize| base * (1.0 - face + face * (0.1 + 0.9 * plumage.from_face[place]));
        let least = base * (1.0 - face + face * 0.1) * APART;
        let mut grid = Grid::new((least / 1.42).max(0.5), [width, height]);
        let inside = (0..plumage.is_in.len()).filter(|k| plumage.is_in[*k]);
        let inside = Vec::from_iter(inside);
        let mut dice = Dice::new(self.seed);
        let mut feathers: Vec<Feather> = Vec::new();
        // Places are chosen at random and kept if they are far enough from all others.
        for pass in 0..PASSES {
            for _ in 0..inside.len() {
                let place = inside[dice.below(inside.len())];
                let corner = [place % plumage.width, place / plumage.width].map(|at| at as f32);
                let at = Point::new(corner[0] + dice.roll(), corner[1] + dice.roll());
                let radius = size(place) * APART * (1.0 - 0.012 * pass as f32);
                let is_free = |other: usize| {
                    let other: &Feather = &feathers[other];
                    (other.at - at).length() >= radius.min(other.radius)
                };
                if grid.near(at, radius).all(is_free) {
                    grid.add(at, feathers.len());
                    feathers.push(Feather {
                        at,
                        radius,
                        place,
                        bird: 0,
                        color: [0.0; 3],
                        shrunk: 1.0,
                        turn: 0.0,
                        is_mirrored: false,
                        height: 0.0,
                        own: 0.0,
                    });
                }
            }
        }

        for k in 0..feathers.len() {
            let Feather {
                at, radius, place, ..
            } = feathers[k];
            // Neighbors should be different birds.
            let mut same = vec![0.0_f32; small.len()];
            for other in grid.near(at, 2.2 * radius).filter(|other| *other < k) {
                if (feathers[other].at - at).length() < 2.2 * radius {
                    same[feathers[other].bird] += 1.0;
                }
            }
            let color = plumage.color(at, radius, place);
            let [lightness, a, b] = lab(color.map(|value| value.round() as u8));
            let edge = plumage.edge[place];
            let mut cost = |(bird, small): (usize, &Small)| {
                let apart = [
                    (small.lab[0] - lightness) * 0.6,
                    small.lab[1] - a,
                    small.lab[2] - b,
                ];
                let apart = apart.iter().map(|apart| apart * apart).sum::<f32>().sqrt();
                // Spread wings would spoil the outline of the large bird.
                let out = (small.reach * 1.2 - edge / radius).clamp(0.0, 1.5);
                let spiky = 12.0 * out * (small.reach - 0.95).max(0.0);
                (
                    apart + 24.0 * dice.roll() + spiky + 13.0 * same[bird].min(3.0),
                    bird,
                )
            };
            let costs = small.iter().enumerate().map(&mut cost);
            let bird = costs.reduce(|a, b| if b.0 < a.0 { b } else { a });
            let bird = bird.map_or(0, |(_, bird)| bird);
            let Small { reach, angle, .. } = small[bird];
            let along = plumage.along[place];
            let turns = [wrap(along - angle), wrap(along - (180.0 - angle))];
            let is_mirrored = turns[1].abs() < turns[0].abs();
            let turn = turns[usize::from(is_mirrored)] * self.follow.clamp(0.0, 1.0);
            let feather = &mut feathers[k];
            feather.bird = bird;
            feather.color = color;
            feather.shrunk = ((edge + 0.45 * radius) / (reach * radius * 1.15)).clamp(0.62, 1.0);
            feather.is_mirrored = is_mirrored;
            feather.turn = turn + 14.3 * (dice.roll() - 0.5);
            let near_face = 1.0 - plumage.from_face[place];
            feather.height = at.dot(Point::toward(plumage.angle));
            feather.height += dice.roll() * radius + 0.3 * height * near_face;
            feather.own = 1.0 - 0.8 * near_face;
        }
        feathers.sort_by(|a, b| a.height.total_cmp(&b.height));
        feathers
    }
}

/// How large the small birds are drawn, as a multiple of their distance.
const FILL: f32 = 1.5;

/// A small bird and its place in the plumage.
struct Feather {
    at: Point,
    /// The least distance to others.
    radius: f32,
    /// The pixel of the plumage.
    place: usize,
    bird: usize,
    color: [f32; 3],
    /// Less than 1 at the edge, so that the outline stays.
    shrunk: f32,
    turn: f32,
    is_mirrored: bool,
    /// Those with less lie below the others.
    height: f32,
    /// How much of its own colors it may keep. It is less on the face.
    own: f32,
}

/// Finds points that are near others.
struct Grid {
    cell: f32,
    columns: usize,
    rows: usize,
    cells: Vec<Vec<usize>>,
}

impl Grid {
    fn new(cell: f32, [width, height]: [f32; 2]) -> Self {
        let [columns, rows] = [width, height].map(|side| (side / cell) as usize + 1);
        Self {
            cell,
            columns,
            rows,
            cells: vec![Vec::new(); columns * rows],
        }
    }

    fn cell(&self, at: Point) -> [usize; 2] {
        let to = |at: f32, count: usize| ((at / self.cell).max(0.0) as usize).min(count - 1);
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

/// What a small bird looks like at a glance. Lengths are in roots of its area.
struct Small {
    /// The root of its area, in pixels of its picture.
    root: f32,
    reach: f32,
    lab: [f32; 3],
    lightness: f32,
    /// The direction from the tail to the head.
    angle: f32,
}

impl Small {
    fn new(bird: &Bird) -> Self {
        let (width, height) = bird.pixels.dimensions();
        let scale = (SMALL / width.max(height) as f32).min(1.0);
        let [small_width, small_height] =
            [width, height].map(|side| ((side as f32 * scale).round() as u32).max(1));
        let pixels = resized(&bird.pixels, small_width, small_height);
        let visible = pixels.pixels().filter(|pixel| pixel.0[3] > 128);
        let count = visible.clone().count().max(1) as f32;
        let mean = |k: usize| visible.clone().map(|p| f32::from(p.0[k])).sum::<f32>() / count;
        let mean = [mean(0), mean(1), mean(2)];
        let root = count.sqrt() / scale;
        let far = bird.outline.extremes.iter().map(|point| point.length());
        Self {
            root,
            reach: far.fold(0.0, f32::max) * bird.unit / root,
            lab: lab(mean.map(|value| value.round() as u8)),
            lightness: brightness(mean),
            angle: direction(bird),
        }
    }
}

/// The direction from the tail to the head. If it is not known, it is where the bird looks.
fn direction(bird: &Bird) -> f32 {
    let looks_left = bird.gaze.is_some_and(|gaze| gaze.abs() > 90.0);
    bird.about
        .body_angle
        .unwrap_or(if looks_left { 180.0 } else { 0.0 })
}

fn brightness([r, g, b]: [f32; 3]) -> f32 {
    0.3 * r + 0.59 * g + 0.11 * b
}

/// What is read from the large bird, at each pixel of a small picture of it.
struct Plumage {
    width: usize,
    height: usize,
    colors: Vec<[f32; 3]>,
    /// The same without details.
    mild: Vec<[f32; 3]>,
    is_in: Vec<bool>,
    /// The distance to the outline.
    edge: Vec<f32>,
    /// The direction of the feathers.
    along: Vec<f32>,
    /// From 0 at the eye and the bill to 1 far from the head.
    from_face: Vec<f32>,
    /// The direction of the body.
    angle: f32,
    /// The center of the head.
    head: Point,
}

impl Plumage {
    fn new(bird: &Bird) -> Self {
        let scale = SIDE / bird.pixels.width().max(bird.pixels.height()) as f32;
        let [width, height] = [bird.pixels.width(), bird.pixels.height()]
            .map(|side| ((side as f32 * scale).round() as u32).max(3));
        let pixels = resized(&bird.pixels, width, height);
        let is_in = Vec::from_iter(pixels.pixels().map(|pixel| pixel.0[3] > 128));
        let color = |k: usize, c: usize| f32::from(pixels.as_raw()[4 * k + c]);
        let colors = Vec::from_iter((0..is_in.len()).map(|k| [0, 1, 2].map(|c| color(k, c))));
        let [width, height] = [width, height].map(|side| side as usize);

        // The feathers run along the lines in the picture. The brightness changes most across them.
        let bright = Vec::from_iter(colors.iter().map(|color| brightness(*color) / 255.0));
        let slope = |k: usize| {
            let (x, y) = (k % width, k / width);
            let is_inner = x > 0 && y > 0 && x + 1 < width && y + 1 < height;
            if !is_inner
                || ![k, k - 1, k + 1, k - width, k + width]
                    .iter()
                    .all(|k| is_in[*k])
            {
                return [0.0; 2];
            }
            [
                bright[k + 1] - bright[k - 1],
                bright[k + width] - bright[k - width],
            ]
        };
        let slopes = Vec::from_iter((0..is_in.len()).map(slope));
        let blurred = |values: Vec<f32>, sigma: f32| blurred(values, [width, height], sigma);
        let product = |a: usize, b: usize| {
            let products = slopes.iter().map(|slope| slope[a] * slope[b]);
            blurred(products.collect(), 6.5)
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
            blurred(lines.iter().map(|line| line.x).collect(), 8.5),
            blurred(lines.iter().map(|line| line.y).collect(), 8.5),
        ];
        let along = x
            .iter()
            .zip(&y)
            .map(|(x, y)| Point::new(*x, *y).angle())
            .collect();

        let weight = blurred(is_in.iter().map(|is_in| f32::from(*is_in)).collect(), 7.5);
        let mild = [0, 1, 2].map(|c| {
            let values = colors.iter().zip(&is_in);
            let values = values.map(|(color, is_in)| if *is_in { color[c] / 255.0 } else { 0.0 });
            blurred(values.collect(), 7.5)
        });
        let mean = |k: usize| [0, 1, 2].map(|c| 255.0 * mild[c][k] / weight[k].max(1e-3));

        let on_picture = |point: Point| point * scale;
        let about = &bird.about;
        let head = about
            .head
            .map(|head| (on_picture(head.area.center()), head.area.side() * scale));
        let center = |part: crate::bird::Part| on_picture(part.area.center());
        let bill = about.bill.map(center);
        let from_face = |k: usize| {
            let Some((head, size)) = head else {
                return 1.0;
            };
            let at = Point::new((k % width) as f32, (k / width) as f32);
            let far = |part: Point| (at - part).length() / size.max(1.0);
            let eyes = about.eyes.iter().map(|eye| far(center(*eye)) / 1.3);
            let bill = bill.map(|bill| far(bill) / 1.5 + 0.12);
            eyes.chain(bill)
                .fold(1.0, f32::min)
                .min(far(head) / 1.7 + 0.25)
        };
        Self {
            mild: (0..is_in.len()).map(mean).collect(),
            edge: distances(is_in.iter().map(|is_in| !is_in), width),
            along,
            from_face: (0..is_in.len()).map(from_face).collect(),
            angle,
            head: head.map_or(
                Point::new(width as f32, height as f32) / 2.0,
                |(head, _)| head,
            ),
            width,
            height,
            colors,
            is_in,
        }
    }

    /// The color for a small bird, a little stronger than it is, so that eyes and markings survive.
    fn color(&self, at: Point, radius: f32, place: usize) -> [f32; 3] {
        const STRONGER: f32 = 0.45;
        let reach = (radius * 0.55).round().max(1.0) as usize;
        let (column, row) = (at.x as usize, at.y as usize);
        let rows = row.saturating_sub(reach)..=(row + reach).min(self.height - 1);
        let (mut sum, mut count) = ([0.0; 3], 0.0);
        for y in rows {
            for x in column.saturating_sub(reach)..=(column + reach).min(self.width - 1) {
                let k = y * self.width + x;
                if self.is_in[k] {
                    (0..3).for_each(|c| sum[c] += self.colors[k][c]);
                    count += 1.0;
                }
            }
        }
        [0, 1, 2].map(|c| {
            let mean = sum[c] / f32::max(count, 1.0);
            (mean + STRONGER * (mean - self.mild[place][c])).clamp(4.0, 255.0)
        })
    }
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

/// A small bird in one size.
struct Sprite {
    pixels: RgbaImage,
    /// Around 1: how bright each pixel is compared to the whole bird. The rim is darker, so that birds stand out
    /// from those below them.
    shade: Vec<f32>,
    middle: Point,
}

impl Sprite {
    /// `size` is the root of the area, in pixels.
    fn new(bird: &Bird, small: &Small, size: f32) -> Self {
        let scale = size / small.root;
        let [width, height] = [bird.pixels.width(), bird.pixels.height()]
            .map(|side| ((side as f32 * scale).round() as u32).max(3));
        let pixels = resized(&bird.pixels, width, height);
        let rim = (size * 0.035).max(1.0).round() as i64;
        let opacity = |x: i64, y: i64| {
            let is_in = x >= 0 && y >= 0 && x < width.into() && y < height.into();
            if is_in {
                pixels.get_pixel(x as u32, y as u32).0[3]
            } else {
                0
            }
        };
        let shade = pixels.enumerate_pixels().map(|(x, y, pixel)| {
            let [r, g, b, _] = pixel.0.map(f32::from);
            let bright = brightness([r, g, b]) / small.lightness.max(20.0);
            let (x, y) = (i64::from(x), i64::from(y));
            let around = [(x - rim, y), (x + rim, y), (x, y - rim), (x, y + rim)];
            let edge = around
                .map(|(x, y)| opacity(x, y))
                .into_iter()
                .min()
                .unwrap_or(0);
            let edge = 0.6 + 0.4 * f32::from(edge) / 255.0;
            1.12 * libm::powf(bright.clamp(0.25, 2.0), 0.75) * edge
        });
        let shade = shade.collect();
        Self {
            shade,
            pixels,
            middle: bird.middle * scale,
        }
    }
}

/// A small bird on the canvas.
struct Laid<'a> {
    feather: &'a Feather,
    sprite: &'a Sprite,
    at: Point,
    /// Pixels of the sprite per pixel of the canvas.
    zoom: f32,
    reach: f32,
}

impl Laid<'_> {
    /// Draws the part that is on some rows, the first of which is `top`.
    fn draw(&self, rows: &mut [u8], row_length: usize, top: i32, tint: f32) {
        let Self {
            feather,
            sprite,
            at,
            zoom,
            reach,
        } = self;
        let count = (rows.len() / row_length) as i32;
        let first = ((at.y - reach).floor() as i32).max(top);
        let last = ((at.y + reach).ceil() as i32).min(top + count - 1);
        let left = ((at.x - reach).floor() as i32).max(0);
        let right = ((at.x + reach).ceil() as i32).min(row_length as i32 / 4 - 1);
        let along = Point::toward(-feather.turn) * *zoom;
        let (width, height) = sprite.pixels.dimensions();
        // How much of its own colors the bird keeps.
        let own = (1.0 - tint) * feather.own;
        for y in first..=last {
            for x in left..=right {
                let from = Point::new(x as f32 + 0.5, y as f32 + 0.5) - *at;
                let across = along.x * from.x - along.y * from.y;
                let u = if feather.is_mirrored { -across } else { across };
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
                let (mut sum, mut shade) = ([0.0; 4], 0.0);
                for ((dx, dy), weight) in weights {
                    let place = (row + dy) * width as usize + column + dx;
                    let pixel = &sprite.pixels.as_raw()[4 * place..][..4];
                    let alpha = f32::from(pixel[3]) / 255.0 * weight;
                    (0..3).for_each(|c| sum[c] += alpha * f32::from(pixel[c]));
                    sum[3] += alpha;
                    shade += weight * sprite.shade[place];
                }
                let opacity = sum[3];
                if opacity < 0.02 {
                    continue;
                }
                let color = |c: usize| {
                    let mine = sum[c] / opacity * own * (shade + 0.25).min(1.0);
                    mine + feather.color[c] * shade * (1.0 - own)
                };
                let pixel = &mut rows[(y - top) as usize * row_length + 4 * x as usize..][..4];
                blend(pixel, [color(0), color(1), color(2)], opacity);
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

/// The eyes stay what they are in the photo. Without that, nobody looks back.
fn draw_eyes(picture: &mut RgbaImage, bird: &Bird, corner: Point, width: f32) {
    /// The radius of the disc, as a fraction of the size of the head.
    const RADIUS: f32 = 0.125;
    let Some(head) = bird.about.head else {
        return;
    };
    let scale = width / bird.pixels.width() as f32;
    let radius = RADIUS * head.area.side() * scale;
    let [columns, rows] = [bird.pixels.width(), bird.pixels.height()]
        .map(|side| ((side as f32 * scale).round() as u32).max(1));
    if bird.about.eyes.is_empty() || columns.max(rows) > 40_000 {
        return;
    }
    let photo = resized(&bird.pixels, columns, rows);
    for eye in &bird.about.eyes {
        let center = eye.area.center() * scale;
        let to_photo = |x: u32, y: u32| Point::new(x as f32, y as f32) - corner;
        let on_canvas = center + corner;
        let range = |at: f32, side: u32| {
            let to = |at: f32| (at.max(0.0) as u32).min(side);
            to(at - radius)..to(at + radius + 2.0)
        };
        for y in range(on_canvas.y, picture.height()) {
            for x in range(on_canvas.x, picture.width()) {
                let at = to_photo(x, y);
                let Some(pixel) =
                    photo.get_pixel_checked(at.x.max(0.0) as u32, at.y.max(0.0) as u32)
                else {
                    continue;
                };
                let far = (at + Point::new(0.5, 0.5) - center).length();
                let edge = ((radius - far) / (0.28 * radius)).clamp(0.0, 1.0);
                let opacity = edge * f32::from(pixel.0[3]) / 255.0;
                let [r, g, b, _] = pixel.0.map(f32::from);
                blend(&mut picture.get_pixel_mut(x, y).0, [r, g, b], opacity);
            }
        }
    }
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
            ..Mosaic::of(&birds)
        };
        let finish = Finish {
            ground: Some([255, 0, 255]),
            ..Finish::PLAIN
        };
        let picture = mosaic.picture(&birds, [300, 300], &finish);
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
        assert_eq!(picture, mosaic.picture(&birds, [300, 300], &finish));
    }

    #[test]
    fn a_portrait_works_with_any_bird() {
        let birds = [made_up::disc(20.0)];
        let mosaic = Mosaic {
            close: 1.0,
            ..Mosaic::of(&birds)
        };
        for size in [[0, 0], [1, 1], [90, 40]] {
            mosaic.picture(&birds, size, &Finish::PLAIN);
        }
        mosaic.picture(&[], [20, 20], &Finish::PLAIN);
    }
}
