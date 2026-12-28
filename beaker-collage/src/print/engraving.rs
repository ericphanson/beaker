//! Lines of one ink that go around the body like the hoops of a barrel, thick where the picture is dark.
//! In the shadows, a second set of lines crosses them.

use std::f32::consts::TAU;

use image::RgbaImage;
use rayon::prelude::*;

use super::color::Palette;
use super::field::{blurred, field, Field, Levels};
use super::press::Table;
use super::{covered, overprinted, Print, Printed, Scene, CREAM};
use crate::geometry::Point;

/// The distance between lines, as a fraction of the breadth.
const PITCH: f32 = 0.0048;
/// How far the lines bulge over the thickest part of a body, as a fraction of its length.
const BULGE: f32 = 0.11;
/// The fraction of the pitch that a line covers, at least and at most.
const COVER: [f32; 2] = [0.04, 0.82];
/// The second set of lines starts where the first would cover this much.
const SHADOW: f32 = 0.62;
/// Directions of the two sets of lines, relative to those that go straight around the body.
const SETS: [f32; 2] = [8.0, 62.0];
/// Birds with more than this fraction of nearly white outline get a sky of thin level lines.
const PALE: f32 = 0.3;
const SKY: f32 = 0.3;
/// The direction from the tail to the head of birds that sit upright, for pictures with several.
const UPRIGHT: f32 = -90.0;
const STRENGTH: f32 = 0.7;

pub(super) fn print(scene: &Scene, print: &Print) -> Printed {
    let paper = print.paper.unwrap_or(CREAM);
    let pixels = scene.prepared([0; 3], 0.8);
    let palette = Palette::of(&pixels);
    let mut inks = print.inks(&palette, paper, 1);
    // From several, take the darkest.
    inks.truncate(1);
    let table = Table::of_inks(&inks, paper, &palette, STRENGTH);
    let levels = Levels::new(&pixels);
    let size = [pixels.width(), pixels.height()];
    let pitch = PITCH * scene.fineness() * print.coarseness;
    let plate = Plate {
        pitch,
        height: height(&pixels, scene.length),
        bulge: BULGE * scene.length,
        pupils: pupils(scene, &levels, &table, 0.7 * pitch),
        darkness: |at: Point, side: f32| {
            let sample = levels.sample(at, side);
            (table.amounts(sample)[0] * sample[3], sample[3])
        },
    };
    let axis = scene.axis.unwrap_or(UPRIGHT);
    let mut spots = plate.hoops(axis + SETS[0], false);
    spots.extend(plate.hoops(axis + SETS[1], true));
    spots.extend(plate.pupils.iter().flat_map(Pupil::spots));
    if scene.pale_rim() > PALE {
        spots.extend(sky(&pixels, pitch));
    }
    let plate = (covered(&spots, size, true), inks[0]);
    Printed {
        picture: overprinted(&[plate], paper, size, 0.3, print.seed),
        technique: print.technique,
        paper,
        inks,
        lines: Vec::new(),
    }
}

/// How far each part of the birds stands out, from 0 at the edge to 1: the outlines, blown up like a
/// balloon.
fn height(pixels: &RgbaImage, length: f32) -> Field {
    const SCALES: [f32; 4] = [0.012, 0.024, 0.048, 0.09];
    let mask = field(pixels, |[.., alpha]| f32::from(alpha > 128));
    let layers = SCALES
        .par_iter()
        .map(|scale| (*scale, blurred(&mask, scale * length)));
    let layers = Vec::from_par_iter(layers);
    let mut height = field(pixels, |_| 0.0);
    let values: &mut [f32] = &mut height;
    values.par_iter_mut().enumerate().for_each(|(k, height)| {
        if mask.as_raw()[k] > 0.0 {
            let layers = layers.iter();
            *height = layers
                .map(|(scale, blurred)| scale * (2.0 * blurred.as_raw()[k] - 1.0).max(0.0))
                .sum();
        }
    });
    let most = values.par_iter().copied().reduce(|| 1e-6, f32::max);
    values
        .par_iter_mut()
        .for_each(|height| *height = (*height / most).sqrt());
    blurred(&height, 0.008 * length)
}

/// What the lines have to know.
struct Plate<F> {
    pitch: f32,
    height: Field,
    /// How far lines move where the height is 1, in pixels.
    bulge: f32,
    pupils: Vec<Pupil>,
    /// How much ink a point needs, as a mean over a square with this side, and how much of a bird is there.
    darkness: F,
}

impl<F: Fn(Point, f32) -> (f32, f32) + Sync> Plate<F> {
    /// Lines around an axis. The second set crosses the shadows, and bulges a little less.
    fn hoops(&self, axis: f32, is_second: bool) -> Vec<(Point, f32)> {
        let Self { pitch, height, .. } = self;
        let bulge = if is_second {
            0.7 * self.bulge
        } else {
            self.bulge
        };
        let size = Point::new(height.width() as f32, height.height() as f32);
        let along = Point::toward(axis);
        let across = Point::toward(axis + 90.0);
        let reach = 0.5 * size.length();
        let count = (reach / pitch).ceil() as i32;
        let line = |k: i32| {
            let start = size * 0.5 + along * (k as f32 * pitch);
            let step = |t: i32| self.step(start + across * t as f32, along, bulge, is_second);
            let steps = -reach as i32..reach as i32;
            Vec::from_iter(steps.filter_map(step))
        };
        let lines = (-count..=count).into_par_iter().map(line);
        Vec::from_par_iter(lines.flatten())
    }

    /// The step of a line that starts straight and is moved along the axis by the height below it.
    fn step(&self, base: Point, along: Point, bulge: f32, is_second: bool) -> Option<(Point, f32)> {
        let moved = |at: Point| self.height_at(at) * bulge;
        let at = base + along * moved(base);
        let (darkness, alpha) = (self.darkness)(at, 0.6 * self.pitch);
        if alpha < 0.45 || self.pupils.iter().any(|pupil| pupil.is_near(at)) {
            return None;
        }
        let mut cover = darkness;
        if is_second {
            cover = 0.7 * (cover - SHADOW) / (1.0 - SHADOW);
        }
        if cover < if is_second { 0.05 } else { 0.02 } {
            return None;
        }
        // Where the body turns away, lines come closer together and have to be thinner.
        let slope = (moved(base + along * 2.0) - moved(base - along * 2.0)) / 4.0;
        let room = self.pitch * (1.0 + slope).clamp(0.25, 2.0);
        let [least, most] = COVER;
        Some((at, 0.5 * room * cover.clamp(least, most)))
    }

    fn height_at(&self, at: Point) -> f32 {
        let (x, y) = (at.x - 0.5, at.y - 0.5);
        let (left, top) = (x.floor(), y.floor());
        let (width, height) = self.height.dimensions();
        if left < 0.0 || top < 0.0 || left + 1.0 >= width as f32 || top + 1.0 >= height as f32 {
            return 0.0;
        }
        let (right, down) = (x - left, y - top);
        let value =
            |dx: u32, dy: u32| self.height.get_pixel(left as u32 + dx, top as u32 + dy).0[0];
        let row = |dy: u32| value(0, dy) + (value(1, dy) - value(0, dy)) * right;
        row(0) + (row(1) - row(0)) * down
    }
}

/// A dark eye in a dark head would drown. It gets a white ring and a glint, as engravers do.
struct Pupil {
    at: Point,
    radius: f32,
}

/// Eyes in heads that are darker than this need help.
const DROWNED: f32 = 0.42;

/// Those with a radius of at least `least` pixels, as others cannot be drawn.
fn pupils(scene: &Scene, levels: &Levels, table: &Table, least: f32) -> Vec<Pupil> {
    let pupil = |eye: &super::scene::Eye| Pupil {
        at: eye.at,
        radius: (0.27 * eye.size).min(0.12 * eye.head),
    };
    let is_drowned = |pupil: &Pupil| {
        let around = (0..24).map(|k| {
            let angle = k as f32 * 360.0 / 24.0;
            levels.sample(pupil.at + Point::toward(angle) * (1.4 * pupil.radius), 2.0)
        });
        let around = Vec::from_iter(around.filter(|sample| sample[3] > 0.5));
        let dark = around.iter().map(|sample| table.amounts(*sample)[0]);
        dark.sum::<f32>() > DROWNED * around.len() as f32
    };
    let pupils = scene.eyes.iter().map(pupil);
    pupils
        .filter(|pupil| pupil.radius > least && is_drowned(pupil))
        .collect()
}

impl Pupil {
    fn is_near(&self, at: Point) -> bool {
        (at - self.at).length() < 1.55 * self.radius
    }

    fn spots(&self) -> Vec<(Point, f32)> {
        let glint = self.at + Point::new(-0.3, -0.34) * self.radius;
        let mut spots = Vec::new();
        let rings = (self.radius / 0.6) as i32;
        for ring in 0..rings {
            let radius = 0.6 * ring as f32;
            let count = (TAU * radius / 0.6).ceil().max(1.0) as i32;
            for k in 0..count {
                let angle = k as f32 * 360.0 / count as f32;
                let at = self.at + Point::toward(angle) * radius;
                if radius < self.radius - 0.9 && (at - glint).length() > 0.26 * self.radius + 0.9 {
                    spots.push((at, 1.0));
                }
            }
        }
        spots
    }
}

/// Thin level lines that stop just before the birds.
fn sky(pixels: &RgbaImage, pitch: f32) -> Vec<(Point, f32)> {
    let mask = field(pixels, |[.., alpha]| f32::from(alpha > 60));
    let near = blurred(&mask, 0.72 * pitch);
    let count = (pixels.height() as f32 / pitch) as i32;
    let line = |k: i32| {
        let y = (k as f32 + 0.5) * pitch;
        let is_free = |x: &u32| near.get_pixel(*x, y as u32).0[0] < 0.02;
        let free = (0..pixels.width()).filter(is_free);
        Vec::from_iter(free.map(|x| (Point::new(x as f32 + 0.5, y), 0.5 * SKY * pitch)))
    };
    (0..count).flat_map(line).collect()
}
