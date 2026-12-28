//! The birds in Prussian blue, on paper that was brushed by hand.

use image::RgbImage;
use rayon::prelude::*;

use super::color::{lab, lab_of_light, light, Palette};
use super::{Print, Printed, Scene};
use crate::geometry::Dice;

/// The colors from bare paper to the deepest blue, and the exposure at which each is reached.
const BLUES: [(f32, [f32; 3]); 6] = [
    (0.0, [243.0, 239.0, 226.0]),
    (0.18, [206.0, 220.0, 224.0]),
    (0.42, [116.0, 163.0, 194.0]),
    (0.68, [38.0, 92.0, 145.0]),
    (0.88, [14.0, 52.0, 104.0]),
    (1.0, [9.0, 36.0, 80.0]),
];
/// The darkest feather stays this much lighter than the background, so that a black bird does not drown.
const LIFTED: f32 = 0.2;
const GAMMA: f32 = 0.85;
/// The bare paper around the blue, as a fraction of the shorter side.
const MARGIN: f32 = 0.055;
/// How ragged the brush left the edge.
const ROUGH: f32 = 0.9;
/// Lengths of brush strokes are for a picture of this height.
const HEIGHT: f32 = 1200.0;

pub(super) fn print(scene: &Scene, print: &Print) -> Printed {
    let pixels = scene.prepared([255; 3], 0.5);
    let palette = Palette::of(&pixels);
    let (low, high) = (palette.low, palette.high.max(palette.low + 0.2));
    let mut blues = BLUES;
    if let Some(paper) = print.paper {
        blues[0].1 = paper.map(f32::from);
    }
    let (width, height) = pixels.dimensions();
    let coat = Coat::new(print.seed, [width as f32, height as f32]);
    let mut picture = RgbImage::new(width, height);
    let bytes: &mut [u8] = &mut picture;
    let rows = bytes.par_chunks_exact_mut(3 * width as usize).enumerate();
    rows.for_each(|(y, row)| {
        let lane = coat.lane(y as f32);
        for (x, printed) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let [r, g, b, alpha] = pixels.get_pixel(x as u32, y as u32).0;
            let (mut blue, grain) = coat.at(x as f32, y as f32, lane);
            if alpha > 0 {
                let alpha = f32::from(alpha) / 255.0;
                let [lightness, ..] = lab_of_light(light([r, g, b]));
                let tone = 1.0 - ((lightness - low) / (high - low)).clamp(0.0, 1.0);
                let tone = (1.0 - LIFTED) * libm::powf(tone, GAMMA);
                blue *= 1.0 - alpha + alpha * tone;
            }
            let color = exposed(&blues, (blue + grain).clamp(0.0, 1.0));
            for (value, color) in printed.iter_mut().zip(color) {
                *value = color.round() as u8;
            }
        }
    });
    let deepest = BLUES[5].1.map(|value| value as u8);
    debug_assert!(lab(deepest)[0] < 0.5);
    Printed {
        picture,
        technique: print.technique,
        paper: deepest,
        inks: vec![deepest],
        lines: Vec::new(),
    }
}

fn exposed(blues: &[(f32, [f32; 3]); 6], amount: f32) -> [f32; 3] {
    let next = blues
        .iter()
        .position(|(at, _)| amount <= *at)
        .unwrap_or(5)
        .max(1);
    let ((from, one), (to, two)) = (blues[next - 1], blues[next]);
    let part = (amount - from) / (to - from);
    std::array::from_fn(|k| one[k] + part * (two[k] - one[k]))
}

/// How much blue the brushed paper can turn.
struct Coat {
    clouds: [Clouds; 3],
    size: [f32; 2],
    margin: f32,
    /// Units of a picture of the usual height, for each pixel.
    scale: f32,
}

impl Coat {
    fn new(seed: u64, size: [f32; 2]) -> Self {
        let [width, height] = size;
        Self {
            clouds: [0, 1, 2].map(|k| Clouds::new(seed.wrapping_mul(3).wrapping_add(k))),
            size,
            margin: MARGIN * width.min(height),
            scale: HEIGHT / height,
        }
    }

    /// How far the brush went on this row, on the left and on the right.
    fn lane(&self, y: f32) -> [f32; 2] {
        let [wide, fine, _] = &self.clouds;
        let y = y * self.scale;
        let lane =
            |x: f32| (1.1 * wide.at(x, y / 60.0) + 0.28 * fine.at(x + 6.0, y / 13.0) - 0.5) * ROUGH;
        [lane(3.0), lane(77.0)].map(|lane| self.margin * (1.0 + 0.8 * lane))
    }

    /// The most blue at a pixel, and the grain of the paper.
    fn at(&self, x: f32, y: f32, [left, right]: [f32; 2]) -> (f32, f32) {
        let [wide, fine, grain] = &self.clouds;
        let [width, height] = self.size;
        let (u, v) = (x * self.scale, y * self.scale);
        let wave = |row: f32| self.margin * (1.0 + 0.5 * ROUGH * (wide.at(u / 250.0, row) - 0.5));
        let across = (x - left).min(width - x - right);
        let edge = across.min(y - wave(11.0)).min(height - y - wave(40.0)) * self.scale;
        // Near the edges the brush ran dry, which left streaks.
        let dry = 1.0 - (edge / 26.0).clamp(0.0, 1.0);
        let streaks = (1.9 * fine.at(u / 90.0, v / 2.6) - 0.55).clamp(0.0, 1.0);
        let brushed = (edge / 2.2).clamp(0.0, 1.0) * (1.0 - dry * 0.6 * ROUGH * streaks);
        let shade =
            0.93 + 0.07 * wide.at(u / 300.0, v / 60.0) + 0.05 * (fine.at(u / 160.0, v / 5.0) - 0.5);
        let noise =
            0.05 * (grain.at(u / 1.7, v / 1.7) - 0.5) + 0.03 * (grain.at(u / 5.0, v / 5.0) - 0.5);
        (brushed * shade, noise)
    }
}

/// Soft noise from 0 to 1: random values on a grid, joined smoothly.
struct Clouds(Vec<f32>);

impl Clouds {
    const SIDE: i32 = 256;

    fn new(seed: u64) -> Self {
        let mut dice = Dice::new(seed);
        Self((0..Self::SIDE * Self::SIDE).map(|_| dice.roll()).collect())
    }

    fn at(&self, x: f32, y: f32) -> f32 {
        let (left, top) = (x.floor(), y.floor());
        let smooth = |t: f32| t * t * (3.0 - 2.0 * t);
        let (right, down) = (smooth(x - left), smooth(y - top));
        let value = |dx: i32, dy: i32| {
            let [x, y] = [left as i32 + dx, top as i32 + dy].map(|k| k.rem_euclid(Self::SIDE));
            self.0[(y * Self::SIDE + x) as usize]
        };
        let row = |dy: i32| value(0, dy) + (value(1, dy) - value(0, dy)) * right;
        row(0) + (row(1) - row(0)) * down
    }
}
