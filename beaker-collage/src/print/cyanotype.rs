//! The birds in Prussian blue, on paper that was brushed by hand.

use image::imageops::replace;
use image::{RgbImage, Rgba, RgbaImage};
use rayon::prelude::*;

use super::color::{lab, lab_of_light, light, Palette};
use super::scene::visible;
use super::{Print, Printed, Scene};
use crate::bird::resized;
use crate::geometry::{Dice, Rect};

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
    let pixels = framed(scene.prepared([255; 3], 0.5));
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

/// Moves the picture, or makes it a little smaller, if the ragged edge would cut off birds. Those that are cut off
/// by the edge of the picture stay there.
fn framed(pixels: RgbaImage) -> RgbaImage {
    /// A side of the picture cuts something off if more than this fraction of its pixels are opaque.
    const CUT: f32 = 0.02;
    let (width, height) = pixels.dimensions();
    let Some(birds) = visible(&pixels) else {
        return pixels;
    };
    let is_cut = |line: &mut dyn Iterator<Item = &Rgba<u8>>, length: u32| {
        line.filter(|pixel| pixel.0[3] > 128).count() as f32 > CUT * length as f32
    };
    // A bird that is cut off does not reach the edge to the pixel.
    let near = width.min(height) / 250;
    let column = |x: u32| is_cut(&mut (0..height).map(|y| pixels.get_pixel(x, y)), height);
    let row = |y: u32| is_cut(&mut (0..width).map(|x| pixels.get_pixel(x, y)), width);
    // The brush leaves out almost twice the margin in some places.
    let margin = 1.8 * MARGIN * width.min(height) as f32;
    let blue = Rect {
        left: if column(near) { 0.0 } else { margin },
        top: if row(near) { 0.0 } else { margin },
        right: width as f32
            - if column(width - 1 - near) {
                0.0
            } else {
                margin
            },
        bottom: height as f32 - if row(height - 1 - near) { 0.0 } else { margin },
    };
    let (size, room) = (birds.size(), blue.size());
    let scale = (room.x / size.x).min(room.y / size.y).min(1.0);
    let [columns, rows] = [width, height].map(|side| ((side as f32 * scale).round() as u32).max(1));
    // As near to where they were as the edges allow.
    let place = |low: f32, high: f32, from: f32, to: f32| {
        let moved = ((low + high) * (1.0 - scale) / 2.0).max(from - low * scale);
        moved.min(to - high * scale).round() as i64
    };
    let left = place(birds.left, birds.right, blue.left, blue.right);
    let top = place(birds.top, birds.bottom, blue.top, blue.bottom);
    let mut framed = RgbaImage::new(width, height);
    replace(&mut framed, &resized(&pixels, columns, rows), left, top);
    framed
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn birds_are_inside_the_blue_unless_the_picture_cuts_them_off() {
        let printed = |birds: Rect| {
            let is_bird = |x: u32, y: u32| {
                let (x, y) = (x as f32, y as f32);
                x >= birds.left && x < birds.right && y >= birds.top && y < birds.bottom
            };
            let picture = RgbaImage::from_fn(300, 200, |x, y| {
                Rgba([0, 0, 0, 255 * u8::from(is_bird(x, y))])
            });
            visible(&framed(picture)).unwrap()
        };
        let rect = |left, top, right, bottom| Rect {
            left,
            top,
            right,
            bottom,
        };
        let high = printed(rect(100.0, 3.0, 200.0, 197.0));
        assert!(high.top > 15.0 && high.bottom < 185.0, "{high:?}");
        assert!((high.center().x - 150.0).abs() < 2.0, "{high:?}");
        let group = printed(rect(50.0, 40.0, 295.0, 200.0));
        assert!(group.bottom > 199.0 && group.right < 285.0, "{group:?}");
        let small = rect(100.0, 60.0, 200.0, 120.0);
        assert_eq!(printed(small), small);
    }
}
