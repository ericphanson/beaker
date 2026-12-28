//! Pictures for reading at any size: smaller copies, blur, and stronger feathers.

use image::imageops::fast_blur;
use image::{ImageBuffer, Luma, RgbaImage};
use rayon::prelude::*;

use super::color::LIGHT;
use crate::geometry::Point;

/// A number for each pixel.
pub(super) type Field = ImageBuffer<Luma<f32>, Vec<f32>>;

/// A picture and smaller copies of it, each half as large, as amounts of light times opacity.
pub(super) struct Levels(Vec<Level>);

struct Level {
    width: usize,
    height: usize,
    pixels: Vec<[f32; 4]>,
}

impl Levels {
    const MOST: usize = 9;

    pub fn new(picture: &RgbaImage) -> Self {
        let [width, height] = [picture.width(), picture.height()].map(|side| side as usize);
        let light = |pixel: &[u8]| {
            let alpha = f32::from(pixel[3]) / 255.0;
            let light = |k: usize| LIGHT[usize::from(pixel[k])] * alpha;
            [light(0), light(1), light(2), alpha]
        };
        let pixels = picture.par_chunks_exact(4).map(light).collect();
        let mut levels = vec![Level {
            width,
            height,
            pixels,
        }];
        while let Some(last) = levels.last() {
            if last.width.min(last.height) <= 2 || levels.len() == Self::MOST {
                break;
            }
            levels.push(last.halved());
        }
        Self(levels)
    }

    /// The mean around a point, over a square with about this side.
    pub fn sample(&self, at: Point, side: f32) -> [f32; 4] {
        let level = libm::log2f(side.max(1.0)).round() as usize;
        let level = level.min(self.0.len() - 1);
        let scale = 1.0 / (1_u32 << level) as f32;
        let Level {
            width,
            height,
            pixels,
        } = &self.0[level];
        let (x, y) = (at.x * scale - 0.5, at.y * scale - 0.5);
        let (left, top) = (x.floor(), y.floor());
        let (right, down) = (x - left, y - top);
        let mut sum = [0.0; 4];
        for (dy, down) in [(0, 1.0 - down), (1, down)] {
            for (dx, right) in [(0, 1.0 - right), (1, right)] {
                let (x, y) = (left as i64 + dx, top as i64 + dy);
                if x < 0 || y < 0 || x >= *width as i64 || y >= *height as i64 {
                    continue;
                }
                let pixel = pixels[y as usize * width + x as usize];
                for (sum, value) in sum.iter_mut().zip(pixel) {
                    *sum += right * down * value;
                }
            }
        }
        sum
    }
}

impl Level {
    fn halved(&self) -> Self {
        let (width, height) = (self.width.div_ceil(2), self.height.div_ceil(2));
        let mean = |k: usize| {
            let (left, top) = (2 * (k % width), 2 * (k / width));
            let right = (left + 1).min(self.width - 1);
            let bottom = (top + 1).min(self.height - 1);
            let four = [(left, top), (right, top), (left, bottom), (right, bottom)];
            let four = four.map(|(x, y)| self.pixels[y * self.width + x]);
            std::array::from_fn(|c| four.iter().map(|pixel| pixel[c]).sum::<f32>() / 4.0)
        };
        Self {
            width,
            height,
            pixels: (0..width * height).into_par_iter().map(mean).collect(),
        }
    }
}

/// A field with a value for each pixel of a picture.
pub(super) fn field(picture: &RgbaImage, value: impl Fn([u8; 4]) -> f32 + Sync) -> Field {
    let pixels = picture.par_chunks_exact(4);
    let values = pixels.map(|p| value([p[0], p[1], p[2], p[3]])).collect();
    let field = Field::from_vec(picture.width(), picture.height(), values);
    field.expect("a value for each pixel")
}

/// Only for values from 0 to 1, because others are clamped.
pub(super) fn blurred(field: &Field, sigma: f32) -> Field {
    fast_blur(field, sigma.max(0.5))
}

/// How light a color looks, from 0 to 255.
pub(super) fn gray([r, g, b]: [u8; 3]) -> f32 {
    0.3 * f32::from(r) + 0.59 * f32::from(g) + 0.11 * f32::from(b)
}

/// A pixel gets at most this much lighter or darker, of 255.
const MOST: f32 = 60.0;

/// Makes feathers and markings stronger, so that they survive in few colors: moves each pixel away from
/// the mean lightness around it.
pub(super) fn strengthen(picture: &mut RgbaImage, amount: f32, sigma: f32) {
    let opacity = field(picture, |[.., alpha]| f32::from(alpha) / 255.0);
    let light = field(picture, |[r, g, b, alpha]| {
        gray([r, g, b]) / 255.0 * f32::from(alpha) / 255.0
    });
    let (opacity, light) = rayon::join(|| blurred(&opacity, sigma), || blurred(&light, sigma));
    let around = light.par_iter().zip(opacity.par_iter());
    let pixels: &mut [u8] = picture;
    pixels
        .par_chunks_exact_mut(4)
        .zip(around)
        .for_each(|(pixel, (light, opacity))| {
            if pixel[3] == 0 {
                return;
            }
            let own = gray([pixel[0], pixel[1], pixel[2]]);
            let more = ((own - 255.0 * light / opacity.max(0.01)) * amount).clamp(-MOST, MOST);
            let times = ((own + more) / own.max(1.0)).max(0.0);
            for value in &mut pixel[..3] {
                let old = f32::from(*value);
                let new = if more > 0.0 { old + more } else { old * times };
                *value = new.round() as u8;
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    #[test]
    fn samples_are_means() {
        let picture = RgbaImage::from_fn(64, 48, |x, _| {
            Rgba(if x < 32 { [255; 4] } else { [0, 0, 0, 255] })
        });
        let levels = Levels::new(&picture);
        assert_eq!(levels.sample(Point::new(10.0, 20.0), 1.0), [1.0; 4]);
        let [middle, .., alpha] = levels.sample(Point::new(32.0, 20.0), 16.0);
        assert!((middle - 0.5).abs() < 0.01 && (alpha - 1.0).abs() < 1e-6);
        assert_eq!(levels.sample(Point::new(-90.0, 20.0), 4.0), [0.0; 4]);
    }

    #[test]
    fn markings_get_stronger_and_edges_stay() {
        let mut picture = RgbaImage::from_fn(60, 60, |x, y| {
            let stripe = if x / 5 % 2 == 0 { 110 } else { 140 };
            Rgba([stripe, stripe, stripe, if y < 50 { 255 } else { 0 }])
        });
        strengthen(&mut picture, 0.8, 6.0);
        let [dark, light] = [22, 27].map(|x| picture.get_pixel(x, 25).0[0]);
        assert!(dark < 105 && light > 145, "{dark} {light}");
        assert_eq!(picture.get_pixel(30, 55).0[3], 0);
    }
}
