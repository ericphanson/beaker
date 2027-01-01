//! Background colors that suit the birds.

use image::imageops::{resize, FilterType};
use image::RgbaImage;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use crate::bird::Bird;
use crate::geometry::Point;

/// The color of drawing paper.
pub const PAPER: [u8; 3] = [0xf3, 0xec, 0xdf];
/// A warm red.
pub const HEART: [u8; 3] = [0xd4, 0x4a, 0x47];
/// The white of a mat around a photo.
pub const MAT: [u8; 3] = [0xfb, 0xf9, 0xf5];
/// The colors of wires and captions on a light and on a dark background, and the lightness between the
/// two.
const INKS: [[u8; 3]; 2] = [[0x2f, 0x2a, 0x24], [0xf7, 0xf2, 0xe8]];
const DARK: f32 = 55.0;

/// Colors to choose from.
const COLORS: [[u8; 3]; 20] = [
    [0x54, 0x67, 0x7a],
    [0xf4, 0xd1, 0x3b],
    [0xb9, 0xa5, 0xe2],
    [0x7c, 0xc4, 0xa8],
    [0xc4, 0xcc, 0xd2],
    [0xdb, 0xa5, 0x20],
    [0x14, 0x23, 0x40],
    [0x9c, 0xc8, 0xee],
    [0xf2, 0xa0, 0xb5],
    [0xf0, 0x8a, 0x24],
    [0x7f, 0xb3, 0x5b],
    [0x1f, 0x5f, 0x43],
    [0xa5, 0x12, 0x1f],
    [0xf3, 0xe9, 0xd6],
    [0xc9, 0x55, 0x3c],
    [0x0f, 0x6b, 0x70],
    [0x17, 0x18, 0x1c],
    [0x4c, 0x26, 0x47],
    [0xe4, 0xcf, 0x9f],
    [0x5b, 0x86, 0xc4],
];

/// The longer side of the picture on which a bird's colors are measured.
const SIDE: f32 = 160.0;
/// Bins of the hue circle.
const HUES: usize = 36;
/// Two colors closer than this cannot be told apart at a glance.
const ALIKE: f32 = 26.0;
/// How well two hues go together, by the angle between them: best are opposite colors, worst are those
/// a third of the way there.
const HARMONY: [(f32, f32); 6] = [
    (0.0, 0.35),
    (30.0, 0.1),
    (75.0, -0.5),
    (110.0, -0.1),
    (150.0, 0.9),
    (180.0, 1.0),
];

/// Lightness and chroma of a pale color, on which a white border still shows.
const PALE: [f32; 2] = [87.0, 15.0];

fn looks(birds: &[&Bird]) -> Vec<Look> {
    // A browser has a single thread for this, and the code for more would be 1% of the program of the website's page.
    #[cfg(target_arch = "wasm32")]
    return Vec::from_iter(birds.iter().map(|bird| Look::new(bird)));
    #[cfg(not(target_arch = "wasm32"))]
    Vec::from_par_iter(birds.par_iter().map(|bird| Look::new(bird)))
}

/// A pale color, opposite to the strongest color of the birds. It makes them stand out without drawing
/// attention to itself.
pub fn pale(birds: &[&Bird]) -> [u8; 3] {
    let looks = looks(birds);
    let amount = |bin: usize| {
        let all = looks
            .iter()
            .map(|look| look.hues[bin % HUES] * look.colorful);
        all.sum::<f32>()
    };
    // Neighboring hues belong together.
    let around = |bin: usize| amount(bin + HUES - 1) + amount(bin) + amount(bin + 1);
    let strongest = (0..HUES).map(|bin| (around(bin), bin));
    let (_, bin) = strongest.fold((0.0, 0), |a, b| if b.0 > a.0 { b } else { a });
    let hue = (bin as f32 + 0.5) * 360.0 / HUES as f32;
    let [lightness, chroma] = PALE;
    let Point { x: a, y: b } = Point::toward(hue + 180.0) * chroma;
    from_lab([lightness, a, b])
}

/// All background colors, the one that suits these birds best first. The outlines of the birds must
/// stand out from it, and its hue should go with their strongest colors.
pub fn suiting(birds: &[&Bird]) -> Vec<[u8; 3]> {
    let looks = looks(birds);
    let score = |color: &[u8; 3]| {
        let color = lab(*color);
        looks.iter().map(|look| look.score(color)).sum::<f32>()
    };
    let mut scored = Vec::from_iter(COLORS.iter().map(|color| (score(color), *color)));
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    scored.into_iter().map(|(_, color)| color).collect()
}

/// A color for lines and letters on a background of this color.
pub fn ink(on: [u8; 3]) -> [u8; 3] {
    let [lightness, ..] = lab(on);
    INKS[usize::from(lightness < DARK)]
}

/// How much there is to see in a picture, from 0, all gray or all black, to 1, colorful or with strong contrasts.
/// Transparent pixels do not count.
pub(crate) fn liveliness(pixels: &RgbaImage) -> f32 {
    /// The mean chroma and the standard deviation of the lightness that are enough on their own.
    const ENOUGH: [f32; 2] = [40.0, 32.0];
    let (width, height) = pixels.dimensions();
    let step = width.max(height).div_ceil(SIDE as u32).max(1);
    let (mut count, mut colorful, mut sum, mut squares) = (0.0, 0.0, 0.0, 0.0);
    for y in (0..height).step_by(step as usize) {
        for x in (0..width).step_by(step as usize) {
            let [r, g, b, opacity] = pixels.get_pixel(x, y).0;
            if opacity > 128 {
                let color = lab([r, g, b]);
                count += 1.0;
                colorful += chroma(color);
                sum += color[0];
                squares += color[0] * color[0];
            }
        }
    }
    let count = f32::max(count, 1.0);
    let contrast = (squares / count - (sum / count) * (sum / count))
        .max(0.0)
        .sqrt();
    let [colorful, contrast] = [colorful / count / ENOUGH[0], contrast / ENOUGH[1]];
    (colorful * colorful + contrast * contrast).sqrt().min(1.0)
}

/// The colors of a bird.
struct Look {
    /// Along its outline.
    rim: Vec<[f32; 3]>,
    /// How much there is of each hue. The sum is 1.
    hues: [f32; HUES],
    /// From 0, gray, to 1.
    colorful: f32,
}

impl Look {
    fn new(bird: &Bird) -> Self {
        let (width, height) = bird.pixels.dimensions();
        let share = (SIDE / width.max(height) as f32).min(1.0);
        let [width, height] = [width, height].map(|side| ((side as f32 * share) as u32).max(1));
        let small = resize(&*bird.pixels, width, height, FilterType::Triangle);
        let is_in = |x: i64, y: i64| {
            let inside = x >= 0 && y >= 0 && x < width.into() && y < height.into();
            inside && small.get_pixel(x as u32, y as u32).0[3] > 128
        };
        let (mut rim, mut hues, mut count, mut sum) = (Vec::new(), [0.0; HUES], 0.0, 0.0);
        for (x, y, pixel) in small.enumerate_pixels() {
            let (x, y) = (i64::from(x), i64::from(y));
            if !is_in(x, y) {
                continue;
            }
            count += 1.0;
            let [r, g, b, _] = pixel.0;
            let color = lab([r, g, b]);
            let around = [(x - 3, y), (x + 3, y), (x, y - 3), (x, y + 3)];
            if around.iter().any(|&(x, y)| !is_in(x, y)) {
                rim.push(color);
            }
            let weight = libm::powf((chroma(color) - 10.0).max(0.0), 1.7);
            sum += weight;
            hues[(hue(color) / 360.0 * HUES as f32) as usize % HUES] += weight;
        }
        hues.iter_mut()
            .for_each(|weight| *weight /= f32::max(sum, 1e-6));
        Self {
            rim,
            hues,
            colorful: (sum / f32::max(count, 1.0) / 45.0).min(1.0),
        }
    }

    fn score(&self, color: [f32; 3]) -> f32 {
        let distance = |rim: &[f32; 3]| {
            let [l, a, b] = [0, 1, 2].map(|k| rim[k] - color[k]);
            (l * l + 0.64 * (a * a + b * b)).sqrt()
        };
        let distances = Vec::from_iter(self.rim.iter().map(distance));
        let lost = distances
            .iter()
            .filter(|distance| **distance < ALIKE)
            .count();
        let lost = lost as f32 / distances.len().max(1) as f32;
        let typical = crate::geometry::median(distances).unwrap_or(0.0);
        let harmony = |(k, weight): (usize, &f32)| {
            let bin = (k as f32 + 0.5) * 360.0 / HUES as f32;
            weight * harmony(crate::geometry::wrap(bin - hue(color)).abs())
        };
        let harmony: f32 = self.hues.iter().enumerate().map(harmony).sum();
        let counts = self.colorful * (chroma(color) / 25.0).min(1.0);
        -2.2 * lost + 0.5 * typical.min(45.0) / 45.0 + 0.8 * harmony * counts
    }
}

fn harmony(degrees: f32) -> f32 {
    let between = |pair: &[(f32, f32)]| {
        let [(from, a), (to, b)] = [pair[0], pair[1]];
        (degrees <= to).then_some(a + (b - a) * (degrees - from) / (to - from))
    };
    HARMONY.windows(2).find_map(between).unwrap_or(1.0)
}

fn chroma([_, a, b]: [f32; 3]) -> f32 {
    (a * a + b * b).sqrt()
}

/// From 0 to 360.
fn hue([_, a, b]: [f32; 3]) -> f32 {
    libm::atan2f(b, a).to_degrees().rem_euclid(360.0)
}

/// CIELAB, in which distances are about how different colors look.
pub fn lab(color: [u8; 3]) -> [f32; 3] {
    let [r, g, b] = color.map(linear);
    let root = |t: f32| {
        if t > 0.008856 {
            libm::cbrtf(t)
        } else {
            7.787 * t + 16.0 / 116.0
        }
    };
    let x = root((0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.9505);
    let y = root(0.2126 * r + 0.7152 * g + 0.0722 * b);
    let z = root((0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.089);
    [116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z)]
}

/// The nearest color in sRGB.
pub fn from_lab([lightness, a, b]: [f32; 3]) -> [u8; 3] {
    let cube = |t: f32| {
        if t > 0.2069 {
            t * t * t
        } else {
            (t - 16.0 / 116.0) / 7.787
        }
    };
    let y = (lightness + 16.0) / 116.0;
    let x = 0.9505 * cube(y + a / 500.0);
    let z = 1.089 * cube(y - b / 200.0);
    let y = cube(y);
    let light = [
        3.2406 * x - 1.5372 * y - 0.4986 * z,
        -0.9689 * x + 1.8758 * y + 0.0415 * z,
        0.0557 * x - 0.204 * y + 1.057 * z,
    ];
    light.map(|light| {
        let value = if light > 0.0031308 {
            1.055 * libm::powf(light, 1.0 / 2.4) - 0.055
        } else {
            12.92 * light
        };
        (value * 255.0).round() as u8
    })
}

/// The amount of light, from 0 to 1, of a value in sRGB.
pub fn linear(value: u8) -> f32 {
    let value = f32::from(value) / 255.0;
    if value > 0.04045 {
        libm::powf((value + 0.055) / 1.055, 2.4)
    } else {
        value / 12.92
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bird::About;
    use image::{Rgba, RgbaImage};

    #[test]
    fn a_pale_background_is_opposite_to_the_birds() {
        let red = RgbaImage::from_pixel(80, 60, Rgba([190, 60, 40, 255]));
        let bird = Bird::new(red, About::default()).unwrap();
        let [r, g, b] = pale(&[&bird]);
        assert!(r > 150 && g > r && b > r, "{r} {g} {b}");
        assert_eq!(pale(&[&bird; 3]), [r, g, b]);
    }

    #[test]
    fn colors_go_to_lab_and_back() {
        for color in COLORS {
            assert_eq!(from_lab(lab(color)), color);
        }
    }

    #[test]
    fn a_background_differs_from_the_bird() {
        for color in COLORS {
            let [r, g, b] = color;
            let pixels = RgbaImage::from_pixel(80, 60, Rgba([r, g, b, 255]));
            let bird = Bird::new(pixels, About::default()).unwrap();
            let best = suiting(&[&bird])[0];
            let [one, two] = [color, best].map(lab);
            let square: f32 = one.iter().zip(two).map(|(a, b)| (a - b) * (a - b)).sum();
            assert!(square.sqrt() > ALIKE, "{color:?} on {best:?}");
        }
    }
}
