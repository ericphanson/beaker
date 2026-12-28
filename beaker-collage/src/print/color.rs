//! Colors as a printer sees them: how lightness, hue and the mixture of colors look (OKLab), which
//! colors a picture has, and which background suits it.

use std::sync::LazyLock;

use image::RgbaImage;

use crate::geometry::Point;
use crate::ground;

/// Lightness from 0 to 1, green to red, and blue to yellow, in OKLab.
pub(super) type Lab = [f32; 3];

/// The amount of light, from 0 to 1, of each value in sRGB.
pub(super) static LIGHT: LazyLock<[f32; 256]> =
    LazyLock::new(|| std::array::from_fn(|value| ground::linear(value as u8)));

pub(super) fn light(color: [u8; 3]) -> [f32; 3] {
    color.map(|value| LIGHT[usize::from(value)])
}

pub(super) fn lab_of_light([r, g, b]: [f32; 3]) -> Lab {
    let l = libm::cbrtf(0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b);
    let m = libm::cbrtf(0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b);
    let s = libm::cbrtf(0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b);
    [
        0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    ]
}

pub(super) fn lab(color: [u8; 3]) -> Lab {
    lab_of_light(light(color))
}

/// The color in sRGB. One that does not exist there loses chroma until it does.
pub(super) fn rgb([lightness, a, b]: Lab) -> [u8; 3] {
    let lightness = lightness.clamp(0.0, 1.0);
    let light = |chroma: f32| {
        let (a, b) = (a * chroma, b * chroma);
        let cube = |v: f32| v * v * v;
        let l = cube(lightness + 0.396_337_78 * a + 0.215_803_76 * b);
        let m = cube(lightness - 0.105_561_346 * a - 0.063_854_17 * b);
        let s = cube(lightness - 0.089_484_18 * a - 1.291_485_5 * b);
        [
            4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_94 * s,
            -1.268_438 * l + 2.609_757_4 * m - 0.341_319_38 * s,
            -0.004_196_086 * l - 0.703_418_6 * m + 1.707_614_7 * s,
        ]
    };
    let exists = |light: &[f32; 3]| light.iter().all(|v| (-0.002..=1.002).contains(v));
    let tries = (0..25).map(|k| light(1.0 - 0.04 * k as f32));
    let found = tries.into_iter().find(exists).unwrap_or(light(0.0));
    found.map(|light| {
        let light = light.clamp(0.0, 1.0);
        let value = if light > 0.0031308 {
            1.055 * libm::powf(light, 1.0 / 2.4) - 0.055
        } else {
            12.92 * light
        };
        (255.0 * value).round() as u8
    })
}

/// The color with this lightness, chroma and hue in degrees.
pub(super) fn of_hue(lightness: f32, chroma: f32, hue: f32) -> [u8; 3] {
    let Point { x: a, y: b } = Point::toward(hue) * chroma;
    rgb([lightness, a, b])
}

pub(super) fn chroma([_, a, b]: Lab) -> f32 {
    (a * a + b * b).sqrt()
}

fn hue([_, a, b]: Lab) -> f32 {
    Point::new(a, b).angle()
}

pub(super) fn squared_distance(one: Lab, two: Lab) -> f32 {
    one.iter().zip(two).map(|(a, b)| (a - b) * (a - b)).sum()
}

/// The colors of the birds in a picture.
pub(super) struct Palette {
    /// The most important first.
    pub shades: Vec<Shade>,
    /// The lightness of almost the darkest and almost the lightest part, and the mean.
    pub low: f32,
    pub high: f32,
    pub mean: f32,
}

#[derive(Clone, Copy)]
pub(super) struct Shade {
    pub color: Lab,
    /// The fraction of the birds that has it.
    pub share: f32,
    /// How much it matters. A small bright patch counts more than its share.
    pub weight: f32,
}

/// Pixels that are looked at to find the colors.
const SAMPLES: f32 = 60_000.0;
/// Bins of lightness and of the two axes of color, and how many colors are kept.
const BINS: [f32; 2] = [9.0, 22.0];
const SHADES: usize = 64;
/// A color with less than this fraction of the birds is noise.
const LEAST: f32 = 0.0008;

impl Palette {
    pub fn of(picture: &RgbaImage) -> Self {
        let (width, height) = picture.dimensions();
        let step = (width as f32 * height as f32 / SAMPLES)
            .sqrt()
            .round()
            .max(1.0) as usize;
        let rows = picture.rows().step_by(step);
        let solid = rows.flat_map(|row| row.step_by(step).filter(|pixel| pixel.0[3] >= 200));
        Self::from_colors(solid.map(|pixel| [pixel.0[0], pixel.0[1], pixel.0[2]]))
    }

    pub fn from_colors(colors: impl Iterator<Item = [u8; 3]>) -> Self {
        let mut bins = std::collections::BTreeMap::new();
        let mut lightness = Vec::new();
        for color in colors {
            let color = lab(color);
            let [lights, hues] = BINS;
            let key = [color[0] * lights, color[1] * hues, color[2] * hues];
            let key = key.map(|value| value.round() as i32);
            let (sum, count) = bins.entry(key).or_insert(([0.0; 3], 0.0));
            for (sum, value) in sum.iter_mut().zip(color) {
                *sum += value;
            }
            *count += 1.0;
            lightness.push(color[0]);
        }
        lightness.sort_by(f32::total_cmp);
        let all = lightness.len().max(1) as f32;
        let shades = bins.into_values().filter(|(_, count)| *count > LEAST * all);
        let shade = |(sum, count): ([f32; 3], f32)| {
            let (color, share) = (sum.map(|sum| sum / count), count / all);
            let weight = libm::powf(share, 0.6) * (1.0 + 7.0 * chroma(color));
            Shade {
                color,
                share,
                weight,
            }
        };
        let mut shades = Vec::from_iter(shades.map(shade));
        shades.sort_by(|a, b| b.weight.total_cmp(&a.weight));
        shades.truncate(SHADES);
        let at = |part: f32| {
            let last = lightness.len().saturating_sub(1) as f32;
            lightness
                .get((part * last) as usize)
                .copied()
                .unwrap_or(0.5)
        };
        Self {
            shades,
            low: at(0.02),
            high: at(0.98),
            mean: lightness.iter().sum::<f32>() / all,
        }
    }

    /// The colors in at most this many groups (k-means). The result has the mean of each group and its
    /// share.
    pub fn groups(&self, count: usize) -> Vec<(Lab, f32)> {
        const ROUNDS: usize = 25;
        let Some(first) = self.shades.first() else {
            return Vec::new();
        };
        let heaviest = |a: &Shade, b: &Shade| a.weight.total_cmp(&b.weight);
        let first = self
            .shades
            .iter()
            .copied()
            .max_by(heaviest)
            .unwrap_or(*first);
        let mut centers = vec![first.color];
        let nearest = |centers: &[Lab], color: Lab| {
            let squares = centers
                .iter()
                .map(|center| squared_distance(*center, color));
            let nearest = squares.enumerate().min_by(|a, b| a.1.total_cmp(&b.1));
            nearest.unwrap_or_default()
        };
        while centers.len() < count.min(self.shades.len()) {
            let apart = |shade: &Shade| shade.weight.sqrt() * nearest(&centers, shade.color).1;
            let by_apart = |a: &&Shade, b: &&Shade| apart(a).total_cmp(&apart(b));
            let farthest = self.shades.iter().max_by(by_apart).unwrap_or(&first).color;
            centers.push(farthest);
        }
        let mut shares = vec![0.0; centers.len()];
        for _ in 0..ROUNDS {
            shares.fill(0.0);
            let mut sums = vec![([0.0; 3], 0.0); centers.len()];
            for shade in &self.shades {
                let (group, _) = nearest(&centers, shade.color);
                let (sum, weight) = &mut sums[group];
                for (sum, value) in sum.iter_mut().zip(shade.color) {
                    *sum += value * shade.weight;
                }
                *weight += shade.weight;
                shares[group] += shade.share;
            }
            for (center, (sum, weight)) in centers.iter_mut().zip(sums) {
                if weight > 0.0 {
                    *center = sum.map(|sum| sum / weight);
                }
            }
        }
        centers.into_iter().zip(shares).collect()
    }

    /// The color that a person would name when asked for the color of this. For a place, it is that
    /// of leaves or water and not of the gray between them.
    pub fn typical(&self) -> Option<Lab> {
        let score = |shade: &Shade| shade.share.sqrt() * (chroma(shade.color) + 0.015);
        let by_score = |a: &&Shade, b: &&Shade| score(a).total_cmp(&score(b));
        Some(self.shades.iter().max_by(by_score)?.color)
    }
}

/// A background color, and how well the birds stand out from it. More than about 0.5 is good.
#[derive(Clone, Copy)]
pub(super) struct Ground {
    pub color: [u8; 3],
    pub stands: f32,
}

/// Grass, for birds of which nobody knows where they were.
const PLACE: Lab = [0.7, -0.05, 0.06];

/// The color of the place where the bird was photographed, the opposite of its own color, a neighbor
/// of that on the color circle, a pale version of it, a quiet one, and at last a night sky.
pub(super) fn grounds(palette: &Palette, place: Option<[u8; 3]>) -> [Ground; 6] {
    let place = place.map_or(PLACE, lab);
    let strength = |shade: &Shade| libm::powf(shade.share, 0.4) * chroma(shade.color);
    let by_strength = |a: &&Shade, b: &&Shade| strength(a).total_cmp(&strength(b));
    let strongest = palette.shades.iter().max_by(by_strength);
    let colorful = strongest.filter(|shade| chroma(shade.color) > 0.04);
    let own = colorful.map_or(70.0, |shade| hue(shade.color));
    let is_dark = palette.mean < 0.6;
    let either = |dark: f32, light: f32| if is_dark { dark } else { light };
    let of_place = (chroma(place) * 1.8).clamp(0.055, 0.135);
    let colors = [
        of_hue(either(0.73, 0.55), of_place, hue(place)),
        of_hue(either(0.82, 0.5), either(0.075, 0.08), own + 180.0),
        of_hue(either(0.84, 0.42), 0.1, own + 55.0),
        of_hue(either(0.88, 0.8), 0.06, own),
        of_hue(either(0.86, 0.62), 0.018, own + 180.0),
        of_hue(0.27, 0.055, hue(place) + 40.0),
    ];
    colors.map(|color| Ground {
        color,
        stands: stands(palette, color),
    })
}

/// How well birds stand out from a background: their mean distance from it, and that of the tenth of
/// them that is closest to it.
fn stands(palette: &Palette, ground: [u8; 3]) -> f32 {
    let ground = lab(ground);
    let distance = |shade: &Shade| (squared_distance(shade.color, ground).sqrt(), shade.share);
    let mut distances = Vec::from_iter(palette.shades.iter().map(distance));
    distances.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut near, mut sum, mut shares) = (0.0, 0.0, 0.0);
    for (distance, share) in distances {
        near += distance * share.min(f32::max(0.1 - shares, 0.0));
        sum += distance * share;
        shares += share;
    }
    let mean = sum / f32::max(shares, 1e-6);
    mean.min(0.35) + 2.0 * (near / 0.1).min(0.15)
}

/// The place if the birds stand out from it, or else the best of the others, but not the night.
pub(super) fn best(grounds: &[Ground; 6]) -> Ground {
    let [place, .., _] = *grounds;
    if place.stands > 0.5 {
        return place;
    }
    let by_day = grounds[..5].iter().copied();
    by_day.fold(place, |a, b| if b.stands > a.stands { b } else { a })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    #[test]
    fn colors_go_to_lab_and_back() {
        for color in [
            [0; 3],
            [255; 3],
            [200, 30, 60],
            [10, 120, 250],
            [90, 91, 92],
        ] {
            assert_eq!(rgb(lab(color)), color);
        }
        // No screen can show this green, but one with the same lightness.
        let vivid = rgb([0.8, -0.4, 0.1]);
        assert!((lab(vivid)[0] - 0.8).abs() < 0.02, "{vivid:?}");
    }

    #[test]
    fn a_palette_has_the_colors_of_the_bird() {
        let red_and_gray = |x, _| {
            let [r, g, b] = if x < 10 {
                [200, 30, 40]
            } else {
                [120, 122, 118]
            };
            Rgba([r, g, b, if x < 90 { 255 } else { 0 }])
        };
        let palette = Palette::of(&RgbaImage::from_fn(100, 100, red_and_gray));
        assert_eq!(palette.shades.len(), 2);
        assert_eq!(rgb(palette.typical().unwrap()), [200, 30, 40]);
        let groups = palette.groups(5);
        assert_eq!(groups.len(), 2);
        assert!((groups.iter().map(|(_, share)| share).sum::<f32>() - 1.0).abs() < 1e-3);
        for ground in grounds(&palette, None) {
            assert!(ground.stands > 0.0);
        }
    }

    #[test]
    fn nothing_has_no_colors() {
        let palette = Palette::of(&RgbaImage::new(5, 5));
        assert!(palette.groups(3).is_empty() && palette.typical().is_none());
        best(&grounds(&palette, None));
    }
}
