//! How much fine detail a photo or a part of it has.
//!
//! Detail is what is lost when a photo is blurred once more, so the measure is the share of the
//! edge energy that survives a second blur. Two refinements make it useful on real photos. The
//! share is taken in the direction where it is highest, because motion blurs an edge in one
//! direction only. And noise, which looks like fine detail, is found in the flattest parts of the
//! region; while there is much of it the photo is also measured at half the size, where averaging
//! has removed most of it. evaluation/sharpness/blur-score/README.md has the evidence.

use image::RgbImage;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::geometry::PixelRect;

/// Gaussian weights from the center outwards: 1 px wide to calm the pixels, and 2 px to blur again.
const DENOISE: [f32; 4] = [0.399_050_3, 0.242_036_2, 0.054_005_6, 0.004_433];
const REBLUR: [f32; 7] = [
    0.199_675_6,
    0.176_213_1,
    0.121_109_4,
    0.064_825_2,
    0.027_023_2,
    0.008_773_1,
    0.002_218_2,
];
/// How far a measurement reaches: both blurs and the Sobel filter.
const MARGIN: usize = DENOISE.len() - 1 + REBLUR.len() - 1 + 1;

/// A tile and its margin fit in the cache of one core. A multiple of `BLOCK`.
const TILE: u32 = 256;
/// Side of the squares among which the flattest are looked for.
const BLOCK: usize = 8;

/// Above this `Edges::noise`, noise hides blur.
const NOISY: f64 = 0.03;
/// The flattest tenth of the blocks has about half the mean energy when there is only noise, and
/// less than 3% in most clean photos.
const EVEN: f64 = 0.35;
/// A region with a shorter side has too few blocks to tell noise from detail.
const SMALLEST: u32 = 32;

/// Surviving share of the sharpest photos, which defines a blur of 0.
const SHARPEST: f32 = 0.15;
/// The surviving share stops here, so that widths stay finite.
const FORMLESS: f32 = 0.9999;

/// A head is sharp from the first detail on, and blurred up to the second. In between, neither is clear enough to
/// be said. The third round of evaluation/sharpness chose the limits so that each word is right 95% of the time.
const SHARP: f32 = 20.0;
const BLURRED: f32 = 3.0;
/// In a head larger than this, in pixels, edges may be wider.
const USUAL_HEAD: f32 = 200.0;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Sharpness {
    /// 0 is sharp, 100 has no fine detail left. It refers to the photo at full size, relative to the
    /// edges that are there, in the direction that is most blurred, and noise does not lower it. In a
    /// large head it is lower, see `in_head`.
    pub blur: f32,
    /// How many blur widths fit across the region's short side: detail that survives resizing.
    pub resolved: f32,
    /// Short side of the region in pixels.
    pub pixels: u32,
    /// How fine the edges of a head are for its size, see `in_head`. `None` without a head.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<f32>,
}

/// From the most to the least telling about a photo's birds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Sharp,
    /// Neither clearly sharp nor clearly blurred, which is true of most heads. Only tables and JSON say so.
    Uncertain,
    Blurred,
    /// Too few pixels to tell.
    TooSmall,
    /// A bird without a visible head. People often find a bird blurred when branches or water in its
    /// box are sharp, and nothing here tells the two apart.
    NoHead,
}

impl std::fmt::Display for Verdict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Verdict::Sharp => "sharp",
            Verdict::Uncertain => "uncertain",
            Verdict::Blurred => "blurred",
            Verdict::TooSmall => "too small to judge",
            Verdict::NoHead => "no head to judge",
        })
    }
}

impl Sharpness {
    fn new(edge_width: Option<f32>, region: PixelRect) -> Self {
        let pixels = region.width.min(region.height);
        let width = edge_width.unwrap_or(f32::INFINITY);
        Self {
            blur: blur_of(width),
            resolved: pixels as f32 / width,
            pixels,
            detail: None,
        }
    }

    /// How wide the edges are in pixels, whatever `in_head` made of the blur. Infinite if there are none.
    pub fn edge(&self) -> f32 {
        self.pixels as f32 / self.resolved
    }

    /// How many edge widths fit side by side into `size` pixels, which is how much one can see of
    /// something that large.
    pub fn across(&self, size: f32) -> f32 {
        size / self.edge()
    }

    /// The same edges in a head of `size` pixels, the root of its box's area. In a head larger than 200
    /// pixels an edge may be a little wider before it looks soft, 1.19 times in one twice as
    /// large. So `blur` becomes that of a head of 200 pixels. For smaller heads the test did not show
    /// that the size counts. `detail` is the root of the size divided by the width of the edges, so a head
    /// four times as large may have edges twice as wide.
    pub fn in_head(self, size: f32) -> Self {
        let wider = (size / USUAL_HEAD).max(1.0).powf(0.25);
        Self {
            blur: blur_of(self.edge() / wider),
            detail: Some(size.sqrt() / self.edge()),
            ..self
        }
    }

    /// Meant for the middle of a head, after `in_head`. It goes by the detail and not by the blur, because the same
    /// edges look sharper in a larger head.
    pub fn verdict(&self) -> Verdict {
        match self.detail {
            _ if self.pixels < SMALLEST => Verdict::TooSmall,
            Some(detail) if detail >= SHARP => Verdict::Sharp,
            Some(detail) if detail <= BLURRED => Verdict::Blurred,
            _ => Verdict::Uncertain,
        }
    }
}

/// A head with at least the first detail is sharp, and one with at most the second is blurred.
pub const LIMITS: [f32; 2] = [SHARP, BLURRED];

/// From the width of the edges in pixels
fn blur_of(edge: f32) -> f32 {
    // An edge of width w grows to √(w² + 2²), so this is w / √(w² + 2²).
    let surviving = 1.0 / (2.0 / edge).hypot(1.0);
    100.0 * ((surviving - SHARPEST) / (1.0 - SHARPEST)).clamp(0.0, 1.0)
}

/// Measures a region of a photo, or all of it. `None` when the region has no pixels. A region without
/// edges, or with nothing but noise, has a blur of 100.
pub fn measure(pixels: &RgbImage, region: Option<PixelRect>) -> Option<Sharpness> {
    let region = overlap(region.unwrap_or(whole(pixels)), whole(pixels))?;
    Some(Sharpness::new(edge_width(pixels, region), region))
}

fn whole(pixels: &RgbImage) -> PixelRect {
    PixelRect {
        x: 0,
        y: 0,
        width: pixels.width(),
        height: pixels.height(),
    }
}

fn overlap(a: PixelRect, b: PixelRect) -> Option<PixelRect> {
    let (x, y) = (a.x.max(b.x), a.y.max(b.y));
    let right = (a.x.saturating_add(a.width)).min(b.x.saturating_add(b.width));
    let bottom = (a.y.saturating_add(a.height)).min(b.y.saturating_add(b.height));
    (right > x && bottom > y).then(|| PixelRect {
        x,
        y,
        width: right - x,
        height: bottom - y,
    })
}

/// The pixels of a photo made `factor` times smaller that lie inside `region`.
fn shrunk(region: PixelRect, factor: u32) -> PixelRect {
    let (x, y) = (region.x.div_ceil(factor), region.y.div_ceil(factor));
    PixelRect {
        x,
        y,
        width: ((region.x + region.width) / factor).saturating_sub(x),
        height: ((region.y + region.height) / factor).saturating_sub(y),
    }
}

/// How wide the region's edges are, in pixels, with the denoising blur included. `None` if there
/// are no edges.
///
/// Noise makes edges look narrower, never wider. So the widest estimate counts, from full size down
/// to the first size at which there is little noise.
fn edge_width(pixels: &RgbImage, region: PixelRect) -> Option<f32> {
    let mut widest = 0f32;
    let mut only_noise = true;
    for factor in (0..).map(|halvings| 1u32 << halvings) {
        let small = shrunk(region, factor);
        if factor > 1 && small.width.min(small.height) < SMALLEST {
            break;
        }
        let Some(edges) = Edges::of(pixels, small, factor) else {
            break;
        };
        // For an edge of width w, which grows to √(w² + 2²), the share is w / √(w² + 2²).
        let share = edges.surviving.min(FORMLESS);
        let width_squared = 4.0 * share * share / (1.0 - share * share);
        // The denoising blur of 1 px was applied to the small photo.
        let factor = factor as f32;
        widest = widest.max(
            (factor * factor * (width_squared - 1.0) + 1.0)
                .max(0.0)
                .sqrt(),
        );
        only_noise &= edges.only_noise;
        if edges.noise <= NOISY && !edges.only_noise {
            break;
        }
    }
    (!only_noise).then_some(widest)
}

struct Edges {
    /// Share of the energy that survives a second blur, in the direction where it is highest.
    surviving: f32,
    /// By how much a second blur lowers the energy of the flattest tenth of the blocks, relative to
    /// the mean. It does so if they hold noise, but not if they hold the texture of plumage.
    noise: f64,
    only_noise: bool,
}

impl Edges {
    /// `area` is in pixels of the photo made `factor` times smaller.
    fn of(pixels: &RgbImage, area: PixelRect, factor: u32) -> Option<Self> {
        let across = area.width.div_ceil(TILE);
        let tiles: Vec<_> = (0..across * area.height.div_ceil(TILE))
            .into_par_iter()
            .map(|i| {
                let tile = PixelRect {
                    x: area.x + i % across * TILE,
                    y: area.y + i / across * TILE,
                    width: TILE,
                    height: TILE,
                };
                let tile = overlap(tile, area).expect("tiles cover the area");
                tile_energies(pixels, tile, factor)
            })
            .collect();
        // Added up in order, so that the result does not depend on the threads.
        let mut before = Energy::default();
        let mut after = Energy::default();
        let mut blocks = Vec::new();
        for tile in tiles {
            before.add(&tile.before);
            after.add(&tile.after);
            blocks.extend(tile.blocks);
        }
        if before.total() <= 0.0 {
            return None;
        }
        let energy = before.total() / before.pixels;
        let (mut flattest, mut noise) = (0.0, 0.0);
        if blocks.len() * BLOCK * BLOCK >= (SMALLEST * SMALLEST) as usize {
            let tenth = blocks.len() / 10;
            blocks.select_nth_unstable_by(tenth, |a, b| a.0.total_cmp(&b.0));
            let mean = |energy: fn(&(f64, f64)) -> f64| {
                blocks[..tenth].iter().map(energy).sum::<f64>() / tenth as f64
            };
            flattest = mean(|block| block.0) / energy;
            noise = flattest - mean(|block| block.1) / (after.total() / after.pixels);
        }
        Some(Self {
            surviving: highest_ratio(&after, &before) as f32,
            noise,
            only_noise: flattest > EVEN,
        })
    }
}

/// Sums of products of the horizontal and vertical gradient, which give the energy in any direction.
#[derive(Default, Clone, Copy)]
struct Energy {
    xx: f64,
    yy: f64,
    xy: f64,
    /// How many were summed.
    pixels: f64,
}

impl Energy {
    fn total(&self) -> f64 {
        self.xx + self.yy
    }

    fn add(&mut self, other: &Energy) {
        self.xx += other.xx;
        self.yy += other.yy;
        self.xy += other.xy;
        self.pixels += other.pixels;
    }

    /// Some energy shared between all directions, so that one with hardly any edges cannot decide.
    fn evened(&self) -> Self {
        let share = 0.02 * self.total();
        Self {
            xx: self.xx + share,
            yy: self.yy + share,
            ..*self
        }
    }
}

/// The highest value over all directions of `a`'s energy over `b`'s: the larger eigenvalue of b⁻¹a.
fn highest_ratio(a: &Energy, b: &Energy) -> f64 {
    let (a, b) = (a.evened(), b.evened());
    let determinant = b.xx * b.yy - b.xy * b.xy;
    let mean = (a.xx * b.yy + a.yy * b.xx - 2.0 * a.xy * b.xy) / (2.0 * determinant);
    let product = (a.xx * a.yy - a.xy * a.xy) / determinant;
    mean + (mean * mean - product).max(0.0).sqrt()
}

struct Tile {
    before: Energy,
    /// After the second blur
    after: Energy,
    /// Mean energy, before and after, of each block that can show noise.
    blocks: Vec<(f64, f64)>,
}

fn tile_energies(pixels: &RgbImage, tile: PixelRect, factor: u32) -> Tile {
    let fine = Patch::read(pixels, tile, factor).blurred(&DENOISE);
    let coarse = fine.blurred(&REBLUR);
    let width = tile.width as usize;
    let sum = |blocks: &[Energy]| {
        let mut sum = Energy::default();
        blocks.iter().for_each(|block| sum.add(block));
        sum
    };
    let (before, after) = (fine.block_energies(width), coarse.block_energies(width));
    // Where the photo is blown out or black, its noise is cut off too.
    let inset = MARGIN + 1 - DENOISE.len() + BLOCK / 2;
    let across = width.div_ceil(BLOCK);
    let shows_noise = |i: usize| {
        let (x, y) = (i % across * BLOCK + inset, i / across * BLOCK + inset);
        (5.0..=250.0).contains(&fine.values[y * fine.width + x])
    };
    let blocks = before.iter().zip(&after).enumerate();
    Tile {
        before: sum(&before),
        after: sum(&after),
        blocks: blocks
            .filter(|(i, (a, _))| a.pixels >= (BLOCK * BLOCK / 2) as f64 && shows_noise(*i))
            .map(|(_, (a, b))| (a.total() / a.pixels, b.total() / b.pixels))
            .collect(),
    }
}

struct Patch {
    width: usize,
    values: Vec<f32>,
}

impl Patch {
    /// The brightness of each pixel of `area` and a margin round it, from a photo made `factor` times
    /// smaller by averaging. Beyond the photo its outermost pixels are repeated.
    fn read(photo: &RgbImage, area: PixelRect, factor: u32) -> Self {
        let luma = |p: &[u8; 3]| {
            0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2])
        };
        let factor = factor as usize;
        let photo_width = photo.width() as usize;
        let (columns, rows) = (photo_width / factor, photo.height() as usize / factor);
        let (x, y) = (area.x as usize, area.y as usize);
        let width = area.width as usize + 2 * MARGIN;
        let height = area.height as usize + 2 * MARGIN;
        // The part of a row that lies in the photo
        let first = MARGIN.saturating_sub(x);
        let last = width.min(columns + MARGIN - x);
        let start = x + first - MARGIN;

        let mut values = vec![0.0; width * height];
        let mut full_size = vec![0.0; (last - first) * factor];
        for (row, out) in values.chunks_exact_mut(width).enumerate() {
            let row = (y + row).saturating_sub(MARGIN).min(rows - 1);
            for line in row * factor..(row + 1) * factor {
                let line = &photo.as_raw()[(line * photo_width + start * factor) * 3..];
                for (out, pixel) in full_size.iter_mut().zip(line.as_chunks().0) {
                    *out = luma(pixel);
                }
                let out = &mut out[first..last];
                if factor == 1 {
                    out.copy_from_slice(&full_size);
                } else {
                    for (out, group) in out.iter_mut().zip(full_size.chunks_exact(factor)) {
                        *out += group.iter().sum::<f32>();
                    }
                }
            }
            let (left, right) = (out[first], out[last - 1]);
            out[..first].fill(left);
            out[last..].fill(right);
            if factor > 1 {
                let share = 1.0 / (factor * factor) as f32;
                out.iter_mut().for_each(|v| *v *= share);
            }
        }
        Self { width, values }
    }

    /// Convolved with a symmetric kernel in both directions. Without padding, so it is smaller on
    /// every side by the kernel's reach.
    fn blurred(&self, half_kernel: &[f32]) -> Self {
        let reach = half_kernel.len() - 1;
        let width = self.width - 2 * reach;
        let height = self.values.len() / self.width - 2 * reach;
        let mut across = vec![0.0; width * (height + 2 * reach)];
        for (out, row) in across
            .chunks_exact_mut(width)
            .zip(self.values.chunks_exact(self.width))
        {
            convolve(out, half_kernel, |tap| &row[tap..tap + width]);
        }
        let mut values = vec![0.0; width * height];
        for (y, out) in values.chunks_exact_mut(width).enumerate() {
            convolve(out, half_kernel, |tap| {
                &across[(y + tap) * width..][..width]
            });
        }
        Self { width, values }
    }

    /// Squared Sobel gradients, summed over the blocks of an area `width` wide. This patch has a margin
    /// round it.
    fn block_energies(&self, width: usize) -> Vec<Energy> {
        let inset = (self.width - width) / 2 - 1;
        let height = self.values.len() / self.width - 2 * (inset + 1);
        let row = |y: usize| &self.values[(y + inset) * self.width + inset..][..width + 2];
        let mut energies = Vec::new();
        for top in (0..height).step_by(BLOCK) {
            let lines = top..height.min(top + BLOCK);
            // Summed down each column first: the compiler makes vector instructions of that.
            let mut sums = [(); 3].map(|()| vec![0f32; width]);
            let [xx, yy, xy] = sums.each_mut().map(|column| &mut column[..width]);
            for y in lines.clone() {
                let (above, here, below) = (row(y), row(y + 1), row(y + 2));
                for i in 0..width {
                    let gx = above[i + 2] - above[i] + below[i + 2] - below[i]
                        + 2.0 * (here[i + 2] - here[i]);
                    let gy = below[i] - above[i] + below[i + 2] - above[i + 2]
                        + 2.0 * (below[i + 1] - above[i + 1]);
                    xx[i] += gx * gx;
                    yy[i] += gy * gy;
                    xy[i] += gx * gy;
                }
            }
            for left in (0..width).step_by(BLOCK) {
                let columns = left..width.min(left + BLOCK);
                let [xx, yy, xy] = sums
                    .each_ref()
                    .map(|sums| f64::from(sums[columns.clone()].iter().sum::<f32>()));
                let pixels = (lines.len() * columns.len()) as f64;
                energies.push(Energy { xx, yy, xy, pixels });
            }
        }
        energies
    }
}

/// `at` gives the input shifted by each tap of the kernel.
fn convolve<'a>(out: &mut [f32], half_kernel: &[f32], at: impl Fn(usize) -> &'a [f32]) {
    let reach = half_kernel.len() - 1;
    for (out, v) in out.iter_mut().zip(at(reach)) {
        *out = half_kernel[0] * v;
    }
    for (offset, weight) in half_kernel.iter().enumerate().skip(1) {
        let (before, after) = (at(reach - offset), at(reach + offset));
        for ((out, a), b) in out.iter_mut().zip(before).zip(after) {
            *out += weight * (a + b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::imageops::{blur, resize, FilterType};
    use image::Rgb;

    /// Repeatable random numbers from 0 to 1.
    struct Random(u32);

    impl Random {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (self.0 >> 8) as f32 / (1 << 24) as f32
        }
    }

    /// Discs of many sizes and grays that hide each other, with sharp edges in all directions.
    fn scene(width: u32, height: u32) -> RgbImage {
        let mut random = Random(1);
        let mut photo = RgbImage::from_pixel(width, height, Rgb([90; 3]));
        for _ in 0..width * height / 150 {
            let (x, y) = (random.next() * width as f32, random.next() * height as f32);
            let radius = 2.0 + 20.0 * random.next().powi(4);
            let grey = Rgb([(40.0 + 170.0 * random.next()) as u8; 3]);
            let range =
                |at: f32, end| (at - radius).max(0.0) as u32..((at + radius) as u32 + 1).min(end);
            for (px, py) in range(x, width).flat_map(|px| range(y, height).map(move |py| (px, py)))
            {
                if (px as f32 - x).hypot(py as f32 - y) < radius {
                    photo.put_pixel(px, py, grey);
                }
            }
        }
        photo
    }

    fn with_noise(photo: &RgbImage, sd: f32) -> RgbImage {
        let mut random = Random(2);
        let mut noisy = photo.clone();
        for pixel in noisy.pixels_mut() {
            // The sum of 12 has a standard deviation of 1.
            let noise = (0..12).map(|_| random.next()).sum::<f32>() - 6.0;
            pixel.0 = pixel.0.map(|v| (f32::from(v) + sd * noise).round() as u8);
        }
        noisy
    }

    fn example(name: &str) -> RgbImage {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        image::open(path.join(name)).unwrap().to_rgb8()
    }

    fn all(photo: &RgbImage) -> Sharpness {
        measure(photo, None).unwrap()
    }

    /// Limits for the blur of photos that everybody would call sharp or blurred
    const LOW: f32 = 43.0;
    const HIGH: f32 = 63.0;

    fn rect(x: u32, y: u32, width: u32, height: u32) -> PixelRect {
        PixelRect {
            x,
            y,
            width,
            height,
        }
    }

    #[test]
    fn more_blur_scores_higher() {
        let photo = scene(200, 160);
        let mut last = all(&photo);
        assert!(last.blur < LOW, "{last:?}");
        for sigma in [1.0, 2.0, 4.0, 8.0] {
            let next = all(&blur(&photo, sigma));
            assert!(next.blur > last.blur + 5.0, "{sigma}: {last:?} {next:?}");
            assert!(next.resolved < last.resolved / 1.3);
            last = next;
        }
        assert!(last.blur > HIGH, "{last:?}");
    }

    #[test]
    fn agrees_with_the_python_reference() {
        let photo = example("example.jpg");
        // uv run evaluation/sharpness/blur-score/regions.py --photo example.jpg [--box 790 380 170 90]
        for (region, blur, resolved) in [
            (None, 23.73, 1277.6),
            (Some(rect(790, 380, 170, 90)), 42.77, 75.2),
        ] {
            let found = measure(&photo, region).unwrap();
            // Decoders of JPEG differ a little.
            assert!((found.blur - blur).abs() < 0.3, "{found:?}");
            assert!((found.resolved / resolved - 1.0).abs() < 0.01, "{found:?}");
        }
    }

    #[test]
    fn noise_does_not_hide_blur() {
        let photo = scene(280, 280);
        let sharp = all(&with_noise(&photo, 10.0));
        assert!(sharp.blur < LOW, "{sharp:?}");
        let clean = all(&blur(&photo, 6.0));
        let noisy = all(&with_noise(&blur(&photo, 6.0), 10.0));
        assert!((noisy.blur - clean.blur).abs() < 8.0, "{clean:?} {noisy:?}");
        assert!(noisy.blur > HIGH, "{noisy:?}");
    }

    #[test]
    fn motion_in_one_direction_is_blur() {
        let photo = scene(200, 160);
        let moved = RgbImage::from_fn(200, 160, |x, y| {
            let path = (x..x + 12).map(|x| u32::from(photo.get_pixel(x.min(199), y)[0]));
            Rgb([(path.sum::<u32>() / 12) as u8; 3])
        });
        let moved = all(&moved);
        assert!(moved.blur > all(&photo).blur + 20.0, "{moved:?}");
        assert!(moved.blur > LOW, "{moved:?}");
    }

    #[test]
    fn a_direction_without_edges_does_not_decide() {
        let stripes = RgbImage::from_fn(100, 100, |x, _| {
            Rgb([if x / 25 % 2 == 0 { 60 } else { 180 }; 3])
        });
        assert!(all(&stripes).blur < LOW, "{:?}", all(&stripes));
    }

    #[test]
    fn the_blur_of_a_large_head_is_that_of_a_usual_one() {
        let head = all(&blur(&scene(200, 160), 1.0));
        for size in [50.0, 200.0] {
            assert!((head.in_head(size).blur - head.blur).abs() < 0.01);
        }
        let large = head.in_head(3200.0); // 16 times as large, so edges may be twice as wide
        assert_eq!((large.resolved, large.pixels), (head.resolved, head.pixels));
        let narrow = Sharpness::new(Some(head.edge() / 2.0), whole(&scene(200, 160)));
        assert!((large.blur - narrow.blur).abs() < 0.01, "{large:?}");
    }

    #[test]
    fn the_words_change_where_the_readme_says() {
        let head = |edge| Sharpness::new(Some(edge), rect(0, 0, 60, 60)).in_head(100.0);
        for (edge, detail, word) in [
            (0.5, 20.0, Verdict::Sharp),
            (0.51, 19.6, Verdict::Uncertain),
            (3.3, 3.03, Verdict::Uncertain),
            (3.334, 3.0, Verdict::Blurred),
        ] {
            let head = head(edge);
            assert_eq!(head.verdict(), word, "{head:?}");
            assert!((head.detail.unwrap() - detail).abs() < 0.01, "{head:?}");
        }
        // The same edges are sharp in a head four times as large as one where they are not.
        let words = [100.0, 400.0].map(|size| head(1.0).in_head(size).verdict());
        assert_eq!(words, [Verdict::Uncertain, Verdict::Sharp]);
        let unknown = Sharpness::new(Some(0.5), rect(0, 0, 60, 60));
        assert_eq!(unknown.verdict(), Verdict::Uncertain);
        let shapeless = Sharpness::new(None, rect(0, 0, 60, 60)).in_head(900.0);
        assert_eq!(
            (shapeless.verdict(), shapeless.blur),
            (Verdict::Blurred, 100.0)
        );
        let small = Sharpness::new(Some(1.0), rect(0, 0, 31, 60));
        assert_eq!(small.verdict(), Verdict::TooSmall);
    }

    #[test]
    fn half_the_size_resolves_as_much() {
        let photo = blur(&scene(400, 320), 5.0);
        let half = resize(&photo, 200, 160, FilterType::Triangle);
        let (full, half) = (all(&photo), all(&half));
        assert!(
            (full.resolved / half.resolved - 1.0).abs() < 0.1,
            "{full:?} {half:?}"
        );
        assert!(full.blur > half.blur + 5.0);
    }

    #[test]
    fn only_the_region_counts() {
        // A blurred photo with a sharp part, which touches the photo's corner.
        let sharp = scene(320, 280);
        let mut photo = blur(&sharp, 5.0);
        let part = rect(200, 180, 120, 100);
        for (x, y, pixel) in photo.enumerate_pixels_mut() {
            if x >= part.x - 10 && y >= part.y - 10 {
                *pixel = *sharp.get_pixel(x, y);
            }
        }
        let found = measure(&photo, Some(part));
        assert_eq!(found, measure(&sharp, Some(part)));
        assert_eq!(found, measure(&photo, Some(rect(200, 180, 500, 500))));
        assert_eq!(found.unwrap().pixels, 100);
        assert!(all(&photo).blur > found.unwrap().blur + 10.0);
    }

    #[test]
    fn a_white_sky_does_not_hide_noise() {
        // A blurred bird in a noisy photo. The sky round it is blown out, so it shows no noise.
        let mut bird = scene(300, 300);
        for (x, y, pixel) in bird.enumerate_pixels_mut() {
            if (x as f32 - 150.0).hypot(y as f32 - 150.0) > 80.0 {
                *pixel = Rgb([255; 3]);
            }
        }
        let blurred = blur(&bird, 6.0);
        let mut photo = with_noise(&blurred, 10.0);
        for (pixel, clean) in photo.pixels_mut().zip(blurred.pixels()) {
            if clean[0] > 250 {
                *pixel = Rgb([255; 3]);
            }
        }
        assert!(all(&photo).blur > HIGH, "{:?}", all(&photo));
    }

    #[test]
    fn texture_is_not_noise() {
        // Without a flat spot, but in focus
        let plumage = rect(848, 636, 160, 160);
        let found = measure(&example("example-2-birds.jpg"), Some(plumage)).unwrap();
        assert!(found.blur < LOW, "{found:?}");
    }

    #[test]
    fn regions_without_pixels_are_none() {
        let photo = scene(60, 60);
        let huge = rect(20, 20, u32::MAX, u32::MAX);
        assert_eq!(measure(&photo, Some(huge)).unwrap().pixels, 40);
        assert_eq!(measure(&photo, Some(rect(u32::MAX, 0, 9, 9))), None);
        assert_eq!(measure(&photo, Some(rect(60, 0, 10, 10))), None);
        assert_eq!(measure(&photo, Some(rect(0, 0, 0, 10))), None);
        assert_eq!(measure(&RgbImage::new(0, 0), None), None);
    }

    #[test]
    fn small_regions_are_measured_but_not_judged() {
        let photo = scene(60, 60);
        for side in [1, 2, 7, 31] {
            let found = measure(&photo, Some(rect(20, 20, side, 40))).unwrap();
            assert!((0.0..=100.0).contains(&found.blur) && found.resolved.is_finite());
            assert_eq!(found.verdict(), Verdict::TooSmall);
        }
    }

    #[test]
    fn nothing_but_noise_is_not_sharp() {
        let grey = RgbImage::from_pixel(120, 120, Rgb([120; 3]));
        for photo in [with_noise(&grey, 6.0), grey] {
            let found = all(&photo);
            assert_eq!((found.blur, found.resolved), (100.0, 0.0));
            assert_eq!(found.in_head(120.0).verdict(), Verdict::Blurred);
        }
    }

    #[test]
    fn threads_do_not_change_the_result() {
        let photo = with_noise(&scene(600, 520), 8.0);
        let with = |threads| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
            pool.build().unwrap().install(|| all(&photo))
        };
        assert_eq!(with(1), with(3));
    }
}
