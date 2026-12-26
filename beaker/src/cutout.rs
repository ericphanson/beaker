//! Masks: which pixels belong to a bird.

use anyhow::{anyhow, ensure, Context, Result};
use fast_image_resize::images::TypedImage;
use fast_image_resize::pixels::F32;
use fast_image_resize::{FilterType, ResizeAlg, ResizeOptions, Resizer};
use image::{GrayImage, Luma, Rgb, RgbImage, Rgba, RgbaImage};
use imageproc::region_labelling::{connected_components, Connectivity};
use ndarray::{Array2, ArrayView2, Axis, Ix4};
use rayon::prelude::*;

use crate::geometry::{BBox, PixelRect};
use crate::session::{image_input, Model};

/// Room round a bird, as a share of its longer side. The model needs some background to tell the bird
/// from it, and a detected box can miss the tip of a wing.
const MARGIN: f32 = 0.25;

/// What the model gives below the first value is background, and above the second it is subject.
/// It leaves a faint haze on backgrounds, and sees a little through some birds.
const LEVELS: (f32, f32) = (0.05, 0.95);

/// A view in which the model gives nothing above this shows no subject.
const SUBJECT: f32 = 0.5;

/// Opacity that counts as part of the subject for `Mask::bounds`: a tenth can hardly be seen.
pub const VISIBLE: u8 = 25;

/// Which pixels belong to the subject: 0 is background, 255 is subject. As large as the photo.
#[derive(Debug, Clone)]
pub struct Mask {
    pub alpha: GrayImage,
    /// Highest value the model gave, 0 to 1. Below 0.5 it saw no subject, and `alpha` is empty.
    pub peak: f32,
}

pub struct Cutter {
    pub model: Model,
    size: (usize, usize),
    mean: [f32; 3],
    sd: [f32; 3],
}

impl Cutter {
    /// Takes ISNet, or any model that says in its metadata how it wants its pixels: `beaker.mean`
    /// and `beaker.sd`, each three numbers with commas between them.
    pub fn new(model: Model) -> Result<Self> {
        ensure!(
            model.output_ranks().first() == Some(&4),
            "{} does not make masks",
            model.run.name
        );
        let size = model.input_size().unwrap_or((1024, 1024));
        let channels = |key: &str, isnet: f32| match model.metadata(key) {
            Some(text) => three_numbers(&text).with_context(|| format!("the model's {key}")),
            None => Ok([isnet; 3]),
        };
        let mean = channels("beaker.mean", 0.5)?;
        let sd = channels("beaker.sd", 1.0)?;
        Ok(Self {
            model,
            size,
            mean,
            sd,
        })
    }

    /// The mask of the birds in `regions` (each looked at on its own, and joined), or of the main
    /// subject of the whole photo when there are none.
    pub fn mask(&mut self, pixels: &RgbImage, regions: &[PixelRect]) -> Result<Mask> {
        let (width, height) = pixels.dimensions();
        let mut mask = Mask {
            alpha: GrayImage::new(width, height),
            peak: 0.0,
        };
        if regions.is_empty() {
            let whole = PixelRect {
                x: 0,
                y: 0,
                width,
                height,
            };
            let opacity = self.look(pixels, whole)?;
            mask.join(whole, opacity.view())?;
        }
        for region in regions {
            let Some(view) = with_margin(region, width, height) else {
                continue;
            };
            let mut opacity = self.look(pixels, view)?;
            remove_strangers(&mut opacity, region, view);
            mask.join(view, opacity.view())?;
        }
        Ok(mask)
    }

    /// How much of the subject the model sees in each part of `view`, 0 to 1.
    fn look(&mut self, pixels: &RgbImage, view: PixelRect) -> Result<Array2<f32>> {
        let input = image_input(pixels, Some(view), self.size, self.mean, self.sd)?;
        let output = self.model.infer(input, None)?.into_iter().next();
        let map = output.context("the cutout model gave no output")?;
        let map = map
            .into_dimensionality::<Ix4>()
            .context("the cutout model must give [1, 1, height, width]")?;
        ensure!(
            map.dim().1 == 1 && map.iter().all(|value| (-0.01..=1.01).contains(value)),
            "the cutout model must give one opacity from 0 to 1 for each pixel"
        );
        Ok(map.index_axis_move(Axis(0), 0).index_axis_move(Axis(0), 0))
    }
}

fn three_numbers(text: &str) -> Result<[f32; 3]> {
    let numbers: Vec<f32> = text
        .split(',')
        .map(|number| number.trim().parse())
        .collect::<Result<_, _>>()?;
    numbers
        .try_into()
        .map_err(|_| anyhow!("expected three numbers, got {text:?}"))
}

fn with_margin(region: &PixelRect, width: u32, height: u32) -> Option<PixelRect> {
    BBox::new(
        region.x as f32,
        region.y as f32,
        (region.x + region.width) as f32,
        (region.y + region.height) as f32,
    )
    .padded(MARGIN)
    .pixels(width, height)
}

/// Clears what stands apart from the bird in `region`, such as half of a neighbour at the border of
/// the view. Pieces that lie mostly in the region stay: a branch may cut a bird in two.
fn remove_strangers(opacity: &mut Array2<f32>, region: &PixelRect, view: PixelRect) {
    let (rows, columns) = opacity.dim();
    let seen = GrayImage::from_fn(columns as u32, rows as u32, |x, y| {
        Luma([u8::from(opacity[[y as usize, x as usize]] > LEVELS.0)])
    });
    let pieces = connected_components(&seen, Connectivity::Eight, Luma([0]));
    let in_region = |x: u32, y: u32| {
        let x = view.x + (u64::from(x) * u64::from(view.width) / columns as u64) as u32;
        let y = view.y + (u64::from(y) * u64::from(view.height) / rows as u64) as u32;
        (region.x..region.x + region.width).contains(&x)
            && (region.y..region.y + region.height).contains(&y)
    };
    let count = pieces.iter().max().map_or(0, |last| *last as usize + 1);
    let (mut inside, mut size) = (vec![0_u32; count], vec![0_u32; count]);
    for (x, y, piece) in pieces.enumerate_pixels() {
        size[piece.0[0] as usize] += 1;
        inside[piece.0[0] as usize] += u32::from(in_region(x, y));
    }
    let bird = (1..count)
        .filter(|piece| inside[*piece] > 0)
        .max_by_key(|piece| inside[*piece]);
    for ((y, x), value) in opacity.indexed_iter_mut() {
        let piece = pieces.get_pixel(x as u32, y as u32).0[0] as usize;
        if Some(piece) != bird && inside[piece] * 2 < size[piece] {
            *value = 0.0;
        }
    }
}

impl Mask {
    /// Adds what the model saw in `view`; where views overlap, the higher opacity stays. A view
    /// without a subject adds nothing, or it would leave a ghost beside the other birds.
    fn join(&mut self, view: PixelRect, opacity: ArrayView2<f32>) -> Result<()> {
        let peak = opacity.iter().copied().fold(0.0, f32::max);
        self.peak = self.peak.max(peak.min(1.0));
        if peak < SUBJECT {
            return Ok(());
        }
        let opacity = enlarge(opacity, view.width, view.height)?;
        let (dark, light) = LEVELS;
        let stride = self.alpha.width() as usize;
        self.alpha
            .par_chunks_mut(stride)
            .skip(view.y as usize)
            .zip(opacity.par_chunks(view.width as usize))
            .for_each(|(row, seen)| {
                for (alpha, seen) in row[view.x as usize..].iter_mut().zip(seen) {
                    let share = (seen.0 - dark) / (light - dark);
                    *alpha = (*alpha).max((share * 255.0).round() as u8);
                }
            });
        Ok(())
    }

    /// The smallest rectangle round the subject.
    pub fn bounds(&self) -> Option<PixelRect> {
        let visible = |alpha: &u8| *alpha >= VISIBLE;
        let rows = self.alpha.par_chunks(self.alpha.width().max(1) as usize);
        let (left, right, top, bottom) = rows
            .enumerate()
            .filter_map(|(y, row)| {
                let left = row.iter().position(visible)?;
                let right = row.iter().rposition(visible)?;
                Some((left, right, y, y))
            })
            .reduce_with(|a, b| (a.0.min(b.0), a.1.max(b.1), a.2.min(b.2), a.3.max(b.3)))?;
        Some(PixelRect {
            x: left as u32,
            y: top as u32,
            width: (right - left + 1) as u32,
            height: (bottom - top + 1) as u32,
        })
    }
}

/// Resizes before rounding to 8 bits, so that a mask made much larger has no steps along its edge.
fn enlarge(map: ArrayView2<f32>, width: u32, height: u32) -> Result<Vec<F32>> {
    let (rows, columns) = map.dim();
    let map = map.iter().copied().map(F32::new).collect();
    let map = TypedImage::from_pixels(columns as u32, rows as u32, map)?;
    let mut large = vec![F32::new(0.0); width as usize * height as usize];
    let mut target = TypedImage::from_pixels_slice(width, height, &mut large)?;
    let smooth = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::CatmullRom));
    Resizer::new().resize_typed(&map, &mut target, &smooth)?;
    Ok(large)
}

/// The subject alone, with clean colours along its edge and nothing hidden under clear pixels.
///
/// A pixel on the edge shows a mix of subject and background. Both colours are estimated twice, as
/// in Forte's "Approximate Fast Foreground Colour Estimation" (2021): from averages over a wide
/// neighbourhood, and then from those first estimates close by.
pub fn cut(pixels: &RgbImage, mask: &GrayImage) -> RgbaImage {
    assert_eq!(pixels.dimensions(), mask.dimensions());
    let mut cutout = RgbaImage::new(pixels.width(), pixels.height());
    let wide = wide_averages(pixels, mask);
    cutout.par_enumerate_pixels_mut().for_each(|(x, y, out)| {
        let alpha = mask.get_pixel(x, y).0[0];
        let [r, g, b] = match alpha {
            0 => return,
            255 => pixels.get_pixel(x, y).0,
            _ => subject_color(pixels, mask, &wide, x, y),
        };
        *out = Rgba([r, g, b, alpha]);
    });
    cutout
}

/// The subject on a plain background.
pub fn on_background(cutout: &RgbaImage, color: [u8; 3]) -> RgbImage {
    let mut flat = RgbImage::new(cutout.width(), cutout.height());
    flat.par_enumerate_pixels_mut().for_each(|(x, y, out)| {
        let [r, g, b, alpha] = cutout.get_pixel(x, y).0;
        let share = f32::from(alpha) / 255.0;
        *out = Rgb(mix([r, g, b].map(f32::from), color.map(f32::from), share)
            .map(|value| value.round() as u8));
    });
    flat
}

/// Side of the blocks that the wide averages are made of.
const BLOCK: u32 = 8;
/// Blocks in each direction that a wide average takes in: 44 pixels, wider than most soft edges.
const REACH: u32 = 5;
/// Where the second estimate looks: skipping every other pixel costs no accuracy.
const NEAR: [i64; 5] = [-4, -2, 0, 2, 4];

type Color = [f32; 3];

/// Likely colours of the subject and of the background.
type Pair = (Color, Color);

/// A weighted sum of colours, and the sum of the weights.
#[derive(Clone, Copy, Default)]
struct Sum([f32; 4]);

impl Sum {
    fn add(&mut self, [r, g, b]: Color, weight: f32) {
        self.merge(Sum([r * weight, g * weight, b * weight, weight]));
    }

    fn merge(&mut self, other: Sum) {
        for (total, value) in self.0.iter_mut().zip(other.0) {
            *total += value;
        }
    }

    fn average(self) -> Color {
        let [r, g, b, weight] = self.0;
        [r, g, b].map(|sum| sum / weight.max(1e-6))
    }
}

/// The colours round each block of the photo, block rows from the top.
fn wide_averages(pixels: &RgbImage, mask: &GrayImage) -> Vec<Pair> {
    let (width, height) = pixels.dimensions();
    let (columns, rows) = (width.div_ceil(BLOCK), height.div_ceil(BLOCK));
    let place = |index: usize| (index as u32 % columns, index as u32 / columns);
    let blocks: Vec<(Sum, Sum)> = (0..columns as usize * rows as usize)
        .into_par_iter()
        .map(|index| {
            let (column, row) = place(index);
            let (left, top) = (column * BLOCK, row * BLOCK);
            let mut sums = (Sum::default(), Sum::default());
            for y in top..(top + BLOCK).min(height) {
                for x in left..(left + BLOCK).min(width) {
                    let (color, alpha) = look(pixels, mask, x, y);
                    // Squared, so that pure pixels count for more than mixed ones.
                    sums.0.add(color, alpha * alpha);
                    sums.1.add(color, (1.0 - alpha) * (1.0 - alpha));
                }
            }
            sums
        })
        .collect();
    (0..blocks.len())
        .into_par_iter()
        .map(|index| {
            let (column, row) = place(index);
            let mut sums = (Sum::default(), Sum::default());
            for y in row.saturating_sub(REACH)..(row + REACH + 1).min(rows) {
                for x in column.saturating_sub(REACH)..(column + REACH + 1).min(columns) {
                    let block = blocks[(y * columns + x) as usize];
                    sums.0.merge(block.0);
                    sums.1.merge(block.1);
                }
            }
            (sums.0.average(), sums.1.average())
        })
        .collect()
}

fn subject_color(pixels: &RgbImage, mask: &GrayImage, wide: &[Pair], x: u32, y: u32) -> [u8; 3] {
    let (width, height) = pixels.dimensions();
    let mut sums = (Sum::default(), Sum::default());
    for dy in NEAR {
        for dx in NEAR {
            let x = (i64::from(x) + dx).clamp(0, i64::from(width) - 1) as u32;
            let y = (i64::from(y) + dy).clamp(0, i64::from(height) - 1) as u32;
            let block = y / BLOCK * width.div_ceil(BLOCK) + x / BLOCK;
            let (color, alpha) = look(pixels, mask, x, y);
            let (subject, background) = unmix(color, alpha, wide[block as usize]);
            sums.0.add(subject, alpha);
            sums.1.add(background, 1.0 - alpha);
        }
    }
    let (color, alpha) = look(pixels, mask, x, y);
    let (subject, _) = unmix(color, alpha, (sums.0.average(), sums.1.average()));
    subject.map(|value| value.round() as u8)
}

fn look(pixels: &RgbImage, mask: &GrayImage, x: u32, y: u32) -> (Color, f32) {
    let color = pixels.get_pixel(x, y).0.map(f32::from);
    (color, f32::from(mask.get_pixel(x, y).0[0]) / 255.0)
}

fn mix(subject: Color, background: Color, alpha: f32) -> Color {
    std::array::from_fn(|c| subject[c] * alpha + background[c] * (1.0 - alpha))
}

/// The smallest change to both colours that makes their mix the colour that was seen.
fn unmix(seen: Color, alpha: f32, (subject, background): Pair) -> Pair {
    let mixed = mix(subject, background, alpha);
    let size = alpha * alpha + (1.0 - alpha) * (1.0 - alpha);
    let moved = |from: Color, share: f32| {
        std::array::from_fn(|c| (from[c] + (seen[c] - mixed[c]) * share / size).clamp(0.0, 255.0))
    };
    (moved(subject, alpha), moved(background, 1.0 - alpha))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(x: u32, y: u32, width: u32, height: u32) -> PixelRect {
        PixelRect {
            x,
            y,
            width,
            height,
        }
    }

    fn empty_mask(width: u32, height: u32) -> Mask {
        Mask {
            alpha: GrayImage::new(width, height),
            peak: 0.0,
        }
    }

    /// Opacity of a disc with a soft edge that is `soft` pixels wide on either side of its rim.
    fn disc(x: u32, y: u32, size: u32, soft: f32) -> f32 {
        let center = size as f32 / 2.0;
        let distance = (x as f32 - center).hypot(y as f32 - center);
        ((center * 0.7 - distance) / (2.0 * soft) + 0.5).clamp(0.0, 1.0)
    }

    #[test]
    fn views_get_a_margin_and_stay_in_the_photo() {
        assert_eq!(
            with_margin(&rect(100, 100, 40, 20), 1000, 1000),
            Some(rect(90, 90, 60, 40))
        );
        assert_eq!(
            with_margin(&rect(0, 90, 40, 10), 100, 100),
            Some(rect(0, 80, 50, 20))
        );
    }

    #[test]
    fn neighbours_go_and_pieces_of_the_bird_stay() {
        let blob = |x: std::ops::Range<usize>, y: std::ops::Range<usize>| (x, y);
        let (body, tail) = (blob(10..25, 10..20), blob(12..16, 24..28));
        let (neighbour, overhang) = (blob(33..40, 5..30), blob(26..28, 12..14));
        let pieces = [&body, &tail, &neighbour, &overhang];
        let mut opacity = Array2::from_shape_fn((40, 40), |(y, x)| {
            f32::from(u8::from(
                pieces
                    .iter()
                    .any(|(xs, ys)| xs.contains(&x) && ys.contains(&y)),
            ))
        });
        // The view is 80 pixels wide for 40 values; the region is the middle of it.
        remove_strangers(
            &mut opacity,
            &rect(116, 116, 48, 48),
            rect(100, 100, 80, 80),
        );
        assert_eq!(opacity[[15, 12]], 1.0);
        assert_eq!(opacity[[26, 14]], 1.0);
        assert_eq!(opacity[[13, 27]], 1.0);
        assert_eq!(opacity[[10, 35]], 0.0);
        // A box that misses most of the bird does not lose it.
        remove_strangers(&mut opacity, &rect(116, 116, 8, 8), rect(100, 100, 80, 80));
        assert_eq!(opacity[[15, 20]], 1.0);
        assert_eq!(opacity[[26, 14]], 0.0);
        // Where the model sees no bird, its neighbour does not stand in for it.
        remove_strangers(&mut opacity, &rect(116, 160, 8, 8), rect(100, 100, 80, 80));
        assert!(opacity.iter().all(|value| *value == 0.0));
    }

    #[test]
    fn haze_goes_and_the_bird_is_solid() {
        let mut mask = empty_mask(64, 64);
        let bird = Array2::from_shape_fn((16, 16), |(_, x)| if x < 4 { 0.96 } else { 0.04 });
        mask.join(rect(0, 0, 64, 64), bird.view()).unwrap();
        assert_eq!(mask.alpha.get_pixel(4, 30).0[0], 255);
        assert_eq!(mask.alpha.get_pixel(40, 30).0[0], 0);
        assert_eq!(mask.peak, 0.96);
    }

    #[test]
    fn a_view_without_a_subject_adds_no_ghost() {
        let mut mask = empty_mask(64, 64);
        let doubtful = Array2::from_elem((16, 16), 0.3);
        mask.join(rect(0, 0, 32, 64), doubtful.view()).unwrap();
        assert_eq!(mask.peak, 0.3);
        assert_eq!(mask.bounds(), None);
        assert!(mask.alpha.iter().all(|alpha| *alpha == 0));
    }

    #[test]
    fn views_are_joined_by_maximum_where_they_belong() {
        let mut mask = empty_mask(50, 40);
        let full = Array2::ones((8, 8));
        mask.join(rect(5, 6, 20, 10), full.view()).unwrap();
        mask.join(rect(20, 10, 30, 30), (&full * 0.5).view())
            .unwrap();
        let at = |x, y| mask.alpha.get_pixel(x, y).0[0];
        assert_eq!((at(4, 6), at(5, 6), at(24, 15)), (0, 255, 255));
        assert_eq!((at(25, 15), at(49, 39), at(24, 16)), (128, 128, 128));
        assert_eq!(mask.bounds(), Some(rect(5, 6, 45, 34)));
        assert_eq!(mask.peak, 1.0);
    }

    #[test]
    fn an_enlarged_mask_has_a_smooth_edge() {
        let mut mask = empty_mask(640, 640);
        let small = Array2::from_shape_fn((64, 64), |(y, x)| disc(x as u32, y as u32, 64, 2.0));
        mask.join(rect(0, 0, 640, 640), small.view()).unwrap();
        let row: Vec<u8> = (320..640)
            .map(|x| mask.alpha.get_pixel(x, 320).0[0])
            .collect();
        assert_eq!((row[0], row[319]), (255, 0));
        assert!(row.windows(2).all(|w| w[1] <= w[0] && w[0] - w[1] <= 12));
    }

    /// Mean difference between the cutout's colours and the true ones on the soft edge, and
    /// between the photo's colours and the true ones.
    fn edge_error(soft: f32) -> (f32, f32) {
        let size = 200;
        let subject = |x: u32, y: u32| [180.0 + (x % 40) as f32, 90.0, 40.0 + (y / 4) as f32];
        let background = |x: u32| [20.0, 150.0 + (x / 4) as f32, 230.0];
        let mask = GrayImage::from_fn(size, size, |x, y| {
            Luma([(disc(x, y, size, soft) * 255.0).round() as u8])
        });
        let photo = RgbImage::from_fn(size, size, |x, y| {
            let alpha = f32::from(mask.get_pixel(x, y).0[0]) / 255.0;
            Rgb(mix(subject(x, y), background(x), alpha).map(|value| value.round() as u8))
        });
        let cutout = cut(&photo, &mask);
        let (mut cleaned, mut raw, mut weight) = (0.0, 0.0, 0.0);
        for (x, y, out) in cutout.enumerate_pixels() {
            if (1..255).contains(&out.0[3]) {
                let alpha = f32::from(out.0[3]);
                let miss = |color: &[u8]| -> f32 {
                    let truth = subject(x, y);
                    (0..3).map(|c| (f32::from(color[c]) - truth[c]).abs()).sum()
                };
                cleaned += miss(&out.0[..3]) * alpha;
                raw += miss(&photo.get_pixel(x, y).0) * alpha;
                weight += 3.0 * alpha;
            }
        }
        (cleaned / weight, raw / weight)
    }

    #[test]
    fn the_background_leaves_the_edge() {
        for soft in [2.0, 6.0, 15.0] {
            let (cleaned, raw) = edge_error(soft);
            println!("edge {soft}: {raw:.1} before, {cleaned:.1} after");
            assert!(cleaned < raw / 4.0, "edge {soft}: {raw} -> {cleaned}");
        }
    }

    #[test]
    fn solid_pixels_stay_and_clear_ones_hide_nothing() {
        let photo = RgbImage::from_fn(30, 20, |x, y| Rgb([x as u8, y as u8, 200]));
        let mask = GrayImage::from_fn(30, 20, |x, _| Luma([if x < 15 { 255 } else { 0 }]));
        for (x, y, out) in cut(&photo, &mask).enumerate_pixels() {
            let expected = if x < 15 {
                [x as u8, y as u8, 200, 255]
            } else {
                [0; 4]
            };
            assert_eq!(out.0, expected);
        }
    }

    #[test]
    fn a_plain_background_shows_through_by_opacity() {
        let cutout = RgbaImage::from_fn(3, 1, |x, _| Rgba([200, 0, 100, [0, 51, 255][x as usize]]));
        let flat = on_background(&cutout, [0, 100, 100]);
        assert_eq!(flat.get_pixel(0, 0).0, [0, 100, 100]);
        assert_eq!(flat.get_pixel(1, 0).0, [40, 80, 100]);
        assert_eq!(flat.get_pixel(2, 0).0, [200, 0, 100]);
    }

    #[test]
    fn normalisation_is_read_from_metadata_text() {
        assert_eq!(
            three_numbers("0.485, 0.456,0.406").unwrap(),
            [0.485, 0.456, 0.406]
        );
        assert!(three_numbers("0.5").is_err());
        assert!(three_numbers("a,b,c").is_err());
    }

    #[test]
    #[ignore = "needs the model"]
    fn the_model_finds_the_magpie_and_nothing_in_noise() {
        let file = crate::models::locate(crate::models::Role::Cutout, &Default::default()).unwrap();
        let mut cutter = Cutter::new(Model::open(&file, Default::default()).unwrap()).unwrap();
        let photo = image::open("../example.jpg").unwrap().to_rgb8();
        let magpie = rect(360, 380, 650, 400);
        let mask = cutter.mask(&photo, &[magpie]).unwrap();
        let bounds = mask.bounds().unwrap();
        let bounds = BBox::new(
            bounds.x as f32,
            bounds.y as f32,
            (bounds.x + bounds.width) as f32,
            (bounds.y + bounds.height) as f32,
        );
        assert!(
            bounds.iou(&BBox::new(360.0, 380.0, 1010.0, 780.0)) > 0.85,
            "{bounds:?}"
        );
        assert!(mask.peak > 0.9);

        let mut state = 1_u32;
        let noise = RgbImage::from_fn(400, 300, |_, _| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            Rgb([(state >> 24) as u8; 3])
        });
        assert_eq!(cutter.mask(&noise, &[]).unwrap().bounds(), None);
    }

    /// `cargo test --release --lib cutout::tests::speed -- --ignored --nocapture`
    #[test]
    #[ignore = "a measurement"]
    fn speed() {
        let (width, height) = (5184, 3888);
        let small =
            Array2::from_shape_fn((1024, 1024), |(y, x)| disc(x as u32, y as u32, 1024, 3.0));
        let photo = RgbImage::from_fn(width, height, |x, y| Rgb([x as u8, y as u8, (x ^ y) as u8]));
        for _ in 0..3 {
            let start = std::time::Instant::now();
            let mut mask = empty_mask(width, height);
            mask.join(rect(0, 0, width, height), small.view()).unwrap();
            let joined = start.elapsed();
            let cutout = cut(&photo, &mask.alpha);
            let cut_time = start.elapsed() - joined;
            let flat = on_background(&cutout, [255; 3]);
            println!(
                "20 MP: mask {joined:.0?}, cut {cut_time:.0?}, background {:.0?}, {} soft pixels",
                start.elapsed() - joined - cut_time,
                mask.alpha.iter().filter(|a| (1..255).contains(*a)).count()
            );
            assert_eq!(flat.width(), width);
        }
    }
}
