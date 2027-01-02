//! Background removal: computing a mask of the birds, and cutting them out.

use std::collections::BTreeSet;
use std::ops::Range;

use anyhow::{ensure, Context, Result};
use fast_image_resize::images::TypedImage;
use fast_image_resize::pixels::F32;
use fast_image_resize::{FilterType, ResizeAlg, ResizeOptions, Resizer};
use image::imageops::crop_imm;
use image::{GrayImage, Luma, Rgb, RgbImage, RgbaImage};
use imageproc::region_labelling::{connected_components, Connectivity};
use ndarray::{s, Array2, ArrayView2, Axis, Ix4};
use rayon::prelude::*;

use crate::geometry::{BBox, PixelRect};
use crate::input::{image_input, numbers};
use crate::photo::Photo;
use crate::session::Model;

/// Margin around a bird in the input of the model, as a fraction of its longer side. The model needs some background
/// around the bird to distinguish the two.
const MARGIN: f32 = 0.25;

/// Margin around a trimmed cutout, as a fraction of its longer side.
const TRIM_MARGIN: f32 = 0.05;

/// Boxes that end this close to the edge of the photo are extended to the edge, as a fraction of the longer side of the
/// box. Boxes are not exact, so a strip would otherwise be missing from birds that are cut off by the edge.
const AT_EDGE: f32 = 0.01;

/// Pieces of a cutout that are smaller than this fraction of its largest piece are removed. They are bits of leaves and
/// twigs, or claws behind a branch. Larger ones are more often a foot or the end of the tail than background.
const SPECK: f32 = 0.005;

/// A bird goes on beyond its box if it crosses a side over at least the first fraction of the longer side of the box, and
/// reaches at least the second one further. Less is the soft edge of the bird or what it stands on.
const CROSSING: f32 = 0.1;
const BEYOND: f32 = 0.04;

/// Minimum opacity for a pixel to count as part of the subject.
pub const HALF: u8 = 128;

pub struct Cutter {
    pub model: Model,
    size: (usize, usize),
    mean: [f32; 3],
    sd: [f32; 3],
}

impl Cutter {
    /// Accepts ISNet, or any model whose metadata contains the normalization as `beaker.mean` and `beaker.sd`, each with
    /// three numbers separated by commas. If the model has a second input, it receives the bounding box of the bird: the
    /// left, top, right and bottom edge as fractions of the image.
    pub fn new(model: Model) -> Result<Self> {
        ensure!(
            model.output_ranks().first() == Some(&4),
            "{} is not a background removal model",
            model.run.name
        );
        let size = model.input_size().unwrap_or((1024, 1024));
        let channels = |key: &str, isnet: f32| match model.metadata(key) {
            Some(text) => numbers(&text).with_context(|| format!("invalid {key} in the model")),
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

    /// Computes a mask with the size of the photo, in which 0 is background and 255 is opaque. With `boxes`, the model
    /// is run once for each bird, small separate pieces are removed, and the results are merged. Without `boxes`, the mask
    /// shows the main subject of the whole photo. For that, use `models::ANY_SUBJECT`: the default model takes the whole
    /// photo for the bounding box of a bird, which often leaves parts of the background. Areas that are transparent in the
    /// photo are always 0.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn mask(&self, photo: &Photo, boxes: Option<&[BBox]>) -> Result<GrayImage> {
        crate::ask::now(self.mask_async(photo, boxes))
    }

    /// `mask` for a browser, where running a model does not block.
    pub async fn mask_async(&self, photo: &Photo, boxes: Option<&[BBox]>) -> Result<GrayImage> {
        let (mut mask, _) = self.mask_of(&photo.pixels, boxes).await?;
        for (seen, own) in mask
            .iter_mut()
            .zip(photo.alpha.iter().flat_map(|a| a.iter()))
        {
            *seen = (u16::from(*seen) * u16::from(*own) / 255) as u8;
        }
        Ok(mask)
    }

    /// `mask_async` for pixels that are all opaque. Also returns beyond which sides of its box the last bird goes on.
    pub(crate) async fn mask_of(
        &self,
        pixels: &RgbImage,
        boxes: Option<&[BBox]>,
    ) -> Result<(GrayImage, [bool; 4])> {
        let (width, height) = pixels.dimensions();
        let mut mask = GrayImage::new(width, height);
        let mut goes_on = [false; 4];
        if boxes.is_none() {
            let whole = PixelRect {
                x: 0,
                y: 0,
                width,
                height,
            };
            join(
                &mut mask,
                whole,
                self.look(pixels, whole, whole).await?.view(),
            )?;
        }
        for bbox in boxes.into_iter().flatten() {
            let region = bbox.pixels(width, height);
            let view = region.and_then(|region| with_margin(&region, MARGIN, width, height));
            let (Some(region), Some(view)) = (region, view) else {
                continue;
            };
            let mut opacity = self.look(pixels, view, region).await?;
            let region = up_to_the_edge(&region, width, height);
            goes_on = beyond(&opacity, &region, view);
            clear_outside(&mut opacity, &region, view);
            clear_specks(&mut opacity);
            join(&mut mask, view, opacity.view())?;
        }
        Ok((mask, goes_on))
    }

    /// Runs the model on `view`, in which the bird fills `region`, and returns the opacity from 0 to 1.
    async fn look(
        &self,
        pixels: &RgbImage,
        view: PixelRect,
        region: PixelRect,
    ) -> Result<Array2<f32>> {
        let input = image_input(pixels, Some(view), self.size, self.mean, self.sd)?;
        let wants_box = self.model.input_ranks().len() == 2;
        let place = wants_box.then(|| Array2::from(vec![within(&region, &view)]));
        let output = self.model.ask(input, place).await?.into_iter().next();
        let map = output.context("the cutout model did not return any output")?;
        let map = map.into_dimensionality::<Ix4>().context(
            "the output of the cutout model has to have the shape [1, 1, height, width]",
        )?;
        ensure!(
            map.dim().1 == 1 && map.iter().all(|value| (-0.01..=1.01).contains(value)),
            "the output of the cutout model has to contain values from 0 to 1"
        );
        Ok(map.index_axis_move(Axis(0), 0).index_axis_move(Axis(0), 0))
    }
}

/// The left, top, right and bottom edge of the region as fractions of the view.
fn within(region: &PixelRect, view: &PixelRect) -> [f32; 4] {
    let x = |x: u32| (x - view.x) as f32 / view.width as f32;
    let y = |y: u32| (y - view.y) as f32 / view.height as f32;
    [
        x(region.x),
        y(region.y),
        x(region.x + region.width),
        y(region.y + region.height),
    ]
}

fn with_margin(region: &PixelRect, margin: f32, width: u32, height: u32) -> Option<PixelRect> {
    BBox::new(
        region.x as f32,
        region.y as f32,
        (region.x + region.width) as f32,
        (region.y + region.height) as f32,
    )
    .padded(margin)
    .pixels(width, height)
}

/// Extends the region to the edges of the photo that are within `AT_EDGE` of it.
fn up_to_the_edge(region: &PixelRect, width: u32, height: u32) -> PixelRect {
    let room = (AT_EDGE * region.width.max(region.height) as f32) as u32;
    let side = |start: u32, length: u32, last: u32| {
        let end = start + length;
        let start = if start <= room { 0 } else { start };
        let end = if end + room >= last { last } else { end };
        (start, end - start)
    };
    let (x, width) = side(region.x, region.width, width);
    let (y, height) = side(region.y, region.height, height);
    PixelRect {
        x,
        y,
        width,
        height,
    }
}

/// Clears everything outside the bounding box of the bird. The model also includes things that touch the bird, such as
/// its perch, its reflection, a hand or another bird.
fn clear_outside(opacity: &mut Array2<f32>, region: &PixelRect, view: PixelRect) {
    let (rows, columns) = opacity.dim();
    let are_inside = |count: usize, view: (u32, u32), region: (u32, u32)| {
        Vec::from_iter((0..count).map(|index| {
            let place = view.0 as f32 + (index as f32 + 0.5) / count as f32 * view.1 as f32;
            (region.0 as f32..=(region.0 + region.1) as f32).contains(&place)
        }))
    };
    let columns = are_inside(columns, (view.x, view.width), (region.x, region.width));
    let rows = are_inside(rows, (view.y, view.height), (region.y, region.height));
    for ((y, x), value) in opacity.indexed_iter_mut() {
        if !(rows[y] && columns[x]) {
            *value = 0.0;
        }
    }
}

/// The sides (left, top, right, bottom) of its box beyond which a bird goes on. The detector sometimes misses a part, such as
/// the head in front of something dark, and `clear_outside` then leaves a straight edge.
fn beyond(opacity: &Array2<f32>, region: &PixelRect, view: PixelRect) -> [bool; 4] {
    let (rows, columns) = opacity.dim();
    let longest = region.width.max(region.height) as f32;
    let (wide, high) = (
        view.width as f32 / columns as f32,
        view.height as f32 / rows as f32,
    );
    let column = |x: u32| ((x - view.x) as f32 / wide).round() as usize;
    let row = |y: u32| ((y - view.y) as f32 / high).round() as usize;
    let (left, right) = (column(region.x), column(region.x + region.width));
    let (top, bottom) = (row(region.y), row(region.y + region.height));
    // Takes what is outside a side, line by line from the box, and which part of a line is beside the box. A value covers so many
    // pixels away from the box and along it.
    let goes_on = |outside: ArrayView2<f32>, beside: Range<usize>, away: f32, along: f32| {
        let is_in = |line: usize, k: usize| outside.get((line, k)).is_some_and(|at| *at >= 0.5);
        let mut now = BTreeSet::from_iter(beside.filter(|k| is_in(0, *k)));
        let crosses = now.len() as f32 * along >= CROSSING * longest;
        let mut reach = 0;
        while crosses && !now.is_empty() {
            reach += 1;
            let next = now.iter().flat_map(|k| k.saturating_sub(1)..k + 2);
            now = next.filter(|k| is_in(reach, *k)).collect();
        }
        reach as f32 * away >= BEYOND * longest
    };
    let over = opacity.slice(s![..top;-1, ..]);
    let under = opacity.slice(s![bottom.., ..]);
    let before = opacity.slice(s![.., ..left;-1]).reversed_axes();
    let behind = opacity.slice(s![.., right..]).reversed_axes();
    [
        goes_on(before, top..bottom, wide, high),
        goes_on(over, left..right, high, wide),
        goes_on(behind, top..bottom, wide, high),
        goes_on(under, left..right, high, wide),
    ]
}

/// Clears pieces that are smaller than `SPECK`, along with their soft edges, and haze that is not connected to any piece.
fn clear_specks(opacity: &mut Array2<f32>) {
    let (rows, columns) = opacity.dim();
    let solid = GrayImage::from_fn(columns as u32, rows as u32, |x, y| {
        Luma([u8::from(opacity[(y as usize, x as usize)] >= 0.5)])
    });
    let pieces = connected_components(&solid, Connectivity::Eight, Luma([0])).into_raw();
    let mut pieces = Array2::from_shape_vec((rows, columns), pieces).expect("the same size");
    let mut sizes = vec![0_u32; pieces.iter().max().map_or(0, |last| *last as usize) + 1];
    let mut reached = Vec::new();
    for (place, &piece) in pieces.indexed_iter().filter(|(_, piece)| **piece > 0) {
        sizes[piece as usize] += 1;
        reached.push(place);
    }
    // A soft pixel belongs to the piece from which it is reached first.
    let mut next = 0;
    while let Some(&(y, x)) = reached.get(next) {
        next += 1;
        let piece = pieces[(y, x)];
        for y in y.saturating_sub(1)..(y + 2).min(rows) {
            for x in x.saturating_sub(1)..(x + 2).min(columns) {
                if pieces[(y, x)] == 0 && opacity[(y, x)] > 0.0 {
                    pieces[(y, x)] = piece;
                    reached.push((y, x));
                }
            }
        }
    }
    let least = SPECK * sizes.iter().max().map_or(0.0, |largest| *largest as f32);
    opacity.zip_mut_with(&pieces, |value, &piece| {
        // Haze has the number 0, and that no size.
        if (sizes[piece as usize] as f32) < least {
            *value = 0.0;
        }
    });
}

/// Merges the opacity from `view` into the mask. If views overlap, the higher opacity is used.
fn join(mask: &mut GrayImage, view: PixelRect, opacity: ArrayView2<f32>) -> Result<()> {
    let opacity = enlarge(opacity, view.width, view.height)?;
    let stride = mask.width() as usize;
    mask.par_chunks_mut(stride)
        .skip(view.y as usize)
        .zip(opacity.par_chunks(view.width as usize))
        .for_each(|(row, seen)| {
            for (alpha, seen) in row[view.x as usize..].iter_mut().zip(seen) {
                // The cast truncates, and turns what is below 0 or above 255 into 0 or 255. `round` is slow in browsers.
                *alpha = (*alpha).max((seen.0 * 255.0 + 0.5) as u8);
            }
        });
    Ok(())
}

/// The smallest rectangle around all pixels with at least this opacity.
pub fn bounds(mask: &GrayImage, least: u8) -> Option<PixelRect> {
    let is_in = |alpha: &u8| *alpha >= least;
    let rows = mask.par_chunks(mask.width().max(1) as usize);
    let (left, right, top, bottom) = rows
        .enumerate()
        .filter_map(|(y, row)| {
            let left = row.iter().position(is_in)?;
            let right = row.iter().rposition(is_in)?;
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

/// Resizes the opacity map. This happens before rounding to 8 bits, so that the edges of a mask that is enlarged a lot
/// have no visible steps.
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

/// A subject without its background.
pub struct Subject {
    pub pixels: RgbaImage,
    /// The opacity of each pixel.
    pub mask: GrayImage,
    /// Fraction of the photo that the subject covers.
    pub fraction: f64,
    /// Bounding box of the subject in the photo.
    pub bounds: PixelRect,
}

impl Subject {
    /// Cuts out the subject with a mask. `None` if the mask is empty.
    pub fn new(photo: &RgbImage, mask: GrayImage, is_trimmed: bool) -> Option<Self> {
        let bounds = bounds(&mask, HALF)?;
        let size = mask.iter().filter(|&&opacity| opacity >= HALF).count();
        let mut subject = Self {
            pixels: cut(photo, &mask),
            fraction: size as f64 / mask.len() as f64,
            bounds,
            mask,
        };
        if is_trimmed {
            let (width, height) = photo.dimensions();
            let PixelRect {
                x,
                y,
                width,
                height,
            } = with_margin(&bounds, TRIM_MARGIN, width, height).unwrap_or(bounds);
            subject.pixels = crop_imm(&subject.pixels, x, y, width, height).to_image();
            subject.mask = crop_imm(&subject.mask, x, y, width, height).to_image();
        }
        Some(subject)
    }
}

/// Cuts out the subject. The background color is removed from the pixels along its edge, and fully transparent pixels
/// do not contain any hidden colors.
///
/// The color of a pixel on the edge is a mix of subject and background. Both colors are estimated in two steps, as in
/// Forte's "Approximate Fast Foreground Colour Estimation" (2021): first from averages over a wide neighborhood, and
/// then from these first estimates in a small neighborhood.
pub fn cut(pixels: &RgbImage, mask: &GrayImage) -> RgbaImage {
    assert_eq!(pixels.dimensions(), mask.dimensions());
    let mut cutout = RgbaImage::new(pixels.width(), pixels.height());
    let Some(area) = bounds(mask, 1) else {
        return cutout;
    };
    let wide = wide_averages(pixels, mask, &area);
    let rows = cutout.par_chunks_mut(pixels.width() as usize * 4);
    let rows = rows.enumerate().skip(area.y as usize);
    rows.take(area.height as usize).for_each(|(y, row)| {
        let row = row.as_chunks_mut().0.iter_mut().enumerate();
        let row = row.skip(area.x as usize);
        for (x, out) in row.take(area.width as usize) {
            let (x, y) = (x as u32, y as u32);
            let alpha = mask.get_pixel(x, y).0[0];
            let [r, g, b] = match alpha {
                0 => continue,
                255 => pixels.get_pixel(x, y).0,
                _ => subject_color(pixels, mask, &wide, x, y),
            };
            *out = [r, g, b, alpha];
        }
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

/// Side length in pixels of the blocks for the wide averages.
const BLOCK: u32 = 8;
/// Number of blocks in each direction that are included in a wide average. This is 44 pixels, which is wider than most
/// soft edges.
const REACH: u32 = 5;
/// Pixel offsets that the second estimate uses.
const NEAR: [i64; 5] = [-4, -2, 0, 2, 4];

type Color = [f32; 3];

/// Estimated colors of the subject and the background.
type Pair = (Color, Color);

/// A weighted sum of colors, and the sum of the weights.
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

/// The average colors around each block of the photo, in row-major order. They are only computed for blocks in and next
/// to `area`, which has all pixels that are not transparent.
fn wide_averages(pixels: &RgbImage, mask: &GrayImage, area: &PixelRect) -> Vec<Pair> {
    let (width, height) = pixels.dimensions();
    let (columns, rows) = (width.div_ceil(BLOCK), height.div_ceil(BLOCK));
    let place = |index: usize| (index as u32 % columns, index as u32 / columns);
    let is_near = |index: usize, reach: u32| {
        let (column, row) = place(index);
        let near = |block: u32, start: u32, length: u32| {
            (start / BLOCK..=(start + length - 1) / BLOCK + 2 * reach).contains(&(block + reach))
        };
        near(column, area.x, area.width) && near(row, area.y, area.height)
    };
    let blocks: Vec<(Sum, Sum)> = (0..columns as usize * rows as usize)
        .into_par_iter()
        .map(|index| {
            let (column, row) = place(index);
            let (left, top) = (column * BLOCK, row * BLOCK);
            let mut sums = (Sum::default(), Sum::default());
            if !is_near(index, REACH + 1) {
                return sums;
            }
            for y in top..(top + BLOCK).min(height) {
                for x in left..(left + BLOCK).min(width) {
                    let (color, alpha) = look(pixels, mask, x, y);
                    // Squared, so that pure pixels have a higher weight than mixed ones.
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
            if !is_near(index, 1) {
                return Pair::default();
            }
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
    subject.map(|value| (value + 0.5) as u8)
}

fn look(pixels: &RgbImage, mask: &GrayImage, x: u32, y: u32) -> (Color, f32) {
    let color = pixels.get_pixel(x, y).0.map(f32::from);
    (color, f32::from(mask.get_pixel(x, y).0[0]) / 255.0)
}

fn mix(subject: Color, background: Color, alpha: f32) -> Color {
    std::array::from_fn(|c| subject[c] * alpha + background[c] * (1.0 - alpha))
}

/// Applies the smallest change to both colors for which their mix is the color of the pixel.
fn unmix(seen: Color, alpha: f32, (subject, background): Pair) -> Pair {
    let mixed = mix(subject, background, alpha);
    let size = alpha * alpha + (1.0 - alpha) * (1.0 - alpha);
    let moved = |from: Color, share: f32| {
        std::array::from_fn(|c| (from[c] + (seen[c] - mixed[c]) * share / size).clamp(0.0, 255.0))
    };
    (moved(subject, alpha), moved(background, 1.0 - alpha))
}

#[cfg(test)]
pub(crate) mod tests {
    use image::Rgba;

    use super::*;

    fn rect(x: u32, y: u32, width: u32, height: u32) -> PixelRect {
        PixelRect {
            x,
            y,
            width,
            height,
        }
    }

    /// Opacity of a disk whose edge is blurred by `soft` pixels on both sides.
    fn disk(x: u32, y: u32, size: u32, soft: f32) -> f32 {
        let center = size as f32 / 2.0;
        let distance = (x as f32 - center).hypot(y as f32 - center);
        ((center * 0.7 - distance) / (2.0 * soft) + 0.5).clamp(0.0, 1.0)
    }

    #[test]
    fn views_get_a_margin_and_stay_in_the_photo() {
        assert_eq!(
            with_margin(&rect(100, 100, 40, 20), MARGIN, 1000, 1000),
            Some(rect(90, 90, 60, 40))
        );
        assert_eq!(
            with_margin(&rect(0, 90, 40, 10), MARGIN, 100, 100),
            Some(rect(0, 80, 50, 20))
        );
    }

    #[test]
    fn what_lies_outside_the_box_of_a_bird_goes() {
        let mut opacity = Array2::ones((40, 40));
        // The view is 80 pixels wide for 40 values.
        clear_outside(
            &mut opacity,
            &rect(110, 120, 40, 20),
            rect(100, 100, 80, 80),
        );
        for ((y, x), value) in opacity.indexed_iter() {
            let inside = (5..25).contains(&x) && (10..20).contains(&y);
            assert_eq!(*value, f32::from(u8::from(inside)), "{x}, {y}");
        }
    }

    /// The box of a bird ends below its head, and at its back. It stands on a thin twig that is longer than the box, and the
    /// photo ends at its feet.
    #[test]
    fn a_bird_goes_on_beyond_a_box_without_its_head() {
        let view = rect(100, 100, 160, 120);
        let with_head = |reach: usize| {
            let opacity = Array2::from_shape_fn((60, 80), |(y, x)| {
                let body = (20..50).contains(&x) && (20..60).contains(&y);
                let head = (25..32).contains(&x) && (20 - reach..20).contains(&y);
                f32::from(u8::from(body || head || (40..42).contains(&y)))
            });
            beyond(&opacity, &rect(140, 140, 60, 80), view)
        };
        assert_eq!(with_head(6), [false, true, false, false]);
        assert_eq!(with_head(0), [false; 4]);
        assert_eq!(with_head(1), [false; 4]);
    }

    #[test]
    fn specks_and_haze_go_and_the_tail_behind_a_branch_stays() {
        let bird = |x: usize, y: usize| {
            let within = |left: usize, top: usize, side: usize| {
                (left..left + side).contains(&x) && (top..top + side).contains(&y)
            };
            // The body has 1,600 pixels, the end of the tail 9 and the speck 4. Each has a soft edge.
            if within(10, 10, 40) || within(60, 30, 3) || within(60, 60, 2) {
                1.0
            } else if within(9, 9, 42) || within(59, 29, 5) || within(59, 59, 4) {
                0.3
            } else if within(80, 0, 15) {
                0.4
            } else {
                0.0
            }
        };
        let mut opacity = Array2::from_shape_fn((70, 100), |(y, x)| bird(x, y));
        clear_specks(&mut opacity);
        for ((y, x), value) in opacity.indexed_iter() {
            let is_gone = x >= 80 || (x >= 55 && y >= 55);
            let expected = if is_gone { 0.0 } else { bird(x, y) };
            assert_eq!(*value, expected, "{x}, {y}");
        }
        // Something that the model is not sure about anywhere stays.
        let mut unsure = Array2::from_elem((5, 5), 0.4);
        clear_specks(&mut unsure);
        assert_eq!(unsure, Array2::from_elem((5, 5), 0.4));
    }

    #[test]
    fn a_box_that_almost_reaches_the_edge_of_the_photo_reaches_it() {
        // 1% of 300 pixels is 3 pixels.
        assert_eq!(
            up_to_the_edge(&rect(3, 4, 300, 193), 1000, 200),
            rect(0, 4, 303, 196)
        );
        let apart = rect(4, 4, 300, 192);
        assert_eq!(up_to_the_edge(&apart, 308, 200), apart);
    }

    #[test]
    fn views_are_joined_by_maximum_where_they_belong() {
        let mut mask = GrayImage::new(50, 40);
        let full = Array2::ones((8, 8));
        join(&mut mask, rect(5, 6, 20, 10), full.view()).unwrap();
        join(&mut mask, rect(20, 10, 30, 30), (&full * 0.4).view()).unwrap();
        let at = |x, y| mask.get_pixel(x, y).0[0];
        assert_eq!((at(4, 6), at(5, 6), at(24, 15)), (0, 255, 255));
        let faint = 102;
        assert_eq!((at(25, 15), at(49, 39), at(24, 16)), (faint, faint, faint));
        assert_eq!(bounds(&mask, faint), Some(rect(5, 6, 45, 34)));
        assert_eq!(bounds(&mask, HALF), Some(rect(5, 6, 20, 10)));
        assert_eq!(bounds(&GrayImage::new(5, 5), 1), None);
        let unsure = GrayImage::from_pixel(5, 5, image::Luma([HALF - 1]));
        assert_eq!(bounds(&unsure, HALF), None);
    }

    #[test]
    fn an_enlarged_mask_has_a_smooth_edge() {
        let mut mask = GrayImage::new(640, 640);
        let small = Array2::from_shape_fn((64, 64), |(y, x)| disk(x as u32, y as u32, 64, 2.0));
        join(&mut mask, rect(0, 0, 640, 640), small.view()).unwrap();
        let row: Vec<u8> = (320..640).map(|x| mask.get_pixel(x, 320).0[0]).collect();
        assert_eq!((row[0], row[319]), (255, 0));
        assert!(row.windows(2).all(|w| w[1] <= w[0] && w[0] - w[1] <= 12));
    }

    /// Mean difference on the soft edge between the colors of the cutout and the true ones, and between the colors of the
    /// photo and the true ones.
    fn edge_error(soft: f32) -> (f32, f32) {
        let size = 200;
        let subject = |x: u32, y: u32| [180.0 + (x % 40) as f32, 90.0, 40.0 + (y / 4) as f32];
        let background = |x: u32| [20.0, 150.0 + (x / 4) as f32, 230.0];
        let mask = GrayImage::from_fn(size, size, |x, y| {
            Luma([(disk(x, y, size, soft) * 255.0).round() as u8])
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
    fn the_model_is_told_where_the_bird_is() {
        let region = rect(100, 100, 40, 20);
        let view = with_margin(&region, MARGIN, 1000, 1000).unwrap();
        assert_eq!(view, rect(90, 90, 60, 40));
        let found = within(&region, &view).map(|edge| (edge * 12.0).round());
        assert_eq!(found, [2.0, 3.0, 10.0, 9.0]);
        assert_eq!(within(&view, &view), [0.0, 0.0, 1.0, 1.0]);
    }

    /// A cutter, the photo of a magpie, and its box.
    pub fn magpie(file: Result<crate::models::ModelFile>) -> (Cutter, Photo, BBox) {
        let model = Model::open(&file.unwrap(), Default::default(), &Default::default()).unwrap();
        let photo = crate::photo::read("../example.jpg".as_ref()).unwrap();
        let magpie = BBox::new(360.0, 380.0, 1010.0, 780.0);
        (Cutter::new(model).unwrap(), photo, magpie)
    }

    fn is_around(mask: &GrayImage, bird: &BBox) -> bool {
        let found = bounds(mask, HALF).unwrap();
        let [x, y] = [found.x, found.y].map(|edge| edge as f32);
        let (right, bottom) = (x + found.width as f32, y + found.height as f32);
        BBox::new(x, y, right, bottom).iou(bird) > 0.85
    }

    #[test]
    #[ignore = "needs the model"]
    fn the_model_finds_the_magpie() {
        use crate::models::{locate, Choice, Role};

        let choice = Choice::from_env(Role::Cutout);
        let file = locate(Role::Cutout, &choice, &Default::default());
        let (cutter, photo, magpie) = magpie(file);
        let mask = cutter.mask(&photo, Some(&[magpie])).unwrap();
        assert!(is_around(&mask, &magpie));
        // If there are no birds, the mask is empty and does not show the main subject.
        let mask = cutter.mask(&photo, Some(&[])).unwrap();
        assert_eq!(bounds(&mask, HALF), None);
    }

    #[test]
    #[ignore = "needs the model"]
    fn the_model_for_any_subject_needs_no_box_and_finds_nothing_in_noise() {
        use crate::models::{fetch, Choice, ANY_SUBJECT};

        let file = fetch(&ANY_SUBJECT, &Choice::default(), &Default::default());
        let (cutter, mut photo, magpie) = magpie(file);
        assert!(is_around(&cutter.mask(&photo, None).unwrap(), &magpie));

        let mut state = 1_u32;
        photo.pixels = RgbImage::from_fn(400, 300, |_, _| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            Rgb([(state >> 24) as u8; 3])
        });
        assert_eq!(bounds(&cutter.mask(&photo, None).unwrap(), HALF), None);
    }
}
