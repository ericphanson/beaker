//! Cutting birds out of photos for a collage. How they are arranged and drawn is in the crate
//! [`beaker_collage`], all of which is also available here.
//!
//! ```no_run
//! # use beaker::{collage::*, cutout::Cutter, detector, photo::Photo};
//! use image::{Rgba, RgbaImage};
//!
//! # fn collage(photos: &[(Photo, Vec<detector::Bird>)], cutter: &Cutter) -> anyhow::Result<()> {
//! let mut birds = Vec::new();
//! for (photo, found) in photos {
//!     // Birds that do not stand out from the background are `None`.
//!     birds.extend(cut_out(photo, found, cutter)?.into_iter().flatten());
//! }
//! let ring = arrange(&birds, [3000, 2000], &Style::of(Layout::Ring), &|_| true)?;
//! let [width, height] = ring.size;
//! let mut canvas = RgbaImage::from_pixel(width, height, Rgba([255; 4]));
//! draw(&mut canvas, &birds, &ring.places, &Finish::default());
//! # Ok(())
//! # }
//! ```

use anyhow::Result;
use image::imageops::{crop_imm, thumbnail};
use image::{GrayImage, Luma, RgbImage, RgbaImage};
use imageproc::distance_transform::Norm;
use imageproc::morphology::dilate;
use imageproc::region_labelling::{connected_components, Connectivity};
use moxcms::{CmsError, ColorProfile, Layout as Channels, TransformOptions};

pub use beaker_collage::*;

use beaker_collage::pattern::kaleidoscope::{Head, Kaleidoscope, Source};
use beaker_collage::pattern::Choices;

use crate::cutout::{bounds, cut, Cutter};
use crate::detector::{self, Found};
use crate::geometry::PixelRect;
use crate::photo::Photo;
use crate::scene::Pose;

/// What spans less than this fraction of the bounding box of the bird is something else, such as a toy
/// next to it.
const LEAST_SPAN: f32 = 0.25;
/// A bird is kept with at most this many times the pixels that each has on average on the canvas.
const SPARE: f32 = 6.0;
/// 1 MB for each bird.
const PATTERN: f32 = 250_000.0;
/// Opacity that counts as part of a bird: a tenth can hardly be seen.
const VISIBLE: u8 = 25;
/// Longest side of the picture on which pieces are found.
const OUTLINE: f32 = 256.0;
/// Below the first opacity there is haze, not bird, and above the second there is only bird.
const LEVELS: [f32; 2] = [0.35, 0.8];
/// A piece that stands apart and has less than this fraction of the bird is a leaf or a twig. Larger
/// ones are the tail, or a wing, behind a branch.
const SPECK: f32 = 0.03;
/// How far soft edges reach out from solid parts, in pixels of the reduced picture.
const SOFT: u8 = 3;

/// Cuts the birds out of a photo. Birds that overlap stay together as one. `None` for those that do not
/// stand out from the background.
#[cfg(not(target_arch = "wasm32"))]
pub fn cut_out(
    photo: &Photo,
    birds: &[detector::Bird],
    cutter: &Cutter,
) -> Result<Vec<Option<Bird>>> {
    crate::ask::now(cut_out_async(photo, birds, cutter))
}

/// `cut_out` for a browser, where running a model does not block.
pub async fn cut_out_async(
    photo: &Photo,
    birds: &[detector::Bird],
    cutter: &Cutter,
) -> Result<Vec<Option<Bird>>> {
    let mut cuts = Vec::new();
    for group in groups(birds, photo.alpha.is_some()) {
        cuts.push(cut_group(photo, &group, cutter).await?);
    }
    Ok(cuts)
}

/// The birds, together where their boxes overlap, or all together. Those less than half as long as
/// the largest are in the background and stay there.
fn groups(birds: &[detector::Bird], all_together: bool) -> Vec<Vec<&detector::Bird>> {
    let area = |bird: &detector::Bird| bird.body.bbox.area();
    let largest = birds.iter().map(area).fold(0.0, f32::max);
    let birds = birds.iter().filter(|bird| area(bird) >= largest / 4.0);
    if all_together {
        return vec![birds.collect()];
    }
    let mut groups: Vec<Vec<&detector::Bird>> = Vec::new();
    for bird in birds {
        let overlaps =
            |other: &&detector::Bird| other.body.bbox.intersection(&bird.body.bbox) > 0.0;
        let (near, apart): (Vec<_>, Vec<_>) =
            (groups.into_iter()).partition(|group| group.iter().any(overlaps));
        groups = apart;
        groups.push(near.into_iter().flatten().chain([bird]).collect());
    }
    groups
}

/// Cuts out some birds, or takes all that a ready cutout shows. `None` if they are not clear.
async fn cut_group(
    photo: &Photo,
    birds: &[&detector::Bird],
    cutter: &Cutter,
) -> Result<Option<Bird>> {
    let (width, height) = photo.pixels.dimensions();
    let mut least = 0.0;
    let ready = photo.with_alpha().zip(photo.alpha.clone());
    let (pixels, mask) = if let Some((pixels, alpha)) = ready {
        (pixels, alpha)
    } else {
        let boxes = Vec::from_iter(birds.iter().map(|bird| bird.body.bbox));
        least = LEAST_SPAN * boxes.iter().map(|b| b.area()).sum::<f32>();
        let mut mask = cutter.mask_async(photo, Some(&boxes)).await?;
        (cut_tidily(&photo.pixels, &mut mask), mask)
    };
    let is_clear = |span: &PixelRect| span.width as f32 * span.height as f32 >= least;
    let Some(bounds) = bounds(&mask, VISIBLE).filter(is_clear) else {
        return Ok(None);
    };
    let PixelRect { x, y, .. } = bounds;
    let at_edge = [
        x <= 2,
        y <= 2,
        x + bounds.width + 2 >= width,
        y + bounds.height + 2 >= height,
    ];
    let mut pixels = crop_imm(&pixels, x, y, bounds.width, bounds.height).to_image();
    if let Some(profile) = &photo.icc_profile {
        colors_to_srgb(photo, &mut pixels, Channels::Rgba, profile);
    }
    // The edges of a trimmed cutout say nothing about the photo.
    let is_trimmed = photo.alpha.is_some() && at_edge == [true; 4];
    let about = About {
        at_edge: at_edge.map(|at_edge| at_edge && !is_trimmed),
        surroundings: photo
            .alpha
            .is_none()
            .then(|| surroundings(photo, &mask, &bounds))
            .flatten(),
        ..about(birds, [x as f32, y as f32])
    };
    Ok(Bird::new(pixels, about))
}

/// A bird whose cutout was saved before. `bounds` is the part of the photo that the cutout shows. The cutout may have been
/// scaled down. `None` if nothing in it is visible.
pub fn from_cutout(pixels: RgbaImage, bounds: &PixelRect, bird: &detector::Bird) -> Option<Bird> {
    let scale = pixels.width() as f32 / bounds.width.max(1) as f32;
    let mut about = about(&[bird], [bounds.x as f32, bounds.y as f32]);
    let parts = about.head.iter_mut().chain(&mut about.bill);
    for part in parts.chain(&mut about.eyes) {
        let area = &mut part.area;
        for side in [
            &mut area.left,
            &mut area.top,
            &mut area.right,
            &mut area.bottom,
        ] {
            *side *= scale;
        }
    }
    Bird::new(pixels, about)
}

/// What the models know about a bird, in a crop that starts at this corner. Of birds that overlap, no
/// head is known, because each looks somewhere else.
fn about(birds: &[&detector::Bird], [left, top]: [f32; 2]) -> About {
    // The detector may see no bird in a ready cutout.
    let [bird] = birds else {
        return About {
            others: birds.len().saturating_sub(1),
            ..About::default()
        };
    };
    let part = |found: &Found| Part {
        area: Rect {
            left: found.bbox.x1 - left,
            top: found.bbox.y1 - top,
            right: found.bbox.x2 - left,
            bottom: found.bbox.y2 - top,
        },
        confidence: found.confidence,
    };
    let name = bird
        .species
        .as_ref()
        .and_then(|answer| answer.name.as_ref());
    About {
        head: bird.head.as_ref().map(part),
        eyes: bird.eyes.iter().map(part).collect(),
        bill: bird.beak.as_ref().map(part),
        head_angle: bird.head.as_ref().and_then(|head| head.angle_degrees),
        body_angle: bird.body.angle_degrees,
        detail: bird.sharpness.and_then(|judged| judged.sharpness.detail),
        is_flying: bird.body.pose.map(|pose| pose.name == Pose::Flying),
        names: name.map(|name| Names {
            english: name.english.clone(),
            scientific: name.scientific.clone(),
        }),
        ..About::default()
    }
}

/// The typical color of the place around a bird.
fn surroundings(photo: &Photo, mask: &GrayImage, bounds: &PixelRect) -> Option<[u8; 3]> {
    /// How much of the photo to look at, in sizes of the bird, and how many pixels from side to side.
    const MARGIN: u32 = 4;
    const SAMPLES: u32 = 200;
    let (width, height) = photo.pixels.dimensions();
    let margin = bounds.width.max(bounds.height) / MARGIN;
    let (left, top) = (
        bounds.x.saturating_sub(margin),
        bounds.y.saturating_sub(margin),
    );
    let right = (bounds.x + bounds.width + margin).min(width);
    let bottom = (bounds.y + bounds.height + margin).min(height);
    let step = ((right - left).max(bottom - top) / SAMPLES).max(1) as usize;
    let rows = (top..bottom).step_by(step);
    let places = rows.flat_map(|y| (left..right).step_by(step).map(move |x| (x, y)));
    let around = places.filter(|(x, y)| mask.get_pixel(*x, *y).0[0] < VISIBLE);
    print::typical(around.map(|(x, y)| photo.pixels.get_pixel(x, y).0))
}

/// Photos of different cameras meet in one picture, which can have only one profile.
fn colors_to_srgb(photo: &Photo, pixels: &mut [u8], channels: Channels, profile: &[u8]) {
    let mut change = || -> Result<(), CmsError> {
        let profile = ColorProfile::new_from_slice(profile)?;
        let (srgb, options) = (ColorProfile::new_srgb(), TransformOptions::default());
        let transform = profile.create_transform_8bit(channels, &srgb, channels, options)?;
        let before = pixels.to_vec();
        transform.transform(&before, pixels)
    };
    if let Err(error) = change() {
        let photo = photo.path.display();
        log::warn!("{photo}: colors may be off, because its color profile is broken: {error}");
    }
}

/// A flower or wallpaper from a photo. It is drawn with `source.picture(&kaleidoscope, size)`.
pub struct FromPhoto {
    pub source: Source,
    pub kaleidoscope: Kaleidoscope,
    /// From 0 to 1, for choosing the best of several photos.
    pub score: f32,
}

/// Cuts a flower ([`Pattern::Flower`]) or wallpaper ([`Pattern::Tiles`]) from a photo itself, with leaves and sky, of
/// the bird with the largest and sharpest head. It needs no cutout. `None` if no bird shows its eye and its bill.
pub fn from_photo(
    photo: &Photo,
    birds: &[detector::Bird],
    pattern: Pattern,
    choices: &Choices,
) -> Option<FromPhoto> {
    /// A head with this many sharp pixels from side to side is large enough for a poster.
    const CRISP: f32 = 300.0;
    /// Pixels between the eye and the tip of the bill. More would only cost time.
    const MOST: f32 = 500.0;
    let quality = |about: &About| {
        let head = about.head.map_or(0.0, |head| head.area.side());
        // The detail is the size of the head divided by the width of edges.
        let sharp = about.detail.map_or(head, |detail| head.min(1.4 * detail));
        // Seen from the front, the bill is not at the edge of the head, and the petals have no shape.
        let is_frontal = about.looks_at_us();
        (sharp / CRISP).min(1.0) * if is_frontal { 0.4 } else { 1.0 }
    };
    let heads = birds.iter().filter_map(|bird| {
        let about = about(&[bird], [0.0; 2]);
        Some((quality(&about), Head::of(&about)?))
    });
    let (quality, head) = heads.max_by(|a, b| a.0.total_cmp(&b.0))?;

    let (width, height) = photo.pixels.dimensions();
    let area = head.surroundings();
    let to = |at: f32, side: u32| (at.max(0.0) as u32).min(side);
    let [left, right] = [area.left, area.right].map(|at| to(at, width));
    let [top, bottom] = [area.top, area.bottom].map(|at| to(at, height));
    let mut pixels = crop_imm(&photo.pixels, left, top, right - left, bottom - top).to_image();
    let scale = (MOST / head.reach).min(1.0);
    if scale < 1.0 {
        let [width, height] = [pixels.width(), pixels.height()]
            .map(|side| ((side as f32 * scale).round() as u32).max(1));
        pixels = thumbnail(&pixels, width, height);
    }
    if let Some(profile) = &photo.icc_profile {
        colors_to_srgb(photo, &mut pixels, Channels::Rgb, profile);
    }
    let head = head.moved(-Point::new(left as f32, top as f32), scale);
    let source = Source::new(pixels, head);
    let (kaleidoscope, score) = source.pattern(pattern == Pattern::Tiles, choices);
    Some(FromPhoto {
        source,
        kaleidoscope,
        score: score * quality,
    })
}

/// Shrinks the birds that have many more pixels than the canvas has for each. A pattern shows only a few of them, and
/// these are large, so for a pattern they do not get smaller than `PATTERN` pixels.
pub fn save_memory<'a>(
    birds: impl IntoIterator<Item = &'a mut Bird>,
    [width, height]: [u32; 2],
    is_pattern: bool,
) {
    let birds = Vec::from_iter(birds);
    let most = SPARE * width as f32 * height as f32 / birds.len() as f32;
    let most = if is_pattern { most.max(PATTERN) } else { most };
    for bird in birds {
        let (width, height) = bird.pixels.dimensions();
        let times = (width as f32 * height as f32 / most).sqrt();
        // Not a little after each photo.
        if times > 1.5 {
            bird.shrink(times);
        }
    }
}

/// Cuts out the bird that a mask shows, and tidies the mask.
fn cut_tidily(photo: &RgbImage, alpha: &mut GrayImage) -> RgbaImage {
    // First, as a harder edge hides which colours are partly those of the background.
    let mut cutout = cut(photo, alpha);
    tidy(alpha);
    for (pixel, alpha) in cutout.pixels_mut().zip(alpha.iter()) {
        pixel.0[3] = *alpha;
    }
    cutout
}

/// Clears haze, and specks that stand apart.
fn tidy(alpha: &mut GrayImage) {
    let [dark, light] = LEVELS;
    let levels: [u8; 256] =
        std::array::from_fn(|a| ((a as f32 / 255.0 - dark) / (light - dark) * 255.0) as u8);
    alpha.iter_mut().for_each(|a| *a = levels[usize::from(*a)]);
    let (width, height) = alpha.dimensions();
    let solid = reduced(alpha);
    let pieces = connected_components(&solid, Connectivity::Eight, Luma([0]));
    let mut sizes = vec![0; pieces.iter().max().map_or(0, |last| *last as usize) + 1];
    pieces.iter().for_each(|&piece| sizes[piece as usize] += 1);
    sizes[0] = 0;
    let least = SPECK * sizes.iter().sum::<i32>() as f32;
    let bird = GrayImage::from_fn(solid.width(), solid.height(), |x, y| {
        let size = sizes[pieces.get_pixel(x, y).0[0] as usize];
        Luma([if size as f32 > least { 255 } else { 0 }])
    });
    let near = dilate(&bird, Norm::LInf, SOFT);
    let visible = alpha.enumerate_pixels_mut().filter(|(.., a)| a.0[0] > 0);
    for (x, y, a) in visible {
        let (x, y) = (x * near.width() / width, y * near.height() / height);
        a.0[0] = a.0[0].min(near.get_pixel(x, y).0[0]);
    }
}

/// A small picture of where the bird is, with its thin parts.
fn reduced(alpha: &GrayImage) -> GrayImage {
    let (width, height) = alpha.dimensions();
    let share = (OUTLINE / width.max(height) as f32).min(1.0);
    let [columns, rows] = [width, height].map(|side| (side as f32 * share).ceil() as u32);
    let mut small = GrayImage::new(columns, rows);
    for (y, row) in alpha.rows().enumerate() {
        for (x, _) in row.enumerate().filter(|(_, a)| a.0[0] >= 128) {
            let (x, y) = (x as u32 * columns / width, y as u32 * rows / height);
            small.put_pixel(x, y, Luma([255]));
        }
    }
    small
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn a_single_bird_brings_what_is_known_about_it() {
        let line = r#"{"bbox":{"x1":100,"y1":50,"x2":400,"y2":300},"confidence":0.9,"angle_degrees":350,
            "pose":{"name":"flying","confidence":0.8},
            "head":{"bbox":{"x1":300,"y1":60,"x2":390,"y2":150},"confidence":0.8,"angle_degrees":10},
            "eyes":[{"bbox":{"x1":350,"y1":90,"x2":360,"y2":100}}],
            "species":{"rank":"genus","scientific":"Pica","guesses":[]}}"#;
        let mut bird: detector::Bird = serde_json::from_str(line).unwrap();
        let known = about(&[&bird], [100.0, 50.0]);
        let head = known.head.unwrap();
        assert_eq!((head.area.left, head.area.bottom), (200.0, 100.0));
        assert_eq!(
            (known.head_angle, known.body_angle),
            (Some(10.0), Some(350.0))
        );
        assert_eq!((known.eyes.len(), known.bill), (1, None));
        assert_eq!(known.names.unwrap().scientific, "Pica");
        assert_eq!(known.is_flying, Some(true));
        let both = about(&[&bird, &bird], [0.0; 2]);
        assert_eq!((both.others, both.head), (1, None));
        assert_eq!(about(&[], [0.0; 2]), About::default());
        bird.body.pose = None;
        assert_eq!(about(&[&bird], [0.0; 2]).is_flying, None);
    }

    #[test]
    fn a_pattern_of_many_birds_stays_sharp() {
        let pixels = RgbaImage::from_pixel(1000, 1000, image::Rgba([9, 9, 9, 255]));
        let bird = Bird::new(pixels, About::default()).unwrap();
        let mut birds = vec![bird; 60];
        save_memory(&mut birds, [600, 400], true);
        let (width, height) = birds[0].pixels.dimensions();
        assert!(width * height >= 200_000, "{width}x{height}");
    }

    #[test]
    fn a_dark_bird_brings_no_bright_edge_from_the_sky() {
        // The edge gets softer from 100 on, over 20 pixels.
        let opacity = |x: u32| 255 - (x.clamp(100, 120) - 100) * 255 / 20;
        let photo = RgbImage::from_fn(200, 200, |x, _| Rgb([(255 - opacity(x)) as u8; 3]));
        let mut alpha = GrayImage::from_fn(200, 200, |x, _| Luma([opacity(x) as u8]));
        let cutout = cut_tidily(&photo, &mut alpha);
        let seen = cutout.pixels().filter(|p| p.0[3] > 0);
        let brightest = seen.map(|p| p.0[0]).max();
        assert!(brightest < Some(20), "{brightest:?}");
    }

    #[test]
    fn haze_and_specks_go_and_the_tail_behind_a_branch_stays() {
        // A bird, its tail, a speck, thick haze round it, and thin haze.
        let mut alpha = GrayImage::from_fn(600, 400, |x, y| {
            let in_box = |left, top, side| {
                (left..left + side).contains(&x) && (top..top + side).contains(&y)
            };
            Luma([match () {
                () if in_box(100, 100, 200) => 250,
                () if in_box(450, 100, 50) => 250,
                () if in_box(580, 380, 15) => 250,
                () if in_box(450, 250, 150) => 140,
                () if x < 100 => 70,
                () => 0,
            }])
        });
        tidy(&mut alpha);
        let at = |x, y| alpha.get_pixel(x, y).0[0];
        assert_eq!((at(150, 150), at(475, 125)), (255, 255));
        assert_eq!((at(50, 150), at(585, 385), at(500, 320)), (0, 0, 0));
    }

    /// Where the time of a photo goes, with one thread as in many browsers:
    /// `RAYON_NUM_THREADS=1 cargo test --release --lib collage::tests::speed -- --ignored --nocapture`
    #[test]
    #[ignore = "a measurement"]
    fn speed() {
        use crate::cutout::tests::magpie;
        use crate::models::{locate, Choice, Role};
        use std::time::Instant;

        let choice = Choice::from_env(Role::Cutout);
        let (cutter, mut photo, bird) = magpie(locate(Role::Cutout, &choice, &Default::default()));
        for times in [1, 2, 4] {
            let (width, height) = (1280 * times, 960 * times);
            let filter = image::imageops::FilterType::Triangle;
            let small = image::open("../example.jpg").unwrap().to_rgb8();
            photo.pixels = image::imageops::resize(&small, width, height, filter);
            let corners = [bird.x1, bird.y1, bird.x2, bird.y2].map(|value| value * times as f32);
            let boxes = [crate::geometry::BBox::new(
                corners[0], corners[1], corners[2], corners[3],
            )];
            for _ in 0..3 {
                let start = Instant::now();
                let mut mask = cutter.mask(&photo, Some(&boxes)).unwrap();
                let masked = start.elapsed();
                let mut cutout = cut(&photo.pixels, &mask);
                let cleaned = start.elapsed();
                tidy(&mut mask);
                let tidied = start.elapsed();
                for (pixel, alpha) in cutout.pixels_mut().zip(mask.iter()) {
                    pixel.0[3] = *alpha;
                }
                let PixelRect {
                    x,
                    y,
                    width,
                    height,
                } = bounds(&mask, VISIBLE).unwrap();
                let bird = crop_imm(&cutout, x, y, width, height).to_image();
                assert!(Bird::new(bird, About::default()).is_some());
                println!(
                    "{:>2} MP: mask {masked:.1?}, colors {:.1?}, tidy {:.1?}, bird {:.1?}",
                    photo.pixels.width() * photo.pixels.height() / 1_000_000,
                    cleaned - masked,
                    tidied - cleaned,
                    start.elapsed() - tidied
                );
            }
        }
    }
}
