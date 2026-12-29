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
use image::imageops::crop_imm;
use image::{GrayImage, RgbImage, RgbaImage};
use moxcms::{CmsError, ColorProfile, Layout as Channels, TransformOptions};

pub use beaker_collage::*;

use beaker_collage::pattern::kaleidoscope::{Head, Kaleidoscope, Layer, Source};
use beaker_collage::pattern::Choices;

use crate::cutout::{bounds, cut, Cutter};
use crate::detector::{self, Found};
use crate::geometry::PixelRect;
use crate::overlay::resized;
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

/// The birds, together where their boxes overlap, or all together. Those whose box has less than a
/// fifth of the largest area are in the background and stay there. We compared this limit with others
/// on 66 birds (evaluation/collage/RESULTS.md). None was clearly better than the old one, a quarter, so
/// we chose the one that loses fewer birds.
fn groups(birds: &[detector::Bird], all_together: bool) -> Vec<Vec<&detector::Bird>> {
    let area = |bird: &detector::Bird| bird.body.bbox.area();
    let largest = birds.iter().map(area).fold(0.0, f32::max);
    let birds = birds.iter().filter(|bird| area(bird) >= largest / 5.0);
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
        let mask = cutter.mask_async(photo, Some(&boxes)).await?;
        (cut(&photo.pixels, &mask), mask)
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
        part: Some(part(&bounds, width)),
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

/// A bird whose cutout was saved before. `bounds` is the part that the cutout shows of the photo, which has this `width`.
/// The cutout may have been scaled down. `None` if nothing in it is visible.
pub fn from_cutout(
    pixels: RgbaImage,
    bounds: &PixelRect,
    width: u32,
    bird: &detector::Bird,
) -> Option<Bird> {
    let scale = pixels.width() as f32 / bounds.width.max(1) as f32;
    let mut about = about(&[bird], [bounds.x as f32, bounds.y as f32]);
    about.part = Some(part(bounds, width));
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

/// A part of a photo of this width, in widths of the photo.
fn part(bounds: &PixelRect, width: u32) -> Rect {
    let corner = Point::new(bounds.x as f32, bounds.y as f32);
    let size = Point::new(bounds.width as f32, bounds.height as f32);
    Rect::around([corner, corner + size].map(|point| point / width as f32))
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

/// Where the head of a bird is in its photo, which has this width in pixels, or where it could be if the eye or the bill
/// was not found.
pub fn head_in_photo(bird: &detector::Bird, width: u32) -> Head {
    let bbox = bird.body.bbox;
    let corners = [(bbox.x1, bbox.y1), (bbox.x2, bbox.y2)];
    let body = Rect::around(corners.map(|(x, y)| Point::new(x, y)));
    let head = Head::guess(&about(&[bird], [0.0; 2]), body);
    head.moved(Point::default(), 1.0 / width as f32)
}

/// How well a bird shows its head, from 0 to 1. Flowers and wallpaper are cut from the photo that shows it best.
pub fn shows_head(bird: &detector::Bird) -> f32 {
    /// A head with this many sharp pixels from side to side is large enough for a poster.
    const CRISP: f32 = 300.0;
    let about = about(&[bird], [0.0; 2]);
    let head = about.head.map_or(0.0, |head| head.area.side());
    // The detail is the size of the head divided by the width of edges.
    let sharp = about.detail.map_or(head, |detail| head.min(1.4 * detail));
    let shape = match Head::of(&about) {
        None => 0.1,
        // Seen from the front, the bill is not at the edge of the head, and the petals have no shape.
        Some(_) if about.looks_at_us() => 0.4,
        Some(_) => 1.0,
    };
    (sharp / CRISP).min(1.0) * shape
}

/// The pixels of a part of a photo in sRGB, and which part it is, for a [`Layer`]. There are at most `density` pixels per
/// width of the photo. Where the area reaches beyond an edge, it is what is mirrored there.
pub fn part_of(photo: &Photo, area: Rect, density: f32) -> (RgbImage, Rect) {
    let (width, height) = photo.pixels.dimensions();
    let area = area.folded(Point::new(1.0, height as f32 / width as f32));
    let bounds = |low: f32, high: f32, side: u32| {
        let first = ((low * width as f32) as u32).min(side - 1);
        let end = ((high * width as f32).ceil() as u32).clamp(first + 1, side);
        (first, end - first)
    };
    let (across, down) = (
        bounds(area.left, area.right, width),
        bounds(area.top, area.bottom, height),
    );
    let bounds = PixelRect {
        x: across.0,
        y: down.0,
        width: across.1,
        height: down.1,
    };
    let scale = (density / width as f32).min(1.0);
    let [wide, high] = [across.1, down.1].map(|side| ((side as f32 * scale).round() as u32).max(1));
    let mut pixels = resized(&photo.pixels, bounds, wide, high);
    if let Some(profile) = &photo.icc_profile {
        colors_to_srgb(photo, &mut pixels, Channels::Rgb, profile);
    }
    (pixels, part(&bounds, width))
}

/// A flower or wallpaper from a photo. It is drawn with `source.picture(&piece, size)`.
pub struct FromPhoto {
    pub source: Source,
    pub piece: Kaleidoscope,
    /// From 0 to 1, for choosing the best of several photos.
    pub score: f32,
}

/// Cuts a flower ([`Pattern::Flower`]) or wallpaper ([`Pattern::Tiles`]) of this size from a photo itself, with leaves and
/// sky, of the bird that shows its head best. It needs no cutout. `None` without a bird.
pub fn from_photo(
    photo: &Photo,
    birds: &[detector::Bird],
    pattern: Pattern,
    size: [u32; 2],
    choices: &Choices,
) -> Option<FromPhoto> {
    /// Pixels between the eye and the tip of the bill for finding a good piece.
    const ENOUGH: f32 = 200.0;
    let all = birds.iter().map(|bird| (shows_head(bird), bird));
    let (quality, bird) = all.max_by(|a, b| a.0.total_cmp(&b.0))?;
    let head = head_in_photo(bird, photo.pixels.width());
    let source = |area: Rect, density: f32| {
        let (pixels, area) = part_of(photo, area, density);
        Source::new(vec![Layer::new(pixels, area).into()], head)
    };
    let near = source(head.surroundings(), ENOUGH / head.reach);
    let piece = near.piece(pattern == Pattern::Tiles, choices);
    Some(FromPhoto {
        source: source(piece.area(size), piece.density(size)),
        score: near.score(&piece) * quality,
        piece,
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

#[cfg(test)]
mod tests {
    use super::*;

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
                let mask = cutter.mask(&photo, Some(&boxes)).unwrap();
                let masked = start.elapsed();
                let cutout = cut(&photo.pixels, &mask);
                let cleaned = start.elapsed();
                let PixelRect {
                    x,
                    y,
                    width,
                    height,
                } = bounds(&mask, VISIBLE).unwrap();
                let bird = crop_imm(&cutout, x, y, width, height).to_image();
                assert!(Bird::new(bird, About::default()).is_some());
                println!(
                    "{:>2} MP: mask {masked:.1?}, colors {:.1?}, bird {:.1?}",
                    photo.pixels.width() * photo.pixels.height() / 1_000_000,
                    cleaned - masked,
                    start.elapsed() - cleaned
                );
            }
        }
    }
}
