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
//!     birds.extend(cut_out(photo, found, cutter, None)?.into_iter().flatten());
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
use crate::geometry::{BBox, PixelRect};
use crate::overlay::resized;
use crate::photo::Photo;
use crate::scene::{Label, Pose};
use crate::sort::Sort;
use crate::species::Name;

/// What spans less than this fraction of the bounding box of the bird is something else, such as a toy
/// next to it.
const LEAST_SPAN: f32 = 0.25;
/// A bird is kept with at most this many times the pixels that each has on average on the canvas.
const SPARE: f32 = 6.0;
/// 1 MB for each bird.
const PATTERN: f32 = 250_000.0;
/// Opacity that counts as part of a bird: a tenth can hardly be seen.
const VISIBLE: u8 = 25;
/// How much of the photo around the birds is needed to cut them out, as a fraction of their size. The model and
/// `surroundings` look at a little less.
const AROUND: f32 = 0.3;

/// Cuts the birds out of a photo. Birds that overlap stay together as one. `None` for those that do not stand out from the
/// background. If their longer side has more than `most` pixels, they are scaled down before that, which saves most of the
/// time and memory for large birds.
#[cfg(not(target_arch = "wasm32"))]
pub fn cut_out(
    photo: &Photo,
    birds: &[detector::Bird],
    cutter: &Cutter,
    most: Option<u32>,
) -> Result<Vec<Option<Bird>>> {
    crate::ask::now(cut_out_async(photo, birds, cutter, most))
}

/// `cut_out` for a browser, where running a model does not block.
pub async fn cut_out_async(
    photo: &Photo,
    birds: &[detector::Bird],
    cutter: &Cutter,
    most: Option<u32>,
) -> Result<Vec<Option<Bird>>> {
    let mut cuts = Vec::new();
    for group in groups(birds, photo.alpha.is_some()) {
        cuts.push(cut_group(photo, &group, cutter, most).await?);
    }
    Ok(cuts)
}

/// The birds that `cut_out` cuts out. Those whose box has less than a fifth of the largest area are in the background and
/// stay there. We compared this limit with others on 66 birds (evaluation/collage/RESULTS.md). None was clearly better
/// than the old one, a quarter, so we chose the one that loses fewer birds.
pub fn in_front(birds: &[detector::Bird]) -> impl Iterator<Item = &detector::Bird> {
    let area = |bird: &detector::Bird| bird.body.bbox.area();
    let largest = birds.iter().map(area).fold(0.0, f32::max);
    birds.iter().filter(move |bird| area(bird) >= largest / 5.0)
}

/// The birds in front, together where their boxes overlap, or all together.
fn groups(birds: &[detector::Bird], all_together: bool) -> Vec<Vec<&detector::Bird>> {
    let birds = in_front(birds);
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
    most: Option<u32>,
) -> Result<Option<Bird>> {
    let (width, height) = photo.pixels.dimensions();
    // What comes below is about the part of the photo that starts at this corner, after scaling it.
    let (mut corner, mut scale) = ([0; 2], 1.0);
    let (mut least, mut place) = (0.0, None);
    let ready = photo.with_alpha().zip(photo.alpha.clone());
    let (pixels, mask) = if let Some(ready) = ready {
        ready
    } else {
        let boxes = birds.iter().map(|bird| bird.body.bbox);
        let Some(all) = boxes.clone().reduce(|a, b| a.joined(&b)) else {
            return Ok(None);
        };
        let Some(near) = all.padded(AROUND).pixels(width, height) else {
            return Ok(None);
        };
        corner = [near.x, near.y];
        if let Some(most) = most {
            scale = (most as f32 / all.width().max(all.height())).min(1.0);
        }
        let side = |side: u32| ((side as f32 * scale).round() as u32).max(1);
        let seen = resized(&photo.pixels, near, side(near.width), side(near.height));
        let boxes = Vec::from_iter(boxes.map(|b| {
            let [x1, x2] = [b.x1, b.x2].map(|x| (x - near.x as f32) * scale);
            let [y1, y2] = [b.y1, b.y2].map(|y| (y - near.y as f32) * scale);
            BBox::new(x1, y1, x2, y2)
        }));
        least = LEAST_SPAN * boxes.iter().map(|b| b.area()).sum::<f32>();
        let mask = cutter.mask_of(&seen, Some(&boxes)).await?;
        let cutout = cut(&seen, &mask);
        place = Some(seen);
        (cutout, mask)
    };
    let is_clear = |span: &PixelRect| span.width as f32 * span.height as f32 >= least;
    let Some(bounds) = bounds(&mask, VISIBLE).filter(is_clear) else {
        return Ok(None);
    };
    let PixelRect { x, y, .. } = bounds;
    // The part ends far from the birds, unless the photo ends there.
    let at_edge = [
        x <= 2,
        y <= 2,
        x + bounds.width + 2 >= mask.width(),
        y + bounds.height + 2 >= mask.height(),
    ];
    let mut pixels = crop_imm(&pixels, x, y, bounds.width, bounds.height).to_image();
    if let Some(profile) = &photo.icc_profile {
        colors_to_srgb(photo, &mut pixels, Channels::Rgba, profile);
    }
    // The edges of a trimmed cutout say nothing about the photo.
    let is_trimmed = photo.alpha.is_some() && at_edge == [true; 4];
    let in_photo = |side: u32| (side as f32 / scale).round() as u32;
    let [left, top] = [corner[0] + in_photo(x), corner[1] + in_photo(y)];
    let shown = PixelRect {
        x: left,
        y: top,
        width: in_photo(bounds.width).min(width - left),
        height: in_photo(bounds.height).min(height - top),
    };
    let about = About {
        part: Some(part(&shown, width)),
        at_edge: at_edge.map(|at_edge| at_edge && !is_trimmed),
        surroundings: place.and_then(|place| surroundings(&place, &mask, &bounds)),
        ..about(birds, [shown.x as f32, shown.y as f32], scale)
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
    let about = About {
        part: Some(part(bounds, width)),
        ..about(&[bird], [bounds.x as f32, bounds.y as f32], scale)
    };
    Bird::new(pixels, about)
}

/// A part of a photo of this width, in widths of the photo.
fn part(bounds: &PixelRect, width: u32) -> Rect {
    let corner = Point::new(bounds.x as f32, bounds.y as f32);
    let size = Point::new(bounds.width as f32, bounds.height as f32);
    Rect::around([corner, corner + size].map(|point| point / width as f32))
}

/// What the models know about a bird, in a crop that starts at this corner of the photo and is then scaled. Of birds that
/// overlap, no head is known, because each looks somewhere else. But they nearly always do the same.
fn about(birds: &[&detector::Bird], [left, top]: [f32; 2], scale: f32) -> About {
    // The detector may see no bird in a ready cutout.
    let [bird] = birds else {
        let pose = pose_of(birds);
        return About {
            others: birds.len().saturating_sub(1),
            pose: pose.map(|pose| pose.name),
            pose_sure: pose.map(|pose| pose.confidence),
            names: names_of(birds),
            ..About::default()
        };
    };
    let part = |found: &Found| Part {
        area: Rect {
            left: (found.bbox.x1 - left) * scale,
            top: (found.bbox.y1 - top) * scale,
            right: (found.bbox.x2 - left) * scale,
            bottom: (found.bbox.y2 - top) * scale,
        },
        confidence: found.confidence,
    };
    About {
        head: bird.head.as_ref().map(part),
        eyes: bird.eyes.iter().map(part).collect(),
        bill: bird.beak.as_ref().map(part),
        head_angle: bird.head.as_ref().and_then(|head| head.angle_degrees),
        body_angle: bird.body.angle_degrees,
        detail: bird.sharpness.and_then(|judged| judged.sharpness.detail),
        pose: bird.body.pose.map(|pose| pose.name),
        pose_sure: bird.body.pose.map(|pose| pose.confidence),
        joints: bird
            .joints
            .map(|joints| joints.moved(|at| (at - Point::new(left, top)) * scale)),
        names: names_of(birds),
        ..About::default()
    }
}

/// The pose of birds that overlap. In 91% of 4,762 such groups, the detector reported a single one. In most others, it was
/// uncertain whether they were in the water or beside it, so the pose with the most votes counts.
fn pose_of(birds: &[&detector::Bird]) -> Option<Label<Pose>> {
    let poses = Vec::from_iter(birds.iter().filter_map(|bird| bird.body.pose));
    let votes = |name: Pose| {
        let same = poses.iter().filter(move |pose| pose.name == name);
        same.map(|pose| pose.confidence)
    };
    let all = poses.iter().map(|pose| pose.name);
    let name = all.max_by(|a, b| votes(*a).sum::<f32>().total_cmp(&votes(*b).sum()))?;
    let confidence = votes(name).sum::<f32>() / votes(name).count() as f32;
    Some(Label { name, confidence })
}

/// The name of the birds in a crop, or their names from left to right: `Mallard and Eurasian Coot`. `None` if one of
/// them has no name.
fn names_of(birds: &[&detector::Bird]) -> Option<Names> {
    let mut birds = birds.to_vec();
    birds.order_by(|a, b| a.body.bbox.x1.total_cmp(&b.body.bbox.x1));
    let mut names: Vec<&Name> = Vec::new();
    for bird in birds {
        let name = bird.species.as_ref()?.name.as_ref()?;
        if names
            .iter()
            .all(|known| known.scientific != name.scientific)
        {
            names.push(name);
        }
    }
    // Beside the name of a species, that of its genus or family says nothing.
    let is_wider = |group: &str, name: &Name| {
        let in_genus = name.scientific.strip_prefix(group);
        let family = Names::from(name).family;
        name.scientific != group
            && (in_genus.is_some_and(|rest| rest.starts_with(' '))
                || family.as_deref() == Some(group))
    };
    let all = names.clone();
    names.retain(|one| !all.iter().any(|name| is_wider(&one.scientific, name)));
    // More would not fit below a bird.
    let joined = |names: Vec<&str>| match names[..] {
        [first, second] => format!("{first} and {second}"),
        [first, second, ..] => format!("{first}, {second} and others"),
        _ => names.concat(),
    };
    let english: Option<Vec<&str>> = names.iter().map(|name| name.english.as_deref()).collect();
    let scientific = names.iter().map(|name| name.scientific.as_str()).collect();
    let mut families = names.iter().map(|name| Names::from(*name).family);
    let family = families.next()?;
    let is_same = families.all(|other| other == family);
    let traits = match names[..] {
        [name] => crate::traits::of(&name.scientific),
        _ => None,
    };
    Some(Names {
        english: english.map(joined),
        scientific: joined(scientific),
        family: family.filter(|_| is_same),
        traits,
    })
}

impl From<&Name> for Names {
    fn from(name: &Name) -> Self {
        Self {
            english: name.english.clone(),
            scientific: name.scientific.clone(),
            family: name.family().map(|family| family.scientific.into()),
            traits: crate::traits::of(&name.scientific),
        }
    }
}

/// The typical color of the place around a bird.
fn surroundings(pixels: &RgbImage, mask: &GrayImage, bounds: &PixelRect) -> Option<[u8; 3]> {
    /// How much of the photo to look at, in sizes of the bird, and how many pixels from side to side.
    const MARGIN: u32 = 4;
    const SAMPLES: u32 = 200;
    let (width, height) = pixels.dimensions();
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
    print::typical(around.map(|(x, y)| pixels.get_pixel(x, y).0))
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
    let head = Head::guess(&about(&[bird], [0.0; 2], 1.0), body);
    head.moved(Point::default(), 1.0 / width as f32)
}

/// How well a bird shows its head, from 0 to 1. Flowers and wallpaper are cut from the photo that shows it best.
pub fn shows_head(bird: &detector::Bird) -> f32 {
    /// A head with this many sharp pixels from side to side is large enough for a poster.
    const CRISP: f32 = 300.0;
    let about = about(&[bird], [0.0; 2], 1.0);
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
        let known = about(&[&bird], [100.0, 50.0], 1.0);
        let head = known.head.unwrap();
        assert_eq!((head.area.left, head.area.bottom), (200.0, 100.0));
        assert_eq!(
            (known.head_angle, known.body_angle),
            (Some(10.0), Some(350.0))
        );
        assert_eq!((known.eyes.len(), known.bill), (1, None));
        assert!(known.is_flying());
        assert_eq!(known.names.unwrap().scientific, "Pica");
        let both = about(&[&bird, &bird], [0.0; 2], 1.0);
        assert_eq!((both.others, both.head), (1, None));
        let both = both.names.unwrap();
        assert_eq!(both.scientific, "Pica");
        assert_eq!(both.traits, crate::traits::of("Pica"));
        assert_eq!(about(&[], [0.0; 2], 1.0), About::default());
        let mut other = bird.clone();
        other.body.bbox.x1 = 0.0;
        let name = other.species.as_mut().unwrap().name.as_mut().unwrap();
        name.scientific = "Corvus".into();
        let names = |birds: &[&detector::Bird]| Some(about(birds, [0.0; 2], 1.0).names?.scientific);
        let all = names(&[&bird, &other, &bird]);
        assert_eq!(all.unwrap(), "Corvus and Pica"); // From left to right
        let family = |birds: &[&detector::Bird]| about(birds, [0.0; 2], 1.0).names?.family;
        assert_eq!(family(&[&bird, &other]).unwrap(), "Corvidae");
        let two = about(&[&bird, &other], [0.0; 2], 1.0).names.unwrap();
        assert_eq!(two.traits, None); // A magpie and a crow differ in size
        let mut group = other.clone();
        let name = group.species.as_mut().unwrap().name.as_mut().unwrap();
        name.scientific = "Corvidae".into();
        assert_eq!(names(&[&bird, &group]).unwrap(), "Pica"); // Magpies are in this family
        let mut species = bird.clone();
        let name = species.species.as_mut().unwrap().name.as_mut().unwrap();
        name.scientific = "Pica pica".into();
        assert_eq!(names(&[&bird, &species]).unwrap(), "Pica pica"); // `bird` is only known to be a magpie
        let mut third = other.clone();
        let name = third.species.as_mut().unwrap().name.as_mut().unwrap();
        name.scientific = "Larus".into();
        let all = names(&[&bird, &other, &third]);
        assert_eq!(all.unwrap(), "Corvus, Larus and others"); // Not too long for a caption
        assert_eq!(family(&[&bird, &third]), None);
        other.species = None;
        assert_eq!(names(&[&bird, &other]), None);

        // What most of them do, if the detector is sure of some.
        let pose = |poses: &[Option<(Pose, f32)>]| {
            let birds = Vec::from_iter(poses.iter().map(|pose| {
                let mut bird = bird.clone();
                let label = |(name, confidence)| Label { name, confidence };
                bird.body.pose = pose.map(label);
                bird
            }));
            let about = about(&Vec::from_iter(&birds), [0.0; 2], 1.0);
            about.pose.zip(about.pose_sure)
        };
        let [ground, water] = [Pose::OnGround, Pose::InWater];
        assert_eq!(pose(&[None, None]), None);
        assert_eq!(pose(&[None, Some((ground, 0.75))]), Some((ground, 0.75)));
        let most = [(ground, 0.5), (water, 0.9), (ground, 1.0)].map(Some);
        assert_eq!(pose(&most), Some((ground, 0.75)));
        bird.body.pose = None;
        assert_eq!(about(&[&bird], [0.0; 2], 1.0).pose, None);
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

    /// The magpie of the example in a photo that is so many times as large.
    fn large_magpie(times: u32) -> (Cutter, Photo, detector::Bird) {
        use crate::models::{locate, Choice, Role};
        use image::imageops::{resize, FilterType};

        let choice = Choice::from_env(Role::Cutout);
        let file = locate(Role::Cutout, &choice, &Default::default());
        let (cutter, mut photo, bird) = crate::cutout::tests::magpie(file);
        let (width, height) = photo.pixels.dimensions();
        let (width, height) = (width * times, height * times);
        photo.pixels = resize(&photo.pixels, width, height, FilterType::Triangle);
        let [x1, y1, x2, y2] = [bird.x1, bird.y1, bird.x2, bird.y2].map(|side| side * times as f32);
        let [middle, low] = [x1 + 0.25 * (x2 - x1), y1 + 0.3 * (y2 - y1)];
        let line = format!(
            r#"{{"bbox":{{"x1":{x1},"y1":{y1},"x2":{x2},"y2":{y2}}},
                "head":{{"bbox":{{"x1":{x1},"y1":{y1},"x2":{middle},"y2":{low}}}}}}}"#
        );
        (cutter, photo, serde_json::from_str(&line).unwrap())
    }

    #[test]
    #[ignore = "needs the model"]
    fn a_large_bird_stays_the_same_with_fewer_pixels() {
        let (cutter, photo, bird) = large_magpie(3);
        let [large, small] = [None, Some(700)].map(|most| {
            let birds = cut_out(&photo, std::slice::from_ref(&bird), &cutter, most).unwrap();
            birds.into_iter().flatten().next().unwrap()
        });
        let longest = |bird: &Bird| bird.pixels.width().max(bird.pixels.height());
        assert!(longest(&large) > 1750, "{}", longest(&large));
        assert!(
            (625..=715).contains(&longest(&small)),
            "{}",
            longest(&small)
        );
        let [(a, b), (c, d)] = [large.head.unwrap(), small.head.unwrap()];
        assert!((a - c).length() < 0.02 && (b - d).abs() < 0.02);
        let sides = |bird: &Bird| {
            let part = bird.about.part.unwrap();
            [part.left, part.top, part.right, part.bottom]
        };
        for (a, b) in sides(&large).into_iter().zip(sides(&small)) {
            assert!((a - b).abs() < 0.003, "{a} {b}");
        }
        let difference = |k: usize| {
            let [a, b] = [&large, &small].map(|bird| bird.about.surroundings.unwrap()[k]);
            a.abs_diff(b)
        };
        assert!((0..3).all(|k| difference(k) < 12));
    }

    /// How long a bird takes at full size and in a collage, with one thread as in many browsers:
    /// `RAYON_NUM_THREADS=1 cargo test --release --lib collage::tests::speed -- --ignored --nocapture`
    #[test]
    #[ignore = "a measurement"]
    fn speed() {
        for times in [1, 2, 4] {
            let (cutter, photo, bird) = large_magpie(times);
            let (width, height) = photo.pixels.dimensions();
            for most in [None, Some(1100)] {
                let mut seconds = Vec::from_iter((0..5).map(|_| {
                    let start = std::time::Instant::now();
                    let birds = cut_out(&photo, std::slice::from_ref(&bird), &cutter, most);
                    assert!(birds.unwrap()[0].is_some());
                    start.elapsed().as_secs_f64()
                }));
                seconds.sort_by(f64::total_cmp);
                let photo = f64::from(width * height) / 1e6;
                println!("{photo:>4.1} MP, {most:?}: {:.2} s", seconds[2]);
            }
        }
    }
}
