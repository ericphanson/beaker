//! `beaker collage`

use std::io;
use std::process::ExitCode;

use anyhow::{ensure, Result};
use fast_image_resize::images::{Image, ImageRef};
use fast_image_resize::{PixelType, Resizer};
use image::imageops::{crop_imm, overlay};
use image::{DynamicImage, RgbaImage};
use moxcms::{CmsError, ColorProfile, Layout, TransformOptions};
use serde::Serialize;
use serde_json::json;

use super::{open, print, print_json, Job};
use crate::cli::{Background, Collage, General, ModelArgs, Photos};
use crate::collage::{arrange, cut_tidily, LeftOut, Shape, VISIBLE};
use crate::cutout::{bounds, on_background, Cutter};
use crate::detector::{Bird, Detector};
use crate::geometry::PixelRect;
use crate::mark::Origin;
use crate::models::Role;
use crate::outputs::save_collage;
use crate::photo::{real, Photo};
use crate::progress;
use crate::report::{count, Failure, Findings};

/// What spans less than this share of the box of the bird is something else, such as a toy next to
/// it.
const LEAST_SPAN: f32 = 0.25;
/// A bird is kept with at most this many times the pixels that each has on average on the canvas.
const SPARE: f32 = 6.0;

/// A bird, or some that overlap, without the photo round it, and how many they are.
type Cut = (RgbaImage, Shape, usize);

/// What became of the birds in one photo.
#[derive(Debug, Serialize)]
struct Used {
    /// Their places in the collage.
    birds: Vec<PixelRect>,
    /// Why other birds are not in the collage.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    left_out: Vec<String>,
}

pub fn run(args: &Collage, general: &General) -> Result<ExitCode> {
    check_arguments(args)?;
    let photos = Photos {
        photos: args.photos.clone(),
        recursive: args.recursive,
        output_dir: None,
        metadata: false,
        json: args.json,
        permissive: args.permissive,
    };
    let mut job = Job::new("collage", &photos, general)?;
    job.saves = true;
    let output = real(&args.output);
    ensure!(
        job.sources.iter().all(|photo| real(&photo.path) != output),
        "{} is also one of the photos; choose another --output",
        args.output.display()
    );
    let mut detector = Detector::new(open(Role::Detect, &ModelArgs::default(), general)?)?;
    let mut cutter = Cutter::new(open(Role::Cutout, &ModelArgs::default(), general)?)?;
    let options = args.search.options(0);

    let mut failed = 0;
    let mut reports = Vec::new();
    let mut cuts = Vec::new();
    let told = job.each(
        |photo| {
            let birds = detector.find(&photo.pixels, options)?;
            let groups = groups(&birds, photo.alpha.is_some());
            let cuts = groups
                .iter()
                .map(|group| cut_out(photo, group, &mut cutter));
            cuts.collect::<Result<Vec<_>>>()
        },
        |saver, photo, cuts| {
            let unclear = cuts.iter().filter(|cut| cut.is_none()).count();
            let used = Used {
                birds: Vec::new(),
                left_out: vec!["does not stand out from the background".into(); unclear],
            };
            Ok((saver.report(photo, used), cuts))
        },
        |source, result| match result {
            Ok((report, new)) => {
                let before = cuts.len();
                cuts.extend(new.into_iter().flatten());
                reports.push((report, cuts.len() - before));
                save_memory(&mut cuts, args.size).map_err(io::Error::other)
            }
            Err(error) => {
                failed += 1;
                job.tell_failure(&Failure::new(source, &error))
            }
        },
    );
    if told.is_err() || (failed > 0 && failed == job.sources.len()) {
        return job.finish(told, failed);
    }

    let shapes: Vec<Shape> = cuts.iter().map(|(_, shape, _)| shape.clone()).collect();
    let collage = arrange(&shapes, args.size, args.seed, &progress::watch())?;
    let [width, height] = collage.size;
    let mut canvas = RgbaImage::new(width, height);
    let mut places = cuts.iter().zip(&collage.places);
    let mut birds = 0;
    for (report, count) in &mut reports {
        let used = &mut report.findings;
        for ((pixels, shape, together), place) in places.by_ref().take(*count) {
            let [full_width, full_height] = shape.size;
            match place {
                Ok(place) => {
                    let pixels = resized(pixels, [place.width, place.height])?;
                    overlay(&mut canvas, &pixels, place.x.into(), place.y.into());
                    used.birds.push(*place);
                    birds += together;
                }
                Err(LeftOut::Small) => used.left_out.push(format!(
                    "too small beside the others ({full_width} x {full_height} pixels)"
                )),
                Err(LeftOut::Cut) => used.left_out.push(
                    "cut off by the edge of the photo, and no room at the edge of the collage"
                        .into(),
                ),
            }
        }
    }
    let told = reports.iter().try_for_each(|(report, _)| job.tell(report));
    ensure!(birds > 0, "no birds, so there is no collage");
    let picture = match args.background {
        Background::Transparent => DynamicImage::from(canvas),
        Background::Plain(color) => on_background(&canvas, color).into(),
    };
    save_collage(&args.output, &picture)?;

    let name = args.output.to_string_lossy();
    let told = told.and_then(|()| {
        if args.json {
            let made = json!({"collage": name, "width": width, "height": height, "birds": birds});
            return print_json(&made);
        }
        if general.verbosity.is_silent() {
            return Ok(());
        }
        let why = if collage.size == args.size {
            ""
        } else {
            ", as large as it can be without enlarging them"
        };
        let birds = count(birds, "bird");
        print(&format!(
            "{name}: {birds} on {width} x {height} pixels{why}"
        ))
    });
    job.finish(told, failed)
}

/// Fails if the collage could not be saved, or would replace something else.
fn check_arguments(args: &Collage) -> Result<()> {
    let extension = args.output.extension().unwrap_or_default();
    let extension = extension.to_string_lossy().to_lowercase();
    ensure!(
        ["png", "jpg", "jpeg"].contains(&extension.as_str()),
        "--output names the picture to make: end it in .png or .jpg"
    );
    ensure!(
        extension == "png" || args.background != Background::Transparent,
        "a JPEG cannot be transparent: end the name of the --output in .png"
    );
    ensure!(
        Origin::many().may_write(&args.output),
        "{} exists and is not a collage as beaker made it; choose another --output",
        args.output.display()
    );
    Ok(())
}

/// The birds, together where their boxes overlap, or all together. Those less than half as long as
/// the largest are in the background and stay there.
fn groups(birds: &[Bird], all_together: bool) -> Vec<Vec<&Bird>> {
    let area = |bird: &Bird| bird.body.bbox.area();
    let largest = birds.iter().map(area).fold(0.0, f32::max);
    let birds = birds.iter().filter(|bird| area(bird) >= largest / 4.0);
    if all_together {
        return vec![birds.collect()];
    }
    let mut groups: Vec<Vec<&Bird>> = Vec::new();
    for bird in birds {
        let overlaps = |other: &&Bird| other.body.bbox.intersection(&bird.body.bbox) > 0.0;
        let (near, apart): (Vec<_>, Vec<_>) =
            (groups.into_iter()).partition(|group| group.iter().any(overlaps));
        groups = apart;
        groups.push(near.into_iter().flatten().chain([bird]).collect());
    }
    groups
}

/// Cuts out some birds, or takes all that a ready cutout shows. `None` if they are not clear.
fn cut_out(photo: &Photo, birds: &[&Bird], cutter: &mut Cutter) -> Result<Option<Cut>> {
    let (width, height) = photo.pixels.dimensions();
    let mut least = 0.0;
    let ready = photo.with_alpha().zip(photo.alpha.clone());
    let (pixels, mask) = if let Some((pixels, alpha)) = ready {
        (pixels, alpha)
    } else {
        let boxes = birds.iter().map(|bird| bird.body.bbox);
        least = LEAST_SPAN * boxes.clone().map(|b| b.area()).sum::<f32>();
        let regions: Vec<_> = boxes.filter_map(|b| b.pixels(width, height)).collect();
        let mut mask = cutter.mask(&photo.pixels, &regions)?;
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
    // The edges of a trimmed cutout say nothing about the photo.
    let is_trimmed = photo.alpha.is_some() && at_edge == [true; 4];
    let angles = birds.iter().filter_map(|bird| {
        let head = bird.head.and_then(|head| head.angle_degrees);
        head.or(bird.body.angle_degrees)
    });
    let right: f32 = angles.map(|angle| angle.to_radians().cos()).sum();
    // The detector may see no bird in a ready cutout.
    let together = birds.len().max(1);

    let mut pixels = crop_imm(&pixels, x, y, bounds.width, bounds.height).to_image();
    let shape = Shape::new(
        &pixels,
        at_edge.map(|at_edge| at_edge && !is_trimmed),
        right / together as f32,
    );
    if let Some(profile) = &photo.icc_profile {
        to_srgb(&mut pixels, profile).unwrap_or_else(|error| {
            let photo = photo.path.display();
            log::warn!("{photo}: colours may be off, as its colour profile does not work: {error}")
        });
    }
    Ok(Some((pixels, shape, together)))
}

/// Photos of different cameras meet in one picture, which can have only one profile.
fn to_srgb(pixels: &mut RgbaImage, profile: &[u8]) -> Result<(), CmsError> {
    let profile = ColorProfile::new_from_slice(profile)?;
    let (rgba, srgb) = (Layout::Rgba, ColorProfile::new_srgb());
    let transform =
        profile.create_transform_8bit(rgba, &srgb, rgba, TransformOptions::default())?;
    transform.transform(&pixels.clone(), pixels)
}

/// Shrinks the birds that have many more pixels than the canvas has for each.
fn save_memory(cuts: &mut [Cut], [width, height]: [u32; 2]) -> Result<()> {
    let most = SPARE * width as f32 * height as f32 / cuts.len() as f32;
    for (pixels, shape, _) in cuts {
        let [width, height] = shape.size;
        let times = (width as f32 * height as f32 / most).sqrt();
        // Not a little after each photo.
        if times > 1.5 {
            shape.size = [width, height].map(|side| ((side as f32 / times) as u32).max(1));
            *pixels = resized(pixels, shape.size)?;
        }
    }
    Ok(())
}

fn resized(pixels: &RgbaImage, [width, height]: [u32; 2]) -> Result<RgbaImage> {
    let from = ImageRef::new(pixels.width(), pixels.height(), pixels, PixelType::U8x4)?;
    let mut to = Image::new(width, height, PixelType::U8x4);
    // By default this weighs colours by opacity.
    Resizer::new().resize(&from, &mut to, None)?;
    Ok(RgbaImage::from_raw(width, height, to.into_vec()).expect("four bytes per pixel"))
}

impl Findings for Used {
    fn line(&self) -> String {
        let birds = self.birds.iter();
        let birds = birds.map(|bird| format!("{} x {} pixels", bird.width, bird.height));
        let left_out = self.left_out.iter().map(|why| format!("left out: {why}"));
        let parts: Vec<String> = birds.chain(left_out).collect();
        if parts.is_empty() {
            return "no birds".to_string();
        }
        parts.join("; ")
    }
}
