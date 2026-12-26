//! `beaker collage`

use std::borrow::Cow;
use std::io;
use std::process::ExitCode;

use anyhow::{ensure, Result};
use fast_image_resize::images::{Image, ImageRef};
use fast_image_resize::{PixelType, Resizer};
use image::imageops::{crop_imm, overlay};
use image::{DynamicImage, RgbaImage};
use moxcms::{CmsError, ColorProfile, Layout, TransformOptions};
use serde::Serialize;

use super::{open, print, print_json, Job};
use crate::cli::{Background, Collage, General, ModelArgs, Photos};
use crate::collage::{arrange, tidy, LeftOut, Shape};
use crate::cutout::{cut, on_background, Cutter, Mask};
use crate::detector::{Bird, Detector};
use crate::geometry::PixelRect;
use crate::mark::Origin;
use crate::models::Role;
use crate::outputs::save_collage;
use crate::photo::{real, Photo};
use crate::report::{count, Failure, Findings};

/// Below this the model saw nothing that stands out.
const LEAST_PEAK: f32 = 0.5;
/// What spans less than this share of the box of the bird is something else, such as a toy next to
/// it.
const LEAST_SPAN: f32 = 0.25;
/// A bird is kept with at most this many times the pixels that each has on average on the canvas.
const SPARE: f32 = 6.0;

/// A bird, or some that overlap, without the photo round it.
struct Cut {
    pixels: RgbaImage,
    shape: Shape,
}

/// What became of the birds in one photo.
#[derive(Debug, Serialize)]
struct Used {
    birds: Vec<Placed>,
    /// Why other birds are not in the collage.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    left_out: Vec<String>,
}

#[derive(Debug, Serialize)]
struct Placed {
    /// The place in the collage.
    #[serde(flatten)]
    place: PixelRect,
    /// 1 is as large as in the photo.
    scale: f32,
}

/// The collage itself, told after the photos.
#[derive(Serialize)]
struct Made<'a> {
    collage: Cow<'a, str>,
    width: u32,
    height: u32,
    birds: usize,
}

pub fn run(args: &Collage, general: &General) -> Result<ExitCode> {
    check_output(args)?;
    let photos = Photos {
        photos: args.photos.clone(),
        recursive: args.recursive,
        output_dir: None,
        metadata: false,
        json: args.json,
        permissive: args.permissive,
    };
    let job = Job::new("collage", &photos, general)?;
    let output = real(&args.output);
    ensure!(
        job.sources.iter().all(|photo| real(&photo.path) != output),
        "{} is one of the photos; choose another --output",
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

    let shapes: Vec<Shape> = cuts.iter().map(|cut| cut.shape.clone()).collect();
    let collage = arrange(&shapes, args.size, args.seed);
    let [width, height] = collage.size;
    let mut canvas = RgbaImage::new(width, height);
    let mut places = cuts.iter().zip(&collage.places);
    for (report, count) in &mut reports {
        let used = &mut report.findings;
        for (cut, place) in places.by_ref().take(*count) {
            let [full_width, full_height] = cut.shape.size;
            match place {
                Ok(place) => {
                    let pixels = resized(&cut.pixels, place.width, place.height)?;
                    overlay(&mut canvas, &pixels, place.x.into(), place.y.into());
                    used.birds.push(Placed {
                        place: *place,
                        scale: place.width as f32 / full_width as f32,
                    });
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
    let birds = collage.places.iter().filter(|place| place.is_ok()).count();
    ensure!(birds > 0, "no birds, so there is no collage");
    let picture = match args.background {
        Background::Transparent => DynamicImage::from(canvas),
        Background::Plain(color) => on_background(&canvas, color).into(),
    };
    save_collage(&args.output, &picture)?;
    let made = Made {
        collage: args.output.to_string_lossy(),
        width,
        height,
        birds,
    };
    job.finish(told.and_then(|()| tell(&made, args, general)), failed)
}

fn tell(made: &Made, args: &Collage, general: &General) -> io::Result<()> {
    if args.json {
        print_json(made)
    } else if general.verbosity.is_silent() {
        Ok(())
    } else {
        let (name, birds) = (&made.collage, count(made.birds, "bird"));
        let Made { width, height, .. } = made;
        let why = if [*width, *height] == args.size {
            ""
        } else {
            ", as large as it can be without enlarging them"
        };
        print(&format!(
            "{name}: {birds} on {width} x {height} pixels{why}"
        ))
    }
}

/// Fails if the collage could not be saved, or would replace something else.
fn check_output(args: &Collage) -> Result<()> {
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
    let mask = match &photo.alpha {
        Some(alpha) => Mask {
            alpha: alpha.clone(),
            peak: 1.0,
        },
        None => {
            let boxes = birds.iter().map(|bird| bird.body.bbox);
            let regions: Vec<_> = boxes.filter_map(|b| b.pixels(width, height)).collect();
            let mut mask = cutter.mask(&photo.pixels, &regions)?;
            tidy(&mut mask.alpha);
            mask
        }
    };
    let Some(bounds) = mask.bounds().filter(|_| mask.peak >= LEAST_PEAK) else {
        return Ok(None);
    };
    let PixelRect { x, y, .. } = bounds;
    let pixels = cut(&photo.pixels, &mask.alpha);
    let mut pixels = crop_imm(&pixels, x, y, bounds.width, bounds.height).to_image();

    let at_edge = [
        x <= 2,
        y <= 2,
        x + bounds.width + 2 >= width,
        y + bounds.height + 2 >= height,
    ];
    let is_trimmed = photo.alpha.is_some() && at_edge == [true; 4];
    let angles = birds.iter().filter_map(|bird| {
        let head = bird.head.and_then(|head| head.angle_degrees);
        head.or(bird.body.angle_degrees)
    });
    let right: f32 = angles.map(|angle| angle.to_radians().cos()).sum();
    let shape = Shape::new(
        &pixels,
        // The edges of a trimmed cutout say nothing about the photo.
        at_edge.map(|at_edge| at_edge && !is_trimmed),
        right / birds.len().max(1) as f32,
    );
    let boxes: f32 = birds.iter().map(|bird| bird.body.bbox.area()).sum();
    let span = bounds.width as f32 * bounds.height as f32;
    if photo.alpha.is_none() && (shape.is_box() || span < LEAST_SPAN * boxes) {
        return Ok(None);
    }
    if let Some(profile) = &photo.icc_profile {
        to_srgb(&mut pixels, profile).unwrap_or_else(|error| {
            log::warn!(
                "Cannot use the colour profile of a photo, so its colours may be off: {error}"
            )
        });
    }
    Ok(Some(Cut { pixels, shape }))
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
    for cut in cuts {
        let (width, height) = cut.pixels.dimensions();
        let times = (width as f32 * height as f32 / most).sqrt();
        // Not a little after each photo.
        if times > 1.5 {
            let side = |side: u32| ((side as f32 / times) as u32).max(1);
            cut.pixels = resized(&cut.pixels, side(width), side(height))?;
        }
    }
    Ok(())
}

fn resized(pixels: &RgbaImage, width: u32, height: u32) -> Result<RgbaImage> {
    let from = ImageRef::new(pixels.width(), pixels.height(), pixels, PixelType::U8x4)?;
    let mut to = Image::new(width, height, PixelType::U8x4);
    // By default this weighs colours by opacity.
    Resizer::new().resize(&from, &mut to, None)?;
    Ok(RgbaImage::from_raw(width, height, to.into_vec()).expect("four bytes per pixel"))
}

impl Findings for Used {
    fn line(&self) -> String {
        let birds = self.birds.iter().map(|bird| {
            let PixelRect { width, height, .. } = bird.place;
            format!("{width} x {height} pixels")
        });
        let left_out = self.left_out.iter().map(|why| format!("left out: {why}"));
        let parts: Vec<String> = birds.chain(left_out).collect();
        if parts.is_empty() {
            return "no birds".to_string();
        }
        parts.join("; ")
    }
}
