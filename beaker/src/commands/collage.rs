//! `beaker collage`

use std::io;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{bail, ensure, Result};
use fast_image_resize::images::{Image, ImageRef};
use fast_image_resize::{PixelType, Resizer};
use image::imageops::{crop_imm, overlay};
use image::{DynamicImage, GrayImage, RgbaImage};
use moxcms::{ColorProfile, Layout, TransformOptions};
use serde::Serialize;

use super::{open, print, print_json, Job};
use crate::cli::{Background, Collage, General, ModelArgs, Photos};
use crate::collage::{arrange, tidy, LeftOut, Shape};
use crate::cutout::{cut, on_background, Cutter, Mask};
use crate::detector::{Bird, Detector};
use crate::geometry::PixelRect;
use crate::models::Role;
use crate::outputs::{is_collage, save_collage};
use crate::photo::Photo;
use crate::report::{count, Failure, Findings};

/// Below this the model saw nothing that stands out.
const LEAST_PEAK: f32 = 0.5;
/// Pixels round a bird that tell the colour of its background.
const SURROUNDINGS: u32 = 48;
/// A bird is kept with at most this many times the pixels that each has on average on the canvas.
const SPARE: f32 = 6.0;

/// A bird, or some that overlap, in a photo.
struct Found {
    alpha: GrayImage,
    /// The place of `alpha` in the photo.
    view: PixelRect,
    facing: f32,
}

/// The same without the photo round it.
struct Cut {
    pixels: RgbaImage,
    shape: Shape,
}

/// What became of the birds in one photo.
#[derive(Debug, Default, Serialize)]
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

/// The collage itself, after the photos.
#[derive(Serialize)]
struct Made<'a> {
    collage: &'a Path,
    width: u32,
    height: u32,
    birds: usize,
}

pub fn run(args: &Collage, general: &General) -> Result<ExitCode> {
    let photos = Photos {
        photos: args.photos.clone(),
        recursive: args.recursive,
        output_dir: None,
        metadata: false,
        json: args.json,
        permissive: args.permissive,
    };
    let mut job = Job::new("collage", &photos, general);
    check_output(args)?;
    // Earlier collages lie among the photos.
    job.sources.retain(|source| !is_collage(&source.path));
    let mut detector = Detector::new(open(Role::Detect, &ModelArgs::default(), general)?)?;
    let mut cutter = Cutter::new(open(Role::Cutout, &ModelArgs::default(), general)?)?;
    let options = args.search.options(0);

    let mut failed = 0;
    let mut reports = Vec::new();
    let mut cuts = Vec::new();
    let told = job.each(
        |photo| find(photo, &detector.find(&photo.pixels, options)?, &mut cutter),
        |saver, photo, found| {
            let mut used = Used::default();
            let mut cuts = Vec::new();
            for found in found {
                match found
                    .map(|found| cut_out(photo, found, args.size))
                    .transpose()?
                {
                    Some(cut) if photo.alpha.is_some() || !cut.shape.is_box() => cuts.push(cut),
                    _ => used
                        .left_out
                        .push("does not stand out from the background".into()),
                }
            }
            Ok((saver.report(photo, used), cuts))
        },
        |source, result| match result {
            Ok((report, new)) => {
                reports.push((report, new.len()));
                cuts.extend(new);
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
    ensure!(!cuts.is_empty(), "no birds, so there is no collage");

    let shapes: Vec<Shape> = cuts.iter().map(|cut| cut.shape.clone()).collect();
    let collage = arrange(&shapes, args.size, args.seed);
    let (width, height) = collage.size;
    let mut canvas = RgbaImage::new(width, height);
    let mut places = cuts.iter().zip(&collage.places);
    let mut birds = 0;
    for (report, count) in &mut reports {
        let used = &mut report.findings;
        for (cut, place) in places.by_ref().take(*count) {
            match place {
                Ok(place) => {
                    let pixels = resized(&cut.pixels, place.width, place.height)?;
                    overlay(&mut canvas, &pixels, place.x.into(), place.y.into());
                    birds += 1;
                    used.birds.push(Placed {
                        place: *place,
                        scale: place.width as f32 / cut.shape.size.0 as f32,
                    });
                }
                Err(LeftOut::Small) => {
                    let (width, height) = cut.shape.size;
                    let why = format!("too small beside the others ({width} x {height} pixels)");
                    used.left_out.push(why);
                }
                Err(LeftOut::Cut) => used.left_out.push(
                    "cut off by the edge of the photo, and no room at the edge of the collage"
                        .into(),
                ),
            }
        }
    }
    let told = reports.iter().try_for_each(|(report, _)| job.tell(report));
    ensure!(birds > 0, "no bird is left, so there is no collage");
    let picture = match args.background {
        Background::Transparent => DynamicImage::from(canvas),
        Background::Plain(color) => on_background(&canvas, color).into(),
    };
    save_collage(&args.output, &picture)?;
    let told = told.and_then(|()| {
        let output = &args.output;
        if args.json {
            print_json(&Made {
                collage: output,
                width,
                height,
                birds,
            })
        } else if general.verbosity.is_silent() {
            Ok(())
        } else {
            let birds = count(birds, "bird");
            print(&format!(
                "{}: {birds} on {width} x {height} pixels",
                output.display()
            ))
        }
    });
    job.finish(told, failed)
}

/// Fails if the collage could not be saved, or would replace something else.
fn check_output(args: &Collage) -> Result<()> {
    let output: &PathBuf = &args.output;
    let extension = output.extension().unwrap_or_default().to_ascii_lowercase();
    let is_jpeg = extension == "jpg" || extension == "jpeg";
    ensure!(
        is_jpeg || extension == "png",
        "--output names the picture to make: end it in .png or .jpg"
    );
    if is_jpeg && args.background == Background::Transparent {
        bail!("a JPEG cannot be transparent: end the name of the --output in .png");
    }
    ensure!(
        !output.exists() || is_collage(output),
        "{} exists and is not a collage by beaker; choose another --output",
        output.display()
    );
    Ok(())
}

/// The birds of a photo, together where they overlap, and `None` for those that the model does not
/// see well. Of a ready cutout, all that it shows.
fn find(photo: &Photo, birds: &[Bird], cutter: &mut Cutter) -> Result<Vec<Option<Found>>> {
    let (width, height) = photo.pixels.dimensions();
    let area = |bird: &Bird| bird.body.bbox.area();
    let largest = birds.iter().map(area).fold(0.0, f32::max);
    // Not those in the background, less than half as long as the largest.
    let birds = birds.iter().filter(|bird| area(bird) >= largest / 4.0);
    let groups = match &photo.alpha {
        Some(_) => vec![birds.collect()],
        None => groups(birds),
    };
    let mut found = Vec::new();
    for group in groups {
        let mask = match &photo.alpha {
            Some(alpha) => Mask {
                alpha: alpha.clone(),
                peak: 1.0,
            },
            None => {
                let boxes = group.iter().map(|bird| bird.body.bbox);
                let regions: Vec<_> = boxes.filter_map(|b| b.pixels(width, height)).collect();
                let mut mask = cutter.mask(&photo.pixels, &regions)?;
                tidy(&mut mask.alpha);
                mask
            }
        };
        let bounds = mask.bounds().filter(|_| mask.peak >= LEAST_PEAK);
        found.push(bounds.map(|bounds| {
            let x = bounds.x.saturating_sub(SURROUNDINGS);
            let y = bounds.y.saturating_sub(SURROUNDINGS);
            let view = PixelRect {
                x,
                y,
                width: (bounds.x + bounds.width + SURROUNDINGS).min(width) - x,
                height: (bounds.y + bounds.height + SURROUNDINGS).min(height) - y,
            };
            Found {
                alpha: crop_imm(&mask.alpha, x, y, view.width, view.height).to_image(),
                view,
                facing: facing(&group),
            }
        }));
    }
    Ok(found)
}

fn groups<'a>(birds: impl Iterator<Item = &'a Bird>) -> Vec<Vec<&'a Bird>> {
    let mut groups: Vec<Vec<&Bird>> = Vec::new();
    for bird in birds {
        let touches = |group: &Vec<&Bird>| {
            (group.iter()).any(|b| b.body.bbox.intersection(&bird.body.bbox) > 0.0)
        };
        let (touching, apart): (Vec<_>, Vec<_>) = groups.into_iter().partition(touches);
        groups = apart;
        groups.push(touching.into_iter().flatten().chain([bird]).collect());
    }
    groups
}

/// From -1, all looking left, to 1, all looking right.
fn facing(birds: &[&Bird]) -> f32 {
    let angles = birds.iter().filter_map(|bird| {
        let head = bird.head.and_then(|head| head.angle_degrees);
        head.or(bird.body.angle_degrees)
    });
    angles.map(|angle| angle.to_radians().cos()).sum::<f32>() / birds.len().max(1) as f32
}

fn cut_out(photo: &Photo, found: Found, canvas: (u32, u32)) -> Result<Cut> {
    let Found {
        alpha,
        view,
        facing,
    } = found;
    let pixels = crop_imm(&photo.pixels, view.x, view.y, view.width, view.height).to_image();
    let mask = Mask { alpha, peak: 1.0 };
    let b = mask.bounds().unwrap_or(view);
    let pixels = cut(&pixels, &mask.alpha);
    let pixels = crop_imm(&pixels, b.x, b.y, b.width, b.height).to_image();
    let alpha = crop_imm(&mask.alpha, b.x, b.y, b.width, b.height).to_image();

    let (width, height) = photo.pixels.dimensions();
    let (left, top) = (view.x + b.x, view.y + b.y);
    let mut at_edge = [
        left <= 2,
        top <= 2,
        left + b.width + 2 >= width,
        top + b.height + 2 >= height,
    ];
    if photo.alpha.is_some() && at_edge == [true; 4] {
        // The picture was trimmed to the bird, which says nothing about the photo.
        at_edge = [false; 4];
    }
    let shape = Shape::new(&alpha, at_edge, facing);
    let excess = (b.width as f32 / canvas.0 as f32).max(b.height as f32 / canvas.1 as f32);
    let mut pixels = shrunk(pixels, excess)?;
    if let Some(profile) = &photo.icc_profile {
        to_srgb(&mut pixels, profile).unwrap_or_else(|error| {
            log::warn!("The colours of a photo may be off: its colour profile is damaged ({error})")
        });
    }
    Ok(Cut { pixels, shape })
}

/// Photos of different cameras meet in one picture, which can have only one profile.
fn to_srgb(pixels: &mut RgbaImage, profile: &[u8]) -> Result<(), moxcms::CmsError> {
    let (from, to) = (
        ColorProfile::new_from_slice(profile)?,
        ColorProfile::new_srgb(),
    );
    let options = TransformOptions::default();
    let transform = from.create_transform_8bit(Layout::Rgba, &to, Layout::Rgba, options)?;
    let before = pixels.clone();
    transform.transform(&before, pixels)
}

/// Shrinks the birds that have many more pixels than the canvas has for each.
fn save_memory(cuts: &mut [Cut], canvas: (u32, u32)) -> Result<()> {
    let most = SPARE * canvas.0 as f32 * canvas.1 as f32 / cuts.len() as f32;
    for cut in cuts {
        let excess = (cut.pixels.width() as f32 * cut.pixels.height() as f32 / most).sqrt();
        // Not a little after each photo.
        if excess > 1.5 {
            cut.pixels = shrunk(std::mem::take(&mut cut.pixels), excess)?;
        }
    }
    Ok(())
}

fn shrunk(pixels: RgbaImage, times: f32) -> Result<RgbaImage> {
    if times <= 1.0 {
        return Ok(pixels);
    }
    let side = |side: u32| ((side as f32 / times) as u32).max(1);
    resized(&pixels, side(pixels.width()), side(pixels.height()))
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
        if self.birds.is_empty() && self.left_out.is_empty() {
            return "no birds".to_string();
        }
        let birds = self.birds.iter().map(|bird| {
            let PixelRect { width, height, .. } = bird.place;
            format!("{width} x {height} pixels")
        });
        let left_out = self.left_out.iter().map(|why| format!("left out: {why}"));
        birds.chain(left_out).collect::<Vec<_>>().join("; ")
    }
}
