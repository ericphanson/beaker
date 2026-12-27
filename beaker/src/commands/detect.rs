//! `beaker detect`

use std::path::Path;
use std::process::ExitCode;

use anyhow::{Context, Result};
use image::imageops::crop_imm;

use super::{find, name_of, open, Job};
use crate::cli::{Detect, General};
use crate::count;
use crate::detector::{line, Bird, Class, Detector, Found};
use crate::models::Role;
use crate::outputs::{save_rgb, Outputs};
use crate::overlay;
use crate::photo::{Photo, Source};
use crate::record::Record;

/// Longest side of the picture that `--boxes` saves.
const OVERLAY_SIDE: u32 = 2048;

pub fn run(args: &Detect, general: &General) -> Result<ExitCode> {
    let mut job = Job::new(find(&args.photos)?, &args.photos, general, |record| {
        record.forget_birds();
        true
    })?;
    job.saves |= args.boxes || !args.crop.is_empty();
    let mut detector = Detector::new(open(Role::Detect, &args.model, general)?)?;
    let options = args.search.options(usize::from(!args.crop.is_empty()) * 8);
    job.run(
        |photo, record| {
            record.birds = Some(detector.find(photo, options)?);
            Ok(())
        },
        |source, photo, record, ()| save(args, &job.outputs, source, photo, record),
        |record| {
            let birds = record.birds();
            match birds.iter().map(|bird| bird.crops.len()).sum() {
                0 => line(birds),
                crops => format!("{}, saved {}", line(birds), count(crops, "crop")),
            }
        },
    )
}

fn save(
    args: &Detect,
    outputs: &Outputs,
    source: &Source,
    photo: &Photo,
    record: &mut Record,
) -> Result<()> {
    let birds = record.birds.as_deref_mut().unwrap_or_default();
    if args.boxes && !birds.is_empty() {
        let label = |bird: &Bird| match bird.sharpness {
            Some(judged) => format!("{:.2} {}", bird.body.confidence, judged.verdict),
            None => format!("{:.2}", bird.body.confidence),
        };
        let labels = Vec::from_iter(birds.iter().map(label));
        let path = outputs.path(source, photo.taken, "_boxes", "jpg");
        let picture = overlay::draw(&photo.pixels, birds, &labels, OVERLAY_SIDE);
        save_rgb(&path, &picture, photo)?;
        record.boxes = Some(name_of(&path));
    }
    let digits = birds.len().to_string().len(); // so that the names sort
    for bird in birds {
        let number = bird.number.map(|number| format!("-{number:0digits$}"));
        let number = number.unwrap_or_default();
        for class in Class::ALL {
            if !args.crop.iter().any(|parts| parts.includes(class)) {
                continue;
            }
            let parts = bird.parts(class);
            for (k, part) in parts.iter().enumerate() {
                // Both eyes of one bird can be visible.
                let letter = if parts.len() > 1 {
                    ["a", "b"][k.min(1)]
                } else {
                    ""
                };
                let suffix = format!("_crop-{}{number}{letter}", class.name());
                let path = outputs.path(source, photo.taken, &suffix, "jpg");
                save_crop(photo, part, args.padding, &path)
                    .with_context(|| format!("cannot save the crop of the {}", class.name()))?;
                bird.crops.push(name_of(&path));
            }
        }
    }
    Ok(())
}

fn save_crop(photo: &Photo, part: &Found, padding: f32, path: &Path) -> Result<()> {
    let (width, height) = photo.pixels.dimensions();
    let rect = part
        .bbox
        .padded(padding)
        .square_pixels(width, height)
        .context("the box is outside the photo")?;
    let crop = crop_imm(&photo.pixels, rect.x, rect.y, rect.width, rect.height).to_image();
    save_rgb(path, &crop, photo)
}
