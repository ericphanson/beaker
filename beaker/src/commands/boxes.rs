//! `beaker boxes`

use std::process::ExitCode;

use anyhow::Result;

use super::{find, name_of, Finder, Job};
use crate::cli::{Boxes, General, ModelArgs};
use crate::detector::{line, Bird};
use crate::outputs::save_rgb;
use crate::overlay;
use crate::species::short;

/// Longest side of the picture.
const SIDE: u32 = 2048;

pub fn run(args: &Boxes, general: &General) -> Result<ExitCode> {
    let mut job = Job::new(find(&args.photos)?, &args.photos, general, |record| {
        record.boxes = None;
        record.may_have_birds()
    })?;
    job.saves = true;
    let finder = Finder::new(&job, &ModelArgs::default(), &args.search)?;
    job.run(
        |source, photo, record| {
            finder.find(photo, record)?;
            let birds = record.birds();
            if !birds.is_empty() {
                let labels = Vec::from_iter(birds.iter().map(label));
                let picture = overlay::draw(&photo.pixels, birds, &labels, SIDE);
                let path = job.outputs.path(source, photo.taken, "_boxes", "jpg");
                save_rgb(&path, &picture, photo)?;
                record.boxes = Some(name_of(&path));
            }
            Ok(())
        },
        |record| match &record.boxes {
            Some(file) => format!("{}, saved {file}", line(record.birds())),
            None => line(record.birds()),
        },
    )
}

/// `Eurasian Magpie, soft`, or `0.95 soft` without a name.
fn label(bird: &Bird) -> String {
    let name = bird.species.as_ref().and_then(short);
    let name = name.map(|name| name + ",");
    let mut label = name.unwrap_or_else(|| format!("{:.2}", bird.body.confidence));
    match bird.sharpness {
        Some(judged) => label += &format!(" {}", judged.verdict),
        None => label = label.trim_end_matches(',').to_string(),
    }
    label
}
