//! `beaker boxes`

use std::process::ExitCode;

use anyhow::Result;
use beaker::detector::line;
use beaker::overlay::{draw, label};

use super::{Finder, Job};
use crate::cli::{Boxes, General, ModelArgs};

/// Maximum length of the longer side of the saved image, in pixels.
const SIDE: u32 = 2048;

pub fn run(args: &Boxes, general: &General) -> Result<ExitCode> {
    let job = Job::of_pictures(&args.to, &args.photos, general, |record| {
        record.boxes = None;
        record.may_have_birds()
    })?;
    let finder = Finder::new(&job, &ModelArgs::default(), &args.search)?;
    job.run(
        |item, photo, record| {
            finder.find(photo, record)?;
            let birds = record.birds();
            if !birds.is_empty() {
                let labels = Vec::from_iter(birds.iter().map(label));
                let picture = draw(&photo.pixels, birds, &labels, SIDE).into();
                record.boxes = Some(job.save(item, photo, "_boxes", "jpg", &picture)?);
            }
            Ok(())
        },
        |record| match &record.boxes {
            Some(file) => format!("{}, saved {file}", line(record.birds())),
            None => line(record.birds()),
        },
    )
}
