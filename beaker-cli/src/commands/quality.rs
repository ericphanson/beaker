//! `beaker quality`

use std::process::ExitCode;

use anyhow::Result;
use beaker::models::Role;
use beaker::quality::Scorer;
use beaker::sharpness::measure;

use super::{find, open, Job};
use crate::cli::{General, Quality};

pub fn run(args: &Quality, general: &General) -> Result<ExitCode> {
    let job = Job::new(
        find(&args.photos, None)?,
        &args.photos,
        general,
        None,
        |record| {
            (record.quality, record.sharpness) = (None, None);
            true
        },
    )?;
    let scorer = Scorer::new(open(Role::Quality, &args.model, general)?)?;
    job.run(
        |_, photo, record| {
            record.quality = Some(scorer.score(&photo.pixels)?);
            record.sharpness = measure(&photo.pixels, None);
            Ok(())
        },
        // The sharpness tells little that the quality does not.
        |record| format!("quality {:.0}", record.quality.unwrap_or_default()),
    )
}
