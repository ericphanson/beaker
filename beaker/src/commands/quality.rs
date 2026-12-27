//! `beaker quality`

use std::process::ExitCode;

use anyhow::Result;

use super::{find, open, Job};
use crate::cli::{General, Quality};
use crate::models::Role;
use crate::quality::Scorer;
use crate::sharpness::measure;

pub fn run(args: &Quality, general: &General) -> Result<ExitCode> {
    let job = Job::new(find(&args.photos)?, &args.photos, general, |record| {
        (record.quality, record.sharpness) = (None, None);
        true
    })?;
    let mut scorer = Scorer::new(open(Role::Quality, &args.model, general)?)?;
    job.run(
        |photo, record| {
            record.quality = Some(scorer.score(&photo.pixels)?);
            Ok(())
        },
        |_, photo, record, ()| {
            record.sharpness = measure(&photo.pixels, None);
            Ok(())
        },
        // The sharpness tells little that the quality does not.
        |record| format!("quality {:.0}", record.quality.unwrap_or_default()),
    )
}
