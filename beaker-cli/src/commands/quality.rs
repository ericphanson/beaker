//! `beaker quality`

use std::process::ExitCode;

use anyhow::Result;
use beaker::models::Role;
use beaker::quality::Scorer;
use beaker::record::Record;
use beaker::sharpness::measure;

use super::{open, Job};
use crate::cli::{General, Quality};

pub fn run(args: &Quality, general: &General) -> Result<ExitCode> {
    let plan = |record: &mut Record| {
        (record.quality, record.sharpness) = (None, None);
        record.made_by.remove("quality");
        true
    };
    let job = Job::new(&args.photos, general, None, |_| Ok(()), plan)?;
    let scorer = Scorer::new(open(Role::Quality, &args.model, general)?)?;
    job.run(
        |_, photo, record| {
            record.quality = Some(scorer.score(&photo.pixels)?);
            record.set_made_by("quality", &scorer.model.run, ());
            record.sharpness = measure(&photo.pixels, None);
            Ok(())
        },
        // The sharpness adds little to the quality score, so it is only part of the JSON output.
        |record| format!("quality {:.0}", record.quality.unwrap_or_default()),
    )
}
