//! `beaker detect`

use std::process::ExitCode;

use anyhow::Result;
use beaker::detector::{line, Detector};
use beaker::models::Role;

use super::{find, open, Job};
use crate::cli::{Detect, General};

pub fn run(args: &Detect, general: &General) -> Result<ExitCode> {
    let job = Job::new(
        find(&args.photos, None)?,
        &args.photos,
        general,
        None,
        |record| {
            record.forget_birds();
            true
        },
    )?;
    let detector = Detector::new(open(Role::Detect, &args.model, general)?)?;
    job.run(
        |_, photo, record| {
            record.birds = Some(detector.find(photo, args.search.options())?);
            Ok(())
        },
        |record| line(record.birds()),
    )
}
