//! `beaker detect`

use std::process::ExitCode;

use anyhow::Result;
use beaker::count;
use beaker::detector::{line, Detector};
use beaker::models::Role;
use beaker::record::Record;

use super::{open, Job};
use crate::cli::{Detect, General};

pub fn run(args: &Detect, general: &General) -> Result<ExitCode> {
    let plan = |record: &mut Record| {
        record.forget_birds();
        true
    };
    let job = Job::new(&args.photos, general, None, |_| Ok(()), plan)?;
    let detector = Detector::new(open(Role::Detect, &args.model, general)?)?;
    let (mut birds, mut with_birds, mut photos) = (0, 0, 0);
    let told = job.each(
        |_, photo, record| {
            record.birds = Some(detector.find(photo, args.search.options())?);
            Ok(())
        },
        |_, record, ()| {
            let found = record.birds().len();
            birds += found;
            with_birds += usize::from(found > 0);
            photos += 1;
            job.tell(&record, &line(record.birds()))
        },
    );
    let end = format!(
        "Found {} in {with_birds} of {}",
        count(birds, "bird"),
        count(photos, "photo")
    );
    job.finish(told, Some(end))
}
