//! `beaker detect`

use std::process::ExitCode;

use anyhow::Result;
use beaker::count;
use beaker::detector::line;
use beaker::joints::Finder;
use beaker::models::{Choice, Role};
use beaker::record::Record;

use super::{open_detector, Job};
use crate::cli::{Detect, General};
use crate::progress;

pub fn run(args: &Detect, general: &General) -> Result<ExitCode> {
    let plan = |record: &mut Record| {
        record.forget_birds();
        true
    };
    let job = Job::new(&args.photos, general, None, |_| Ok(()), plan)?;
    let mut detector = open_detector(&args.model, general)?;
    if args.joints {
        detector.joints = Some(Finder::open(
            &args.model.choice(Role::Detect),
            &Choice::from_env(Role::Joints),
            general.threads,
            &progress::watch(),
        )?);
    }
    let (mut birds, mut with_birds, mut photos) = (0, 0, 0);
    let told = job.each(
        |_, photo, record| {
            record.set_detections(detector.find(photo, args.search.options())?);
            record.set_made_by("detect", &detector.model.run, args.search.options());
            if let Some(joints) = &detector.joints {
                record.set_made_by("joints", &joints.model.run, ());
            }
            Ok(())
        },
        |_, record, ()| {
            let found = record.birds().len();
            birds += found;
            with_birds += usize::from(found > 0);
            photos += 1;
            let habitat = record
                .habitat
                .map(|habitat| format!(", habitat: {}", habitat.name));
            let line = line(record.birds()) + &habitat.unwrap_or_default();
            job.tell(&record, &line)
        },
    );
    let end = format!(
        "Found {} in {with_birds} of {}",
        count(birds, "bird"),
        count(photos, "photo")
    );
    job.finish(told, Some(end))
}
