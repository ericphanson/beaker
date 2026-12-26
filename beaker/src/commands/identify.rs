//! `beaker identify`

use std::process::ExitCode;

use anyhow::Result;

use super::{check_xmp, find, open, Job};
use crate::cli::{General, Identify, ModelArgs};
use crate::count;
use crate::detector::Detector;
use crate::models::Role;
use crate::sidecar;
use crate::species::{keywords, line, Namer, PlaceFrom};

pub fn run(args: &Identify, general: &General) -> Result<ExitCode> {
    check_xmp(args.xmp, &args.photos)?;
    let mut found = find(&args.photos);
    if args.xmp {
        // A RAW file and its JPEG share a sidecar.
        found.keep_shots(None);
    }
    let mut job = Job::with(found, &args.photos, general)?;
    job.saves |= args.xmp;
    let mut namer = Namer::new(open(Role::Identify, &args.model, general)?, &args.sure)?;
    let mut detector = Detector::new(open(Role::Detect, &ModelArgs::default(), general)?)?;
    let options = args.search.options(0);
    let mut unplaced = 0;
    let done = job.run(
        |photo, record| {
            let mut birds = detector.find(photo, options)?;
            if !birds.is_empty() {
                let place = namer.name(photo, &mut birds, args.near, args.anywhere)?;
                unplaced += usize::from(place == PlaceFrom::Unknown);
                record.place = Some(place);
            }
            record.birds = Some(birds);
            Ok(())
        },
        |source, _, record, ()| {
            if args.xmp {
                sidecar::update(source, &job.outputs, |sidecar| {
                    sidecar.keywords = keywords(record.birds());
                })?;
            }
            Ok(())
        },
        |record| line(record.birds()),
    );
    if unplaced > 0 && !args.anywhere {
        log::info!(
            "{} without a place; tell it with --near LAT,LON for surer names",
            count(unplaced, "photo")
        );
    }
    done
}
