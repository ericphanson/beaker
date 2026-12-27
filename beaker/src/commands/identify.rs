//! `beaker identify`

use std::process::ExitCode;

use anyhow::Result;

use super::{check_xmp, find, open, Finder, Job};
use crate::cli::{General, Identify, ModelArgs};
use crate::count;
use crate::models::Role;
use crate::sidecar;
use crate::species::{keywords, line, Namer, PlaceFrom};

pub fn run(args: &Identify, general: &General) -> Result<ExitCode> {
    check_xmp(args.xmp, &args.photos)?;
    let mut found = find(&args.photos)?;
    if args.xmp {
        found.keep_shots(None);
    }
    let mut job = Job::new(found, &args.photos, general, |record| {
        record.place = None;
        for bird in record.birds.iter_mut().flatten() {
            bird.species = None;
        }
        // Names of an earlier run may have to go from the sidecar.
        record.may_have_birds() || args.xmp
    })?;
    job.saves |= args.xmp;
    let mut finder = Finder::new(&job, &ModelArgs::default(), &args.search)?;
    let mut namer = Namer::new(open(Role::Identify, &args.model, general)?, &args.sure)?;
    let mut unplaced = 0;
    let done = job.run(
        |photo, record| {
            finder.find(photo, record)?;
            if record.may_have_birds() {
                let birds = record.birds.as_deref_mut().unwrap_or_default();
                let place = namer.name(photo, record.taken, birds, args.near, args.anywhere)?;
                unplaced += usize::from(place == PlaceFrom::Unknown);
                record.place = Some(place);
            }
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
