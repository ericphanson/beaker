//! `beaker identify`

use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};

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
    let finder = Finder::new(&job, &ModelArgs::default(), &args.search)?;
    let namer = Namer::new(open(Role::Identify, &args.model, general)?, &args.sure)?;
    let unplaced = AtomicUsize::new(0);
    let done = job.run(
        |source, photo, record| {
            finder.find(photo, record)?;
            if record.may_have_birds() {
                let birds = record.birds.as_deref_mut().unwrap_or_default();
                let place = namer.name(photo, record.taken, birds, args.near, args.anywhere)?;
                if place == PlaceFrom::Unknown {
                    unplaced.fetch_add(1, Ordering::Relaxed);
                }
                record.place = Some(place);
            }
            if args.xmp {
                sidecar::update(source, &job.outputs, |sidecar| {
                    sidecar.keywords = keywords(record.birds());
                })?;
            }
            Ok(())
        },
        |record| line(record.birds()),
    );
    let unplaced = unplaced.into_inner();
    if unplaced > 0 && !args.anywhere {
        log::info!(
            "{} without a place; tell it with --near LAT,LON for surer names",
            count(unplaced, "photo")
        );
    }
    done
}
