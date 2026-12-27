//! `beaker identify`

use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::Result;
use beaker::count;
use beaker::models::Role;
use beaker::record::Record;
use beaker::sidecar;
use beaker::species::{keywords, line, Namer, PlaceFrom};

use super::{check_input, find, open, usage_error, Finder, Job};
use crate::cli::{General, Identify, ModelArgs};

pub fn run(args: &Identify, general: &General) -> Result<ExitCode> {
    let mut found = find(&args.photos, None)?;
    check_input(args.xmp, &found)?;
    if args.xmp {
        found.keep_shots(None);
    }
    let mut job = Job::new(found, &args.photos, general, None, |record| {
        record.place = None;
        for bird in record.birds.iter_mut().flatten() {
            bird.species = None;
        }
        // Names of an earlier run may have to go from the sidecar, unless the photo is left out.
        record.may_have_birds() || (args.xmp && args.only.is_empty())
    })?;
    job.saves |= args.xmp;
    let finder = Finder::new(&job, &ModelArgs::default(), &args.search)?;
    let namer = Namer::new(open(Role::Identify, &args.model, general)?, &args.sure)?;
    let only = (!args.only.is_empty()).then(|| namer.only(&args.only));
    let only = only.transpose().map_err(|error| {
        let hint = "give words of an English or scientific name, such as gull or \"grey heron\"";
        usage_error(&format!("--only: {error}; {hint}"))
    })?;
    let is_left_out = |record: &Record| only.is_some() && record.birds().is_empty();
    let (unplaced, mut left_out) = (AtomicUsize::new(0), 0);
    let told = job.each(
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
            if let (Some(only), Some(birds)) = (&only, &mut record.birds) {
                birds.retain(|bird| {
                    let name = bird.species.as_ref().and_then(|kind| kind.name.as_ref());
                    name.is_some_and(|name| only.contains(&name.scientific))
                });
            }
            if args.xmp && !is_left_out(record) {
                sidecar::update(source, &job.outputs, |sidecar| {
                    sidecar.keywords = keywords(record.birds());
                })?;
            }
            Ok(())
        },
        |_, record, ()| {
            if is_left_out(&record) {
                left_out += 1;
                return Ok(());
            }
            job.tell(&record, &line(record.birds()))
        },
    );
    if left_out > 0 {
        log::warn!(
            "Left out {} without a bird that is surely {}",
            count(left_out, "photo"),
            args.only.join(" or ")
        );
    }
    let unplaced = unplaced.into_inner();
    if unplaced > 0 && !args.anywhere {
        log::info!(
            "{} without a place; tell it with --near LAT,LON for surer names",
            count(unplaced, "photo")
        );
    }
    job.finish(told)
}
