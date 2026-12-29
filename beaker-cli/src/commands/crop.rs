//! `beaker crop`

use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result};
use beaker::count;
use beaker::detector::{crops, line, Class};

use super::{Finder, Job};
use crate::cli::{Crop, General, ModelArgs, Parts, Target};

pub fn run(args: &Crop, general: &General) -> Result<ExitCode> {
    let job = Job::of_pictures(&args.to, &args.photos, general, |record| {
        for bird in record.birds.iter_mut().flatten() {
            bird.crops.clear();
        }
        record.may_have_birds()
    })?;
    let finder = Finder::new(&job, &ModelArgs::default(), &args.search)?;
    let is_wanted = |class| args.part.iter().any(|parts| parts.includes(class));
    let noun = match args.part[..] {
        [Parts::One(class)] => class.name(),
        _ => "crop",
    };
    let is_png = args.to.output.as_ref().is_some_and(Target::is_png);
    let [all, eyeless] = [0, 0].map(AtomicUsize::new);
    let done = job.run(
        |item, photo, record| {
            finder.find(photo, record)?;
            let birds = record.birds.as_deref_mut().unwrap_or_default();
            all.fetch_add(birds.len(), Ordering::Relaxed);
            let blind = birds.iter().filter(|bird| bird.eyes.is_empty());
            eyeless.fetch_add(blind.count(), Ordering::Relaxed);
            let wanted = crops(birds, is_wanted);
            job.check_room(wanted.len(), noun)?;
            for part in wanted {
                let crop = photo.crop(part.bbox, args.padding, is_png);
                let crop = crop.with_context(|| {
                    format!(
                        "the bounding box of the {} is outside the photo",
                        part.class.name()
                    )
                })?;
                let file = job.save(item, photo, &part.suffix, "jpg", &crop)?;
                birds[part.bird].crops.push(file);
            }
            Ok(())
        },
        |record| {
            let birds = record.birds();
            if birds.is_empty() {
                return line(birds);
            }
            let told = match birds.iter().map(|bird| bird.crops.len()).sum() {
                0 => format!("no {} found", {
                    let wanted = Class::ALL.into_iter().filter(|class| is_wanted(*class));
                    Vec::from_iter(wanted.map(Class::name)).join(" or ")
                }),
                crops => format!("saved {}", count(crops, "crop")),
            };
            format!("{}, {told}", line(birds))
        },
    );
    let (all, eyeless) = (all.into_inner(), eyeless.into_inner());
    if is_wanted(Class::Eye) && eyeless > 0 {
        // Birds from JSON records may already have been detected with --close-ups.
        let hint = if args.search.close_ups || job.has_lines {
            ""
        } else {
            "; try --close-ups to find more"
        };
        log::warn!(
            "No eyes were found for {eyeless} of {}{hint}",
            count(all, "bird")
        );
    }
    done
}
