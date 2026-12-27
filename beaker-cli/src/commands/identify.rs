//! `beaker identify`

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::Result;
use beaker::count;
use beaker::models::Role;
use beaker::record::Record;
use beaker::sidecar;
use beaker::species::{keywords, line, short, Namer, PlaceFrom, Rank};

use super::{check_input, find, open, standard_input, usage_error, Finder, Job};
use crate::cli::{General, Identify, ModelArgs};

pub fn run(args: &Identify, general: &General) -> Result<ExitCode> {
    // Names of an earlier run may have to go from the sidecar, unless the photo is left out.
    let clears = args.xmp && args.only.is_empty();
    let plan = move |record: &mut Record| {
        record.place = None;
        for bird in record.birds.iter_mut().flatten() {
            bird.species = None;
        }
        record.may_have_birds() || clears
    };
    let mut job = if args.xmp {
        // What beaker made gets no XMP file, unless there is nothing else, which only all lines tell.
        let mut found = find(&args.photos, None, standard_input())?;
        check_input(true, &found)?;
        found.keep_shots(None);
        Job::of_found(found, &args.photos, general, None, plan)?
    } else {
        Job::new(&args.photos, general, None, |_| Ok(()), plan)?
    };
    job.saves = args.xmp;
    // First, because it takes longest to get ready, which may go on in the background
    let namer = Namer::new(open(Role::Identify, &args.model, general)?, &args.sure)?;
    let finder = Finder::new(&job, &ModelArgs::default(), &args.search)?;
    let only = (!args.only.is_empty()).then(|| namer.only(&args.only));
    let only = only.transpose().map_err(|error| {
        let hint = "give words of an English or scientific name, such as gull or \"grey heron\"";
        usage_error(&format!("--only: {error}; {hint}"))
    })?;
    let is_left_out = |record: &Record| only.is_some() && record.birds().is_empty();
    let (unplaced, mut left_out) = (AtomicUsize::new(0), 0);
    let mut seen = Seen::default();
    let told = job.each(
        |item, photo, record| {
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
                sidecar::update(&item.source, job.outputs(item), |sidecar| {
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
            seen.add(&record);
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
    let mut end = Vec::from_iter(seen.line());
    let unplaced = unplaced.into_inner();
    if unplaced > 0 && !args.anywhere {
        let photos = match unplaced {
            1 => "1 photo does not say where it was".to_string(),
            _ => format!("{} do not say where they were", count(unplaced, "photo")),
        };
        end.push(format!("{photos} taken; --near makes names surer"));
    }
    job.finish(told, (!end.is_empty()).then(|| end.join("\n")))
}

/// What there was in all photos together.
#[derive(Default)]
struct Seen {
    photos: usize,
    /// In how many photos each species was.
    species: BTreeMap<String, usize>,
    /// Birds of which not even the species is sure.
    unsure: usize,
}

impl Seen {
    fn add(&mut self, record: &Record) {
        self.photos += 1;
        let mut names = Vec::new();
        for bird in record.birds() {
            let species = bird.species.as_ref();
            match species
                .filter(|answer| answer.rank == Rank::Species)
                .and_then(short)
            {
                Some(name) => names.push(name),
                None => self.unsure += 1,
            }
        }
        names.sort();
        names.dedup();
        for name in names {
            *self.species.entry(name).or_default() += 1;
        }
    }

    /// `7 species: Osprey (41 photos), Eurasian Magpie (12) and 5 more; 3 birds unsure`. Nothing without photos.
    fn line(&self) -> Option<String> {
        let mut species = Vec::from_iter(&self.species);
        species.sort_by_key(|(_, photos)| Reverse(**photos));
        let named = species
            .iter()
            .take(5)
            .enumerate()
            .map(|(k, (name, photos))| match k {
                0 => format!("{name} ({})", count(**photos, "photo")),
                _ => format!("{name} ({photos})"),
            });
        let mut line = match species.len() {
            0 => "no bird with a sure name".to_string(),
            all => format!("{all} species: {}", Vec::from_iter(named).join(", ")),
        };
        if species.len() > 5 {
            line += &format!(" and {} more", species.len() - 5);
        }
        if self.unsure > 0 {
            line += &format!("; {} unsure", count(self.unsure, "bird"));
        }
        (self.photos > 0).then_some(line)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_end_names_the_species_of_most_photos() {
        let bird = |rank: &str, name: &str| {
            format!(
                r#"{{"bbox":{{"x1":1,"y1":1,"x2":9,"y2":9}},"species":{{"rank":"{rank}","scientific":"{name}"}}}}"#
            )
        };
        let mut seen = Seen::default();
        assert_eq!(seen.line(), None);
        seen.add(&Record::default());
        assert_eq!(seen.line().unwrap(), "no bird with a sure name");
        for birds in [
            vec![
                bird("species", "a"),
                bird("species", "b"),
                bird("species", "b"),
            ],
            vec![bird("species", "b"), bird("genus", "c")],
            Vec::from_iter(["d", "e", "f", "g"].map(|name| bird("species", name))),
        ] {
            let line = format!(r#"{{"photo":"a.jpg","birds":[{}]}}"#, birds.join(","));
            seen.add(&serde_json::from_str(&line).unwrap());
        }
        assert_eq!(
            seen.line().unwrap(),
            "6 species: b (2 photos), a (1), d (1), e (1), f (1) and 1 more; 1 bird unsure"
        );
    }
}
