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
use beaker::species::{self, keywords, line, short, LocationSource, Namer, Rank};
use serde_json::json;

use super::{check_input, find, open, standard_input, usage_error, Finder, Job};
use crate::cli::{General, Identify, ModelArgs};

pub fn run(args: &Identify, general: &General) -> Result<ExitCode> {
    // The sidecar may contain names from an earlier run that have to be removed, unless the photo is skipped.
    let clears = args.xmp && args.only.is_empty();
    let plan = move |record: &mut Record| {
        record.location_source = None;
        record.made_by.remove("identify");
        for bird in record.birds.iter_mut().flatten() {
            bird.species = None;
        }
        record.may_have_birds() || clears
    };
    let mut job = if args.xmp {
        // Images created by beaker get no XMP file, unless there are no other photos. To know this, all lines have
        // to be read first.
        let mut found = find(&args.photos, None, standard_input())?;
        check_input(true, &found)?;
        found.keep_shots(None);
        Job::of_found(found, &args.photos, general, None, plan)?
    } else {
        Job::new(&args.photos, general, None, |_| Ok(()), plan)?
    };
    job.saves = args.xmp;
    let finder = Finder::unopened(&job, &ModelArgs::default(), &args.search)?;
    let namer = Namer::new(open(Role::Identify, &args.model, general)?, &args.accuracy)?;
    finder.open()?;
    let only = (!args.only.is_empty()).then(|| namer.only(&args.only));
    let only = only.transpose().map_err(|error| {
        let hint =
            "use whole words of an English or scientific name, such as gull or \"gray heron\"";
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
                let source = namer.name(
                    photo,
                    record.taken,
                    birds,
                    args.location,
                    args.ignore_location,
                )?;
                if source == LocationSource::Unknown {
                    unplaced.fetch_add(1, Ordering::Relaxed);
                }
                record.location_source = Some(source);
                let options = json!({
                    "accuracy": (args.accuracy != species::SURE).then_some(&args.accuracy),
                    "ignore_location": args.ignore_location,
                    "only": args.only,
                });
                record.set_made_by("identify", &namer.model.run, options);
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
            "Skipped {} in which no bird was identified as {}",
            count(left_out, "photo"),
            args.only.join(" or ")
        );
    }
    let mut end = Vec::from_iter(seen.line());
    let unplaced = unplaced.into_inner();
    if unplaced > 0 && !args.ignore_location {
        let have = if unplaced == 1 { "has" } else { "have" };
        end.push(format!(
            "{} {have} no location data; use --location to set the location and get more accurate names",
            count(unplaced, "photo")
        ));
    }
    job.finish(told, (!end.is_empty()).then(|| end.join("\n")))
}

/// Statistics over all photos.
#[derive(Default)]
struct Seen {
    photos: usize,
    /// Number of photos with each species.
    species: BTreeMap<String, usize>,
    /// Number of birds that were not identified to species.
    uncertain: usize,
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
                None => self.uncertain += 1,
            }
        }
        names.sort();
        names.dedup();
        for name in names {
            *self.species.entry(name).or_default() += 1;
        }
    }

    /// Such as `7 species: Osprey (41 photos), Eurasian Magpie (12) and 5 more; 3 birds not identified to species`.
    /// `None` if there were no photos.
    fn line(&self) -> Option<String> {
        let uncertain = format!(
            "{} not identified to species",
            count(self.uncertain, "bird")
        );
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
            0 if self.uncertain > 0 => uncertain.clone(),
            0 => "no species identified".to_string(),
            all => format!("{all} species: {}", Vec::from_iter(named).join(", ")),
        };
        if species.len() > 5 {
            line += &format!(" and {} more", species.len() - 5);
        }
        if self.uncertain > 0 && !species.is_empty() {
            line += &format!("; {uncertain}");
        }
        (self.photos > 0).then_some(line)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_closing_line_lists_the_most_common_species() {
        let bird = |rank: &str, name: &str| {
            format!(
                r#"{{"bbox":{{"x1":1,"y1":1,"x2":9,"y2":9}},"species":{{"rank":"{rank}","scientific":"{name}"}}}}"#
            )
        };
        let mut seen = Seen::default();
        assert_eq!(seen.line(), None);
        seen.add(&Record::default());
        assert_eq!(seen.line().unwrap(), "no species identified");
        let mut genus = Seen::default();
        let line = format!(r#"{{"photo":"a.jpg","birds":[{}]}}"#, bird("genus", "c"));
        genus.add(&serde_json::from_str(&line).unwrap());
        assert_eq!(genus.line().unwrap(), "1 bird not identified to species");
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
            "6 species: b (2 photos), a (1), d (1), e (1), f (1) and 1 more; 1 bird not identified to species"
        );
    }
}
