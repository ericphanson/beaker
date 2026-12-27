//! `beaker identify`

use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::Result;
use chrono::Datelike;
use serde::Serialize;

use super::{check_xmp, find, open, Job};
use crate::cli::{General, Identify, ModelArgs};
use crate::detector::{Bird, Detector, Found};
use crate::models::Role;
use crate::photo::{Photo, Place};
use crate::report::{count, Findings};
use crate::sidecar;
use crate::species::{Answer, Name, Namer, Rank};

/// How many of 100 names should be right, unless told otherwise.
pub const SURE: &str = "98";

#[derive(Debug, Serialize)]
pub struct Names {
    birds: Vec<Seen>,
    place: Origin,
}

#[derive(Debug, Serialize)]
struct Seen {
    #[serde(flatten)]
    bird: Found,
    #[serde(flatten)]
    answer: Answer,
}

/// Where the place comes from. The place itself is nobody's business but the photographer's.
#[derive(Debug, Serialize)]
#[serde(rename_all = "lowercase")]
enum Origin {
    Photo,
    /// `--near`
    Near,
    Unknown,
}

pub fn run(args: &Identify, general: &General) -> Result<ExitCode> {
    check_xmp(args.xmp, &args.photos)?;
    let mut found = find(&args.photos)?;
    if args.xmp {
        // A RAW file and its JPEG share a sidecar.
        found.keep_shots(None);
    }
    let mut job = Job::with(found, "identify", &args.photos, general)?;
    job.saves |= args.xmp;
    let namer = Namer::new(open(Role::Identify, &args.model, general)?, &args.sure)?;
    let detector = Detector::new(open(Role::Detect, &ModelArgs::default(), general)?)?;
    let models = vec![detector.model.run.clone(), namer.model.run.clone()];
    let options = args.search.options(0);
    let unplaced = AtomicUsize::new(0);
    let done = job.run(models, |saver, photo| {
        let birds = detector.find(&photo.pixels, options)?;
        let names = name(&namer, photo, birds, args.near, args.anywhere)?;
        if let Origin::Unknown = names.place {
            unplaced.fetch_add(1, Ordering::Relaxed);
        }
        if args.xmp {
            sidecar::update(saver.source, saver.outputs, |sidecar| {
                sidecar.keywords = names.keywords();
            })?;
        }
        Ok(names)
    });
    let unplaced = unplaced.into_inner();
    if unplaced > 0 && !args.anywhere {
        log::info!(
            "{} without a place; tell it with --near LAT,LON for surer names",
            count(unplaced, "photo")
        );
    }
    done
}

/// Names the birds that were found in a photo, by where `photo` says it was taken, unless that is
/// `anywhere`, or else by what is `near`.
pub fn name(
    namer: &Namer,
    photo: &Photo,
    birds: Vec<Bird>,
    near: Option<Place>,
    anywhere: bool,
) -> Result<Names> {
    let boxes: Vec<_> = birds.iter().map(|bird| bird.body.bbox).collect();
    let own = photo.place.filter(|_| !anywhere);
    let day = photo.taken.map(|time| time.ordinal());
    let answers = namer.name(&photo.pixels, &boxes, own.or(near), day)?;
    let seen = |(bird, answer): (Bird, _)| Seen {
        bird: bird.body,
        answer,
    };
    Ok(Names {
        birds: birds.into_iter().zip(answers).map(seen).collect(),
        place: match (own, near) {
            (Some(_), _) => Origin::Photo,
            (None, Some(_)) => Origin::Near,
            (None, None) => Origin::Unknown,
        },
    })
}

impl Names {
    /// The surest first, and those without a name last.
    fn by_sureness(&self) -> Vec<&Answer> {
        let mut answers: Vec<&Answer> = self.birds.iter().map(|seen| &seen.answer).collect();
        let sureness = |answer: &Answer| answer.name.as_ref().map_or(0.0, |name| name.probability);
        answers.sort_by(|a, b| sureness(b).total_cmp(&sureness(a)));
        answers
    }

    /// The English and scientific names of the species that are sure.
    fn keywords(&self) -> Vec<String> {
        let mut keywords = Vec::new();
        for answer in self.by_sureness() {
            let name = answer.name.iter().filter(|_| answer.rank == Rank::Species);
            for word in name.flat_map(|name| name.english.iter().chain([&name.scientific])) {
                if !keywords.contains(word) {
                    keywords.push(word.clone());
                }
            }
        }
        keywords
    }
}

impl Findings for Names {
    fn line(&self) -> String {
        if self.birds.is_empty() {
            return "no birds".to_string();
        }
        let mut kinds: Vec<(&Answer, usize)> = Vec::new();
        for answer in self.by_sureness() {
            let name = |answer: &Answer| answer.name.as_ref().map(|name| name.scientific.clone());
            match kinds
                .iter_mut()
                .find(|(kind, _)| name(kind) == name(answer))
            {
                Some((_, number)) => *number += 1,
                None => kinds.push((answer, 1)),
            }
        }
        let kinds = kinds.into_iter().map(|(kind, number)| match &kind.name {
            None => format!("{} of unsure kind", count(number, "bird")),
            Some(name) if number == 1 => describe(kind.rank, name),
            Some(name) => format!("{number} x {}", describe(kind.rank, name)),
        });
        kinds.collect::<Vec<_>>().join("; ")
    }
}

/// `Eurasian Magpie (Pica pica) 97%`, or `genus Pica (Typical Magpies) 97%, species unsure`.
fn describe(rank: Rank, name: &Name) -> String {
    let (scientific, english) = (&name.scientific, name.english.as_deref());
    let both = match (rank, english) {
        (_, None) => scientific.clone(),
        (Rank::Species, Some(english)) => format!("{english} ({scientific})"),
        (_, Some(english)) => format!("{scientific} ({english})"),
    };
    // Nothing is ever quite sure.
    let percent = (name.probability * 100.0).round().min(99.0);
    match rank {
        Rank::Genus => format!("genus {both} {percent}%, species unsure"),
        Rank::Family => format!("family {both} {percent}%, genus unsure"),
        _ => format!("{both} {percent}%"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::BBox;

    /// Birds with these ranks, scientific and English names, and probabilities.
    fn names(birds: &[(Rank, &str, &str, f32)]) -> Names {
        let seen = |&(rank, scientific, english, probability): &(Rank, &str, &str, f32)| Seen {
            bird: Found {
                bbox: BBox::new(0.0, 0.0, 9.0, 9.0),
                confidence: 0.9,
                angle_degrees: None,
            },
            answer: Answer {
                rank,
                name: (rank != Rank::Bird).then(|| Name {
                    scientific: scientific.into(),
                    english: Some(english.to_string()).filter(|name| !name.is_empty()),
                    probability,
                }),
                guesses: vec![],
            },
        };
        Names {
            birds: birds.iter().map(seen).collect(),
            place: Origin::Unknown,
        }
    }

    const MAGPIE: (Rank, &str, &str, f32) = (Rank::Species, "Pica pica", "Eurasian Magpie", 0.968);
    const UNKNOWN: (Rank, &str, &str, f32) = (Rank::Bird, "", "", 0.0);

    #[test]
    fn birds_are_counted_by_name_with_the_surest_first() {
        assert_eq!(names(&[]).line(), "no birds");
        assert_eq!(names(&[MAGPIE]).line(), "Eurasian Magpie (Pica pica) 97%");
        assert_eq!(names(&[UNKNOWN]).line(), "1 bird of unsure kind");
        let (genus, family) = (Rank::Genus, Rank::Family);
        let many = names(&[
            UNKNOWN,
            (genus, "Larus", "Gulls", 0.96),
            MAGPIE,
            UNKNOWN,
            (Rank::Species, "Corvus corone", "Carrion Crow", 0.9999),
            (Rank::Species, "Pica pica", "Eurasian Magpie", 0.95),
        ]);
        assert_eq!(
            many.line(),
            "Carrion Crow (Corvus corone) 99%; 2 x Eurasian Magpie (Pica pica) 97%; \
             genus Larus (Gulls) 96%, species unsure; 2 birds of unsure kind"
        );
        let coarse = names(&[
            (family, "Laridae", "Gulls", 0.98),
            (genus, "Aceros", "", 0.96),
        ]);
        assert_eq!(
            coarse.line(),
            "family Laridae (Gulls) 98%, genus unsure; genus Aceros 96%, species unsure"
        );
    }

    #[test]
    fn only_sure_species_become_keywords_and_each_once() {
        let names = names(&[
            (Rank::Genus, "Larus", "Gulls", 0.99),
            (Rank::Species, "Pica nuttalli", "", 0.96),
            MAGPIE,
            MAGPIE,
            UNKNOWN,
        ]);
        let keywords = ["Eurasian Magpie", "Pica pica", "Pica nuttalli"];
        assert_eq!(names.keywords(), keywords);
    }

    #[test]
    fn a_report_tells_all_about_a_bird_but_not_where_it_was() {
        let report = serde_json::to_value(names(&[MAGPIE, UNKNOWN])).unwrap();
        assert_eq!(report["place"], "unknown");
        let [magpie, unknown] = [0, 1].map(|k| &report["birds"][k]);
        assert_eq!(magpie["bbox"]["x2"], 9.0);
        assert_eq!(magpie["rank"], "species");
        assert_eq!(magpie["english"], "Eurasian Magpie");
        assert_eq!(unknown["rank"], "bird");
        assert!(unknown.get("scientific").is_none() && unknown["guesses"].is_array());
        assert!(toml::Table::try_from(names(&[MAGPIE, UNKNOWN])).is_ok());
    }
}
