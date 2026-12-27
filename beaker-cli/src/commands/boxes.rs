//! `beaker boxes`

use std::process::ExitCode;

use anyhow::Result;
use beaker::detector::{line, Bird};
use beaker::overlay;
use beaker::species::short;

use super::{Finder, Job};
use crate::cli::{Boxes, General, ModelArgs};

/// Maximum length of the longer side of the saved image, in pixels.
const SIDE: u32 = 2048;

pub fn run(args: &Boxes, general: &General) -> Result<ExitCode> {
    let job = Job::of_pictures(&args.to, &args.photos, general, |record| {
        record.boxes = None;
        record.may_have_birds()
    })?;
    let finder = Finder::new(&job, &ModelArgs::default(), &args.search)?;
    job.run(
        |item, photo, record| {
            finder.find(photo, record)?;
            let birds = record.birds();
            if !birds.is_empty() {
                let labels = Vec::from_iter(birds.iter().map(label));
                let picture = overlay::draw(&photo.pixels, birds, &labels, SIDE).into();
                record.boxes = Some(job.save(item, photo, "_boxes", "jpg", &picture)?);
            }
            Ok(())
        },
        |record| match &record.boxes {
            Some(file) => format!("{}, saved {file}", line(record.birds())),
            None => line(record.birds()),
        },
    )
}

/// The text next to a box, such as `Eurasian Magpie, soft`, or `0.95 soft` for a bird without a name.
fn label(bird: &Bird) -> String {
    let (name, gap) = match bird.species.as_ref().and_then(short) {
        Some(name) => (name, ", "),
        None => (format!("{:.2}", bird.body.confidence), " "),
    };
    let verdict = bird.sharpness.map(|judged| judged.verdict.to_string());
    Vec::from_iter([Some(name), verdict].into_iter().flatten()).join(gap)
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_label_has_the_name_if_it_is_known() {
        let label = |more: &str| {
            let bbox = r#""bbox":{"x1":1,"y1":1,"x2":9,"y2":9}"#;
            let bird = format!(r#"{{{bbox},"confidence":0.954{more}}}"#);
            super::label(&serde_json::from_str(&bird).unwrap())
        };
        let soft =
            r#","sharpness":{"part":"head","verdict":"soft","blur":50,"resolved":9,"pixels":90}"#;
        let named = |rank: &str| {
            format!(
                r#","species":{{"rank":"{rank}","scientific":"Pica","english":"True Magpies"}}"#
            )
        };
        assert_eq!(label(""), "0.95");
        assert_eq!(label(soft), "0.95 soft");
        assert_eq!(label(&named("species")), "True Magpies");
        assert_eq!(label(&(named("genus") + soft)), "genus Pica, soft");
    }
}
