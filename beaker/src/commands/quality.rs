//! `beaker quality`

use std::process::ExitCode;

use anyhow::Result;
use serde::Serialize;

use super::{open, Job};
use crate::cli::{Common, Quality};
use crate::models::Role;
use crate::quality::Scorer;
use crate::report::Findings;
use crate::sharpness::{measure, Sharpness};

#[derive(Debug, Serialize)]
pub struct Scores {
    /// PaQ-2-PiQ, 0 to 100, higher is better.
    quality: f32,
    /// Of the whole photo, background included.
    #[serde(skip_serializing_if = "Option::is_none")]
    sharpness: Option<Sharpness>,
}

pub fn run(args: &Quality, common: &Common) -> Result<ExitCode> {
    let job = Job::new("quality", &args.photos.photos, common)?;
    let mut scorer = Scorer::new(open(Role::Quality, &args.model, common)?)?;
    let model = scorer.model.run.clone();
    job.run(
        vec![model],
        |photo| scorer.score(&photo.pixels),
        |_, photo, quality| {
            Ok(Scores {
                quality,
                sharpness: measure(&photo.pixels, None, None),
            })
        },
    )
}

impl Findings for Scores {
    fn line(&self) -> String {
        match self.sharpness {
            Some(s) => format!("quality {:.0}, blur {:.0}", self.quality, s.blur),
            None => format!("quality {:.0}, nothing to judge blur by", self.quality),
        }
    }
}
