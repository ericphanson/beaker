//! `beaker cutout`

use std::process::ExitCode;

use anyhow::Result;
use beaker::count;
use beaker::cutout::{on_background, Cutter, Subject};
use beaker::models::{fetch, Role, ANY_SUBJECT};
use beaker::record;
use beaker::session::Model;
use serde_json::json;

use super::{check_usage, open, Finder, Job};
use crate::cli::{Cutout, General, ModelArgs, Target};
use crate::progress;

pub fn run(args: &Cutout, general: &General) -> Result<ExitCode> {
    let output = args.to.output.as_ref();
    check_usage(
        !args.mask || !output.is_some_and(Target::is_single),
        "--mask saves a second image, so -o has to be a directory",
    )?;
    check_usage(
        args.background.is_some() || !output.is_some_and(Target::is_jpeg),
        "JPEG does not support transparency; add --background white, or save to a .png file",
    )?;
    let any_subject = args.any_subject;
    let job = Job::of_pictures(&args.to, &args.photos, general, move |record| {
        record.cutout = None;
        record.made_by.remove("cutout");
        record.may_have_birds() || any_subject
    })?;
    let finder =
        (!args.any_subject).then(|| Finder::unopened(&job, &ModelArgs::default(), &args.search));
    let finder = finder.transpose()?;
    let choice = args.model.choice(Role::Cutout);
    let model = if args.any_subject && choice.is_default() {
        let watch = progress::watch();
        let file = fetch(&ANY_SUBJECT, &choice, &watch)?;
        Model::open(&file, general.session(), &watch)?
    } else {
        open(Role::Cutout, &args.model, general)?
    };
    let cutter = Cutter::new(model)?;
    finder.as_ref().map(Finder::open).transpose()?;
    job.run(
        |item, photo, record| {
            let mut boxes = None;
            if let Some(finder) = &finder {
                finder.find(photo, record)?;
                let birds = record.birds().iter();
                boxes = Some(Vec::from_iter(birds.map(|bird| bird.body.bbox)));
            }
            let mask = cutter.mask(photo, boxes.as_deref())?;
            let Some(subject) = Subject::new(&photo.pixels, mask, args.trim) else {
                return Ok(());
            };
            let (picture, extension) = match args.background {
                Some(color) => (on_background(&subject.pixels, color).into(), "jpg"),
                None => (subject.pixels.into(), "png"),
            };
            let file = job.save(item, photo, "_cutout", extension, &picture)?;
            let mask = args.mask.then(|| subject.mask.into());
            let mask = mask.map(|mask| job.save(item, photo, "_mask", "png", &mask));
            record.cutout = Some(record::Cutout {
                file,
                mask: mask.transpose()?,
                fraction: subject.fraction,
                bounds: subject.bounds,
            });
            let options = json!({ "any_subject": args.any_subject });
            record.set_made_by("cutout", &cutter.model.run, options);
            Ok(())
        },
        |record| match &record.cutout {
            Some(cutout) if args.any_subject => {
                format!("main subject cut out, saved {}", cutout.file)
            }
            Some(cutout) => {
                let birds = count(record.birds().len(), "bird");
                format!("{birds} cut out, saved {}", cutout.file)
            }
            None if !args.any_subject && record.birds().is_empty() => {
                "no birds; use --any-subject to cut out the main subject instead".to_string()
            }
            None => "found nothing to cut out".to_string(),
        },
    )
}
