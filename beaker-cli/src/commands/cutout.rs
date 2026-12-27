//! `beaker cutout`

use std::process::ExitCode;

use anyhow::Result;
use beaker::count;
use beaker::cutout::{on_background, Cutter, Subject};
use beaker::models::Role;
use beaker::record;

use super::{check_usage, open, Finder, Job};
use crate::cli::{Cutout, General, ModelArgs, Target};

pub fn run(args: &Cutout, general: &General) -> Result<ExitCode> {
    let output = args.to.output.as_ref();
    check_usage(
        !args.mask || !output.is_some_and(Target::is_single),
        "--mask makes a second picture: name a folder with -o",
    )?;
    check_usage(
        args.background.is_some() || !output.is_some_and(Target::is_jpeg),
        "a JPEG cannot be transparent: add --background white, or end the name in .png",
    )?;
    let any_subject = args.any_subject;
    let job = Job::of_pictures(&args.to, &args.photos, general, move |record| {
        record.cutout = None;
        record.may_have_birds() || any_subject
    })?;
    // First, because it takes longest to get ready, which may go on in the background
    let cutter = Cutter::new(open(Role::Cutout, &args.model, general)?)?;
    let finder =
        (!args.any_subject).then(|| Finder::new(&job, &ModelArgs::default(), &args.search));
    let finder = finder.transpose()?;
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
                share: subject.share,
                bounds: subject.bounds,
            });
            Ok(())
        },
        |record| match &record.cutout {
            Some(cutout) if args.any_subject => format!("subject cut out, saved {}", cutout.file),
            Some(cutout) => {
                let birds = count(record.birds().len(), "bird");
                format!("{birds} cut out, saved {}", cutout.file)
            }
            None if !args.any_subject && record.birds().is_empty() => {
                "no birds; --any-subject cuts out something else".to_string()
            }
            None => "nothing stands out from the background".to_string(),
        },
    )
}
