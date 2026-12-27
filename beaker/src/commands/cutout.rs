//! `beaker cutout`

use std::process::ExitCode;

use anyhow::Result;

use super::{find, name_of, open, Finder, Job};
use crate::cli::{Cutout, General, ModelArgs};
use crate::count;
use crate::cutout::{on_background, Cutter, Subject};
use crate::models::Role;
use crate::outputs::{save_gray, save_rgb, save_rgba};
use crate::record;

pub fn run(args: &Cutout, general: &General) -> Result<ExitCode> {
    let mut job = Job::new(find(&args.photos)?, &args.photos, general, |record| {
        record.cutout = None;
        record.may_have_birds() || args.any_subject
    })?;
    job.saves = true;
    let finder =
        (!args.any_subject).then(|| Finder::new(&job, &ModelArgs::default(), &args.search));
    let mut finder = finder.transpose()?;
    let mut cutter = Cutter::new(open(Role::Cutout, &args.model, general)?)?;
    job.run(
        |photo, record| {
            let Some(finder) = &mut finder else {
                return cutter.mask(photo, None);
            };
            finder.find(photo, record)?;
            let boxes = Vec::from_iter(record.birds().iter().map(|bird| bird.body.bbox));
            cutter.mask(photo, Some(&boxes))
        },
        |source, photo, record, mask| {
            let Some(subject) = Subject::new(&photo.pixels, mask, args.trim) else {
                return Ok(());
            };
            let path = |suffix, extension| job.outputs.path(source, photo.taken, suffix, extension);
            let file = path(
                "_cutout",
                if args.background.is_some() {
                    "jpg"
                } else {
                    "png"
                },
            );
            match args.background {
                Some(color) => save_rgb(&file, &on_background(&subject.pixels, color), photo)?,
                None => save_rgba(&file, &subject.pixels, photo)?,
            }
            let mask = args.mask.then(|| path("_mask", "png"));
            if let Some(mask) = &mask {
                save_gray(mask, &subject.mask, photo)?;
            }
            record.cutout = Some(record::Cutout {
                file: name_of(&file),
                mask: mask.as_deref().map(name_of),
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
