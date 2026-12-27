//! `beaker collage`

use std::process::ExitCode;

use anyhow::{anyhow, Result};
use beaker::collage::{compose, cut_out, save_memory};
use beaker::count;
use beaker::cutout::{on_background, Cutter};
use beaker::models::Role;
use beaker::record::InCollage;
use image::DynamicImage;

use super::{check_usage, find, open, save_as, standard_input, Finder, Job};
use crate::cli::{Background, Collage, General, ModelArgs};
use crate::progress;

pub fn run(args: &Collage, general: &General) -> Result<ExitCode> {
    check_usage(
        !args.output.is_jpeg() || args.background != Background::Transparent,
        "a JPEG cannot be transparent: end the name of the --output in .png",
    )?;
    let found = find(&args.photos, None, standard_input())?;
    let output = Some(&args.output);
    let mut job = Job::of_found(found, &args.photos, general, output, |record| {
        record.collage = None;
        // Also without a bird, as a ready cutout has none that the detector sees.
        true
    })?;
    job.saves = true;
    let finder = Finder::new(&job, &ModelArgs::default(), &args.search)?;
    let cutter = Cutter::new(open(Role::Cutout, &ModelArgs::default(), general)?)?;

    let (mut records, mut cuts) = (Vec::new(), Vec::new());
    let told = job.each(
        |_, photo, record| {
            finder.find(photo, record)?;
            cut_out(photo, record.birds(), &cutter)
        },
        |_, record, cut| {
            records.push(record);
            cuts.push(cut);
            save_memory(&mut cuts, args.size)
        },
    );
    if told.is_err() || records.is_empty() {
        return job.finish(told, None);
    }

    let collage = compose(&cuts, args.size, args.seed, &progress::watch())?;
    let (width, height) = collage.pixels.dimensions();
    let saved = if collage.birds > 0 {
        let picture = match args.background {
            Background::Transparent => DynamicImage::from(collage.pixels),
            Background::Plain(color) => on_background(&collage.pixels, color).into(),
        };
        save_as(&args.output, &picture, "png", None)
    } else {
        Err(anyhow!("no birds, so there is no collage"))
    };
    let mut told = Ok(());
    for (mut record, (places, left_out)) in records.into_iter().zip(collage.photos) {
        let sizes = places.iter();
        let sizes = sizes.map(|bird| format!("{} x {} pixels", bird.width, bird.height));
        let left = left_out.iter().map(|why| format!("left out: {why}"));
        let parts = Vec::from_iter(sizes.chain(left));
        let line = if parts.is_empty() {
            "no birds".to_string()
        } else {
            parts.join("; ")
        };
        let file = saved.as_ref().ok().filter(|_| !parts.is_empty());
        record.collage = file.map(|file| InCollage {
            file: file.clone(),
            places,
            left_out,
        });
        told = told.and_then(|()| job.tell(&record, &line));
    }
    let name = saved?;
    if !args.photos.json && !general.verbosity.is_silent() {
        let why = if [width, height] == args.size {
            ""
        } else {
            ", as large as it can be without enlarging them"
        };
        let birds = count(collage.birds, "bird");
        let size = format!("{width} x {height} pixels{why}");
        let line = format!("{birds} on {size}, saved {name}\n");
        told = told.and_then(|()| job.print(&line));
    }
    job.finish(told, None)
}
