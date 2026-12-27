//! `beaker collage`

use std::io;
use std::process::ExitCode;

use anyhow::{anyhow, ensure, Result};
use image::DynamicImage;

use super::{check_usage, find, name_of, open, print, Finder, Job};
use crate::cli::{Background, Collage, General, ModelArgs, Photos};
use crate::collage::{compose, cut_out, save_memory};
use crate::count;
use crate::cutout::{on_background, Cutter};
use crate::mark::Origin;
use crate::models::Role;
use crate::outputs::save_collage;
use crate::photo::real;
use crate::progress;
use crate::record::InCollage;

pub fn run(args: &Collage, general: &General) -> Result<ExitCode> {
    check_arguments(args)?;
    let photos = Photos {
        photos: args.photos.clone(),
        recursive: args.recursive,
        output_dir: None,
        json: args.json,
        permissive: args.permissive,
    };
    let found = find(&photos)?;
    let output = real(&args.output);
    ensure!(
        found.photos.iter().all(|photo| real(&photo.path) != output),
        "{} is also one of the photos; choose another --output",
        args.output.display()
    );
    let mut job = Job::new(found, &photos, general, |record| {
        record.collage = None;
        // Also without a bird, as a ready cutout has none that the detector sees.
        true
    })?;
    job.saves = true;
    let mut finder = Finder::new(&job, &ModelArgs::default(), &args.search)?;
    let mut cutter = Cutter::new(open(Role::Cutout, &ModelArgs::default(), general)?)?;

    let (mut records, mut cuts) = (Vec::new(), Vec::new());
    let told = job.each(
        |photo, record| {
            finder.find(photo, record)?;
            cut_out(photo, record.birds(), &mut cutter)
        },
        |_, _, _, cut| Ok(cut),
        |_, record, cut| {
            records.push(record);
            cuts.push(cut);
            save_memory(&mut cuts, args.size).map_err(io::Error::other)
        },
    );
    if told.is_err() || records.is_empty() {
        return job.finish(told);
    }

    let collage = compose(&cuts, args.size, args.seed, &progress::watch())?;
    let (width, height) = collage.pixels.dimensions();
    let saved = if collage.birds > 0 {
        let picture = match args.background {
            Background::Transparent => DynamicImage::from(collage.pixels),
            Background::Plain(color) => on_background(&collage.pixels, color).into(),
        };
        save_collage(&args.output, &picture)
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
        record.collage = (saved.is_ok() && !parts.is_empty()).then(|| InCollage {
            file: name_of(&args.output),
            places,
            left_out,
        });
        told = told.and_then(|()| job.tell(&record, &line));
    }
    saved?;
    if !args.json && !general.verbosity.is_silent() {
        let why = if [width, height] == args.size {
            ""
        } else {
            ", as large as it can be without enlarging them"
        };
        let (name, birds) = (args.output.display(), count(collage.birds, "bird"));
        told = told.and_then(|()| {
            print(&format!(
                "{name}: {birds} on {width} x {height} pixels{why}\n"
            ))
        });
    }
    job.finish(told)
}

/// Fails if the collage could not be saved, or would replace something else.
fn check_arguments(args: &Collage) -> Result<()> {
    let extension = args.output.extension().unwrap_or_default();
    let extension = extension.to_string_lossy().to_lowercase();
    check_usage(
        ["png", "jpg", "jpeg"].contains(&extension.as_str()),
        "--output names the picture to make: end it in .png or .jpg",
    )?;
    check_usage(
        extension == "png" || args.background != Background::Transparent,
        "a JPEG cannot be transparent: end the name of the --output in .png",
    )?;
    ensure!(
        Origin::many().may_write(&args.output),
        "{} exists and is not a collage as beaker made it; choose another --output",
        args.output.display()
    );
    Ok(())
}
