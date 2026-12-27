//! `beaker collage`

use std::collections::BTreeSet;
use std::process::ExitCode;

use anyhow::{anyhow, Result};
use beaker::collage::{
    arrange, cut_out, ground, save_memory, Arrangement, Bird, Finish, Flaw, Layout, Place, Shape,
    Style,
};
use beaker::count;
use beaker::cutout::Cutter;
use beaker::geometry::PixelRect;
use beaker::models::Role;
use beaker::record::{InCollage, PlaceInCollage};
use beaker::species::{self, Namer};
use beaker::watch::Event;
use image::DynamicImage;

use super::{check_usage, find, open, save_as, standard_input, Finder, Job};
use crate::cli::{Background, Collage, General, ModelArgs};
use crate::progress;

pub fn run(args: &Collage, general: &General) -> Result<ExitCode> {
    check_usage(
        !args.output.is_jpeg() || args.background != Background::Transparent,
        "a JPEG cannot be transparent: end the name of the --output in .png",
    )?;
    let has_text = matches!(args.layout, Layout::Shape(Shape::Text(_)));
    check_usage(
        args.text.is_none() || has_text,
        "--text needs --layout text",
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
    let has_names = !args.no_names && matches!(args.layout, Layout::Class | Layout::Plate);
    let namer = has_names.then(|| {
        let model = open(Role::Identify, &ModelArgs::default(), general)?;
        Namer::new(model, species::SURE)
    });
    let namer = namer.transpose()?;

    // For each photo also how many birds do not stand out, and the position after its last bird.
    let (mut records, mut birds) = (Vec::new(), Vec::new());
    let told = job.each(
        |_, photo, record| {
            finder.find(photo, record)?;
            if let (Some(namer), Some(birds)) = (&namer, &mut record.birds) {
                // The input may have names from `beaker identify`.
                if birds.iter().any(|bird| bird.species.is_none()) {
                    record.place = Some(namer.name(photo, record.taken, birds, None, false)?);
                }
            }
            cut_out(photo, record.birds(), &cutter)
        },
        |_, record, cut| {
            let unclear = cut.iter().filter(|bird| bird.is_none()).count();
            birds.extend(cut.into_iter().flatten());
            records.push((record, unclear, birds.len()));
            save_memory(&mut birds, args.size);
            Ok(())
        },
    );
    if told.is_err() || records.is_empty() {
        return job.finish(told, None);
    }

    let watch = progress::watch();
    watch.tell(Event::Arranging);
    let arrangement = arrange(&birds, args.size, &style(args), &|_| !watch.is_stopped())?;
    let saved = if birds.is_empty() {
        Err(anyhow!("no birds, so there is no collage"))
    } else {
        let picture = drawn(&birds, &arrangement, args);
        save_as(&args.output, &picture, "png", None)
    };
    let mut told = Ok(());
    let mut first = 0;
    for (mut record, unclear, end) in records {
        let (places, left_out) = in_collage(&birds, &arrangement, first..end, unclear);
        first = end;
        let line = line(&places, &left_out);
        let file = saved.as_ref().ok();
        let file = file.filter(|_| !places.is_empty() || !left_out.is_empty());
        record.collage = file.map(|file| InCollage {
            file: file.clone(),
            places,
            left_out,
        });
        told = told.and_then(|()| job.tell(&record, &line));
    }
    let name = saved?;
    if !args.photos.json && !general.verbosity.is_silent() {
        let why = if arrangement.size == args.size {
            ""
        } else {
            ", as large as it can be without enlarging them"
        };
        // In a pattern, birds have several places.
        let shown = arrangement.places.iter().map(|place| place.bird);
        let shown = BTreeSet::from_iter(shown).into_iter();
        let shown = shown.map(|bird| 1 + birds[bird].about.others).sum();
        let [width, height] = arrangement.size;
        let size = format!("{width} x {height} pixels{why}");
        let line = format!("{} on {size}, saved {name}\n", count(shown, "bird"));
        told = told.and_then(|()| job.print(&line));
    }
    job.finish(told, None)
}

fn style(args: &Collage) -> Style {
    let layout = match &args.text {
        Some(text) => Layout::Shape(Shape::Text(text.clone())),
        None => args.layout.clone(),
    };
    let usual = Style::of(layout);
    Style {
        gaze: args.gaze.unwrap_or(usual.gaze),
        max_turn: args.max_turn.unwrap_or(usual.max_turn),
        may_mirror: !args.no_mirror,
        spacing: args.spacing.unwrap_or(usual.spacing),
        has_names: !args.no_names,
        seed: args.seed,
        ..usual
    }
}

fn drawn(birds: &[Bird], arrangement: &Arrangement, args: &Collage) -> DynamicImage {
    let color = match args.background {
        Background::Transparent => None,
        Background::Plain(color) => Some(color),
        Background::Auto => {
            let shown = arrangement.places.iter();
            Some(ground::pale(&Vec::from_iter(shown.map(|p| &birds[p.bird]))))
        }
    };
    let finish = Finish {
        border: args.border,
        shadow: args.shadow,
        ground: color,
        paper: args.paper,
        ..Finish::default()
    };
    let picture = DynamicImage::from(arrangement.picture(birds, &finish));
    if color.is_some() {
        picture.into_rgb8().into()
    } else {
        picture
    }
}

/// Where these birds of a photo are, and why others are left out.
fn in_collage(
    birds: &[Bird],
    arrangement: &Arrangement,
    photo: std::ops::Range<usize>,
    unclear: usize,
) -> (Vec<PlaceInCollage>, Vec<String>) {
    let flaw_of = |bird: usize| {
        let mut flawed = arrangement.flawed.iter();
        flawed.find_map(|(k, flaw)| (*k == bird).then(|| flaw.to_string()))
    };
    let place = |place: &Place| PlaceInCollage {
        bounds: pixels(place, &birds[place.bird], arrangement.size),
        turned_degrees: place.turn,
        mirrored: place.is_mirrored,
        flaw: flaw_of(place.bird),
    };
    let shown = arrangement.places.iter();
    let mut shown = Vec::from_iter(shown.filter(|place| photo.contains(&place.bird)));
    shown.sort_by_key(|place| place.bird);
    let left_out = arrangement.left_out.iter();
    let left_out = left_out.filter(|(bird, _)| photo.contains(bird));
    let left_out = left_out.map(|(_, flaw): &(usize, Flaw)| flaw.to_string());
    let hidden = "does not stand out from the background".to_string();
    let left_out = left_out.chain(std::iter::repeat_n(hidden, unclear));
    (shown.into_iter().map(place).collect(), left_out.collect())
}

/// The box around a bird on the canvas.
fn pixels(place: &Place, bird: &Bird, [width, height]: [u32; 2]) -> PixelRect {
    let bounds = place.bounds(bird);
    let along = |low: f32, high: f32, side: u32| {
        let first = (low.round().max(0.0) as u32).min(side - 1);
        let last = (high.round().max(0.0) as u32).clamp(first + 1, side);
        (first, last - first)
    };
    let (x, width) = along(bounds.left, bounds.right, width);
    let (y, height) = along(bounds.top, bounds.bottom, height);
    PixelRect {
        x,
        y,
        width,
        height,
    }
}

/// What a person reads about a photo.
fn line(places: &[PlaceInCollage], left_out: &[String]) -> String {
    let shown = places.iter().map(|place| {
        let PixelRect { width, height, .. } = place.bounds;
        let flaw = place.flaw.iter().map(|flaw| format!(", although {flaw}"));
        format!("{width} x {height} pixels{}", String::from_iter(flaw))
    });
    let left = left_out.iter().map(|why| format!("left out: {why}"));
    let parts = Vec::from_iter(shown.chain(left));
    if parts.is_empty() {
        "no birds".to_string()
    } else {
        parts.join("; ")
    }
}
