//! `beaker crop`

use std::collections::BTreeSet;
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result};
use image::imageops::crop_imm;

use super::{Finder, Job};
use crate::cli::{Crop, General, ModelArgs, Parts, Target};
use crate::count;
use crate::detector::{line, Bird, Class};

pub fn run(args: &Crop, general: &General) -> Result<ExitCode> {
    let job = Job::of_pictures(&args.to, &args.photos, general, |record| {
        for bird in record.birds.iter_mut().flatten() {
            bird.crops.clear();
        }
        record.may_have_birds()
    })?;
    let finder = Finder::new(&job, &ModelArgs::default(), &args.search)?;
    let is_wanted = |class| args.part.iter().any(|parts| parts.includes(class));
    let wanted = || Class::ALL.into_iter().filter(|class| is_wanted(*class));
    let noun = match args.part[..] {
        [Parts::One(class)] => class.name(),
        _ => "crop",
    };
    let is_png = args.to.output.as_ref().is_some_and(Target::is_png);
    let [all, eyeless] = [0, 0].map(AtomicUsize::new);
    let done = job.run(
        |source, photo, record| {
            finder.find(photo, record)?;
            let (width, height) = photo.pixels.dimensions();
            let birds = record.birds.as_deref_mut().unwrap_or_default();
            all.fetch_add(birds.len(), Ordering::Relaxed);
            let blind = birds.iter().filter(|bird| bird.eyes.is_empty());
            eyeless.fetch_add(blind.count(), Ordering::Relaxed);
            let number = |bird: &Bird| wanted().map(|class| bird.parts(class).len()).sum::<usize>();
            job.check_room(birds.iter().map(number).sum(), noun)?;
            for (number, bird) in numbers(birds).into_iter().zip(birds) {
                for class in wanted() {
                    let parts = bird.parts(class);
                    for (k, part) in parts.iter().enumerate() {
                        let rect = part.bbox.padded(args.padding);
                        let rect = rect.square_pixels(width, height).with_context(|| {
                            format!("the box of the {} is outside the photo", class.name())
                        })?;
                        // Both eyes of one bird can be visible.
                        let letter = (parts.len() > 1).then(|| char::from(b'a' + k as u8 % 26));
                        let letter = letter.map(String::from).unwrap_or_default();
                        let suffix = format!("_crop-{}{number}{letter}", class.name());
                        let (x, y, width, height) = (rect.x, rect.y, rect.width, rect.height);
                        let clear = is_png.then(|| photo.with_alpha()).flatten();
                        let crop = match clear {
                            Some(clear) => crop_imm(&clear, x, y, width, height).to_image().into(),
                            None => crop_imm(&photo.pixels, x, y, width, height)
                                .to_image()
                                .into(),
                        };
                        let file = job.save(source, photo, &suffix, "jpg", &crop)?;
                        bird.crops.push(file);
                    }
                }
            }
            Ok(())
        },
        |record| {
            let birds = record.birds();
            if birds.is_empty() {
                return line(birds);
            }
            let told = match birds.iter().map(|bird| bird.crops.len()).sum() {
                0 => format!(
                    "no {} found",
                    Vec::from_iter(wanted().map(Class::name)).join(" or ")
                ),
                crops => format!("saved {}", count(crops, "crop")),
            };
            format!("{}, {told}", line(birds))
        },
    );
    let (all, eyeless) = (all.into_inner(), eyeless.into_inner());
    if is_wanted(Class::Eye) && eyeless > 0 {
        // The birds in lines can come from close-ups already.
        let hint = if args.search.close_ups || job.knows_birds() {
            ""
        } else {
            "; --close-ups looks again from nearer"
        };
        log::warn!("No eye found on {eyeless} of {}{hint}", count(all, "bird"));
    }
    done
}

/// What tells the files of a photo's birds apart, such as `-03`. Nothing for a bird that always was alone.
fn numbers(birds: &[Bird]) -> Vec<String> {
    let mut numbers = Vec::from_iter(birds.iter().map(|bird| bird.number));
    // Somebody who brings boxes need not number them.
    let known: BTreeSet<_> = numbers.iter().flatten().collect();
    if birds.len() > 1 && known.len() < birds.len() {
        numbers = (1..=birds.len()).map(Some).collect();
    }
    let text = |number: Option<usize>| match number {
        // Two digits, so that the names sort, whichever birds are left out.
        Some(number) => format!("-{number:02}"),
        None => String::new(),
    };
    numbers.into_iter().map(text).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_bird_of_a_photo_gets_a_file_of_its_own() {
        let numbered = |numbers: &[Option<usize>]| {
            let birds = numbers.iter().map(|&number| Bird {
                number,
                ..Bird::default()
            });
            super::numbers(&Vec::from_iter(birds))
        };
        assert_eq!(numbered(&[None]), [""]);
        assert_eq!(numbered(&[Some(3), Some(12)]), ["-03", "-12"]);
        assert_eq!(numbered(&[Some(3)]), ["-03"], "the other was left out");
        assert_eq!(numbered(&[None, None]), ["-01", "-02"]);
        assert_eq!(numbered(&[Some(1), Some(1)]), ["-01", "-02"]);
    }
}
