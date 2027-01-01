//! `beaker collage`

use std::collections::BTreeSet;
use std::iter::repeat_n;
use std::path::Path;
use std::process::ExitCode;

use anyhow::{anyhow, Context, Result};
use beaker::collage::pattern::{self, Choices, Ground};
use beaker::collage::print::{self, Inks, Print, Scene, Technique};
use beaker::collage::{
    arrange, cut_out, decor, from_photo, ground, save_memory, text, Arrangement, Backdrop, Bird,
    Decoration, Design, Dial, Finish, Flaw, FromPhoto, Layout, Pattern, Place, Point, Shape, Style,
};
use beaker::count;
use beaker::cutout::Cutter;
use beaker::geometry::PixelRect;
use beaker::mark::may_replace;
use beaker::models::Role;
use beaker::outputs;
use beaker::photo::{self, name_of};
use beaker::record::{InCollage, PlaceInCollage, Record};
use beaker::species::{self, Namer};
use beaker::watch::Event;
use image::{DynamicImage, RgbaImage};

use super::{check_usage, find, open, real, save_as, standard_input, Finder, Job};
use crate::cli::{Background, Collage, Decorations, General, ModelArgs, Target};
use crate::progress;

pub fn run(args: &Collage, general: &General) -> Result<ExitCode> {
    check(args)?;
    let backdrop = backdrop(&args.background)?;
    let found = find(&args.photos, None, standard_input())?;
    let is_single = found.photos.len() < 2 && found.input.is_none();
    let why = "--piece is a part of one photo, so give only that photo";
    check_usage(args.piece.is_none() || is_single, why)?;
    let is_main = |photo: &Path| {
        args.main
            .as_ref()
            .is_none_or(|main| real(photo) == real(main))
    };
    let has_main = args.main.is_none() || found.photos.iter().any(|photo| is_main(&photo.path));
    check_usage(has_main, "the photo of --main is not one of the PHOTOS")?;
    let output = Some(&args.output);
    let mut job = Job::of_found(found, &args.photos, general, output, |record| {
        record.collage = None;
        record.made_by.remove("collage");
        // Also without a bird, as a ready cutout has none that the detector sees.
        true
    })?;
    job.saves = true;
    let finder = Finder::new(&job, &ModelArgs::default(), &args.search)?;
    // Flowers and tiles need no cutouts, unless they are on a plain color.
    let of_photo = match args.layout {
        Some(Design::Pattern(pattern)) if args.background == Background::Auto => Some(pattern),
        _ => None,
    };
    let of_photo = of_photo.filter(|pattern| pattern.is_from_photo());
    let cutter = match of_photo {
        Some(_) => None,
        None => Some(Cutter::new(open(
            Role::Cutout,
            &ModelArgs::default(),
            general,
        )?)?),
    };
    let has_places_for_names = matches!(
        args.layout,
        Some(Design::Layout(Layout::Class | Layout::Plate))
    );
    let namer = (has_places_for_names && !args.no_names).then(|| {
        let model = open(Role::Identify, &ModelArgs::default(), general)?;
        Namer::new(model, species::SURE)
    });
    let namer = namer.transpose()?;

    let (mut records, mut birds) = (Vec::new(), Vec::new());
    let mut best: Option<(usize, FromPhoto)> = None;
    let is_pattern = matches!(args.layout, Some(Design::Pattern(_)));
    // A bird is never larger than the canvas, but a pattern can show it from up close.
    let most = args.size.into_iter().max().filter(|_| !is_pattern);
    let told = job.each(
        |_, photo, record| {
            finder.find(photo, record)?;
            if let (Some(namer), Some(birds)) = (&namer, &mut record.birds) {
                // The input may have names from `beaker identify`.
                if birds.iter().any(|bird| bird.species.is_none()) {
                    record.location_source =
                        Some(namer.name(photo, record.taken, birds, None, false)?);
                    record.set_made_by("identify", &namer.model.run, ());
                }
            }
            let piece = |pattern: Pattern| {
                from_photo(photo, record.birds(), pattern, args.size, &choices(args))
            };
            let cut = |cutter: &Cutter| cut_out(photo, record.birds(), cutter, most);
            let mut cut = cutter.as_ref().map(cut).transpose()?.unwrap_or_default();
            for bird in cut.iter_mut().flatten() {
                bird.about.habitat = record.habitat.map(|habitat| habitat.name);
            }
            Ok((cut, of_photo.and_then(piece)))
        },
        |_, record, (cut, piece)| {
            let may_be_main = is_main(record.photo.as_ref());
            let unclear = cut.iter().filter(|bird| bird.is_none()).count();
            birds.extend(cut.into_iter().flatten());
            let worse = best.as_ref().map_or(-1.0, |(_, best)| best.score);
            if let Some(piece) = piece.filter(|piece| may_be_main && piece.score > worse) {
                best = Some((records.len(), piece));
            }
            records.push(Told {
                record,
                unclear,
                end: birds.len(),
            });
            save_memory(&mut birds, args.size, is_pattern);
            Ok(())
        },
    );
    if told.is_err() || records.is_empty() {
        return job.finish(told, None);
    }

    // The best bird of the photo that has to be the special one.
    let main = args.main.as_ref().filter(|_| of_photo.is_none());
    let main = main.map(|_| {
        let number = records
            .iter()
            .position(|told| is_main(told.record.photo.as_ref()));
        let (first, end) = number.map_or((0, 0), |number| {
            let first = number
                .checked_sub(1)
                .map_or(0, |before| records[before].end);
            (first, records[number].end)
        });
        let best = pattern::best(&birds[first..end], 1);
        let best = best.first().map(|best| first + best);
        best.context("no bird in the photo of --main stands out from the background")
    });
    let main = main.transpose()?;
    let watch = progress::watch();
    watch.tell(Event::Arranging);
    let made = if best.is_none() && birds.is_empty() {
        Err(anyhow!("no birds, so there is no collage"))
    } else {
        // An interruption is an error at once, and other errors are reported after the photos.
        let is_wanted = || !watch.is_stopped();
        Ok(make(
            &birds,
            main,
            best,
            backdrop.as_ref(),
            args,
            &is_wanted,
        )?)
    };
    let saved = made.and_then(|(picture, shown)| Ok((picture.save(&args.output)?, picture, shown)));
    let mut told = Ok(());
    let mut first = 0;
    for (
        number,
        Told {
            mut record,
            unclear,
            end,
        },
    ) in records.into_iter().enumerate()
    {
        let of_photo = saved.as_ref().ok().and_then(|(file, _, shown)| {
            let (places, left_out) =
                shown.of_photo(&record, &birds, number, first..end, unclear)?;
            Some(InCollage {
                file: file.clone(),
                decorations: shown.decorations().to_vec(),
                places,
                left_out,
            })
        });
        first = end;
        let line = of_photo.as_ref().map_or("no birds".to_string(), line);
        if let (Some(_), Some(cutter)) = (&of_photo, &cutter) {
            record.set_made_by("collage", &cutter.model.run, ());
        }
        record.collage = of_photo;
        told = told.and_then(|()| job.tell(&record, &line));
    }
    let (name, picture, shown) = saved?;
    if !args.photos.json && !general.verbosity.is_silent() {
        let why = if picture.size == args.size {
            ""
        } else {
            ", as large as it can be without enlarging them"
        };
        let [width, height] = picture.size;
        let size = format!("{width} x {height} pixels{why}");
        let mut all = count(shown.count(&birds), "bird");
        let decorations = shown.decorations();
        for (k, decoration) in decorations.iter().enumerate() {
            let is_last = k + 1 == decorations.len();
            all += if is_last { " and " } else { ", " };
            all += &decoration.to_string();
        }
        told = told.and_then(|()| job.print(&format!("{all} on {size}, saved {name}\n")));
    }
    job.finish(told, None)
}

/// A photo whose birds are cut out.
struct Told {
    record: Record,
    /// How many birds do not stand out from the background.
    unclear: usize,
    /// The position after its last bird in the list of all.
    end: usize,
}

/// Reports options that contradict each other.
fn check(args: &Collage) -> Result<()> {
    let is_transparent = args.background == Background::Transparent;
    let has_text = matches!(
        &args.layout,
        Some(Design::Layout(Layout::Shape(Shape::Text(_))))
    );
    let has_vectors = matches!(args.print, Some(Technique::Lines | Technique::Spiral));
    let is_from_photo =
        matches!(args.layout, Some(Design::Pattern(pattern)) if pattern.is_from_photo());
    let fills_canvas =
        matches!(args.layout, Some(Design::Pattern(pattern)) if pattern.fills_canvas());
    let has_picture = matches!(
        args.background,
        Background::Scenery(_) | Background::File(_)
    );
    let continues = matches!(args.layout, Some(Design::Layout(Layout::Repeat)));
    let is_pattern = matches!(args.layout, Some(Design::Pattern(_)));
    let has_star = matches!(
        args.layout,
        Some(Design::Layout(
            Layout::Stare(_) | Layout::Shape(Shape::Bird(_))
        ))
    );
    for (is_right, why) in [
        (
            !args.output.is_jpeg() || !is_transparent,
            "a JPEG cannot be transparent: end the name of the --output in .png",
        ),
        (
            args.text.is_none() || has_text,
            "--text needs --layout text",
        ),
        (
            args.copies.is_none() || !matches!(args.layout, Some(Design::Layout(_))),
            "--copies needs a pattern, such as --layout rosette",
        ),
        (
            args.gaze.is_none() || !matches!(args.layout, Some(Design::Pattern(_))),
            "--gaze has no effect in a pattern",
        ),
        (
            args.inks.is_none() || args.print != Some(Technique::Cyanotype),
            "a cyanotype is always blue: use another --print with --inks",
        ),
        (
            args.print.is_none() || !is_transparent,
            "a print cannot be transparent, because its paper is a part of it",
        ),
        (
            args.print.is_none() || !has_picture,
            "a print has paper of one color, so the --background cannot be a picture",
        ),
        (
            !is_from_photo || !is_transparent,
            "flowers and tiles cannot be transparent",
        ),
        (
            !fills_canvas || !has_picture,
            "flower, tiles and escher fill the canvas, so the --background cannot be a picture",
        ),
        (
            args.decorations.is_none() || !(is_pattern || continues),
            "--decorations have no place in a pattern: use another --layout",
        ),
        (
            args.piece.is_none() || is_from_photo,
            "--piece needs --layout flower or --layout tiles",
        ),
        (
            args.main.is_none() || is_pattern || has_star,
            "--main needs a layout with a special bird: stare, silhouette or a pattern",
        ),
        (
            !args.output.is_svg() || has_vectors,
            "an SVG needs --print lines or --print spiral",
        ),
    ] {
        check_usage(is_right, why)?;
    }
    for (dial, _) in &args.adjust {
        let dials = args.layout.as_ref().map_or(&[][..], Dial::of);
        let names = Vec::from_iter(dials.iter().map(|dial| dial.facts().name));
        let name = dial.facts().name;
        let why = match &names[..] {
            [] => format!("--adjust {name} has no effect with this --layout"),
            _ => format!("this --layout has no {name}, only {}", names.join(", ")),
        };
        check_usage(dials.contains(dial), &why)?;
    }
    let missing = String::from_iter(text::missing(args.text.as_deref().unwrap_or_default()));
    let why = format!("--text cannot have {missing}, only Latin, Greek and Cyrillic letters");
    check_usage(missing.is_empty(), &why)
}

/// The picture behind the birds, if they get one.
fn backdrop(background: &Background) -> Result<Option<Backdrop>> {
    Ok(match background {
        Background::Scenery(scenery) => {
            let picture = image::load_from_memory(scenery.file())?;
            Some(scenery.backdrop(picture.into_rgb8()))
        }
        Background::File(path) => {
            let picture = photo::read(path)?.pixels;
            Some(Backdrop::new(picture, Point::new(0.5, 0.5)))
        }
        _ => None,
    })
}

/// The finished collage, and as vector graphics if it is saved as an SVG.
struct Picture {
    pixels: DynamicImage,
    svg: Option<String>,
    size: [u32; 2],
}

impl Picture {
    fn save(&self, output: &Target) -> Result<String> {
        match (&self.svg, output) {
            (Some(svg), Target::File(path)) => {
                outputs::save_svg(path, svg, may_replace)?;
                Ok(name_of(path))
            }
            _ => save_as(output, &self.pixels, "png", None),
        }
    }
}

/// Which birds a collage has.
enum Shown {
    /// The places of the birds, and what is around them.
    Layout(Box<Arrangement>, Vec<Decoration>),
    /// The positions of the birds in a pattern.
    Pattern(Vec<usize>),
    /// The number of the photo of which there is a piece.
    Photo(usize),
}

fn make(
    birds: &[Bird],
    main: Option<usize>,
    piece: Option<(usize, FromPhoto)>,
    backdrop: Option<&Backdrop>,
    args: &Collage,
    is_wanted: &(dyn Fn() -> bool + Sync),
) -> Result<(Picture, Shown)> {
    let middle = Point::new(args.size[0] as f32, args.size[1] as f32) / 2.0;
    let design = args.layout.clone();
    let design = design.unwrap_or_else(|| match Design::of(birds.len()) {
        // One bird is a pattern, unless there is something around it.
        Design::Pattern(_) if args.decorations.is_some() => Design::Layout(Layout::Packed),
        design => design,
    });
    let (picture, scene, shown) = match (piece, design) {
        (Some((photo, piece)), _) => {
            let picture = piece.source.picture(&piece.piece, args.size);
            (picture, None, Shown::Photo(photo))
        }
        (None, Design::Pattern(pattern)) => {
            let choices = Choices {
                star: main,
                ..choices(args)
            };
            let drawn = pattern.picture(birds, args.size, &choices, &|_| is_wanted())?;
            let picture = match backdrop {
                Some(backdrop) => backdrop.under(&drawn.picture),
                None => drawn.picture,
            };
            (picture, None, Shown::Pattern(drawn.birds))
        }
        (None, Design::Layout(layout)) => {
            let mut arrangement = arrange(birds, args.size, &style(args, layout, main), &|_| {
                is_wanted()
            })?;
            let finish = finish(birds, &arrangement, backdrop, args);
            let mut birds = birds.to_vec();
            let (decorations, are_some) = match &args.decorations {
                None => (Vec::new(), false),
                Some(Decorations::These(these)) => (these.clone(), false),
                Some(Decorations::Auto) => {
                    let places = &arrangement.places;
                    let is_shown = |k: usize| places.iter().any(|place| place.bird == k);
                    let shown = birds.iter().enumerate().filter(|(k, _)| is_shown(*k));
                    let shown = Vec::from_iter(shown.map(|(_, bird)| bird));
                    let scenery = match args.background {
                        Background::Scenery(scenery) => Some(scenery),
                        _ => None,
                    };
                    (decor::some(&shown, scenery, args.seed), true)
                }
            };
            let cutouts = decorations.into_iter().map(|decoration| {
                let picture = image::load_from_memory(decoration.file());
                let picture = picture.expect("the file is part of beaker");
                (decoration, decoration.cutout(picture.into_rgba8()))
            });
            let horizon = backdrop.and_then(|backdrop| backdrop.horizon(arrangement.size));
            let decorations =
                decor::decorate(cutouts, are_some, &mut birds, &mut arrangement, horizon);
            if args.print.is_some() {
                let times = args.size[0] as f32 / arrangement.size[0] as f32;
                arrangement = arrangement.scaled(times);
                arrangement.size = args.size;
            }
            let scene = args.print.map(|_| Scene::of(&arrangement, &birds));
            let picture = match (&scene, backdrop) {
                (Some(_), _) => RgbaImage::new(1, 1),
                (_, Some(backdrop)) => {
                    let canvas = backdrop.canvas(arrangement.size);
                    arrangement.picture_on(canvas, &birds, &finish, |_| {})
                }
                _ => arrangement.picture(&birds, &finish),
            };
            // Decorations are not birds, and have no photo.
            arrangement
                .places
                .retain(|place| !birds[place.bird].is_decoration);
            (
                picture,
                scene,
                Shown::Layout(arrangement.into(), decorations),
            )
        }
    };
    let Some(technique) = args.print else {
        let size = picture.dimensions().into();
        let picture = DynamicImage::from(picture);
        let pixels = match args.background {
            Background::Transparent => picture,
            _ => picture.into_rgb8().into(),
        };
        return Ok((
            Picture {
                pixels,
                svg: None,
                size,
            },
            shown,
        ));
    };
    let scene = scene.unwrap_or_else(|| Scene::new(picture, middle));
    let print = Print {
        inks: args.inks.clone().unwrap_or(Inks::Auto),
        paper: match args.background {
            Background::Plain(color) => Some(color),
            _ => None,
        },
        seed: args.seed,
        ..Print::of(technique)
    };
    let printed = print::print(&scene, &print, &|_, _| is_wanted())?;
    let picture = Picture {
        svg: args.output.is_svg().then(|| printed.svg()).flatten(),
        size: printed.picture.dimensions().into(),
        pixels: printed.picture.into(),
    };
    Ok((picture, shown))
}

fn style(args: &Collage, layout: Layout, main: Option<usize>) -> Style {
    let layout = match (layout, &args.text) {
        (_, Some(text)) => Layout::Shape(Shape::Text(text.clone())),
        (Layout::Stare(_), _) => Layout::Stare(main),
        (Layout::Shape(Shape::Bird(_)), _) if main.is_some() => Layout::Shape(Shape::Bird(main)),
        (layout, _) => layout,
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

fn choices(args: &Collage) -> Choices {
    Choices {
        ground: match args.background {
            Background::Plain(color) => Ground::Plain(color),
            Background::Transparent | Background::Scenery(_) | Background::File(_) => {
                Ground::Transparent
            }
            // A print has paper instead.
            Background::Auto if args.print.is_some() => Ground::Transparent,
            Background::Auto => Ground::Suiting,
        },
        copies: args.copies.map(usize::from),
        spacing: args.spacing,
        max_turn: args.max_turn,
        may_mirror: !args.no_mirror,
        border: args.border.unwrap_or(0.0),
        shadow: args.shadow.unwrap_or(0.0),
        star: None,
        piece: args.piece,
        seed: args.seed,
        dials: args.adjust.iter().copied().collect(),
    }
}

fn finish(
    birds: &[Bird],
    arrangement: &Arrangement,
    backdrop: Option<&Backdrop>,
    args: &Collage,
) -> Finish {
    let usual = match backdrop {
        Some(_) => Finish::on_picture(),
        None => Finish::default(),
    };
    Finish {
        border: args.border.unwrap_or(usual.border),
        shadow: args.shadow.unwrap_or(usual.shadow),
        ground: match (&args.background, backdrop) {
            (_, Some(backdrop)) => Some(backdrop.color()),
            (Background::Transparent, _) => None,
            (Background::Plain(color), _) => Some(*color),
            _ => {
                let shown = arrangement.places.iter();
                Some(ground::pale(&Vec::from_iter(shown.map(|p| &birds[p.bird]))))
            }
        },
        paper: args.paper,
        ..usual
    }
}

impl Shown {
    fn decorations(&self) -> &[Decoration] {
        match self {
            Self::Layout(_, decorations) => decorations,
            _ => &[],
        }
    }

    fn count(&self, birds: &[Bird]) -> usize {
        let shown = match self {
            // In some layouts, birds have several places.
            Self::Layout(arrangement, _) => {
                arrangement.places.iter().map(|place| place.bird).collect()
            }
            Self::Pattern(birds) => BTreeSet::from_iter(birds.iter().copied()),
            Self::Photo(_) => return 1,
        };
        shown
            .into_iter()
            .map(|bird| 1 + birds[bird].about.others)
            .sum()
    }

    /// Where the birds of a photo are, and why others are left out. `None` if the photo has no birds.
    fn of_photo(
        &self,
        record: &Record,
        birds: &[Bird],
        number: usize,
        mine: std::ops::Range<usize>,
        unclear: usize,
    ) -> Option<(Vec<PlaceInCollage>, Vec<String>)> {
        let (mut places, mut left_out) = (Vec::new(), Vec::new());
        match self {
            Self::Layout(arrangement, _) => {
                (places, left_out) = in_collage(birds, arrangement, mine, unclear);
                if places.is_empty() && left_out.is_empty() {
                    return None;
                }
            }
            Self::Pattern(_) if mine.is_empty() && unclear == 0 => return None,
            Self::Pattern(shown) => {
                let others = mine.filter(|bird| !shown.contains(bird)).count();
                left_out.extend(repeat_n(
                    "other birds suit the pattern better".to_string(),
                    others,
                ));
                left_out.extend(repeat_n(HIDDEN.to_string(), unclear));
            }
            Self::Photo(photo) if *photo == number => {}
            Self::Photo(_) if record.birds().is_empty() => return None,
            Self::Photo(_) => left_out.push("another photo suits the pattern better".to_string()),
        }
        Some((places, left_out))
    }
}

const HIDDEN: &str = "does not stand out from the background";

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
    let left_out = left_out.chain(repeat_n(HIDDEN.to_string(), unclear));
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
fn line(
    InCollage {
        places, left_out, ..
    }: &InCollage,
) -> String {
    let shown = places.iter().map(|place| {
        let PixelRect { width, height, .. } = place.bounds;
        let flaw = place.flaw.iter().map(|flaw| format!(", although {flaw}"));
        format!("{width} x {height} pixels{}", String::from_iter(flaw))
    });
    let left = left_out.iter().map(|why| format!("left out: {why}"));
    let parts = Vec::from_iter(shown.chain(left));
    if parts.is_empty() {
        "in the pattern".to_string()
    } else {
        parts.join("; ")
    }
}
