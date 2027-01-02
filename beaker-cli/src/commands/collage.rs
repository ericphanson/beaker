//! `beaker collage`

use std::collections::{BTreeMap, BTreeSet};
use std::iter::{self, repeat_n};
use std::ops::Range;
use std::path::Path;
use std::process::ExitCode;

use anyhow::{anyhow, Context, Result};
use beaker::animation::scene::{canvas, explain, Stage};
use beaker::animation::Scene as Landscape;
use beaker::collage::pattern::{self, Choices, Drawn, Ground};
use beaker::collage::print::{self, Inks, Print, Scene, Technique};
use beaker::collage::svg::{self, Sheet};
use beaker::collage::{
    arrange, backdrop, credit, credits, decor, from_photo, ground, save_memory, text, Arrangement,
    Backdrop, Bird, Credit, Decoration, Design, Dial, Dials, Finish, FromPhoto, Layout, Pattern,
    Place, Point, Reason, Shape, Sizes, Source, Style, LEFT_OUT,
};
use beaker::count;
use beaker::geometry::PixelRect;
use beaker::mark::may_replace;
use beaker::outputs;
use beaker::photo::{self, name_of};
use beaker::record::{InCollage, PlaceInCollage};
use beaker::watch::Event;
use image::{DynamicImage, RgbaImage};

use super::cast::{hidden, Cast, Scissors, Told};
use super::page::{Aside, Before, Finished};
use super::scene::{self, Ready, Set, Wanted};
use super::{check_usage, find, real, save_as, standard_input, Job};
use crate::cli::{
    hold_birds, Arranged, Background, Collage, Decorations, General, PageOfCredits, Target,
};
use crate::progress;

/// A scene has at most this many birds, as in `beaker animate --birds`.
const MOST: usize = 50;

pub fn run(args: &Collage, general: &General) -> Result<ExitCode> {
    check(args)?;
    let is_scene = args.is_scene();
    let (mut picture, own) = match is_scene {
        true => (None, scene::own_photo(&args.background, None)?),
        false => (picture_of(&args.background)?, None),
    };
    let found = find(&args.photos, None, standard_input())?;
    let is_single = found.photos.len() < 2 && found.input.is_none();
    let why = "--piece is a part of one photo, so give only that photo";
    check_usage(args.piece.is_none() || is_single, why)?;
    for main in &args.main {
        let is_there = found.photos.iter().any(|photo| is_same(&photo.path, main));
        check_usage(is_there, "the photo of --main is not one of the PHOTOS")?;
    }
    let output = Some(&args.output);
    let mut job = Job::of_found(found, &args.photos, general, output, |record| {
        record.collage = None;
        record.made_by.remove("collage");
        // Also without a bird, as a ready cutout has none that the detector sees.
        true
    })?;
    job.saves = true;
    // Flowers and tiles need no cutouts, unless they are on a plain color.
    let of_photo = match args.design() {
        Some(Design::Pattern(pattern)) if args.background == Background::Auto => Some(*pattern),
        _ => None,
    };
    let of_photo = of_photo.filter(|pattern| pattern.is_from_photo());
    let has_places_for_names = matches!(
        args.design(),
        Some(Design::Layout(Layout::Class | Layout::Plate))
    );
    // The species also tell how large the birds are, and where they are in a scene.
    let is_branch = args.design() == Some(&Design::Layout(Layout::Branch));
    let has_sizes = match args.design() {
        Some(Design::Layout(layout)) => {
            let style = Style {
                dials: dials(args),
                ..Style::of(layout.clone())
            };
            style.sizes() != Sizes::Equal
        }
        _ => false,
    };
    let has_names = (has_places_for_names || is_scene) && !args.no_names || has_sizes;
    // The page shows the birds also if the collage itself needs no cutouts.
    let has_page = args.page.credits.is_some();
    let cuts = of_photo.is_none() || has_page;
    // In an SVG, each bird is an object with the name of its species.
    let has_objects = args.output.is_svg() && args.print.is_none() && of_photo.is_none();
    let identifies = has_names || (has_page || has_objects) && !args.no_names;
    // The birds in the background are not in the input.
    let has_own = own.is_some();
    let names = identifies && (has_own || job.lacks_names);
    let mut scissors = Scissors::new(&job, &args.search, general, cuts, names)?;
    if (has_page || is_scene) && (has_own || job.lacks_joints) {
        scissors.find_joints(general)?;
    }

    let mut cast = Cast::default();
    let mut asides = Vec::new();
    let mut best: Option<(usize, FromPhoto)> = None;
    let is_pattern = matches!(args.design(), Some(Design::Pattern(_)));
    // A bird is never larger than the canvas, but a pattern can show it from up close.
    let sharp = if is_scene { scene::SHARP } else { args.size };
    let most = sharp.into_iter().max().filter(|_| !is_pattern);
    let set = own.map(|own| own.with_birds(&scissors, most, general));
    let set = set.transpose()?;
    let told = job.each(
        |_, photo, record| {
            let before = Before::of(record, has_names);
            let mut cut = scissors.cut(photo, record, most)?;
            if is_scene {
                let tidy = |bird: Option<Bird>| Some(scene::tidy(bird?, !args.no_names));
                cut = cut.into_iter().map(tidy).collect();
            }
            let birds = cut.iter_mut().flatten().filter(|_| has_page);
            let aside = birds.map(|bird| match is_scene {
                // It needs everything that is known about the birds, also without a page.
                true => Aside::default(),
                false => before.set_aside(bird),
            });
            let aside = Vec::from_iter(aside);
            let piece = |pattern: Pattern| {
                from_photo(photo, record.birds(), pattern, args.size, &choices(args))
            };
            Ok((cut, aside, of_photo.and_then(piece)))
        },
        |_, record, (cut, aside, piece)| {
            let main = args.main.first();
            let may_be_main = main.is_none_or(|main| is_same(record.photo.as_ref(), main));
            let worse = best.as_ref().map_or(-1.0, |(_, best)| best.score);
            if let Some(piece) = piece.filter(|piece| may_be_main && piece.score > worse) {
                best = Some((cast.photos.len(), piece));
            }
            cast.add(record, cut);
            asides.extend(aside);
            save_memory(&mut cast.birds, sharp, is_pattern || is_scene);
            Ok(())
        },
    );
    if is_branch {
        // A piece of its perch beside a bird would hang in the air.
        let birds = std::mem::take(&mut cast.birds).into_iter();
        cast.birds = birds.map(Bird::without_loose_pieces).collect();
    }
    if told.is_err() || cast.photos.is_empty() {
        return job.finish(told, None);
    }

    let mut args = args.clone();
    let landscape = (is_scene && !cast.birds.is_empty()).then(|| planned(&cast, set, &args));
    let landscape = landscape.transpose()?;
    let Cast { birds, photos } = cast;
    let is_sky = is_branch && args.background == Background::Auto && args.print.is_none();
    let is_chosen = match is_scene {
        true => !matches!(
            args.background,
            Background::Scenery(_) | Background::File(_)
        ),
        false => is_sky || args.background == Background::Picture,
    };
    if let Some(landscape) = &landscape {
        if let Some(scenery) = landscape.scene.stage.scenery {
            args.background = Background::Scenery(scenery);
        }
        if has_page {
            picture = picture_of(&args.background)?;
        }
    } else if is_chosen && !is_scene {
        let choose = match is_branch {
            true => backdrop::behind_boughs,
            false => backdrop::best,
        };
        let scenery = choose(&Vec::from_iter(&birds), args.seed);
        args.background = Background::Scenery(scenery);
        picture = picture_of(&args.background)?;
    }
    let args = &args;
    let scenery = match args.background {
        Background::Scenery(scenery) => Some(scenery),
        _ => None,
    };

    // The best bird of each photo that has to be special, or the next one if the photo is given again.
    let mut main = Vec::new();
    for photo in args.main.iter().filter(|_| of_photo.is_none()) {
        let mut all = photos.iter();
        let photo = all.find(|told| is_same(told.record.photo.as_ref(), photo));
        let mine = photo.map_or(0..0, |told| told.birds.clone());
        let best = pattern::best(&birds[mine.clone()], mine.len());
        let mut best = best.into_iter().map(|best| mine.start + best);
        let next = best.find(|bird| !main.contains(bird));
        main.push(next.with_context(|| match mine.len() {
            0 => "no bird in the photo of --main stands out from the background".to_string(),
            count => format!("a photo is given for --main more often than it has birds ({count})"),
        })?);
    }
    let picture_behind = picture.as_ref();
    let watch = progress::watch();
    watch.tell(Event::Arranging);
    let made = if best.is_none() && (birds.is_empty() || of_photo.is_some()) {
        Err(anyhow!("no birds, so there is no collage"))
    } else {
        // An interruption is an error at once, and other errors are reported after the photos.
        let is_wanted = || !watch.is_stopped();
        let of_photos = photos.iter().filter_map(|told| told.record.credit.clone());
        let of_photos = Vec::from_iter(of_photos);
        match &landscape {
            Some(ready) => ready
                .has_birds()
                .map(|()| draw(ready, &birds, &of_photos, args)),
            None => Ok(make(
                &birds,
                &main,
                best,
                picture_behind,
                &of_photos,
                args,
                &is_wanted,
            )?),
        }
    };
    watch.check()?;
    let saved = made.and_then(|(mut picture, shown)| {
        if let (true, Shown::Layout(arrangement, _)) = (args.explain, &shown) {
            let is_transparent = picture.pixels.color().has_alpha();
            let mut pixels = picture.pixels.into_rgba8();
            explain::on_birds(&mut pixels, &birds, arrangement);
            let pixels = DynamicImage::from(pixels);
            picture.pixels = match is_transparent {
                true => pixels,
                false => pixels.into_rgb8().into(),
            };
        }
        if args.output.is_svg() && !picture.has_objects {
            log::warn!(
                "this design has no separate objects, so the SVG contains it as one picture"
            );
        }
        let file = picture.save(&args.output)?;
        let page = args.page.credits.as_ref().map(|to| {
            let boughs = match &shown {
                Shown::Layout(arrangement, _) => arrangement.setting.boughs.len(),
                Shown::Scene(moment) => moment.plants.len(),
                _ => 0,
            };
            let finished = Finished {
                picture: picture.pixels.to_rgba8(),
                birds: &birds,
                asides: &asides,
                photos: &photos,
                shown: shown.birds(&photos),
                large: if let Shown::Pattern(drawn) = &shown {
                    drawn.large
                } else {
                    None
                },
                design: (!is_scene).then(|| design_of(birds.len(), args)),
                backdrop: picture_behind,
                decorations: shown.decorations(),
                boughs,
                moves: false,
            };
            finished.save(args, to)
        });
        Ok((file, page.transpose()?.unwrap_or_default(), picture, shown))
    });
    let mut told = Ok(());
    for (number, photo) in photos.into_iter().enumerate() {
        let of_photo = saved.as_ref().ok().and_then(|(file, pages, _, shown)| {
            let (places, left_out) = shown.of_photo(&photo, &birds, number)?;
            let chosen = (1..)
                .zip(&main)
                .filter(|(_, bird)| photo.birds.contains(bird));
            let mut chosen = Vec::from_iter(chosen.map(|(k, _)| k));
            if matches!(shown, Shown::Photo(its) if *its == number && !args.main.is_empty()) {
                chosen.push(1);
            }
            Some(InCollage {
                file: file.clone(),
                background: scenery,
                decorations: shown.decorations().to_vec(),
                credits: credits_of(args, shown.decorations()),
                credits_files: pages.clone(),
                main: chosen,
                places,
                left_out,
            })
        });
        let line = of_photo.as_ref().map_or("no birds".to_string(), line);
        let mut record = photo.record;
        if let (Some(_), Some(cutter)) = (&of_photo, &scissors.cutter) {
            record.set_made_by("collage", &cutter.model.run, ());
        }
        record.collage = of_photo;
        told = told.and_then(|()| job.tell(&record, &line));
    }
    let (name, pages, picture, shown) = saved?;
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
        let behind = scenery.filter(|_| is_chosen);
        let behind = behind.map(|scenery| format!(" with the background {}", scenery.name()));
        let behind = behind.unwrap_or_default();
        let names = Vec::from_iter(iter::once(name).chain(pages)).join(", ");
        let line = format!("{all} on {size}{behind}, saved {names}\n");
        told = told.and_then(|()| job.print(&line));
    }
    job.finish(told, None)
}

fn is_same(photo: &Path, other: &Path) -> bool {
    real(photo) == real(other)
}

/// Reports options that contradict each other.
fn check(args: &Collage) -> Result<()> {
    if args.is_scene() {
        check_scene(args)?;
    }
    let is_transparent = args.background == Background::Transparent;
    let has_text = matches!(
        args.design(),
        Some(Design::Layout(Layout::Shape(Shape::Text(_))))
    );
    let has_vectors = matches!(args.print, Some(Technique::Lines | Technique::Spiral));
    let is_from_photo =
        matches!(args.design(), Some(Design::Pattern(pattern)) if pattern.is_from_photo());
    let fills_canvas =
        matches!(args.design(), Some(Design::Pattern(pattern)) if pattern.fills_canvas());
    let has_picture = matches!(
        args.background,
        Background::Picture | Background::Scenery(_) | Background::File(_) | Background::Fade(_)
    );
    let continues = matches!(args.design(), Some(Design::Layout(Layout::Repeat)));
    let is_pattern = matches!(args.design(), Some(Design::Pattern(_)));
    let has_star = matches!(
        args.design(),
        Some(Design::Layout(
            Layout::Stare(_) | Layout::Shape(Shape::Bird(_))
        ))
    );
    let title = args.title.title();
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
            args.copies.is_none() || !matches!(args.design(), Some(Design::Layout(_))),
            "--copies needs a pattern, such as --layout rosette",
        ),
        (
            args.gaze.is_none() || !matches!(args.design(), Some(Design::Pattern(_))),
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
            "a print has paper of one color, so the --background cannot be a picture or two colors",
        ),
        (
            !is_from_photo || !is_transparent,
            "flowers and tiles cannot be transparent",
        ),
        (
            !fills_canvas || !has_picture,
            "flower, tiles and escher fill the canvas, so the --background cannot be a picture or two colors",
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
            args.main.is_empty() || is_pattern || has_star,
            "--main needs a layout with a special bird: stare, silhouette or a pattern",
        ),
        (
            title.is_none() || !is_pattern,
            "a pattern has no --title: use another --layout",
        ),
        (
            title
                .as_ref()
                .is_none_or(|title| !title.text.trim().is_empty()),
            "--title has no letters",
        ),
        (
            !args.explain || !is_pattern,
            "--explain needs birds with a place of their own, and a pattern has none: use another --layout",
        ),
        (
            !args.explain || !args.output.is_svg(),
            "--explain writes on the pixels of a picture: end the name of the --output in .png",
        ),
        (
            title.is_none() || !args.output.is_svg() || !has_vectors,
            "an SVG of this --print has only the lines of the birds: use PNG for a --title",
        ),
    ] {
        check_usage(is_right, why)?;
    }
    if let (Some(Design::Pattern(pattern)), true) = (args.design(), args.no_mirror) {
        let why = match pattern {
            Pattern::Flower => "the petals of a flower are mirrored, so it cannot have --no-mirror",
            Pattern::Tiles => {
                "most tiles are mirrored: with --no-mirror, they need --adjust symmetry=p6, p4 or p3"
            }
            Pattern::Rosette => "--adjust facing=on needs mirrored birds: leave out --no-mirror",
            _ => "with --no-mirror, --adjust frieze can only be mixed, one-way or tumbling",
        };
        check_usage(!pattern.needs_mirrors(&dials(args)), why)?;
    }
    for (dial, _) in &args.adjust {
        let dials = match &args.layout {
            Some(Arranged::Design(design)) => Dial::of(design),
            Some(Arranged::Scene) => &Dial::OF_SCENE,
            None => &[],
        };
        let names = Vec::from_iter(dials.iter().map(|dial| dial.facts().name));
        let name = dial.facts().name;
        let why = match &names[..] {
            [] => format!("--adjust {name} has no effect with this --layout"),
            _ => format!("this --layout has no {name}, only {}", names.join(", ")),
        };
        check_usage(dials.contains(dial), &why)?;
    }
    let most = match args.design() {
        Some(Design::Pattern(pattern)) => {
            pattern.most_stars(args.size, args.copies.map(usize::from))
        }
        _ => 1,
    };
    let why = match args.design() {
        Some(Design::Pattern(Pattern::Border)) => {
            let rows = count(most, "row");
            format!("there is only room for {rows}, one for each --main: use --copies for more")
        }
        _ => format!("this --layout uses only {} of --main", count(most, "bird")),
    };
    check_usage(args.main.len() <= most, &why)?;
    check_text("--text", args.text.as_deref())?;
    check_page(&args.page)?;
    check_text("--title", title.as_ref().map(|title| title.text.as_str()))
}

/// Reports options that have no effect in a scene.
fn check_scene(args: &Collage) -> Result<()> {
    let typed = |options: &[(&str, bool)]| {
        let typed = options.iter().filter(|(_, is_typed)| *is_typed);
        Vec::from_iter(typed.map(|(name, _)| *name)).join(" and ")
    };
    let places = typed(&[
        ("--gaze", args.gaze.is_some()),
        ("--max-turn", args.max_turn.is_some()),
        ("--no-mirror", args.no_mirror),
        ("--spacing", args.spacing.is_some()),
        ("--copies", args.copies.is_some()),
    ]);
    let why = format!(
        "leave out {places}: in a scene, each bird stands, swims or flies where it suits its photo"
    );
    check_usage(places.is_empty(), &why)?;
    let looks = typed(&[
        ("--border", args.border.is_some_and(|border| border > 0.0)),
        ("--shadow", args.shadow.is_some_and(|shadow| shadow > 0.0)),
        ("--paper", args.paper.is_some()),
    ]);
    let why = format!("leave out {looks}: in a scene, the birds are a part of the landscape");
    check_usage(looks.is_empty(), &why)?;
    let why = "a scene has no --title yet: use another --layout";
    check_usage(args.title.title().is_none(), why)?;
    let why = "a scene cannot be a print, because there is a picture behind the birds: use another --layout";
    check_usage(args.print.is_none(), why)?;
    let why = match &args.background {
        Background::Auto | Background::Picture | Background::File(_) => None,
        Background::Scenery(scenery) if Stage::sceneries().any(|one| one == *scenery) => None,
        Background::Scenery(_) => Some("birds have no places in this --background"),
        Background::Transparent | Background::Plain(_) | Background::Fade(_) => {
            Some("a scene needs a --background with sky, water or ground")
        }
    };
    let why = why.map(|why| {
        let all = scene::sceneries();
        format!("{why}: use a photo of your own, or one of {all}")
    });
    check_usage(why.is_none(), &why.unwrap_or_default())?;
    let plants = args.decorations.as_ref().map_or(Ok(()), hold_birds);
    let why = plants.err().map(|why| format!("--decorations: {why}"));
    check_usage(why.is_none(), &why.unwrap_or_default())
}

/// Reports letters that the page with the credits cannot have.
pub fn check_page(page: &PageOfCredits) -> Result<()> {
    for (option, text) in [
        ("--credits-title", &page.credits_title),
        ("--credits-note", &page.credits_note),
        ("--credits-name", &page.credits_name),
    ] {
        check_text(option, text.as_deref())?;
    }
    Ok(())
}

/// Reports letters that beaker's font for the birds, or for titles, doesn't have.
pub fn check_text(option: &str, text: Option<&str>) -> Result<()> {
    let missing = String::from_iter(text::missing(text.unwrap_or_default()));
    let why = format!("{option} cannot have {missing}, only Latin, Greek and Cyrillic letters");
    check_usage(missing.is_empty(), &why)
}

/// The picture behind the birds, if they get one.
pub fn picture_of(background: &Background) -> Result<Option<Backdrop>> {
    Ok(match background {
        Background::Scenery(scenery) => {
            let picture = image::load_from_memory(scenery.file())?;
            Some(scenery.backdrop(picture.into_rgb8()))
        }
        Background::File(path) => {
            let picture = photo::read(path)?.pixels;
            Some(Backdrop::new(picture, Point::new(0.5, 0.5)))
        }
        Background::Fade([top, bottom]) => Some(Backdrop::fade(*top, *bottom)),
        _ => None,
    })
}

/// Where the picture behind the birds comes from.
pub fn behind(background: &Background) -> Option<Credit> {
    match background {
        Background::Scenery(scenery) => Some(scenery.credit()),
        Background::File(path) => Some(Credit::of(credit::Role::Background, name_of(path))),
        _ => None,
    }
}

/// Where the parts of a collage come from that are not from the PHOTOS.
pub fn credits_of(args: &Collage, decorations: &[Decoration]) -> Vec<Credit> {
    let background = behind(&args.background);
    let decorations = decorations.iter().map(|decoration| decoration.credit());
    let font = args.title.title().map(|title| title.font.credit());
    credits(background.into_iter().chain(decorations).chain(font))
}

/// The finished collage, and as vector graphics if it is saved as an SVG.
struct Picture {
    pixels: DynamicImage,
    svg: Option<String>,
    /// Whether the SVG has lines or birds that can be changed one by one.
    has_objects: bool,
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
    Pattern(Drawn),
    Scene(Moment),
    /// The number of the photo of which there is a piece.
    Photo(usize),
}

/// The birds of a scene at the moment that the picture shows.
struct Moment {
    size: [u32; 2],
    places: Vec<Place>,
    /// What is wrong with some of them, although they are there.
    flaws: Vec<(usize, String)>,
    reasons: BTreeMap<usize, Vec<Reason>>,
    plants: Vec<Decoration>,
    /// The others, and why they aren't there.
    left_out: Vec<(usize, Reason)>,
}

/// The scene that `beaker animate` makes of these birds. `set` is somebody's own photo as the background.
fn planned(cast: &Cast, set: Option<Set>, args: &Collage) -> Result<Ready> {
    let skins = scene::skins(&cast.birds);
    let wanted = Wanted {
        background: &args.background,
        decorations: args.decorations.as_ref(),
        size: canvas(args.size),
        seed: args.seed,
        sizes: dials(args).sizes().unwrap_or(Sizes::Natural),
        most: MOST,
    };
    let choice = scene::choice(cast, set.as_ref(), &wanted);
    Ready::new(Landscape::new(&cast.birds, &skins, &choice), skins, set)
}

/// Draws the best moment of a scene.
fn draw(ready: &Ready, birds: &[Bird], of_photos: &[Credit], args: &Collage) -> (Picture, Shown) {
    let (scene, skins) = (&ready.scene, &ready.skins);
    let time = scene.best(birds, skins);
    let size = scene.fitted(time, birds, skins, args.size);
    let times = scene.times(size);
    let places = scene.at(time, skins).into_iter().map(|shown| {
        let seat = shown.seat();
        Place {
            at: Point::new(seat.at.x * times.x, seat.at.y * times.y),
            size: seat.size * times.x,
            ..seat
        }
    });
    let [width, height] = size.map(|side| side as f32);
    let is_seen = |place: &Place| {
        let bounds = place.bounds(&birds[place.bird]);
        bounds.right > 0.0 && bounds.left < width && bounds.bottom > 0.0 && bounds.top < height
    };
    let places = Vec::from_iter(places.filter(is_seen));
    let is_there = |bird: usize| places.iter().any(|place| place.bird == bird);
    let away = scene.actors.iter().filter(|actor| !is_there(actor.bird));
    let elsewhere = Reason::new("Flies past at another moment", Source::Chance, LEFT_OUT);
    let elsewhere = elsewhere.because("it flies past at another moment of the scene");
    let away = away.map(|actor| (actor.bird, elsewhere.clone()));
    let others = scene.left_out.iter().cloned();
    let flaws = scene.actors.iter();
    let flaws = flaws.filter_map(|actor| Some((actor.bird, actor.flaw.clone()?)));
    let reasons = scene.actors.iter();
    let reasons = reasons.map(|actor| (actor.bird, actor.reasons.clone()));
    let moment = Moment {
        size,
        flaws: flaws.collect(),
        reasons: reasons.collect(),
        plants: scene::decorations(scene).collect(),
        left_out: others.chain(away).collect(),
        places,
    };
    let mut pixels = ready.picture(birds, time, size);
    if args.explain {
        scene.explain(&mut pixels, skins, time);
    }
    let pixels = DynamicImage::from(pixels).into_rgb8().into();
    let svg = args.output.is_svg().then(|| {
        let credits = credits(ready.credits().into_iter().chain(of_photos.iter().cloned()));
        let sheet = Sheet {
            title: None,
            credits: &credits,
            backdrop: None,
        };
        svg::one_picture(&pixels, &sheet)
    });
    let picture = Picture {
        pixels,
        svg,
        has_objects: false,
        size,
    };
    (picture, Shown::Scene(moment))
}

fn design_of(birds: usize, args: &Collage) -> Design {
    args.design()
        .cloned()
        .unwrap_or_else(|| match Design::of(birds) {
            // One bird is a pattern, unless there is something around it.
            Design::Pattern(_) if args.decorations.is_some() || args.title.title().is_some() => {
                Design::Layout(Layout::Packed)
            }
            design => design,
        })
}

fn make(
    birds: &[Bird],
    main: &[usize],
    piece: Option<(usize, FromPhoto)>,
    backdrop: Option<&Backdrop>,
    of_photos: &[Credit],
    args: &Collage,
    is_wanted: &(dyn Fn() -> bool + Sync),
) -> Result<(Picture, Shown)> {
    let middle = Point::new(args.size[0] as f32, args.size[1] as f32) / 2.0;
    let title = args.title.title();
    let name = title.as_ref().map(|title| title.text.clone());
    let sheet = Sheet {
        title: name.as_deref(),
        credits: &[],
        backdrop,
    };
    let credits = |decorations: &[Decoration]| {
        let others = credits_of(args, decorations).into_iter();
        credits(others.chain(of_photos.iter().cloned()))
    };
    let has_objects = args.output.is_svg() && args.print.is_none();
    let mut svg = None;
    let (picture, scene, shown) = match (piece, design_of(birds.len(), args)) {
        (Some((photo, piece)), _) => {
            let picture = piece.source.picture(&piece.piece, args.size);
            (picture, None, Shown::Photo(photo))
        }
        (None, Design::Pattern(pattern)) => {
            let choices = Choices {
                stars: main.to_vec(),
                ..choices(args)
            };
            let drawn = pattern.picture(birds, args.size, &choices, &|_| is_wanted())?;
            if has_objects && !drawn.layers.is_empty() {
                let (layers, credits) = (&drawn.layers, credits(&[]));
                let sheet = Sheet {
                    credits: &credits,
                    ..sheet
                };
                svg = Some(svg::pattern(
                    args.size,
                    birds,
                    layers,
                    &drawn.finish,
                    &sheet,
                ));
            }
            let picture = match backdrop {
                Some(backdrop) => backdrop.under(&drawn.picture),
                None => drawn.picture,
            };
            let drawn = Drawn {
                picture: RgbaImage::default(),
                ..drawn
            };
            (picture, None, Shown::Pattern(drawn))
        }
        (None, Design::Layout(layout)) => {
            let [width, height] = args.size;
            let title = title.unwrap_or_default();
            let size = [width, height - title.room(args.size) as u32];
            let style = style(args, layout, main.first().copied());
            let arrangement = arrange(birds, size, &style, &|_| is_wanted())?;
            let mut arrangement = arrangement.titled(&title, args.size);
            let finish = finish(birds, &arrangement, backdrop, args);
            let mut birds = birds.to_vec();
            let cutout = |decoration: Decoration| {
                let picture = image::load_from_memory(decoration.file());
                let picture = picture.expect("the file is part of beaker");
                decoration.cutout(picture.into_rgba8())
            };
            arrangement.plant(&mut birds, |plant| Some(cutout(plant)));
            let scenery = match args.background {
                Background::Scenery(scenery) => Some(scenery),
                _ => None,
            };
            let (decorations, are_some) = match &args.decorations {
                None => (Vec::new(), false),
                Some(Decorations::These(these)) => (these.clone(), false),
                Some(Decorations::Auto) => {
                    let places = &arrangement.places;
                    let is_shown = |k: usize| places.iter().any(|place| place.bird == k);
                    let shown = birds.iter().enumerate().filter(|(k, _)| is_shown(*k));
                    let shown = Vec::from_iter(shown.map(|(_, bird)| bird));
                    (decor::some(&shown, scenery, &[], args.seed), true)
                }
            };
            let cutouts = decorations.into_iter();
            let cutouts = cutouts.map(|decoration| (decoration, cutout(decoration)));
            let end_of_sky = scenery.map(|scenery| scenery.end_of_sky(arrangement.size));
            let around =
                decor::decorate(cutouts, are_some, &mut birds, &mut arrangement, end_of_sky);
            let boughs = arrangement.setting.boughs.iter();
            let mut decorations = Vec::from_iter(boughs.map(|planted| planted.decoration));
            decorations.extend(around);
            if args.print.is_some() {
                let times = args.size[0] as f32 / arrangement.size[0] as f32;
                arrangement = arrangement.scaled(times);
                arrangement.size = args.size;
            }
            let scene = args.print.map(|_| Scene::of(&arrangement, &birds));
            if has_objects {
                let credits = credits(&decorations);
                let sheet = Sheet {
                    credits: &credits,
                    ..sheet
                };
                svg = Some(arrangement.svg(&birds, &finish, &sheet));
            }
            let is_drawn = scene.is_none() && (svg.is_none() || args.page.credits.is_some());
            let picture = match (is_drawn, backdrop) {
                (false, _) => RgbaImage::new(1, 1),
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
    let as_one = |picture: &DynamicImage| {
        let credits = credits(shown.decorations());
        let sheet = Sheet {
            credits: &credits,
            ..sheet
        };
        let is_svg = args.output.is_svg();
        is_svg.then(|| svg::one_picture(picture, &sheet))
    };
    let Some(technique) = args.print else {
        let size = match &shown {
            Shown::Layout(arrangement, _) => arrangement.size,
            _ => args.size,
        };
        let picture = DynamicImage::from(picture);
        let pixels = match args.background {
            Background::Transparent => picture,
            _ => picture.into_rgb8().into(),
        };
        let has_objects = svg.is_some();
        let picture = Picture {
            svg: svg.or_else(|| as_one(&pixels)),
            pixels,
            has_objects,
            size,
        };
        return Ok((picture, shown));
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
    let lines = args.output.is_svg().then(|| printed.svg()).flatten();
    let size = printed.picture.dimensions().into();
    let pixels = printed.picture.into();
    let picture = Picture {
        has_objects: lines.is_some(),
        svg: lines.or_else(|| as_one(&pixels)),
        pixels,
        size,
    };
    Ok((picture, shown))
}

pub fn style(args: &Collage, layout: Layout, main: Option<usize>) -> Style {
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
        dials: dials(args),
        seed: args.seed,
        ..usual
    }
}

fn dials(args: &Collage) -> Dials {
    args.adjust.iter().copied().collect()
}

fn choices(args: &Collage) -> Choices {
    Choices {
        ground: match args.background {
            Background::Plain(color) => Ground::Plain(color),
            Background::Transparent
            | Background::Picture
            | Background::Fade(_)
            | Background::Scenery(_)
            | Background::File(_) => Ground::Transparent,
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
        stars: Vec::new(),
        piece: args.piece,
        repeat: None,
        seed: args.seed,
        dials: dials(args),
    }
}

pub fn finish(
    birds: &[Bird],
    arrangement: &Arrangement,
    backdrop: Option<&Backdrop>,
    args: &Collage,
) -> Finish {
    let usual = match args.design() {
        Some(Design::Layout(layout)) => Finish::of(layout, backdrop.is_some()),
        _ => Finish::of(&Layout::Packed, backdrop.is_some()),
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
            Self::Scene(moment) => &moment.plants,
            _ => &[],
        }
    }

    /// The positions of the birds, each once.
    fn birds(&self, photos: &[Told]) -> Vec<usize> {
        let shown = match self {
            // In some layouts, birds have several places.
            Self::Layout(arrangement, _) => {
                arrangement.places.iter().map(|place| place.bird).collect()
            }
            Self::Pattern(drawn) => BTreeSet::from_iter(drawn.birds.iter().copied()),
            Self::Scene(moment) => moment.places.iter().map(|place| place.bird).collect(),
            Self::Photo(photo) => BTreeSet::from_iter(photos[*photo].birds.clone()),
        };
        Vec::from_iter(shown)
    }

    fn count(&self, birds: &[Bird]) -> usize {
        match self {
            Self::Photo(_) => 1,
            _ => {
                let shown = self.birds(&[]).into_iter();
                shown.map(|bird| 1 + birds[bird].about.others).sum()
            }
        }
    }

    /// Where the birds of a photo are, and why others are left out. `None` if the photo has no birds.
    fn of_photo(
        &self,
        photo: &Told,
        birds: &[Bird],
        number: usize,
    ) -> Option<(Vec<PlaceInCollage>, Vec<Reason>)> {
        let Told {
            record,
            birds: mine,
            unclear,
        } = photo;
        let (mut places, mut left_out) = (Vec::new(), Vec::new());
        match self {
            Self::Layout(arrangement, _) => {
                (places, left_out) = in_collage(birds, arrangement, mine.clone(), *unclear);
                if places.is_empty() && left_out.is_empty() {
                    return None;
                }
            }
            Self::Pattern(_) | Self::Scene(_) if mine.is_empty() && *unclear == 0 => return None,
            Self::Scene(moment) => {
                let flaws = BTreeMap::from_iter(moment.flaws.iter().cloned());
                let its = moment.places.iter();
                let its = its.filter(|place| mine.contains(&place.bird));
                places.extend(its.map(|place| PlaceInCollage {
                    bounds: pixels(place, &birds[place.bird], moment.size),
                    // Birds on the water are never quite level.
                    turned_degrees: (10.0 * place.turn).round() / 10.0,
                    mirrored: place.is_mirrored,
                    flaw: flaws.get(&place.bird).cloned(),
                    reasons: moment.reasons.get(&place.bird).cloned().unwrap_or_default(),
                }));
                places.sort_by_key(|place| (place.bounds.x, place.bounds.y));
                let others = moment.left_out.iter();
                let others = others.filter(|(bird, _)| mine.contains(bird));
                left_out.extend(others.map(|(_, why)| why.clone()));
                left_out.extend(repeat_n(hidden(LEFT_OUT), *unclear));
            }
            Self::Pattern(shown) => {
                let others = mine.clone().filter(|bird| !shown.birds.contains(bird));
                left_out.extend(others.flat_map(|bird| shown.reasons[bird].clone()));
                left_out.extend(repeat_n(hidden(LEFT_OUT), *unclear));
            }
            Self::Photo(its) if *its == number => {}
            Self::Photo(_) if record.birds().is_empty() => return None,
            Self::Photo(_) => {
                let known = "Another photo suits the pattern better";
                let reason = Reason::new(known, Source::Photo, LEFT_OUT);
                left_out.push(reason.because("this pattern only repeats a piece of one photo"));
            }
        }
        Some((places, left_out))
    }
}

/// Where these birds of a photo are, and why others are left out.
pub fn in_collage(
    birds: &[Bird],
    arrangement: &Arrangement,
    photo: Range<usize>,
    unclear: usize,
) -> (Vec<PlaceInCollage>, Vec<Reason>) {
    let flaw_of = |bird: usize| {
        let mut flawed = arrangement.flawed.iter();
        flawed.find_map(|(k, flaw)| (*k == bird).then(|| flaw.known().to_string()))
    };
    let reasons = |bird: usize| arrangement.reasons[bird].clone();
    let place = |place: &Place| PlaceInCollage {
        bounds: pixels(place, &birds[place.bird], arrangement.size),
        turned_degrees: place.turn,
        mirrored: place.is_mirrored,
        flaw: flaw_of(place.bird),
        reasons: reasons(place.bird),
    };
    let shown = arrangement.places.iter();
    let mut shown = Vec::from_iter(shown.filter(|place| photo.contains(&place.bird)));
    shown.sort_by_key(|place| place.bird);
    let left_out = arrangement.left_out.iter().map(|(bird, _)| bird);
    let left_out = left_out.chain(&arrangement.spare);
    let left_out = left_out.filter(|bird| photo.contains(bird));
    let left_out = left_out.flat_map(|bird| reasons(*bird));
    let left_out = left_out.chain(repeat_n(hidden(LEFT_OUT), unclear));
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
pub fn line(
    InCollage {
        places, left_out, ..
    }: &InCollage,
) -> String {
    let shown = places.iter().map(|place| {
        let PixelRect { width, height, .. } = place.bounds;
        let flaw = place.flaw.iter();
        let flaw = flaw.map(|flaw| format!(", although {}", flaw.to_lowercase()));
        format!("{width} x {height} pixels{}", String::from_iter(flaw))
    });
    let left = left_out.iter();
    let left = left.map(|why| format!("left out: {}", why.known.to_lowercase()));
    let parts = Vec::from_iter(shown.chain(left));
    if parts.is_empty() {
        "in the pattern".to_string()
    } else {
        parts.join("; ")
    }
}
