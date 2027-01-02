//! `beaker animate`

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::iter::{once, repeat_n};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use beaker::animation::clip::Made;
use beaker::animation::draw::Puppet;
use beaker::animation::live::{About, Live, Staged};
use beaker::animation::scene::air::Air;
use beaker::animation::scene::explain::label;
use beaker::animation::scene::paint::skin;
use beaker::animation::scene::{self, Actor, Brief, Choice, Does, Reel, Stage};
use beaker::animation::{
    Act, Boughs, Clip, Lively, Moves, Part, Reason, Rig, Scene, Skin, Source, Way, Wish,
};
use beaker::collage::geometry::{median, Point};
use beaker::collage::{
    arrange, backdrop, bough, credit, save_memory, Bird, Credit, Decoration, Design, Layout, Place,
    Shape,
};
use beaker::count;
use beaker::detector::whole;
use beaker::mark::may_replace;
use beaker::models::{self, Role};
use beaker::outputs::{marked_gif, marked_script, save_bytes};
use beaker::photo::{self, name_of, Photo};
use beaker::record::{InAnimation, InCollage, Moving, Record};
use beaker::series::{rank, Rules, Shot};
use beaker::surfaces::Finder;
use beaker::watch::{Event, Watch};
use image::{Rgba, RgbaImage};
use rayon::prelude::*;
use serde_json::{json, Value};

use super::cast::{Cast, Scissors, Told, HIDDEN};
use super::page::{Aside, Finished};
use super::plan::{self, Flying, Named};
use super::{check_usage, collage, find, pipe, real, standard_input, Job};
use crate::cli::{Animate, Background, Collage, Decorations, General, Said, Target, Titling, WAYS};
use crate::progress;

/// Frames per second. With fewer, the wings of small birds flicker.
const FRAMES: f32 = 25.0;
/// The length of an animation for a website, in seconds. A longer one is hardly larger there, so it has time for long pauses.
const LONG: f32 = 120.0;
/// Each frame of a GIF is a picture, so a longer one would be huge.
const LONGEST_GIF: f32 = 60.0;
/// The width of the bones in a collage, in pixels.
const BONES: f32 = 1.6;

pub fn run(args: &Animate, general: &General) -> Result<ExitCode> {
    let (mut args, brief) = plan::read(args)?;
    if args.output.live().is_some() && brief.seconds.is_none() && !args.typed.contains("seconds") {
        args.seconds = LONG;
    }
    let (args, brief) = (&args, &brief);
    check(args)?;
    let own = own_photo(args)?;
    let mut found = find(&args.photos, None, standard_input())?;
    plan::choose(&mut found, args, brief);
    for (name, photos) in [
        ("--often", photos_of(&args.often)),
        ("--much", photos_of(&args.much)),
        ("--way", photos_of(&args.way)),
        ("--side", photos_of(&args.side)),
    ] {
        for photo in photos {
            let photo = real(photo);
            let is_there = found.photos.iter().any(|one| real(&one.path) == photo);
            let why = format!("the photo of {name} is not one of the PHOTOS");
            check_usage(is_there, &why)?;
        }
    }
    let output = Some(&args.output);
    let mut job = Job::of_found(found, &args.photos, general, output, |record| {
        record.animation = None;
        record.made_by.remove("animate");
        // Also without a bird, as a ready cutout has none that the detector sees.
        true
    })?;
    job.saves = true;
    let mut scissors = Scissors::new(&job, &args.search, general, true, !args.no_names)?;
    scissors.find_joints(general)?;
    // A bird is never larger than the canvas.
    let most = args.size.into_iter().max();
    let set = own.map(|own| own.with_birds(&scissors, most, general));
    let set = set.transpose()?;
    let is_quiet = args.photos.json || general.verbosity.is_silent();
    if let (Some(set), None, false) = (&set, &args.stage, is_quiet) {
        job.print(&has_found(&set.stage, &name_of(&set.photo.path)))?;
    }

    let mut cast = Cast::default();
    let told = job.each(
        |_, photo, record| {
            let cut = scissors.cut(photo, record, most)?;
            let tidy = |mut bird: Bird| {
                if args.no_names {
                    // The input may have names from `beaker identify`.
                    bird.about.names = None;
                }
                match &args.layout {
                    // It keeps the places that it has in the collage.
                    Some(_) => bird,
                    None => bird.without_loose_pieces(),
                }
            };
            Ok(Vec::from_iter(cut.into_iter().map(|bird| bird.map(tidy))))
        },
        |_, record, cut| {
            cast.add(record, cut);
            save_memory(&mut cast.birds, args.size, true);
            Ok(())
        },
    );
    if told.is_err() || cast.photos.is_empty() {
        return job.finish(told, None);
    }
    if args.layout == Some(Layout::Branch) {
        // As in the collage: a piece of its perch beside a bird would hang in the air.
        let birds = std::mem::take(&mut cast.birds).into_iter();
        cast.birds = birds.map(Bird::without_loose_pieces).collect();
    }
    let (cast, named, flying) = plan::cast(cast, brief)?;

    let watch = progress::watch();
    watch.tell(Event::Arranging);
    let film = if cast.birds.is_empty() {
        Err(anyhow!("no birds, so there is no animation"))
    } else if let Some(layout) = &args.layout {
        in_places(&cast, layout, args, &watch)
    } else {
        in_scene(&cast, brief, &named, &flying, set, args, &watch)
    };
    // An interruption is an error at once, and other errors are reported after the photos.
    watch.check()?;
    let (saved, of_photos) = match film {
        Ok(film) => {
            let saved = film.gif.and_then(|gif| {
                let saved = save(&args.output, gif)?;
                let pages = credit(&cast, film.still, args)?;
                Ok((saved, pages, film.birds))
            });
            (saved, film.of_photos)
        }
        Err(error) => (Err(error), Vec::new()),
    };
    let mut of_photos = of_photos.into_iter();
    let mut told = Ok(());
    for photo in cast.photos {
        let found = match photo.birds.len() + photo.unclear {
            0 => "no birds".into(),
            birds => count(birds, "bird"),
        };
        let mut record = photo.record;
        record.animation = of_photos.next().flatten();
        // Without names, no bird has been identified.
        let nameless = if args.no_names {
            "bird"
        } else {
            "unidentified bird"
        };
        let line = |its| line(its, nameless);
        let line = record.animation.as_ref().map_or(found, line);
        if let (Some(its), Ok(((name, _), pages, _))) = (&mut record.animation, &saved) {
            its.file.clone_from(name);
            its.credits_files.clone_from(pages);
            if let Some(cutter) = &scissors.cutter {
                record.set_made_by("animate", &cutter.model.run, options(args));
            }
        }
        told = told.and_then(|()| job.tell(&record, &line));
    }
    let ((name, bytes), pages, birds) = saved?;
    if !is_quiet {
        let megabytes = bytes as f64 / 1e6;
        let (birds, seconds) = (count(birds, "bird"), args.seconds);
        let files = [format!("{name} ({megabytes:.1} MB)")];
        let files = Vec::from_iter(files.into_iter().chain(pages)).join(", ");
        let end = format!("{birds} for {seconds} seconds, saved {files}\n");
        told = told.and_then(|()| job.print(&end));
    }
    job.finish(told, None)
}

/// Reports options that contradict each other.
fn check(args: &Animate) -> Result<()> {
    let is_text = matches!(args.layout, Some(Layout::Shape(Shape::Text(_))));
    check_usage(args.text.is_none() || is_text, "--text needs --layout text")?;
    collage::check_text("--text", args.text.as_deref())?;
    collage::check_page(&args.page)?;
    let has_wind = matches!(args.layout, None | Some(Layout::Branch));
    check_usage(
        args.wind.is_none() || has_wind,
        "--wind needs a scene or --layout branch, where it moves the plants",
    )?;
    let scenes = Vec::from_iter(Stage::sceneries().map(|scenery| scenery.name())).join(", ");
    let only_for_collages = format!(
        "this --background is only for collages: use a --layout with it, or one of {scenes}"
    );
    let (is_right, why) = match &args.background {
        Background::Auto | Background::Picture | Background::File(_) => (true, ""),
        Background::Transparent => (false, "an animation cannot be transparent"),
        Background::Plain(_) | Background::Fade(_) => (
            args.layout.is_some(),
            "a scene needs a picture with sky, water or ground: use a --layout with a --background of one or two colors",
        ),
        Background::Scenery(_) if args.stage.is_some() => (
            false,
            "--stage describes a photo of your own, so the --background cannot be one of beaker's pictures",
        ),
        Background::Scenery(scenery) => (
            args.layout.is_some() || Stage::sceneries().any(|one| one == *scenery),
            only_for_collages.as_str(),
        ),
    };
    check_usage(is_right, why)?;
    let is_live = args.output.live().is_some();
    check_usage(
        is_live || args.seconds <= LONGEST_GIF,
        "a GIF can have at most 60 seconds: end --output in .js or .html for a longer animation",
    )?;
    check_usage(!(is_live && args.explain), "--explain only works for a GIF")
}

/// The photos that are mentioned in one of the options.
fn photos_of<T>(option: &[Said<T>]) -> Vec<&Path> {
    option
        .iter()
        .filter_map(|one| one.photo.as_deref())
        .collect()
}

/// What one of the options says about all birds, or about those in one photo.
fn said<T: Copy>(option: &[Said<T>], photo: Option<&Path>) -> Option<T> {
    let photo = photo.map(real);
    let mut all = option.iter().rev();
    let said = all.find(|one| one.photo.as_deref().map(real) == photo);
    said.map(|one| one.what)
}

fn lively(args: &Animate) -> Lively {
    let usual = Lively::default();
    Lively {
        often: said(&args.often, None).unwrap_or(usual.often),
        much: said(&args.much, None).unwrap_or(usual.much),
        speed: args.speed.unwrap_or(usual.speed),
    }
}

/// What somebody wants of single birds.
fn wishes(cast: &Cast, named: &Named, args: &Animate) -> BTreeMap<usize, Wish> {
    let mut wishes = BTreeMap::new();
    for photo in &cast.photos {
        let path = Some(Path::new(&photo.record.photo));
        let [often, much] = [&args.often, &args.much].map(|option| said(option, path));
        let (way, side) = (said(&args.way, path), said(&args.side, path));
        for bird in photo.birds.clone() {
            let who = named.get(&bird).map(|(_, who)| *who);
            let often = often.or(who.and_then(|who| who.often));
            let much = much.or(who.and_then(|who| who.much));
            let way = way.or(who.and_then(|who| who.way));
            let side = side.or(who.and_then(|who| who.side));
            if often.or(much).is_some() || way.is_some() || side.is_some() {
                let usual = Wish::default();
                let wish = Wish {
                    often: often.unwrap_or(usual.often),
                    much: much.unwrap_or(usual.much),
                    way,
                    side,
                };
                wishes.insert(bird, wish);
            }
        }
    }
    wishes
}

/// A plan is followed, or it has to change. With `--permissive`, this only prints what isn't followed.
fn follows(unmet: &[String], args: &Animate) -> Result<()> {
    if !(unmet.is_empty() || args.photos.permissive) {
        bail!(unmet.join("; "));
    }
    unmet.iter().for_each(|text| log::warn!("{text}"));
    Ok(())
}

/// What the scene doesn't follow, and what else is possible.
fn unmet(
    cast: &Cast,
    named: &Named,
    scene: &Scene,
    wishes: &BTreeMap<usize, Wish>,
) -> BTreeSet<String> {
    let name = |way: &Way| {
        let known = WAYS.iter().find(|(one, _)| one == way);
        known.map_or("", |(_, name)| *name)
    };
    let mut unmet = BTreeSet::new();
    let leaves = scene.actors.iter().filter(|one| one.in_flight().is_some());
    let leaves = Vec::from_iter(leaves.map(|one| one.bird));
    let missing = Vec::from_iter(scene.left_out.iter().map(|(bird, _)| *bird));
    for (bird, (who, _)) in named.iter().filter(|(_, (_, who))| who.flying.is_some()) {
        if !leaves.contains(bird) && !missing.contains(bird) {
            let why = "it has to sit, stand or swim in the first photo and fly in the second one";
            unmet.insert(format!("{who} can't leave: {why}"));
        }
    }
    for actor in &scene.actors {
        for does in &actor.cannot {
            let (who, _) = named[&actor.bird];
            let why = match does {
                Does::Look | Does::Preen => "its head can't move like that in this photo",
                Does::Peck => "only a bird that stands on the ground and is seen from the side can",
                Does::Hop => "it has to sit",
                _ => "its tail can't move in this photo",
            };
            unmet.insert(format!("{who} can't {}: {why}", does.name()));
        }
    }
    for (bird, why) in &scene.left_out {
        if let Some((who, _)) = named.get(bird) {
            let why = why.known.to_lowercase();
            unmet.insert(format!("{who} has no place in the scene: {why}"));
        }
    }
    for photo in &cast.photos {
        let birds = scene.actors.iter();
        for actor in birds.filter(|actor| photo.birds.contains(&actor.bird)) {
            // Somebody who has chosen a place for a bird that stands or sits wants it to stay there.
            let is_placed = (named.get(&actor.bird)).is_some_and(|(_, who)| who.at.is_some());
            let wish = wishes.get(&actor.bird);
            let Some(wish) = wish.filter(|_| !is_placed || actor.role == scene::Role::Fly) else {
                continue;
            };
            let who = match named.get(&actor.bird) {
                Some((who, _)) => who.to_string(),
                None => name_of(Path::new(&photo.record.photo)),
            };
            let does = name(&actor.way);
            if let Some(way) = wish.way.filter(|way| *way != actor.way) {
                let why = match actor.ways.contains(&way) {
                    true => "there is no time for that, so try more seconds".into(),
                    false => {
                        let ways = Vec::from_iter(actor.ways.iter().map(name)).join(" or ");
                        format!("in this scene, the bird can only {ways}")
                    }
                };
                unmet.insert(format!("{who} can't {}: {why}", name(&way)));
            }
            if wish.side.is_some() && !actor.way.has_side() {
                unmet.insert(format!(
                    "{who} is on no side: birds that {does} need the whole width of the scene"
                ));
            }
        }
    }
    unmet
}

/// The options that change what the birds do, for the output. They are null if they are not used.
fn options(args: &Animate) -> Value {
    // As they were typed: 1.3 instead of 1.2999999523162842
    let typed = |it: Option<f32>| it.and_then(|it| it.to_string().parse::<f64>().ok());
    let [often, much] = [&args.often, &args.much].map(|option| typed(said(option, None)));
    let [speed, wind, light] = [args.speed, args.wind, args.light].map(typed);
    json!({"often": often, "much": much, "speed": speed, "wind": wind, "light": light})
}

/// Saves a GIF, and returns its name and size.
fn save(output: &Target, gif: Vec<u8>) -> Result<(String, usize)> {
    let gif = match output.live() {
        Some(_) => marked_script(gif),
        None => marked_gif(gif),
    };
    let name = if let Target::File(path) = output {
        save_bytes(path, &gif, may_replace)?;
        name_of(path)
    } else {
        pipe(&gif)?
    };
    Ok((name, gif.len()))
}

/// What a person reads about a photo. A bird without a name is called `nameless`.
fn line(its: &InAnimation, nameless: &str) -> String {
    let shown = its.birds.iter().map(|bird| {
        let name = format!("{}:", bird.name.as_deref().unwrap_or(nameless));
        let name = [name].into_iter();
        let does = bird.verb.iter().map(|verb| {
            let why = bird.reasons.first().map(|why| {
                // Nothing is certain.
                let sure = |sure: f32| format!(", {:.0}% sure", (100.0 * sure).min(99.0));
                let sure = why.sure.map(sure).unwrap_or_default();
                format!(" ({}{sure})", why.known.to_lowercase())
            });
            let flaw = bird
                .flaw
                .iter()
                .map(|flaw| format!(", but {}", flaw.to_lowercase()));
            let flaw = String::from_iter(flaw);
            format!("{verb}{}{flaw}", why.unwrap_or_default())
        });
        let place = bird.place.iter().map(|place| {
            collage::line(&InCollage {
                file: String::new(),
                background: None,
                main: Vec::new(),
                places: vec![place.clone()],
                decorations: Vec::new(),
                credits: Vec::new(),
                credits_files: Vec::new(),
                left_out: Vec::new(),
            })
        });
        Vec::from_iter(name.chain(does).chain(place)).join(" ")
    });
    let left = its.left_out.iter();
    let left = left.map(|why| format!("left out: {}", why.known.to_lowercase()));
    Vec::from_iter(shown.chain(left)).join("; ")
}

/// Reads the file of `--stage`. The photo in it is a path relative to the directory of the file.
fn described(file: &Path) -> Result<(Option<PathBuf>, Stage)> {
    let name = file.display();
    let text = std::fs::read_to_string(file).with_context(|| format!("cannot read {name}"))?;
    let read = || {
        let mut fields: serde_json::Map<String, Value> = serde_json::from_str(&text)?;
        let photo: Option<PathBuf> = match fields.remove("photo") {
            Some(photo) => serde_json::from_value(photo)?,
            None => None,
        };
        Ok((photo, serde_json::from_value(fields.into())?))
    };
    let read: serde_json::Result<(Option<PathBuf>, Stage)> = read();
    let (photo, stage) = read.with_context(|| format!("cannot use {name}"))?;
    if let Some(mistake) = stage.mistake() {
        return Err(anyhow!("cannot use {name}: {mistake}"));
    }
    let folder = file.parent().unwrap_or(Path::new(""));
    Ok((photo.map(|photo| folder.join(photo)), stage))
}

/// Somebody's own photo as the picture of a scene, and its description if there is one.
struct Own {
    photo: Photo,
    stage: Option<Stage>,
}

fn own_photo(args: &Animate) -> Result<Option<Own>> {
    let described = args.stage.as_deref().map(described).transpose()?;
    let (photo, stage) = match described {
        Some((photo, stage)) => (photo, Some(stage)),
        None => (None, None),
    };
    let path = match (&args.background, photo) {
        (Background::File(path), _) if args.layout.is_none() => path.clone(),
        (_, Some(photo)) => photo,
        _ if stage.is_none() => return Ok(None),
        _ => {
            let why =
                "say which photo --stage describes: with --background, or as \"photo\" in the file";
            return Err(anyhow!(why));
        }
    };
    let photo = photo::read(&path)?;
    Ok(Some(Own { photo, stage }))
}

/// Somebody's own photo, and the cutouts of the birds in it.
struct Set {
    stage: Stage,
    photo: Photo,
    own: Vec<Option<RgbaImage>>,
}

impl Own {
    /// Other birds can go behind those that are in the photo.
    fn with_birds(self, scissors: &Scissors, most: Option<u32>, general: &General) -> Result<Set> {
        let Self { photo, stage } = self;
        let mut record = Record::default();
        let birds = scissors.cut(&photo, &mut record, most)?;
        let birds = Vec::from_iter(birds.into_iter().flatten());
        let mut stage = match stage {
            Some(stage) => stage,
            None => stage_of(&photo, &record, general)?,
        };
        let (width, height) = photo.pixels.dimensions();
        stage.ratio = width as f32 / height as f32;
        let (stage, own) = stage.with_own(&birds);
        Ok(Set { stage, photo, own })
    }
}

/// Finds the sky, the water and the ground in a photo with these birds.
fn stage_of(photo: &Photo, record: &Record, general: &General) -> Result<Stage> {
    let [detector, head] = [Role::Detect, Role::Surfaces].map(models::Choice::from_env);
    let finder = Finder::open(&detector, &head, general.threads, &progress::watch())?;
    let (width, height) = photo.pixels.dimensions();
    let [width, height] = [width, height].map(|side| side as f32);
    let birds = record.birds().iter().map(|bird| &bird.body.bbox);
    let birds = birds.map(|bird| {
        let [left, right] = [bird.x1, bird.x2].map(|x| x / width);
        [left, bird.y1 / height, right, bird.y2 / height]
    });
    let chances = finder.find(photo)?;
    Ok(Stage::of_photo(&chances, width / height, birds.collect()))
}

/// Where beaker has found water and ground in a photo, for people who can correct it.
fn has_found(stage: &Stage, name: &str) -> String {
    let band = |what: &str, band: Option<[f32; 2]>| {
        let [far, near] = band?.map(|edge| (100.0 * edge).round());
        Some(format!("{what} from {far}% to {near}% of its height"))
    };
    let bands = [band("water", stage.water), band("ground", stage.ground)];
    let what = match bands {
        [Some(water), Some(ground)] => format!("{water}, and {ground}"),
        [Some(water), None] => format!("{water}, but no ground"),
        [None, Some(ground)] => format!("{ground}, but no water"),
        [None, None] => "neither water nor ground".into(),
    };
    format!("In {name}, beaker found {what}. If this is wrong, describe it with --stage\n")
}

/// Saves the page with the credits if somebody wants it, and returns the names of its files.
fn credit(cast: &Cast, still: Option<Still>, args: &Animate) -> Result<Vec<String>> {
    let (Some(to), Some(still)) = (&args.page.credits, still) else {
        return Ok(Vec::new());
    };
    let like = Collage {
        background: still.background,
        ..like_collage(args)
    };
    let backdrop = collage::picture_of(&like.background)?;
    let asides = Vec::from_iter(cast.birds.iter().map(|_| Aside::default()));
    let finished = Finished {
        picture: still.picture,
        birds: &cast.birds,
        asides: &asides,
        photos: &cast.photos,
        shown: still.birds.into_iter().collect(),
        large: None,
        design: like.layout.clone(),
        backdrop: backdrop.as_ref(),
        decorations: &still.plants,
        boughs: still.plants.len(),
        moves: true,
    };
    finished.save(&like, to)
}

/// What the page with the credits shows of an animation.
struct Still {
    picture: RgbaImage,
    /// All birds of the animation.
    birds: BTreeSet<usize>,
    /// As in the options.
    background: Background,
    /// On which birds sit.
    plants: Vec<Decoration>,
}

/// A finished animation.
struct Film {
    /// An error if no bird has a place in it.
    gif: Result<Vec<u8>>,
    /// If somebody wants a page with the credits.
    still: Option<Still>,
    /// What the birds of each photo do. `None` if it has no birds.
    of_photos: Vec<Option<InAnimation>>,
    /// How many birds there are.
    birds: usize,
}

/// Draws all frames.
fn drawn(mut step: impl FnMut() -> Result<Made>, frames: usize, watch: &Watch) -> Result<Vec<u8>> {
    loop {
        watch.check()?;
        match step()? {
            Made::Share(share) => watch.tell(Event::Drawing {
                done: (share * frames as f32) as usize,
                all: frames,
            }),
            Made::All(gif) => return Ok(gif),
        }
    }
}

/// What is known about the birds of each photo.
fn of_photos(cast: &Cast, of_photo: impl Fn(&Told) -> InAnimation) -> Vec<Option<InAnimation>> {
    let its = |photo: &Told| {
        let has_birds = !photo.birds.is_empty() || photo.unclear > 0;
        has_birds.then(|| of_photo(photo))
    };
    cast.photos.iter().map(its).collect()
}

fn left_out(why: impl Into<String>) -> Reason {
    Reason::new(why, Source::Photo, "Not in the animation")
}

/// The number of the series of each photo.
fn series_of(photos: &[Told]) -> Vec<usize> {
    let shots = photos.iter().map(|Told { record, .. }| {
        let (taken, focal) = (record.taken, record.focal_mm);
        Shot::new(Path::new(&record.photo), taken, focal, record.birds())
    });
    let shots = Vec::from_iter(shots);
    let mut series = vec![0; photos.len()];
    for (photo, place) in rank(&Vec::from_iter(&shots), &Rules::default()).concat() {
        series[photo] = place.series;
    }
    series
}

/// The birds move through a scene.
fn in_scene(
    cast: &Cast,
    brief: &Brief,
    named: &Named,
    flying: &Flying,
    set: Option<Set>,
    args: &Animate,
    watch: &Watch,
) -> Result<Film> {
    let birds = &cast.birds;
    let skins: Arc<[Skin]> = Vec::from_par_iter(birds.par_iter().map(skin)).into();
    let stage = match (&set, &args.background) {
        (Some(set), _) => Some(set.stage.clone()),
        (None, Background::Scenery(scenery)) => Some(Stage::of(*scenery)),
        _ => None,
    };
    let series = series_of(&cast.photos);
    let mut first = HashMap::new();
    let shots = cast.photos.iter().zip(&series).enumerate();
    let shots = shots.flat_map(|(number, (told, &series))| {
        // Crops of one photo show different birds of it.
        let photo = *first.entry(whole(&told.record.photo)).or_insert(number);
        repeat_n(scene::Shot { photo, series }, told.birds.len())
    });
    let shots = Vec::from_iter(shots);
    let own = set.as_ref().and_then(|set| {
        let background = set.photo.path.canonicalize().ok()?;
        let is_it = |photo: &Told| {
            let path = Path::new(&photo.record.photo).canonicalize();
            path.is_ok_and(|path| path == background)
        };
        Some(series[cast.photos.iter().position(is_it)?])
    });
    // Other photos of the same series show the same birds.
    let there = (0..birds.len()).filter(|&bird| Some(shots[bird].series) == own);
    let there = there.collect();
    let wishes = wishes(cast, named, args);
    let plants = match &args.decorations {
        None => Vec::new(),
        Some(Decorations::These(these)) => these.clone(),
        Some(Decorations::Auto) if stage.as_ref().is_some_and(|stage| !stage.suits_plants()) => {
            log::warn!(
                "no plants, because the background is a photo; --decorations NAMES puts them there"
            );
            Vec::new()
        }
        Some(Decorations::Auto) => vec![bough::suiting(&Vec::from_iter(birds), args.seed)],
    };
    let [width, height] = args.size.map(|side| side as f32);
    let plants = bough::stand(&plants, Point::new(width, height), args.seed);
    let (places, mut wrong) = plan::places(brief, named, birds.len(), stage.as_ref());
    let (journeys, deeds, why) = plan::acts(named, flying, args.seconds);
    wrong.extend(why);
    follows(&wrong, args)?;
    let choice = Choice {
        keys: cast.keys(named),
        places,
        journeys,
        deeds,
        part: brief.part.map(plan::part).transpose()?,
        stage,
        size: args.size,
        seconds: args.seconds,
        seed: args.seed,
        lively: lively(args),
        wind: args.wind.unwrap_or(1.0),
        // If somebody says how a bird moves, it should be there.
        wanted: named.keys().chain(wishes.keys()).copied().collect(),
        wishes,
        plot: args.plot,
        light: args.light.unwrap_or(1.0),
        most: args.birds.into(),
        squeeze: args.typed.contains("birds"),
        there,
        plants,
        shots,
    };
    let scene = Arc::new(Scene::new(birds, &skins, &choice));
    let remarks = plan::remarks(named, &choice.places, &scene);
    remarks.iter().for_each(|text| log::warn!("{text}"));
    let unmet = Vec::from_iter(unmet(cast, named, &scene, &choice.wishes));
    if named.is_empty() {
        unmet.iter().for_each(|text| log::warn!("{text}"));
    } else {
        follows(&unmet, args)?;
    }
    let background = match (&set, scene.stage.scenery) {
        (Some(set), _) => Background::File(set.photo.path.clone()),
        (None, Some(scenery)) => Background::Scenery(scenery),
        (None, None) => Background::Auto,
    };
    let mut still = None;
    let (picture, own, from, file) = match set {
        Some(Set { photo, own, .. }) => {
            let credit = Credit::of(credit::Role::Background, name_of(&photo.path));
            (photo.pixels, own, credit, None)
        }
        None => {
            let scenery = scene.stage.scenery.context("the picture is missing")?;
            let picture = image::load_from_memory(scenery.file())?.into_rgb8();
            let file = Some(scenery.file().to_vec());
            (picture, Vec::new(), scenery.credit(), file)
        }
    };
    let plants = scene.plants.iter();
    let plants = plants.map(|plant| plant.planted.decoration.credit());
    let from_where = credit::credits(once(from.clone()).chain(plants));
    let gif = if scene.actors.is_empty() {
        let why = scene.left_out.iter();
        let why = BTreeSet::from_iter(why.map(|(_, why)| why.known.to_lowercase()));
        let why = Vec::from_iter(why).join(", ");
        Err(anyhow!("no bird has a place in the scene: {why}"))
    } else {
        let map = scene.stage.scenery.map(|one| one.origin().wind);
        let map = map.map(image::load_from_memory).transpose()?;
        let air = map.and_then(|map| Air::new(&scene, &map.into_rgb8()));
        let plants = scene.plants.iter().map(|plant| plant.planted.decoration);
        let plants = cutouts(plants)?;
        let reel = |skins, picture, air| {
            let scene = Arc::clone(&scene);
            Reel::new(scene, birds, skins, picture, &own, air, FRAMES).with_plants(&plants)
        };
        if args.page.credits.is_some() {
            let birds_of = |actor: &Actor| {
                let flying = actor.in_flight().map(|(flying, _)| flying);
                [Some(actor.bird), flying].into_iter().flatten()
            };
            let plants = scene.plants.iter();
            still = Some(Still {
                picture: reel(Arc::clone(&skins), picture.clone(), air.clone()).still(birds),
                birds: scene.actors.iter().flat_map(birds_of).collect(),
                background,
                plants: plants.map(|plant| plant.planted.decoration).collect(),
            });
        }
        if let Some(kind) = args.output.live() {
            let names = scene.actors.iter().map(|actor| actor.name.as_deref());
            let about = About::birds(&Vec::from_iter(names), from_where.clone());
            let scene = Arc::clone(&scene);
            let staged = Staged::new(scene, birds, skins, picture, file, own, air)?;
            let mut live = Live::new(Box::new(staged.with_plants(&plants)?), about, kind);
            Ok(drawn(|| live.step(), 100, watch)?)
        } else {
            let mut reel = reel(skins, picture, air);
            if args.explain {
                reel = reel.explained();
            }
            let frames = reel.frames();
            Ok(drawn(|| reel.step(), frames, watch)?)
        }
    };

    let moving = |bird: usize| {
        let moving = |actor: &Actor, verb: &str, reasons: &[Reason]| Moving {
            name: actor.name.clone(),
            verb: Some(verb.to_lowercase()),
            way: None,
            ways: Vec::new(),
            flaw: actor.flaw.clone(),
            place: None,
            wish: choice.wishes.get(&actor.bird).copied(),
            seed: Some(choice.keys[bird]),
            reasons: reasons.to_vec(),
        };
        scene.actors.iter().find_map(|actor| {
            if actor.bird == bird {
                return Some(Moving {
                    way: Some(actor.way),
                    ways: actor.ways.clone(),
                    ..moving(actor, actor.verb, &actor.reasons)
                });
            }
            // Another photo shows it in the air.
            let (_, reasons) = actor.in_flight().filter(|(flying, _)| *flying == bird)?;
            Some(moving(actor, "Flies away", reasons))
        })
    };
    let of_photo = |photo: &Told| {
        let others = scene.left_out.iter();
        let others = others.filter(|(bird, _)| photo.birds.contains(bird));
        let others = others.map(|(_, why)| why.clone());
        let unclear = left_out(HIDDEN);
        InAnimation {
            file: String::new(),
            background: Some(from.name.to_string()),
            credits: from_where.clone(),
            credits_files: Vec::new(),
            stage: scene.stage.scenery.is_none().then(|| scene.stage.outline()),
            birds: photo.birds.clone().filter_map(moving).collect(),
            left_out: others.chain(repeat_n(unclear, photo.unclear)).collect(),
            reasons: scene.reasons.clone(),
        }
    };
    Ok(Film {
        gif,
        still,
        of_photos: of_photos(cast, of_photo),
        birds: scene.actors.len(),
    })
}

fn cutouts(plants: impl Iterator<Item = Decoration>) -> Result<Vec<Bird>> {
    let cutout = |plant: Decoration| {
        let picture = image::load_from_memory(plant.file())?;
        Ok(plant.cutout(picture.into_rgba8()))
    };
    plants.map(cutout).collect()
}

/// The birds of a collage move in their places.
fn in_places(cast: &Cast, layout: &Layout, args: &Animate, watch: &Watch) -> Result<Film> {
    let birds = &cast.birds;
    let mut like = like_collage(args);
    let is_branch = *layout == Layout::Branch;
    if like.background == Background::Picture || is_branch && like.background == Background::Auto {
        let choose = match is_branch {
            true => backdrop::behind_boughs,
            false => backdrop::best,
        };
        let scenery = choose(&Vec::from_iter(birds), args.seed);
        like.background = Background::Scenery(scenery);
    }
    let backdrop = collage::picture_of(&like.background)?;
    let style = collage::style(&like, layout.clone(), None);
    let arrangement = arrange(birds, args.size, &style, &|_| !watch.is_stopped())?;
    let finish = collage::finish(birds, &arrangement, backdrop.as_ref(), &like);
    let [width, height] = arrangement.size;
    let mut below = match &backdrop {
        Some(backdrop) => backdrop.canvas(arrangement.size),
        None => {
            let [r, g, b] = finish.ground.context("an animation needs a background")?;
            RgbaImage::from_pixel(width, height, Rgba([r, g, b, 255]))
        }
    };
    let mut above = RgbaImage::new(width, height);
    arrangement.setting.draw_below(&mut below, &finish);
    arrangement.setting.draw_above(&mut above, &finish);

    let places = &arrangement.places;
    let typical = median(places.iter().map(|place| place.size)).unwrap_or(1.0);
    let puppet = |place: &Place| {
        let bird = &birds[place.bird];
        let mut puppet = Puppet::new(bird, Rig::of(bird), *place, typical, &finish);
        puppet.bones = args.explain.then_some(BONES);
        puppet
    };
    let puppets: Vec<_> = places.par_iter().map(puppet).collect();
    let wishes = wishes(cast, &Named::new(), args);
    let keys = cast.keys(&Named::new());
    let parts = Vec::from_iter(puppets.iter().map(|puppet| Part {
        key: keys[puppet.place.bird],
        skin: &puppet.skin,
        place: puppet.place,
        wish: wishes.get(&puppet.place.bird).copied().unwrap_or_default(),
    }));
    let acts = Act::all(
        &parts,
        Moves::default(),
        lively(args),
        args.seconds,
        args.seed,
    );
    let mut reasons = vec![Vec::new(); birds.len()];
    for (puppet, act) in puppets.iter().zip(&acts) {
        // In some layouts, birds have several places.
        let its = &mut reasons[puppet.place.bird];
        *its = [puppet.skin.reasons(), act.reasons.clone()].concat();
        its.sort_by_key(|why| why.text.is_none());
    }
    if args.explain {
        let cast = puppets
            .iter()
            .map(|puppet| (puppet, &reasons[puppet.place.bird][..]));
        label(&mut above, birds, &Vec::from_iter(cast));
    }
    let mut clip = Clip::new(below, Some(above), args.seconds, FRAMES);
    let boughs = &arrangement.setting.boughs;
    let plants = Vec::from_iter(boughs.iter().map(|planted| planted.decoration));
    if !boughs.is_empty() {
        let strength = args.wind.unwrap_or(1.0);
        let in_wind = Boughs::new(boughs, width as f32, strength, args.seconds, args.seed);
        clip = clip.with_boughs(in_wind, boughs, &cutouts(plants.iter().copied())?);
    }
    let named = puppets.iter().map(|puppet| {
        let names = birds[puppet.place.bird].about.names.as_ref()?;
        Some(names.english.as_deref().unwrap_or(&names.scientific))
    });
    let named = Vec::from_iter(named);
    for (puppet, act) in puppets.into_iter().zip(acts) {
        clip.add(puppet, act);
    }
    let still = args.page.credits.is_some().then(|| Still {
        picture: clip.frame(0),
        birds: places.iter().map(|place| place.bird).collect(),
        background: like.background.clone(),
        plants: plants.clone(),
    });
    let frames = clip.frames();
    let gif = match args.output.live() {
        Some(kind) => {
            let about = About::birds(&named, collage::credits_of(&like, &plants));
            let mut live = Live::new(Box::new(clip), about, kind);
            drawn(|| live.step(), 100, watch)?
        }
        None => drawn(|| clip.step(), frames, watch)?,
    };

    let background = match &like.background {
        Background::Scenery(scenery) => Some(scenery.name().to_string()),
        Background::File(path) => Some(name_of(path)),
        _ => None,
    };
    let of_photo = |photo: &Told| {
        let (mut moving, mut others) = (Vec::new(), Vec::new());
        for bird in photo.birds.clone() {
            let (places, why) = collage::in_collage(birds, &arrangement, bird..bird + 1, 0);
            let names = birds[bird].about.names.as_ref();
            let name = names.map(|names| names.english.as_ref().unwrap_or(&names.scientific));
            moving.extend(places.into_iter().map(|place| Moving {
                name: name.cloned(),
                verb: None,
                way: None,
                ways: Vec::new(),
                flaw: None,
                place: Some(place),
                wish: wishes.get(&bird).copied(),
                seed: Some(keys[bird]),
                reasons: reasons[bird].clone(),
            }));
            others.extend(why);
        }
        others.extend(repeat_n(HIDDEN.to_string(), photo.unclear));
        InAnimation {
            file: String::new(),
            background: background.clone(),
            credits: collage::credits_of(&like, &plants),
            credits_files: Vec::new(),
            stage: None,
            birds: moving,
            left_out: others.into_iter().map(left_out).collect(),
            reasons: Vec::new(),
        }
    };
    Ok(Film {
        of_photos: of_photos(cast, of_photo),
        gif: Ok(gif),
        still,
        birds: reasons.iter().filter(|its| !its.is_empty()).count(),
    })
}

/// The options of `beaker collage` for the same picture.
fn like_collage(args: &Animate) -> Collage {
    Collage {
        output: args.output.clone(),
        size: args.size,
        layout: args.layout.clone().map(Design::Layout),
        adjust: Vec::new(),
        main: Vec::new(),
        text: args.text.clone(),
        title: Titling::default(),
        no_names: args.no_names,
        gaze: None,
        max_turn: None,
        no_mirror: false,
        spacing: None,
        copies: None,
        piece: None,
        border: None,
        shadow: None,
        background: args.background.clone(),
        decorations: None,
        paper: None,
        print: None,
        inks: None,
        seed: args.seed,
        page: args.page.clone(),
        search: args.search,
        photos: args.photos.clone(),
    }
}
