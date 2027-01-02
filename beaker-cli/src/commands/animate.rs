//! `beaker animate`

use std::collections::{BTreeMap, BTreeSet};
use std::iter::repeat_n;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use beaker::animation::live::{About, Live, Staged};
use beaker::animation::scene::{
    Actor, Brief, Choice, Deed, Does, Home, Input, Made, Paper, Reel, Role, Stage,
};
use beaker::animation::{Lively, Rig, Scene, Skin, Way, Wish};
use beaker::collage::geometry::median;
use beaker::collage::{
    arrange, backdrop, save_memory, Bird, Decoration, Design, Layout, Names, Reason, Shape, Sizes,
    LEFT_OUT,
};
use beaker::count;
use beaker::mark::may_replace;
use beaker::outputs::{marked_gif, marked_script, save_bytes};
use beaker::photo::name_of;
use beaker::record::{InAnimation, InCollage, Moving, Reaction};
use beaker::watch::{Event, Watch};
use image::{DynamicImage, Rgba, RgbaImage};
use rayon::prelude::*;
use serde_json::{json, Value};

use super::cast::{hidden, Cast, Scissors, Told};
use super::page::{Aside, Finished};
use super::plan::{self, Flying, Named};
use super::scene::{self, Ready, Set, Wanted};
use super::{check_usage, collage, find, pipe, real, standard_input, Job};
use crate::cli::{Animate, Arranged, Background, Collage, General, Said, Target, Titling, WAYS};
use crate::progress;

/// Frames per second. With fewer, the wings of small birds flicker.
const FRAMES: f32 = 25.0;
/// The length of an animation for a website, in seconds. A longer one is hardly larger there, so it has time for long pauses.
const LONG: f32 = 120.0;
/// Each frame of a GIF is a picture, so a longer one would be huge.
const LONGEST_GIF: f32 = 60.0;

pub fn run(args: &Animate, general: &General) -> Result<ExitCode> {
    let (mut args, brief) = plan::read(args)?;
    if args.output.live().is_some() && brief.seconds.is_none() && !args.typed.contains("seconds") {
        args.seconds = LONG;
    }
    if args.flock.is_some() && !args.typed.contains("birds") {
        args.birds = 1000;
    }
    let (args, brief) = (&args, &brief);
    check(args)?;
    // So that a mistake in this file is found before the photos are searched for birds.
    inputs(args)?;
    let own = match args.layout {
        Some(_) => None,
        None => scene::own_photo(&args.background, args.stage.as_deref())?,
    };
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
    // The birds in the background are not in the input.
    let has_own = own.is_some();
    let names = !args.no_names && (has_own || job.lacks_names);
    let mut scissors = Scissors::new(&job, &args.search, general, true, names)?;
    if has_own || job.lacks_joints {
        scissors.find_joints(general)?;
    }
    // A bird is never larger than the canvas.
    let sharp = args.layout.as_ref().map_or(scene::SHARP, |_| args.size);
    let most = sharp.into_iter().max();
    let set = own.map(|own| own.with_birds(&scissors, most, general));
    let set = set.transpose()?;
    let is_quiet = args.photos.json || general.verbosity.is_silent();
    if let (Some(set), None, false) = (&set, &args.stage, is_quiet) {
        job.print(&scene::has_found(&set.stage, &name_of(&set.photo.path)))?;
    }

    let mut cast = Cast::default();
    let told = job.each(
        |_, photo, record| {
            let cut = scissors.cut(photo, record, most)?;
            let tidy = |mut bird: Bird| match &args.layout {
                // It keeps the places that it has in the collage.
                Some(_) => {
                    bird.about.names = bird.about.names.filter(|_| !args.no_names);
                    bird
                }
                None => scene::tidy(bird, !args.no_names),
            };
            Ok(Vec::from_iter(cut.into_iter().map(|bird| bird.map(tidy))))
        },
        |_, record, cut| {
            cast.add(record, cut);
            save_memory(&mut cast.birds, sharp, true);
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
    let film = if let Some(design) = &args.flock {
        in_flock(&cast, design, set, args, &watch)
    } else if cast.birds.is_empty() {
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
    check_usage(
        args.birds <= 50 || args.flock.is_some(),
        "a scene has at most 50 birds, or use --flock",
    )?;
    check_usage(
        args.flock.is_none() || args.output.live().is_none(),
        "a flock needs a GIF, so end --output in .gif",
    )?;
    let is_text = args.flock.as_deref() == Some("text")
        || matches!(args.layout, Some(Layout::Shape(Shape::Text(_))));
    check_usage(
        args.text.is_none() || is_text,
        "--text needs --layout text or --flock text",
    )?;
    collage::check_text("--text", args.text.as_deref())?;
    collage::check_page(&args.page)?;
    let has_wind = matches!(args.layout, None | Some(Layout::Branch));
    check_usage(
        args.wind.is_none() || has_wind,
        "--wind needs a scene or --layout branch, where it moves the plants",
    )?;
    let only_for_collages = format!(
        "this --background is only for collages: use a --layout with it, or one of {}",
        scene::sceneries()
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
    check_usage(!(is_live && args.explain), "--explain only works for a GIF")?;
    check_usage(
        !(is_live && args.input.is_some()),
        "--input only works for a GIF",
    )
}

/// What happens in the animation, each with its step.
fn inputs(args: &Animate) -> Result<Option<Vec<(u32, Input)>>> {
    let Some(file) = &args.input else {
        return Ok(None);
    };
    let name = file.display();
    let text = std::fs::read_to_string(file).with_context(|| format!("cannot read {name}"))?;
    let inputs: serde_json::Result<Vec<(u32, Input)>> = serde_json::from_str(&text);
    inputs
        .map(Some)
        .with_context(|| format!("cannot use {name}"))
}

/// Whether the birds are visitors.
fn opens(inputs: &[(u32, Input)]) -> bool {
    inputs.iter().any(|(_, input)| *input == Input::Open)
}

/// The same scene, in which birds react to the inputs.
fn played(scene: Scene, skins: &[Skin], args: &Animate) -> Result<Scene> {
    let Some(inputs) = inputs(args)? else {
        return Ok(scene);
    };
    let end = scene.step(scene.seconds);
    for (step, _) in inputs.iter().filter(|(step, _)| *step >= end) {
        log::warn!(
            "the input at step {step} comes after the end of the animation, which has {end} steps"
        );
    }
    let opens = opens(&inputs);
    let scene = scene.with_inputs(skins, inputs);
    if scene.away() > 0 {
        let birds = count(scene.away(), "bird");
        match opens {
            true => log::warn!("{birds} will still be there at the end, and vanish when the animation begins again: use an earlier \"close\""),
            false => log::warn!("{birds} will jump at the end, because the animation begins again before the way back is over: use more --seconds, or earlier inputs"),
        }
    }
    Ok(scene)
}

/// When a bird flies away and comes back, and how it reacts to the inputs.
fn events_of(scene: &Scene, actor: &Actor) -> Vec<Reaction> {
    let events = scene.events().into_iter();
    let events = events.filter(|(_, event)| event.bird == Some(actor.key));
    let events = events.map(|(seconds, event)| {
        let (first, rest) = event.text.split_at(1);
        Reaction {
            seconds: (10.0 * seconds).round() / 10.0,
            text: first.to_uppercase() + rest,
        }
    });
    events.collect()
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

/// What the scene or the collage doesn't follow, and what else is possible. `bird_of` is the bird of the cast that an actor shows.
fn unmet(
    cast: &Cast,
    named: &Named,
    scene: &Scene,
    wishes: &BTreeMap<usize, Wish>,
    bird_of: impl Fn(&Actor) -> usize,
) -> BTreeSet<String> {
    let name = |way: &Way| {
        let known = WAYS.iter().find(|(one, _)| one == way);
        known.map_or("", |(_, name)| *name)
    };
    let mut unmet = BTreeSet::new();
    for actor in &scene.actors {
        let Some((name, who)) = named.get(&actor.bird) else {
            continue;
        };
        let wants = |one: &Deed| matches!(one.does, Does::Leave | Does::Come);
        let why = match who.flying {
            Some(_) if actor.in_flight().is_none() => {
                "it has to sit, stand or swim in the first photo and fly in the second one"
            }
            None if actor.role == Role::Fly && who.acts.iter().any(wants) => {
                "it is in the air all the time, because it flies in its photo"
            }
            _ => continue,
        };
        unmet.insert(format!("{name} can't leave: {why}"));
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
        let birds = birds.map(|actor| (actor, bird_of(actor)));
        for (actor, bird) in birds.filter(|(_, bird)| photo.birds.contains(bird)) {
            // Somebody who has chosen a place for a bird that stands or sits wants it to stay there.
            let is_placed = (named.get(&bird)).is_some_and(|(_, who)| who.at.is_some());
            let Some(wish) = (wishes.get(&bird)).filter(|_| !is_placed || actor.role == Role::Fly)
            else {
                continue;
            };
            let who = match named.get(&bird) {
                Some((who, _)) => who.to_string(),
                None => name_of(Path::new(&photo.record.photo)),
            };
            let does = name(&actor.way);
            if let Some(way) = wish.way.filter(|way| *way != actor.way) {
                let why = match actor.ways.contains(&way) {
                    true => "there is no time for that, so try more seconds".into(),
                    false => {
                        let ways = Vec::from_iter(actor.ways.iter().map(name)).join(" or ");
                        format!("here, the bird can only {ways}")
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
        design: like.design().cloned(),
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

/// Draws a scene that moves.
fn film(ready: Ready, birds: &[Bird], args: &Animate, watch: &Watch) -> Result<Vec<u8>> {
    let from_where = ready.credits();
    let Ready {
        scene,
        skins,
        picture,
        file,
        own,
        air,
        plants,
        ..
    } = ready;
    if let Some(kind) = args.output.live() {
        let names = scene.actors.iter().map(|actor| actor.name.as_deref());
        let about = About::birds(&Vec::from_iter(names), from_where);
        let staged = Staged::new(Arc::clone(&scene), birds, skins, picture, file, own, air)?;
        let mut live = Live::new(Box::new(staged.with_plants(&plants)?), about, kind);
        return drawn(|| live.step(), 100, watch);
    }
    let mut reel = Reel::new(scene, birds, skins, picture, &own, air, FRAMES).with_plants(&plants);
    if args.explain {
        reel = reel.explained();
    }
    let frames = reel.frames();
    drawn(|| reel.step(), frames, watch)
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
    let skins = scene::skins(birds);
    let wishes = wishes(cast, named, args);
    let usual = scene::choice(
        cast,
        set.as_ref(),
        &Wanted {
            background: &args.background,
            decorations: args.decorations.as_ref(),
            size: args.size,
            seed: args.seed,
            sizes: Sizes::Natural,
            most: args.birds.into(),
        },
    );
    let (places, mut wrong) = plan::places(brief, named, birds.len(), usual.stage.as_ref());
    let (journeys, deeds, why) = plan::acts(named, flying, args.seconds);
    wrong.extend(why);
    follows(&wrong, args)?;
    let choice = Choice {
        keys: cast.keys(named),
        places,
        journeys,
        deeds,
        part: brief.part.map(plan::part).transpose()?,
        seconds: args.seconds,
        lively: lively(args),
        wind: args.wind.unwrap_or(1.0),
        // If somebody says how a bird moves, it should be there.
        wanted: named.keys().chain(wishes.keys()).copied().collect(),
        wishes,
        plot: args.plot,
        light: args.light.unwrap_or(1.0),
        coming: Vec::new(),
        squeeze: args.typed.contains("birds"),
        ..usual
    };
    let scene = match inputs(args)?.is_some_and(|inputs| opens(&inputs)) {
        true => Scene::for_visitors(birds, &skins, &choice),
        false => Scene::new(birds, &skins, &choice),
    };
    let remarks = plan::remarks(named, &choice.places, &scene);
    remarks.iter().for_each(|text| log::warn!("{text}"));
    let unmet = Vec::from_iter(unmet(cast, named, &scene, &choice.wishes, |one| one.bird));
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
    let scene = played(scene, &skins, args)?;
    let ready = Ready::new(scene, skins, set)?;
    let (scene, from, from_where) = (ready.scene.clone(), ready.from.clone(), ready.credits());
    let still = args.page.credits.is_some().then(|| {
        let birds_of = |actor: &Actor| {
            let flying = actor.in_flight().map(|(flying, _)| flying);
            [Some(actor.bird), flying].into_iter().flatten()
        };
        Still {
            picture: ready.picture(birds, scene.best(birds, &ready.skins), args.size),
            birds: scene.actors.iter().flat_map(birds_of).collect(),
            background,
            plants: scene::decorations(&scene).collect(),
        }
    });
    let gif = ready
        .has_birds()
        .and_then(|()| film(ready, birds, args, watch));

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
            events: events_of(&scene, actor),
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
        let unclear = hidden("Not in the scene");
        InAnimation {
            file: String::new(),
            background: from.as_ref().map(|from| from.name.to_string()),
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
    let paper = Paper {
        lively: lively(args),
        wind: args.wind.unwrap_or(1.0),
        plants: arrangement.setting.boughs.clone(),
        finish,
        typical: median(places.iter().map(|place| place.size)).unwrap_or(1.0),
        above: Some(above),
        ..Paper::new(arrangement.size, args.seconds, args.seed)
    };
    let wishes = wishes(cast, &Named::new(), args);
    let keys = cast.keys(&Named::new());
    let homes = places.iter().map(|place| Home {
        key: keys[place.bird],
        place: *place,
        wish: wishes.get(&place.bird).copied().unwrap_or_default(),
    });
    let homes = Vec::from_iter(homes);
    // In some layouts, birds have several places.
    let placed = Vec::from_iter(places.iter().map(|place| birds[place.bird].clone()));
    let skins = placed.par_iter().zip(places);
    let skins = skins.map(|(bird, place)| paper.skin(bird, Rig::of(bird), place));
    let skins = Vec::from_par_iter(skins);
    let mut scene = Scene::on_paper(&placed, &skins, &homes, paper);
    if args.explain {
        scene.label(&placed, &skins);
    }
    let scene = Arc::new(played(scene, &skins, args)?);
    let unmet = unmet(cast, &Named::new(), &scene, &wishes, |actor| {
        homes[actor.bird].place.bird
    });
    unmet.iter().for_each(|text| log::warn!("{text}"));
    let plants = Vec::from_iter(scene::decorations(&scene));
    let ready = Ready {
        scene: Arc::clone(&scene),
        skins: skins.into(),
        picture: DynamicImage::from(below).into_rgb8(),
        file: None,
        own: Vec::new(),
        air: None,
        plants: scene::cutouts(plants.iter().copied())?,
        from: collage::behind(&like.background),
    };
    let still = args.page.credits.is_some().then(|| Still {
        picture: ready.picture(&placed, 0.0, arrangement.size),
        birds: places.iter().map(|place| place.bird).collect(),
        background: like.background.clone(),
        plants: plants.clone(),
    });
    let gif = film(ready, &placed, args, watch)?;

    let background = match &like.background {
        Background::Scenery(scenery) => Some(scenery.name().to_string()),
        Background::File(path) => Some(name_of(path)),
        _ => None,
    };
    let of_photo = |photo: &Told| {
        let (mut moving, mut others) = (Vec::new(), Vec::new());
        for bird in photo.birds.clone() {
            let (places, why) = collage::in_collage(birds, &arrangement, bird..bird + 1, 0);
            let mut actors = scene.actors.iter();
            let actor = actors.find(|actor| homes[actor.bird].place.bird == bird);
            let (way, ways) = actor.map_or_else(Default::default, |actor| {
                (Some(actor.way), actor.ways.clone())
            });
            let why_it_moves = actor.map_or_else(Vec::new, |actor| actor.reasons.clone());
            let events = actor.map_or_else(Vec::new, |actor| events_of(&scene, actor));
            let names = birds[bird].about.names.as_ref();
            let name = names.map(Names::usual);
            moving.extend(places.into_iter().map(|place| Moving {
                name: name.map(Into::into),
                verb: None,
                way,
                ways: ways.clone(),
                flaw: None,
                place: Some(place),
                wish: wishes.get(&bird).copied(),
                seed: Some(keys[bird]),
                reasons: why_it_moves.clone(),
                events: events.clone(),
            }));
            others.extend(why);
        }
        others.extend(repeat_n(hidden(LEFT_OUT), photo.unclear));
        InAnimation {
            file: String::new(),
            background: background.clone(),
            credits: collage::credits_of(&like, &plants),
            credits_files: Vec::new(),
            stage: None,
            birds: moving,
            left_out: others,
            reasons: Vec::new(),
        }
    };
    Ok(Film {
        of_photos: of_photos(cast, of_photo),
        gif: Ok(gif),
        still,
        birds: BTreeSet::from_iter(places.iter().map(|place| place.bird)).len(),
    })
}

/// The options of `beaker collage` for the same picture.
fn like_collage(args: &Animate) -> Collage {
    Collage {
        output: args.output.clone(),
        size: args.size,
        layout: args
            .layout
            .clone()
            .map(|layout| Arranged::Design(Design::Layout(layout))),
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
        explain: args.explain,
        page: args.page.clone(),
        search: args.search,
        photos: args.photos.clone(),
    }
}

fn in_flock(
    cast: &Cast,
    design: &str,
    set: Option<Set>,
    args: &Animate,
    watch: &Watch,
) -> Result<Film> {
    use beaker::animation::{gif, scene::flock};
    use beaker::collage::{credit, Credit, Scenery};
    let (stage, picture, background, from) = if let Some(set) = set {
        let photo = set.photo;
        let from = Credit::of(credit::Role::Background, name_of(&photo.path));
        (set.stage, photo.pixels, Background::File(photo.path), from)
    } else {
        let place = match args.background {
            Background::Scenery(place) => place,
            _ => Scenery::Harbor,
        };
        let picture = image::load_from_memory(place.file())?.into_rgb8();
        (
            Stage::of(place),
            picture,
            Background::Scenery(place),
            place.credit(),
        )
    };
    let shape = match design {
        "heart" => Some(Shape::Heart),
        "silhouette" => Some(Shape::Bird(None)),
        "text" => Some(Shape::Text(
            args.text
                .clone()
                .context("use --text to give the flock a word")?,
        )),
        _ => None,
    };
    let choice = flock::Choice {
        size: args.size,
        seed: args.seed,
        count: args.birds,
        seconds: args.seconds,
        light: args.light.unwrap_or(1.),
        shape,
    };
    let mut fliers = flock::Fliers::new(&choice);
    let mut decisions = Vec::new();
    for bird in &cast.birds {
        watch.check()?;
        decisions.push(fliers.add(bird));
    }
    let moving = |k: usize| {
        let reasons = decisions[k].as_ref().ok()?;
        Some(Moving {
            name: cast.birds[k].about.names.as_ref().map(|n| n.usual().into()),
            verb: Some("flies in the flock".into()),
            way: None,
            ways: Vec::new(),
            flaw: None,
            place: None,
            wish: None,
            seed: None,
            reasons: reasons.clone(),
            events: Vec::new(),
        })
    };
    let of_photos = of_photos(cast, |photo| {
        let left = photo
            .birds
            .clone()
            .filter_map(|k| decisions[k].as_ref().err().cloned());
        InAnimation {
            file: String::new(),
            background: Some(from.name.to_string()),
            credits: credit::credits([from.clone()]),
            credits_files: Vec::new(),
            stage: stage.scenery.is_none().then(|| stage.outline()),
            birds: photo.birds.clone().filter_map(moving).collect(),
            left_out: left
                .chain(repeat_n(hidden(flock::LEFT_OUT), photo.unclear))
                .collect(),
            reasons: Vec::new(),
        }
    });
    let mut flock = match fliers.film(&stage, picture) {
        Ok(film) => film,
        Err(error) => {
            return Ok(Film {
                gif: Err(error),
                still: None,
                of_photos,
                birds: 0,
            })
        }
    };
    let mut still = None;
    let frames = (args.seconds * FRAMES).round() as usize;
    let colors = flock.colors();
    let mut out = gif::Film::new(Vec::new(), args.size, (100. / FRAMES) as u16, colors)?;
    for done in 0..frames {
        watch.check()?;
        watch.tell(Event::Drawing { done, all: frames });
        let flights = flock.frame(done as f32 / (frames - 1) as f32);
        let frame = flock.sky.paint(&flights);
        out.add(&frame)?;
        if args.page.credits.is_some() && done == frames * 3 / 5 {
            still = Some(Still {
                picture: frame,
                background: background.clone(),
                plants: Vec::new(),
                birds: (0..cast.birds.len())
                    .filter(|&k| decisions[k].is_ok())
                    .collect(),
            });
        }
    }
    Ok(Film {
        gif: out.finish(),
        still,
        of_photos,
        birds: args.birds.into(),
    })
}
