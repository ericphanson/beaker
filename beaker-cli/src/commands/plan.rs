//! The plan of `beaker animate --plan`: a JSON file that says the same as the options, and which birds are in the scene.

use std::collections::BTreeMap;
use std::iter::repeat_n;
use std::path::Path;

use anyhow::{anyhow, bail, ensure, Context, Result};
use beaker::animation::scene::{Brief, Deed, Journey, Role, Scene, Stage, Where, Who};
use beaker::collage::geometry::Rect;
use beaker::collage::Bird;
use beaker::count;
use beaker::photo::{name_of, real, Found, INPUT};

use super::cast::{Cast, Told, HIDDEN};
use super::check_usage;
use crate::cli::{self, Animate, Background};

/// The birds of a plan and their names there, by their positions in the cast.
pub type Named<'a> = BTreeMap<usize, (&'a str, &'a Who)>;
/// The birds of its photos in flight, by these names.
pub type Flying<'a> = BTreeMap<&'a str, usize>;
/// What the birds do in their places, by their positions in the cast.
pub type Deeds = BTreeMap<usize, Vec<Deed>>;

/// The options, and what the plan says where nobody has typed them. Without a plan, it says nothing.
pub fn read(typed: &Animate) -> Result<(Animate, Brief)> {
    let mut args = typed.clone();
    let Some(file) = &typed.plan else {
        return Ok((args, Brief::default()));
    };
    let is_input = file == Path::new(INPUT);
    let text = if is_input {
        let is_free = !args.photos.photos.contains(file);
        check_usage(is_free, "--plan - and the photo - both read stdin")?;
        std::io::read_to_string(std::io::stdin())
    } else {
        std::fs::read_to_string(file)
    };
    let name = if is_input {
        "the plan from stdin".into()
    } else {
        file.display().to_string()
    };
    let text = text.with_context(|| format!("cannot read {name}"))?;
    let brief = serde_json::from_str(&text).map_err(Into::into);
    let folder = file.parent().unwrap_or(Path::new(""));
    let brief = brief.and_then(|brief| follow(&mut args, brief, folder));
    let brief = brief.with_context(|| format!("cannot use {name}"))?;
    let has_photos = !args.photos.photos.is_empty();
    let why = "no photos given: add them to the command, or to the \"birds\" of the plan";
    check_usage(has_photos, why)?;
    Ok((args, brief))
}

/// Does what a plan in this directory says, except where somebody has typed the option. Its values have the same limits.
fn follow(args: &mut Animate, mut brief: Brief, folder: &Path) -> Result<Brief> {
    fn valid<T>(
        name: &str,
        value: impl ToString,
        parse: impl Fn(&str) -> Result<T, String>,
    ) -> Result<T> {
        parse(&value.to_string()).map_err(|why| anyhow!("{name}: {why}"))
    }
    let typed = args.typed.clone();
    let is_open = |name: &str| !typed.contains(name);
    if let Some([width, height]) = brief.size.filter(|_| is_open("size")) {
        args.size = valid("size", format!("{width}x{height}"), cli::frame_size)?;
    }
    if let Some(seconds) = brief.seconds.filter(|_| is_open("seconds")) {
        args.seconds = valid("seconds", seconds, cli::seconds)?;
    }
    args.seed = brief.seed.filter(|_| is_open("seed")).unwrap_or(args.seed);
    args.plot = brief.plot.filter(|_| is_open("plot")).unwrap_or(args.plot);
    // The last one counts, so this is before those that are typed.
    if let Some(often) = brief.often {
        args.often.insert(0, valid("often", often, cli::often)?);
    }
    if let Some(much) = brief.much {
        args.much.insert(0, valid("much", much, cli::much)?);
    }
    if let Some(speed) = brief.speed.filter(|_| is_open("speed")) {
        args.speed = Some(valid("speed", speed, cli::speed)?);
    }
    if let Some(wind) = brief.wind.filter(|_| is_open("wind")) {
        args.wind = Some(valid("wind", wind, cli::wind)?);
    }
    if let Some(light) = brief.light.filter(|_| is_open("light")) {
        args.light = Some(valid("light", light, cli::light)?);
    }
    // They belong together.
    if is_open("background") && is_open("stage") {
        if let Some(background) = &brief.background {
            args.background = match valid("background", background, cli::background)? {
                Background::File(path) => Background::File(folder.join(path)),
                background => background,
            };
        }
        args.stage = brief.stage.as_ref().map(|stage| folder.join(stage));
    }
    if let Some(edges) = brief.part {
        part(edges)?;
    }
    let scale = |name: &str, scale: Option<f32>| {
        let scale = scale.map(|scale| valid(name, scale, cli::scale));
        scale.transpose()
    };
    scale("scale", brief.scale)?;
    for (name, who) in &mut brief.birds {
        for (times, parse) in [
            (who.often, cli::often as fn(&_) -> _),
            (who.much, cli::much),
        ] {
            times.map(|times| valid(name, times, parse)).transpose()?;
        }
        scale(name, who.scale)?;
        let height = who.height.map(|height| valid(name, height, cli::height));
        height.transpose()?;
        for photo in [&mut who.photo].into_iter().chain(&mut who.flying) {
            *photo = folder.join(&photo);
            ensure!(
                photo.is_file(),
                "{name}: no such photo: {}",
                photo.display()
            );
            args.photos.photos.push(photo.clone());
        }
    }
    let most = brief.birds.len();
    ensure!(most <= 50, "{most} birds, but a scene has at most 50");
    if most > 0 {
        let others = if is_open("birds") { 0 } else { args.birds };
        args.birds = others.max(most as u8);
    }
    Ok(brief)
}

/// The part of the background that a plan wants to show.
pub fn part([left, top, right, bottom]: [f32; 4]) -> Result<Rect> {
    let is_part = 0.0 <= left && left < right && right <= 1.0;
    ensure!(
        is_part && 0.0 <= top && top < bottom && bottom <= 1.0,
        "part: expected the left, top, right and bottom edge in fractions of the background, such as [0.1,0.3,0.6,1]"
    );
    Ok(Rect {
        left,
        top,
        right,
        bottom,
    })
}

/// Where the plan wants each of the birds to be in front of this background, which is `None` if beaker chooses it. The second value
/// says what is impossible.
pub fn places(
    brief: &Brief,
    named: &Named,
    birds: usize,
    stage: Option<&Stage>,
) -> (BTreeMap<usize, Where>, Vec<String>) {
    let mut wrong = Vec::new();
    let place = |bird| {
        let who = named.get(&bird).copied();
        let mut place = brief.place(who.map(|(_, who)| who));
        let has_both =
            |(_, who): (_, &Who)| !who.acts.is_empty() && (who.way.is_some() || who.side.is_some());
        let mistake = match who.is_some_and(has_both) {
            true => Some("with \"acts\", leave out \"way\" and \"side\"".into()),
            false => place.mistake(stage),
        };
        if let Some((why, (name, _))) = mistake.zip(who) {
            wrong.push(format!("{name}: {why}"));
            (place.on, place.at) = (None, None);
        }
        (bird, place)
    };
    let places = (0..birds).map(place);
    let places = places
        .filter(|(_, place)| *place != Where::default())
        .collect();
    (places, wrong)
}

/// What is there, but may look different from what somebody expects of the places in the plan.
pub fn remarks(named: &Named, places: &BTreeMap<usize, Where>, scene: &Scene) -> Vec<String> {
    let mut remarks = Vec::new();
    for (bird, (name, who)) in named {
        let Some(place) = places.get(bird).filter(|place| place.at.is_some()) else {
            continue;
        };
        let mut actors = scene.actors.iter().filter(|actor| actor.bird == *bird);
        let flies = actors.any(|actor| actor.role == Role::Fly);
        if let Some(on) = place.on.as_ref().filter(|_| flies) {
            remarks.push(format!(
                "{name}: it flies in its photo, so it flies around its place and isn't on the {on}"
            ));
        } else if let Some(remark) = place.remark(&scene.stage, scene.part) {
            remarks.push(format!("{name}: {remark}"));
        }
        if who.side.is_some() {
            remarks.push(format!("{name}: \"side\" has no effect because of \"at\""));
        }
        if who.way.is_some() && !flies {
            remarks.push(format!(
                "{name}: \"way\" has no effect because of \"at\", where it stays"
            ));
        }
    }
    remarks
}

/// Leaves out the photos that the plan doesn't name, unless somebody has asked for more birds. Records of them still tell what is
/// known.
pub fn choose(found: &mut Found, args: &Animate, brief: &Brief) {
    if brief.birds.is_empty() || args.typed.contains("birds") {
        return;
    }
    let named = (brief.birds.values()).flat_map(|who| [Some(&who.photo), who.flying.as_ref()]);
    let named = Vec::from_iter(named.flatten().map(|photo| real(photo)));
    let all = found.photos.len();
    found
        .photos
        .retain(|photo| named.contains(&real(&photo.path)));
    let others = all - found.photos.len();
    if others > 0 && found.known.is_empty() {
        let others = count(others, "photo");
        log::warn!("the plan says which birds are in the scene, so {others} had no effect; use --birds to add some of them");
    }
}

/// From the photos in the plan, only the birds that it names, each as often as it does, and from others all birds.
pub fn cast(all: Cast, brief: &Brief) -> Result<(Cast, Named<'_>, Flying<'_>)> {
    let (mut cast, mut named, mut flying) = (Cast::default(), Named::new(), Flying::new());
    if brief.birds.is_empty() {
        return Ok((all, named, flying));
    }
    let mut wrong = Vec::new();
    for photo in all.photos {
        let path = real(Path::new(&photo.record.photo));
        let birds = &all.birds[photo.birds.clone()];
        let its = brief
            .birds
            .iter()
            .filter(|(_, who)| real(&who.photo) == path);
        let mut chosen = Vec::new();
        for (name, who) in its {
            match bird_of(&photo, birds, who.bird) {
                Ok(bird) => {
                    named.insert(cast.birds.len() + chosen.len(), (name, who));
                    chosen.push(Some(bird.clone()));
                }
                Err(why) => wrong.push(format!("{name}: {why}")),
            }
        }
        let is_it = |who: &&Who| who.flying.as_ref().is_some_and(|one| real(one) == path);
        let leave = brief.birds.iter().filter(|(_, who)| is_it(who));
        let leave = Vec::from_iter(leave.map(|(name, _)| name.as_str()));
        if let Some(first) = leave.first() {
            match bird_of(&photo, birds, None) {
                Ok(bird) => {
                    let number = cast.birds.len() + chosen.len();
                    flying.extend(leave.iter().map(|name| (*name, number)));
                    chosen.push(Some(bird.clone()));
                }
                Err(why) => wrong.push(format!("{first}: {why}")),
            }
        }
        if chosen.is_empty() {
            chosen.extend(birds.iter().cloned().map(Some));
            chosen.extend(repeat_n(None, photo.unclear));
        }
        cast.add(photo.record, chosen);
    }
    ensure!(wrong.is_empty(), "{}", wrong.join("; "));
    // The others could not be read, which has been reported.
    let is_there = |name: &&String| named.values().any(|(known, _)| *known == name.as_str());
    if let Some(name) = brief.birds.keys().find(|name| !is_there(name)) {
        bail!("the photo of {name} cannot be used");
    }
    Ok((cast, named, flying))
}

/// What the birds of the plan do in a film of so many seconds: when they fly away, and what they do in their places. The third
/// value says what is impossible.
pub fn acts(
    named: &Named,
    flying: &Flying,
    seconds: f32,
) -> (BTreeMap<usize, Journey>, Deeds, Vec<String>) {
    let (mut journeys, mut deeds, mut wrong) = (BTreeMap::new(), BTreeMap::new(), Vec::new());
    for (&bird, (name, who)) in named {
        let does = (who.away(seconds)).and_then(|away| Ok((who.deeds(&away, seconds)?, away)));
        match (does, flying.get(name)) {
            (Err(why), _) => wrong.push(format!("{name}: {why}")),
            (Ok((_, away)), None) if !away.is_empty() => {
                let why = "no photo shows it in flight, so add \"flying\"";
                wrong.push(format!("{name} can't leave: {why}"));
            }
            (Ok((does, away)), flying) => {
                if !does.is_empty() {
                    deeds.insert(bird, does);
                }
                journeys.extend(flying.map(|&flying| (bird, Journey { flying, away })));
            }
        }
    }
    (journeys, deeds, wrong)
}

/// The bird of a photo that somebody means.
fn bird_of<'a>(photo: &Told, birds: &'a [Bird], at: Option<[f32; 2]>) -> Result<&'a Bird> {
    let record = &photo.record;
    let name = name_of(Path::new(&record.photo));
    let (width, height) = record.width.zip(record.height).unwrap_or((1, 1));
    let ratio = width as f32 / height as f32;
    // A ready cutout shows the bird everywhere.
    let middle = |bird: &Bird| {
        let part = bird.about.part?;
        let [x, y] = [part.left + part.right, part.top + part.bottom].map(|both| both / 2.0);
        Some([x, y * ratio])
    };
    let all = || {
        // From left to right.
        let mut middles = Vec::from_iter(birds.iter().filter_map(middle));
        middles.sort_by(|a, b| a[0].total_cmp(&b[0]));
        let middles = middles.iter().map(|[x, y]| format!("[{x:.2}, {y:.2}]"));
        Vec::from_iter(middles).join(", ")
    };
    match (birds, at) {
        ([], _) if photo.unclear > 0 => bail!("the bird in {name} {HIDDEN}"),
        ([], _) => bail!("no bird in {name}"),
        ([bird], None) => Ok(bird),
        (_, None) => bail!(
            "{} in {name}, so say with \"bird\" which one: {}",
            count(birds.len(), "bird"),
            all()
        ),
        (_, Some([x, y])) => {
            let is_at = |bird: &&Bird| {
                bird.about.part.is_none_or(|part| {
                    let [top, bottom] = [part.top, part.bottom].map(|edge| edge * ratio);
                    (part.left..=part.right).contains(&x) && (top..=bottom).contains(&y)
                })
            };
            let distance = |bird: &&Bird| {
                let [across, down] = middle(bird).map_or([0.0; 2], |at| [at[0] - x, at[1] - y]);
                across.hypot(down / ratio)
            };
            let there = birds.iter().filter(is_at);
            let nearest = there.min_by(|a, b| distance(a).total_cmp(&distance(b)));
            nearest.with_context(|| format!("no bird at [{x}, {y}] in {name}, only at {}", all()))
        }
    }
}
