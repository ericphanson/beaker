//! Makes a scene from cutouts that were saved before, for trying out changes without running the models: a GIF, and a contact
//! sheet with some of its frames. `beaker animate` makes scenes from photos.
//!
//! cargo run --profile fast -p beaker-animation --example scene -- OUT BIRDS [OPTION=VALUE ...]
//!
//! OUT is the name of the GIF. The sheet gets the same name with `.jpg`. BIRDS is the `birds.json` of the example `birds` of
//! `beaker`. Options: `which=0,3,5` for some of the birds, `stage=sea`, `plot=rest`, `size=840x560`, `seconds=12`, `seed=1`,
//! `most=20`, `sizes=natural`, `often=1`, `much=1`, `speed=1`, `wind=1`, `explain=1`, `every=1.0` for the seconds between the frames of the
//! sheet, `still=2.5` or `still=best` for nothing but a PNG of this second or of the best moment, as `beaker collage --layout scene`
//! makes it in this `size`, `plants=ardisia,log` or `plants=auto` for plants in front, `gif=0` for only the sheet, `raw=FILE` for
//! all frames as RGB pixels, for a program that makes a video, `input=FILE` for what people do in it, as in
//! `[[45, {"food": {"x": 0.4, "y": 0.8}}]]` with the step of the world (see [`beaker_world`]), which also prints what birds do
//! then, and `map=FILE` for another map of the wind than the one in
//! `beaker-collage/backgrounds/wind`.
//!
//! With `layout=ring`, or another name of a layout in capital letters or not, the birds of a collage move in their places.
//!
//! With `photos=STAGES.json`, `stage` is the `name` of one of the photos in that file, which is a list of [`Stage`]s with the path
//! of the `photo`. `own=BIRDS.json` has the cutouts of the birds in these photos, also from the example `birds`.

#[path = "common/cutouts.rs"]
mod cutouts;

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use beaker_animation::scene::air::Air;
use beaker_animation::scene::{self, Choice, Home, Made, Painter, Paper, Plot, Reel, Scene, Stage};
use beaker_animation::{Rig, Skin, Wish};
use beaker_collage::geometry::median;
use beaker_collage::image::imageops::{overlay, resize, FilterType};
use beaker_collage::image::{self, DynamicImage, RgbImage, Rgba, RgbaImage};
use beaker_collage::Reason;
use beaker_collage::{
    arrange, bough, Bird, Decoration, Dial, Finish, Layout, Point, Scenery, Sizes, Style,
};
use beaker_world::Input;
use rayon::prelude::*;

use cutouts::{bird, list, lively, read, skin, Options};

/// Frames per second.
const FRAMES: f32 = 25.0;

fn main() -> Result<()> {
    let args = Vec::from_iter(std::env::args().skip(1));
    let [out, file, rest @ ..] = &args[..] else {
        anyhow::bail!("usage: scene OUT BIRDS [OPTION=VALUE ...]");
    };
    let options = Options::new(rest);
    let birds = read(file, &options)?;
    if options.find("layout").is_some() {
        return collage(out, &birds, &options);
    }
    let skins: Arc<[Skin]> = Vec::from_par_iter(birds.par_iter().map(skin)).into();

    let wanted = options.find("stage");
    let (stage, picture, own) = match (options.find("photos"), wanted) {
        (Some(file), Some(wanted)) => {
            let (stage, picture, own) = photo(file, wanted, options.find("own"))?;
            (Some(stage), Some(picture), own)
        }
        (None, Some(wanted)) => {
            let found = Stage::sceneries().find(|scenery| scenery.name() == wanted);
            let found = found.with_context(|| format!("there is no stage `{wanted}`"))?;
            (Some(Stage::of(found)), None, Vec::new())
        }
        _ => (None, None, Vec::new()),
    };
    let wanted_size = size(&options)?;
    let still = options.find("still");
    let size = still.map_or(wanted_size, |_| scene::canvas(wanted_size));
    let wanted_plants = options.find("plants").unwrap_or_default();
    let plants = match wanted_plants {
        "auto" => vec![bough::suiting(
            &Vec::from_iter(&birds),
            options.get("seed", 1),
        )],
        names => Decoration::ALL
            .iter()
            .filter(|one| names.split(',').any(|name| name == one.name()))
            .copied()
            .collect(),
    };
    let canvas = Point::new(size[0] as f32, size[1] as f32);
    let choice = Choice {
        keys: Vec::new(),
        places: BTreeMap::new(),
        journeys: BTreeMap::new(),
        deeds: BTreeMap::new(),
        part: None,
        stage,
        size,
        seconds: options.get("seconds", 12.0),
        seed: options.get("seed", 1),
        lively: lively(&options),
        wind: options.get("wind", 1.0),
        wishes: BTreeMap::new(),
        plot: match options.find("plot") {
            Some("rest") => Plot::Rest,
            Some("roam") => Plot::Roam,
            _ => Plot::Natural,
        },
        light: options.get("light", 1.0),
        most: options.get("most", 20),
        expected: 0,
        coming: Vec::new(),
        squeeze: options.find("most").is_some(),
        sizes: Sizes::ALL[options
            .find("sizes")
            .and_then(|word| Dial::Sizes.value(word))
            .map_or(1, |word| word as usize)],
        there: Vec::new(),
        wanted: Vec::new(),
        plants: bough::stand(&plants, canvas, options.get("seed", 1)),
        shots: Vec::new(),
    };
    let start = Instant::now();
    let inputs = inputs(&options)?;
    let has_visitors = inputs.iter().any(|(_, input)| *input == Input::Open);
    let scene = match has_visitors {
        true => Scene::for_visitors(&birds, &skins, &choice),
        false => Scene::new(&birds, &skins, &choice),
    };
    let scene = Arc::new(played(scene, &skins, inputs));
    let planned = start.elapsed();
    let picture = match (picture, scene.stage.scenery) {
        (Some(picture), _) => picture,
        (None, scenery) => {
            let scenery = scenery.context("the photo is missing")?;
            image::load_from_memory(scenery.file())?.into_rgb8()
        }
    };
    let map = match options.find("map") {
        Some(file) => Some(image::open(file)?),
        None => {
            let map = scene.stage.scenery.map(|one| one.origin().wind);
            map.map(image::load_from_memory).transpose()?
        }
    };
    let air = map.and_then(|map| Air::new(&scene, &map.into_rgb8()));
    let plants = plants_of(&scene)?;
    if let Some(still) = still {
        let start = Instant::now();
        let moment = match still {
            "best" => scene.best(&birds, &skins),
            moment => moment.parse()?,
        };
        let chosen = start.elapsed();
        let size = scene.fitted(moment, &birds, &skins, wanted_size);
        let here = scene.at(moment, &skins).len();
        for (bird, why) in &scene.left_out {
            say(&format!("Bird {bird}"), std::slice::from_ref(why));
        }
        println!(
            "{here} of {} birds of the scene, which are",
            scene.actors.len()
        );
        for actor in &scene.actors {
            println!("  {} {}", actor.bird, actor.verb);
        }
        let painter = Painter::new(scene, &birds, skins, picture, &own, air, size);
        let picture = painter.with_plants(&plants).picture(moment);
        println!(
            "{moment:.1} s, {size:?}: {planned:.0?} for the plan, {chosen:.0?} for the moment"
        );
        let picture = DynamicImage::from(picture).into_rgb8();
        return Ok(picture.save(out)?);
    }
    let reel = Reel::new(
        Arc::clone(&scene),
        &birds,
        Arc::clone(&skins),
        picture,
        &own,
        air,
        FRAMES,
    );
    let mut reel = reel.with_plants(&plants);
    if options.get("explain", 0) == 1 {
        reel = reel.explained();
        say("The scene", &scene.reasons);
        for actor in &scene.actors {
            say(
                &format!("Bird {}: {}", actor.bird, actor.tag()),
                &actor.reasons,
            );
        }
        for (bird, why) in &scene.left_out {
            say(&format!("Bird {bird}"), std::slice::from_ref(why));
        }
    }
    let start = Instant::now();
    let count = reel.frames();
    for k in 0..count {
        scene.layers(choice.seconds * k as f32 / count as f32, &skins, None);
    }
    let meshes = start.elapsed().as_secs_f32() * 1e3 / count as f32;
    let roles = Vec::from_iter(scene.actors.iter().map(|actor| (actor.bird, actor.role)));
    println!(
        "{} with {roles:?}, without {:?}: {planned:.0?} for the plan, {meshes:.2} ms for the meshes of a frame",
        wanted.map_or_else(|| format!("{:?}", scene.stage.scenery), str::to_owned),
        Vec::from_iter(scene.left_out.iter().map(|(bird, _)| bird)),
    );
    film(out, reel, &options)
}

/// What people do in the scene, as the option `input` says.
fn inputs(options: &Options) -> Result<Vec<(u32, Input)>> {
    let Some(file) = options.find("input") else {
        return Ok(Vec::new());
    };
    Ok(serde_json::from_str(&std::fs::read_to_string(file)?)?)
}

/// The scene in which they do that. Prints what the birds do then.
fn played(scene: Scene, skins: &[Skin], inputs: Vec<(u32, Input)>) -> Scene {
    if inputs.is_empty() {
        return scene;
    }
    let scene = scene.with_inputs(skins, inputs);
    for bird in &scene.record(skins, Vec::new()).birds {
        let Point { x, y } = bird.home;
        let actor = scene.actors.iter().find(|actor| actor.key == bird.key);
        let name = actor.and_then(|actor| actor.name.as_deref());
        let name = name.unwrap_or("somebody");
        println!(
            "bird {}: {name}, at {x:.2}, {y:.2}, {:?}",
            bird.key, bird.travel
        );
    }
    for area in &scene.floor().areas {
        println!("{area:?}");
    }
    for perch in &scene.floor().perches {
        let name = scene.perches[perch.number].name.as_deref();
        let Point { x, y } = perch.middle();
        let name = name.unwrap_or("perch");
        println!("{name} at {x:.2}, {y:.2}, {:.2} long", perch.length());
    }
    for (bird, why) in &scene.left_out {
        say(
            &format!("Without the bird {bird}"),
            std::slice::from_ref(why),
        );
    }
    for (time, event) in scene.events() {
        let bird = event
            .bird
            .map(|key| format!("bird {key} "))
            .unwrap_or_default();
        println!("{time:6.1} s  {bird}{}", event.text);
    }
    scene
}

/// The cutouts of the plants of a scene.
fn plants_of(scene: &Scene) -> Result<Vec<Bird>> {
    let plants = scene.plants.iter().map(|plant| {
        let plant = plant.planted.decoration;
        let picture = image::load_from_memory(plant.file())?;
        Ok(plant.cutout(picture.into_rgba8()))
    });
    plants.collect()
}

fn size(options: &Options) -> Result<[u32; 2]> {
    let size: String = options.get("size", "840x560".into());
    let (width, height) = size.split_once('x').context("a size is like 840x560")?;
    Ok([width.parse()?, height.parse()?])
}

/// The sheet, all frames for another program, and the GIF.
fn film(out: &str, mut reel: Reel, options: &Options) -> Result<()> {
    let every = options.get("every", 1.0) * FRAMES;
    sheet(|k| reel.frame(k), reel.frames(), every).save(Path::new(out).with_extension("jpg"))?;
    raw(|k| reel.frame(k), reel.frames(), options)?;
    if options.get("gif", 1) == 0 {
        return Ok(());
    }
    let start = Instant::now();
    let gif = loop {
        if let Made::All(gif) = reel.step()? {
            break gif;
        }
    };
    let seconds = start.elapsed().as_secs_f32();
    println!("{out}: {} kB in {seconds:.1} s", gif.len() / 1000);
    Ok(std::fs::write(out, gif)?)
}

fn raw(frame: impl Fn(usize) -> RgbaImage + Sync, count: usize, options: &Options) -> Result<()> {
    let Some(file) = options.find("raw") else {
        return Ok(());
    };
    let mut file = BufWriter::new(File::create(file)?);
    for first in (0..count).step_by(30) {
        let some = (first..(first + 30).min(count)).into_par_iter();
        let some = some.map(|k| DynamicImage::from(frame(k)).into_rgb8());
        for frame in Vec::from_par_iter(some) {
            file.write_all(&frame)?;
        }
    }
    Ok(file.flush()?)
}

/// Like `beaker animate --layout`.
fn collage(out: &str, birds: &[Bird], options: &Options) -> Result<()> {
    let layout: String = options.get("layout", "ring".into());
    let layouts = [Layout::Ring, Layout::Packed, Layout::Group, Layout::Wires];
    let mut layouts = layouts.into_iter();
    let layout = layouts.find(|one| format!("{one:?}").eq_ignore_ascii_case(&layout));
    let seed = options.get("seed", 1);
    let style = Style {
        seed,
        ..Style::of(layout.context("there is no such layout")?)
    };
    let arrangement = arrange(birds, size(options)?, &style, &|_| true)?;
    let wanted: String = options.get("stage", "sky".into());
    let mut all = Scenery::ALL.iter();
    let scenery = all.find(|scenery| scenery.name() == wanted);
    let scenery = scenery.context("there is no such picture")?;
    let backdrop = scenery.backdrop(image::load_from_memory(scenery.file())?.into_rgb8());
    let finish = Finish {
        ground: Some(backdrop.color()),
        ..Finish::on_picture()
    };
    let mut below = backdrop.canvas(arrangement.size);
    let mut above = RgbaImage::new(below.width(), below.height());
    arrangement.setting.draw_below(&mut below, &finish);
    arrangement.setting.draw_above(&mut above, &finish);
    let places = arrangement.places;
    let paper = Paper {
        lively: lively(options),
        plants: arrangement.setting.boughs,
        finish,
        typical: median(places.iter().map(|place| place.size)).unwrap_or(1.0),
        above: Some(above),
        ..Paper::new(arrangement.size, options.get("seconds", 40.0), seed)
    };
    let homes = places.iter().map(|place| Home {
        key: place.bird as u32,
        place: *place,
        wish: Wish::default(),
    });
    let homes = Vec::from_iter(homes);
    // In some layouts, birds have several places.
    let birds = Vec::from_iter(places.iter().map(|place| birds[place.bird].clone()));
    let skins = birds.par_iter().zip(&places);
    let skins = skins.map(|(bird, place)| paper.skin(bird, Rig::of(bird), place));
    let skins: Arc<[Skin]> = Vec::from_par_iter(skins).into();
    let scene = Scene::on_paper(&birds, &skins, &homes, paper);
    let scene = Arc::new(played(scene, &skins, inputs(options)?));
    if options.get("why", 0) == 1 {
        for actor in &scene.actors {
            say(&format!("Bird {}", places[actor.bird].bird), &actor.reasons);
        }
    }
    let plants = plants_of(&scene)?;
    let below = DynamicImage::from(below).into_rgb8();
    let reel = Reel::new(scene, &birds, skins, below, &[], None, FRAMES);
    film(out, reel.with_plants(&plants), options)
}

/// A photo as a stage, with the cutouts of the birds in it.
fn photo(
    file: &str,
    wanted: &str,
    own: Option<&str>,
) -> Result<(Stage, RgbImage, Vec<Option<RgbaImage>>)> {
    let found = list(file)?.into_iter().find(|one| one["name"] == wanted);
    let mut found = found.with_context(|| format!("there is no photo `{wanted}`"))?;
    let fields = found.as_object_mut().context("a stage has no fields")?;
    fields.remove("name");
    let photo = fields.remove("photo");
    let photo: PathBuf = serde_json::from_value(photo.context("a stage has no photo")?)?;
    let path = photo.as_path();
    let picture = image::open(path)?.into_rgb8();
    let stage: Stage = serde_json::from_value(found)?;
    let prefix = format!("{}-", path.file_stem().unwrap_or_default().display());
    let mut birds = Vec::new();
    if let Some(file) = own {
        for known in list(file)? {
            if known["file"]
                .as_str()
                .unwrap_or_default()
                .starts_with(&prefix)
            {
                birds.push(bird(file, &known)?);
            }
        }
    }
    let (stage, cutouts) = stage.with_own(&birds);
    Ok((stage, picture, cutouts))
}

fn say(title: &str, reasons: &[Reason]) {
    println!("  {title}");
    for why in reasons {
        let Reason { known, from, .. } = why;
        let text = why.text.as_ref().unwrap_or(&why.so);
        println!("    {text} [{known}, {from:?}]");
    }
}

/// Some frames side by side.
fn sheet(draw: impl Fn(usize) -> RgbaImage + Sync, frames: usize, every: f32) -> DynamicImage {
    const COLUMNS: u32 = 4;
    const GAP: u32 = 6;
    let count = (frames as f32 / every).ceil().max(1.0) as u32;
    let frame = |k: u32| {
        let frame = draw((k as f32 * every) as usize);
        let (width, height) = (frame.width() / 2, frame.height() / 2);
        resize(&frame, width, height, FilterType::Triangle)
    };
    let frames: Vec<RgbaImage> = (0..count).into_par_iter().map(frame).collect();
    let (width, height) = (frames[0].width() + GAP, frames[0].height() + GAP);
    let rows = count.div_ceil(COLUMNS);
    let mut sheet = RgbaImage::from_pixel(COLUMNS * width, rows * height, Rgba([255; 4]));
    for (k, frame) in (0..).zip(&frames) {
        let (x, y) = (k % COLUMNS * width, k / COLUMNS * height);
        overlay(&mut sheet, frame, x.into(), y.into());
    }
    DynamicImage::ImageRgba8(sheet).into_rgb8().into()
}
