//! Lets cutouts move through a scene: a GIF, and a contact sheet with some of its frames.
//!
//! cargo run --profile fast -p beaker-animation --example scene -- OUT BIRDS [OPTION=VALUE ...]
//!
//! OUT is the name of the GIF. The sheet gets the same name with `.jpg`. BIRDS is the `birds.json` of the example `birds` of
//! `beaker`. Options: `which=0,3,5` for some of the birds, `stage=sea`, `plot=rest`, `size=840x560`, `seconds=12`, `fps=25`,
//! `seed=1`, `every=1.0`, `from=4` and `to=6` for the seconds between the frames of the sheet and for a part of the loop, and
//! `gif=0` for only the sheet. `hand=contact,view` uses only these of the answers in `by_hand`, and `hand=` none. `against=view` shows
//! the same scene above it, with only that answer.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use beaker_animation::gif::{Colors, Film};
use beaker_animation::scene::paint::{front, skin, Stickers};
use beaker_animation::scene::{Choice, Plot, Scene};
use beaker_animation::{Moves, Skin};
use beaker_collage::geometry::Point;
use beaker_collage::image::imageops::{overlay, resize, FilterType};
use beaker_collage::image::{self, DynamicImage, Rgba, RgbaImage};
use beaker_collage::{About, Backdrop, Bird, Scenery};
use rayon::prelude::*;
use serde_json::Value;

struct Options(BTreeMap<String, String>);

impl Options {
    fn get<T: std::str::FromStr>(&self, name: &str, otherwise: T) -> T {
        let text = self.0.get(name).and_then(|text| text.parse().ok());
        text.unwrap_or(otherwise)
    }
}

fn main() -> Result<()> {
    let args = Vec::from_iter(std::env::args().skip(1));
    let [out, birds, rest @ ..] = &args[..] else {
        anyhow::bail!("usage: scene OUT BIRDS [OPTION=VALUE ...]");
    };
    let pairs = rest.iter().filter_map(|pair| pair.split_once('='));
    let options = Options(pairs.map(|(a, b)| (a.to_owned(), b.to_owned())).collect());
    if out == "decisions" {
        return decisions(birds, &options);
    }
    if out == "jobs" {
        return jobs(birds, &options);
    }
    // The delays of a GIF are hundredths of a second.
    let delay = (100.0 / options.get("fps", 25.0_f32)).round();
    let frames = match options.0.get("against") {
        None => film(birds, &options, &options.get("hand", ALL.to_owned()), delay)?,
        Some(other) => {
            let above = film(birds, &options, other, delay)?;
            let below = film(birds, &options, &options.get("hand", ALL.to_owned()), delay)?;
            above.iter().zip(&below).map(stacked).collect()
        }
    };
    let part = [("from", 0.0), ("to", f32::MAX)].map(|(name, otherwise)| {
        (options.get(name, otherwise) * 100.0 / delay).min(frames.len() as f32) as usize
    });
    let shown = &frames[part[0].min(frames.len() - 1)..part[1].max(part[0] + 1)];
    sheet(shown, options.get("every", 1.0) * 100.0 / delay)
        .save(Path::new(out).with_extension("jpg"))?;
    if options.get("gif", 1) == 1 {
        let colors = Colors::of(&frames);
        let size = [frames[0].width(), frames[0].height()];
        let mut film = Film::new(Vec::new(), size, delay as u16, colors)?;
        for frame in &frames {
            film.add(frame)?;
        }
        let gif = film.finish()?;
        println!("{out}: {} kB", gif.len() / 1000);
        std::fs::write(out, gif)?;
    }
    Ok(())
}

/// All answers that people have entered by hand.
const ALL: &str = "view,contact,activity,light";

/// What a scene decides about each bird without and with the answers.
fn decisions(birds: &str, options: &Options) -> Result<()> {
    let decide = |by_hand: &str| -> Result<Vec<Value>> {
        let birds = read(Path::new(birds), options, by_hand)?;
        let choice = Choice {
            stage: None,
            size: [900, 600],
            seconds: 12.0,
            seed: 1,
            moves: Moves::default(),
            plot: Plot::Roam,
        };
        let decide = |bird: &Bird| {
            let skins = [skin(bird)];
            let scene = Scene::new(std::slice::from_ref(bird), &skins, &choice);
            let actor = scene.actors.first();
            actor.map_or(Value::Null, |actor| {
                serde_json::json!({
                    "role": format!("{:?}", actor.role), "view": format!("{:?}", actor.view()),
                    "base": [actor.base().x, actor.base().y], "level": actor.level(),
                    "x": {"legs": skins[0].rig.legs.iter().map(|l| [l.hip.x, l.hip.y, l.foot.x, l.foot.y]).collect::<Vec<_>>(),
                        "body": [skins[0].rig.body.x, skins[0].rig.body.y, skins[0].rig.girth],
                        "line": bird.about.contact.and_then(|c| c.line).map(|l| l.map(|p| { let p = bird.to_units(p); [p.x, p.y] })),
                        "outline": bird.outline.extremes.iter().map(|p| [p.x, p.y]).collect::<Vec<_>>(),
                        "feet": bird.about.joints.map(|j| j.legs.map(|l| { let p = bird.to_units(l[2].at); [p.x, p.y, l[2].seen, l[2].sure] }))},
                })
            })
        };
        Ok(birds.par_iter().map(decide).collect())
    };
    println!(
        "{}",
        serde_json::json!({"without": decide("")?, "with": decide(ALL)?})
    );
    Ok(())
}

/// Renders single birds in small pictures, to compare variants of what is known about them. `jobs=FILE` is a list of objects with
/// `out`, `bird`, `known` (the answers), `stage`, `plot`, `seed` and `times`: the moments that are shown side by side.
fn jobs(birds: &str, options: &Options) -> Result<()> {
    let jobs = options.0.get("jobs").context("there is no list of jobs")?;
    let jobs: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(jobs)?)?;
    let all: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(birds)?)?;
    let directory = Path::new(birds).parent().unwrap_or(Path::new("."));
    let render = |job: &Value| -> Result<()> {
        let numbers = match &job["bird"] {
            Value::Array(numbers) => numbers.iter().filter_map(Value::as_u64).collect(),
            number => Vec::from_iter(number.as_u64()),
        };
        let read = |number: &u64| -> Result<Bird> {
            let mut known = all[*number as usize].clone();
            let pixels = image::open(directory.join(known["file"].as_str().unwrap_or_default()))?;
            // Either the same for all, or for each bird by its number.
            for known_of in [&job["known"], &job["each"][number.to_string()]] {
                for (name, value) in known_of.as_object().into_iter().flatten() {
                    known[name] = value.clone();
                }
            }
            let bird = Bird::new(pixels.into_rgba8(), serde_json::from_value(known)?);
            bird.context("nothing can be seen")
        };
        let birds: Vec<Bird> = numbers.iter().map(read).collect::<Result<_>>()?;
        let skins: Vec<Skin> = birds.iter().map(skin).collect();
        let choice = Choice {
            stage: job["stage"].as_str().map(stage).transpose()?,
            size: [900, 600],
            seconds: 12.0,
            seed: job["seed"].as_u64().unwrap_or(1),
            moves: Moves::default(),
            plot: match job["plot"].as_str() {
                Some("rest") => Plot::Rest,
                _ => Plot::Roam,
            },
        };
        let scene = Scene::new(&birds, &skins, &choice);
        let stickers = Stickers::new(&scene, &birds, &skins);
        let mut background = background(&scene)?;
        stickers.paint(&mut background, &[scene.wires()], &skins, None);
        let front = front(&scene, &background);
        let times = job["times"].as_array().context("a job has no times")?;
        let times = Vec::from_iter(times.iter().filter_map(|time| Some(time.as_f64()? as f32)));
        let is_whole = birds.len() > 1;
        let wide = if is_whole { 450 } else { 300 };
        let mut strip = RgbaImage::new(times.len() as u32 * (wide + 6), 306);
        for (k, time) in times.iter().enumerate() {
            let mut frame = background.clone();
            stickers.paint(
                &mut frame,
                &scene.layers(*time, &skins),
                &skins,
                front.as_ref(),
            );
            if is_whole {
                let small = resize(&frame, wide, 300, FilterType::Triangle);
                overlay(&mut strip, &small, k as i64 * i64::from(wide + 6), 0);
                continue;
            }
            let Some(shown) = scene.at(*time, &skins).first().copied() else {
                continue;
            };
            let side = job["side"].as_u64().unwrap_or(420) as u32;
            let middle = shown.to_canvas(Point::default());
            let left = (middle.x - side as f32 / 2.0).clamp(0.0, (900 - side) as f32) as u32;
            let top = (middle.y - side as f32 / 2.0).clamp(0.0, (600 - side) as f32) as u32;
            let part = image::imageops::crop_imm(&frame, left, top, side, side).to_image();
            let small = resize(&part, 300, 300, FilterType::Triangle);
            overlay(&mut strip, &small, k as i64 * 306, 0);
        }
        let out = job["out"].as_str().context("a job has no name")?;
        DynamicImage::ImageRgba8(strip).into_rgb8().save(out)?;
        Ok(())
    };
    jobs.par_iter().try_for_each(render)
}

fn stage(wanted: &str) -> Result<Scenery> {
    let name = |scenery: &Scenery| format!("{scenery:?}").to_lowercase();
    let found = Scenery::ALL.iter().find(|one| name(one) == wanted);
    found
        .copied()
        .with_context(|| format!("there is no stage `{wanted}`"))
}

fn stacked((above, below): (&RgbaImage, &RgbaImage)) -> RgbaImage {
    const GAP: u32 = 8;
    let (width, height) = above.dimensions();
    let mut both = RgbaImage::from_pixel(width, 2 * height + GAP, Rgba([255; 4]));
    overlay(&mut both, above, 0, 0);
    overlay(&mut both, below, 0, (height + GAP).into());
    both
}

/// All frames of a scene. `by_hand` are the answers that are used as if a model had given them.
fn film(birds: &str, options: &Options, by_hand: &str, delay: f32) -> Result<Vec<RgbaImage>> {
    let birds = read(Path::new(birds), options, by_hand)?;
    let skins: Vec<Skin> = birds.par_iter().map(skin).collect();
    let name = |scenery: &Scenery| format!("{scenery:?}").to_lowercase();
    let stage = options.0.get("stage").map(|wanted| stage(wanted));
    let size: String = options.get("size", "840x560".into());
    let (width, height) = size.split_once('x').context("a size is like 840x560")?;
    let choice = Choice {
        stage: stage.transpose()?,
        size: [width.parse()?, height.parse()?],
        seconds: options.get("seconds", 12.0),
        seed: options.get("seed", 1),
        moves: Moves::default(),
        plot: match options.0.get("plot").map(String::as_str) {
            Some("rest") => Plot::Rest,
            _ => Plot::Roam,
        },
    };
    let start = Instant::now();
    let scene = Scene::new(&birds, &skins, &choice);
    let planned = start.elapsed();
    let stickers = Stickers::new(&scene, &birds, &skins);
    let mut background = background(&scene)?;
    stickers.paint(&mut background, &[scene.wires()], &skins, None);
    let front = front(&scene, &background);

    let count = (choice.seconds * 100.0 / delay).round() as usize;
    let time = |k: usize| choice.seconds * k as f32 / count as f32;
    let start = Instant::now();
    let layers = Vec::from_iter((0..count).map(|k| scene.layers(time(k), &skins)));
    let meshes = start.elapsed().as_secs_f32() * 1e3 / count as f32;
    let start = Instant::now();
    let frame = |layers: &Vec<_>| {
        let mut frame = background.clone();
        stickers.paint(&mut frame, layers, &skins, front.as_ref());
        frame
    };
    let frames: Vec<RgbaImage> = layers.par_iter().map(frame).collect();
    let painted = start.elapsed().as_secs_f32() * 1e3 / count as f32;
    let roles = Vec::from_iter(scene.actors.iter().map(|actor| (actor.bird, actor.role)));
    println!(
        "{} with {roles:?}, without {:?}: {planned:.0?} for the plan, {meshes:.2} ms for the meshes of a frame, \
         {painted:.1} ms for painting it here",
        name(&scene.stage.scenery),
        scene.left_out,
    );

    Ok(frames)
}

fn read(file: &Path, options: &Options, by_hand: &str) -> Result<Vec<Bird>> {
    let all: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(file)?)?;
    let numbers: Vec<usize> = match options.0.get("which") {
        Some(which) => which.split(',').map(str::parse).collect::<Result<_, _>>()?,
        None => (0..all.len()).collect(),
    };
    let directory = file.parent().unwrap_or(Path::new("."));
    let read = |number: &usize| {
        let bird = all.get(*number).context("there is no such bird")?;
        let file = bird["file"].as_str().context("a bird has no file")?;
        let pixels = image::open(directory.join(file))?.into_rgba8();
        let mut bird = bird.clone();
        // What somebody has entered by hand, as if a model had said it.
        for name in by_hand.split(',').filter(|name| !name.is_empty()) {
            let value = bird["by_hand"][name].clone();
            if !value.is_null() {
                bird[name] = value;
            }
        }
        let about: About = serde_json::from_value(bird)?;
        Bird::new(pixels, about).with_context(|| format!("nothing can be seen in {file}"))
    };
    numbers.iter().map(read).collect()
}

fn background(scene: &Scene) -> Result<RgbaImage> {
    let picture = image::load_from_memory(scene.stage.scenery.file())?;
    // The focus isn't used for a part.
    let backdrop = Backdrop::new(picture.into_rgb8(), Point::default());
    Ok(backdrop.part(scene.part, scene.size))
}

/// Some frames side by side, with the first one again at the end.
fn sheet(frames: &[RgbaImage], every: f32) -> DynamicImage {
    const COLUMNS: u32 = 4;
    const GAP: u32 = 6;
    let count = (frames.len() as f32 / every).ceil().max(1.0) as u32;
    let (width, height) = (frames[0].width() / 2, frames[0].height() / 2);
    let rows = count.div_ceil(COLUMNS);
    let mut sheet = RgbaImage::from_pixel(
        COLUMNS * (width + GAP),
        rows * (height + GAP),
        Rgba([255; 4]),
    );
    for k in 0..count {
        let frame = &frames[((k as f32 * every) as usize).min(frames.len() - 1)];
        let small = resize(frame, width, height, FilterType::Triangle);
        let (x, y) = (k % COLUMNS * (width + GAP), k / COLUMNS * (height + GAP));
        overlay(&mut sheet, &small, x.into(), y.into());
    }
    DynamicImage::ImageRgba8(sheet).into_rgb8().into()
}
