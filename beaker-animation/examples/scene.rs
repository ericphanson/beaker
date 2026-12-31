//! Lets cutouts move through a scene: a GIF, and a contact sheet with some of its frames.
//!
//! cargo run --profile fast -p beaker-animation --example scene -- OUT BIRDS [OPTION=VALUE ...]
//!
//! OUT is the name of the GIF. The sheet gets the same name with `.jpg`. BIRDS is the `birds.json` of the example `birds` of
//! `beaker`. Options: `which=0,3,5` for some of the birds, `stage=sea`, `plot=rest`, `size=840x560`, `seconds=12`, `fps=25`,
//! `seed=1`, `every=1.0`, `from=4` and `to=6` for the seconds between the frames of the sheet and for a part of the loop, and
//! `gif=0` for only the sheet.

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
    // The delays of a GIF are hundredths of a second.
    let delay = (100.0 / options.get("fps", 25.0_f32)).round();
    let frames = film(birds, &options, delay)?;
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

fn stage(wanted: &str) -> Result<Scenery> {
    let name = |scenery: &Scenery| format!("{scenery:?}").to_lowercase();
    let found = Scenery::ALL.iter().find(|one| name(one) == wanted);
    found
        .copied()
        .with_context(|| format!("there is no stage `{wanted}`"))
}

/// All frames of a scene.
fn film(birds: &str, options: &Options, delay: f32) -> Result<Vec<RgbaImage>> {
    let birds = read(Path::new(birds), options)?;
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

fn read(file: &Path, options: &Options) -> Result<Vec<Bird>> {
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
        let about: About = serde_json::from_value(bird.clone())?;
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
