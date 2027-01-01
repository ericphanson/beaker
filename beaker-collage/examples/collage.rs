//! Draws a layout with your birds or made-up ones, and prints how long each step took.
//!
//! cargo run --release --example collage -- out.jpg ring 16 [STYLE] [directory with birds.json]
//!
//! `birds.json` is a list of objects with a `file` and the fields of `About`. STYLE is JSON with the
//! fields of `Style` that should differ from the defaults, such as `{"layout": {"shape": {"text": "2026"}}}`.
//! `"print": {"technique": "spiral"}` prints the result. Instead of a layout, there can be a pattern, such as
//! `rosette`, for which STYLE has `size` and the fields of `Choices`. `"background": "sea"` puts a picture behind the birds, and
//! `"decorations": ["reeds"]` something around them. A number in place of the names is a seed, and the names suit the birds.

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use beaker_collage::image::{self, DynamicImage};
use beaker_collage::pattern::{Choices, Drawn, Pattern};
use beaker_collage::print::{self, Print, Scene, INKS};
use beaker_collage::{
    arrange, backdrop, decor, ground, made_up, About, Arrangement, Bird, Decoration, Finish,
    Layout, Scenery, Style,
};
use serde_json::{json, Value};

fn main() -> Result<()> {
    let args = Vec::from_iter(std::env::args().skip(1));
    let [out, layout, count, rest @ ..] = &args[..] else {
        anyhow::bail!("usage: collage OUT LAYOUT COUNT [STYLE.json] [BIRDS]");
    };
    let changes = rest.first().map_or("{}", String::as_str);
    let changes: Value = serde_json::from_str(changes).context("the style is not JSON")?;
    if let Some(pattern) = Pattern::ALL
        .into_iter()
        .find(|known| known.name() == layout)
    {
        let birds = birds(rest.get(1), count)?;
        let start = Instant::now();
        let size = json!([1800, 1200]);
        let size = serde_json::from_value(changes.get("size").cloned().unwrap_or(size))?;
        let choices: Choices = serde_json::from_value(changes)?;
        let Drawn { picture, birds, .. } = pattern.picture(&birds, size, &choices, &|_| true)?;
        println!("birds {birds:?}");
        println!("{layout}: {:.1} ms", start.elapsed().as_secs_f64() * 1e3);
        DynamicImage::from(picture).into_rgb8().save(out)?;
        return Ok(());
    }
    let mut layouts = Layout::ALL.into_iter();
    let named = layouts.find(|known| known.name() == layout);
    let mut layout = named.context("there is no such layout")?;
    let mut size = [1800, 1200];
    if let Some(changed) = changes.get("layout") {
        layout = serde_json::from_value(changed.clone())?;
    }
    let mut style = serde_json::to_value(Style::of(layout))?;
    {
        for (key, value) in changes.as_object().context("the style is not an object")? {
            match key.as_str() {
                "size" => size = serde_json::from_value(value.clone())?,
                "print" | "decorations" | "background" => {}
                _ => style[key] = value.clone(),
            }
        }
    }
    let style: Style = serde_json::from_value(style)?;
    let start = Instant::now();
    let time = |what: &str, start: Instant| {
        println!("{what}: {:.1} ms", start.elapsed().as_secs_f64() * 1e3);
    };
    let mut birds = birds(rest.get(1), count)?;
    if style.layout == Layout::Branch {
        birds = birds.into_iter().map(Bird::without_loose_pieces).collect();
    }
    time("birds", start);
    let start = Instant::now();
    let mut found = arrange(&birds, size, &style, &|_| true)?;
    time("arrange", start);
    let start = Instant::now();
    let count = birds.len();
    let background = changes.get("background").cloned();
    let scenery = background
        .map(serde_json::from_value::<Scenery>)
        .transpose()?;
    let scenery = scenery.or_else(|| {
        let is_branch = style.layout == Layout::Branch;
        is_branch.then(|| backdrop::behind_boughs(&Vec::from_iter(&birds), style.seed))
    });
    found.plant(&mut birds, |plant| {
        let picture = image::load_from_memory(plant.file());
        let picture = picture.expect("the file is part of beaker");
        Some(plant.cutout(picture.into_rgba8()))
    });
    // A number is the seed for decorations that suit the birds.
    let (decorations, are_some) = match changes.get("decorations") {
        Some(Value::Number(seed)) => {
            let all = Vec::from_iter(&birds);
            let seed = seed.as_u64().context("a seed is a whole number")?;
            (decor::some(&all, scenery, &[], seed), true)
        }
        Some(named) => (serde_json::from_value(named.clone())?, false),
        None => (Vec::<Decoration>::new(), false),
    };
    let cutouts = decorations.iter().map(|decoration| {
        let picture = image::load_from_memory(decoration.file());
        let picture = picture.expect("the file is part of beaker").into_rgba8();
        (*decoration, decoration.cutout(picture))
    });
    let end_of_sky = scenery.map(|scenery| scenery.end_of_sky(found.size));
    let there = decor::decorate(cutouts, are_some, &mut birds, &mut found, end_of_sky);
    println!("{there:?} of {decorations:?}");
    time("decorate", start);
    if let Some(changes) = changes.get("print") {
        let start = Instant::now();
        let times = size[0] as f32 / found.size[0] as f32;
        let scene = Scene::of(&found.scaled(times), &birds);
        time("scene", start);
        let technique = serde_json::from_value(changes["technique"].clone())?;
        let mut print = serde_json::to_value(Print::of(technique))?;
        for (key, value) in changes.as_object().context("the print is not an object")? {
            print[key] = value.clone();
        }
        let start = Instant::now();
        let printed = print::print(&scene, &serde_json::from_value(print)?, &|_, _| true)?;
        time("print", start);
        if let Some(svg) = printed.svg() {
            std::fs::write(Path::new(out).with_extension("svg"), svg)?;
        }
        let name = |ink: &[u8; 3]| {
            INKS.iter()
                .find(|(_, color)| color == ink)
                .map(|(name, _)| *name)
        };
        println!(
            "inks {:?}, paper {:?}",
            Vec::from_iter(printed.inks.iter().map(name)),
            printed.paper
        );
        printed.picture.save(out)?;
        return Ok(());
    }
    let start = Instant::now();
    let shown = Vec::from_iter(birds[..count].iter());
    let picture = scenery.map(|scenery| {
        let picture = image::load_from_memory(scenery.file())?;
        anyhow::Ok(scenery.backdrop(picture.into_rgb8()))
    });
    let picture = picture.transpose()?;
    let finish = match &picture {
        Some(picture) => Finish {
            ground: Some(picture.color()),
            ..Finish::of(&style.layout, true)
        },
        None => Finish {
            ground: Some(ground::pale(&shown)),
            ..Finish::of(&style.layout, false)
        },
    };
    time("ground", start);
    let start = Instant::now();
    let canvas = match &picture {
        Some(picture) => found.picture_on(picture.canvas(found.size), &birds, &finish, |_| {}),
        None => found.picture(&birds, &finish),
    };
    time("draw", start);
    println!("{:?}", found.setting.dials.to_string());
    println!("{}", quality(&birds, &found));
    DynamicImage::from(canvas).into_rgb8().save(out)?;
    Ok(())
}

/// How much of the canvas the birds cover, and how much their sizes differ.
fn quality(birds: &[Bird], found: &Arrangement) -> String {
    let [width, height] = found.size;
    let area = |bird: &Bird| {
        let opacity = bird.pixels.pixels().map(|p| f64::from(p.0[3]) / 255.0);
        opacity.sum::<f64>() / f64::from(bird.unit * bird.unit)
    };
    let covered = found
        .places
        .iter()
        .map(|place| area(&birds[place.bird]) * f64::from(place.size * place.size));
    let covered = covered.sum::<f64>() / f64::from(width * height);
    let sizes = found.places.iter().map(|place| place.size);
    let (least, most) = sizes.fold((f32::INFINITY, 0.0_f32), |(least, most), size| {
        (least.min(size), most.max(size))
    });
    format!(
        "{width} x {height}, {:.1}% covered, sizes {least:.0} to {most:.0}, left out {:?}, flawed {:?}",
        100.0 * covered, found.left_out, found.flawed
    )
}

fn birds(directory: Option<&String>, which: &str) -> Result<Vec<Bird>> {
    match directory {
        Some(directory) => read(Path::new(directory), which),
        None => Ok(made_up::birds(which.parse()?)),
    }
}

/// The first birds in a directory, or those with these numbers, such as "3,8,12" or "3,".
fn read(directory: &Path, which: &str) -> Result<Vec<Bird>> {
    let text = std::fs::read_to_string(directory.join("birds.json"))?;
    let all: Vec<Value> = serde_json::from_str(&text)?;
    let numbers: Vec<usize> = match which.parse() {
        Ok(count) => (0..all.len().min(count)).collect(),
        Err(_) => {
            let numbers = which.split(',').filter(|number| !number.is_empty());
            numbers.map(str::parse).collect::<Result<_, _>>()?
        }
    };
    let read = |number: usize| {
        let bird = all.get(number).context("there is no such bird")?;
        let file = bird["file"].as_str().context("a bird has no file")?;
        let pixels = image::open(directory.join(file))?.into_rgba8();
        let about: About = serde_json::from_value(bird.clone())?;
        Bird::new(pixels, about).with_context(|| format!("nothing can be seen in {file}"))
    };
    numbers.into_iter().map(read).collect()
}
