//! Draws a layout with your birds or made-up ones, and prints how long each step took.
//!
//! cargo run --release --example collage -- out.jpg ring 16 [style.json] [directory with birds.json]
//!
//! `birds.json` is a list of objects with a `file` and the fields of `About`. `style.json` has the
//! fields of `Style` that should differ from the defaults.

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use beaker_collage::image::{self, DynamicImage, Rgba, RgbaImage};
use beaker_collage::{arrange, draw, ground, made_up, About, Arrangement, Bird, Finish, Style};
use serde_json::Value;

fn main() -> Result<()> {
    let args = Vec::from_iter(std::env::args().skip(1));
    let [out, layout, count, rest @ ..] = &args[..] else {
        anyhow::bail!("usage: collage OUT LAYOUT COUNT [STYLE.json] [BIRDS]");
    };
    let mut style =
        serde_json::to_value(Style::of(serde_json::from_value(layout.as_str().into())?))?;
    let mut size = [1800, 1200];
    if let Some(changes) = rest.first() {
        let changes: Value = serde_json::from_str(changes).context("the style is not JSON")?;
        for (key, value) in changes.as_object().context("the style is not an object")? {
            match key.as_str() {
                "size" => size = serde_json::from_value(value.clone())?,
                _ => style[key] = value.clone(),
            }
        }
    }
    let style: Style = serde_json::from_value(style)?;
    let start = Instant::now();
    let time = |what: &str, start: Instant| {
        println!("{what}: {:.1} ms", start.elapsed().as_secs_f64() * 1e3);
    };
    let birds = match rest.get(1) {
        Some(directory) => read(Path::new(directory), count)?,
        None => made_up::birds(count.parse()?),
    };
    time("birds", start);
    let start = Instant::now();
    let found = arrange(&birds, size, &style, &|_| true)?;
    time("arrange", start);
    let start = Instant::now();
    let shown = Vec::from_iter(found.places.iter().map(|place| &birds[place.bird]));
    let [r, g, b] = ground::pale(&shown);
    time("ground", start);
    let start = Instant::now();
    let mut canvas = RgbaImage::from_pixel(found.size[0], found.size[1], Rgba([r, g, b, 255]));
    draw(&mut canvas, &birds, &found.places, &Finish::default());
    time("draw", start);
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

/// The first birds in a directory, or those with these numbers, such as "3,8,12".
fn read(directory: &Path, which: &str) -> Result<Vec<Bird>> {
    let text = std::fs::read_to_string(directory.join("birds.json"))?;
    let all: Vec<Value> = serde_json::from_str(&text)?;
    let numbers: Vec<usize> = match which.parse() {
        Ok(count) => (0..all.len().min(count)).collect(),
        Err(_) => which.split(',').map(str::parse).collect::<Result<_, _>>()?,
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
