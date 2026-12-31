//! Animates cutouts: a GIF, or contact sheets for judging a change.
//!
//! cargo run --profile fast -p beaker-animation --example animate -- WHAT OUT BIRDS [OPTION=VALUE ...]
//!
//! WHAT is one of
//! - `collage`: a GIF of a collage in which the birds move. `layout=ring` chooses the layout.
//! - `grid`: a GIF with the birds side by side.
//! - `rigs`: the joints that were found, and which parts of the bird follow the head, the tail and the feet.
//! - `poses`: each bird in a row of extreme poses.
//! - `frames`: some frames of the loop of each bird.
//! - `speed`: how long each step takes for a bird on average. OUT is not used.
//!
//! BIRDS is a file like the `birds.json` of the example of `beaker-collage`: a list of objects with a `file` and the
//! fields of `About`. Options: `which=0,3,5`, `size=900x700`, `seconds=6`, `fps=20`, `seed=1`, `columns=6`, `cell=220`,
//! `hop=0.8` and the other fields of `Moves`, `way=hinged` or `way=rigid`.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use beaker_animation::draw::Puppet;
use beaker_animation::gif::{Colors, Film};
use beaker_animation::ways::Way;
use beaker_animation::{Act, Moves, Pose, Rig, Skin};
use beaker_collage::geometry::{median, Point, Rect};
use beaker_collage::image::{self, DynamicImage, Rgba, RgbaImage};
use beaker_collage::{arrange, ground, About, Bird, Finish, Layout, Place, Style};
use rayon::prelude::*;
use serde_json::Value;

struct Options(BTreeMap<String, String>);

impl Options {
    fn get<T: std::str::FromStr>(&self, name: &str, otherwise: T) -> T {
        self.0
            .get(name)
            .and_then(|text| text.parse().ok())
            .unwrap_or(otherwise)
    }

    fn moves(&self) -> Moves {
        let of = Moves::default();
        Moves {
            look: self.get("look", of.look),
            blink: self.get("blink", of.blink),
            tail: self.get("tail", of.tail),
            breathe: self.get("breathe", of.breathe),
            hop: self.get("hop", of.hop),
            wings: self.get("wings", of.wings),
        }
    }

    fn way(&self) -> Way {
        match self.0.get("way").map(String::as_str) {
            Some("hinged") => Way::Hinged,
            Some("rigid") => Way::Rigid,
            _ => Way::Blended,
        }
    }
}

const GROUND: Rgba<u8> = Rgba([226, 230, 224, 255]);

fn main() -> Result<()> {
    let args = Vec::from_iter(std::env::args().skip(1));
    let [what, out, birds, rest @ ..] = &args[..] else {
        anyhow::bail!(
            "usage: animate collage|grid|rigs|poses|frames|speed OUT BIRDS [OPTION=VALUE ...]"
        );
    };
    let pairs = rest.iter().filter_map(|pair| pair.split_once('='));
    let options = Options(pairs.map(|(a, b)| (a.to_owned(), b.to_owned())).collect());
    let birds = read(Path::new(birds), options.0.get("which"))?;
    match what.as_str() {
        "collage" => collage(out, &birds, &options),
        "grid" => grid(out, &birds, &options),
        "rigs" => rigs(out, &birds, &options),
        "speed" => speed(&birds),
        "poses" | "frames" => sheet(out, &birds, &options, what == "frames"),
        _ => anyhow::bail!("there is no `{what}`"),
    }
}

fn read(file: &Path, which: Option<&String>) -> Result<Vec<Bird>> {
    let all: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(file)?)?;
    let numbers: Vec<usize> = match which {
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

fn speed(birds: &[Bird]) -> Result<()> {
    let time = |what: &str, step: &mut dyn FnMut()| {
        let start = Instant::now();
        step();
        let each = start.elapsed().as_secs_f64() * 1e3 / birds.len() as f64;
        println!("{what}: {each:.3} ms");
    };
    let mut rigs = Vec::new();
    time("joints", &mut || rigs = birds.iter().map(Rig::of).collect());
    let mut skins = Vec::new();
    time("mesh and weights", &mut || {
        let area = |bird: &Bird| {
            Place::new(0, Point::default(), 1.0)
                .bounds(bird)
                .grown(0.12)
        };
        let new = |(bird, rig): (&Bird, &Rig)| Skin::new(bird, rig.clone(), &area(bird));
        skins = birds.iter().zip(&rigs).map(new).collect();
    });
    let pose = Pose {
        nod: 10.0,
        turn: 10.0,
        blink: 0.5,
        tail: 5.0,
        breath: 0.01,
        ..Pose::default()
    };
    let mut sum = 0.0;
    time("100 poses", &mut || {
        for skin in &skins {
            sum += (0..100).map(|_| skin.bent(&pose)[0].x).sum::<f32>();
        }
    });
    let vertices: usize = skins.iter().map(|skin| skin.rest.len()).sum();
    let triangles: usize = skins.iter().map(|skin| skin.triangles.len()).sum();
    println!(
        "{} vertices and {} triangles on average ({sum:.1})",
        vertices / skins.len(),
        triangles / skins.len()
    );
    Ok(())
}

/// A bird that fits into a cell with some room to move.
fn in_cell(bird: &Bird, cell: f32, corner: Point) -> Place {
    let bounds = Place::new(0, Point::default(), 1.0).bounds(bird);
    let size = 0.80 * cell / bounds.size().x.max(bounds.size().y);
    let middle = corner + Point::new(cell, cell * 1.06) / 2.0;
    Place::new(0, middle - bounds.center() * size, size)
}

fn finish(options: &Options) -> Finish {
    if options.get("border", 1) == 1 {
        Finish::default()
    } else {
        Finish::PLAIN
    }
}

fn sheet(out: &str, birds: &[Bird], options: &Options, is_act: bool) -> Result<()> {
    let cell: u32 = options.get("cell", 200);
    let pose = |change: fn(&mut Pose)| {
        let mut pose = Pose::default();
        change(&mut pose);
        pose
    };
    let extremes = [
        pose(|_| {}),
        pose(|p| p.nod = -16.0),
        pose(|p| p.nod = 18.0),
        pose(|p| p.turn = -16.0),
        pose(|p| p.turn = 22.0),
        pose(|p| p.blink = 1.0),
        pose(|p| p.tail = 14.0),
        pose(|p| (p.crouch, p.lean) = (0.07, 4.0)),
        pose(|p| p.wings = [35.0, 25.0]),
        pose(|p| p.wings = [-30.0, -40.0]),
    ];
    let columns = if is_act {
        options.get("columns", 10)
    } else {
        extremes.len()
    };
    let rows = birds.par_iter().enumerate().map(|(row, bird)| {
        let mut canvas = RgbaImage::from_pixel(cell * columns as u32, cell, GROUND);
        let rig = Rig::of(bird);
        let seconds = options.get("seconds", 6.0);
        let act = Act::new(
            &rig,
            options.moves(),
            seconds,
            options.get("seed", 1) + row as u64,
        );
        let place = in_cell(bird, cell as f32, Point::default());
        let mut puppet = Puppet::new(bird, rig, place, place.size, &finish(options));
        for column in 0..columns {
            let time = seconds * column as f32 / columns as f32;
            let pose = if is_act {
                act.pose(time)
            } else {
                extremes[column]
            };
            puppet.place.at = place.at + Point::new((column as u32 * cell) as f32, 0.0);
            puppet.draw_as(&mut canvas, &pose, options.way());
        }
        canvas
    });
    let rows = Vec::from_par_iter(rows);
    let mut canvas = RgbaImage::new(cell * columns as u32, cell * birds.len() as u32);
    for (row, strip) in rows.iter().enumerate() {
        image::imageops::replace(&mut canvas, strip, 0, i64::from(cell) * row as i64);
    }
    Ok(DynamicImage::from(canvas).into_rgb8().save(out)?)
}

/// Red follows the head, green the tail, and blue is held by the feet.
fn rigs(out: &str, birds: &[Bird], options: &Options) -> Result<()> {
    let (cell, columns): (u32, u32) = (options.get("cell", 220), options.get("columns", 8));
    let rows = (birds.len() as u32).div_ceil(columns);
    let mut canvas = RgbaImage::from_pixel(cell * columns, cell * rows, GROUND);
    for (k, bird) in birds.iter().enumerate() {
        let corner = Point::new(
            (k as u32 % columns * cell) as f32,
            (k as u32 / columns * cell) as f32,
        );
        let rig = Rig::of(bird);
        let place = in_cell(bird, cell as f32, corner);
        let puppet = Puppet::new(bird, rig.clone(), place, place.size, &Finish::PLAIN);
        puppet.draw(&mut canvas, &Pose::default());
        let frame = place.frame();
        for (p, [head, tail, carried]) in puppet.skin.shares() {
            if bird.outline.distance(p) < 0.0 {
                let color = [head, tail, 1.0 - carried].map(|share| (255.0 * share) as u8);
                if color.iter().any(|value| *value > 12) {
                    dot(
                        &mut canvas,
                        frame.to_canvas(p),
                        1.2,
                        Rgba([color[0], color[1], color[2], 255]),
                    );
                }
            }
        }
        let black = Rgba([0, 0, 0, 255]);
        let mut line = |from: Point, to: Point, color: Rgba<u8>| {
            let (from, to) = (frame.to_canvas(from), frame.to_canvas(to));
            for step in 0..=60 {
                dot(
                    &mut canvas,
                    from + (to - from) * (step as f32 / 60.0),
                    0.9,
                    color,
                );
            }
            dot(&mut canvas, from, 3.0, black);
        };
        if let Some(head) = &rig.head {
            line(head.neck, head.middle, Rgba([255, 255, 0, 255]));
            line(rig.body, head.neck, Rgba([255, 255, 255, 255]));
        }
        if let Some(tail) = &rig.tail {
            line(rig.body, tail.from, Rgba([255, 255, 255, 255]));
            line(tail.from, tail.to, Rgba([0, 255, 0, 255]));
        }
        for leg in &rig.legs {
            line(leg.from, leg.to, Rgba([0, 200, 255, 255]));
        }
    }
    Ok(DynamicImage::from(canvas).into_rgb8().save(out)?)
}

fn dot(canvas: &mut RgbaImage, at: Point, radius: f32, color: Rgba<u8>) {
    let area = Rect::around([at]).grown(radius);
    for y in area.top.max(0.0) as u32..=area.bottom.max(0.0) as u32 {
        for x in area.left.max(0.0) as u32..=area.right.max(0.0) as u32 {
            if (Point::new(x as f32 + 0.5, y as f32 + 0.5) - at).length() <= radius {
                if let Some(pixel) = canvas.get_pixel_mut_checked(x, y) {
                    *pixel = color;
                }
            }
        }
    }
}

fn grid(out: &str, birds: &[Bird], options: &Options) -> Result<()> {
    let (cell, columns): (u32, u32) = (options.get("cell", 220), options.get("columns", 6));
    let columns = columns.min(birds.len() as u32);
    let rows = (birds.len() as u32).div_ceil(columns);
    let below = RgbaImage::from_pixel(cell * columns, cell * rows, GROUND);
    let puppets = birds.par_iter().enumerate().map(|(k, bird)| {
        let k = k as u32;
        let corner = Point::new((k % columns * cell) as f32, (k / columns * cell) as f32);
        let place = in_cell(bird, cell as f32, corner);
        Puppet::new(bird, Rig::of(bird), place, place.size, &finish(options))
    });
    film(out, &below, None, &Vec::from_par_iter(puppets), options)
}

fn collage(out: &str, birds: &[Bird], options: &Options) -> Result<()> {
    let size: String = options.get("size", "900x700".to_owned());
    let (width, height) = size.split_once('x').context("size=WIDTHxHEIGHT")?;
    let size = [width.parse()?, height.parse()?];
    let name: String = options.get("layout", "ring".to_owned());
    let layout = Layout::ALL.into_iter().find(|layout| layout.name() == name);
    let style = Style::of(layout.context("there is no such layout")?);
    let style = Style {
        seed: options.get("seed", 1),
        spacing: options.get("spacing", style.spacing),
        ..style
    };
    let found = arrange(birds, size, &style, &|_| true)?;
    let shown = Vec::from_iter(found.places.iter().map(|place| &birds[place.bird]));
    let finish = Finish {
        ground: Some(ground::pale(&shown)),
        ..finish(options)
    };
    let [r, g, b] = finish.ground.unwrap_or_default();
    let mut below = RgbaImage::from_pixel(found.size[0], found.size[1], Rgba([r, g, b, 255]));
    found.setting.draw_below(&mut below, &finish);
    let mut above = RgbaImage::new(found.size[0], found.size[1]);
    found.setting.draw_above(&mut above, &finish);
    let typical = median(found.places.iter().map(|place| place.size)).unwrap_or(1.0);
    let puppets = found.places.par_iter().map(|place| {
        let bird = &birds[place.bird];
        Puppet::new(bird, Rig::of(bird), *place, typical, &finish)
    });
    film(
        out,
        &below,
        Some(&above),
        &Vec::from_par_iter(puppets),
        options,
    )
}

fn film(
    out: &str,
    below: &RgbaImage,
    above: Option<&RgbaImage>,
    puppets: &[Puppet],
    options: &Options,
) -> Result<()> {
    let start = Instant::now();
    let seconds: f32 = options.get("seconds", 6.0);
    let delay = (100.0 / options.get("fps", 20.0_f32)).round() as u16;
    let count = (seconds * 100.0 / f32::from(delay)).round() as usize;
    let seed: u64 = options.get("seed", 1);
    let acts = puppets.iter().enumerate().map(|(k, puppet)| {
        Act::new(
            &puppet.skin.rig,
            options.moves(),
            seconds,
            seed * 1000 + k as u64,
        )
    });
    let acts = Vec::from_iter(acts);
    let frame = |number: usize| {
        let mut canvas = below.clone();
        for (puppet, act) in puppets.iter().zip(&acts) {
            let time = seconds * number as f32 / count as f32;
            puppet.draw_as(&mut canvas, &act.pose(time), options.way());
        }
        if let Some(above) = above {
            image::imageops::overlay(&mut canvas, above, 0, 0);
        }
        canvas
    };
    let some = Vec::from_iter([0, count / 3, 2 * count / 3].map(frame));
    let size = [below.width(), below.height()];
    let mut film = Film::new(
        BufWriter::new(File::create(out)?),
        size,
        delay,
        Colors::of(&some),
    )?;
    let mut drawing = std::time::Duration::ZERO;
    let numbers = Vec::from_iter(0..count);
    for numbers in numbers.chunks(rayon::current_num_threads()) {
        let start = Instant::now();
        let frames = Vec::from_par_iter(numbers.par_iter().map(|&number| frame(number)));
        drawing += start.elapsed();
        for frame in &frames {
            film.add(frame)?;
        }
    }
    film.finish()?;
    let bytes = std::fs::metadata(out)?.len();
    println!(
        "{count} frames of {} x {} with {} birds: {:.1} s, {:.1} s of them for drawing, {:.2} MB",
        size[0],
        size[1],
        puppets.len(),
        start.elapsed().as_secs_f64(),
        drawing.as_secs_f64(),
        bytes as f64 / 1e6
    );
    Ok(())
}
