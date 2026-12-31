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
//! - `walk`: a GIF in which each bird that can walk does so in a row of its own.
//! - `tears`: the birds in which neighbors in the mesh move far apart in an extreme pose, so that the picture between them
//!   looks torn. OUT is not used.
//! - `json`: the joints of all birds, for comparing them with labels.
//! - `speed`: how long each step takes for a bird on average. OUT is not used.
//!
//! BIRDS is a file like the `birds.json` of the example of `beaker-collage`: a list of objects with a `file` and the
//! fields of `About`. Options: `which=0,3,5`, `size=900x700`, `seconds=6`, `fps=20`, `seed=1`, `columns=6`, `cell=220`,
//! `poses=0,8,9`, `hop=0.8` and the other fields of `Moves`, and `joints=0` to use only the outline.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use beaker_animation::clip::Made;
use beaker_animation::draw::Puppet;
use beaker_animation::gif::{Colors, Film};
use beaker_animation::{Act, Clip, Moves, Pose, Rig, Skin};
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
            nod: self.get("nod", of.nod),
            look: self.get("look", of.look),
            blink: self.get("blink", of.blink),
            tail: self.get("tail", of.tail),
            breathe: self.get("breathe", of.breathe),
            hop: self.get("hop", of.hop),
            wings: self.get("wings", of.wings),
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
    let birds = read(Path::new(birds), &options)?;
    match what.as_str() {
        "collage" => collage(out, &birds, &options),
        "grid" => grid(out, &birds, &options),
        "rigs" => rigs(out, &birds, &options),
        "json" => json(out, &birds),
        "tears" => tears(&birds),
        "speed" => speed(&birds),
        "leaks" => leaks(&birds),
        "tilts" => tilts(&birds, &options),
        "walk" => walk(out, &birds, &options),
        "poses" | "frames" => sheet(out, &birds, &options, what == "frames"),
        _ => anyhow::bail!("there is no `{what}`"),
    }
}

fn read(file: &Path, options: &Options) -> Result<Vec<Bird>> {
    let which = options.0.get("which");
    let with_joints = options.get("joints", 1) == 1;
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
        let mut about: About = serde_json::from_value(bird.clone())?;
        about.joints = about.joints.filter(|_| with_joints);
        if let Some(map) = bird["parts"]["map"].as_str() {
            let map = image::open(directory.join(map))?.into_luma8();
            about.parts = Some(std::sync::Arc::new(beaker_collage::Parts {
                width: map.width() as usize,
                height: map.height() as usize,
                of: map.into_raw(),
            }));
        }
        Bird::new(pixels, about).with_context(|| format!("nothing can be seen in {file}"))
    };
    numbers.iter().map(read).collect()
}

/// Two neighbors in the mesh of a bird, which are at most 0.06 units apart, should not move farther apart than this.
const TORN: f32 = 0.08;

fn tears(birds: &[Bird]) -> Result<()> {
    let worst = |bird: &Bird| {
        let area = Place::new(0, Point::default(), 1.0)
            .bounds(bird)
            .grown(0.12);
        let skin = Skin::new(bird, Rig::of(bird), &area);
        let edges = skin
            .triangles
            .iter()
            .flat_map(|&[a, b, c]| [[a, b], [b, c], [c, a]]);
        let edges = edges.map(|edge| edge.map(|k| k as usize));
        let is_in = |edge: &[usize; 2]| {
            edge.iter()
                .all(|k| bird.outline.distance(skin.rest[*k]) < 0.0)
        };
        let edges = Vec::from_iter(edges.filter(is_in));
        let mut most = (0.0, 0, Point::default());
        // The lids are meant to be stretched.
        for (number, pose) in extremes()
            .iter()
            .enumerate()
            .filter(|(_, pose)| pose.blink == 0.0)
        {
            let bent = skin.bent(pose);
            for &[a, b] in &edges {
                let more = (bent[a] - bent[b]).length() - (skin.rest[a] - skin.rest[b]).length();
                if more > most.0 {
                    most = (more, number, skin.rest[a]);
                }
            }
        }
        most
    };
    let all = Vec::from_par_iter(birds.par_iter().map(worst));
    let torn = all.iter().enumerate().filter(|(_, most)| most.0 > TORN);
    let torn = Vec::from_iter(torn);
    println!("{} of {} birds are torn:", torn.len(), all.len());
    for (k, (more, pose, at)) in torn {
        println!(
            "  {k}: {more:.2} units in pose {pose} at {:.1}, {:.1}",
            at.x, at.y
        );
    }
    Ok(())
}

/// The rigs, with positions in pixels of the cutout.
fn json(out: &str, birds: &[Bird]) -> Result<()> {
    let rig = |bird: &Bird| {
        let rig = Rig::of(bird);
        let at = |p: Point| {
            let p = p * bird.unit + bird.middle;
            serde_json::json!([p.x, p.y])
        };
        serde_json::json!({
            "neck": rig.head.map(|head| at(head.neck)),
            "tail": rig.tail.map(|tail| [at(tail.from), at(tail.to)]),
            "legs": Vec::from_iter(rig.legs.iter().map(|leg| [Some(at(leg.hip)), leg.ankle.map(at), Some(at(leg.foot))])),
            "wings": Vec::from_iter(rig.wings.iter().map(|wing| [wing.shoulder, wing.wrist, wing.tip].map(at))),
            "is_flying": rig.is_flying,
            "flaps": rig.flaps,
            "stride": Skin::new(bird, rig.clone(), &Place::new(0, Point::default(), 1.0).bounds(bird)).stride(),
        })
    };
    let rigs = Vec::from_par_iter(birds.par_iter().map(rig));
    Ok(std::fs::write(out, serde_json::to_string(&rigs)?)?)
}

/// TRIAL: how far the tail moves when the bird nods, in percent of the longer side, for each bird.
fn tilts(birds: &[Bird], options: &Options) -> Result<()> {
    for (k, bird) in birds.iter().enumerate() {
        let place = in_cell(bird, options.get("cell", 480.0), Point::default());
        let skin = Puppet::new(bird, Rig::of(bird), place, place.size, &finish(options)).skin;
        let Some(tail) = bird.about.joints.map(|joints| bird.to_units(joints.tail.at)) else { continue };
        let near = |&a: &usize, &b: &usize| (skin.rest[a] - tail).length().total_cmp(&(skin.rest[b] - tail).length());
        let near = (0..skin.rest.len()).min_by(near).unwrap_or(0);
        let bent = skin.bent(&Pose { nod: 18.0, ..Pose::default() });
        let size = Place::new(0, Point::default(), 1.0).bounds(bird).size();
        println!("{k} {:.2}", 100.0 * (bent[near] - skin.rest[near]).length() / size.x.max(size.y));
    }
    Ok(())
}

/// TRIAL: how far parts move that should not, and how far the wings beat, in percent of the longer side.
fn leaks(birds: &[Bird]) -> Result<()> {
    for bird in birds {
        let area = Place::new(0, Point::default(), 1.0).bounds(bird);
        let long = area.size().x.max(area.size().y);
        let place = in_cell(bird, 480.0, Point::default());
        let skin = Puppet::new(bird, Rig::of(bird), place, place.size, &Finish::PLAIN).skin;
        // The motion of the picture between the vertices, on points that are 0.6% of the longer side apart.
        let step = long * 0.006;
        let cell = |p: Point| ((p.x / step).round() as i32, (p.y / step).round() as i32);
        let mut points = BTreeMap::new();
        let is_layered = beaker_animation::skin::mode(bird) == 2 && !skin.rig.wings.is_empty();
        let mut rest = &skin.triangles[..];
        for (layer, count) in skin.parts.into_iter().enumerate() {
            let (own, others) = rest.split_at(count);
            rest = others;
            for t in own {
                let at = t.map(|k| skin.rest[k as usize]);
                let bounds = Rect::around(at);
                let cross = |a: Point, b: Point| a.x * b.y - a.y * b.x;
                let whole = cross(at[1] - at[0], at[2] - at[0]);
                let (from, to) = (cell(Point::new(bounds.left, bounds.top)), cell(Point::new(bounds.right, bounds.bottom)));
                for y in from.1..=to.1 {
                    for x in from.0..=to.0 {
                        let p = Point::new(x as f32, y as f32) * step;
                        let part = bird.part_at(p);
                        let wanted = if is_layered { match part { 4 => 0, 3 => 2, _ => 1 } } else { layer };
                        let u = cross(p - at[0], at[2] - at[0]) / whole;
                        let v = cross(at[1] - at[0], p - at[0]) / whole;
                        if part > 0 && layer == wanted && u >= -1e-4 && v >= -1e-4 && u + v <= 1.0001 {
                            points.insert((x, y), (part, *t, [1.0 - u - v, u, v]));
                        }
                    }
                }
            }
        }
        let moved = |pose: Pose, parts: &[u8]| {
            let bent = skin.bent(&pose);
            let own = points.values().filter(|(part, ..)| parts.contains(part));
            let by = |t: &[u32; 3], w: &[f32; 3]| (0..3).fold(Point::default(), |sum, n| sum + (bent[t[n] as usize] - skin.rest[t[n] as usize]) * w[n]);
            let mut all = Vec::from_iter(own.map(|(_, t, w)| 100.0 * by(t, w).length() / long));
            all.sort_by(f32::total_cmp);
            all.get(all.len() * 95 / 100).copied().unwrap_or(0.0)
        };
        let nod = Pose { nod: 18.0, ..Pose::default() };
        let beat = |wings| Pose { wings, beat: 1.0, ..Pose::default() };
        let (up, down) = (beat([1.0, 0.8]), beat([-0.8, -1.0]));
        let tail = Pose { tail: 14.0, ..Pose::default() };
        let most = |parts: &[u8]| moved(up, parts).max(moved(down, parts));
        if std::env::var("RANGE").is_ok() {
            // With RANGE=-80,80: the motion of both wings at each angle, and of what should stay where it is.
            let at = |k: i32| beat([k as f32 * 0.25; 2]);
            let all = |parts: &[u8]| Vec::from_iter((-4..=4).map(|k| moved(at(k), parts)));
            println!("{}", serde_json::json!({"near": all(&[3]), "far": all(&[4]), "rest": all(&[1, 2, 5, 6])}));
            continue;
        }
        if std::env::var("ENDS").is_ok() {
            let ends = |parts: &[u8]| [moved(down, parts), moved(up, parts)];
            println!("{}", serde_json::json!({"near": ends(&[3]), "far": ends(&[4])}));
            continue;
        }
        println!("{}", serde_json::json!({"nod_others": moved(nod, &[3, 4, 5, 6]), "nod_head": moved(nod, &[1]), "beat_head": most(&[1]),
            "beat_tail_legs": most(&[5, 6]), "beat_near": most(&[3]), "beat_far": most(&[4]), "tail_others": moved(tail, &[1, 3, 4, 6]), "tail": moved(tail, &[5])}));
    }
    Ok(())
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
    let room = std::env::var("ROOM").ok().and_then(|text| text.parse().ok()).unwrap_or(0.80);
    let size = room * cell / bounds.size().x.max(bounds.size().y);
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

fn extremes() -> [Pose; 13] {
    let pose = |change: fn(&mut Pose)| {
        let mut pose = Pose::default();
        change(&mut pose);
        pose
    };
    [
        pose(|_| {}),
        pose(|p| p.nod = -16.0),
        pose(|p| p.nod = 18.0),
        pose(|p| p.turn = -16.0),
        pose(|p| p.turn = 22.0),
        pose(|p| p.blink = 1.0),
        pose(|p| p.tail = 14.0),
        pose(|p| (p.crouch, p.lean) = (0.07, 4.0)),
        pose(|p| (p.wings, p.beat) = ([1.0, 0.8], 1.0)),
        pose(|p| (p.wings, p.beat) = ([-0.8, -1.0], 1.0)),
        pose(|p| p.swing = [22.0, -22.0]),
        pose(|p| (p.swing, p.lift) = ([0.0, 5.0], [0.0, 55.0])),
        pose(|p| p.swing = [-22.0, 22.0]),
    ]
}

fn sheet(out: &str, birds: &[Bird], options: &Options, is_act: bool) -> Result<()> {
    let cell: u32 = options.get("cell", 200);
    let extremes = match options.0.get("poses") {
        Some(numbers) => {
            let numbers = numbers.split(',').map(str::parse::<usize>);
            let numbers = numbers.collect::<Result<Vec<_>, _>>()?;
            numbers.into_iter().map(|k| extremes()[k]).collect()
        }
        None => extremes().to_vec(),
    };
    // TRIAL: with RANGE=-80,80, the wings at these angles.
    let extremes = match options.0.get("angles") {
        Some(angles) => {
            let angles = angles.split(',').filter_map(|angle| angle.parse::<f32>().ok());
            let pose = |angle: f32| Pose { wings: [angle / 80.0; 2], beat: 1.0, ..Pose::default() };
            angles.map(pose).collect()
        }
        None => extremes,
    };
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
        let time = |column: usize| seconds * column as f32 / columns as f32;
        let poses = match is_act {
            true => (0..columns).map(|column| act.pose(time(column))).collect(),
            false => extremes.clone(),
        };
        for (column, pose) in poses.iter().enumerate() {
            puppet.place.at = place.at + Point::new((column as u32 * cell) as f32, 0.0);
            puppet.draw(&mut canvas, pose);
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

fn walk(out: &str, birds: &[Bird], options: &Options) -> Result<()> {
    let cell: u32 = options.get("cell", 200);
    let (width, rate): (u32, u32) = (options.get("width", 800), options.get("fps", 20));
    let mut walkers = Vec::new();
    for bird in birds {
        let place = in_cell(bird, cell as f32, Point::default());
        let puppet = Puppet::new(bird, Rig::of(bird), place, place.size, &finish(options));
        if puppet.skin.walk(0.0).is_some() {
            walkers.push((puppet, place.at));
        }
    }
    anyhow::ensure!(!walkers.is_empty(), "none of these birds can walk");
    let count = (options.get("seconds", 4.0) * rate as f32) as u32;
    let mut frames = Vec::new();
    for number in 0..count {
        let mut canvas = RgbaImage::from_pixel(width, cell * walkers.len() as u32, GROUND);
        for (row, (walker, start)) in walkers.iter_mut().enumerate() {
            let turns = options.get("turns", 1.2) * number as f32 / rate as f32;
            let (pose, by) = walker.skin.walk(turns).unwrap_or_default();
            // From one side to the other.
            let side = if walker.skin.rig.faces_right {
                0.0
            } else {
                (width - cell) as f32
            };
            let corner = Point::new(side, (row as u32 * cell) as f32);
            walker.place.at = *start + corner + by * walker.place.size;
            walker.draw(&mut canvas, &pose);
        }
        frames.push(canvas);
    }
    let colors = Colors::of(&Vec::from_iter(frames.iter().step_by(10).cloned()));
    let size = [width, cell * walkers.len() as u32];
    let mut film = Film::new(Vec::new(), size, (100 / rate) as u16, colors)?;
    frames.iter().try_for_each(|frame| film.add(frame))?;
    Ok(std::fs::write(out, film.finish()?)?)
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
            let ankle = leg.ankle.unwrap_or(leg.foot);
            line(leg.hip, ankle, Rgba([0, 200, 255, 255]));
            line(ankle, leg.foot, Rgba([0, 200, 255, 255]));
        }
        for wing in &rig.wings {
            line(wing.shoulder, wing.wrist, Rgba([255, 140, 0, 255]));
            line(wing.wrist, wing.tip, Rgba([255, 0, 200, 255]));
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
    film(out, &below, None, Vec::from_par_iter(puppets), options)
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
        Vec::from_par_iter(puppets),
        options,
    )
}

fn film(
    out: &str,
    below: &RgbaImage,
    above: Option<&RgbaImage>,
    puppets: Vec<Puppet>,
    options: &Options,
) -> Result<()> {
    let start = Instant::now();
    let seconds: f32 = options.get("seconds", 6.0);
    let seed: u64 = options.get("seed", 1);
    let birds = puppets.len();
    let mut clip = Clip::new(
        below.clone(),
        above.cloned(),
        seconds,
        options.get("fps", 20.0),
    );
    for (puppet, k) in puppets.into_iter().zip(0..) {
        let act = Act::new(&puppet.skin.rig, options.moves(), seconds, seed * 1000 + k);
        clip.add(puppet, act);
    }
    let bytes = loop {
        if let Made::All(bytes) = clip.step()? {
            break bytes;
        }
    };
    std::fs::write(out, &bytes)?;
    let [width, height] = clip.size();
    println!(
        "{} frames of {width} x {height} with {birds} birds: {:.1} s, {:.2} MB",
        clip.frames(),
        start.elapsed().as_secs_f64(),
        bytes.len() as f64 / 1e6
    );
    Ok(())
}
