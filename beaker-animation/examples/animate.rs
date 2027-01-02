//! Animates cutouts: a GIF, or contact sheets for judging a change.
//!
//! cargo run --profile fast -p beaker-animation --example animate -- WHAT OUT BIRDS [OPTION=VALUE ...]
//!
//! WHAT is one of
//! - `grid`: a GIF with the birds side by side.
//! - `rigs`: the joints that were found, and which parts of the bird follow the head, the tail and the feet.
//! - `poses`: each bird in a row of extreme poses.
//! - `frames`: some frames of the loop of each bird, or of one beat of the wings with `beat=2` as its strength.
//! - `beats`: nine frames from the lowest to the highest place of the wings, for judging how far they can go. Frame 5 is the
//!   photo, 3 and 7 are the ends of a calm beat, and 1 and 9 those of the strongest one. `cell=330 room=0.62`.
//! - `walk`: a GIF in which each bird that can walk does so in a row of its own.
//! - `takeoff`: a GIF in which birds leave the ground and come back, each in a row of its own, or with
//!   `apart=0` one after the other from the same ground. `which` has pairs of a bird that sits and the same bird in flight.
//! - `tears`: the birds in which neighbors in the mesh move far apart in an extreme pose, so that the picture between them
//!   looks torn. OUT is not used.
//! - `json`: the joints of all birds, for comparing them with labels.
//! - `speed`: how long each step takes for a bird on average. OUT is not used.
//!
//! BIRDS is a file like the `birds.json` of the example of `beaker-collage`: a list of objects with a `file` and the
//! fields of `About`. Options: `which=0,3,5`, `size=900x700`, `seconds=6`, `fps=25`, `seed=1`, `columns=6`, `cell=220`,
//! `poses=0,8,9`, `hop=0.8` and the other fields of `Moves`, and `joints=0` to use only the outline.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use beaker_animation::draw::draw_bones;
use beaker_animation::gif::{Colors, Film};
use beaker_animation::scene::paint::{picture, skin, Picture};
use beaker_animation::scene::{Home, Made, Paper, Reel};
use beaker_animation::{
    Ascent, Lively, Moment, Moves, Pose, Rig, Scene, Skin, Takeoff, Wish, USUAL,
};
use beaker_collage::geometry::{Point, Rect};
use beaker_collage::image::{self, DynamicImage, Rgba, RgbaImage};
use beaker_collage::{About, Bird, Finish, Place};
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
            "usage: animate grid|rigs|poses|frames|beats|walk|takeoff|tears|json|speed OUT BIRDS [OPTION=VALUE ...]"
        );
    };
    let pairs = rest.iter().filter_map(|pair| pair.split_once('='));
    let options = Options(pairs.map(|(a, b)| (a.to_owned(), b.to_owned())).collect());
    let birds = read(Path::new(birds), &options)?;
    match what.as_str() {
        "grid" => grid(out, &birds, &options),
        "rigs" => rigs(out, &birds, &options),
        "json" => json(out, &birds),
        "tears" => tears(&birds),
        "speed" => speed(&birds),
        "walk" => walk(out, &birds, &options),
        "takeoff" => takeoff(out, &birds, &options),
        "poses" | "frames" | "beats" => sheet(out, &birds, &options, what),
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
        Bird::new(pixels, about).with_context(|| format!("nothing can be seen in {file}"))
    };
    numbers.iter().map(read).collect()
}

/// Two neighbors in the mesh of a bird, which are at most 0.06 units apart, should not move farther apart than this. Wings
/// hide more, because they are stretched between the feathers and the body.
const TORN: f32 = 0.08;
const TORN_WING: f32 = 0.13;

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
            let usual = if pose.beat > 0.0 {
                TORN / TORN_WING
            } else {
                1.0
            };
            for &[a, b] in &edges {
                let more = (bent[a] - bent[b]).length() - (skin.rest[a] - skin.rest[b]).length();
                let more = more * usual;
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
            "trailing": Vec::from_iter(rig.trailing.iter().map(|leg| [at(leg.hip), at(leg.foot)])),
            "wings": Vec::from_iter(rig.wings.iter().map(|wing| [wing.shoulder, wing.wrist, wing.tip].map(at))),
            "is_flying": rig.is_flying,
            "flaps": rig.flaps,
            "beats": rig.beats(),
            "stride": Skin::new(bird, rig.clone(), &Place::new(0, Point::default(), 1.0).bounds(bird)).stride(),
        })
    };
    let rigs = Vec::from_par_iter(birds.par_iter().map(rig));
    Ok(std::fs::write(out, serde_json::to_string(&rigs)?)?)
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

/// The part of a cell that a bird fills.
const ROOM: f32 = 0.8;

/// A bird that fits into a cell with some room to move.
fn in_cell(bird: &Bird, cell: f32, room: f32, corner: Point) -> Place {
    let bounds = Place::new(0, Point::default(), 1.0).bounds(bird);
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

/// From the lowest to the highest place of the wings, with the photo in the middle.
fn beats(strength: f32) -> Vec<Pose> {
    let side = |wave: f32| {
        [2.0, 1.5, 1.0, 0.5].map(|beat| Pose {
            wings: [wave; 2],
            beat: beat * strength,
            ..Pose::default()
        })
    };
    let highest = side(1.0).into_iter().rev();
    let all = side(-1.0).into_iter().chain([Pose::default()]);
    all.chain(highest).collect()
}

fn sheet(out: &str, birds: &[Bird], options: &Options, what: &str) -> Result<()> {
    let cell: u32 = options.get("cell", 200);
    let is_act = what == "frames";
    let extremes = match options.0.get("poses") {
        _ if what == "beats" => beats(options.get("wings", 1.0)),
        Some(numbers) => {
            let numbers = numbers.split(',').map(str::parse::<usize>);
            let numbers = numbers.collect::<Result<Vec<_>, _>>()?;
            numbers.into_iter().map(|k| extremes()[k]).collect()
        }
        None => extremes().to_vec(),
    };
    let columns = if is_act {
        options.get("columns", 10)
    } else {
        extremes.len()
    };
    let rows = birds.par_iter().enumerate().map(|(row, bird)| {
        let mut canvas = RgbaImage::from_pixel(cell * columns as u32, cell, GROUND);
        let seconds = options.get("seconds", 6.0);
        let seed = options.get("seed", 1) + row as u64;
        let place = in_cell(
            bird,
            cell as f32,
            options.get("room", ROOM),
            Point::default(),
        );
        let mut puppet = Puppet::new(bird, place, options);
        let act = alone(bird, &puppet.skin, options, seconds, seed);
        let time = |column: usize| seconds * column as f32 / columns as f32;
        // The strongest beat, from the highest place of the wings on.
        let beat = |column: usize| {
            let mut pose = Pose::default();
            pose.flap(
                0.25 + column as f32 / columns as f32,
                options.get("beat", 0.0),
            );
            pose
        };
        let poses = match is_act {
            true if options.get("beat", 0.0) > 0.0 => (0..columns).map(beat).collect(),
            true => (0..columns).map(|column| act(time(column))).collect(),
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
    let (width, rate): (u32, u32) = (options.get("width", 800), options.get("fps", 25));
    let mut walkers = Vec::new();
    for bird in birds {
        let place = in_cell(
            bird,
            cell as f32,
            options.get("room", ROOM),
            Point::default(),
        );
        let puppet = Puppet::new(bird, place, options);
        if puppet.skin.walk(0.0, USUAL).is_some() {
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
            let (pose, by) = walker.skin.walk(turns, USUAL).unwrap_or_default();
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
    save(out, &frames, rate)
}

fn save(out: &str, frames: &[RgbaImage], rate: u32) -> Result<()> {
    let colors = Colors::of(&Vec::from_iter(frames.iter().step_by(10).cloned()));
    let size = frames[0].dimensions().into();
    let mut film = Film::new(Vec::new(), size, (100 / rate) as u16, colors)?;
    frames.iter().try_for_each(|frame| film.add(frame))?;
    Ok(std::fs::write(out, film.finish()?)?)
}

fn takeoff(out: &str, birds: &[Bird], options: &Options) -> Result<()> {
    let (width, height): (u32, u32) = (options.get("width", 900), options.get("height", 420));
    let (size, rate): (f32, u32) = (options.get("size", 55.0), options.get("fps", 25));
    let (leaves, lands) = (options.get("leaves", 1.5), options.get("lands", 5.0));
    let seconds: f32 = options.get("seconds", 7.0);
    let apart = options.get("apart", 1) == 1;
    let mut rows = Vec::new();
    for (row, pair) in birds.as_chunks::<2>().0.iter().enumerate() {
        let in_size = |bird: &Bird, size: f32| {
            let place = Place::new(0, Point::default(), size);
            Puppet::new(bird, place, options)
        };
        let [sitting, flying] = pair.each_ref().map(|bird| in_size(bird, size));
        let Some(takeoff) = Takeoff::new(&sitting.skin, &flying.skin) else {
            println!("pair {row} can't be used");
            continue;
        };
        println!("pair {row}: {takeoff:?}");
        let flying = in_size(&pair[1], size * takeoff.size);
        let bottom = sitting.place.bounds(&pair[0]).bottom;
        let side = match (apart, sitting.skin.rig.faces_right) {
            (false, _) => (row as f32 + 0.5) / (birds.len() / 2) as f32,
            (true, true) => 0.3,
            (true, false) => 0.7,
        };
        let strip = if apart { row as f32 + 1.0 } else { 1.0 };
        let ground = strip * height as f32 - 0.4 * size - bottom;
        let seat = Place::new(0, Point::new(side * width as f32, ground), size);
        let act = alone(&pair[0], &sitting.skin, options, seconds, row as u64);
        rows.push((sitting, flying, takeoff, seat, act));
    }
    anyhow::ensure!(!rows.is_empty(), "there is no pair");
    for (row, (_, flying, takeoff, seat, _)) in rows.iter().enumerate() {
        let at = |time: f32, point: &dyn Fn(&[Point]) -> Point| {
            let moment = on_its_way(takeoff, time, false, seat, &Pose::default());
            let bent = flying.skin.bent(&moment.pose);
            moment.place.frame().to_canvas(point(&bent))
        };
        let skin = &flying.skin;
        let vertex = |p: Point| {
            let away = |k: &usize| (skin.rest[*k] - p).length();
            let nearest = (0..skin.rest.len()).min_by(|a, b| away(a).total_cmp(&away(b)));
            nearest.unwrap_or(0)
        };
        let length = 2.0 * size * takeoff.size;
        // How far a point is from the middle of the line between where it was before and where it is after a frame.
        let shake = |k: usize, from: Option<usize>| {
            let path = (0..rate).map(|n| {
                at(n as f32 / rate as f32, &|bent| {
                    bent[k] - from.map_or(Point::default(), |from| bent[from])
                })
            });
            let path = Vec::from_iter(path);
            let off = path
                .windows(3)
                .map(|p| (p[1] - (p[0] + p[2]) / 2.0).length());
            100.0 * off.fold(0.0, f32::max) / length
        };
        let head = skin.rig.head.map(|head| vertex(head.middle));
        let tips = skin.rig.wings.iter().map(|wing| vertex(wing.tip));
        let tips = Vec::from_iter(tips.map(|tip| shake(tip, None)));
        println!(
            "pair {row}: {:.2} beats/s, wings beat: {}, the head shakes by {:.2}% of the length, the tips by {tips:.1?}%",
            takeoff.rhythm.beats,
            flying.skin.can_beat(),
            head.map_or(0.0, |head| shake(head, None)),
        );
    }
    let mut frames = Vec::new();
    for number in 0..(seconds * rate as f32) as u32 {
        let time = number as f32 / rate as f32;
        let strips = if apart { rows.len() as u32 } else { 1 };
        let mut canvas = RgbaImage::from_pixel(width, height * strips, GROUND);
        for (k, (sitting, flying, takeoff, seat, act)) in rows.iter_mut().enumerate() {
            // Birds on the same ground leave one after the other.
            let time = if apart { time } else { time - 1.1 * k as f32 };
            let idle = act(time);
            let moment = if time < (leaves + lands) / 2.0 {
                on_its_way(takeoff, time - leaves, false, seat, &idle)
            } else {
                on_its_way(takeoff, time - lands, true, seat, &idle)
            };
            let puppet = if moment.is_flying { flying } else { sitting };
            puppet.place = moment.place;
            puppet.draw(&mut canvas, &moment.pose);
        }
        frames.push(canvas);
    }
    save(out, &frames, rate)
}

/// A bird that leaves this place, or that lands there.
fn on_its_way(takeoff: &Takeoff, time: f32, is_landing: bool, seat: &Place, idle: &Pose) -> Moment {
    let ascent = Ascent::default();
    let way = ascent.at(if is_landing { -time } else { time });
    // It comes back from behind.
    let goes_right = takeoff.goes_right != is_landing;
    let forward = if goes_right { way.x } else { -way.x };
    let seat = Place {
        at: seat.at + Point::new(forward, -way.y) * seat.size,
        ..*seat
    };
    match is_landing {
        true => takeoff.landing(time, ascent.climb, &seat, idle),
        false => takeoff.at(time, ascent.climb, &seat, idle),
    }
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
        let place = in_cell(bird, cell as f32, ROOM, corner);
        let puppet = Puppet::new(bird, place, options);
        let rig = &puppet.skin.rig;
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

/// A bird that is drawn in any pose, with bones if the option `bones` tells how wide their lines are.
struct Puppet {
    skin: Skin,
    place: Place,
    picture: Picture,
    bones: f32,
}

impl Puppet {
    fn new(bird: &Bird, place: Place, options: &Options) -> Self {
        let skin = skin(bird);
        Self {
            picture: Picture::new(picture(bird, &skin, 1.5 * place.size)),
            skin,
            place,
            bones: options.get("bones", 0.0),
        }
    }

    fn draw(&self, canvas: &mut RgbaImage, pose: &Pose) {
        let frame = self.place.frame();
        let points = self.skin.bent(pose).into_iter();
        let points = Vec::from_iter(points.map(|p| frame.to_canvas(p)));
        self.picture.paint(canvas, &self.skin, &points, &[]);
        if self.bones > 0.0 {
            let bones = self.skin.bones(pose);
            draw_bones(canvas, &bones, |p| frame.to_canvas(p), self.bones);
        }
    }
}

/// What a bird does that is alone in its picture.
fn alone(
    bird: &Bird,
    skin: &Skin,
    options: &Options,
    seconds: f32,
    seed: u64,
) -> impl Fn(f32) -> Pose {
    let paper = Paper {
        moves: options.moves(),
        ..Paper::new([100; 2], seconds, seed)
    };
    let home = Home {
        key: 0,
        place: Place::new(0, Point::new(50.0, 50.0), 20.0),
        wish: Wish::default(),
    };
    let skins = [skin.clone()];
    let scene = Scene::on_paper(std::slice::from_ref(bird), &skins, &[home], paper);
    move |time| scene.at(time, &skins)[0].pose
}

/// Each bird moves as often as if it were alone.
fn grid(out: &str, birds: &[Bird], options: &Options) -> Result<()> {
    let start = Instant::now();
    let (cell, columns): (u32, u32) = (options.get("cell", 220), options.get("columns", 6));
    let columns = columns.min(birds.len() as u32);
    let size = [columns, (birds.len() as u32).div_ceil(columns)].map(|count| count * cell);
    let homes = birds.iter().zip(0u32..).map(|(bird, k)| {
        let corner = Point::new((k % columns * cell) as f32, (k / columns * cell) as f32);
        Home {
            key: k,
            place: in_cell(bird, cell as f32, ROOM, corner),
            wish: Wish::default(),
        }
    });
    let homes = Vec::from_iter(homes);
    let paper = Paper {
        moves: options.moves(),
        lively: Lively {
            often: birds.len() as f32,
            ..Lively::default()
        },
        finish: finish(options),
        typical: homes[0].place.size,
        ..Paper::new(size, options.get("seconds", 6.0), options.get("seed", 1))
    };
    let skins = birds.iter().zip(&homes);
    let skins = skins.map(|(bird, home)| paper.skin(bird, Rig::of(bird), &home.place));
    let skins: Arc<[Skin]> = skins.collect();
    let scene = Arc::new(Scene::on_paper(birds, &skins, &homes, paper));
    let below = RgbaImage::from_pixel(size[0], size[1], GROUND);
    let below = DynamicImage::from(below).into_rgb8();
    let mut reel = Reel::new(
        scene,
        birds,
        skins,
        below,
        &[],
        None,
        options.get("fps", 25.0),
    );
    let bytes = loop {
        if let Made::All(bytes) = reel.step()? {
            break bytes;
        }
    };
    std::fs::write(out, &bytes)?;
    println!(
        "{} frames of {size:?} with {} birds: {:.1} s, {:.2} MB",
        reel.frames(),
        birds.len(),
        start.elapsed().as_secs_f64(),
        bytes.len() as f64 / 1e6
    );
    Ok(())
}
