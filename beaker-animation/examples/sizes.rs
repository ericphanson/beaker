//! Measures how large birds are in scenes, compared with their true size there: a table with a line for each bird that doesn't fly.
//! `meter` is the length of a meter where it is, in pixels, and `times` its size divided by the true one. `height` is a fraction of the
//! height of the canvas, and `length` and `seen`, its size to the eye, which a long tail doesn't change, are fractions of its shorter side.
//! `x` and `y` are where its feet are on the canvas, `hidden` is the largest part of it that one bird in front covers, and `photo` is how
//! much of the height of the photo the canvas shows.
//!
//! cargo run --profile fast -p beaker-animation --example sizes -- BIRDS [OPTION=VALUE ...]
//!
//! BIRDS is the `birds.json` of the example `birds` of `beaker`. Each scene takes some of `pool` birds that are drawn by chance from
//! one half of the photos. Options: `half=0`, `seeds=1,3`, `counts=3,5,8,12`, `pool=30`, `size=1200x800`, `grow=1` for scenes that
//! begin with five birds before the others come, as in the GUI, `moment=5` in seconds, `only=quay-3-1,farm-5-1` for some of the scenes,
//! and `draw=DIRECTORY` for their pictures.

#[path = "common/cutouts.rs"]
#[allow(dead_code)]
mod cutouts;

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{Context, Result};
use beaker_animation::scene::{Choice, Plot, Reel, Role, Scene, Stage};
use beaker_animation::{Lively, Skin};
use beaker_collage::geometry::{Dice, Rect};
use beaker_collage::{image, Bird};
use rayon::prelude::*;

use cutouts::{bird, list, skin, Options};

/// So many birds are there before the others come.
const FIRST: usize = 5;

struct Job {
    name: String,
    stage: Stage,
    most: usize,
    seed: u64,
}

fn main() -> Result<()> {
    let args = Vec::from_iter(std::env::args().skip(1));
    let [file, rest @ ..] = &args[..] else {
        anyhow::bail!("usage: sizes BIRDS [OPTION=VALUE ...]");
    };
    let options = Options::new(rest);
    let half: u32 = options.get("half", 0);
    let all = list(file)?;
    let all = all.iter().filter(|known| half_of(known) == half);
    let all = Vec::from_iter(all);
    let birds = all.par_iter().map(|known| {
        let bird = bird(file, known)?;
        let skin = skin(&bird);
        Ok((bird, skin))
    });
    let birds = birds.collect::<Result<Vec<_>>>()?;

    let numbers = |name: &str, otherwise: &str| {
        let text: String = options.get(name, otherwise.into());
        let all = text.split(',').map(str::parse::<usize>);
        all.collect::<Result<Vec<_>, _>>()
    };
    let (seeds, counts) = (numbers("seeds", "1,3")?, numbers("counts", "3,5,8,12")?);
    let only = options.find("only").map(|names| names.split(','));
    let mut jobs = Vec::new();
    for scenery in Stage::sceneries() {
        for (most, seed) in
            (counts.iter()).flat_map(|most| seeds.iter().map(move |seed| (*most, *seed)))
        {
            let name = format!("{}-{most}-{seed}", scenery.name());
            if only
                .clone()
                .is_none_or(|mut only| only.any(|one| one == name))
            {
                let (stage, seed) = (Stage::of(scenery), seed as u64);
                jobs.push(Job {
                    name,
                    stage,
                    most,
                    seed,
                });
            }
        }
    }
    let lines = jobs.par_iter().map(|job| run(job, &birds, &options));
    println!(
        "scene\tknown\tbird\trole\ton\tmeter\ttimes\theight\tlength\tseen\tx\ty\thidden\tphoto"
    );
    lines
        .collect::<Result<Vec<_>>>()?
        .iter()
        .for_each(|text| print!("{text}"));
    Ok(())
}

/// To which half of the birds this one belongs. Birds of one photo are in the same.
fn half_of(known: &serde_json::Value) -> u32 {
    let name = known["file"].as_str().unwrap_or_default();
    (hash(name.split('-').next().unwrap_or_default()) >> 16) % 2
}

/// The same on any computer.
fn hash(text: &str) -> u32 {
    let mix = |hash: u32, byte: u8| (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193);
    text.bytes().fold(0x811c_9dc5, mix)
}

/// Which part of a box another one covers.
fn covered(own: &Rect, other: &Rect) -> f32 {
    let wide = own.right.min(other.right) - own.left.max(other.left);
    let high = own.bottom.min(other.bottom) - own.top.max(other.top);
    wide.max(0.0) * high.max(0.0) / (own.size().x * own.size().y)
}

/// The lines of one scene, and its picture if somebody wants it.
fn run(job: &Job, all: &[(Bird, Skin)], options: &Options) -> Result<String> {
    let mut left = Vec::from_iter(all);
    let mut dice = Dice::new(hash(&job.name).into());
    let pool = options.get("pool", 30).min(left.len());
    let drawn = (0..pool).map(|_| left.swap_remove(dice.below(left.len())));
    let (birds, skins): (Vec<Bird>, Vec<Skin>) = drawn.cloned().unzip();
    let size: String = options.get("size", "1200x800".into());
    let (width, height) = size.split_once('x').context("a size is like 1200x800")?;
    let choice = Choice {
        keys: (0..pool as u32).collect(),
        places: BTreeMap::new(),
        journeys: BTreeMap::new(),
        deeds: BTreeMap::new(),
        part: None,
        stage: Some(job.stage.clone()),
        size: [width.parse()?, height.parse()?],
        seconds: 36.0,
        seed: job.seed,
        lively: Lively::default(),
        wind: 1.0,
        wishes: BTreeMap::new(),
        plot: Plot::Natural,
        light: 1.0,
        most: job.most,
        expected: 0,
        squeeze: false,
        there: Vec::new(),
        wanted: Vec::new(),
        plants: Vec::new(),
        shots: Vec::new(),
    };
    let scene = match options.get("grow", 0) {
        0 => Scene::new(&birds, &skins, &choice),
        _ => {
            let first = Choice {
                keys: choice.keys[..FIRST].to_vec(),
                expected: pool,
                ..choice.clone()
            };
            let first = Scene::new(&birds[..FIRST], &skins[..FIRST], &first);
            first.fill(&birds, &skins, &choice)
        }
    };
    let mut lines = String::new();
    let moment: f32 = options.get("moment", 5.0);
    let all = scene.at(moment, &skins);
    let boxes = Vec::from_iter(all.iter().map(|shown| {
        let bounds = Rect::around(birds[shown.bird].outline.extremes.iter().copied());
        Rect::around(bounds.corners().map(|corner| shown.to_canvas(corner)))
    }));
    for (shown, own) in all.iter().zip(&boxes) {
        let (actor, bird) = (&scene.actors[shown.actor], &birds[shown.bird]);
        let perch = actor.perch.map(|perch| &scene.perches[perch]);
        // How long one meter is there, in pixels.
        let meter = match (perch, scene.zones.horizon, scene.stage.eye) {
            _ if actor.role == Role::Fly => continue,
            (Some(perch), ..) => perch.meter_at(perch.nearest(shown.base)),
            (None, Some(horizon), Some(eye)) => Some((shown.base.y - horizon) / eye),
            _ => None,
        };
        /// The size to the eye of a bird about which nothing is known, in centimeters.
        const UNKNOWN: f32 = 12.0;
        let traits = bird.about.names.as_ref().and_then(|names| names.traits);
        let real = traits.map_or(UNKNOWN, |traits| traits.size(false)) / 100.0;
        let times = meter.map(|meter| shown.size / (meter * real));
        let [high, side] = [scene.size[1], scene.size[0].min(scene.size[1])].map(|one| one as f32);
        let (x, y) = bird.pixels.dimensions();
        let [x, y] = [x, y].map(|side| side as f32 / bird.unit * shown.size);
        let in_front = all.iter().zip(&boxes);
        let in_front = in_front.filter(|(other, _)| other.depth > shown.depth);
        let hidden = in_front.map(|(_, other)| covered(own, other));
        lines += &format!(
            "{}\t{}\t{}\t{:?}\t{}\t{:.2}\t{:.3}\t{:.4}\t{:.4}\t{:.4}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\n",
            job.name,
            meter.is_some(),
            shown.bird,
            actor.role,
            perch.map_or("-", |perch| perch.called()),
            meter.unwrap_or_default(),
            times.unwrap_or_default(),
            y / high,
            x.max(y) / side,
            shown.size / side,
            shown.base.x / scene.size[0] as f32,
            shown.base.y / high,
            hidden.fold(0.0, f32::max),
            scene.part.size().y,
        );
    }
    if let Some(directory) = options.find("draw") {
        let scenery = scene.stage.scenery.context("the stage has no picture")?;
        let picture = image::load_from_memory(scenery.file())?.into_rgb8();
        let (scene, skins) = (Arc::new(scene), skins.into());
        let reel = Reel::new(scene, &birds, skins, picture, &[], None, 25.0);
        let frame = reel.frame((25.0 * moment) as usize);
        frame.save(format!("{directory}/{}.png", job.name))?;
    }
    Ok(lines)
}
