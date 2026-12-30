//! For `eyes.py`: cuts out the largest bird of each photo and prints it, alone or together with five others.
//!
//! `cargo run --release -p beaker --example eyes -- birds.jsonl OUT`

use std::fs;
use std::path::Path;
use std::slice::from_ref;

use anyhow::Result;
use beaker::collage::print::{self, Print, Scene, Technique};
use beaker::collage::{arrange, cut_out, Bird, Layout, Style};
use beaker::cutout::Cutter;
use beaker::detector::Bird as Found;
use beaker::models::{self, Choice, Role};
use beaker::photo;
use beaker::record::Record;
use beaker::session::{Model, Options};
use beaker::watch::Watch;
use image::{imageops, DynamicImage, Rgba, RgbaImage};
use rayon::prelude::*;

fn main() -> Result<()> {
    let args = Vec::from_iter(std::env::args().skip(1));
    let [records, out] = &args[..] else {
        anyhow::bail!("usage: eyes birds.jsonl OUT");
    };
    let watch = Watch::default();
    let file = models::locate(Role::Cutout, &Choice::from_env(Role::Cutout), &watch)?;
    let cutter = Cutter::new(Model::open(&file, Options::default(), &watch)?)?;

    let mut cut = Vec::new();
    for line in fs::read_to_string(records)?.lines() {
        let record: Record = serde_json::from_str(line)?;
        let area = |bird: &&Found| bird.body.bbox.area();
        let birds = record.birds().iter();
        let Some(largest) = birds.max_by(|a, b| area(a).total_cmp(&area(b))) else {
            continue;
        };
        let photo = photo::read(Path::new(&record.photo))?;
        let bird = cut_out(&photo, from_ref(largest), &cutter, None)?;
        cut.extend(bird.into_iter().flatten());
    }
    let all = arrange(&cut, [2000, 1500], &Style::of(Layout::Packed), &|_| true)?;
    let flawed = all.left_out.iter().chain(&all.flawed);
    let is_kept = |k: &usize| flawed.clone().all(|(flawed, _)| flawed != k);
    let kept = Vec::from_iter((0..cut.len()).filter(is_kept).map(|k| cut[k].clone()));
    // Every second bird is alone, and the others are in groups of six.
    let half = |rest: usize| Vec::from_iter(kept.iter().skip(rest).step_by(2).cloned());
    let (alone, others) = (half(0), half(1));
    let pictures = Vec::from_iter(alone.chunks(1).chain(others.chunks(6)).enumerate());
    let pictures = pictures.into_par_iter();
    let pictures = pictures.map(|(number, birds)| draw(number, birds, Path::new(out)));
    let eyes = pictures.collect::<Result<Vec<_>>>()?;
    let table = format!("picture,birds,x,y,size\n{}", eyes.concat());
    Ok(fs::write(Path::new(out).join("eyes.csv"), table)?)
}

/// Saves the photos on paper and their prints. Returns a line of CSV for each eye.
fn draw(number: usize, birds: &[Bird], out: &Path) -> Result<String> {
    let size = if birds.len() == 1 {
        [900, 900]
    } else {
        [1200, 900]
    };
    let found = arrange(birds, size, &Style::of(Layout::Packed), &|_| true)?;
    let scene = Scene::of(&found, birds);
    let (width, height) = scene.pixels.dimensions();
    let mut photo = RgbaImage::from_pixel(width, height, Rgba([244, 238, 226, 255]));
    imageops::overlay(&mut photo, &scene.pixels, 0, 0);
    let path = |what: &str| out.join(format!("{number:03}-{what}.png"));
    DynamicImage::from(photo).into_rgb8().save(path("photo"))?;
    for technique in [Technique::Lines, Technique::Engraving] {
        let printed = print::print(&scene, &Print::of(technique), &|_, _| true)?;
        printed.picture.save(path(technique.name()))?;
    }
    let count = birds.len();
    let eyes = scene.eyes.iter();
    let lines =
        eyes.map(|eye| format!("{number},{count},{},{},{}\n", eye.at.x, eye.at.y, eye.size));
    Ok(lines.collect())
}
