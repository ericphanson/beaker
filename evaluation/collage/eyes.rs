//! For `eyes.py`: cuts out one bird from each photo and prints it, alone or together with five others.
//!
//! `cargo run --release -p beaker --example eyes -- birds.jsonl birds.csv PART OUT`

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::slice::from_ref;

use anyhow::{Context, Result};
use beaker::collage::print::{self, Print, Scene, Technique};
use beaker::collage::{arrange, cut_out, Bird, Layout, Style};
use beaker::cutout::Cutter;
use beaker::models::{self, Choice, Role};
use beaker::photo;
use beaker::record::Record;
use beaker::session::{Model, Options};
use beaker::watch::Watch;
use image::{imageops, DynamicImage, Rgba, RgbaImage};
use rayon::prelude::*;

fn main() -> Result<()> {
    let args = Vec::from_iter(std::env::args().skip(1));
    let [records, birds, part, out] = &args[..] else {
        anyhow::bail!("usage: eyes birds.jsonl birds.csv PART OUT");
    };
    let watch = Watch::default();
    let file = models::locate(Role::Cutout, &Choice::from_env(Role::Cutout), &watch)?;
    let cutter = Cutter::new(Model::open(&file, Options::default(), &watch)?)?;
    let records = fs::read_to_string(records)?;
    let records = records.lines().map(serde_json::from_str::<Record>);
    let records = records.collect::<Result<Vec<_>, _>>()?;
    let list = fs::read_to_string(birds)?;
    let mut lines = list.lines().map(|line| Vec::from_iter(line.split(',')));
    let header = lines.next().context("no birds")?;
    let column = |name: &str| header.iter().position(|column| *column == name).unwrap();
    let [id, own_part, source, left_out, bbox] =
        ["id", "part", "source", "left_out_packed", "box"].map(column);
    // Birds of ordinary photos that a collage does not leave out.
    let wanted = lines.filter(|line| {
        line[own_part] == part && line[source] == "inat" && line[left_out] == "false"
    });

    let mut cut = Vec::new();
    for line in wanted {
        let is_it = |record: &&Record| {
            Path::new(&record.photo)
                .file_stem()
                .is_some_and(|stem| stem == line[id])
        };
        let Some(record) = records.iter().find(is_it) else {
            eprintln!("no photo of {}", line[id]);
            continue;
        };
        let bbox = line[bbox].split(' ').map(str::parse::<f32>);
        let bbox = bbox.collect::<Result<Vec<_>, _>>()?;
        let far = |bird: &beaker::detector::Bird| {
            let own = bird.body.bbox;
            let own = [own.x1, own.y1, own.x2, own.y2];
            own.iter()
                .zip(&bbox)
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>()
        };
        let found = record
            .birds()
            .iter()
            .min_by(|a, b| far(a).total_cmp(&far(b)));
        let photo = photo::read(Path::new(&record.photo))?;
        let bird = cut_out(&photo, from_ref(found.context("no bird")?), &cutter)?;
        if let Some(bird) = bird.into_iter().flatten().next() {
            cut.push((line[id].to_string(), bird));
        }
    }
    // Every second bird is alone.
    let (alone, others): (Vec<_>, Vec<_>) = cut.iter().enumerate().partition(|(k, _)| k % 2 == 0);
    let pictures = alone.chunks(1).chain(others.chunks(6)).enumerate();
    let pictures = Vec::from_iter(pictures)
        .into_par_iter()
        .map(|(number, some)| {
            let birds = Vec::from_iter(some.iter().map(|(_, (_, bird))| bird.clone()));
            draw(number, &birds, Path::new(out))
        });
    let eyes = pictures.collect::<Result<Vec<_>>>()?;
    write!(
        File::create(Path::new(out).join("eyes.csv"))?,
        "picture,birds,x,y,size\n{}",
        eyes.concat()
    )?;
    Ok(())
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
