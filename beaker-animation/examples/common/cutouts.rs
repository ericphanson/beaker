//! Cutouts that were saved before, and the options of a program that uses them.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result};
pub use beaker_animation::scene::paint::skin;
use beaker_animation::scene::{Choice, Plot};
use beaker_animation::{Lively, SECONDS};
use beaker_collage::{image, About, Bird, Sizes};
use rayon::prelude::*;
use serde_json::Value;

pub struct Options(BTreeMap<String, String>);

impl Options {
    /// From arguments like `seed=1`.
    pub fn new(args: &[String]) -> Self {
        let pairs = args.iter().filter_map(|pair| pair.split_once('='));
        Self(pairs.map(|(a, b)| (a.to_owned(), b.to_owned())).collect())
    }

    pub fn find(&self, name: &str) -> Option<&str> {
        self.0.get(name).map(String::as_str)
    }

    pub fn get<T: std::str::FromStr>(&self, name: &str, otherwise: T) -> T {
        let text = self.find(name).and_then(|text| text.parse().ok());
        text.unwrap_or(otherwise)
    }
}

pub fn list(file: &str) -> Result<Vec<Value>> {
    Ok(serde_json::from_str(&std::fs::read_to_string(file)?)?)
}

/// The birds of a file that the example `birds` has written, or those with the numbers of the option `which`.
pub fn read(file: &str, options: &Options) -> Result<Vec<Bird>> {
    let all = list(file)?;
    let numbers: Vec<usize> = match options.find("which") {
        Some(which) => which.split(',').map(str::parse).collect::<Result<_, _>>()?,
        None => (0..all.len()).collect(),
    };
    let open = |number: &usize| bird(file, all.get(*number).context("there is no such bird")?);
    numbers.par_iter().map(open).collect()
}

pub fn bird(file: &str, known: &Value) -> Result<Bird> {
    let name = known["file"].as_str().context("a bird has no file")?;
    let pixels = image::open(Path::new(file).with_file_name(name))?.into_rgba8();
    let about: About = serde_json::from_value(known.clone())?;
    let bird = Bird::new(pixels, about);
    let bird = bird.with_context(|| format!("nothing can be seen in {name}"))?;
    Ok(bird.without_loose_pieces())
}

/// To which half of the birds this one belongs. Birds of one photo are in the same.
#[allow(dead_code)]
pub fn half_of(known: &serde_json::Value) -> u32 {
    let name = known["file"].as_str().unwrap_or_default();
    (hash(name.split('-').next().unwrap_or_default()) >> 16) % 2
}

/// The same on any computer.
pub fn hash(text: &str) -> u32 {
    let mix = |hash: u32, byte: u8| (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193);
    text.bytes().fold(0x811c_9dc5, mix)
}

/// What is usual for a scene with birds that have these keys.
#[allow(dead_code)]
pub fn choice(keys: Vec<u32>, seed: u64) -> Choice {
    Choice {
        keys,
        places: BTreeMap::new(),
        journeys: BTreeMap::new(),
        deeds: BTreeMap::new(),
        part: None,
        stage: None,
        size: [1200, 800],
        seconds: SECONDS,
        seed,
        lively: Lively::default(),
        wind: 1.0,
        wishes: BTreeMap::new(),
        plot: Plot::Natural,
        light: 1.0,
        most: 12,
        expected: 0,
        coming: Vec::new(),
        squeeze: false,
        sizes: Sizes::Natural,
        there: Vec::new(),
        wanted: Vec::new(),
        plants: Vec::new(),
        shots: Vec::new(),
    }
}

/// From the options `often`, `much` and `speed`.
pub fn lively(options: &Options) -> Lively {
    let usual = Lively::default();
    Lively {
        often: options.get("often", usual.often),
        much: options.get("much", usual.much),
        speed: options.get("speed", usual.speed),
    }
}
