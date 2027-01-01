//! Prints: a collage, a pattern or a single bird in a few inks, as if it came from an old press.
//!
//! ```no_run
//! use beaker_collage::print::{print, Print, Scene, Technique};
//! use beaker_collage::{arrange, made_up, Layout, Style};
//!
//! let birds = made_up::birds(12);
//! let ring = arrange(&birds, [1800, 1200], &Style::of(Layout::Ring), &|_| true)?;
//! let scene = Scene::of(&ring, &birds);
//! let printed = print(&scene, &Print::of(Technique::Spiral), &|_, _| true)?;
//! printed.picture.save("spiral.png")?;
//! std::fs::write("spiral.svg", printed.svg().unwrap())?;
//! # anyhow::Ok(())
//! ```
//!
//! A [`Scene`] is a picture with transparent background and one point, its center, from which the print
//! unrolls: dots grow with the distance from it, and spirals start there. For a single bird, this is its
//! eye, and for a collage the point at which the birds look.
//!
//! Lengths are fractions of the *breadth* of a picture, which is the width that a picture with the
//! same area would have if it were 3 : 2.

mod color;
mod cyanotype;
mod engraving;
mod field;
mod halftone;
mod lines;
mod press;
mod scene;
mod spiral;
pub(crate) mod svg;

use anyhow::{ensure, Result};
use image::{Rgb, RgbImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::draw::Finish;
use crate::geometry::{Dice, Point};
use color::{lab, Palette};
pub use press::{INKS, MOST};
pub use scene::Scene;

/// How a picture is printed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Technique {
    /// Dots of a few transparent inks. They grow with the distance from the center, so that an eye
    /// stays sharp.
    Inks,
    /// One unbroken line for each color. No line crosses itself.
    Lines,
    /// One line that winds from the center to the edge, thick where the picture is dark (after Claude
    /// Mellan, 1649). With several inks, each has a line of its own.
    Spiral,
    /// White on Prussian blue, like the first photograms of plants.
    Cyanotype,
    /// Lines of one ink that go around the bodies like hoops, as on banknotes.
    Engraving,
}

impl Technique {
    pub const ALL: [Self; 5] = [
        Self::Inks,
        Self::Lines,
        Self::Spiral,
        Self::Cyanotype,
        Self::Engraving,
    ];

    /// One word in lower case.
    pub fn name(self) -> &'static str {
        match self {
            Self::Inks => "inks",
            Self::Lines => "lines",
            Self::Spiral => "spiral",
            Self::Cyanotype => "cyanotype",
            Self::Engraving => "engraving",
        }
    }
}

/// What a person can choose about a print.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Print {
    pub technique: Technique,
    pub inks: Inks,
    /// The color of the paper. By default, it depends on the technique, and for lines and pale birds
    /// also on the birds.
    pub paper: Option<[u8; 3]>,
    /// The size of the dots, or the distance between lines, as a multiple of the usual one, from 0.4 to 4.
    pub coarseness: f32,
    /// Another seed gives another set of inks that suits the birds, and another grain.
    pub seed: u64,
}

/// The colors of a print. A cyanotype has no choice.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Inks {
    /// As many as suit the technique, in colors that suit the birds.
    Auto,
    /// This many, from 1 to 4, in colors that suit the birds. An engraving has only one.
    Count(usize),
    /// These, at most 4.
    These(Vec<[u8; 3]>),
}

impl Print {
    /// The defaults.
    pub fn of(technique: Technique) -> Self {
        Self {
            technique,
            inks: Inks::Auto,
            paper: None,
            coarseness: 1.0,
            seed: 0,
        }
    }
}

/// A finished print.
#[derive(Debug, Clone)]
pub struct Printed {
    pub picture: RgbImage,
    pub technique: Technique,
    pub paper: [u8; 3],
    /// The inks that were used. In [`Technique::Lines`], the light ones come first, because the lines are
    /// opaque and lie on each other in this order.
    pub inks: Vec<[u8; 3]>,
    /// The lines of [`Technique::Lines`] and [`Technique::Spiral`], one for each ink. Others have none.
    pub lines: Vec<Line>,
}

impl Printed {
    /// The lines as a vector graphic, for printing at any size and for pen plotters. `None` if the technique
    /// has none.
    pub fn svg(&self) -> Option<String> {
        (!self.lines.is_empty()).then(|| svg::svg(self))
    }
}

/// A line that is drawn without lifting the pen.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Line {
    pub color: [u8; 3],
    /// Points in pixels of the picture, and half the width of the line there.
    pub points: Vec<(Point, f32)>,
}

/// The color that a person would name for a place, for [`About::surroundings`](crate::About::surroundings): that of
/// leaves or water and not of the gray between them. `None` without colors.
pub fn typical(colors: impl Iterator<Item = [u8; 3]>) -> Option<[u8; 3]> {
    Palette::from_colors(colors).typical().map(color::rgb)
}

const WARM_WHITE: [u8; 3] = [0xf6, 0xf1, 0xe4];
const CREAM: [u8; 3] = [0xf1, 0xe4, 0xc4];

/// Is called with the fraction that is done, from several threads, and stops everything by returning `false`,
/// which is reported as an error. With [`Technique::Lines`], it also gets the number of a line and the line as
/// it is so far, which is fun to watch.
pub type Progress<'a> = &'a (dyn Fn(f32, Option<(usize, &Line)>) -> bool + Sync);

/// Prints a scene. The same arguments give the same picture on every computer.
pub fn print(scene: &Scene, print: &Print, progress: Progress) -> Result<Printed> {
    let (width, height) = scene.pixels.dimensions();
    ensure!(width > 0 && height > 0, "the picture has no pixels");
    if let Inks::These(inks) = &print.inks {
        let count = inks.len();
        ensure!(
            (1..=MOST).contains(&count),
            "a print has 1 to {MOST} inks, not {count}"
        );
    }
    let print = Print {
        coarseness: print.coarseness.clamp(0.4, 4.0),
        ..print.clone()
    };
    ensure!(progress(0.0, None), "stopped");
    let mut printed = match print.technique {
        Technique::Inks => halftone::print(scene, &print),
        Technique::Lines => lines::print(scene, &print, progress)?,
        Technique::Spiral => spiral::print(scene, &print),
        Technique::Cyanotype => cyanotype::print(scene, &print),
        Technique::Engraving => engraving::print(scene, &print),
    };
    ensure!(progress(1.0, None), "stopped");
    scene.write_captions(&mut printed);
    Ok(printed)
}

impl Print {
    /// The chosen inks, or suitable ones, from dark to light.
    fn inks(&self, palette: &Palette, paper: [u8; 3], usual: usize) -> Vec<[u8; 3]> {
        press::sorted(match &self.inks {
            Inks::Auto => press::chosen(palette, paper, usual, self.seed),
            Inks::Count(count) => press::chosen(palette, paper, *count, self.seed),
            Inks::These(inks) => inks.clone(),
        })
    }
}

/// How much of each pixel some round spots cover. They have a center and a radius in pixels, and are dots or
/// the steps of lines, which may be thinner than a pixel.
fn covered(spots: &[(Point, f32)], [width, height]: [u32; 2], are_lines: bool) -> Vec<f32> {
    let mut plate = vec![0.0_f32; width as usize * height as usize];
    let [width, height] = [width, height].map(|side| side as i32);
    for (at, radius) in spots {
        let (x, y) = (at.x - 0.5, at.y - 0.5);
        // A thin line is a soft one of the right darkness, and a small dot spreads over a pixel.
        let (reach, soft) = match are_lines {
            true if *radius < 0.7 => (1.2, Some((radius * 1.55).min(1.0))),
            false if *radius < 0.6 => {
                let (x, y) = (x.round() as i32, y.round() as i32);
                if x >= 0 && y >= 0 && x < width && y < height {
                    let pixel = &mut plate[(y * width + x) as usize];
                    *pixel = (*pixel + std::f32::consts::PI * radius * radius).min(1.0);
                }
                continue;
            }
            _ => (radius + 0.5, None),
        };
        let first = ((y - reach).ceil() as i32).max(0);
        let last = ((y + reach).floor() as i32).min(height - 1);
        for row in first..=last {
            let dy = row as f32 - y;
            let half = (reach * reach - dy * dy).max(0.0).sqrt();
            let left = ((x - half).ceil() as i32).max(0);
            let right = ((x + half).floor() as i32).min(width - 1);
            if left > right {
                continue;
            }
            let start = (row * width) as usize;
            for column in left..=right {
                let dx = column as f32 - x;
                let far = (dx * dx + dy * dy).sqrt();
                let cover = match soft {
                    Some(dark) => dark * (1.0 - far / reach),
                    None => (radius - far + 0.5).min(1.0),
                };
                let pixel = &mut plate[start + column as usize];
                *pixel = pixel.max(cover);
            }
        }
    }
    plate
}

/// The side of the tile of noise that gives paper and ink their grain, in pixels.
const TILE: usize = 512;

fn noise(seed: u64) -> Vec<f32> {
    let mut dice = Dice::new(seed);
    let raw = Vec::from_iter((0..TILE * TILE).map(|_| dice.roll() - 0.5));
    let mixed = |k: usize| {
        let (x, y) = (k % TILE, k / TILE);
        let near = |dx: usize, dy: usize| raw[(y + dy) % TILE * TILE + (x + dx) % TILE];
        let sides = [TILE - 1, 0, 1];
        let around = sides.iter().flat_map(|dy| sides.map(|dx| near(dx, *dy)));
        around.sum::<f32>() / 2.0 + 0.6 * raw[k]
    };
    (0..TILE * TILE).map(mixed).collect()
}

/// Prints plates, each with its ink, over each other. `grain` is how uneven paper and ink look, from 0 to
/// 1.
fn overprinted(
    plates: &[(Vec<f32>, [u8; 3])],
    paper: [u8; 3],
    [width, height]: [u32; 2],
    grain: f32,
    seed: u64,
) -> RgbImage {
    let noise = noise(seed);
    let absorbed = |ink: [u8; 3]| ink.map(|value| 1.0 - f32::from(value) / 255.0);
    let plates = Vec::from_iter(plates.iter().map(|(plate, ink)| (plate, absorbed(*ink))));
    let mut picture = RgbImage::new(width, height);
    let pixels: &mut [u8] = &mut picture;
    let on_pixel = |(k, pixel): (usize, &mut [u8])| {
        let (x, y) = (k % width as usize, k / width as usize);
        let noise = |dx: usize, dy: usize| noise[(y + dy) % TILE * TILE + (x + dx) % TILE];
        let shade = 1.0 - grain * 0.03 * (noise(0, 0) + 0.5);
        let mut color = paper.map(|value| f32::from(value) * shade);
        for (number, (plate, absorbed)) in plates.iter().enumerate() {
            let cover = plate[k];
            if cover == 0.0 {
                continue;
            }
            let uneven = (noise(61 * number, 137 * (number + 1)) + 0.1).clamp(0.0, 1.0);
            let cover = cover * (1.0 - grain * 0.16 * uneven);
            for (value, absorbed) in color.iter_mut().zip(absorbed) {
                *value *= 1.0 - cover * absorbed;
            }
        }
        for (value, color) in pixel.iter_mut().zip(color) {
            *value = color.round() as u8;
        }
    };
    let row = 3 * width as usize;
    pixels
        .par_chunks_exact_mut(row)
        .enumerate()
        .for_each(|(y, line)| {
            let pixels = line.as_chunks_mut::<3>().0.iter_mut().enumerate();
            pixels.for_each(|(x, pixel)| on_pixel((y * width as usize + x, pixel)));
        });
    picture
}

/// Whether a color is dark, for whoever writes or draws on it.
fn is_dark(color: [u8; 3]) -> bool {
    lab(color)[0] < 0.5
}

/// The finish of what is not printed but written on the print.
fn written(paper: [u8; 3]) -> Finish {
    Finish {
        ground: Some(paper),
        ..Finish::PLAIN
    }
}

fn filled(color: [u8; 3], [width, height]: [u32; 2]) -> RgbImage {
    RgbImage::from_pixel(width, height, Rgb(color))
}
