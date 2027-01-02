//! Measures how well birds can be seen in scenes: a line in JSON for each scene, with the birds at 12 moments of the film.
//!
//! cargo run --profile fast -p beaker-animation --example visible -- BIRDS [OPTION=VALUE ...]
//!
//! BIRDS is the `birds.json` of the example `birds` of `beaker`. Each scene has 12 birds that are drawn by chance from one half of the
//! photos, so that 5 of them sit, 3 are on the ground, 2 in the water and 2 in the air. The backgrounds are those of beaker, or the photos
//! of the file `photos=PHOTOS.json`, a list with the `name`, the path `photo`, the `ratio` of the width to the height, the `birds` that are
//! in the photo, and the `chances` of the model for [`Stage::of_photo`]. Other options: `half=0`, `sets=5` for so many scenes in front of
//! each background, `size=1200x800`, `grow=1` for scenes that begin without birds, which then come one by one, as in the GUI,
//! `only=park-3,farm-0` for some of the scenes, and `draw=DIRECTORY` for their pictures.
//!
//! - `visible` is how well a bird can be seen: its size in percent of the shorter side of the canvas, times how much its colors differ from
//!   the background around it (the mean distance in OKLab, times 100), divided by 6 more than how much the colors of the background
//!   differ from each other there. Compared with 111 birds that we judged by eye, a bird is hard to see below 5, and below 10, one has to
//!   look twice.
//! - `covered` is the part of a bird that birds in front of it cover, and `own` the same for the birds that are in the background.

#[path = "common/cutouts.rs"]
#[allow(dead_code)]
mod cutouts;

use std::sync::Arc;

use anyhow::{Context, Result};
use beaker_animation::scene::{Choice, Light, Painter, Scene, Shown, Stage, Tones};
use beaker_animation::{key, Skin};
use beaker_collage::backdrop::Backdrop;
use beaker_collage::geometry::{Dice, Point, Rect};
use beaker_collage::image::{self, DynamicImage, RgbImage, RgbaImage};
use beaker_collage::Bird;
use rayon::prelude::*;
use serde_json::{json, Value};

use cutouts::{bird, choice, half_of, hash, list, skin, Options};

/// So many birds with these poses are in each scene.
const CAST: [(&[&str], usize); 4] = [
    (&["in_vegetation", "on_structure"], 5),
    (&["on_ground"], 3),
    (&["in_water"], 2),
    (&["flying"], 2),
];
const MOMENTS: usize = 12;

/// A background: its name, what is in it, and the whole picture.
struct Place {
    name: String,
    stage: Stage,
    picture: RgbImage,
}

fn main() -> Result<()> {
    let args = Vec::from_iter(std::env::args().skip(1));
    let [file, rest @ ..] = &args[..] else {
        anyhow::bail!("usage: visible BIRDS [OPTION=VALUE ...]");
    };
    let options = Options::new(rest);
    let half: u32 = options.get("half", 0);
    let all = list(file)?.into_par_iter();
    let all = all.filter(|known| half_of(known) == half && known["pose"].is_string());
    let all = all.map(|known| {
        let bird = bird(file, &known)?;
        Ok((known, skin(&bird), bird))
    });
    let all = all.collect::<Result<Vec<_>>>()?;

    let places = match options.find("photos") {
        Some(photos) => list(photos)?.iter().map(own_photo).collect(),
        None => Stage::sceneries()
            .map(|scenery| {
                Ok(Place {
                    name: scenery.name().into(),
                    stage: Stage::of(scenery),
                    picture: image::load_from_memory(scenery.file())?.into_rgb8(),
                })
            })
            .collect::<Result<Vec<_>>>(),
    }?;
    let sets = options.get("sets", 5_u64);
    let jobs = places
        .iter()
        .flat_map(|place| (0..sets).map(move |seed| (place, seed)));
    let only = options.find("only");
    let jobs = jobs.filter(|(place, seed)| {
        let name = format!("{}-{seed}", place.name);
        only.is_none_or(|only| only.split(',').any(|one| one == name))
    });
    let lines = Vec::from_iter(jobs).into_par_iter();
    let lines = lines.map(|(place, seed)| run(place, seed, &all, &options));
    for line in lines.collect::<Result<Vec<_>>>()? {
        println!("{line}");
    }
    Ok(())
}

fn own_photo(known: &Value) -> Result<Place> {
    let text = |field: &str| {
        known[field]
            .as_str()
            .with_context(|| format!("no `{field}`"))
    };
    let chances: Vec<f32> = serde_json::from_value(known["chances"].clone())?;
    let ratio = serde_json::from_value(known["ratio"].clone())?;
    let birds = serde_json::from_value(known["birds"].clone())?;
    let picture = image::open(text("photo")?)?.into_rgb8();
    Ok(Place {
        name: text("name")?.into(),
        stage: Stage {
            tones: Tones::of(&picture),
            ..Stage::of_photo(&chances, ratio, birds)
        },
        picture,
    })
}

/// OKLab, times 100.
fn lab(color: [f32; 3]) -> [f32; 3] {
    let light = color.map(|value| match value / 255.0 {
        value if value <= 0.04045 => value / 12.92,
        value => libm::powf((value + 0.055) / 1.055, 2.4),
    });
    let sum = |row: [f32; 3], of: [f32; 3]| row[0] * of[0] + row[1] * of[1] + row[2] * of[2];
    let cones = [
        [0.412_221_46, 0.536_332_55, 0.051_445_995],
        [0.211_903_5, 0.680_699_5, 0.107_396_96],
        [0.088_302_46, 0.281_718_85, 0.629_978_7],
    ];
    let cones = cones.map(|row| libm::cbrtf(sum(row, light)));
    let rows = [
        [0.210_454_26, 0.793_617_8, -0.004_072_047],
        [1.977_998_5, -2.428_592_2, 0.450_593_7],
        [0.025_904_037, 0.782_771_77, -0.808_675_77],
    ];
    rows.map(|row| 100.0 * sum(row, cones))
}

fn mean(colors: impl Iterator<Item = [f32; 3]>) -> [f32; 3] {
    let (sum, count) = colors.fold(([0.0; 3], 0.0_f32), |(sum, count), color| {
        ([0, 1, 2].map(|k| sum[k] + color[k]), count + 1.0)
    });
    sum.map(|sum| sum / count.max(1.0))
}

fn apart(a: [f32; 3], b: [f32; 3]) -> f32 {
    [0, 1, 2]
        .map(|k| (a[k] - b[k]).powi(2))
        .iter()
        .sum::<f32>()
        .sqrt()
}

/// A bird as a grid of cells.
struct Shape {
    /// How large they are, in units.
    step: f32,
    /// The middles of the cells that are inside of it, in units, and their colors.
    points: Vec<Point>,
    colors: Vec<[f32; 3]>,
    /// The cells around it.
    around: Vec<Point>,
}

impl Shape {
    fn of(bird: &Bird, light: Light) -> Self {
        /// So many cells are beside each other on the longer side, and so many are around it on each side.
        const ACROSS: f32 = 32.0;
        const FAR: i32 = 8;
        let mut pixels = RgbaImage::clone(&bird.pixels);
        light.shine(&mut pixels);
        let side = pixels.width().max(pixels.height()) as f32 / ACROSS;
        let [columns, rows] =
            [pixels.width(), pixels.height()].map(|all| (all as f32 / side).ceil() as i32);
        let mut sums = vec![[0.0_f32; 5]; (columns * rows) as usize];
        for (x, y, pixel) in pixels.enumerate_pixels() {
            let [x, y] = [x, y].map(|at| (at as f32 / side) as i32);
            let sum = &mut sums[(y * columns + x) as usize];
            let [r, g, b, alpha] = pixel.0.map(f32::from);
            let values = [r * alpha, g * alpha, b * alpha, alpha, 255.0];
            sum.iter_mut()
                .zip(values)
                .for_each(|(sum, value)| *sum += value);
        }
        let sum = |x: i32, y: i32| sums[(y * columns + x) as usize];
        let cover = |x: i32, y: i32| {
            let is_in = (0..columns).contains(&x) && (0..rows).contains(&y);
            is_in.then(|| sum(x, y)[3] / sum(x, y)[4].max(1.0))
        };
        let at = |(x, y): &(i32, i32)| {
            bird.to_units(Point::new(*x as f32 + 0.5, *y as f32 + 0.5) * side)
        };
        let all = (-FAR..rows + FAR).flat_map(|y| (-FAR..columns + FAR).map(move |x| (x, y)));
        let all = Vec::from_iter(all.map(|(x, y)| ((x, y), cover(x, y).unwrap_or(0.0))));
        let inside = all.iter().filter(|(_, cover)| *cover > 0.5);
        let inside = Vec::from_iter(inside.map(|(cell, _)| *cell));
        let is_near = |(x, y): &(i32, i32)| {
            let far = |(u, v): &(i32, i32)| (u - x).pow(2) + (v - y).pow(2);
            inside.iter().any(|cell| far(cell) <= FAR * FAR)
        };
        let around = all.iter().filter(|(_, cover)| *cover < 0.1);
        let around = around.map(|(cell, _)| cell).filter(|cell| is_near(cell));
        let colors = inside.iter().map(|(x, y)| {
            let sum = sum(*x, *y);
            lab([0, 1, 2].map(|k| sum[k] / sum[3]))
        });
        Self {
            step: side / bird.unit,
            points: inside.iter().map(at).collect(),
            colors: colors.collect(),
            around: around.map(at).collect(),
        }
    }

    /// How much the colors of the bird differ from the mean color around it, compared with how much those around it do. `None` if
    /// most of that is outside of the canvas.
    fn stands_out(&self, shown: &Shown, behind: impl Fn(Point) -> Option<[f32; 3]>) -> Option<f32> {
        let around = self.around.iter();
        let around = around.filter_map(|at| behind(shown.to_canvas(*at)).map(lab));
        let around = Vec::from_iter(around);
        if 2 * around.len() < self.around.len() {
            return None;
        }
        let middle = mean(around.iter().copied());
        let squares = around.iter().map(|color| apart(*color, middle).powi(2));
        let spread = (squares.sum::<f32>() / around.len() as f32).sqrt();
        let own = self.colors.iter().map(|color| apart(*color, middle));
        Some(own.sum::<f32>() / self.colors.len() as f32 / (6.0 + spread))
    }
}

/// The line of one scene, and its picture if somebody wants it.
fn run(place: &Place, seed: u64, all: &[(Value, Skin, Bird)], options: &Options) -> Result<Value> {
    let name = format!("{}-{seed}", place.name);
    let mut dice = Dice::new(hash(&name).into());
    let (mut keys, mut skins, mut birds) = (Vec::new(), Vec::new(), Vec::new());
    for (poses, count) in CAST {
        let suits = |known: &Value| {
            known["pose"]
                .as_str()
                .is_some_and(|pose| poses.contains(&pose))
        };
        let mut left = Vec::from_iter(all.iter().filter(|(known, ..)| suits(known)));
        for _ in 0..count.min(left.len()) {
            let (known, skin, bird) = left.swap_remove(dice.below(left.len()));
            keys.push(key(known["file"].as_str().unwrap_or_default(), 0));
            skins.push(skin.clone());
            birds.push(bird.clone());
        }
    }
    let size: String = options.get("size", "1200x800".into());
    let (width, height) = size.split_once('x').context("a size is like 1200x800")?;
    let size = [width.parse()?, height.parse()?];
    let choice = Choice {
        stage: Some(place.stage.clone()),
        size,
        ..choice(keys, seed)
    };
    let scene = match options.get("grow", 0) {
        0 => Scene::new(&birds, &skins, &choice),
        _ => {
            let coming = |first: usize| Choice {
                coming: (first..birds.len()).collect(),
                ..choice.clone()
            };
            let first = Scene::new(&birds, &skins, &coming(0));
            (1..=birds.len()).fold(first, |scene, count| {
                scene.fill(&birds, &skins, &coming(count))
            })
        }
    };

    let shapes = Vec::from_iter(birds.iter().map(|bird| Shape::of(bird, scene.light)));
    let backdrop = Backdrop::new(place.picture.clone(), Point::default());
    let behind = backdrop.part(scene.part, size);
    let color = |at: Point| {
        let [x, y] = [at.x, at.y].map(|at| at.floor() as i64);
        let is_in = (0..size[0].into()).contains(&x) && (0..size[1].into()).contains(&y);
        is_in.then(|| {
            let [r, g, b, _] = behind.get_pixel(x as u32, y as u32).0;
            [r, g, b].map(f32::from)
        })
    };
    let mut seen = vec![Vec::new(); scene.actors.len()];
    let mut own = vec![Vec::new(); scene.own.len()];
    let times = (0..MOMENTS).map(|k| (k as f32 + 0.5) / MOMENTS as f32 * scene.seconds);
    for time in times {
        let shown = scene.at(time, &skins);
        let on_canvas = |one: &Shown| {
            let points = shapes[one.bird].points.iter();
            Vec::from_iter(points.map(|at| one.to_canvas(*at)))
        };
        let points = Vec::from_iter(shown.iter().map(on_canvas));
        // Which part of these places has one of these birds in front of it.
        let covered = |places: &[Point], first: usize| {
            let is_covered = |at: &Point| {
                (first..shown.len()).any(|k| {
                    let step = shapes[shown[k].bird].step * shown[k].size;
                    points[k]
                        .iter()
                        .any(|own| (*own - *at).length() < 0.75 * step)
                })
            };
            places.iter().filter(|at| is_covered(at)).count() as f32 / places.len().max(1) as f32
        };
        for (k, one) in shown.iter().enumerate() {
            let Some(stands_out) = shapes[one.bird].stands_out(one, color) else {
                continue;
            };
            let area = Rect::around(points[k].iter().copied());
            let wide = (area.size().x * area.size().y).sqrt() / size[0].min(size[1]) as f32;
            let visible = 100.0 * wide * stands_out;
            let area = [area.left, area.top, area.right, area.bottom].map(f32::round);
            let covered = covered(&points[k], k + 1);
            seen[one.actor].push(json!({
                "visible": visible, "time": time, "covered": covered, "area": area,
            }));
        }
        for (own, area) in own.iter_mut().zip(&scene.own) {
            let side = |k: u32| (k as f32 + 0.5) / 12.0;
            let grid = (0..144).map(|k| {
                let (x, y) = (side(k % 12), side(k / 12));
                Point::new(area.left + x * area.size().x, area.top + y * area.size().y)
            });
            own.push(covered(&Vec::from_iter(grid), 0));
        }
    }
    if let Some(directory) = options.find("draw") {
        let time = options.get("time", scene.best(&birds, &skins));
        let none = vec![None; scene.own.len()];
        let painter = Painter::new(
            Arc::new(scene.clone()),
            &birds,
            skins.into(),
            place.picture.clone(),
            &none,
            None,
            size,
        );
        let picture = DynamicImage::from(painter.picture(time)).into_rgb8();
        picture.save(format!("{directory}/{name}.jpg"))?;
    }
    let actors = scene.actors.iter().zip(seen).map(|(actor, seen)| {
        json!({"bird": actor.bird, "role": format!("{:?}", actor.role), "seen": seen})
    });
    let sides = |area: &Rect| [area.left, area.top, area.right, area.bottom].map(f32::round);
    let own = scene.own.iter().zip(own);
    Ok(json!({
        "scene": name,
        "birds": Vec::from_iter(actors),
        "own": Vec::from_iter(own.map(|(area, covered)| json!({"area": sides(area), "covered": covered}))),
        "left_out": scene.left_out.len(),
    }))
}
