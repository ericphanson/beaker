//! Compares scenes that are planned with the first few birds, to which the others come later, with scenes of all birds at once.
//!
//! cargo run --profile fast -p beaker-animation --example grow -- BIRDS [OPTION=VALUE ...]
//!
//! BIRDS is the `birds.json` of the example `birds` of `beaker`. Options: `set=dev` for the birds with even numbers or `set=test`
//! for the others, `first=5`, `all=20` and `most=12` for the numbers of birds, `scenes=100`, and `size=840x560`.

#[path = "common/cutouts.rs"]
mod cutouts;

use std::collections::{BTreeMap, BTreeSet};

use anyhow::Result;
use beaker_animation::scene::{Changes, Choice, Plot, Scene};
use beaker_animation::{key, Skin, SECONDS};
use beaker_collage::geometry::median;
use beaker_collage::Bird;
use rayon::prelude::*;

use cutouts::{bird, list, lively, skin, Options};

/// What a way of planning gives on average.
#[derive(Default, Clone, Copy)]
struct Sums {
    birds: f32,
    /// The size of the bird in the middle, as a part of the shorter side.
    size: f32,
    /// How many of the birds are half behind another one.
    covered: f32,
    /// The scenes in which so few birds have a place that they look empty.
    empty: f32,
}

fn main() -> Result<()> {
    let args = Vec::from_iter(std::env::args().skip(1));
    let [file, rest @ ..] = &args[..] else {
        anyhow::bail!("usage: grow BIRDS [OPTION=VALUE ...]");
    };
    let options = Options::new(rest);
    let odd = usize::from(options.get("set", "dev".to_string()) == "test");
    let [first, all, most, scenes]: [usize; 4] =
        [("first", 5), ("all", 20), ("most", 12), ("scenes", 100)]
            .map(|(name, usual)| options.get(name, usual));
    let size = options.get("size", "840x560".to_string());
    let size = size.split_once('x').expect("a size such as 840x560");
    let size = [size.0.parse()?, size.1.parse()?];
    let known = list(file)?;
    let those = known.iter().enumerate().filter(|(k, _)| k % 2 == odd);
    let those = Vec::from_iter(those.map(|(_, known)| known));
    let birds = those.par_iter().filter_map(|known| bird(file, known).ok());
    let birds: Vec<(Bird, Skin)> = birds.map(|bird| (bird.clone(), skin(&bird))).collect();
    let ways = [
        ("all at once", None),
        ("first ones", Some(0)),
        (
            "first ones, others expected",
            Some(all.saturating_sub(first)),
        ),
    ];
    println!("{} birds, {scenes} scenes of each kind", birds.len());
    for plot in [Plot::Roam, Plot::Rest] {
        for (name, to_come) in ways {
            let one = |seed: usize| {
                // Each bird gets a place in the order by chance, and the birds with the first places are in the scene.
                let mut order = Vec::from_iter(0..birds.len());
                order.sort_by_key(|k| key(&format!("{seed} {k}"), 0));
                order.truncate(all);
                let own = Vec::from_iter(order.iter().map(|k| birds[*k].0.clone()));
                let skins = Vec::from_iter(order.iter().map(|k| birds[*k].1.clone()));
                let later = match to_come {
                    Some(_) => (first..own.len()).collect(),
                    None => Vec::new(),
                };
                let choice = Choice {
                    stage: None,
                    size,
                    seconds: SECONDS,
                    seed: seed as u64,
                    lively: lively(&options),
                    wind: 1.0,
                    wishes: BTreeMap::new(),
                    plot,
                    light: 1.0,
                    most,
                    to_come: to_come.unwrap_or(0),
                    there: Vec::new(),
                    wanted: Vec::new(),
                    shots: Vec::new(),
                    keys: order.iter().map(|k| *k as u64).collect(),
                    changes: Changes {
                        new: later,
                        ..Changes::default()
                    },
                };
                let scene = Scene::new(&own, &skins, &choice);
                (measure(&scene, &skins), scene.stage.scenery)
            };
            let all: Vec<_> = (0..scenes).into_par_iter().map(one).collect();
            let mean = |of: fn(&Sums) -> f32| {
                all.iter().map(|(sums, _)| of(sums)).sum::<f32>() / scenes as f32
            };
            let places = BTreeSet::from_iter(
                all.iter()
                    .filter_map(|(_, place)| place.map(|one| one.name())),
            );
            let count = |name: &str| {
                all.iter()
                    .filter(|(_, place)| place.is_some_and(|one| one.name() == name))
                    .count()
            };
            let places =
                Vec::from_iter(places.iter().map(|name| format!("{name} {}", count(name))));
            println!(
                "{plot:?}, {name}: {:.1} birds, size {:.3}, {:.1}% covered, {:.0}% with fewer than half; {}",
                mean(|sums| sums.birds),
                mean(|sums| sums.size),
                100.0 * mean(|sums| sums.covered),
                100.0 * mean(|sums| sums.empty),
                places.join(", ")
            );
        }
    }
    return Ok(());

    fn measure(scene: &Scene, skins: &[Skin]) -> Sums {
        const MOMENTS: usize = 24;
        let (mut covered, mut seen) = (0, 0);
        for k in 0..MOMENTS {
            let shown = scene.at(k as f32 * SECONDS / MOMENTS as f32, skins);
            seen += shown.len();
            for (n, a) in shown.iter().enumerate() {
                let mut front = shown[n + 1..].iter();
                covered +=
                    usize::from(front.any(|b| (a.at - b.at).length() < 0.7 * a.size.min(b.size)));
            }
        }
        let side = scene.size[0].min(scene.size[1]) as f32;
        let count = scene.actors.len();
        let sizes = scene
            .actors
            .iter()
            .filter_map(|actor| scene.largest(actor.bird));
        Sums {
            birds: count as f32,
            size: median(sizes).unwrap_or(0.0) / side,
            covered: covered as f32 / seen.max(1) as f32,
            empty: f32::from(u8::from(count < 6)),
        }
    }
}
