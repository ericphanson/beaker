//! Measures which place beaker chooses behind birds, in a scene and in a collage, and how well the two suit each other.
//!
//! cargo run --profile fast -p beaker-animation --example places -- BIRDS [OPTION=VALUE ...]
//!
//! BIRDS is the `birds.json` of the example `birds` of `beaker`. Each of the `sets=200` has 1 to `most=12` birds that are drawn by
//! chance from one half of the photos. Options: `half=0`, `pose=flying` and `habitat=forest` for birds like these only, and `first=0`
//! for the seed of the first set.

#[path = "common/cutouts.rs"]
#[allow(dead_code)]
mod cutouts;

use std::collections::BTreeMap;

use anyhow::Result;
use beaker_animation::scene::{Choice, Scene, Stage};
use beaker_animation::{key, Skin};
use beaker_collage::backdrop::best;
use beaker_collage::geometry::Dice;
use beaker_collage::pose::Habitat;
use beaker_collage::traits::Habitat as Home;
use beaker_collage::{Bird, Scenery};
use rayon::prelude::*;
use serde_json::Value;

use cutouts::{bird, choice, half_of, list, skin, Options};

/// What is counted for the scenes or for the collages.
#[derive(Default)]
struct Count {
    places: BTreeMap<&'static str, usize>,
    /// How many birds there are, and how many of them are left out.
    birds: [usize; 2],
    /// How many species with a known habitat there are, and how many of them live in such a place.
    species: [usize; 2],
}

fn main() -> Result<()> {
    let args = Vec::from_iter(std::env::args().skip(1));
    let [file, rest @ ..] = &args[..] else {
        anyhow::bail!("usage: places BIRDS [OPTION=VALUE ...]");
    };
    let options = Options::new(rest);
    let half: u32 = options.get("half", 0);
    let is_like = |known: &Value, field| options.find(field).is_none_or(|one| known[field] == one);
    let all = list(file)?;
    let all = all.iter().filter(|known| {
        half_of(known) == half && is_like(known, "pose") && is_like(known, "habitat")
    });
    let all = Vec::from_iter(all).into_par_iter().map(|known| {
        let bird = bird(file, known)?;
        let key = key(known["file"].as_str().unwrap_or_default(), 0);
        Ok((key, skin(&bird), bird))
    });
    let all = all.collect::<Result<Vec<_>>>()?;
    anyhow::ensure!(!all.is_empty(), "there are no such birds in this half");

    let (first, most) = (options.get("first", 0_u64), options.get("most", 12));
    let sets = first..first + options.get("sets", 200);
    let made = Vec::from_par_iter(sets.into_par_iter().map(|seed| {
        let (mut dice, mut left) = (Dice::new(seed), Vec::from_iter(&all));
        let count = (1 + dice.below(most)).min(left.len());
        let drawn = (0..count).map(|_| left.swap_remove(dice.below(left.len())).clone());
        let (keys, rest): (Vec<u32>, Vec<(Skin, Bird)>) =
            drawn.map(|(key, skin, bird)| (key, (skin, bird))).unzip();
        let (skins, birds): (Vec<Skin>, Vec<Bird>) = rest.into_iter().unzip();
        let choice = Choice {
            most,
            ..choice(keys, seed)
        };
        let scene = Scene::new(&birds, &skins, &choice);
        let in_collage = best(&Vec::from_iter(&birds), seed);
        (birds, scene, in_collage)
    }));

    let mut counts = [Count::default(), Count::default()];
    for (birds, scene, in_collage) in &made {
        let in_scene = scene.stage.scenery.expect("it is a picture of beaker");
        let left_out = [scene.left_out.len(), 0];
        for ((count, place), out) in counts.iter_mut().zip([in_scene, *in_collage]).zip(left_out) {
            *count.places.entry(place.name()).or_default() += 1;
            count.birds[0] += birds.len();
            count.birds[1] += out;
            let known = birds.iter().filter_map(|bird| {
                let names = bird.about.names.as_ref()?;
                Some((&names.scientific, names.traits?.habitat?))
            });
            for (_, home) in BTreeMap::from_iter(known) {
                count.species[0] += 1;
                count.species[1] += usize::from(suits(place, home));
            }
        }
    }
    for (what, count) in ["scenes", "collages"].into_iter().zip(counts) {
        let share = |[all, some]: [usize; 2]| 100.0 * some as f32 / all.max(1) as f32;
        let mut places = Vec::from_iter(count.places);
        places.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
        let places = places.iter().map(|(name, count)| format!("{name} {count}"));
        println!("{what}: {}", Vec::from_iter(places).join(", "));
        let [out, suits] = [count.birds, count.species].map(share);
        println!("  {out:.1}% of the birds are left out, {suits:.1}% of the species live in such a place");
    }
    Ok(())
}

/// Whether a species from this habitat lives in such a place.
fn suits(place: Scenery, home: Home) -> bool {
    use Habitat::*;
    let alike: &[Habitat] = match home {
        Home::Desert | Home::Grassland => &[OpenLand],
        Home::Rock => &[RockOrSnow],
        Home::Shrubland => &[OpenLand, Forest],
        Home::Woodland => &[Forest, TownOrGarden],
        Home::Forest => &[Forest],
        Home::HumanModified => &[TownOrGarden, OpenLand],
        Home::Wetland | Home::River => &[Wetland, OpenWater],
        Home::Coast => &[Shore, OpenWater],
        Home::Sea => &[OpenWater, Shore],
    };
    let origin = place.origin();
    let shows = origin.habitats.iter().chain(origin.suits).copied();
    let of_stage = origin.stage.map(|_| Stage::of(place).habitats);
    let mut shows = shows.chain(of_stage.into_iter().flatten());
    shows.any(|one| alike.contains(&one))
}
