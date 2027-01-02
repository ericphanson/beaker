//! Measures how far birds move when somebody changes the sizes in an existing scene.
//! Run with the birds.json from the birds example and optionally which=0,1,2,... to select birds.

#[path = "../../beaker-animation/examples/common/cutouts.rs"]
#[allow(dead_code)]
mod cutouts;

use anyhow::{Context, Result};
use beaker_animation::scene::{Choice, Scene, Stage};
use beaker_collage::Sizes;
use cutouts::{choice, read, skin, Options};

fn main() -> Result<()> {
    let args = Vec::from_iter(std::env::args().skip(1));
    let file = args.first().context("Pass the path to birds.json")?;
    let mut birds = read(file, &Options::new(&args[1..]))?;
    for name in birds
        .iter_mut()
        .filter_map(|bird| bird.about.names.as_mut())
    {
        name.traits = beaker::traits::of(&name.scientific);
    }
    let skins = Vec::from_iter(birds.iter().map(skin));
    let size = [1200, 800];
    let diagonal = (size[0] as f32).hypot(size[1] as f32);
    println!("place\tmode\tvisible\tmoved\tresized\tdifferent_from_new");
    for place in Stage::sceneries() {
        let mut choice = Choice {
            size,
            stage: Some(Stage::of(place)),
            most: birds.len(),
            sizes: Sizes::Equal,
            ..choice((0..birds.len() as u32).collect(), 0)
        };
        let mut scene = Scene::new(&birds, &skins, &choice);
        let first = scene.at(0.0, &skins);
        for mode in [Sizes::Natural, Sizes::True, Sizes::Equal] {
            choice.sizes = mode;
            let old = scene.at(0.0, &skins);
            scene = scene.fill(&birds, &skins, &choice);
            let fresh = Scene::new(&birds, &skins, &choice);
            let states = scene.states(0.0);
            let fresh_states = fresh.states(0.0);
            let new = fresh.at(0.0, &skins);
            if fresh.actors.len() != scene.actors.len() {
                eprintln!(
                    "{} {mode:?} {} {}",
                    place.name(),
                    scene.actors.len(),
                    fresh.actors.len()
                );
            }
            let (mut moved, mut resized, mut different) = (0, 0, 0);
            let shown = scene.at(0.0, &skins);
            for now in &shown {
                let was = old
                    .iter()
                    .find(|one| one.bird == now.bird)
                    .context("a bird came")?;
                moved += usize::from((now.base - was.base).length() > 0.01 * diagonal);
                resized += usize::from((now.size - was.size).abs() > 0.01);
                let full = now.size / states[now.actor].as_ref().unwrap().near;
                if let Some(other) = new.iter().find(|one| one.bird == now.bird) {
                    let size = other.size / fresh_states[other.actor].as_ref().unwrap().near;
                    different += usize::from((size - full).abs() > 0.01);
                }
            }
            assert_eq!(shown.len(), old.len());
            if mode == Sizes::Equal {
                assert_eq!(format!("{first:?}"), format!("{shown:?}"));
            }
            println!(
                "{}\t{mode:?}\t{}\t{moved}\t{resized}\t{different}",
                place.name(),
                shown.len()
            );
        }
    }
    Ok(())
}
