//! Prints how long each step takes for 10, 40 and 100 made-up birds, as the median of several runs.
//!
//! cargo run --release -p beaker-collage --example speed
//!
//! With RAYON_NUM_THREADS=1 it runs on one thread, as in a browser. The number after the layouts stands for all places that they
//! have found. It stays the same if a change only makes them faster.

use std::cell::RefCell;
use std::hash::{DefaultHasher, Hasher};
use std::hint::black_box;
use std::time::Instant;

use anyhow::Result;
use beaker_collage::motion::Motion;
use beaker_collage::pattern::{Choices, Pattern};
use beaker_collage::print::{print, Print, Scene, Technique};
use beaker_collage::{arrange, geometry, made_up, Bird, Finish, Layout, Look, Point, Style};

const RUNS: u64 = 5;
const SIZE: [u32; 2] = [1800, 1200];
const FRAMES: u32 = 60;

fn main() -> Result<()> {
    println!("milliseconds on {} x {} pixels\n", SIZE[0], SIZE[1]);
    let sets = [10, 40, 100].map(made_up::birds);
    row("birds", sets.each_ref().map(|birds| birds.len() as f32));
    let measure = |name: &str, step: &dyn Fn(&[Bird]) -> Result<f32>| -> Result<()> {
        let [few, some, many] = &sets;
        row(name, [step(few)?, step(some)?, step(many)?]);
        Ok(())
    };
    let all_places = RefCell::new(DefaultHasher::new());
    for layout in Layout::ALL {
        let name = layout.name();
        let style = Style::of(layout);
        measure(name, &|birds| {
            median(|seed| {
                let style = Style {
                    seed,
                    ..style.clone()
                };
                let found = arrange(birds, SIZE, &style, &|_| true)?;
                let places = format!("{:?}", found.places);
                all_places.borrow_mut().write(places.as_bytes());
                Ok(())
            })
        })?;
    }
    println!("(places)   {:016x}", all_places.borrow().finish());
    let style = Style::of(Layout::Packed);
    // The pointer goes around the middle of the canvas, and all birds follow it.
    let middle = Point::new(SIZE[0] as f32, SIZE[1] as f32) * 0.5;
    let pointer = |frame: u32| Look::At(middle + Point::toward(6.0 * frame as f32) * 300.0);
    measure("(a frame)", &|birds| {
        let packed = arrange(birds, SIZE, &style, &|_| true)?;
        let mut moving = Motion::new(&packed.places);
        let all = median(|_| {
            for frame in 0..FRAMES {
                let target = Some((pointer(frame), style.aiming()));
                black_box(moving.step(birds, target, 1.0 / 60.0));
            }
            Ok(())
        })?;
        Ok(all / FRAMES as f32)
    })?;
    measure("(picture)", &|birds| {
        let packed = arrange(birds, SIZE, &style, &|_| true)?;
        median(|_| {
            black_box(packed.picture(birds, &Finish::default()));
            Ok(())
        })
    })?;
    for pattern in Pattern::ALL {
        measure(pattern.name(), &|birds| {
            median(|seed| {
                let choices = Choices {
                    seed,
                    ..Choices::default()
                };
                let picture = pattern.picture(birds, SIZE, &choices, &|_| true);
                picture.map(drop)
            })
        })?;
    }
    // These include the scene, in which the birds are drawn.
    for technique in Technique::ALL {
        measure(technique.name(), &|birds| {
            let packed = arrange(birds, SIZE, &style, &|_| true)?;
            median(|_| {
                let scene = Scene::of(&packed, birds);
                print(&scene, &Print::of(technique), &|_, _| true).map(drop)
            })
        })?;
    }
    Ok(())
}

fn row(name: &str, values: [f32; 3]) {
    let [few, some, many] = values;
    println!("{name:<10} {few:>8.1} {some:>8.1} {many:>8.1}");
}

/// The median time of several runs, which get their numbers as seeds.
fn median(mut run: impl FnMut(u64) -> Result<()>) -> Result<f32> {
    let times = (0..RUNS).map(|seed| {
        let start = Instant::now();
        run(seed)?;
        Ok(1000.0 * start.elapsed().as_secs_f32())
    });
    let times = times.collect::<Result<Vec<_>>>()?;
    Ok(geometry::median(times).unwrap_or(0.0))
}
