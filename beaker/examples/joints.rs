//! Finds the joints of the birds in photos and prints them as JSON Lines: the photo, its size, the birds, and the times in
//! milliseconds with and without the joints.
//!
//! Run it with `cargo run --profile fast -p beaker --example joints -- joints.onnx photos/*.jpg`. With `--short` before the
//! photos, it prints only x, y, `seen` and `sure` of each joint, by the names of the photos.

use std::collections::BTreeMap;
use std::env;
use std::path::Path;
use std::time::Instant;

use anyhow::Context;
use beaker::collage::joints::Joints;
use beaker::collage::Point;
use beaker::detector::Detector;
use beaker::models::{self, Choice, Role};
use beaker::session::{Device, Model, Options};
use beaker::watch::Watch;
use beaker::{joints, photo};
use serde_json::json;

fn main() -> anyhow::Result<()> {
    let mut args = env::args_os().skip(1).peekable();
    let head = args.next().context("usage: joints HEAD.onnx PHOTO...")?;
    let is_short = args.next_if(|arg| arg == "--short").is_some();
    let mut short = BTreeMap::new();
    let threads = Some(2);
    let watch = Watch::default();
    let file = models::locate(Role::Detect, &Choice::from_env(Role::Detect), &watch)?;
    let options = Options {
        device: Device::Cpu,
        threads,
    };
    let plain = Detector::new(Model::open(&file, options, &watch)?)?;
    let detector = joints::open(&file, Path::new(&head), threads)?;
    for path in args {
        let photo = photo::read(path.as_ref())?;
        let time = |detector: &Detector| {
            let start = Instant::now();
            let found = detector.find(&photo, Default::default());
            found.map(|found| (found, start.elapsed().as_secs_f64() * 1e3))
        };
        let (without, plain) = time(&plain)?;
        let (mut found, with) = time(&detector)?;
        let (width, height) = photo.pixels.dimensions();
        if is_short {
            let joints = found.birds.iter().filter_map(|bird| bird.joints);
            let name = photo.path.file_name().unwrap_or_default();
            short.insert(
                name.to_string_lossy().into_owned(),
                joints.map(numbers).collect(),
            );
        } else {
            println!(
                "{}",
                json!({
                    "photo": path.to_string_lossy(), "width": width, "height": height, "birds": found.birds, "ms": [plain, with],
                })
            );
        }
        // Everything else is the same.
        found.birds.iter_mut().for_each(|bird| bird.joints = None);
        assert_eq!(found, without, "{}", photo.path.display());
    }
    if is_short {
        let line = |(name, birds): (&String, &Vec<_>)| format!("{}: {}", json!(name), json!(birds));
        println!(
            "{{\n{}\n}}",
            Vec::from_iter(short.iter().map(line)).join(",\n")
        );
    }
    Ok(())
}

fn numbers(joints: Joints) -> Vec<[f64; 4]> {
    let first = [joints.bill, joints.neck, joints.tail_base, joints.tail];
    let limbs = joints.legs.into_iter().chain(joints.wings).flatten();
    let round = |value: f32, parts: f64| (f64::from(value) * parts).round() / parts;
    let numbers = first.into_iter().chain(limbs).map(|mark| {
        let Point { x, y } = mark.at;
        [
            round(x, 10.0),
            round(y, 10.0),
            round(mark.seen, 10.0),
            round(mark.sure, 100.0),
        ]
    });
    numbers.collect()
}
