//! Finds the joints of the birds in photos and prints them as JSON Lines: the photo, its size, the birds, and the times in
//! milliseconds with and without the joints.
//!
//! Run it with `cargo run --profile fast -p beaker --example joints -- joints.onnx photos/*.jpg`.

use std::env;
use std::path::Path;
use std::time::Instant;

use anyhow::Context;
use beaker::detector::Detector;
use beaker::models::{self, Choice, Role};
use beaker::session::{Device, Model, Options};
use beaker::watch::Watch;
use beaker::{joints, photo};
use serde_json::json;

fn main() -> anyhow::Result<()> {
    let mut args = env::args_os().skip(1);
    let head = args.next().context("usage: joints HEAD.onnx PHOTO...")?;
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
        println!(
            "{}",
            json!({
                "photo": path.to_string_lossy(), "width": width, "height": height, "birds": found.birds, "ms": [plain, with],
            })
        );
        // Everything else is the same.
        found.birds.iter_mut().for_each(|bird| bird.joints = None);
        assert_eq!(found, without, "{}", photo.path.display());
    }
    Ok(())
}
