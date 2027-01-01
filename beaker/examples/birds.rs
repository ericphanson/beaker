//! Cuts the birds out of photos and writes down everything that the models know about them, for trying out collages and
//! animations without running the models again.
//!
//! Run it with `cargo run --profile fast -p beaker --example birds -- OUT [LARGEST] < photos.txt`, where `photos.txt` has the
//! path of a photo in each line. OUT gets a PNG for each bird and `birds.json`, a list of objects with the `file` and the
//! fields of `About`. Birds whose longer side has more than LARGEST pixels are reduced (default: 700). Birds without a clear
//! outline are left out. Set `BEAKER_JOINTS_MODEL_PATH` to get their joints as well.

use std::env;
use std::io::stdin;
use std::path::PathBuf;

use anyhow::Context;
use beaker::collage::cut_out;
use beaker::cutout::Cutter;
use beaker::detector::Detector;
use beaker::models::{self, Choice, Role};
use beaker::session::{Device, Model, Options};
use beaker::species::{Namer, SURE};
use beaker::watch::Watch;
use beaker::{joints, photo};
use serde_json::json;

fn main() -> anyhow::Result<()> {
    let mut args = env::args().skip(1);
    let out = PathBuf::from(
        args.next()
            .context("usage: birds OUT [LARGEST] < photos.txt")?,
    );
    let largest = args.next().map_or(Ok(700), |text| text.parse())?;
    std::fs::create_dir_all(&out)?;
    let options = Options {
        device: Device::Cpu,
        threads: Some(3),
    };
    let watch = Watch::default();
    let locate = |role| models::locate(role, &Choice::from_env(role), &watch);
    let open = |role| Model::open(&locate(role)?, options, &watch);
    let detector = match env::var_os(joints::VARIABLE) {
        Some(head) => joints::open(&locate(Role::Detect)?, head.as_ref(), options.threads)?,
        None => Detector::new(open(Role::Detect)?)?,
    };
    let namer = Namer::new(open(Role::Identify)?, SURE)?;
    let cutter = Cutter::new(open(Role::Cutout)?)?;
    let mut all = Vec::new();
    for path in stdin().lines() {
        let path = path?;
        let photo = photo::read(path.as_ref())?;
        let mut found = detector.find(&photo, Default::default())?;
        namer.name(&photo, photo.taken, &mut found.birds, None, false)?;
        let cut = cut_out(&photo, &found.birds, &cutter, Some(largest))?;
        let name = photo.path.file_stem().unwrap_or_default().to_string_lossy();
        for (k, mut bird) in cut.into_iter().flatten().enumerate() {
            bird.about.habitat = found.habitat.map(|habitat| habitat.name);
            bird.about.habitat_sure = found.habitat.map(|habitat| habitat.confidence);
            let file = format!("{name}-{k}.png");
            bird.pixels.save(out.join(&file))?;
            let mut about = serde_json::to_value(&bird.about)?;
            about["file"] = json!(file);
            all.push(about);
        }
        // So that nothing is lost if it is stopped.
        std::fs::write(out.join("birds.json"), serde_json::to_string_pretty(&all)?)?;
        eprintln!("{path}: {} birds so far", all.len());
    }
    Ok(())
}
