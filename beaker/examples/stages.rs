//! stages [--birds] PHOTO...: the stages that beaker finds in photos, as a list for `models/detector/training/stages/check.py`.
use beaker::animation::scene::Stage;
use beaker::detector::Detector;
use beaker::models::{locate, Choice, Role};
use beaker::session::{Device, Model, Options};
use beaker::{photo, surfaces};
use serde_json::{json, Value};
fn main() -> anyhow::Result<()> {
    let mut args = std::env::args_os().skip(1).peekable();
    let with_birds = args.next_if(|arg| arg == "--birds").is_some();
    let watch = Default::default();
    let [detector, head] = [Role::Detect, Role::Surfaces].map(Choice::from_env);
    let finder = surfaces::Finder::open(&detector, &head, Some(2), &watch)?;
    let file = locate(Role::Detect, &detector, &watch)?;
    let options = Options {
        device: Device::Cpu,
        threads: Some(2),
    };
    let detector = Detector::new(Model::open(&file, options, &watch)?)?;
    let mut all = Vec::new();
    for path in args {
        let photo = photo::read(path.as_ref())?;
        let (w, h) = photo.pixels.dimensions();
        let [w, h] = [w, h].map(|side| side as f32);
        let birds = match with_birds {
            true => detector.find(&photo, Default::default())?.birds,
            false => Vec::new(),
        };
        let birds = birds
            .iter()
            .map(|b| &b.body.bbox)
            .map(|b| [b.x1 / w, b.y1 / h, b.x2 / w, b.y2 / h]);
        let stage = Stage::of_photo(&finder.find(&photo)?, w / h, birds.collect());
        let mut value: Value = serde_json::to_value(&stage)?;
        value["name"] = json!(photo.path.file_stem().unwrap().to_string_lossy());
        all.push(value);
    }
    println!("{}", json!(all));
    Ok(())
}
