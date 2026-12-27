//! Identifies the birds in photos.
//!
//! Run it with `cargo run --release --example names -- photos/*.jpg`.

use std::env;
use std::sync::Mutex;

use beaker::detector::Detector;
use beaker::models::{self, Choice, Role};
use beaker::photo;
use beaker::session::{Model, Options};
use beaker::species::{line, Namer, SURE};
use beaker::watch::{Stage, Watch};

fn main() -> anyhow::Result<()> {
    // Shows the progress of downloading and loading the models on one line of the terminal.
    let stage = Mutex::new(Stage::default());
    let watch = Watch {
        tell: &|event| {
            let mut stage = stage.lock().unwrap();
            stage.hear(event);
            let text = stage.text().map_or(String::new(), |(text, _)| text);
            eprint!("\r\x1b[K{text}");
        },
        ..Watch::default()
    };
    let open = |role| {
        let file = models::locate(role, &Choice::from_env(role), &watch)?;
        Model::open(&file, Options::default(), &watch)
    };
    let detector = Detector::new(open(Role::Detect)?)?;
    let namer = Namer::new(open(Role::Identify)?, SURE)?;

    for path in env::args_os().skip(1) {
        let photo = match photo::read(path.as_ref()) {
            Ok(photo) => photo,
            Err(error) => {
                eprintln!("{error:#}");
                continue;
            }
        };
        let mut birds = detector.find(&photo, Default::default())?.birds;
        namer.name(&photo, photo.taken, &mut birds, None, false)?;
        println!("{}: {}", photo.path.display(), line(&birds));
    }
    Ok(())
}
