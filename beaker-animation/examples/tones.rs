//! Measures the lightness of each part of our own backgrounds. `just small` runs it, so do that after changing a background.
//!
//! cargo run --profile fast -p beaker-animation --example tones

use anyhow::Result;
use beaker_animation::scene::{Stage, Tones};
use beaker_collage::image;

fn main() -> Result<()> {
    let mut all = Vec::new();
    for scenery in Stage::sceneries() {
        let picture = image::load_from_memory(scenery.file())?;
        all.extend(Tones::of(&picture.into_rgb8()).values());
    }
    let file = concat!(env!("CARGO_MANIFEST_DIR"), "/src/scene/tones.bin");
    Ok(std::fs::write(file, all)?)
}
