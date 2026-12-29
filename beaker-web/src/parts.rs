//! Runs and times everything that beaker does with a photo without a model, to compare browsers with a native build. Both
//! `page.rs` and `examples/parts.rs` use it.

use std::hash::{DefaultHasher, Hasher};

use anyhow::{Context, Result};
use beaker::geometry::BBox;
use beaker::sharpness::{measure, Sharpness};
use beaker::{outputs, overlay, photo};
use serde::Serialize;

/// Everything but `times` should be the same on every machine.
#[derive(Serialize)]
struct Parts {
    photo: String,
    size: (u32, u32),
    has_alpha: bool,
    pixels: String,
    taken: Option<String>,
    focal_mm: Option<f32>,
    place: Option<(f64, f64)>,
    exif: Option<usize>,
    profile: Option<usize>,
    whole: Option<Sharpness>,
    middle: Option<Sharpness>,
    thumbnail: String,
    crop_jpg: String,
    crop_png: String,
    /// Milliseconds.
    times: Vec<(&'static str, f64)>,
}

/// The results for one photo as JSON. `clock` returns milliseconds.
pub fn parts(bytes: &[u8], name: &str, clock: impl Fn() -> f64) -> Result<String> {
    let mut times = Vec::new();
    let mut start = clock();
    let mut lap = |what| {
        let now = clock();
        times.push((what, now - start));
        start = now;
    };
    let mut photo = photo::decode(bytes, name.as_ref())?;
    lap("decode");
    let whole = measure(&photo.pixels, None);
    lap("sharpness");
    let thumbnail = overlay::shrunk(&photo.pixels, 256);
    lap("thumbnail");
    let (width, height) = photo.pixels.dimensions();
    let side = |s: u32, share: f32| s as f32 * share;
    let middle = BBox::new(
        side(width, 0.4),
        side(height, 0.4),
        side(width, 0.6),
        side(height, 0.6),
    );
    let sharp = measure(&photo.pixels, middle.pixels(width, height));
    lap("sharpness of the middle");
    let crop = photo.crop(middle, 0.25, false).context("nothing there")?;
    let taken = photo.taken;
    // For photos without a capture time, the mark in an output file depends on the directory, which browsers do not know.
    photo.taken.get_or_insert_default();
    let crop_jpg = outputs::encode(&crop, "jpg", Some(&photo), None)?;
    lap("crop as JPEG");
    let crop_png = outputs::encode(&crop, "png", Some(&photo), None)?;
    lap("crop as PNG");
    Ok(serde_json::to_string(&Parts {
        photo: name.into(),
        size: (width, height),
        has_alpha: photo.alpha.is_some(),
        pixels: checksum(&photo.pixels),
        taken: taken.map(|taken| taken.to_string()),
        focal_mm: photo.focal_mm,
        place: photo.place.map(|place| (place.latitude, place.longitude)),
        exif: photo.exif.as_ref().map(Vec::len),
        profile: photo.icc_profile.as_ref().map(Vec::len),
        whole,
        middle: sharp,
        thumbnail: checksum(&thumbnail),
        crop_jpg: checksum(&crop_jpg),
        crop_png: checksum(&crop_png),
        times,
    })?)
}

fn checksum(bytes: &[u8]) -> String {
    let mut hasher = DefaultHasher::new();
    // Not `usize`, which has 4 bytes in wasm32
    hasher.write(&(bytes.len() as u64).to_le_bytes());
    hasher.write(bytes);
    format!("{:016x}", hasher.finish())
}
