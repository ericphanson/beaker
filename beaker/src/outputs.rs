//! Names of output files, and saving them safely.

use std::path::{Path, PathBuf};

use anyhow::Result;
use image::{GrayImage, RgbImage, RgbaImage};

use crate::photo::Source;

/// Decides where the outputs of a run go. No output path is ever an input of the run, and no two
/// inputs share an output.
#[derive(Debug, Clone)]
pub struct Outputs {}

impl Outputs {
    pub fn new(sources: &[Source], output_dir: Option<&Path>) -> Self {
        let _ = (sources, output_dir);
        todo!()
    }

    /// `path(photo.jpg, "_cutout", "png")` is `photo_cutout.png`, next to the photo or in the
    /// output folder.
    pub fn path(&self, source: &Source, suffix: &str, extension: &str) -> PathBuf {
        let _ = (source, suffix, extension);
        todo!()
    }
}

/// Saves as JPEG or PNG, by the extension of `path`, keeping the colour profile.
pub fn save_rgb(path: &Path, pixels: &RgbImage, icc_profile: Option<&[u8]>) -> Result<()> {
    let _ = (path, pixels, icc_profile);
    todo!()
}

/// Saves a PNG with transparency, keeping the colour profile.
pub fn save_rgba(path: &Path, pixels: &RgbaImage, icc_profile: Option<&[u8]>) -> Result<()> {
    let _ = (path, pixels, icc_profile);
    todo!()
}

/// Saves a mask as PNG.
pub fn save_gray(path: &Path, pixels: &GrayImage) -> Result<()> {
    let _ = (path, pixels);
    todo!()
}

/// Writes a file under a temporary name in the same folder and then renames it, so that a reader
/// never sees half of it and a failure leaves the old one. Creates the folder.
pub fn save_bytes(path: &Path, bytes: &[u8]) -> Result<()> {
    let _ = (path, bytes);
    todo!()
}
