//! Finding photos and reading them.

use std::path::{Path, PathBuf};

use anyhow::Result;
use chrono::NaiveDateTime;
use image::{GrayImage, RgbImage};

/// A photo to handle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Source {
    pub path: PathBuf,
    /// The path below the folder the user named, or the bare file name. It is what is kept under
    /// `--output-dir`, so that subfolders do not collapse into one.
    pub relative: PathBuf,
}

/// What the arguments led to.
#[derive(Debug, Default)]
pub struct Found {
    pub photos: Vec<Source>,
    /// Arguments that led to nothing, with the reason.
    pub problems: Vec<(String, anyhow::Error)>,
    /// Files left out because an earlier run of beaker wrote them.
    pub own_outputs: usize,
}

/// A decoded photo, upright.
#[derive(Debug, Clone)]
pub struct Photo {
    /// Transparent parts show mid grey.
    pub pixels: RgbImage,
    /// The file's own transparency, when it has any.
    pub alpha: Option<GrayImage>,
    pub icc_profile: Option<Vec<u8>>,
    /// When the shutter opened, by the camera's clock, with fractions of a second if recorded.
    pub taken: Option<NaiveDateTime>,
    /// Seconds spent reading and decoding.
    pub seconds: f64,
}

/// The photos that files, folders and glob patterns in `arguments` stand for.
pub fn find(arguments: &[String], recursive: bool, output_dir: Option<&Path>) -> Found {
    let _ = (arguments, recursive, output_dir);
    todo!()
}

pub fn read(path: &Path) -> Result<Photo> {
    let _ = path;
    todo!()
}
