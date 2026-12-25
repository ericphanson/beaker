//! Which model file to use, and how it gets onto this machine.

use std::path::PathBuf;

use anyhow::Result;

/// What a model is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Role {
    Detect,
    Cutout,
    Quality,
}

impl Role {
    pub fn name(self) -> &'static str {
        match self {
            Role::Detect => "detect",
            Role::Cutout => "cutout",
            Role::Quality => "quality",
        }
    }
}

/// A model beaker knows and can download.
#[derive(Debug, Clone, Copy)]
pub struct Known {
    pub role: Role,
    pub name: &'static str,
    pub url: &'static str,
    pub md5: &'static str,
    pub bytes: u64,
}

/// What the user asked for on the command line. Empty means the environment decides
/// (`BEAKER_<ROLE>_MODEL_PATH`, `_URL`, `_CHECKSUM`), and after that beaker's own model.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Choice {
    pub path: Option<PathBuf>,
    pub url: Option<String>,
    pub md5: Option<String>,
}

/// A model file on this machine, checked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelFile {
    pub path: PathBuf,
    /// The known model's name, or the file's stem for the user's own.
    pub name: String,
    pub md5: String,
}

/// Environment variables that change what beaker does.
pub const ENVIRONMENT: &[&str] = &["ONNX_MODEL_CACHE_DIR"];

pub fn cache_dir() -> Result<PathBuf> {
    todo!()
}

pub fn known() -> &'static [Known] {
    todo!()
}

/// Whether the model has been downloaded.
pub fn is_here(model: &Known) -> bool {
    let _ = model;
    todo!()
}

/// The model beaker uses for `role` unless told otherwise.
pub fn default_model(role: Role) -> &'static Known {
    let _ = role;
    todo!()
}

/// Finds the model file for `role`, downloading it if it is not here yet.
pub fn locate(role: Role, choice: &Choice) -> Result<ModelFile> {
    let _ = (role, choice);
    todo!()
}
