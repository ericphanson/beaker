//! The ways to run beaker's own models without ONNX Runtime.
//!
//! Each is a file or a folder here, which nothing else in beaker names. **To add one**, write a function like `Open`, and name it
//! twice below: as a module and in `WAYS`. It says itself for which models and computers it is, and if it fails, beaker takes the
//! next one. `check.rs` compares its answers with ONNX Runtime's. **To remove one**, delete it and what
//! `git grep` finds of its name outside `evaluation`, and run `just fmt`. For Core ML these are only its two lines below: the others
//! belong to `--device coreml`, which ONNX Runtime also offers.

use std::collections::HashMap;

use anyhow::Result;
use ndarray::{Array2, Array4, ArrayD};

use crate::models::ModelFile;
use crate::session::Device;
use crate::watch::Watch;

mod check;
mod coreml;
mod metadata;
mod metal_detect;

/// All of them, the fastest first.
#[cfg(target_os = "macos")]
pub const WAYS: &[Way] = &[
    (Device::Metal, metal_detect::open),
    (Device::Coreml, coreml::open),
];
#[cfg(not(target_os = "macos"))]
pub const WAYS: &[Way] = &[];

/// With what `--device` and the log call it.
pub type Way = (Device, Open);

/// Opens a model. `None` if this way is not for this model, or not for this computer.
type Open = fn(&ModelFile, &Watch, Other) -> Result<Option<Opened>>;

/// The same model in ONNX Runtime on the processor, to compare answers with.
pub type Other = Box<dyn Fn(Array4<f32>, Option<Array2<f32>>) -> Result<Answer> + Send>;

pub struct Opened {
    pub engine: Box<dyn Engine>,
    /// The first input's shape. Negative sizes are free.
    pub shape: [i64; 4],
    pub input_ranks: Vec<usize>,
    pub output_ranks: Vec<usize>,
    /// What is stored in the model's file.
    pub metadata: HashMap<String, String>,
}

/// Runs a model that is open. Several threads may ask at once.
pub trait Engine: Send + Sync {
    fn infer(&self, images: Array4<f32>, facts: Option<Array2<f32>>) -> Result<Answer>;
}

/// What a model says about some images: its outputs, in its order.
pub type Answer = Vec<ArrayD<f32>>;
