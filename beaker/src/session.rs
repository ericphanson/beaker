//! Opening a model on a device.

use anyhow::Result;
use ndarray::{Array4, ArrayD};
use serde::Serialize;

use crate::models::ModelFile;

/// Where a model runs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Device {
    /// The fastest one that is available.
    #[default]
    Auto,
    Cpu,
    Coreml,
    Cuda,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Options {
    pub device: Device,
    /// `None` lets ONNX Runtime choose.
    pub threads: Option<usize>,
}

/// What ran, for the report.
#[derive(Debug, Clone, Serialize)]
pub struct ModelRun {
    pub name: String,
    pub md5: String,
    /// Never `Auto`.
    pub device: Device,
    pub load_seconds: f64,
}

/// A model with one float image input `[batch, 3, height, width]`.
pub struct Model {
    pub run: ModelRun,
}

impl Model {
    pub fn open(file: &ModelFile, options: Options) -> Result<Self> {
        let _ = (file, options);
        todo!()
    }

    /// Height and width the model wants, or `None` if it takes any size.
    pub fn input_size(&self) -> Option<(usize, usize)> {
        todo!()
    }

    /// A value stored in the model file, such as `beaker.classes`.
    pub fn metadata(&self, key: &str) -> Option<String> {
        let _ = key;
        todo!()
    }

    /// The outputs in the model's order, as 32-bit floats.
    pub fn infer(&mut self, input: Array4<f32>) -> Result<Vec<ArrayD<f32>>> {
        let _ = input;
        todo!()
    }
}

/// An image squashed to `height` × `width` as `[1, 3, height, width]`, with `(value / 255 - mean) / sd`
/// per channel. Shared by all models; bilinear with antialiasing, which is what they were trained on.
pub fn image_input(
    pixels: &image::RgbImage,
    region: Option<crate::geometry::PixelRect>,
    (height, width): (usize, usize),
    mean: [f32; 3],
    sd: [f32; 3],
) -> Result<Array4<f32>> {
    let _ = (pixels, region, height, width, mean, sd);
    todo!()
}
