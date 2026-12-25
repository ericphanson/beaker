//! The PaQ-2-PiQ score: how much people tend to like a photo's technical quality.

use anyhow::Result;
use image::RgbImage;

use crate::session::Model;

pub struct Scorer {
    pub model: Model,
}

impl Scorer {
    pub fn new(model: Model) -> Result<Self> {
        let _ = model;
        todo!()
    }

    /// The whole photo's score, about 0 (bad) to 100 (good).
    pub fn score(&mut self, pixels: &RgbImage) -> Result<f32> {
        let _ = pixels;
        todo!()
    }
}
