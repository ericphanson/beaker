//! Masks: which pixels belong to a bird.

use anyhow::Result;
use image::{GrayImage, RgbImage, RgbaImage};

use crate::geometry::PixelRect;
use crate::session::Model;

/// Which pixels belong to the subject: 0 is background, 255 is subject. As large as the photo.
#[derive(Debug, Clone)]
pub struct Mask {
    pub alpha: GrayImage,
    /// Highest value the model gave, 0 to 1. Below about 0.5 it saw no subject.
    pub peak: f32,
}

pub struct Cutter {
    pub model: Model,
}

impl Cutter {
    pub fn new(model: Model) -> Result<Self> {
        let _ = model;
        todo!()
    }

    /// The mask of the birds in `regions` (each looked at on its own, and joined), or of the main
    /// subject of the whole photo when there are none.
    pub fn mask(&mut self, pixels: &RgbImage, regions: &[PixelRect]) -> Result<Mask> {
        let _ = (pixels, regions);
        todo!()
    }
}

impl Mask {
    /// The smallest rectangle round the subject.
    pub fn bounds(&self) -> Option<PixelRect> {
        todo!()
    }
}

/// The subject alone, with clean colours along its edge and nothing hidden under clear pixels.
pub fn cut(pixels: &RgbImage, mask: &GrayImage) -> RgbaImage {
    let _ = (pixels, mask);
    todo!()
}

/// The subject on a plain background.
pub fn on_background(cutout: &RgbaImage, color: [u8; 3]) -> RgbImage {
    let _ = (cutout, color);
    todo!()
}
