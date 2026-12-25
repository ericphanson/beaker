//! How much fine detail a photo or a part of it has.

use image::{GrayImage, RgbImage};
use serde::Serialize;

use crate::geometry::PixelRect;

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Sharpness {
    /// 0 is sharp, 100 has no fine detail left. Measured at full size, relative to the edges that
    /// are there, with sensor noise taken off.
    pub blur: f32,
    /// How many blur widths fit across the region's short side: detail that survives resizing.
    pub resolved: f32,
    /// Short side of the region in pixels.
    pub pixels: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Sharp,
    Soft,
    Blurred,
    /// Too few pixels to tell.
    TooSmall,
}

impl std::fmt::Display for Verdict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Verdict::Sharp => "sharp",
            Verdict::Soft => "soft",
            Verdict::Blurred => "blurred",
            Verdict::TooSmall => "too small to judge",
        })
    }
}

impl Sharpness {
    pub fn verdict(&self) -> Verdict {
        todo!()
    }
}

/// Measures a region of a photo, or all of it. With `mask`, only its non-zero pixels count (same
/// size as the photo). `None` when the region has no usable pixels.
pub fn measure(
    pixels: &RgbImage,
    region: Option<PixelRect>,
    mask: Option<&GrayImage>,
) -> Option<Sharpness> {
    let _ = (pixels, region, mask);
    todo!()
}
