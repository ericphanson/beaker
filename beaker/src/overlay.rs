//! Drawing boxes on a photo.

use image::RgbImage;

use crate::detector::Bird;

/// A copy of the photo, at most `longest_side` pixels, with each bird's boxes, direction and label.
pub fn draw(pixels: &RgbImage, birds: &[Bird], labels: &[String], longest_side: u32) -> RgbImage {
    let _ = (pixels, birds, labels, longest_side);
    todo!()
}
