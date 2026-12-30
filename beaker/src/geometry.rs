//! Bounding boxes, in pixel coordinates after applying the EXIF orientation.

use serde::{Deserialize, Serialize};

/// A bounding box. `(x1, y1)` is the top left corner and `(x2, y2)` the bottom right corner.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct BBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

/// A rectangle of whole pixels inside an image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PixelRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl BBox {
    pub fn new(x1: f32, y1: f32, x2: f32, y2: f32) -> Self {
        Self { x1, y1, x2, y2 }
    }

    pub fn width(&self) -> f32 {
        (self.x2 - self.x1).max(0.0)
    }

    pub fn height(&self) -> f32 {
        (self.y2 - self.y1).max(0.0)
    }

    pub fn area(&self) -> f32 {
        self.width() * self.height()
    }

    pub fn center(&self) -> (f32, f32) {
        ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)
    }

    pub fn intersection(&self, other: &BBox) -> f32 {
        BBox::new(
            self.x1.max(other.x1),
            self.y1.max(other.y1),
            self.x2.min(other.x2),
            self.y2.min(other.y2),
        )
        .area()
    }

    /// The smallest box around both.
    pub fn joined(&self, other: &BBox) -> BBox {
        BBox::new(
            self.x1.min(other.x1),
            self.y1.min(other.y1),
            self.x2.max(other.x2),
            self.y2.max(other.y2),
        )
    }

    /// Intersection over union: 1 for identical boxes, 0 for boxes that do not overlap.
    pub fn iou(&self, other: &BBox) -> f32 {
        let shared = self.intersection(other);
        let joint = self.area() + other.area() - shared;
        if joint > 0.0 {
            shared / joint
        } else {
            0.0
        }
    }

    /// The fraction of this box that is inside `other`.
    pub fn share_inside(&self, other: &BBox) -> f32 {
        if self.area() > 0.0 {
            self.intersection(other) / self.area()
        } else {
            0.0
        }
    }

    pub fn contains(&self, (x, y): (f32, f32)) -> bool {
        x >= self.x1 && x <= self.x2 && y >= self.y1 && y <= self.y2
    }

    /// The part of the box that is inside an image of this size.
    pub fn clipped(&self, width: u32, height: u32) -> BBox {
        let [x1, x2] = [self.x1, self.x2].map(|x| x.clamp(0.0, width as f32));
        let [y1, y2] = [self.y1, self.y2].map(|y| y.clamp(0.0, height as f32));
        BBox::new(x1, y1, x2, y2)
    }

    /// Scales the width and height of the box by a factor, keeping its center.
    pub fn scaled(&self, times: f32) -> BBox {
        let (x, y) = self.center();
        let (across, down) = (self.width() / 2.0 * times, self.height() / 2.0 * times);
        BBox::new(x - across, y - down, x + across, y + down)
    }

    /// Extends the box on each side by `share` times its longer side.
    pub fn padded(&self, share: f32) -> BBox {
        let margin = self.width().max(self.height()) * share;
        BBox::new(
            self.x1 - margin,
            self.y1 - margin,
            self.x2 + margin,
            self.y2 + margin,
        )
    }

    /// The pixels of an image that the box covers, including partly covered ones. `None` if the box is empty, contains
    /// NaN, or is outside the image.
    pub fn pixels(&self, width: u32, height: u32) -> Option<PixelRect> {
        if !(self.width() > 0.0 && self.height() > 0.0) {
            return None;
        }
        let x = self.x1.floor().clamp(0.0, width as f32) as u32;
        let y = self.y1.floor().clamp(0.0, height as f32) as u32;
        let right = self.x2.ceil().clamp(0.0, width as f32) as u32;
        let bottom = self.y2.ceil().clamp(0.0, height as f32) as u32;
        (right > x && bottom > y).then_some(PixelRect {
            x,
            y,
            width: right - x,
            height: bottom - y,
        })
    }

    /// The smallest square of whole pixels around the box. If necessary, it is moved to stay inside the image. The result
    /// is only not square if the image is too small for the square.
    pub fn square_pixels(&self, width: u32, height: u32) -> Option<PixelRect> {
        let inner = self.pixels(width, height)?;
        let side = inner.width.max(inner.height);
        let place = |start: u32, length: u32, limit: u32| {
            let side = side.min(limit);
            let center = f64::from(start) + f64::from(length) / 2.0;
            let first = (center - f64::from(side) / 2.0).round();
            (first.clamp(0.0, f64::from(limit - side)) as u32, side)
        };
        let (x, square_width) = place(inner.x, inner.width, width);
        let (y, square_height) = place(inner.y, inner.height, height);
        Some(PixelRect {
            x,
            y,
            width: square_width,
            height: square_height,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlap_measures() {
        let a = BBox::new(0.0, 0.0, 10.0, 10.0);
        let b = BBox::new(5.0, 0.0, 15.0, 10.0);
        assert!((a.iou(&b) - 1.0 / 3.0).abs() < 1e-6);
        assert_eq!(a.share_inside(&b), 0.5);
        assert_eq!(a.iou(&BBox::new(20.0, 20.0, 30.0, 30.0)), 0.0);
        assert_eq!(BBox::new(3.0, 3.0, 3.0, 3.0).iou(&a), 0.0);
    }

    #[test]
    fn a_scaled_box_keeps_its_center() {
        let middle = BBox::new(10.0, 20.0, 30.0, 60.0).scaled(0.5);
        assert_eq!(middle, BBox::new(15.0, 30.0, 25.0, 50.0));
    }

    #[test]
    fn boxes_without_pixels_are_none() {
        for (x1, y1, x2, y2) in [
            (5.0, 5.0, 5.0, 9.0),
            (9.0, 9.0, 5.0, 5.0),
            (f32::NAN, 0.0, 5.0, 5.0),
            (100.0, 0.0, 120.0, 5.0),
            (-20.0, 0.0, -1.0, 5.0),
        ] {
            assert_eq!(BBox::new(x1, y1, x2, y2).pixels(100, 50), None);
        }
    }

    #[test]
    fn a_thin_box_still_has_a_pixel() {
        let rect = BBox::new(3.2, 3.2, 3.4, 3.4).pixels(10, 10).unwrap();
        assert_eq!((rect.width, rect.height), (1, 1));
    }

    #[test]
    fn a_square_moves_inside_the_image() {
        let rect = BBox::new(0.0, 0.0, 20.0, 40.0)
            .square_pixels(100, 100)
            .unwrap();
        assert_eq!((rect.x, rect.y, rect.width, rect.height), (0, 0, 40, 40));
        let rect = BBox::new(80.0, 10.0, 100.0, 70.0)
            .square_pixels(100, 100)
            .unwrap();
        assert_eq!((rect.x, rect.y, rect.width, rect.height), (40, 10, 60, 60));
        let rect = BBox::new(0.0, 0.0, 200.0, 40.0)
            .square_pixels(200, 50)
            .unwrap();
        assert_eq!((rect.width, rect.height), (200, 50));
    }
}
