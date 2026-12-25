//! Boxes round birds and their heads, eyes and beaks.

use anyhow::Result;
use image::RgbImage;
use serde::Serialize;

use crate::geometry::BBox;
use crate::session::Model;

/// One box of any class.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Found {
    pub bbox: BBox,
    pub confidence: f32,
    /// Which way it points in the upright photo: 0 is right, 90 is down, 180 is left, 270 is up.
    /// Only birds (tail to head) and heads (back of the head to beak) have one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub angle_degrees: Option<f32>,
}

/// A bird and the parts that belong to it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Bird {
    #[serde(flatten)]
    pub body: Found,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub head: Option<Found>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub eyes: Vec<Found>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub beak: Option<Found>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Options {
    /// Least confidence for a bird; `None` uses the threshold stored in the model.
    pub confidence: Option<f32>,
    /// Also look at overlapping tiles of the photo, to find birds too small for the whole-photo pass.
    pub tiles: bool,
    /// Look again at each of the (at most this many) largest birds, cropped from the full-size
    /// photo, to place its parts better.
    pub close_ups: usize,
}

pub struct Detector {
    pub model: Model,
}

impl Detector {
    pub fn new(model: Model) -> Result<Self> {
        let _ = model;
        todo!()
    }

    /// The birds in a photo, most confident first.
    pub fn find(&mut self, pixels: &RgbImage, options: Options) -> Result<Vec<Bird>> {
        let _ = (pixels, options);
        todo!()
    }
}
