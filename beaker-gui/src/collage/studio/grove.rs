//! The plants of a collage on a branch. They are pictures of their own, because the wind moves them on the page "Animation".

use beaker::collage::bough::Planted;
use beaker::collage::Arrangement;
use beaker_animation::scene::frame;
use beaker_animation::scene::paint::{self, Layer, Look};
use beaker_animation::Boughs;
use serde::{Deserialize, Serialize};

use super::{premultiplied, scale, Studio};
use crate::collage::animation::SECONDS;

/// Where the plants are on a canvas, and how wide that is.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Grove {
    pub plants: Vec<Planted>,
    pub wide: f32,
}

impl Grove {
    /// On the stage of the page.
    pub fn of(arrangement: &Arrangement) -> Self {
        Self::new(arrangement, scale(arrangement.size))
    }

    /// `scale` is the size of a pixel of the arrangement.
    pub fn new(arrangement: &Arrangement, scale: f32) -> Self {
        let plants = arrangement.setting.boughs.iter().map(|planted| Planted {
            at: planted.at * scale,
            width: planted.width * scale,
            ..*planted
        });
        Self {
            plants: plants.collect(),
            wide: arrangement.size[0] as f32 * scale,
        }
    }

    /// The plants in the wind, which is the same on the screen and in a GIF. 1 is its usual strength.
    pub fn in_wind(&self, strength: f32) -> Boughs {
        Boughs::new(&self.plants, self.wide, strength, SECONDS, 0)
    }
}

impl Studio {
    /// The pictures of the plants for a stage that is so many pixels wide: their sizes, and the bytes of `Answer::Plants`.
    pub(super) fn plants_of(&mut self, grove: &Grove, wide: f32) -> (Vec<[u32; 2]>, Vec<u8>) {
        let (mut sizes, mut bytes, mut meshes) = (Vec::new(), Vec::new(), Vec::new());
        let plants = grove.plants.iter();
        let cutouts = Vec::from_iter(plants.map(|plant| self.cutout_of(plant.decoration)));
        let boughs = self.animation.in_wind(grove, 1.0);
        let plants = grove.plants.iter().zip(&boughs.plants).zip(cutouts);
        for (k, ((planted, swaying), cutout)) in plants.enumerate() {
            let Some(cutout) = cutout else {
                continue;
            };
            let scale = wide / grove.wide;
            let (picture, points, triangles) = paint::plant(swaying, planted, &cutout, scale);
            sizes.push(picture.dimensions().into());
            bytes.extend(premultiplied(picture));
            let layer = |points, triangles| Layer {
                look: Look::Plant(k),
                points,
                opacity: Vec::new(),
                triangles,
            };
            meshes.push(layer(points, triangles));
            meshes.push(layer(swaying.rest(), Vec::new()));
        }
        bytes.extend(frame::write(&meshes));
        (sizes, bytes)
    }
}
