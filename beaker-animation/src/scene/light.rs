//! The light of a place. A bird from a sunny photo looks pasted onto an evening, so it gets a part of the light there: it is
//! darker as a whole, and the air between it and the camera adds a little of its own color. Nothing else changes, so all colors
//! of a bird keep their order, and people still recognize its species at once.

use beaker_collage::image::RgbaImage;
use serde::{Deserialize, Serialize};

/// How birds look in the light of a place, compared with their photos.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Light {
    /// Their brightness: 1 is that of their photos.
    pub gain: f32,
    /// How much of the color `air` is in front of them, from 0 to 1.
    #[serde(default)]
    pub haze: f32,
    #[serde(default)]
    pub air: [u8; 3],
}

impl Default for Light {
    fn default() -> Self {
        Self {
            gain: 1.0,
            haze: 0.0,
            air: [0; 3],
        }
    }
}

impl Light {
    /// Only a part of it: 0 is the light of the photos, and 1 is all of it.
    pub fn part(self, part: f32) -> Self {
        let part = part.clamp(0.0, 1.0);
        Self {
            gain: 1.0 + (self.gain - 1.0) * part,
            haze: self.haze * part,
            ..self
        }
    }

    /// How this color looks in the light.
    pub(super) fn on(self, color: [f32; 3]) -> [f32; 3] {
        let haze = self.haze.clamp(0.0, 1.0);
        std::array::from_fn(|k| {
            let value = (color[k] * self.gain.max(0.0)).min(255.0);
            value * (1.0 - haze) + f32::from(self.air[k]) * haze
        })
    }

    /// Whether birds look as in their photos.
    pub fn is_none(self) -> bool {
        self.gain == 1.0 && self.haze == 0.0
    }

    /// Puts the picture of a bird into this light.
    pub fn shine(self, picture: &mut RgbaImage) {
        if self.is_none() {
            return;
        }
        let table: [[u8; 3]; 256] =
            std::array::from_fn(|value| self.on([value as f32; 3]).map(|seen| seen.round() as u8));
        for pixel in picture.pixels_mut() {
            for (k, value) in pixel.0[..3].iter_mut().enumerate() {
                *value = table[usize::from(*value)][k];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use beaker_collage::image::Rgba;

    #[test]
    fn a_bird_gets_darker_as_a_whole() {
        let light = Light {
            gain: 0.6,
            haze: 0.1,
            air: [200, 150, 100],
        };
        let colors = [[10, 20, 30, 255], [200, 180, 40, 128], [255, 255, 255, 0]];
        let picture = RgbaImage::from_fn(3, 1, |x, _| Rgba(colors[x as usize]));
        let shown = |part: f32| {
            let mut shown = picture.clone();
            light.part(part).shine(&mut shown);
            Vec::from_iter(shown.pixels().map(|pixel| pixel.0))
        };
        assert_eq!(shown(0.0), colors);
        // 200 * 0.6 * 0.9 + 200 * 0.1
        assert_eq!(shown(1.0)[1], [128, 112, 32, 128]);
        // 200 * 0.8 * 0.95 + 200 * 0.05
        assert_eq!(shown(0.5)[1], [162, 144, 35, 128]);
    }
}
