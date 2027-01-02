//! Draws the moments of a scene for files, whether they are the frames of a film or a picture that doesn't move.

use std::sync::Arc;

use beaker_collage::image::{RgbImage, RgbaImage};
use beaker_collage::Bird;

use super::air::{finer, Air};
use super::paint::{backdrop, front, Layer, Stickers};
use super::Scene;
use crate::skin::Skin;

/// A scene with the pictures of everything in it.
pub struct Painter {
    pub(super) scene: Arc<Scene>,
    pub(super) skins: Arc<[Skin]>,
    pub(super) stickers: Stickers,
    /// What is behind all birds, and what hides the feet of some of them. The wind moves both in the same way.
    set: Set,
    pub(super) air: Option<Air>,
    /// The size of the pictures, which can be larger than the canvas on which the scene was planned.
    size: [u32; 2],
}

/// What is behind the birds, and what is in front of some of them.
pub(super) struct Set {
    pub(super) behind: RgbaImage,
    front: Option<RgbaImage>,
}

impl Painter {
    /// `picture` is the whole picture of the stage, and `own` are the cutouts of the birds in it, in the order of
    /// [`Stage::birds`](super::Stage::birds). There can be fewer. Without `air`, the picture stays still. `size` has the proportions
    /// of [`Scene::size`].
    pub fn new(
        scene: Arc<Scene>,
        birds: &[Bird],
        skins: Arc<[Skin]>,
        picture: RgbImage,
        own: &[Option<RgbaImage>],
        air: Option<Air>,
        size: [u32; 2],
    ) -> Self {
        let fine = match &air {
            Some(_) => finer(&scene, picture.dimensions().into(), size),
            None => size,
        };
        let behind = backdrop(&scene, picture, fine);
        Self {
            stickers: Stickers::new(&scene, birds, &skins, size).with_own(&scene, own),
            set: Set {
                front: front(&scene, &behind),
                behind,
            },
            air,
            size,
            scene,
            skins,
        }
    }

    /// With the cutouts of [`Scene::plants`], in the same order.
    pub fn with_plants(mut self, cutouts: &[Bird]) -> Self {
        self.stickers = self.stickers.with_plants(&self.scene, cutouts);
        self
    }

    /// The scene at a moment.
    pub fn picture(&self, time: f32) -> RgbaImage {
        let mut set = self.set(time);
        let mut picture = std::mem::take(&mut set.behind);
        self.add_birds(&mut picture, time, &set);
        picture
    }

    /// The stage as the wind moves it at this moment.
    pub(super) fn set(&self, time: f32) -> Set {
        let moved = |picture: &RgbaImage| match &self.air {
            Some(air) => air.draw(&self.scene, time, picture, self.size),
            None => picture.clone(),
        };
        Set {
            behind: moved(&self.set.behind),
            front: self.set.front.as_ref().map(moved),
        }
    }

    pub(super) fn add_birds(&self, picture: &mut RgbaImage, time: f32, set: &Set) {
        let layers = self.scene.layers(time, &self.skins, self.air.as_ref());
        self.paint(picture, &layers, set);
    }

    pub(super) fn paint(&self, picture: &mut RgbaImage, layers: &[Layer], set: &Set) {
        let front = set.front.as_ref();
        (self.stickers).paint(picture, &self.scene, layers, &self.skins, front);
    }
}
