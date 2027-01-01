//! The pictures behind the birds. On the website, each of them is a file of its own, which is downloaded when somebody
//! chooses it. `Backdrops` waits for the file and gives it to the studios.

use std::collections::BTreeSet;

use beaker::collage::Scenery;
use egui::{pos2, vec2, ColorImage, Context, Rect, TextureHandle, TextureOptions};
use image::RgbaImage;

use super::piece::Place;
use crate::collage::studio::Desk;
use crate::collage::Paper;
use crate::examples;

// Returns nothing until the file is there.
#[cfg(target_arch = "wasm32")]
pub use crate::web::{background, is_missing};

#[cfg(not(target_arch = "wasm32"))]
pub fn background(name: &str) -> Option<Vec<u8>> {
    use beaker::collage::{decor, Decoration};
    if let Some(name) = name.strip_prefix(DECORATIONS) {
        let mut all = Decoration::ALL.iter();
        if let Some(name) = name.strip_prefix(SMALL_ONES) {
            return Some(all.find(|one| one.name() == name)?.small().to_vec());
        }
        let decoration = all.find(|decoration| decoration.name() == name);
        let file = decoration.map_or(decor::PREVIEWS, |decoration| decoration.file());
        return Some(file.to_vec());
    }
    let mut all = Scenery::ALL.iter();
    if let Some(name) = name.strip_prefix(SMALL_ONES) {
        return Some(all.find(|one| one.name() == name)?.small().to_vec());
    }
    let scenery = all.find(|scenery| scenery.name() == name);
    let file = scenery.map_or(beaker::collage::backdrop::PREVIEWS, |scenery| {
        scenery.file()
    });
    Some(file.to_vec())
}
#[cfg(not(target_arch = "wasm32"))]
pub fn is_missing(_: &str) -> bool {
    false
}

/// The folder of the decorations in that of the backgrounds.
pub const DECORATIONS: &str = "decorations/";
/// The folder with a small file for each of them, in both.
pub const SMALL_ONES: &str = "small/";

/// The part of a picture with all previews that shows one of them. They are in rows of `across`.
pub fn part(number: usize, count: usize, across: usize) -> Rect {
    let each = vec2(1.0 / across as f32, 1.0 / count.div_ceil(across) as f32);
    let corner = vec2((number % across) as f32, (number / across) as f32) * each;
    Rect::from_min_size(pos2(corner.x, corner.y), each)
}

pub fn texture(ctx: &Context, name: &str, picture: &RgbaImage) -> TextureHandle {
    let size = [picture.width() as usize, picture.height() as usize];
    let picture = ColorImage::from_rgba_unmultiplied(size, picture);
    ctx.load_texture(name, picture, TextureOptions::LINEAR)
}

#[derive(Default)]
pub struct Backdrops {
    /// The picture that was chosen last, and when.
    chosen: Option<(Scenery, f64)>,
    file: Option<Vec<u8>>,
    /// What each studio has.
    are_there: [BTreeSet<Scenery>; 2],
    previews: Option<TextureHandle>,
}

impl Backdrops {
    /// Asks for the file of a picture that was chosen.
    pub fn look(&mut self, paper: Paper, time: f64) {
        let scenery = match paper {
            Paper::Picture(scenery) => Some(scenery),
            _ => None,
        };
        if self.chosen.map(|(chosen, _)| chosen) != scenery {
            (self.chosen, self.file) = (scenery.map(|scenery| (scenery, time)), None);
        }
        if self.file.is_none() {
            self.file = scenery.and_then(|scenery| background(scenery.name()));
        }
    }

    /// The picture that was chosen last, once its file is there.
    pub fn there(&self) -> Option<Scenery> {
        self.file
            .as_ref()
            .and(self.chosen)
            .map(|(scenery, _)| scenery)
    }

    /// Since when somebody waits for a file.
    pub fn since(&self) -> Option<f64> {
        let (_, since) = self.chosen.filter(|_| self.file.is_none())?;
        Some(since)
    }

    /// Whether the last download has failed. It is tried again a few seconds later.
    pub fn is_missing(&self) -> bool {
        let waiting = self.chosen.filter(|_| self.file.is_none());
        waiting.is_some_and(|(scenery, _)| is_missing(scenery.name()))
    }

    /// Before a studio makes a picture: gives it the file if it needs it.
    pub fn bring(&mut self, desk: &Desk, place: Place) {
        if let Some(((scenery, _), file)) = self.chosen.zip(self.file.as_ref()) {
            if self.are_there[place as usize].insert(scenery) {
                desk.hang(scenery, file);
            }
        }
    }

    /// Gives the studio for large pictures the file of a picture, as soon as it is there.
    pub fn fetch(&mut self, scenery: Scenery, desk: &Desk) {
        let there = &mut self.are_there[Place::Large as usize];
        if !there.contains(&scenery) {
            if let Some(file) = background(scenery.name()) {
                there.insert(scenery);
                desk.hang(scenery, &file);
            }
        }
    }

    /// The studios were opened again.
    pub fn forget_studios(&mut self) {
        self.are_there = Default::default();
    }

    /// All pictures side by side, in the order of `Scenery::ALL`.
    pub fn previews(&mut self, ctx: &Context) -> Option<&TextureHandle> {
        if self.previews.is_none() {
            let picture = examples::picture(&background("previews")?)?.into_rgba8();
            self.previews = Some(texture(ctx, "backgrounds", &picture));
        }
        self.previews.as_ref()
    }
}
