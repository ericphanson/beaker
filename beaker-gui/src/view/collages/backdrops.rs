//! The pictures behind the birds. On the website, each of them is a file of its own, which is downloaded when somebody
//! chooses it. `Backdrops` waits for the file, or for the pixels of a person's own photo, and gives them to the studios.

use std::collections::BTreeSet;

use beaker::collage::{Backdrop, Point, Scenery};
use egui::{pos2, vec2, ColorImage, Context, Rect, TextureHandle, TextureOptions};
use image::{RgbImage, RgbaImage};

use super::piece::Place;
use crate::collage::studio::Desk;
use crate::collage::{Closeness, Detail, Paper};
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

/// The person's own photo that was chosen last, on its way to the studios.
struct Own {
    number: u32,
    /// Its mean color, once its pixels have come.
    color: Option<[u8; 3]>,
    /// For each studio, until it has them. The one for previews gets fewer.
    pixels: [Option<RgbImage>; 2],
    has_come: [bool; 2],
    is_missing: bool,
}

#[derive(Default)]
pub struct Backdrops {
    /// The picture that was chosen last, and when.
    chosen: Option<(Paper, f64)>,
    file: Option<Vec<u8>>,
    own: Option<Own>,
    /// What each studio has.
    are_there: [BTreeSet<Scenery>; 2],
    previews: Option<TextureHandle>,
}

impl Backdrops {
    /// Asks for the file of a picture that was chosen. Returns the number of a photo if its pixels have to be read.
    pub fn look(&mut self, paper: Paper, time: f64) -> Option<u32> {
        if self.chosen.map(|(chosen, _)| chosen) != Some(paper).filter(|paper| paper.is_picture()) {
            let chosen = paper.is_picture().then_some((paper, time));
            (self.chosen, self.file) = (chosen, None);
            // Whoever chooses it again wants to see it.
            self.own.take_if(|own| own.is_missing);
        }
        match paper {
            Paper::Picture(scenery) if self.file.is_none() => {
                self.file = background(scenery.name());
            }
            Paper::Photo(number) if !self.has_asked(number) => {
                self.own = Some(Own {
                    number,
                    color: None,
                    pixels: [None, None],
                    has_come: [false; 2],
                    is_missing: false,
                });
                return Some(number);
            }
            _ => {}
        }
        None
    }

    pub fn has_asked(&self, photo: u32) -> bool {
        self.own.as_ref().is_some_and(|own| own.number == photo)
    }

    /// Takes the pixels of the photo that `look` has asked for.
    pub fn see(&mut self, closeness: Closeness, detail: Result<Detail, String>) {
        let Some(own) = &mut self.own else {
            return;
        };
        let Ok(Detail { pixels, .. }) = detail else {
            own.is_missing = true;
            return;
        };
        let place = match closeness {
            Closeness::Near => Place::Previews,
            _ => Place::Large,
        };
        if closeness == Closeness::Near {
            let whole = Backdrop::new(pixels.clone(), Point::new(0.5, 0.5));
            own.color = Some(whole.color());
        }
        own.pixels[place as usize] = Some(pixels);
        own.has_come[place as usize] = true;
    }

    /// The mean color of the person's own photo.
    pub fn color(&self) -> Option<[u8; 3]> {
        self.own.as_ref()?.color
    }

    /// Nobody answers any more what was asked before other photos were opened.
    pub fn ask_again(&mut self) {
        self.own.take_if(|own| own.has_come != [true; 2]);
    }

    fn waiting(&self) -> Option<(Paper, f64)> {
        let (paper, _) = self.chosen?;
        let is_there = match paper {
            Paper::Photo(_) => self
                .own
                .as_ref()
                .is_some_and(|own| own.has_come == [true; 2]),
            _ => self.file.is_some(),
        };
        self.chosen.filter(|_| !is_there)
    }

    /// The picture that was chosen last, once it is there.
    pub fn there(&self) -> Option<Paper> {
        let (paper, _) = self.chosen.filter(|_| self.waiting().is_none())?;
        Some(paper)
    }

    /// Since when somebody waits for a picture.
    pub fn since(&self) -> Option<f64> {
        Some(self.waiting()?.1)
    }

    /// Whether the last download has failed. It is tried again a few seconds later. A photo that cannot be read is missing,
    /// too.
    pub fn is_missing(&self) -> bool {
        match self.waiting() {
            Some((Paper::Picture(scenery), _)) => is_missing(scenery.name()),
            Some(_) => self.own.as_ref().is_some_and(|own| own.is_missing),
            None => false,
        }
    }

    /// Before a studio makes a picture: gives it the file or the pixels if it needs them.
    pub fn bring(&mut self, desk: &Desk, place: Place) {
        match (self.chosen, &self.file, &mut self.own) {
            (Some((Paper::Picture(scenery), _)), Some(file), _) => {
                if self.are_there[place as usize].insert(scenery) {
                    desk.hang(scenery, file);
                }
            }
            (Some((Paper::Photo(_), _)), _, Some(own)) if own.has_come == [true; 2] => {
                if let Some(pixels) = own.pixels[place as usize].take() {
                    desk.put_behind(own.number, pixels, false);
                }
            }
            _ => {}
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
        (self.are_there, self.own) = Default::default();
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
