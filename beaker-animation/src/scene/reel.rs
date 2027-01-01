//! A GIF of a scene, made in steps, so that a program can show how far it is, and stop.

use anyhow::Result;
use beaker_collage::geometry::{Point, Rect};
use beaker_collage::image::{RgbImage, RgbaImage};
use beaker_collage::{Backdrop, Bird};
use rayon::prelude::*;

use super::explain::Tags;
use super::paint::{front, Stickers};
use super::text::Writer;
use super::Scene;
use crate::clip::Made;
use crate::draw::draw_bones;
use crate::gif::{Colors, Film};
use crate::reason::Source;
use crate::skin::Skin;

/// The palette is chosen from so many frames.
const SAMPLES: usize = 4;

pub struct Reel<'a> {
    scene: &'a Scene,
    skins: &'a [Skin],
    stickers: Stickers,
    /// What is behind all birds, and what hides the feet of some of them.
    background: RgbaImage,
    front: Option<RgbaImage>,
    /// What people read if they want to see how it is made.
    notes: Option<(Writer, Tags)>,
    /// The time of a frame in hundredths of a second.
    delay: u16,
    frames: usize,
    film: Option<Film<Vec<u8>>>,
    /// The next frame.
    next: usize,
}

impl<'a> Reel<'a> {
    /// `picture` is the whole picture of the stage, and `own` are the cutouts of the birds in it, in the order of
    /// [`Stage::birds`](super::Stage::birds). There can be fewer.
    pub fn new(
        scene: &'a Scene,
        birds: &[Bird],
        skins: &'a [Skin],
        picture: RgbImage,
        own: &[Option<RgbaImage>],
        per_second: f32,
    ) -> Self {
        // The middle isn't used for a part.
        let mut background = Backdrop::new(picture, Point::default()).part(scene.part, scene.size);
        let stickers = Stickers::new(scene, birds, skins).with_own(scene, own);
        stickers.paint(&mut background, &[scene.wires()], skins, None);
        let delay = (100.0 / per_second).round().max(2.0) as u16;
        Self {
            front: front(scene, &background),
            scene,
            skins,
            stickers,
            background,
            notes: None,
            delay,
            frames: (100.0 * scene.seconds / f32::from(delay)).round().max(1.0) as usize,
            film: None,
            next: 0,
        }
    }

    /// Also shows how it is made: the bones of the birds, why each one does what it does, where the water and the ground are, and
    /// the routes.
    pub fn explained(mut self) -> Self {
        let (scene, canvas) = (self.scene, &mut self.background);
        let height = scene.size[1] as f32;
        let writer = Writer::new(height);
        let tags = Tags::new(scene, self.skins, |lines| writer.size(lines));
        let marks = scene.marks(self.skins);
        self.stickers.paint(canvas, &marks, self.skins, None);
        // Why it is this picture, unless somebody has chosen it.
        if let Some(why) = scene.reasons.iter().find(|why| why.from == Source::Photo) {
            let size = writer.size(&[&why.known]);
            let corner = Point::new(0.5 * size.y, height - 1.5 * size.y);
            let area = Rect::around([corner, corner + size]);
            writer.plate(canvas, &[&why.known], &area, 1.0);
        }
        for word in scene.words() {
            let high = writer.size(&[word.text]).y;
            let up = if word.is_above { high } else { 0.0 };
            writer.word(canvas, word.text, word.at - Point::new(0.0, up));
        }
        self.notes = Some((writer, tags));
        self
    }

    /// How many frames it has.
    pub fn frames(&self) -> usize {
        self.frames
    }

    pub fn frame(&self, number: usize) -> RgbaImage {
        let time = self.scene.seconds * number as f32 / self.frames as f32;
        let mut frame = self.background.clone();
        let layers = self.scene.layers(time, self.skins);
        (self.stickers).paint(&mut frame, &layers, self.skins, self.front.as_ref());
        if let Some((writer, tags)) = &self.notes {
            for shown in self.scene.at(time, self.skins) {
                let bones = self.skins[shown.bird].bones(&shown.pose);
                // Thin on small birds.
                let width = (shown.size / 40.0).clamp(1.1, 2.0);
                draw_bones(&mut frame, &bones, |p| shown.to_canvas(p), width);
            }
            for tag in tags.at(time) {
                writer.plate(&mut frame, &tag.lines, &tag.area, tag.opacity);
            }
        }
        frame
    }

    /// As many pixels with the colors of the birds as with those of the scene.
    fn colors(&self) -> Colors {
        let some = (0..SAMPLES).into_par_iter();
        let some = some.map(|k| self.frame(k * self.frames / SAMPLES));
        let mut samples = Vec::from_par_iter(some);
        let count = samples.iter().map(|frame| frame.pixels().len()).sum();
        samples.push(self.stickers.colors(count));
        Colors::of(&samples)
    }

    /// Chooses the colors, or draws as many frames as there are threads. Not to be called again after the whole file has come.
    pub fn step(&mut self) -> Result<Made> {
        let Some(mut film) = self.film.take() else {
            let film = Film::new(Vec::new(), self.scene.size, self.delay, self.colors())?;
            self.film = Some(film);
            return Ok(Made::Share(0.0));
        };
        if self.next == self.frames {
            return Ok(Made::All(film.finish()?));
        }
        let end = (self.next + rayon::current_num_threads()).min(self.frames);
        let drawn = (self.next..end).into_par_iter().map(|k| self.frame(k));
        let drawn = Vec::from_par_iter(drawn);
        drawn.iter().try_for_each(|frame| film.add(frame))?;
        (self.film, self.next) = (Some(film), end);
        Ok(Made::Share(end as f32 / self.frames as f32))
    }
}
