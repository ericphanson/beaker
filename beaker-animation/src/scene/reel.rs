//! A GIF of a scene, made in steps, so that a program can show how far it is, and stop.

use std::sync::Arc;

use anyhow::Result;
use beaker_collage::geometry::Point;
use beaker_collage::image::{RgbImage, RgbaImage};
use beaker_collage::Bird;
use rayon::prelude::*;

use super::air::Air;
use super::explain::Tags;
use super::paint::Layer;
use super::painter::{Painter, Set};
use super::text::Writer;
use super::Scene;
use crate::draw::draw_bones;
use crate::gif::{Colors, Film};
use crate::skin::Skin;

/// The palette is chosen from so many frames.
const SAMPLES: usize = 4;

/// What there is after a step.
pub enum Made {
    /// How much is done, from 0 to 1.
    Share(f32),
    /// The file.
    All(Vec<u8>),
}

pub struct Reel {
    painter: Painter,
    notes: Option<Notes>,
    /// The time of a frame in hundredths of a second.
    delay: u16,
    frames: usize,
    film: Option<Film<Vec<u8>>>,
    /// The next frame.
    next: usize,
    /// What the wind has moved for the last frames, and for which moments. Several frames in a row show the same.
    moved: Vec<(f32, Set)>,
}

/// What people read if they want to see how it is made.
struct Notes {
    writer: Writer,
    tags: Tags,
    marks: Vec<Layer>,
}

impl Reel {
    /// `picture` is the whole picture of the stage, and `own` are the cutouts of the birds in it, in the order of
    /// [`Stage::birds`](super::Stage::birds). There can be fewer. Without `air`, the picture stays still.
    pub fn new(
        scene: Arc<Scene>,
        birds: &[Bird],
        skins: Arc<[Skin]>,
        picture: RgbImage,
        own: &[Option<RgbaImage>],
        air: Option<Air>,
        per_second: f32,
    ) -> Self {
        let scene = Arc::unwrap_or_clone(scene).in_steps();
        let delay = (100.0 / per_second).round().max(2.0) as u16;
        let (seconds, size) = (scene.seconds, scene.size);
        let (scene, air) = (Arc::new(scene), air.map(Air::in_steps));
        Self {
            painter: Painter::new(scene, birds, skins, picture, own, air, size),
            notes: None,
            delay,
            frames: (100.0 * seconds / f32::from(delay)).round().max(1.0) as usize,
            film: None,
            next: 0,
            moved: Vec::new(),
        }
    }

    /// With the cutouts of [`Scene::plants`], in the same order.
    pub fn with_plants(mut self, cutouts: &[Bird]) -> Self {
        self.painter = self.painter.with_plants(cutouts);
        self
    }

    /// Also shows how it is made: the bones of the birds, why each one does what it does, where the water and the ground are, and
    /// the routes.
    pub fn explained(mut self) -> Self {
        let (scene, skins) = (&self.painter.scene, &self.painter.skins);
        let writer = Writer::new(scene.size[1] as f32);
        self.notes = Some(Notes {
            tags: Tags::new(scene, skins, |lines| writer.size(lines)),
            marks: scene.marks(skins),
            writer,
        });
        self
    }

    /// How many frames it has.
    pub fn frames(&self) -> usize {
        self.frames
    }

    pub fn frame(&self, number: usize) -> RgbaImage {
        self.with_birds(number, &self.painter.set(self.moment(number)))
    }

    fn time(&self, number: usize) -> f32 {
        self.painter.scene.seconds * number as f32 / self.frames as f32
    }

    /// The moment whose wind a frame shows.
    fn moment(&self, number: usize) -> f32 {
        let air = self.painter.air.as_ref();
        air.map_or(0.0, |air| air.step(self.time(number)))
    }

    fn with_birds(&self, number: usize, set: &Set) -> RgbaImage {
        let painter = &self.painter;
        let (scene, skins) = (&painter.scene, &painter.skins);
        let (time, mut frame) = (self.time(number), set.behind.clone());
        if let Some(Notes { writer, marks, .. }) = &self.notes {
            painter.paint(&mut frame, marks, set);
            if let Some((note, area)) = scene.note(|lines| writer.size(lines)) {
                writer.plate(&mut frame, &[note], &area, 1.0);
            }
            for word in scene.words() {
                let high = writer.size(&[word.text]).y;
                let up = if word.is_above { high } else { 0.0 };
                writer.word(&mut frame, word.text, word.at - Point::new(0.0, up));
            }
        }
        painter.add_birds(&mut frame, time, set);
        if let Some(Notes { writer, tags, .. }) = &self.notes {
            for shown in scene.seen(time, skins, painter.air.as_ref()) {
                let bones = skins[shown.bird].bones(&shown.pose);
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

    fn colors(&self) -> Colors {
        let some = (0..SAMPLES).into_par_iter();
        let some = some.map(|k| self.frame(k * self.frames / SAMPLES));
        Colors::with_birds(Vec::from_par_iter(some), self.painter.stickers.colors())
    }

    /// Chooses the colors, or draws as many frames as there are threads. Not to be called again after the whole file has come.
    pub fn step(&mut self) -> Result<Made> {
        let Some(mut film) = self.film.take() else {
            let film = Film::new(
                Vec::new(),
                self.painter.scene.size,
                self.delay,
                self.colors(),
            )?;
            self.film = Some(film);
            return Ok(Made::Share(0.0));
        };
        if self.next == self.frames {
            return Ok(Made::All(film.finish()?));
        }
        let end = (self.next + rayon::current_num_threads()).min(self.frames);
        let mut moments = Vec::from_iter((self.next..end).map(|k| self.moment(k)));
        moments.dedup();
        let mut moved = std::mem::take(&mut self.moved);
        moved.retain(|(moment, _)| moments.contains(moment));
        moments.retain(|moment| moved.iter().all(|(old, _)| old != moment));
        moved.par_extend(moments.into_par_iter().map(|k| (k, self.painter.set(k))));
        let drawn = (self.next..end).into_par_iter().map(|k| {
            let now = moved.iter().find(|(moment, _)| *moment == self.moment(k));
            self.with_birds(k, &now.expect("it is there").1)
        });
        let drawn = Vec::from_par_iter(drawn);
        self.moved = moved;
        drawn.iter().try_for_each(|frame| film.add(frame))?;
        (self.film, self.next) = (Some(film), end);
        Ok(Made::Share(end as f32 / self.frames as f32))
    }
}
