//! A GIF of a scene, made in steps, so that a program can show how far it is, and stop.

use std::sync::Arc;

use anyhow::Result;
use beaker_collage::geometry::Point;
use beaker_collage::image::{RgbImage, RgbaImage};
use beaker_collage::Bird;
use rayon::prelude::*;

use super::air::{finer, Air};
use super::explain::Tags;
use super::paint::{area, backdrop, front, Layer, Stickers};
use super::text::Writer;
use super::Scene;
use crate::clip::Made;
use crate::draw::draw_bones;
use crate::gif::{Colors, Film};
use crate::skin::Skin;

/// The palette is chosen from so many frames.
const SAMPLES: usize = 4;

pub struct Reel {
    scene: Arc<Scene>,
    skins: Arc<[Skin]>,
    stickers: Stickers,
    /// What is behind all birds, and what hides the feet of some of them. The wind moves both in the same way.
    background: RgbaImage,
    front: Option<RgbaImage>,
    air: Option<Air>,
    notes: Option<Notes>,
    /// The time of a frame in hundredths of a second.
    delay: u16,
    frames: usize,
    film: Option<Film<Vec<u8>>>,
    /// The next frame.
    next: usize,
    /// What the wind has moved for the last frames, and for which moments. Several frames in a row show the same.
    moved: Vec<(f32, Moved)>,
}

/// What is behind the birds at a moment, and what is in front of some of them.
type Moved = (RgbaImage, Option<RgbaImage>);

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
        let mut scene = Arc::unwrap_or_clone(scene);
        for actor in &mut scene.actors {
            actor.idle.in_steps();
        }
        let (scene, air) = (Arc::new(scene), air.map(Air::in_steps));
        let size = match &air {
            Some(_) => finer(&scene, picture.dimensions().into(), scene.size),
            None => scene.size,
        };
        let background = backdrop(&scene, picture, size);
        let front = front(&scene, &background);
        let stickers = Stickers::new(&scene, birds, &skins).with_own(&scene, own);
        let delay = (100.0 / per_second).round().max(2.0) as u16;
        Self {
            stickers,
            background,
            front,
            air,
            notes: None,
            delay,
            frames: (100.0 * scene.seconds / f32::from(delay)).round().max(1.0) as usize,
            film: None,
            next: 0,
            moved: Vec::new(),
            scene,
            skins,
        }
    }

    /// With the cutouts of [`Scene::plants`], in the same order.
    pub fn with_plants(mut self, cutouts: &[Bird]) -> Self {
        self.stickers = self.stickers.with_plants(&self.scene, cutouts);
        self
    }

    /// Also shows how it is made: the bones of the birds, why each one does what it does, where the water and the ground are, and
    /// the routes.
    pub fn explained(mut self) -> Self {
        let writer = Writer::new(self.scene.size[1] as f32);
        self.notes = Some(Notes {
            tags: Tags::new(&self.scene, &self.skins, |lines| writer.size(lines)),
            marks: self.scene.marks(&self.skins),
            writer,
        });
        self
    }

    /// How many frames it has.
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// The frame in which most of the birds can be seen, as a picture of the animation that doesn't move.
    pub fn still(&self, birds: &[Bird]) -> RgbaImage {
        const MOMENTS: usize = 60;
        let (scene, areas) = (&self.scene, Vec::from_iter(birds.iter().map(area)));
        let [width, height] = scene.size.map(|side| side as f32);
        let seen = |number: usize| {
            let time = scene.seconds * number as f32 / self.frames as f32;
            let shares = scene.at(time, &self.skins).into_iter().map(|shown| {
                let area = &areas[shown.bird];
                let whole = shown.bounds(area.size() / 2.0, area.center());
                let wide = whole.right.min(width) - whole.left.max(0.0);
                let high = whole.bottom.min(height) - whole.top.max(0.0);
                wide.max(0.0) * high.max(0.0) / (whole.size().x * whole.size().y).max(1.0)
            });
            shares.sum::<f32>()
        };
        let moments = (0..MOMENTS).map(|k| k * self.frames / MOMENTS);
        let best = moments.max_by(|a, b| seen(*a).total_cmp(&seen(*b)));
        self.frame(best.unwrap_or(0))
    }

    pub fn frame(&self, number: usize) -> RgbaImage {
        self.with_birds(number, &self.moved(self.moment(number)))
    }

    fn time(&self, number: usize) -> f32 {
        self.scene.seconds * number as f32 / self.frames as f32
    }

    /// The moment whose wind a frame shows.
    fn moment(&self, number: usize) -> f32 {
        (self.air.as_ref()).map_or(0.0, |air| air.step(self.time(number)))
    }

    fn moved(&self, moment: f32) -> Moved {
        let moved = |picture: &RgbaImage| match &self.air {
            Some(air) => air.draw(&self.scene, moment, picture),
            None => picture.clone(),
        };
        (moved(&self.background), self.front.as_ref().map(moved))
    }

    fn with_birds(&self, number: usize, (behind, front): &Moved) -> RgbaImage {
        let (scene, skins) = (&self.scene, &self.skins);
        let (time, mut frame) = (self.time(number), behind.clone());
        let paint = |canvas: &mut RgbaImage, layers: &[Layer]| {
            self.stickers.paint(canvas, layers, skins, front.as_ref());
        };
        if let Some(Notes { writer, marks, .. }) = &self.notes {
            paint(&mut frame, marks);
            if let Some((note, area)) = scene.note(|lines| writer.size(lines)) {
                writer.plate(&mut frame, &[note], &area, 1.0);
            }
            for word in scene.words() {
                let high = writer.size(&[word.text]).y;
                let up = if word.is_above { high } else { 0.0 };
                writer.word(&mut frame, word.text, word.at - Point::new(0.0, up));
            }
        }
        paint(&mut frame, &scene.layers(time, skins, self.air.as_ref()));
        if let Some(Notes { writer, tags, .. }) = &self.notes {
            for shown in scene.seen(time, skins, self.air.as_ref()) {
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
        let mut moments = Vec::from_iter((self.next..end).map(|k| self.moment(k)));
        moments.dedup();
        let mut moved = std::mem::take(&mut self.moved);
        moved.retain(|(moment, _)| moments.contains(moment));
        moments.retain(|moment| moved.iter().all(|(old, _)| old != moment));
        moved.par_extend(moments.into_par_iter().map(|k| (k, self.moved(k))));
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
