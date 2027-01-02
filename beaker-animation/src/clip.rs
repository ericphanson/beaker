//! A GIF of a collage whose birds move, made in small steps, so that a program can show how far it is, and stop.

use anyhow::Result;
use beaker_collage::bough::Planted;
use beaker_collage::geometry::Point;
use beaker_collage::image::{imageops, RgbaImage};
use beaker_collage::Bird;

use crate::act::Act;
use crate::boughs::Boughs;
use crate::draw::{Puppet, FINER};
use crate::gif::{self, Colors, Film};
use crate::scene::paint::Waving;
use crate::scene::Light;
use crate::skin::Pose;
use crate::sway::{Held, Moved};

/// The palette is chosen from so many frames.
const SAMPLES: usize = 4;

/// What there is after a step.
pub enum Made {
    /// How much is done, from 0 to 1.
    Share(f32),
    /// The file.
    All(Vec<u8>),
}

pub(crate) struct Player {
    pub puppet: Puppet,
    act: Act,
    /// The plant on which it sits, and where it holds on.
    holds_on: Option<(usize, Held)>,
}

impl Player {
    /// Where it is on the canvas, and its pose. `bent` says how the plants are bent then.
    pub fn at(&self, time: f32, bent: &[Vec<Moved>]) -> (Point, Pose) {
        let held = self.holds_on.as_ref();
        let off = held.map(|(plant, held)| held.off(&bent[*plant]));
        let at = self.puppet.place.at + off.unwrap_or_default();
        (at, self.act.pose(time))
    }
}

pub struct Clip {
    pub(crate) below: RgbaImage,
    pub(crate) above: Option<RgbaImage>,
    pub(crate) cast: Vec<Player>,
    /// Plants behind the birds, which the wind moves.
    pub(crate) boughs: Option<(Boughs, Vec<Waving>)>,
    pub(crate) seconds: f32,
    /// How fast the birds are, where 1 is natural.
    pub(crate) speed: f32,
    /// The time of a frame in hundredths of a second.
    delay: u16,
    frames: usize,
    samples: Vec<RgbaImage>,
    film: Option<Film<Vec<u8>>>,
    /// The next frame.
    next: usize,
}

impl Clip {
    /// What lies below the birds, which has to be opaque, and what lies above them.
    pub fn new(below: RgbaImage, above: Option<RgbaImage>, seconds: f32, per_second: f32) -> Self {
        let delay = (100.0 / per_second).round().max(2.0) as u16;
        Self {
            below,
            above,
            cast: Vec::new(),
            boughs: None,
            seconds,
            speed: 1.0,
            delay,
            frames: (100.0 * seconds / f32::from(delay)).round().max(1.0) as usize,
            samples: Vec::new(),
            film: None,
            next: 0,
        }
    }

    /// The birds do everything faster or slower. So that the end fits to the beginning, `seconds` has to be as much shorter or
    /// longer than what they do.
    pub fn at_speed(mut self, speed: f32) -> Self {
        self.speed = speed;
        self
    }

    pub fn size(&self) -> [u32; 2] {
        self.below.dimensions().into()
    }

    /// How many frames it has.
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// The plants of a collage on a branch, with their cutouts. They have to come before the birds.
    pub fn with_boughs(mut self, boughs: Boughs, planted: &[Planted], cutouts: &[Bird]) -> Self {
        let plants = boughs.plants.iter().zip(planted).zip(cutouts);
        let plants = plants.map(|((swaying, planted), cutout)| {
            Waving::new(swaying, planted, cutout, FINER, Light::default())
        });
        let plants = plants.collect();
        self.boughs = Some((boughs, plants));
        self
    }

    /// Another bird, in front of the others.
    pub fn add(&mut self, puppet: Puppet, act: Act) {
        let boughs = self.boughs.as_ref().zip(puppet.foot);
        let holds_on = boughs.and_then(|((boughs, _), foot)| boughs.hold(foot, &puppet.place));
        self.cast.push(Player {
            puppet,
            act: act.in_steps(),
            holds_on,
        });
    }

    /// How the plants are bent at a moment.
    pub(crate) fn bent(&self, time: f32) -> Vec<Vec<Moved>> {
        let boughs = self.boughs.as_ref();
        boughs.map_or_else(Vec::new, |(boughs, _)| boughs.at(time))
    }

    pub fn frame(&self, number: usize) -> RgbaImage {
        let time = self.speed * self.seconds * number as f32 / self.frames as f32;
        let mut canvas = self.below.clone();
        let bent = self.bent(gif::step(time));
        if let Some((boughs, plants)) = &self.boughs {
            for ((swaying, plant), moved) in boughs.plants.iter().zip(plants).zip(&bent) {
                plant.paint(&mut canvas, &swaying.points(moved));
            }
        }
        for player in &self.cast {
            let (at, pose) = player.at(time, &bent);
            player.puppet.draw_at(at, &mut canvas, &pose);
        }
        if let Some(above) = &self.above {
            imageops::overlay(&mut canvas, above, 0, 0);
        }
        canvas
    }

    /// Draws one frame, or chooses the colors. Not to be called again after the whole file has come.
    pub fn step(&mut self) -> Result<Made> {
        let done = self.samples.len();
        let steps = (SAMPLES + 1 + self.frames) as f32;
        if let Some(mut film) = self.film.take() {
            if self.next == self.frames {
                return Ok(Made::All(film.finish()?));
            }
            film.add(&self.frame(self.next))?;
            self.film = Some(film);
            self.next += 1;
            return Ok(Made::Share((SAMPLES + 1 + self.next) as f32 / steps));
        }
        if done < SAMPLES {
            self.samples.push(self.frame(done * self.frames / SAMPLES));
        } else {
            let birds = self.cast.iter().filter_map(|player| player.puppet.colors());
            let birds = Vec::from_iter(birds);
            let colors = Colors::with_birds(std::mem::take(&mut self.samples), birds);
            self.film = Some(Film::new(Vec::new(), self.size(), self.delay, colors)?);
        }
        Ok(Made::Share((done + 1) as f32 / steps))
    }
}
