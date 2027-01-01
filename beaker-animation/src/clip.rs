//! A GIF of a collage whose birds move, made in small steps, so that a program can show how far it is, and stop.

use anyhow::Result;
use beaker_collage::image::{imageops, RgbaImage};

use crate::act::Act;
use crate::draw::Puppet;
use crate::gif::{Colors, Film};

/// The palette is chosen from so many frames.
const SAMPLES: usize = 4;

/// What there is after a step.
pub enum Made {
    /// How much is done, from 0 to 1.
    Share(f32),
    /// The file.
    All(Vec<u8>),
}

pub struct Clip {
    pub(crate) below: RgbaImage,
    pub(crate) above: Option<RgbaImage>,
    pub(crate) cast: Vec<(Puppet, Act)>,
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

    /// Another bird, in front of the others.
    pub fn add(&mut self, puppet: Puppet, act: Act) {
        self.cast.push((puppet, act.in_steps()));
    }

    pub fn frame(&self, number: usize) -> RgbaImage {
        let time = self.speed * self.seconds * number as f32 / self.frames as f32;
        let mut canvas = self.below.clone();
        for (puppet, act) in &self.cast {
            puppet.draw(&mut canvas, &act.pose(time));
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
            let colors = Colors::of(&std::mem::take(&mut self.samples));
            self.film = Some(Film::new(Vec::new(), self.size(), self.delay, colors)?);
        }
        Ok(Made::Share((done + 1) as f32 / steps))
    }
}
