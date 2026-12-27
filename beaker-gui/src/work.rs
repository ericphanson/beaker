//! Everything slow, away from the thread that draws. `native` does it on threads and `web` in a browser, behind the
//! same few functions. Results come back as `News` through one channel, and work that takes long stops when its
//! `Handle` is dropped.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::task::Waker;

use anyhow::{ensure, Result};
use beaker::geometry::PixelRect;
use beaker::overlay::{resized, shrunk};
use beaker::photo::{Found, Photo};
use beaker::record::Record;
use beaker::session::Device;
use beaker::species;
use beaker::watch::Event;
use egui::{ColorImage, TextureHandle, TextureOptions};
use image::codecs::jpeg::JpegEncoder;
use image::RgbImage;
use serde::{Deserialize, Serialize};

use crate::kept::Kept;

#[cfg(not(target_arch = "wasm32"))]
mod native;
#[cfg(target_arch = "wasm32")]
pub mod web;

#[cfg(not(target_arch = "wasm32"))]
pub use native::*;
#[cfg(target_arch = "wasm32")]
pub use web::{
    analyze, ask, can_pick_folders, keep, make_tiles, missing, open, read, save, ADDS, ASKS,
    HAS_EXAMPLES, ROLES,
};

/// The longest side of the picture of a whole photo that goes to the graphics card.
const SCREEN: u32 = 4096;

pub enum News {
    /// What beaker is doing before and while it analyzes photos.
    Doing(Event),
    /// The photos in what was opened. The next news is `Known`.
    Found(Arc<Found>),
    Known(Known),
    /// A photo was decoded and is analyzed next. Its record has no birds yet.
    Read(usize, Record),
    Analyzed(usize, Result<Record, String>),
    /// Why birds get no names. They are still found.
    Nameless(String),
    /// All photos are analyzed or the work was stopped, or this is why it cannot go on.
    Ended(Result<(), String>),
    Tile(Want, Result<ColorImage, String>),
    Full(usize, Result<Arc<Full>, String>),
    /// How many files are saved.
    Saving(Event),
    Saved(Result<Saved, String>),
    /// Something could not be written that the owner did not ask for just now.
    Trouble(String),
}

/// What earlier sessions left behind about the photos.
#[derive(Default)]
pub struct Known {
    pub records: Vec<(usize, Record)>,
    /// The owner's stars in XMP files.
    pub stars: Vec<(usize, Option<u8>)>,
    pub diary: HashMap<PathBuf, crate::kept::Entry>,
}

/// How photos are analyzed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Options {
    /// The least confidence for a bird, or `None` for the model's own.
    pub confidence: Option<f32>,
    /// Also search each photo in tiles.
    pub small_birds: bool,
    /// Look again at this many of the largest birds from close up.
    pub close_ups: usize,
    pub names: bool,
    /// How many of 100 names should be right.
    pub sure: String,
    /// Latitude and longitude for photos without a place.
    pub near: Option<[f64; 2]>,
    /// Ignore where photos were taken.
    pub anywhere: bool,
    /// Score the technical quality of whole photos.
    pub quality: bool,
    pub device: Device,
    pub threads: Option<usize>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            confidence: None,
            small_birds: false,
            close_ups: 0,
            names: true,
            sure: species::SURE.into(),
            near: None,
            anywhere: false,
            quality: false,
            device: Device::Auto,
            threads: None,
        }
    }
}

/// A photo with all its pixels.
pub struct Full {
    pub photo: Photo,
    /// The whole photo, small enough for the graphics card.
    pub screen: TextureHandle,
}

pub struct Saved {
    /// What was saved, as a sentence.
    pub text: String,
    pub errors: Vec<String>,
    /// The photos whose stars are now in their XMP files.
    pub written: Vec<usize>,
}

pub enum Target {
    /// XMP files next to the photos.
    Stars,
    /// Copies of the photos in this folder.
    Folder(PathBuf),
}

/// Sends news to the window and wakes it up.
#[derive(Clone)]
pub struct Post {
    pub news: Sender<News>,
    pub ctx: egui::Context,
}

impl Post {
    pub fn send(&self, news: News) {
        // Nobody listens any more once other photos are open.
        let _ = self.news.send(news);
        self.ctx.request_repaint();
    }

    /// Uploads a picture, made smaller if the graphics card needs that.
    fn picture(&self, pixels: &RgbImage, longest_side: u32) -> TextureHandle {
        let most = self.ctx.input(|input| input.max_texture_side);
        let small = shrunk(pixels, longest_side.min(most as u32));
        self.ctx
            .load_texture("photo", color_image(&small), TextureOptions::LINEAR)
    }
}

fn color_image(pixels: &RgbImage) -> ColorImage {
    let size = [pixels.width() as usize, pixels.height() as usize];
    ColorImage::from_rgb(size, pixels.as_raw())
}

pub type Stop = Arc<AtomicBool>;

/// Work goes on until it is done or this is dropped.
pub struct Handle(pub Stop);

impl Drop for Handle {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// A picture for a tile: a part of a photo, or all of it, in pixels of the screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Want {
    pub photo: usize,
    pub part: Option<PixelRect>,
    pub width: u32,
    pub height: u32,
}

/// The pictures that are wanted now, most urgent last. The window replaces the list in every frame, so what has been
/// scrolled out of view is forgotten.
#[derive(Default)]
pub struct Queue {
    list: Mutex<List>,
    more: Condvar,
}

#[derive(Default)]
struct List {
    wants: Vec<(Want, PathBuf)>,
    /// Those that are being made.
    in_hand: HashSet<Want>,
    is_closed: bool,
    /// In a browser, tasks wait here instead of threads.
    waiting: Vec<Waker>,
}

impl Queue {
    fn list(&self) -> std::sync::MutexGuard<'_, List> {
        self.list.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn replace(&self, wants: Vec<(Want, PathBuf)>) {
        self.list().wants = wants;
        self.wake();
    }

    pub fn close(&self) {
        self.list().is_closed = true;
        self.wake();
    }

    fn wake(&self) {
        self.more.notify_all();
        let waiting = std::mem::take(&mut self.list().waiting);
        waiting.into_iter().for_each(Waker::wake);
    }

    /// Takes the next one, or returns `None` if there is none now.
    fn try_next(list: &mut List) -> Option<(Want, PathBuf)> {
        while let Some((want, path)) = list.wants.pop() {
            if list.in_hand.insert(want) {
                return Some((want, path));
            }
        }
        None
    }

    fn done(&self, want: Want) {
        self.list().in_hand.remove(&want);
    }
}

/// Longest sides of the copies that are kept of photos and their parts. A tile is made from the smallest that has
/// enough pixels.
const LEVELS: [u32; 4] = [512, 1024, 2048, 4096];

fn copy_name(id: &str, part: Option<PixelRect>, level: u32) -> String {
    match part {
        None => format!("{id}-{level}"),
        Some(PixelRect {
            x,
            y,
            width,
            height,
        }) => format!("{id}-{x}-{y}-{width}-{height}-{level}"),
    }
}

/// Makes a picture from a copy that was kept.
fn tile_from_copy(want: Want, id: &str, kept: &Kept) -> Option<ColorImage> {
    let longest = want.width.max(want.height);
    let levels = LEVELS.into_iter().filter(|&level| level >= longest);
    let copy = levels
        .filter_map(|level| kept.copy(&copy_name(id, want.part, level)))
        .next()?;
    let copy = image::load_from_memory(&copy).ok()?.into_rgb8();
    Some(tile(&copy, None, want))
}

/// Makes a picture from the photo, and keeps a copy for the next time.
fn tile_from_photo(want: Want, id: &str, kept: &Kept, photo: &RgbImage) -> Result<ColorImage> {
    if let Some(part) = want.part {
        let fits = part.x + part.width <= photo.width() && part.y + part.height <= photo.height();
        ensure!(fits, "the photo has changed");
    }
    let longest = want.width.max(want.height);
    if let Some(level) = LEVELS.into_iter().find(|&level| level >= longest) {
        keep_copy(id, want.part, level, kept, photo);
    }
    Ok(tile(photo, want.part, want))
}

fn whole(photo: &RgbImage) -> PixelRect {
    PixelRect {
        x: 0,
        y: 0,
        width: photo.width(),
        height: photo.height(),
    }
}

fn tile(photo: &RgbImage, part: Option<PixelRect>, want: Want) -> ColorImage {
    let part = part.unwrap_or(whole(photo));
    color_image(&resized(photo, part, want.width.max(1), want.height.max(1)))
}

fn keep_copy(id: &str, part: Option<PixelRect>, level: u32, kept: &Kept, photo: &RgbImage) {
    let name = copy_name(id, part, level);
    if kept.has_copy(&name) {
        return;
    }
    let part = part.unwrap_or(whole(photo));
    let scale = (f64::from(level) / f64::from(part.width.max(part.height))).min(1.0);
    let side = |side: u32| ((f64::from(side) * scale).round() as u32).max(1);
    let small = resized(photo, part, side(part.width), side(part.height));
    let mut jpeg = Vec::new();
    if JpegEncoder::new_with_quality(&mut jpeg, 88)
        .encode_image(&small)
        .is_ok()
    {
        kept.keep_copy(&name, jpeg);
    }
}
