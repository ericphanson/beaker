//! Everything that takes too long to do while drawing. Functions here return at once and report to the window as `News`.
//! Those that return a `Handle` stop when it is dropped. `native` runs the work on threads, `web` as promises.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;

use beaker::overlay;
use beaker::photo::{Found, Photo};
use beaker::watch::Event;
use egui::{ColorImage, TextureHandle, TextureOptions};
use image::RgbImage;

use crate::choice::Seen;

#[cfg(not(target_arch = "wasm32"))]
mod native;
#[cfg(target_arch = "wasm32")]
pub mod web;

#[cfg(not(target_arch = "wasm32"))]
pub use native::*;
#[cfg(target_arch = "wasm32")]
pub use web::{find_and_judge, judge, missing, name, read, save};

/// Longest sides of the small picture kept of each photo, and at most of the one shown when all of a
/// photo is in view.
const THUMBNAIL: u32 = 256;
const SCREEN: u32 = 4096;

#[cfg_attr(target_arch = "wasm32", allow(dead_code))] // Not all of it works in a browser yet
pub enum News {
    /// What beaker does before and while it judges the photos.
    Doing(Event),
    Found(Arc<Found>),
    /// A photo that was read, and is judged next.
    Read(usize, Seen, TextureHandle),
    Judged(usize, Result<Seen, String>),
    /// Beaker judged all photos or was told to stop, or this is why it cannot go on.
    Ended(Result<(), String>),
    Full(usize, Result<Arc<Full>, String>),
    /// What beaker does before it can name birds.
    Naming(Event),
    /// The names of the birds in a photo.
    Named(usize, String),
    /// No bird can be named.
    Nameless(String),
    /// How many photos are saved.
    Saving(Event),
    Saved(Result<Saved, String>),
}

/// A photo with all its pixels.
pub struct Full {
    pub photo: Photo,
    /// The whole photo, small enough for a graphics card.
    pub screen: TextureHandle,
}

pub struct Saved {
    pub text: String,
    pub errors: Vec<String>,
    pub is_stopped: bool,
}

/// Brings news to the window and wakes it.
#[derive(Clone)]
pub struct Post {
    pub news: Sender<News>,
    pub ctx: egui::Context,
}

impl Post {
    fn send(&self, news: News) {
        // Nobody listens once other photos are open.
        let _ = self.news.send(news);
        self.ctx.request_repaint();
    }

    /// Hands a picture to the graphics card, no larger than the card takes.
    fn picture(&self, pixels: &RgbImage, longest_side: u32) -> TextureHandle {
        let most = self.ctx.input(|input| input.max_texture_side);
        let small = overlay::shrunk(pixels, longest_side.min(most as u32));
        let size = [small.width() as usize, small.height() as usize];
        let image = ColorImage::from_rgb(size, small.as_raw());
        self.ctx
            .load_texture("photo", image, TextureOptions::LINEAR)
    }
}

/// Set to stop the work.
pub type Stop = Arc<AtomicBool>;

/// Work that goes on until it is done, or until this is dropped.
pub struct Handle(pub Stop);

impl Drop for Handle {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// A photo whose birds are to be named.
pub type Unnamed = (usize, Arc<Full>, Seen);

/// Where the choice goes.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))] // Not all of it works in a browser yet
pub enum Target {
    Stars,
    Folder(PathBuf),
}
