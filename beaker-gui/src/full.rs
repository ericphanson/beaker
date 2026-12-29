//! Photos with all their pixels, for the pages that show one photo. The next ones are decoded ahead.

use std::collections::HashMap;
use std::sync::Arc;

use crate::collection::Collection;
use crate::tiles::PATIENCE;
use crate::work::{self, Full, Post};
use web_time::Instant;

/// Pixels to keep in memory, beside the photo that is shown: 13 photos of 15 megapixels, or 4 of 45. In a browser, only
/// the textures are kept, but phones have less memory.
const MOST_PIXELS: u64 = if cfg!(target_arch = "wasm32") {
    50_000_000
} else {
    200_000_000
};
/// How many photos are decoded at the same time.
const READERS: usize = if cfg!(target_arch = "wasm32") { 1 } else { 2 };

pub struct FullPhotos {
    known: HashMap<usize, Result<Arc<Full>, String>>,
    /// Since when.
    reading: HashMap<usize, Instant>,
    /// Most urgent first.
    wanted: Vec<usize>,
    post: Post,
}

impl FullPhotos {
    pub fn new(post: Post) -> Self {
        Self {
            known: HashMap::new(),
            reading: HashMap::new(),
            wanted: Vec::new(),
            post,
        }
    }

    /// Says which photos are needed, most urgent first. The others are forgotten.
    pub fn want(&mut self, photos: Vec<usize>) {
        self.wanted = photos;
    }

    pub fn get(&self, photo: usize) -> Option<&Result<Arc<Full>, String>> {
        self.known.get(&photo)
    }

    /// Whether it takes so long to read this photo that somebody may think that nothing happens.
    pub fn is_slow(&self, photo: usize) -> bool {
        let since = self.reading.get(&photo);
        since.is_some_and(|since| since.elapsed() > PATIENCE)
    }

    pub fn is_reading(&self) -> bool {
        !self.reading.is_empty()
    }

    pub fn take(&mut self, photo: usize, full: Result<Arc<Full>, String>) {
        self.reading.remove(&photo);
        self.known.insert(photo, full);
    }

    /// Forgets the photos that could not be read, so that they are tried again.
    pub fn forget_failures(&mut self) {
        self.known.retain(|_, full| full.is_ok());
    }

    /// Reads what is wanted and frees the rest. To be called after all views.
    pub fn end_frame(&mut self, collection: &Collection) {
        let (mut pixels, mut near) = (0, Vec::new());
        for (k, &photo) in self.wanted.iter().enumerate() {
            let [width, height] = collection.photos[photo].size().unwrap_or([6000, 4000]);
            pixels += u64::from(width) * u64::from(height);
            if k > 0 && pixels > MOST_PIXELS {
                break;
            }
            near.push(photo);
        }
        self.wanted.clear();
        self.known
            .retain(|photo, full| near.contains(photo) || full.is_err());
        for photo in near {
            if self.reading.len() >= READERS {
                break;
            }
            if !self.known.contains_key(&photo) && !self.reading.contains_key(&photo) {
                self.reading.insert(photo, Instant::now());
                let path = collection.photos[photo].source.path.clone();
                work::read(photo, path, self.post.clone());
            }
        }
    }
}
