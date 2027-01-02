//! Pictures for tiles: whole photos and parts of them, in exactly the pixels in which they are shown.
//!
//! A view asks for a picture in every frame in which it is visible. If the picture is not there yet, it is made on
//! another thread, and until then `Tiles` offers one of another size, or a part of the whole photo. Textures that have
//! not been shown for the longest time are freed when all together take more than `MOST_BYTES`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use beaker::geometry::PixelRect;
use beaker::sort::Sort;
use egui::{pos2, vec2, ColorImage, Rect, TextureHandle, TextureId, TextureOptions};

use crate::collection::Collection;
use crate::kept::Kept;
use crate::work::{self, Post, Queue, Want};

/// Memory for textures. A window of 2560 x 1440 points with two pixels per point has 59 MB of pixels.
const MOST_BYTES: usize = 200_000_000;
/// How long a picture may take before there is a sign that beaker works on it.
pub const PATIENCE: f64 = 0.3;

#[derive(Default)]
pub struct Tiles {
    textures: HashMap<Want, Texture>,
    /// The sizes in which there is a picture of a photo or a part of it.
    sizes: HashMap<(usize, Option<PixelRect>), Vec<Want>>,
    bytes: usize,
    frame: u64,
    /// What is missing in this frame, most urgent first.
    missing: Vec<Want>,
    /// The photos that are shown in this frame, and those of the last one.
    seen: Vec<usize>,
    seen_before: Vec<usize>,
    /// What the queue was told last.
    asked: Vec<Want>,
    /// Since when that is missing, in seconds.
    since: HashMap<Want, f64>,
    ctx: egui::Context,
    failed: HashSet<(usize, Option<PixelRect>)>,
    queue: Arc<Queue>,
}

struct Texture {
    handle: TextureHandle,
    /// The last frame in which it was shown.
    shown: u64,
}

/// A texture and the part of it to paint.
#[derive(Clone, Copy)]
pub struct Picture {
    pub texture: TextureId,
    pub uv: Rect,
}

impl Tiles {
    pub fn new(kept: Arc<Kept>, post: Post) -> Self {
        let mut tiles = Self::default();
        tiles.ctx = post.ctx.clone();
        work::make_tiles(tiles.queue.clone(), kept, post);
        tiles
    }

    /// The picture of a photo, or of a part of it, for a place of this many pixels. `size` is that of the photo. `None` if
    /// there is nothing yet.
    pub fn get(&mut self, want: Want, size: [u32; 2]) -> Option<Picture> {
        let all = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
        if self.seen.last() != Some(&want.photo) {
            self.seen.push(want.photo);
        }
        if let Some(texture) = self.textures.get_mut(&want) {
            texture.shown = self.frame;
            let texture = texture.handle.id();
            return Some(Picture { texture, uv: all });
        }
        let other = self.other(want, size);
        if !self.has_failed(want.photo, want.part) {
            self.missing.push(want);
        }
        other
    }

    /// The picture in exactly these pixels, or `None` until it is there.
    pub fn exact(&mut self, want: Want) -> Option<TextureId> {
        if let Some(texture) = self.textures.get_mut(&want) {
            texture.shown = self.frame;
            return Some(texture.handle.id());
        }
        if !self.has_failed(want.photo, want.part) {
            self.missing.push(want);
        }
        None
    }

    /// A part of a photo, cut out of what there is of the whole photo.
    pub fn rough(
        &mut self,
        photo: usize,
        part: Option<PixelRect>,
        size: [u32; 2],
    ) -> Option<Picture> {
        let part = part.unwrap_or(PixelRect {
            x: 0,
            y: 0,
            width: size[0],
            height: size[1],
        });
        // The largest one there is.
        let want = Want {
            photo,
            part: Some(part),
            width: u32::MAX,
            height: 1,
        };
        self.other(want, size)
    }

    /// The same picture in another size, or cut out of the whole photo.
    fn other(&mut self, want: Want, size: [u32; 2]) -> Option<Picture> {
        let nearest = |part| {
            let off = |other: &&Want| other.width.abs_diff(want.width);
            self.sizes
                .get(&(want.photo, part))?
                .iter()
                .min_by_key(off)
                .copied()
        };
        let other = nearest(want.part).or_else(|| nearest(None))?;
        let texture = self.textures.get_mut(&other)?;
        texture.shown = self.frame;
        let uv = match want.part {
            Some(part) if other.part.is_none() => {
                let [width, height] = size.map(|side| side as f32);
                let min = vec2(part.x as f32 / width, part.y as f32 / height);
                let size = vec2(part.width as f32 / width, part.height as f32 / height);
                Rect::from_min_size(min.to_pos2(), size)
            }
            _ => Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
        };
        let texture = texture.handle.id();
        Some(Picture { texture, uv })
    }

    /// Whether nothing was missing in the last frame.
    pub fn is_complete(&self) -> bool {
        self.asked.is_empty()
    }

    /// Whether this picture takes so long that somebody may think that nothing happens.
    pub fn is_slow(&self, photo: usize, part: Option<PixelRect>) -> bool {
        let is_it = |want: &Want| (want.photo, want.part) == (photo, part);
        let (mut since, now) = (self.since.iter(), self.ctx.input(|input| input.time));
        since.any(|(want, since)| is_it(want) && now - since > PATIENCE)
    }

    pub fn has_failed(&self, photo: usize, part: Option<PixelRect>) -> bool {
        self.failed.contains(&(photo, part))
    }

    /// Takes a picture that was made.
    pub fn take(&mut self, ctx: &egui::Context, want: Want, picture: Result<ColorImage, String>) {
        let key = (want.photo, want.part);
        let Ok(picture) = picture else {
            self.failed.insert(key);
            return;
        };
        self.free(want); // It can come twice from a browser, see `Page::make_tiles`
        self.bytes += 4 * picture.width() * picture.height();
        let handle = ctx.load_texture("tile", picture, TextureOptions::LINEAR);
        let shown = self.frame;
        self.textures.insert(want, Texture { handle, shown });
        let sizes = self.sizes.entry(key).or_default();
        if !sizes.contains(&want) {
            sizes.push(want);
        }
    }

    /// Asks for what was missing in this frame and frees what was not shown for long. To be called after all views.
    pub fn end_frame(&mut self, collection: &Collection) {
        self.frame += 1;
        let now = self.ctx.input(|input| input.time);
        let missing = std::mem::take(&mut self.missing);
        let mut since = std::mem::take(&mut self.since);
        let times = missing.iter().map(|want| {
            let time = since.remove(want);
            (*want, time.unwrap_or(now))
        });
        self.since = times.collect();
        let seen = std::mem::take(&mut self.seen);
        if missing != self.asked || seen != self.seen_before {
            // The queue takes from the end.
            let path = |want: &Want| {
                Some((
                    *want,
                    collection.photos.get(want.photo)?.source.path.clone(),
                ))
            };
            let wants = missing.iter().rev().filter_map(path).collect();
            self.queue.replace(wants, &seen);
            (self.asked, self.seen_before) = (missing, seen);
        }
        if self.bytes > MOST_BYTES {
            let mut old = Vec::from_iter(
                self.textures
                    .iter()
                    .map(|(&want, texture)| (texture.shown, want)),
            );
            old.retain(|&(shown, _)| shown + 1 < self.frame);
            old.order_by_key(|&(shown, _)| shown);
            for (_, want) in old {
                // Some more than necessary, so that this is not done in every frame.
                if self.bytes <= MOST_BYTES / 10 * 9 {
                    break;
                }
                self.free(want);
            }
        }
    }

    fn free(&mut self, want: Want) {
        if let Some(texture) = self.textures.remove(&want) {
            let [width, height] = texture.handle.resolution();
            self.bytes -= 4 * width * height;
        }
        if let Some(sizes) = self.sizes.get_mut(&(want.photo, want.part)) {
            sizes.retain(|other| *other != want);
        }
    }

    /// Forgets the pictures of a photo that was read again.
    pub fn forget(&mut self, photo: usize) {
        self.failed.retain(|&(failed, _)| failed != photo);
    }
}

impl Drop for Tiles {
    fn drop(&mut self) {
        self.queue.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collection::tests::day;

    fn want(photo: usize, width: u32) -> Want {
        Want {
            photo,
            part: None,
            width,
            height: 100,
        }
    }

    fn picture(width: u32) -> Result<ColorImage, String> {
        Ok(ColorImage::filled(
            [width as usize, 100],
            egui::Color32::RED,
        ))
    }

    #[test]
    fn another_size_stands_in_until_the_right_one_is_there() {
        let (ctx, mut tiles) = (egui::Context::default(), Tiles::default());
        assert!(tiles.get(want(0, 200), [600, 400]).is_none());
        tiles.take(&ctx, want(0, 200), picture(200));
        let first = tiles.get(want(0, 200), [600, 400]).unwrap().texture;
        assert_eq!(tiles.get(want(0, 300), [600, 400]).unwrap().texture, first);
        assert_eq!(tiles.missing, [want(0, 200), want(0, 300)]);
        tiles.take(&ctx, want(0, 300), picture(300));
        assert_ne!(tiles.get(want(0, 300), [600, 400]).unwrap().texture, first);
    }

    #[test]
    fn memory_is_limited_but_what_is_shown_stays() {
        let (ctx, mut tiles, day) = (egui::Context::default(), Tiles::default(), day());
        let large = |photo| Want {
            photo,
            part: None,
            width: 2048,
            height: 2048,
        };
        for photo in 0..30 {
            let picture = ColorImage::filled([2048, 2048], egui::Color32::RED);
            tiles.take(&ctx, large(photo), Ok(picture));
            tiles.get(large(0), [600, 400]);
            tiles.end_frame(&day);
            assert!(tiles.bytes <= MOST_BYTES + 4 * 2048 * 2048);
        }
        assert!(tiles.textures.contains_key(&large(0)) && tiles.textures.contains_key(&large(29)));
        assert!(!tiles.textures.contains_key(&large(1)));
        assert_eq!(
            tiles.textures.len(),
            tiles.sizes.values().map(Vec::len).sum::<usize>()
        );
    }

    #[test]
    fn a_photo_that_fails_is_not_asked_for_again() {
        let (ctx, mut tiles) = (egui::Context::default(), Tiles::default());
        tiles.take(&ctx, want(3, 100), Err("it is cut short".into()));
        assert!(tiles.get(want(3, 100), [600, 400]).is_none() && tiles.missing.is_empty());
        tiles.forget(3);
        assert!(tiles.get(want(3, 100), [600, 400]).is_none() && !tiles.missing.is_empty());
    }
}
