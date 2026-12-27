//! The large photo: all of it, or its pixels one to one with those of the screen.

use beaker::geometry::BBox;
use beaker::overlay::{BIRD, HEAD};
use egui::{
    pos2, vec2, Color32, ColorImage, Pos2, Rect, Stroke, TextureHandle, TextureOptions, Vec2,
};
use image::{Rgb, RgbImage};

use crate::choice::Seen;
use crate::work::Full;

/// All of a texture.
pub const EVERYTHING: Rect = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));

/// How the photo is looked at.
pub struct Picture {
    /// Every pixel, not all of the photo.
    pub is_close: bool,
    /// With boxes round the birds. The window tells the sharpness only with them.
    pub with_findings: bool,
    /// How far the bird's head is from the middle, in pixels.
    pub moved: Vec2,
    /// The pixels in view, of which photo they are, and which.
    pixels: Option<(usize, [usize; 4], TextureHandle)>,
}

/// Where the whole photo lies, in pixels of the screen. In a close look the head is in the middle of
/// the view, but for what it was moved, so that it stays there from shot to shot.
fn place(view: Rect, size: Vec2, close: Option<(Pos2, Vec2)>) -> Rect {
    match close {
        Some((head, moved)) => {
            // Whole pixels, or they would be mixed.
            let corner = view.center().to_vec2() + moved - head.to_vec2();
            Rect::from_min_size(corner.round().to_pos2(), size)
        }
        None => {
            let scale = (view.size() / size).min_elem().min(1.0);
            Rect::from_center_size(view.center(), size * scale)
        }
    }
}

impl Picture {
    pub fn new() -> Self {
        Self {
            is_close: false,
            with_findings: true,
            moved: Vec2::ZERO,
            pixels: None,
        }
    }

    /// Switches between the whole photo and its pixels.
    pub fn switch(&mut self) {
        self.is_close = !self.is_close;
        self.moved = Vec2::ZERO;
    }

    /// Shows photo `i`, all of it or the place round `focus`; the thumbnail stands in until the photo is read.
    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        i: usize,
        seen: &Seen,
        focus: Option<(f32, f32)>,
        thumbnail: &TextureHandle,
        full: Option<&Full>,
    ) {
        let view = ui.available_rect_before_wrap();
        let response = ui.allocate_rect(view, egui::Sense::click_and_drag());
        if response.clicked() {
            self.switch();
        }
        let points = 1.0 / ui.ctx().pixels_per_point();
        if self.is_close {
            self.moved += response.drag_delta() / points;
        }

        let size = vec2(seen.size[0] as f32, seen.size[1] as f32);
        let focus = focus.map_or((size / 2.0).to_pos2(), Pos2::from);
        let close = self.is_close.then_some((focus, self.moved));
        let screen = Rect::from_min_max((view.min / points).round(), (view.max / points).round());
        let photo = place(screen, size, close);
        let painter = ui.painter().with_clip_rect(view);
        let paint = |texture: &TextureHandle, place: Rect| {
            painter.image(texture.id(), place * points, EVERYTHING, Color32::WHITE);
        };
        let part = photo.intersect(screen);
        match full {
            Some(full) if !self.is_close => paint(&full.screen, photo),
            Some(full) if part.is_positive() => {
                paint(
                    self.pixels(ui.ctx(), i, &full.photo.pixels, photo, part),
                    part,
                );
            }
            Some(_) => {}
            None => paint(thumbnail, photo),
        }

        if self.with_findings {
            let scale = photo.width() / size.x * points;
            let corner = photo.min * points;
            let draw = |bbox: BBox, width: f32, Rgb([r, g, b]): Rgb<u8>| {
                let at = |x, y| corner + vec2(x, y) * scale;
                let rect = Rect::from_min_max(at(bbox.x1, bbox.y1), at(bbox.x2, bbox.y2));
                let edge = Stroke::new(width + 2.0, Color32::from_black_alpha(90));
                painter.rect_stroke(rect, 0.0, edge);
                painter.rect_stroke(rect, 0.0, Stroke::new(width, Color32::from_rgb(r, g, b)));
            };
            for bird in seen.birds() {
                draw(bird.body.bbox, 1.0, BIRD);
                bird.head.iter().for_each(|head| draw(head.bbox, 1.0, HEAD));
            }
            // The one that the photo is judged by.
            if let Some(bbox) = seen.judged() {
                draw(bbox, 2.0, HEAD);
            }
        }
    }

    /// The `part` of a photo in view. Only this goes to the graphics card, which could not hold many
    /// photos, nor a very large one.
    fn pixels(
        &mut self,
        ctx: &egui::Context,
        i: usize,
        pixels: &RgbImage,
        photo: Rect,
        part: Rect,
    ) -> &TextureHandle {
        let corner = part.min - photo.min;
        let numbers = [corner.x, corner.y, part.width(), part.height()];
        let place = numbers.map(|n| n.round() as usize);
        if !matches!(&self.pixels, Some((known, at, _)) if (*known, *at) == (i, place)) {
            let image = crop(pixels, place);
            let texture = ctx.load_texture("pixels", image, TextureOptions::NEAREST);
            self.pixels = Some((i, place, texture));
        }
        &self.pixels.as_ref().expect("it was just made").2
    }
}

fn crop(pixels: &RgbImage, [x, y, width, height]: [usize; 4]) -> ColorImage {
    let row = pixels.width() as usize * 3;
    let rows = pixels.chunks_exact(row).skip(y).take(height);
    let colours = rows.flat_map(|row| row[x * 3..][..width * 3].as_chunks().0);
    ColorImage {
        size: [width, height],
        pixels: colours
            .map(|&[r, g, b]| Color32::from_rgb(r, g, b))
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VIEW: Rect = Rect::from_min_max(pos2(0.0, 50.0), pos2(1000.0, 850.0));

    #[test]
    fn the_whole_photo_fits_the_view_and_is_never_enlarged() {
        let photo = place(VIEW, vec2(4000.0, 2000.0), None);
        assert_eq!(
            photo,
            Rect::from_center_size(VIEW.center(), vec2(1000.0, 500.0))
        );
        let photo = place(VIEW, vec2(100.0, 100.0), None);
        assert_eq!(photo.size(), vec2(100.0, 100.0));
    }

    #[test]
    fn the_head_stays_where_it_is_from_shot_to_shot() {
        let moved = vec2(120.0, -30.0);
        for head in [pos2(2000.0, 900.0), pos2(1800.0, 1100.0), pos2(10.0, 10.0)] {
            let photo = place(VIEW, vec2(6000.0, 4000.0), Some((head, moved)));
            assert_eq!(photo.min + head.to_vec2(), VIEW.center() + moved);
            assert_eq!(photo.size(), vec2(6000.0, 4000.0));
        }
    }

    #[test]
    fn pixels_lie_on_those_of_the_screen() {
        let head = pos2(20.3, 31.8);
        let photo = place(VIEW, vec2(601.0, 401.0), Some((head, vec2(0.4, 0.4))));
        assert_eq!(photo.min, photo.min.round());
    }

    #[test]
    fn a_crop_has_the_pixels_of_its_place() {
        let pixels = RgbImage::from_fn(5, 4, |x, y| Rgb([x as u8, y as u8, 7]));
        let image = crop(&pixels, [1, 2, 3, 2]);
        assert_eq!(image.size, [3, 2]);
        assert_eq!(image.pixels[0], Color32::from_rgb(1, 2, 7));
        assert_eq!(image.pixels[5], Color32::from_rgb(3, 3, 7));
    }
}
