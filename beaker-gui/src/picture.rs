//! One photo, large: all of it, or its pixels one to one with those of the screen.

use beaker::geometry::BBox;
use beaker::overlay::{BIRD, HEAD};
use egui::{
    pos2, vec2, Color32, Pos2, Rect, Role, Stroke, StrokeKind, TextureId, Vec2, WidgetInfo,
};
use image::Rgb;

use crate::collection::Photo;
use crate::tiles;
use crate::work::Full;

/// All of a texture.
pub const EVERYTHING: Rect = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));

/// How the photo is looked at.
#[derive(Default)]
pub struct Picture {
    /// At 100%, not as a whole.
    pub is_close: bool,
    /// With boxes around the birds and their heads.
    pub with_boxes: bool,
    /// How far the bird's head is from the middle, in pixels.
    pub moved: Vec2,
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
    /// Switches between the whole photo and 100%.
    pub fn switch(&mut self) {
        self.is_close = !self.is_close;
        self.moved = Vec2::ZERO;
    }

    /// Shows a photo in the rest of `ui`, as a whole or the area around `focus`. The tile stands in until the photo has
    /// been read. Returns the place of the whole photo on the screen.
    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        one: &Photo,
        focus: Option<(f32, f32)>,
        tile: Option<tiles::Picture>,
        full: Option<&Full>,
    ) -> Rect {
        let view = ui.available_rect_before_wrap();
        let response = ui.allocate_rect(view, egui::Sense::click_and_drag());
        if response.clicked() {
            self.switch();
        }
        let points = 1.0 / ui.ctx().pixels_per_point();
        if self.is_close {
            self.moved += response.drag_delta() / points;
        }

        let name = format!(
            "{}. Click to switch between the whole photo and 100%",
            one.file_name()
        );
        response.widget_info(|| WidgetInfo::labeled(Role::Image, true, &name));

        let [width, height] = full.map_or(one.size().unwrap_or([3, 2]), |full| full.size);
        let size = vec2(width as f32, height as f32);
        let focus = focus.map_or((size / 2.0).to_pos2(), Pos2::from);
        let close = self.is_close.then_some((focus, self.moved));
        let screen = Rect::from_min_max((view.min / points).round(), (view.max / points).round());
        let photo = place(screen, size, close);
        let painter = ui.painter().with_clip_rect(view);
        let paint = |texture: TextureId, uv: Rect, place: Rect| {
            painter.image(texture, place * points, uv, Color32::WHITE);
        };
        let part = photo.intersect(screen);
        match full {
            Some(full) if !self.is_close => paint(full.screen.id(), EVERYTHING, photo),
            Some(full) if part.is_positive() => {
                // Until the pixels are there
                paint(full.screen.id(), EVERYTHING, photo);
                let corner = photo.min.to_vec2();
                for (pixels, place) in full.close(ui.ctx(), part.translate(-corner)) {
                    paint(pixels.id(), EVERYTHING, place.translate(corner));
                }
            }
            Some(_) => {}
            None => {
                if let Some(tile) = tile {
                    paint(tile.texture, tile.uv, photo);
                }
            }
        }

        if self.with_boxes {
            let scale = photo.width() / size.x * points;
            let corner = photo.min * points;
            let draw = |bbox: BBox, width: f32, Rgb([r, g, b]): Rgb<u8>| {
                let at = |x, y| corner + vec2(x, y) * scale;
                let rect = Rect::from_min_max(at(bbox.x1, bbox.y1), at(bbox.x2, bbox.y2));
                let edge = Stroke::new(width + 2.0, Color32::from_black_alpha(90));
                painter.rect_stroke(rect, 0.0, edge, StrokeKind::Middle);
                painter.rect_stroke(
                    rect,
                    0.0,
                    Stroke::new(width, Color32::from_rgb(r, g, b)),
                    StrokeKind::Middle,
                );
            };
            for bird in one.birds() {
                draw(bird.body.bbox, 1.0, BIRD);
                bird.head.iter().for_each(|head| draw(head.bbox, 1.0, HEAD));
            }
            // The one whose sharpness counts for the photo.
            if let Some(bird) = one.best_bird().map(|k| &one.birds()[k]) {
                draw(bird.head.unwrap_or(bird.body).bbox, 2.0, HEAD);
            }
        }
        photo * points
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
}
