//! The page as a picture, and the shadows, which both formats have.

use image::imageops::{fast_blur, overlay};
use image::{GrayImage, Luma, RgbImage, Rgba, RgbaImage};

use super::letters::{Run, POINT};
use super::{fitted, flat, is_opaque, Item, Page, Source};
use crate::bird::resized;
use crate::geometry::{Point, Rect};
use crate::setting::fill;
use crate::text::Line;

/// Pixels per inch of a shadow, which is soft.
const COARSE: f32 = 100.0;
/// The space for a shadow around a picture, in millimeters.
const AROUND: f32 = 6.0;

/// How wide a shadow is, how dark, and how far below the picture.
struct Soft {
    width: f32,
    strength: f32,
    down: f32,
}

/// One that is narrow, and one that is wide. Birds have fainter ones than sheets of paper.
const OF_PAPER: [Soft; 2] = [
    Soft {
        width: 0.45,
        strength: 0.26,
        down: 0.35,
    },
    Soft {
        width: 1.6,
        strength: 0.2,
        down: 0.85,
    },
];
const OF_BIRD: [Soft; 2] = [
    Soft {
        width: 0.35,
        strength: 0.2,
        down: 0.35,
    },
    Soft {
        width: 1.1,
        strength: 0.17,
        down: 0.95,
    },
];

impl Page<'_> {
    pub(super) fn ink(&self, run: &Run) -> [u8; 3] {
        if run.is_soft {
            self.colors.soft
        } else {
            self.colors.ink
        }
    }

    /// A picture and the shadow below it, each with its area.
    pub(super) fn drawn(&self, source: Source, at: &Rect, density: f32) -> [(RgbaImage, Rect); 2] {
        let picture = fitted(self.piece.source(source), at, density);
        [self.shadow(&picture, at), (picture, *at)]
    }

    fn shadow(&self, picture: &RgbaImage, at: &Rect) -> (RgbaImage, Rect) {
        let small = fitted(picture, at, COARSE);
        let scale = small.width() as f32 / at.size().x;
        let edge = (AROUND * scale).ceil() as u32;
        let [width, height] = [small.width(), small.height()].map(|side| side + 2 * edge);
        let mut shape = GrayImage::new(width, height);
        for (x, y, pixel) in small.enumerate_pixels() {
            shape.put_pixel(x + edge, y + edge, Luma([pixel.0[3]]));
        }
        let kinds = if is_opaque(picture) {
            &OF_PAPER
        } else {
            &OF_BIRD
        };
        let blurred = kinds.each_ref().map(|soft| {
            let blurred = fast_blur(&shape, (soft.width * scale).max(0.3));
            (blurred, soft.strength, (soft.down * scale).round() as u32)
        });
        let [r, g, b] = self.colors.ink;
        let pixels = RgbaImage::from_fn(width, height, |x, y| {
            let dark = blurred.iter().map(|(blurred, strength, down)| {
                let pixel = y
                    .checked_sub(*down)
                    .map_or(0, |y| blurred.get_pixel(x, y).0[0]);
                strength * f32::from(pixel)
            });
            Rgba([r, g, b, dark.sum::<f32>().round() as u8])
        });
        (pixels, at.grown(edge as f32 / scale))
    }

    /// The page with this number, from 0, as a picture with so many pixels per inch.
    pub fn picture(&self, number: usize, density: f32) -> RgbImage {
        let scale = density / 25.4;
        let [width, height] = [self.size.x, self.size.y].map(|side| (side * scale).round() as u32);
        let [r, g, b] = self.colors.paper;
        let mut canvas = RgbaImage::from_pixel(width, height, Rgba([r, g, b, 255]));
        for item in &self.sides[number] {
            match item {
                Item::Picture(source, at) => {
                    for (picture, at) in self.drawn(*source, at, density) {
                        let size = at.size() * scale;
                        let [width, height] =
                            [size.x, size.y].map(|side| (side.round() as u32).max(1));
                        let picture = resized(&picture, width, height);
                        let [x, y] = [at.left, at.top].map(|at| (at * scale).round() as i64);
                        overlay(&mut canvas, &picture, x, y);
                    }
                }
                Item::Text(run) => {
                    let line = Line::with(run.face.font(), &run.text);
                    let moved = |p: Point| (run.at + p * (run.size * POINT)) * scale;
                    let edges = Vec::from_iter(line.edges.iter().map(|edge| edge.map(moved)));
                    fill(&mut canvas, &edges, self.ink(run), 1.0);
                }
            }
        }
        flat(&canvas)
    }
}
