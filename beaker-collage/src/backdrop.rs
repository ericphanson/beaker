//! Pictures behind the birds, such as a sky or a sea.
//!
//! [`Scenery`] is a small selection of paintings and photos in the public domain. The program that uses them decodes
//! them, as it does its own pictures: they are in WebP, for which this crate has no decoder.

use std::sync::LazyLock;

use fast_image_resize::images::{Image, ImageRef};
use fast_image_resize::{PixelType, ResizeOptions, Resizer};
use image::{imageops, DynamicImage, RgbImage, RgbaImage};
use serde::{Deserialize, Serialize};

use crate::geometry::Point;
use crate::pose::Habitat;

/// A selection of pictures with their names, each of which is a file in a folder of this crate.
macro_rules! pictures {
    ($(#[$about:meta])* $kind:ident in $folder:literal: $($picture:ident $name:literal),* $(,)?) => {
        $(#[$about])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
        #[serde(rename_all = "snake_case")]
        pub enum $kind {
            $($picture),*
        }

        impl $kind {
            pub const ALL: &[Self] = &[$(Self::$picture),*];

            pub fn name(self) -> &'static str {
                match self {
                    $(Self::$picture => $name),*
                }
            }

            /// The picture in WebP. A website has it as a file of its own.
            #[cfg(not(target_arch = "wasm32"))]
            pub fn file(self) -> &'static [u8] {
                match self {
                    $(Self::$picture => include_bytes!(concat!("../", $folder, "/", $name, ".webp"))),*
                }
            }
        }
    };
}
pub(crate) use pictures;

pictures![
    /// A picture that comes with beaker.
    Scenery in "backgrounds":
    Sky "sky",
    Clouds "clouds",
    Dusk "dusk",
    Sunset "sunset",
    Sea "sea",
    Night "night",
    River "river",
    Waves "waves",
    Grasses "grasses",
    Woods "woods",
    Dunes "dunes",
    Mountains "mountains",
];

/// All pictures in one small file in WebP: squares in rows of [`PREVIEWS_ACROSS`], in the order of [`Scenery::ALL`].
#[cfg(not(target_arch = "wasm32"))]
pub const PREVIEWS: &[u8] = include_bytes!("../backgrounds/previews.webp");
pub const PREVIEWS_ACROSS: usize = 4;

/// Where a picture comes from, and what a program can know before it has the picture. `scripts/backgrounds.py` makes the
/// pictures from this list.
#[derive(Debug, Clone, Deserialize)]
pub struct Origin {
    pub name: Scenery,
    pub title: String,
    pub author: String,
    pub year: String,
    pub license: String,
    /// The page of the museum or the photo.
    pub source: String,
    /// The point that stays visible in every format, as fractions of the width and the height.
    pub focus: [f32; 2],
    /// The mean color.
    pub color: [u8; 3],
    /// What it shows, for birds of these habitats and for [`decor`](crate::decor). A sky has none.
    pub habitats: Vec<Habitat>,
    /// Where the sky ends, as a fraction of the height: 0 if the picture has no sky, and `None` if the sky has no clear end.
    pub horizon: Option<f32>,
}

impl Scenery {
    pub fn origin(self) -> &'static Origin {
        static ORIGINS: LazyLock<Vec<Origin>> = LazyLock::new(|| {
            let text = include_str!("../backgrounds/backgrounds.json");
            serde_json::from_str(text).expect("the file is part of beaker")
        });
        &ORIGINS[self as usize]
    }

    /// The decoded picture as a background.
    pub fn backdrop(self, picture: RgbImage) -> Backdrop {
        let [x, y] = self.origin().focus;
        Backdrop {
            horizon: self.origin().horizon,
            ..Backdrop::new(picture, Point::new(x, y))
        }
    }
}

/// A picture that fills the canvas behind the birds.
#[derive(Debug, Clone)]
pub struct Backdrop {
    pixels: RgbaImage,
    focus: Point,
    horizon: Option<f32>,
}

impl Backdrop {
    /// `focus` is the point that stays visible if the canvas has another shape, in fractions of the width and the height.
    pub fn new(picture: RgbImage, focus: Point) -> Self {
        Self {
            pixels: DynamicImage::from(picture).into_rgba8(),
            focus,
            horizon: None,
        }
    }

    /// The mean color. Wires and names have a color that can be read on it.
    pub fn color(&self) -> [u8; 3] {
        let mut sums = [0u64; 3];
        for pixel in self.pixels.pixels() {
            let parts = sums.iter_mut().zip(pixel.0);
            parts.for_each(|(sum, value)| *sum += u64::from(value));
        }
        let count = self.pixels.pixels().len().max(1) as u64;
        sums.map(|sum| ((sum + count / 2) / count) as u8)
    }

    /// A canvas of this size, filled with the picture. See [`Arrangement::picture_on`](crate::Arrangement::picture_on).
    pub fn canvas(&self, size: [u32; 2]) -> RgbaImage {
        let [left, top, across, down] = self.visible(size);
        let how = ResizeOptions::new().crop(left, top, across, down);
        self.resized(size, &how)
    }

    /// The part of the picture that a canvas of this size shows: its corner, its width and its height.
    fn visible(&self, size: [u32; 2]) -> [f64; 4] {
        let all = [self.pixels.width(), self.pixels.height()].map(f64::from);
        let scale = self.scale(size);
        let part = size.map(|side| f64::from(side) / scale);
        let corner = |k: usize, focus: f32| {
            let room = (all[k] - part[k]).max(0.0);
            (f64::from(focus) * all[k] - part[k] / 2.0).clamp(0.0, room)
        };
        let (left, top) = (corner(0, self.focus.x), corner(1, self.focus.y));
        let [across, down] = [0, 1].map(|k| part[k].min(all[k]));
        [left, top, across, down]
    }

    /// Where the [sky ends](Origin::horizon) on a canvas of this size, in pixels from the top. `None` if it is unknown.
    pub fn horizon(&self, size: [u32; 2]) -> Option<f32> {
        let [_, top, _, down] = self.visible(size);
        let at = f64::from(self.horizon?) * f64::from(self.pixels.height());
        Some(((at - top) / down).clamp(0.0, 1.0) as f32 * size[1] as f32)
    }

    /// The same with only as many pixels as canvases up to this size need.
    pub fn reduced(self, size: [u32; 2]) -> Self {
        let scale = self.scale(size);
        if scale >= 1.0 {
            return self;
        }
        let size = [self.pixels.width(), self.pixels.height()];
        let size = size.map(|side| (f64::from(side) * scale).ceil() as u32);
        Self {
            pixels: self.resized(size, &ResizeOptions::new()),
            ..self
        }
    }

    /// Puts the picture below a pattern with a transparent background.
    pub fn under(&self, pattern: &RgbaImage) -> RgbaImage {
        let mut canvas = self.canvas(pattern.dimensions().into());
        imageops::overlay(&mut canvas, pattern, 0, 0);
        canvas
    }

    /// By how much the picture has to be enlarged to fill this size.
    fn scale(&self, [width, height]: [u32; 2]) -> f64 {
        let across = f64::from(width) / f64::from(self.pixels.width());
        across.max(f64::from(height) / f64::from(self.pixels.height()))
    }

    fn resized(&self, [width, height]: [u32; 2], how: &ResizeOptions) -> RgbaImage {
        let (across, down) = self.pixels.dimensions();
        let from = ImageRef::new(across, down, &self.pixels, PixelType::U8x4);
        let from = from.expect("an image has four bytes per pixel");
        let mut to = Image::new(width, height, PixelType::U8x4);
        let how = how.use_alpha(false);
        Resizer::new()
            .resize(&from, &mut to, &how)
            .expect("both pictures have the same type of pixels");
        RgbaImage::from_raw(width, height, to.into_vec()).expect("four bytes per pixel")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::codecs::webp::WebPDecoder;
    use image::{ImageDecoder, Rgb, Rgba};
    use std::io::Cursor;

    #[test]
    fn every_picture_has_an_origin() {
        for scenery in Scenery::ALL {
            let origin = scenery.origin();
            assert_eq!(origin.name, *scenery);
            assert_eq!(origin.license, "CC0 1.0");
            assert!(origin.source.starts_with("https://"));
            for text in [&origin.title, &origin.author, &origin.year] {
                assert!(!text.is_empty(), "{scenery:?}");
            }
        }
    }

    #[test]
    fn every_picture_is_small_and_has_the_color_of_the_list() {
        let mut all = PREVIEWS.len();
        assert!(all < 60_000, "{all}");
        for scenery in Scenery::ALL {
            let file = scenery.file();
            all += file.len();
            assert!(file.len() < 400_000, "{scenery:?}: {}", file.len());
            let decoder = WebPDecoder::new(Cursor::new(file)).unwrap();
            let (width, height) = decoder.dimensions();
            assert!(width.max(height) >= 1500, "{scenery:?}: {width} x {height}");
            let picture = DynamicImage::from_decoder(decoder).unwrap().into_rgb8();
            let color = scenery.backdrop(picture).color();
            for (is, should) in color.into_iter().zip(scenery.origin().color) {
                assert!(is.abs_diff(should) <= 2, "{scenery:?}: {color:?}");
            }
        }
        assert!(all < 4_000_000, "{all}");
    }

    /// Red on the left, green in the middle, and blue on the right.
    fn stripes() -> RgbImage {
        RgbImage::from_fn(300, 100, |x, _| {
            let mut color = [0; 3];
            color[x as usize / 100] = 255;
            Rgb(color)
        })
    }

    #[test]
    fn a_picture_fills_every_format_around_its_focus() {
        for (focus, seen) in [(0.0, 0), (0.5, 1), (1.0, 2)] {
            let backdrop = Backdrop::new(stripes(), Point::new(focus, 0.5));
            for size in [[60, 60], [50, 170], [400, 400]] {
                for backdrop in [backdrop.clone(), backdrop.clone().reduced(size)] {
                    let canvas = backdrop.canvas(size);
                    assert_eq!(canvas.dimensions(), size.into());
                    let middle = canvas.get_pixel(size[0] / 2, size[1] / 2).0;
                    assert!(middle[seen] > 250 && middle[3] == 255, "{middle:?}");
                }
            }
            let wide = backdrop.canvas([600, 50]);
            let ends = [wide.get_pixel(5, 25).0[0], wide.get_pixel(595, 25).0[2]];
            assert_eq!(ends, [255; 2]);
        }
    }

    #[test]
    fn the_sky_ends_at_the_same_place_in_every_format() {
        // Its upper half is white.
        let picture = RgbImage::from_fn(300, 200, |_, y| Rgb([if y < 100 { 255 } else { 0 }; 3]));
        for focus in [0.3, 0.5, 0.6] {
            let backdrop = Backdrop::new(picture.clone(), Point::new(0.5, focus));
            assert_eq!(backdrop.horizon([60, 40]), None);
            let horizon = Some(0.5);
            let backdrop = Backdrop {
                horizon,
                ..backdrop
            };
            for size in [[300, 200], [600, 200], [100, 300]] {
                let end = backdrop.horizon(size).unwrap() as u32;
                let canvas = backdrop.canvas(size);
                let [above, below] = [end - 5, end + 5].map(|y| canvas.get_pixel(9, y).0[0]);
                assert!(above > 250 && below < 5, "{focus} {size:?}: {end}");
            }
        }
    }

    #[test]
    fn a_pattern_lies_on_the_picture() {
        let mut pattern = RgbaImage::new(30, 30);
        pattern.put_pixel(3, 3, Rgba([9, 9, 9, 255]));
        let picture = Backdrop::new(stripes(), Point::new(0.5, 0.5)).under(&pattern);
        let colors = [(3, 3), (9, 9)].map(|(x, y)| picture.get_pixel(x, y).0);
        assert_eq!(colors, [[9, 9, 9, 255], [0, 255, 0, 255]]);
    }
}
