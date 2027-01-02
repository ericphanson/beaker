//! Pictures behind the birds, such as a sky or a sea.
//!
//! [`Scenery`] is a small selection of paintings and photos in the public domain. The program that uses them decodes
//! them, as it does its own pictures: they are in WebP, for which this crate has no decoder.

use fast_image_resize::images::{Image, ImageRef};
use fast_image_resize::{PixelType, ResizeOptions, Resizer};
use image::{imageops, DynamicImage, RgbImage, Rgba, RgbaImage};
use serde::{Deserialize, Serialize};

use crate::bird::Bird;
use crate::credit::{Credit, Kind, Role};
use crate::geometry::{Dice, Point, Rect};
use crate::pose::{Habitat, Pose};

/// A selection of pictures with their names, each of which is a file in a folder of this crate. `build.rs` calls it with what is in
/// the JSON file in this folder.
macro_rules! pictures {
    ($(#[$about:meta])* $kind:ident in $folder:literal as $role:ident: $($picture:ident $name:literal $origin:expr),*) => {
        $(#[$about])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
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

            pub fn origin(self) -> &'static Origin {
                // A place on a plant can be 0.5235, which isn't meant as a sixth of pi
                #[allow(clippy::approx_constant)]
                static ORIGINS: &[Origin] = &[$($origin),*];
                &ORIGINS[self as usize]
            }

            pub fn credit(self) -> Credit {
                let origin = self.origin();
                // Of some old pictures, nobody knows who made them.
                let author = Some(origin.author).filter(|author| *author != "Unknown");
                Credit {
                    kind: Some(origin.kind),
                    short: origin.short.map(Into::into),
                    title: Some(origin.title.into()),
                    author: author.map(Into::into),
                    year: origin.year.map(Into::into),
                    technique: origin.technique.map(Into::into),
                    museum: origin.museum.map(Into::into),
                    license: Some(origin.license.into()),
                    source: origin.source.map(Into::into),
                    ..Credit::of(Role::$role, self.name())
                }
            }

            /// The picture in WebP. A website has it as a file of its own.
            #[cfg(not(target_arch = "wasm32"))]
            pub fn file(self) -> &'static [u8] {
                match self {
                    $(Self::$picture => include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/", $folder, "/", $name, ".webp"))),*
                }
            }

            /// The same with a few hundred pixels, for a list of all of them. `scripts/small.py` makes these files.
            #[cfg(not(target_arch = "wasm32"))]
            pub fn small(self) -> &'static [u8] {
                match self {
                    $(Self::$picture => include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/", $folder, "/small/", $name, ".webp"))),*
                }
            }

            /// A small picture of the whole plate or painting, in WebP.
            #[cfg(not(target_arch = "wasm32"))]
            pub fn plate(self) -> &'static [u8] {
                match self {
                    $(Self::$picture => include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/", $folder, "/plates/", $name, ".webp"))),*
                }
            }
        }
    };
}
pub(crate) use pictures;

include!(concat!(env!("OUT_DIR"), "/backgrounds.rs"));

/// All pictures in one small file in WebP: squares in rows of [`PREVIEWS_ACROSS`], in the order of [`Scenery::ALL`].
#[cfg(not(target_arch = "wasm32"))]
pub const PREVIEWS: &[u8] = include_bytes!("../backgrounds/previews.webp");
pub const PREVIEWS_ACROSS: usize = 4;

/// What a picture shows, for a list of all of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Group {
    Sky,
    Water,
    Woods,
    Fields,
    Mountains,
    Town,
}

impl Group {
    pub const ALL: [Self; 6] = [
        Self::Sky,
        Self::Water,
        Self::Woods,
        Self::Fields,
        Self::Mountains,
        Self::Town,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Sky => "sky",
            Self::Water => "water",
            Self::Woods => "woods",
            Self::Fields => "fields",
            Self::Mountains => "mountains",
            Self::Town => "town",
        }
    }
}

/// Where a picture comes from, and what a program can know before it has the picture. `scripts/backgrounds.py` makes the
/// pictures from this list.
#[derive(Debug)]
pub struct Origin {
    pub title: &'static str,
    pub author: &'static str,
    /// `None` if beaker doesn't tell it.
    pub year: Option<&'static str>,
    pub license: &'static str,
    /// The page of the museum or the photo. `None` for a photo that was taken for beaker.
    pub source: Option<&'static str>,
    /// `None` if it is not from a museum.
    pub museum: Option<&'static str>,
    /// How it was made, if the museum says more than the [kind](Self::kind).
    pub technique: Option<&'static str>,
    pub kind: Kind,
    /// What one sees in it, if the title doesn't say that.
    pub short: Option<&'static str>,
    pub group: Group,
    /// The point that stays visible in every format, as fractions of the width and the height.
    pub focus: [f32; 2],
    /// The width and the height in pixels.
    pub size: [u32; 2],
    /// The mean color.
    pub color: [u8; 3],
    /// What it shows, for birds of these habitats and for [`decor`](crate::decor). A sky has none.
    pub habitats: &'static [Habitat],
    /// Other habitats with birds that look right in front of it.
    pub suits: &'static [Habitat],
    /// Where the sky ends, as a fraction of the height: 0 if the picture has no sky, and 1 if there is nothing else. In the JSON, it
    /// is a part of the [`stage`](Self::stage) if there is one.
    pub sky: f32,
    /// Where birds can move in it, in the JSON of `--stage`, which `beaker_animation::Stage` reads. `None` if it is only for collages.
    pub stage: Option<&'static str>,
    /// What moves in it if there is wind, as a small map in WebP, which `scripts/wind.py` explains. The website's program has these
    /// maps, too, because they are so small.
    pub wind: &'static [u8],
}

/// How well each picture suits these birds, from 0 to 1.5.
pub fn suiting(birds: &[&Bird]) -> Vec<(Scenery, f32)> {
    let mean = |fits: &dyn Fn(&Bird) -> f32| {
        let all = birds.iter().map(|bird| fits(bird));
        all.sum::<f32>() / birds.len().max(1) as f32
    };
    let flying = mean(&|bird| f32::from(bird.about.pose == Some(Pose::Flying)));
    let score = |scenery: &Scenery| {
        let (origin, is_sky) = (scenery.origin(), *scenery == Scenery::Sky);
        let fits = |habitat: &Habitat| {
            let mut all = origin.habitats.iter().chain(origin.suits);
            match all.any(|one| one == habitat) {
                true => 1.0,
                // The sky suits all birds, but where they live suits them better.
                false if is_sky => 0.5,
                false => 0.0,
            }
        };
        // A bird from an unknown habitat can be from any.
        let usual = Habitat::ALL.iter().map(fits).sum::<f32>() / Habitat::ALL.len() as f32;
        let fits = mean(&|bird| Habitat::of(&bird.about).as_ref().map_or(usual, fits));
        // Birds in flight need a high sky, and nobody sees one in the mist or behind the grasses, which fill the whole picture.
        let sky = if is_sky || origin.sky < 1.0 {
            origin.sky
        } else {
            0.0
        };
        let score = fits + 0.5 * flying * sky;
        // Most birds are seen by day.
        let light = if *scenery == Scenery::Night { 0.5 } else { 1.0 };
        light * score
    };
    Scenery::ALL.iter().map(|one| (*one, score(one))).collect()
}

/// A painting, a print or the sky that suits these birds best. If several do, the seed decides.
pub fn best(birds: &[&Bird], seed: u64) -> Scenery {
    let mut dice = Dice::new(seed.wrapping_mul(31) + birds.len() as u64);
    let all = suiting(birds).into_iter();
    let all = all.filter(|(scenery, _)| !scenery.is_ours());
    let all = all.map(|(scenery, score)| (scenery, score * dice.between(0.8, 1.0)));
    let best = all.max_by(|a, b| a.1.total_cmp(&b.1));
    best.expect("there are pictures").0
}

/// Paintings that leave room for the plants of [`Layout::Branch`](crate::Layout::Branch).
const CALM: [Scenery; 8] = [
    Scenery::Sky,
    Scenery::Clouds,
    Scenery::Dusk,
    Scenery::Sunset,
    Scenery::Sea,
    Scenery::River,
    Scenery::Woods,
    Scenery::Mountains,
];

/// A painting behind birds on a bough. Each can be there, but more often one that suits the birds.
pub fn behind_boughs(birds: &[&Bird], seed: u64) -> Scenery {
    let mut dice = Dice::new(seed.wrapping_mul(37));
    let all = suiting(birds).into_iter();
    let all = all.filter(|(scenery, _)| CALM.contains(scenery));
    let all = all.map(|(scenery, score)| {
        let chance = 1.0 + 0.5 * score;
        (scenery, libm::powf(dice.roll().max(1e-6), 1.0 / chance))
    });
    let first = all.max_by(|a, b| a.1.total_cmp(&b.1));
    first.expect("there are pictures").0
}

impl Scenery {
    /// Whether the photo was taken for beaker. These are for scenes, where birds are as large as they would be there. Otherwise, they
    /// don't look at home in front of them, so a collage only has one if somebody chooses it.
    pub fn is_ours(self) -> bool {
        self.origin().source.is_none()
    }

    /// The decoded picture as a background.
    pub fn backdrop(self, picture: RgbImage) -> Backdrop {
        let [x, y] = self.origin().focus;
        Backdrop::new(picture, Point::new(x, y))
    }

    /// Where the [sky ends](Origin::sky) on a canvas of this size, in pixels from the top.
    pub fn end_of_sky(self, size: [u32; 2]) -> f32 {
        let origin = self.origin();
        let [x, y] = origin.focus;
        let [_, top, _, down] = visible(origin.size, Point::new(x, y), size);
        let at = f64::from(origin.sky) * f64::from(origin.size[1]);
        ((at - top) / down).clamp(0.0, 1.0) as f32 * size[1] as f32
    }
}

/// A picture that fills the canvas behind the birds.
#[derive(Debug, Clone)]
pub struct Backdrop(Shows);

#[derive(Debug, Clone)]
enum Shows {
    Picture { pixels: RgbaImage, focus: Point },
    Fade([[u8; 3]; 2]),
}

/// A canvas whose rows go from one color to another one, or a part of it: from and to where, in fractions of its height. Each value
/// between two steps is a pattern of both, so that nobody sees the steps.
fn fade([top, bottom]: [[u8; 3]; 2], [from, to]: [f32; 2], [width, height]: [u32; 2]) -> RgbaImage {
    const PATTERN: [[u8; 4]; 4] = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]];
    RgbaImage::from_fn(width, height, |x, y| {
        let at = from + (to - from) * (y as f32 + 0.5) / height as f32;
        let up = (f32::from(PATTERN[y as usize % 4][x as usize % 4]) + 0.5) / 16.0;
        let color = |k: usize| {
            let [top, bottom] = [top, bottom].map(|color| f32::from(color[k]));
            (top + (bottom - top) * at + up) as u8
        };
        Rgba([color(0), color(1), color(2), 255])
    })
}

/// The part of a picture that fills a canvas of this size: its corner, its width and its height.
fn visible(picture: [u32; 2], focus: Point, size: [u32; 2]) -> [f64; 4] {
    let all = picture.map(f64::from);
    let scale = scale(picture, size);
    let part = size.map(|side| f64::from(side) / scale);
    let corner = |k: usize, focus: f32| {
        let room = (all[k] - part[k]).max(0.0);
        (f64::from(focus) * all[k] - part[k] / 2.0).clamp(0.0, room)
    };
    let [across, down] = [0, 1].map(|k| part[k].min(all[k]));
    [corner(0, focus.x), corner(1, focus.y), across, down]
}

/// By how much a picture has to be enlarged to fill a canvas of this size.
fn scale(picture: [u32; 2], size: [u32; 2]) -> f64 {
    let [across, down] = [0, 1].map(|k| f64::from(size[k]) / f64::from(picture[k]));
    across.max(down)
}

impl Backdrop {
    /// The whole picture, if it is one.
    pub fn pixels(&self) -> Option<&RgbaImage> {
        match &self.0 {
            Shows::Picture { pixels, .. } => Some(pixels),
            Shows::Fade(_) => None,
        }
    }

    /// `focus` is the point that stays visible if the canvas has another shape, in fractions of the width and the height.
    pub fn new(picture: RgbImage, focus: Point) -> Self {
        Self(Shows::Picture {
            pixels: DynamicImage::from(picture).into_rgba8(),
            focus,
        })
    }

    /// One color at the top that slowly becomes another one at the bottom, as in the sky of a Japanese print.
    pub fn fade(top: [u8; 3], bottom: [u8; 3]) -> Self {
        Self(Shows::Fade([top, bottom]))
    }

    /// The mean color. Wires and names have a color that can be read on it.
    pub fn color(&self) -> [u8; 3] {
        let pixels = match &self.0 {
            Shows::Picture { pixels, .. } => pixels,
            Shows::Fade([top, bottom]) => {
                return [0, 1, 2].map(|k| top[k].midpoint(bottom[k]));
            }
        };
        let mut sums = [0u64; 3];
        for pixel in pixels.pixels() {
            let parts = sums.iter_mut().zip(pixel.0);
            parts.for_each(|(sum, value)| *sum += u64::from(value));
        }
        let count = pixels.pixels().len().max(1) as u64;
        sums.map(|sum| ((sum + count / 2) / count) as u8)
    }

    /// A canvas of this size, filled with the picture. See [`Arrangement::picture_on`](crate::Arrangement::picture_on).
    pub fn canvas(&self, size: [u32; 2]) -> RgbaImage {
        let (pixels, focus) = match &self.0 {
            Shows::Picture { pixels, focus } => (pixels, *focus),
            Shows::Fade(colors) => return fade(*colors, [0.0, 1.0], size),
        };
        let [left, top, across, down] = visible(pixels.dimensions().into(), focus, size);
        let how = ResizeOptions::new().crop(left, top, across, down);
        resized(pixels, size, &how)
    }

    /// The part that fills a canvas of this size, but not enlarged.
    pub(crate) fn seen(&self, size: [u32; 2]) -> RgbaImage {
        let scale = match &self.0 {
            Shows::Picture { pixels, .. } => scale(pixels.dimensions().into(), size).max(1.0),
            Shows::Fade(_) => 1.0,
        };
        self.canvas(size.map(|side| (f64::from(side) / scale).round().max(1.0) as u32))
    }

    /// A canvas of this size, filled with a part of the picture, in fractions of its width and height.
    pub fn part(&self, part: Rect, size: [u32; 2]) -> RgbaImage {
        let pixels = match &self.0 {
            Shows::Picture { pixels, .. } => pixels,
            Shows::Fade(colors) => return fade(*colors, [part.top, part.bottom], size),
        };
        let [wide, high] = [pixels.width(), pixels.height()].map(f64::from);
        let side = |at: f32, whole: f64| (f64::from(at) * whole).clamp(0.0, whole);
        let (left, top) = (side(part.left, wide), side(part.top, high));
        let (right, bottom) = (side(part.right, wide), side(part.bottom, high));
        let how = ResizeOptions::new().crop(left, top, right - left, bottom - top);
        resized(pixels, size, &how)
    }

    /// The same with only as many pixels as canvases up to this size need.
    pub fn reduced(self, size: [u32; 2]) -> Self {
        let Shows::Picture { pixels, focus } = &self.0 else {
            return self;
        };
        let all = <[u32; 2]>::from(pixels.dimensions());
        let scale = scale(all, size);
        if scale >= 1.0 {
            return self;
        }
        let size = all.map(|side| (f64::from(side) * scale).ceil() as u32);
        Self(Shows::Picture {
            pixels: resized(pixels, size, &ResizeOptions::new()),
            focus: *focus,
        })
    }

    /// Puts the picture below a pattern with a transparent background.
    pub fn under(&self, pattern: &RgbaImage) -> RgbaImage {
        let mut canvas = self.canvas(pattern.dimensions().into());
        imageops::overlay(&mut canvas, pattern, 0, 0);
        canvas
    }
}

fn resized(pixels: &RgbaImage, [width, height]: [u32; 2], how: &ResizeOptions) -> RgbaImage {
    let (across, down) = pixels.dimensions();
    let from = ImageRef::new(across, down, pixels, PixelType::U8x4);
    let from = from.expect("an image has four bytes per pixel");
    let mut to = Image::new(width, height, PixelType::U8x4);
    let how = how.use_alpha(false);
    Resizer::new()
        .resize(&from, &mut to, &how)
        .expect("both pictures have the same type of pixels");
    RgbaImage::from_raw(width, height, to.into_vec()).expect("four bytes per pixel")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::credit::FREE;
    use crate::made_up;
    use image::codecs::webp::WebPDecoder;
    use image::{ImageDecoder, Rgb};
    use std::collections::BTreeSet;
    use std::io::Cursor;

    #[test]
    fn every_picture_has_an_origin() {
        for scenery in Scenery::ALL {
            let origin = scenery.origin();
            assert!(FREE.contains(&origin.license), "{scenery:?}");
            let has_page = |source: &str| source.starts_with("https://");
            assert!(origin.source.is_none_or(has_page), "{scenery:?}");
            for text in [origin.title, origin.author] {
                assert!(!text.is_empty(), "{scenery:?}");
            }
            let is_photo = origin.kind == Kind::Photo;
            let is_known = [origin.year, origin.source, origin.museum];
            let is_known = is_known.iter().all(Option::is_some);
            assert!(is_photo || is_known, "{scenery:?}");
        }
    }

    #[test]
    fn every_picture_is_small_and_has_the_color_of_the_list() {
        let mut all = PREVIEWS.len();
        assert!(all < 120_000, "{all}");
        for scenery in Scenery::ALL {
            let file = scenery.file();
            all += file.len();
            assert!(file.len() < 400_000, "{scenery:?}: {}", file.len());
            let decoder = WebPDecoder::new(Cursor::new(file)).unwrap();
            let (width, height) = decoder.dimensions();
            assert_eq!([width, height], scenery.origin().size, "{scenery:?}");
            assert!(width.max(height) >= 1500, "{scenery:?}: {width} x {height}");
            let picture = DynamicImage::from_decoder(decoder).unwrap().into_rgb8();
            let color = scenery.backdrop(picture).color();
            for (is, should) in color.into_iter().zip(scenery.origin().color) {
                assert!(is.abs_diff(should) <= 2, "{scenery:?}: {color:?}");
            }
        }
        // The command and the desktop program contain all of them, so that they work offline. Beyond 20 MB, it may be better to
        // download a picture when somebody chooses it, as the website does.
        assert!(all < 12_000_000, "{all}");
    }

    /// The page with all of them downloads these one after another.
    #[test]
    fn every_small_picture_is_the_same_with_fewer_pixels() {
        let pictures = Scenery::ALL
            .iter()
            .map(|one| (one.name(), one.file(), one.small(), 480));
        let decorations = crate::Decoration::ALL.iter();
        let decorations = decorations.map(|one| (one.name(), one.file(), one.small(), 300));
        for (name, file, small, side) in pictures.chain(decorations) {
            let size = |file| WebPDecoder::new(Cursor::new(file)).unwrap().dimensions();
            let ((width, height), (wide, high)) = (size(file), size(small));
            assert_eq!(wide.max(high), side, "{name}");
            let off = width as f32 / height as f32 * high as f32 - wide as f32;
            assert!(
                off.abs() <= 2.0,
                "{name}: {width} x {height} and {wide} x {high}"
            );
            assert!(small.len() <= 24_000, "{name}: {}", small.len());
        }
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
    fn one_color_becomes_another_one() {
        let (top, bottom) = ([40, 90, 160], [250, 240, 160]);
        let backdrop = Backdrop::fade(top, bottom);
        assert_eq!(backdrop.color(), [145, 165, 160]);
        for size in [[40, 300], [300, 40]] {
            let canvas = backdrop.clone().reduced([10, 10]).canvas(size);
            let mean = |y: u32| {
                let row =
                    (0..4 * size[0]).map(|k| canvas.get_pixel(k % size[0], y + k / size[0]).0);
                let sum = row.fold([0; 4], |sum: [u32; 4], color| {
                    [0, 1, 2, 3].map(|k| sum[k] + u32::from(color[k]))
                });
                sum.map(|sum| sum as f32 / (4 * size[0]) as f32)
            };
            let last = size[1] - 4;
            for y in (0..=last).step_by(4) {
                let part = (y as f32 + 2.0) / size[1] as f32;
                let color = mean(y);
                for k in 0..3 {
                    let [from, to] = [top, bottom].map(|color| f32::from(color[k]));
                    let wanted = from + (to - from) * part;
                    assert!((color[k] - wanted).abs() < 0.2, "{color:?} at {part}");
                }
                assert_eq!(color[3], 255.0);
            }
        }
        // The lower half of it
        let part = Rect {
            left: 0.0,
            top: 0.5,
            right: 1.0,
            bottom: 1.0,
        };
        let half = backdrop.part(part, [8, 100]);
        assert!(half.get_pixel(0, 0).0[0].abs_diff(145) < 3);
    }

    #[test]
    fn the_sky_ends_at_the_same_place_in_every_format() {
        assert_eq!(Scenery::Sky.end_of_sky([600, 400]), 400.0);
        // The sky is lighter than the sea.
        let night = Scenery::Night;
        let decoder = WebPDecoder::new(Cursor::new(night.file())).unwrap();
        let picture = DynamicImage::from_decoder(decoder).unwrap().into_rgb8();
        for size in [[600, 400], [600, 200], [300, 600]] {
            let canvas = night.backdrop(picture.clone()).canvas(size);
            let end = night.end_of_sky(size);
            let light = |y: f32| {
                let row = canvas.rows().nth(y as usize).unwrap();
                row.map(|pixel| u32::from(pixel.0[1])).sum::<u32>() / size[0]
            };
            let near = 0.05 * size[1] as f32;
            let (above, below) = (light(end - near), light(end + near));
            assert!(above > below + 20, "{size:?}: {above} {below}");
        }
    }

    #[test]
    fn a_picture_suits_the_habitats_of_the_birds() {
        let from = |habitats: &[Option<Habitat>], pose: Pose| {
            let mut birds = made_up::birds(habitats.len());
            for (bird, habitat) in birds.iter_mut().zip(habitats) {
                (bird.about.habitat, bird.about.pose) = (*habitat, Some(pose));
            }
            birds
        };
        use Scenery::*;
        for (habitat, pictures) in [
            (Habitat::Forest, &[Woods, Beeches, Ferns, Brook, Jungle][..]),
            (
                Habitat::Wetland,
                &[River, Grasses, Brook, Jungle, Lake, Ice, Mist, Bois],
            ),
            (
                Habitat::RockOrSnow,
                &[Mountains, Brook, Boulders, Granite, Snow, Ice],
            ),
            (
                Habitat::OpenLand,
                &[Clouds, Grasses, Dunes, Granite, Snow, Desert],
            ),
            (
                Habitat::OpenWater,
                &[
                    River, Dusk, Sunset, Sea, Waves, Boulders, Lake, Ice, Mist, Harbor, Bois,
                ],
            ),
            (
                Habitat::Shore,
                &[Dusk, Sunset, Sea, Waves, Dunes, Boulders, Harbor],
            ),
            (
                Habitat::TownOrGarden,
                &[
                    Clouds, Grasses, Woods, Beeches, Ferns, Lake, Harbor, Quay, Sunrise, Bois,
                ],
            ),
        ] {
            let birds = from(&[Some(habitat); 3], Pose::OnGround);
            let birds = Vec::from_iter(&birds);
            assert_eq!(best(&birds, 7), best(&birds, 7));
            // Each of them has its turn.
            let found = BTreeSet::from_iter((0..200).map(|seed| best(&birds, seed)));
            assert_eq!(found, pictures.iter().copied().collect(), "{habitat}");
        }
        // The sky suits all birds.
        for birds in [
            from(&Habitat::ALL.map(Some), Pose::OnGround),
            from(&[None; 3], Pose::Flying),
            from(&[Some(Habitat::Forest), None, None], Pose::Flying),
            Vec::new(),
        ] {
            let all = suiting(&Vec::from_iter(&birds)).into_iter();
            let most = all.max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)));
            assert_eq!(most.unwrap().0, Sky);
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
