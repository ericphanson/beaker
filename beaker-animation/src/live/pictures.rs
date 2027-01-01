//! The pictures in a [live](super) scene. A JPEG has no transparency, but for a bird it is much smaller than a PNG. So each cutout is
//! a JPEG with its colors, and a PNG that only says where the bird is.

use anyhow::Result;
use beaker_collage::geometry::Rect;
use beaker_collage::image::{Rgb, RgbImage, RgbaImage};
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{ExtendedColorType, ImageEncoder};

use crate::scene::paint::Look;

const QUALITY: u8 = 86;

/// A file as a browser reads it.
#[derive(Debug, Clone)]
pub struct File {
    pub kind: &'static str,
    pub bytes: Vec<u8>,
}

/// What can be on a mesh.
#[derive(Debug, Clone)]
pub enum Picture {
    Color([u8; 3]),
    /// The part of a picture that covers the mesh, in fractions of the picture, and where the mesh is opaque.
    Colors {
        file: File,
        part: Rect,
        mask: Option<File>,
    },
    /// The colors of another one of the pictures, with a mask.
    Same {
        look: Look,
        mask: File,
    },
}

/// Everything that a picture shows.
pub const ALL: Rect = Rect {
    left: 0.0,
    top: 0.0,
    right: 1.0,
    bottom: 1.0,
};

impl File {
    /// What kind of file these bytes are. `None` if a browser can't show it.
    pub fn of(bytes: Vec<u8>) -> Option<Self> {
        let kind = match &bytes[..] {
            [0xff, 0xd8, ..] => "image/jpeg",
            [0x89, b'P', b'N', b'G', ..] => "image/png",
            [b'R', b'I', b'F', b'F', _, _, _, _, b'W', b'E', b'B', b'P', ..] => "image/webp",
            _ => return None,
        };
        Some(Self { kind, bytes })
    }

    pub fn jpeg(picture: &RgbImage) -> Result<Self> {
        let mut bytes = Vec::new();
        JpegEncoder::new_with_quality(&mut bytes, QUALITY).encode_image(picture)?;
        Ok(Self {
            kind: "image/jpeg",
            bytes,
        })
    }

    /// The opacity of a picture. Its colors are missing.
    pub fn mask(picture: &RgbaImage) -> Result<Self> {
        let mut bytes = Vec::new();
        let (width, height) = picture.dimensions();
        let pixels = Vec::from_iter(picture.pixels().flat_map(|pixel| [0, pixel.0[3]]));
        PngEncoder::new_with_quality(&mut bytes, CompressionType::Best, FilterType::Adaptive)
            .write_image(&pixels, width, height, ExtendedColorType::La8)?;
        Ok(Self {
            kind: "image/png",
            bytes,
        })
    }
}

impl Picture {
    pub fn cutout(picture: &RgbaImage) -> Result<Self> {
        Ok(Self::Colors {
            file: File::jpeg(&filled(picture))?,
            part: ALL,
            mask: Some(File::mask(picture)?),
        })
    }
}

/// The colors of a cutout, also where it is transparent: the colors near there. Otherwise, the edge of the bird would get some of
/// the color behind it, and a smooth picture makes a small file.
fn filled(picture: &RgbaImage) -> RgbImage {
    let (width, height) = picture.dimensions();
    let pixels = picture.pixels().map(|pixel| {
        let [r, g, b, alpha] = pixel.0.map(f32::from);
        // Hardly visible pixels often have wrong colors.
        let share = ((alpha - 64.0) / 191.0).clamp(0.0, 1.0);
        [r * share, g * share, b * share, share]
    });
    // Each level is half as wide and high as the one before it, and has the sums of four pixels.
    let mut levels = vec![([width as usize, height as usize], Vec::from_iter(pixels))];
    while let Some(([wide, high], last)) = levels.last() {
        if *wide == 1 && *high == 1 {
            break;
        }
        let size = [wide.div_ceil(2), high.div_ceil(2)];
        let mut next = vec![[0.0_f32; 4]; size[0] * size[1]];
        for (k, pixel) in last.iter().enumerate() {
            let sum = &mut next[k / wide / 2 * size[0] + k % wide / 2];
            for (sum, value) in sum.iter_mut().zip(pixel) {
                *sum += value;
            }
        }
        levels.push((size, next));
    }
    let (_, top) = levels.pop().unwrap_or_default();
    let mean = |[r, g, b, share]: [f32; 4]| [r, g, b].map(|sum| sum / share.max(1e-6));
    let mut above = Vec::from_iter(top.into_iter().map(mean));
    let mut wide = 1;
    for (size, pixels) in levels.into_iter().rev() {
        let near = |k: usize| above[k / size[0] / 2 * wide + k % size[0] / 2];
        let mixed = pixels.into_iter().enumerate().map(|(k, pixel)| {
            let (share, near, own) = (pixel[3].min(1.0), near(k), mean(pixel));
            std::array::from_fn(|k| own[k] * share + near[k] * (1.0 - share))
        });
        above = Vec::from_iter(mixed);
        wide = size[0];
    }
    RgbImage::from_fn(width, height, |x, y| {
        let pixel = above[(y * width + x) as usize];
        Rgb(pixel.map(|value: f32| value.round() as u8))
    })
}
