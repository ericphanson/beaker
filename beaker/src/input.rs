//! The inputs of the models, made from photos and from the metadata of the model files.

use std::str::FromStr;

use anyhow::{ensure, Context, Result};
use fast_image_resize::images::{CroppedImage, Image, ImageRef};
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use image::RgbImage;
use ndarray::{Array4, Axis};
#[cfg(not(target_arch = "wasm32"))]
use rayon::{ThreadPool, ThreadPoolBuilder};

use crate::geometry::PixelRect;

/// Numbers in a model's metadata, with commas in between.
pub fn numbers<T: FromStr, const N: usize>(text: &str) -> Result<[T; N]> {
    let numbers: Option<Vec<T>> = text.split(',').map(|n| n.trim().parse().ok()).collect();
    numbers
        .and_then(|numbers| numbers.try_into().ok())
        .with_context(|| format!("\"{text}\" should be numbers, {N} of them"))
}

/// An image squashed to `height` × `width` as `[1, 3, height, width]`, with `(value / 255 - mean) / sd`
/// per channel. Shared by all models; bilinear with antialiasing, which is what they were trained on.
pub fn image_input(
    pixels: &RgbImage,
    region: Option<PixelRect>,
    (height, width): (usize, usize),
    mean: [f32; 3],
    sd: [f32; 3],
) -> Result<Array4<f32>> {
    let small = resized(pixels, region, height as u32, width as u32)?;
    Ok(planes(&small, (height, width), mean, sd))
}

/// The input of a network that sees all pixels as they are.
pub fn values(pixels: &RgbImage, mean: [f32; 3], sd: [f32; 3]) -> Array4<f32> {
    let size = (pixels.height() as usize, pixels.width() as usize);
    planes(pixels.as_raw(), size, mean, sd)
}

/// The photo with exactly this size, as `image_input` makes it.
pub fn shrunk(pixels: &RgbImage, width: u32, height: u32) -> Result<RgbImage> {
    let small = resized(pixels, None, height, width)?;
    Ok(RgbImage::from_raw(width, height, small).expect("it has this size"))
}

fn planes(
    small: &[u8],
    (height, width): (usize, usize),
    mean: [f32; 3],
    sd: [f32; 3],
) -> Array4<f32> {
    let mut input = Array4::zeros((1, 3, height, width));
    for (channel, mut plane) in input.axis_iter_mut(Axis(1)).enumerate() {
        let values: [f32; 256] =
            std::array::from_fn(|byte| (byte as f32 / 255.0 - mean[channel]) / sd[channel]);
        let bytes = small.iter().skip(channel).step_by(3);
        for (value, &byte) in plane.iter_mut().zip(bytes) {
            *value = values[usize::from(byte)];
        }
    }
    input
}

fn resized(
    pixels: &RgbImage,
    region: Option<PixelRect>,
    height: u32,
    width: u32,
) -> Result<Vec<u8>> {
    let region = region.unwrap_or(PixelRect {
        x: 0,
        y: 0,
        width: pixels.width(),
        height: pixels.height(),
    });
    // The resizer's own check overflows, and a region that is far too wide then crashes beaker
    let inside = |start: u32, length: u32, limit: u32| {
        length > 0 && start.checked_add(length).is_some_and(|end| end <= limit)
    };
    ensure!(
        inside(region.x, region.width, pixels.width())
            && inside(region.y, region.height, pixels.height()),
        "{region:?} is not in a photo of {}x{} pixels",
        pixels.width(),
        pixels.height()
    );
    let photo = ImageRef::new(
        pixels.width(),
        pixels.height(),
        pixels.as_raw(),
        PixelType::U8x3,
    )?;
    let crop = CroppedImage::new(&photo, region.x, region.y, region.width, region.height)?;
    let mut small = Image::new(width, height, PixelType::U8x3);
    let bilinear = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Bilinear));
    let mut resize = || Resizer::new().resize(&crop, &mut small, &bilinear);
    #[cfg(target_arch = "wasm32")]
    resize()?;
    #[cfg(not(target_arch = "wasm32"))]
    ALONE.with(|alone| match alone {
        Some(alone) if u64::from(region.width) * u64::from(region.height) < SMALL => {
            alone.install(resize)
        }
        _ => resize(),
    })?;
    Ok(small.into_vec())
}

/// Pixels of a photo that is resized on one thread. The resizer shares out even the smallest photo among all
/// threads, and those then look for more work for longer than the resizing takes. With many photos that is
/// about a third of beaker's processor time. A large photo is ready some milliseconds sooner that way:
/// evaluation/speed/RESULTS.md.
#[cfg(not(target_arch = "wasm32"))]
const SMALL: u64 = 8_000_000;

#[cfg(not(target_arch = "wasm32"))]
thread_local! {
    /// The resizer has no setting for the number of threads, but asks how many there are where it runs.
    static ALONE: Option<ThreadPool> = ThreadPoolBuilder::new().num_threads(1).build().ok();
}

#[cfg(test)]
mod tests {
    use image::Rgb;
    use ndarray::{array, s};

    use super::*;

    #[test]
    fn numbers_are_read_from_metadata() {
        let mean: [f32; 3] = numbers("0.485, 0.456,0.406").unwrap();
        assert_eq!(mean, [0.485, 0.456, 0.406]);
        assert!(numbers::<f32, 3>("0.5").is_err());
        assert!(numbers::<f32, 3>("a,b,c").is_err());
    }

    #[test]
    fn values_are_normalised_per_channel() {
        let pixels = RgbImage::from_raw(2, 1, vec![0, 51, 255, 255, 102, 0]).unwrap();
        let input = image_input(&pixels, None, (1, 2), [0.0, 0.2, 0.5], [1.0, 0.1, 0.5]).unwrap();
        let expected = array![[[[0.0, 1.0]], [[0.0, 2.0]], [[1.0, -1.0]]]];
        assert!((input - expected).iter().all(|d: &f32| d.abs() < 1e-6));
    }

    #[test]
    fn shrinking_looks_at_every_pixel() {
        // One bright column in eight. Without antialiasing, it would vanish or fill a pixel.
        let pixels = RgbImage::from_fn(64, 8, |x, _| Rgb([if x % 8 == 3 { 255 } else { 0 }; 3]));
        let input = image_input(&pixels, None, (1, 8), [0.0; 3], [1.0; 3]).unwrap();
        // The columns next to the edges have no neighbour to share the edge's weight with
        for &value in input.slice(s![0, .., 0, 1..7]) {
            assert!((value - 0.125).abs() < 0.01, "{value}");
        }
    }

    #[test]
    fn a_region_is_like_a_cropped_photo() {
        let pixels = RgbImage::from_fn(60, 40, |x, y| Rgb([x as u8 * 4, y as u8 * 6, 90]));
        let region = PixelRect {
            x: 10,
            y: 5,
            width: 30,
            height: 20,
        };
        let crop = image::imageops::crop_imm(&pixels, 10, 5, 30, 20).to_image();
        let input = |pixels, region| image_input(pixels, region, (7, 9), [0.0; 3], [1.0; 3]);
        let from_region = input(&pixels, Some(region)).unwrap();
        assert_eq!(from_region, input(&crop, None).unwrap());
        assert_eq!(from_region.shape(), [1, 3, 7, 9]);
    }

    #[test]
    fn impossible_regions_are_refused() {
        let pixels = RgbImage::new(10, 10);
        for (x, width) in [(5, 6), (5, 0), (10, 1), (1, u32::MAX)] {
            let region = PixelRect {
                x,
                y: 0,
                width,
                height: 10,
            };
            assert!(image_input(&pixels, Some(region), (2, 2), [0.0; 3], [1.0; 3]).is_err());
        }
    }

    #[test]
    fn a_shrunk_photo_gives_the_same_input() {
        let pixels = RgbImage::from_fn(61, 40, |x, y| {
            Rgb([x as u8 * 4, y as u8 * 6, (x * y) as u8])
        });
        let (mean, sd) = ([0.4, 0.2, 0.5], [0.2, 0.1, 0.5]);
        let input = image_input(&pixels, None, (7, 9), mean, sd).unwrap();
        let small = shrunk(&pixels, 9, 7).unwrap();
        assert_eq!(values(&small, mean, sd), input);
        assert_eq!(image_input(&small, None, (7, 9), mean, sd).unwrap(), input);
    }
}
