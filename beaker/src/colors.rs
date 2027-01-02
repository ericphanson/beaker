//! The colors of photos. A [`Photo`] has the pixels of its file, whose numbers mean other colors than usual if a phone or
//! a camera wrote a profile for more colors into it, such as Display P3. Files made from a photo get its profile, too.
//! Where there can be none, as on the screen or in a collage of several photos, the pixels change to sRGB.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, PoisonError};

use image::{ImageBuffer, Pixel};
use moxcms::{CmsError, ColorProfile, Layout, Transform8BitExecutor, TransformOptions};

use crate::photo::Photo;

/// From the colors of a profile to sRGB, for pixels without and with opacity.
type Change = [Arc<Transform8BitExecutor>; 2];
/// A profile, and what its colors need. `None` if it is sRGB.
type Known = (Vec<u8>, Result<Option<Change>, String>);

/// The profiles of the last photos. Those of one camera have the same one.
static KNOWN: Mutex<VecDeque<Known>> = Mutex::new(VecDeque::new());
const MOST_KNOWN: usize = 4;

/// Changes pixels that were made from this photo to sRGB. It costs nothing if they are already, as in most photos.
pub fn to_srgb<P: Pixel<Subpixel = u8>>(photo: &Photo, pixels: &mut ImageBuffer<P, Vec<u8>>) {
    /// So many pixels are changed at a time.
    const PIECE: usize = 4096;
    let Some(profile) = &photo.icc_profile else {
        return;
    };
    let channels = usize::from(P::CHANNEL_COUNT);
    let mut change = || -> Result<(), String> {
        let Some(change) = change_from(profile)? else {
            return Ok(());
        };
        let change = &change[usize::from(channels == 4)];
        let mut before = Vec::new();
        for piece in pixels.chunks_mut(channels * PIECE) {
            before.clear();
            before.extend_from_slice(piece);
            change.transform(&before, piece).map_err(text)?;
        }
        Ok(())
    };
    if let Err(error) = change() {
        let photo = photo.path.display();
        log::warn!("{photo}: colors may be off, because its color profile is broken: {error}");
    }
}

fn text(error: CmsError) -> String {
    error.to_string()
}

/// `None` if the profile is sRGB.
fn change_from(profile: &[u8]) -> Result<Option<Change>, String> {
    let mut known = KNOWN.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((_, change)) = known.iter().find(|(other, _)| other == profile) {
        return change.clone();
    }
    let change = new_change(profile).map_err(text);
    known.push_front((profile.to_vec(), change.clone()));
    known.truncate(MOST_KNOWN);
    change
}

fn new_change(profile: &[u8]) -> Result<Option<Change>, CmsError> {
    let (profile, srgb) = (
        ColorProfile::new_from_slice(profile)?,
        ColorProfile::new_srgb(),
    );
    let change = |channels| {
        profile.create_transform_8bit(channels, &srgb, channels, TransformOptions::default())
    };
    let change = [change(Layout::Rgb)?, change(Layout::Rgba)?];
    // There are many profiles for sRGB, which differ in their names and by rounding.
    let steps = || (0..=255).step_by(51);
    let colors = steps().flat_map(|r| steps().flat_map(move |g| steps().map(move |b| [r, g, b])));
    let colors = Vec::from_iter(colors.chain((0..=255).map(|gray| [gray; 3])));
    let mut changed = colors.clone();
    change[0].transform(colors.as_flattened(), changed.as_flattened_mut())?;
    let mut pairs = colors.as_flattened().iter().zip(changed.as_flattened());
    let is_srgb = pairs.all(|(before, after)| before.abs_diff(*after) <= 1);
    Ok((!is_srgb).then_some(change))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage, Rgba, RgbaImage};

    fn photo(profile: Option<Vec<u8>>) -> Photo {
        Photo {
            icc_profile: profile,
            ..Photo::from(RgbImage::new(1, 1))
        }
    }

    #[test]
    fn colors_of_a_phone_become_stronger() {
        let phone = photo(Some(ColorProfile::new_display_p3().encode().unwrap()));
        // color(display-p3 0.8 0.4 0.2) of CSS, computed with the matrices of the two color spaces, and gray
        let mut pixels = RgbImage::from_pixel(5000, 1, Rgb([204, 102, 51]));
        pixels.put_pixel(0, 0, Rgb([128; 3]));
        to_srgb(&phone, &mut pixels);
        let near = |found: [u8; 3], right: [u8; 3]| {
            found.iter().zip(right).all(|(a, b)| a.abs_diff(b) <= 1)
        };
        assert!(near(pixels.get_pixel(0, 0).0, [128; 3]));
        let last = pixels.get_pixel(4999, 0).0;
        assert!(near(last, [219, 94, 31]), "{last:?}");
        let mut cutout = RgbaImage::from_pixel(1, 1, Rgba([204, 102, 51, 77]));
        to_srgb(&phone, &mut cutout);
        assert_eq!(cutout.get_pixel(0, 0).0, [last[0], last[1], last[2], 77]);
    }

    #[test]
    fn ordinary_colors_stay_as_they_are() {
        let srgb = ColorProfile::new_srgb().encode().unwrap();
        assert!(change_from(&srgb).unwrap().is_none());
        for profile in [None, Some(srgb), Some(b"broken".to_vec())] {
            let mut pixels = RgbImage::from_pixel(1, 1, Rgb([204, 102, 51]));
            to_srgb(&photo(profile), &mut pixels);
            assert_eq!(pixels.get_pixel(0, 0).0, [204, 102, 51]);
        }
    }
}
