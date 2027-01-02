//! The lightness of each part of a background. The planner compares it with that of a bird, to choose places where the bird can be
//! seen.

use beaker_collage::geometry::Rect;
use beaker_collage::image::{imageops, RgbImage};
use serde::{Deserialize, Serialize};

use super::Stage;

/// The grid has so many rows and columns.
const SIDE: usize = 20;
/// Pictures are scaled to this width and height first, because the standard deviation depends on the resolution.
const PIXELS: usize = 640;
/// The values of our own backgrounds, in the order of [`Stage::sceneries`]. `just small` writes this file.
static KNOWN: &[u8] = include_bytes!("tones.bin");

/// The mean lightness in each cell of a grid and its standard deviation, both from 0 to 255. Empty if nobody has measured them.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Tones(Vec<[u8; 2]>);

/// The lightness of an sRGB color, from 0 to 255. We also tried the lightness of OKLab, and the results were the same.
pub(super) fn lightness([r, g, b]: [f32; 3]) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// The mean and the standard deviation of several parts of a picture that have the same size, from those of each part.
fn sum_up(all: impl Iterator<Item = [f32; 2]>) -> [f32; 2] {
    let add = |[sum, squares, count]: [f32; 3], [mean, spread]: [f32; 2]| {
        let square = mean * mean + spread * spread;
        [sum + mean, squares + square, count + 1.0]
    };
    let [sum, squares, count] = all.fold([0.0; 3], add);
    let mean = sum / count;
    [mean, (squares / count - mean * mean).max(0.0).sqrt()]
}

impl Tones {
    pub fn of(picture: &RgbImage) -> Self {
        let small = imageops::thumbnail(picture, PIXELS as u32, PIXELS as u32);
        let cell = |k: usize| {
            const WIDE: usize = PIXELS / SIDE;
            let corner = [k % SIDE * WIDE, k / SIDE * WIDE];
            let pixels = (0..WIDE * WIDE).map(|at| {
                let [x, y] = [corner[0] + at % WIDE, corner[1] + at / WIDE];
                let color = small.get_pixel(x as u32, y as u32).0;
                [lightness(color.map(f32::from)), 0.0]
            });
            sum_up(pixels).map(|value| value.round() as u8)
        };
        Self((0..SIDE * SIDE).map(cell).collect())
    }

    /// The tones of the picture of this stage.
    pub(super) fn behind(stage: &Stage) -> Self {
        let Some(scenery) = stage.scenery else {
            return stage.tones.clone();
        };
        let number = Stage::sceneries().position(|one| one == scenery);
        let all = number.and_then(|number| KNOWN.chunks(2 * SIDE * SIDE).nth(number));
        Self::from_values(all.unwrap_or_default().iter().copied())
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The mean and the standard deviation of each cell, row by row.
    pub fn values(&self) -> impl Iterator<Item = u8> + '_ {
        self.0.iter().flatten().copied()
    }

    /// The opposite of [`Tones::values`]. The tones are empty if the number of values is wrong.
    pub(super) fn from_values(values: impl Iterator<Item = u8>) -> Self {
        let values = Vec::from_iter(values);
        let cells = values.as_chunks().0.to_vec();
        Self(if cells.len() == SIDE * SIDE {
            cells
        } else {
            Vec::new()
        })
    }

    /// The mean lightness and the standard deviation in this area, whose sides are fractions of the width and the height of the picture.
    pub(super) fn around(&self, area: &Rect) -> Option<[f32; 2]> {
        // They can come from a file, with any number of cells.
        if self.0.len() != SIDE * SIDE {
            return None;
        }
        let at = |x: f32| ((x * SIDE as f32).max(0.0) as usize).min(SIDE - 1);
        let rows = at(area.top)..=at(area.bottom);
        let cells = rows.flat_map(|y| &self.0[y * SIDE..][at(area.left)..=at(area.right)]);
        Some(sum_up(cells.map(|cell| cell.map(f32::from))))
    }
}

#[cfg(test)]
mod tests {
    use beaker_collage::image;

    use super::*;

    #[test]
    fn the_tones_of_our_pictures_are_up_to_date() {
        assert_eq!(KNOWN.len(), 2 * SIDE * SIDE * Stage::sceneries().count());
        for scenery in Stage::sceneries() {
            let picture = image::load_from_memory(scenery.file()).unwrap();
            let now = Tones::of(&picture.into_rgb8());
            let known = Tones::behind(&Stage::of(scenery));
            let mut both = known.values().zip(now.values());
            let is_same = both.all(|(known, now)| known.abs_diff(now) <= 1);
            assert!(is_same, "`just small` makes the tones of {scenery:?} again");
        }
    }

    #[test]
    fn tones_do_not_depend_on_the_size_of_the_picture() {
        let picture = |side: u32| {
            RgbImage::from_fn(3 * side, 2 * side, |x, y| {
                let value =
                    200.0 * x as f32 / (3 * side) as f32 + 50.0 * y as f32 / (2 * side) as f32;
                image::Rgb([value as u8; 3])
            })
        };
        let [small, large] = [400, 1000].map(|side| Tones::of(&picture(side)));
        assert!(small
            .values()
            .zip(large.values())
            .all(|(a, b)| a.abs_diff(b) <= 1));
    }
}
