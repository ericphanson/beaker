//! Animated GIFs. All frames share one palette, and each only has the pixels that changed, so that what is still does not
//! flicker and the file stays small.

use std::array;
use std::collections::BTreeMap;
use std::io::Write;

use anyhow::Result;
use beaker_collage::image::{Rgba, RgbaImage};
use gif::{DisposalMethod, Encoder, Frame, Repeat};

/// The position in the palette that stands for "as before".
const SAME: u8 = 255;
/// Bits of each color channel in the table that finds the nearest color of the palette.
const BITS: u32 = 6;
/// A fixed pattern that spreads the error of the palette over 4 x 4 pixels. What does not move keeps its colors.
const PATTERN: [[f32; 4]; 4] = [
    [0.0, 8.0, 2.0, 10.0],
    [12.0, 4.0, 14.0, 6.0],
    [3.0, 11.0, 1.0, 9.0],
    [15.0, 7.0, 13.0, 5.0],
];
const SPREAD: f32 = 10.0;
/// A pixel stays as it is if the new color differs by less, as the weighted mean of the squares of its channels. Plumage
/// that moves by a fraction of a pixel would double the size of the file otherwise. On smooth ground, the same difference
/// would be seen as the trace of a bird, so less is allowed there.
const CLOSE: i32 = 80;
const CLOSE_ON_SMOOTH: i32 = 8;
/// A pixel that differs from its neighbors by more than this is not on smooth ground.
const SMOOTH: i32 = 30;
/// A color with at least one in this many pixels gets its own place in the palette.
const PLAIN: usize = 30;
/// How much people see a difference in each channel.
const WEIGHTS: [i32; 3] = [3, 6, 1];

pub struct Colors {
    palette: Vec<u8>,
    nearest: Vec<u8>,
    /// Colors that cover a large area, such as the paper. They are in the palette as they are, at these positions.
    plain: Vec<([u8; 3], u8)>,
}

/// What never stops moving goes on in steps of so many seconds, such as breathing and the wind. Each step is so small that hardly
/// anybody sees it, and the file gets much smaller, because most frames only have what birds do now and then.
const STEP: f32 = 0.16;

/// The last moment before this one, or this one, at which there is such a step.
pub(crate) fn step(time: f32) -> f32 {
    (time / STEP + 0.01).floor() * STEP
}

/// How much two colors differ.
fn away(a: &[u8], b: &[u8]) -> i32 {
    let differences = a.iter().zip(b).map(|(a, b)| i32::from(*a) - i32::from(*b));
    let weighted = differences.zip(WEIGHTS).map(|(d, weight)| weight * d * d);
    weighted.sum::<i32>() / WEIGHTS.iter().sum::<i32>()
}

/// Some pixels with the colors of birds. Each bird has the same number of them, and rare colors, such as a green head, have more
/// than their share.
fn some_of(birds: Vec<Vec<[u8; 3]>>, pixels: usize) -> RgbaImage {
    const WIDTH: usize = 256;
    let each = pixels / birds.len().max(1);
    let some = birds.into_iter().map(|bird| {
        let mut kinds: BTreeMap<[u8; 3], Vec<[u8; 3]>> = BTreeMap::new();
        for color in bird {
            let kind = kinds.entry(color.map(|value| value >> 4));
            kind.or_default().push(color);
        }
        let share = |colors: &Vec<_>| (colors.len() as f32).sqrt();
        let whole = kinds.values().map(share).sum::<f32>().max(1.0);
        let some = kinds.values().flat_map(|colors| {
            let count = (each as f32 * share(colors) / whole).round() as usize;
            (0..count).map(move |k| colors[k * colors.len() / count])
        });
        Vec::from_iter(some)
    });
    let mut some = Vec::from_iter(some);
    // The palette also depends on the order of the pixels, and the order of the birds in the list shouldn't matter.
    some.sort_unstable();
    let all = some.concat();
    let rows = (all.len() / WIDTH) as u32;
    RgbaImage::from_fn(WIDTH as u32, rows, |x, y| {
        let [r, g, b] = all[y as usize * WIDTH + x as usize];
        Rgba([r, g, b, 255])
    })
}

/// For each color of the table, the position of the nearest color in the palette, which is the first one of several. It looks at
/// 67 million pairs, so the differences of each channel are only computed once.
fn nearest(palette: &[u8]) -> Vec<u8> {
    const SIDE: usize = 1 << BITS;
    const COLORS: usize = SAME as usize;
    let differences = [0, 1, 2].map(|channel| {
        let of_value = |k: usize| {
            let middle = ((k as f32 + 0.5) * 256.0 / SIDE as f32) as i32;
            array::from_fn(|at| {
                let difference = i32::from(palette[3 * at + channel]) - middle;
                WEIGHTS[channel] * difference * difference
            })
        };
        Vec::<[i32; COLORS]>::from_iter((0..SIDE).map(of_value))
    });
    let [red, green, blue] = &differences;
    let mut nearest = Vec::with_capacity(SIDE * SIDE * SIDE);
    for (red, green) in red
        .iter()
        .flat_map(|red| green.iter().map(move |g| (red, g)))
    {
        let both: [i32; COLORS] = array::from_fn(|at| red[at] + green[at]);
        for blue in blue {
            let away: [i32; COLORS] =
                array::from_fn(|at| (both[at] + blue[at]) / WEIGHTS.iter().sum::<i32>());
            let least = away.iter().fold(i32::MAX, |least, &away| least.min(away));
            let first = away.iter().position(|&away| away == least);
            nearest.push(first.unwrap_or(0) as u8);
        }
    }
    nearest
}

impl Colors {
    /// The palette for a few frames, and for the opaque pixels of each bird in them. The birds are small, so most colors would go
    /// to the background if only the frames counted. This way, the birds count as much as the frames.
    pub(crate) fn with_birds(mut frames: Vec<RgbaImage>, birds: Vec<Vec<[u8; 3]>>) -> Self {
        let pixels = frames.iter().map(|frame| frame.pixels().len()).sum();
        frames.push(some_of(birds, pixels));
        Self::of(&frames)
    }

    /// Chooses the palette from a few frames, which should show everything that appears.
    pub fn of(frames: &[RgbaImage]) -> Self {
        /// More pixels do not improve the palette.
        const SAMPLES: usize = 400_000;
        let pixels = frames
            .iter()
            .map(|frame| frame.pixels().len())
            .sum::<usize>();
        let step = (pixels / SAMPLES).max(1);
        let all = frames.iter().flat_map(|frame| frame.pixels());
        let samples = Vec::from_iter(
            all.step_by(step)
                .flat_map(|p| [p.0[0], p.0[1], p.0[2], 255]),
        );
        let mut counts: BTreeMap<[u8; 3], usize> = BTreeMap::new();
        for pixel in samples.as_chunks::<4>().0 {
            *counts.entry([pixel[0], pixel[1], pixel[2]]).or_default() += 1;
        }
        let mut plain = Vec::from_iter(counts.into_iter().map(|(color, count)| (count, color)));
        plain.retain(|(count, _)| count * 4 * PLAIN > samples.len());
        let others = SAME as usize - plain.len();
        let found = color_quant::NeuQuant::new(4, others, &samples);
        let mut palette = found.color_map_rgb();
        palette.truncate(3 * others);
        palette.extend(plain.iter().flat_map(|(_, color)| color));
        palette.resize(3 * 256, 0);
        let plain = plain.into_iter().zip(others as u8..);
        Self {
            nearest: nearest(&palette),
            plain: plain.map(|((_, color), at)| (color, at)).collect(),
            palette,
        }
    }

    fn numbers(&self, frame: &RgbaImage) -> Vec<u8> {
        let number = |(x, y, pixel): (u32, u32, &Rgba<u8>)| {
            if let Some((_, at)) = self.plain.iter().find(|(color, _)| pixel.0[..3] == *color) {
                return *at;
            }
            let more = (PATTERN[y as usize % 4][x as usize % 4] / 16.0 - 0.47) * SPREAD;
            let part = |k: usize| {
                let value = (f32::from(pixel.0[k]) + more).clamp(0.0, 255.0);
                (value as usize) >> (8 - BITS)
            };
            self.nearest[(part(0) << (2 * BITS)) | (part(1) << BITS) | part(2)]
        };
        frame.enumerate_pixels().map(number).collect()
    }
}

/// Writes the frames one after the other, so that they do not have to be in memory at once.
pub struct Film<W: Write> {
    encoder: Encoder<W>,
    colors: Colors,
    size: [u16; 2],
    shown: Option<Vec<u8>>,
    /// A frame that waits, because the next ones may be equal to it.
    waiting: Option<Frame<'static>>,
    delay: u16,
}

impl<W: Write> Film<W> {
    /// `delay` is the time between two frames in hundredths of a second. Browsers show less than 2 as 10.
    pub fn new(out: W, [width, height]: [u32; 2], delay: u16, colors: Colors) -> Result<Self> {
        let size = [u16::try_from(width)?, u16::try_from(height)?];
        let mut encoder = Encoder::new(out, size[0], size[1], &colors.palette)?;
        encoder.set_repeat(Repeat::Infinite)?;
        Ok(Self {
            encoder,
            colors,
            size,
            shown: None,
            waiting: None,
            delay,
        })
    }

    pub fn add(&mut self, frame: &RgbaImage) -> Result<()> {
        let mut numbers = self.colors.numbers(frame);
        if let Some(shown) = &self.shown {
            let columns = usize::from(self.size[0]);
            let pixels: &[u8] = frame;
            let pixel = |k: usize| &pixels[4 * k..4 * k + 3];
            for (k, (number, shown)) in numbers.iter_mut().zip(shown).enumerate() {
                if *number == *shown {
                    continue;
                }
                let before = [k.saturating_sub(1), k.saturating_sub(columns)];
                let is_smooth = before
                    .iter()
                    .all(|&next| away(pixel(k), pixel(next)) < SMOOTH);
                let close = if is_smooth { CLOSE_ON_SMOOTH } else { CLOSE };
                if away(&self.colors.palette[3 * usize::from(*shown)..], pixel(k)) < close {
                    *number = *shown;
                }
            }
        }
        let columns = usize::from(self.size[0]);
        let (mut area, mut buffer) = ([0, 0, columns, numbers.len() / columns], numbers.clone());
        if let Some(shown) = &self.shown {
            let changed = (0..numbers.len()).filter(|&k| numbers[k] != shown[k]);
            let (mut least, mut most) = ([usize::MAX; 2], [0; 2]);
            for k in changed {
                let at = [k % columns, k / columns];
                least = [least[0].min(at[0]), least[1].min(at[1])];
                most = [most[0].max(at[0] + 1), most[1].max(at[1] + 1)];
            }
            if least[0] == usize::MAX {
                if let Some(waiting) = &mut self.waiting {
                    waiting.delay += self.delay;
                }
                return Ok(());
            }
            area = [least[0], least[1], most[0], most[1]];
            let rows = area[1]..area[3];
            let cells = rows.flat_map(|y| (area[0]..area[2]).map(move |x| y * columns + x));
            buffer = Vec::from_iter(cells.map(|k| {
                if numbers[k] == shown[k] {
                    SAME
                } else {
                    numbers[k]
                }
            }));
        }
        let [left, top, right, bottom] = area.map(|side| side as u16);
        let frame = Frame {
            delay: self.delay,
            dispose: DisposalMethod::Keep,
            transparent: Some(SAME),
            left,
            top,
            width: right - left,
            height: bottom - top,
            buffer: buffer.into(),
            ..Frame::default()
        };
        if let Some(waiting) = self.waiting.replace(frame) {
            self.encoder.write_frame(&waiting)?;
        }
        self.shown = Some(numbers);
        Ok(())
    }

    pub fn finish(mut self) -> Result<W> {
        if let Some(waiting) = self.waiting.take() {
            self.encoder.write_frame(&waiting)?;
        }
        Ok(self.encoder.into_inner()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_has_the_nearest_color_of_the_palette() {
        let palette = Vec::from_iter((0..3 * 256_usize).map(|k| (k * k * 37 + k * 11) as u8));
        let nearest = nearest(&palette);
        let side = 1 << BITS;
        for cell in (0..nearest.len()).step_by(101) {
            let middle = |k: usize| (k * 256 / side + 128 / side) as u8;
            let color = [cell / side / side, cell / side % side, cell % side].map(middle);
            let away = |at: usize| away(&palette[3 * at..], &color);
            let least = (0..usize::from(SAME)).map(away).min();
            assert_eq!(Some(away(nearest[cell].into())), least, "{color:?}");
        }
    }
}
