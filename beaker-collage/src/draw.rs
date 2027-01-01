//! Drawing birds on a canvas, with a border like that of a sticker, and a shadow.
//!
//! A canvas in full size is only a picture. Each bird is drawn on a small picture of its own first,
//! and only as many of them exist at a time as there are threads.

use image::imageops::{fast_blur, flip_horizontal};
use image::{GrayImage, Luma, Rgba, RgbaImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::bird::{largest_piece, resized, Bird, IN_ONE_PIECE};
use crate::distance::{distances, smoothed};
use crate::geometry::{median, Point, Rect};
use crate::ground::PAPER;
use crate::place::{Place, Stance};
use crate::Layout;

/// The two shadows, in sizes of the bird: offset to the right and down, blur, and opacity. One lies close
/// to the bird, like that of paper, and the other is wide and soft.
const SHADOWS: [([f32; 2], f32, f32); 2] =
    [([0.004, 0.012], 0.010, 0.30), ([0.012, 0.045], 0.040, 0.22)];
pub(crate) const SHADOW: [u8; 3] = [18, 20, 38];

/// The border also fills gaps that are up to twice this wide, in widths of the border. With more, it
/// would fill notches and the space between legs.
const CLOSED: f32 = 0.75;
/// A bird in pieces gets one border around all of them if one of these distances, in sizes of the bird,
/// is enough to bridge the gaps.
const BRIDGED: [f32; 3] = [0.03, 0.06, 0.1];

/// Before a bird is turned, its picture is reduced to this many times the final size, which keeps it
/// sharp without making edges jagged.
const FINER: f32 = 1.3;

/// How birds look on the canvas.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Finish {
    /// The width of the border, as a fraction of the size of the birds. 0 for none.
    pub border: f32,
    pub border_color: [u8; 3],
    /// How dark the shadow is, from 0 for none to 1.
    pub shadow: f32,
    /// The background color. `None` for a transparent background.
    pub ground: Option<[u8; 3]>,
    /// The color of the paper in [`Layout::Shape`](crate::Layout::Shape), by default [`HEART`](crate::ground::HEART), and of the
    /// mat around a [`Layout::Class`](crate::Layout::Class), by default [`MAT`](crate::ground::MAT).
    pub paper: Option<[u8; 3]>,
    /// Whether a picture is behind the birds. Letters then have a halo, so that they can be read everywhere on it.
    pub is_on_picture: bool,
}

impl Default for Finish {
    fn default() -> Self {
        Self {
            border: 0.022,
            border_color: [255; 3],
            shadow: 1.0,
            ground: Some(PAPER),
            paper: None,
            is_on_picture: false,
        }
    }
}

impl Finish {
    /// The birds as they were cut out.
    pub const PLAIN: Self = Self {
        border: 0.0,
        border_color: [255; 3],
        shadow: 0.0,
        ground: None,
        paper: None,
        is_on_picture: false,
    };

    /// How birds look best on a [`Backdrop`](crate::Backdrop): with a thin border, which keeps dark birds apart from each
    /// other and from a dark picture, but does not make them look like stickers.
    pub fn on_picture() -> Self {
        Self {
            border: 0.008,
            is_on_picture: true,
            ..Self::default()
        }
    }

    /// How a layout looks best, on a picture or on one color. Birds on a bough look as if they were painted there.
    pub fn of(layout: &Layout, is_on_picture: bool) -> Self {
        let usual = match is_on_picture {
            true => Self::on_picture(),
            false => Self::default(),
        };
        match layout {
            Layout::Branch => Self {
                border: 0.0,
                shadow: 0.0,
                ..usual
            },
            _ => usual,
        }
    }

    /// The background color, or white if there is none.
    pub(crate) fn on(&self) -> [u8; 3] {
        self.ground.unwrap_or([255; 3])
    }
}

/// Draws birds on what is already on the canvas. `places` is ordered from back to front.
pub fn draw(canvas: &mut RgbaImage, birds: &[Bird], places: &[Place], finish: &Finish) {
    let typical = typical(birds, places);
    for places in places.chunks(rayon::current_num_threads()) {
        let stickers = places
            .par_iter()
            .map(|place| Sticker::new(&birds[place.bird], place, typical, finish));
        for sticker in Vec::from_par_iter(stickers) {
            sticker.put_on(canvas);
        }
    }
}

/// The size of a typical bird on the canvas.
pub(crate) fn typical(birds: &[Bird], places: &[Place]) -> f32 {
    let of_birds = places
        .iter()
        .filter(|place| !birds[place.bird].is_decoration);
    median(of_birds.map(|place| place.size)).unwrap_or(1.0)
}

/// Draws birds without borders and shadows. Each cuts a gap of this many pixels into those below it.
pub(crate) fn draw_apart(canvas: &mut RgbaImage, birds: &[Bird], places: &[Place], gap: f32) {
    /// Pixels. With less, the gap would be too wide, because its edge is smoothed.
    const SMOOTH: f32 = 2.0;
    for places in places.chunks(rayon::current_num_threads()) {
        let gaps = places.par_iter().map(|place| {
            let bird = &birds[place.bird];
            let (corner, pixels) = rendered(bird, place, (gap + SMOOTH).ceil() as i32 + 1);
            let shape = Vec::from_iter(pixels.pixels().map(|p| p.0[3] >= 128));
            let gap = around(&shape, pixels.width() as usize, gap, SMOOTH, &[]);
            (corner, pixels, gap)
        });
        for ([left, top], pixels, gap) in Vec::from_par_iter(gaps) {
            for ((x, y, pixel), gap) in pixels.enumerate_pixels().zip(gap) {
                let (x, y) = (left + x as i32, top + y as i32);
                let Some(below) = canvas.get_pixel_mut_checked(x as u32, y as u32) else {
                    continue;
                };
                let left = u16::from(below.0[3]) * u16::from(255 - gap) / 255;
                below.0[3] = left as u8;
                *below = over(*pixel, *below);
            }
        }
    }
}

/// A bird with its border and its shadow, for one place on the canvas. A program that draws the birds as
/// textures makes one for each bird, without turning it.
pub struct Sticker {
    /// Where the top left pixel is on the canvas.
    pub corner: [i32; 2],
    /// The bird and its border.
    pub pixels: RgbaImage,
    /// How dark the shadow is at each pixel of `pixels`. It lies below them. `None` without a shadow.
    pub shadow: Option<GrayImage>,
}

impl Sticker {
    /// `typical` is the size of a typical bird on the canvas. The borders of small birds are a little
    /// thinner than those of large ones.
    pub fn new(bird: &Bird, place: &Place, typical: f32, finish: &Finish) -> Self {
        Self::in_light(bird, place, typical, finish, Stance::AS_IT_IS).0
    }

    /// The same for a program that turns the sticker to `stance` later, when its shadow has to fall down. Also returns how
    /// opaque the border is at each pixel, if there is one.
    pub(crate) fn in_light(
        bird: &Bird,
        place: &Place,
        typical: f32,
        finish: &Finish,
        stance: Stance,
    ) -> (Self, Option<Vec<u8>>) {
        let size = place.size;
        let (border, shadow) = match bird.is_decoration {
            true => (0.0, 0.0),
            false => (finish.border, finish.shadow),
        };
        let border = border.max(0.0) * (size * typical).sqrt();
        let shadow = shadow.clamp(0.0, 1.0);
        // With less than half a pixel, `around` would cover everything.
        let closed = (CLOSED * border).max(0.5);
        let mut padding = border + closed;
        if border > 0.0 && bird.is_in_pieces() {
            padding = border + BRIDGED[2] * size;
        }
        if shadow > 0.0 {
            let reach = SHADOWS.map(|([_, down], blur, _)| (down + 2.5 * blur) * size);
            padding = padding.max(border + reach[0].max(reach[1]));
        }
        let (corner, mut pixels) = rendered(bird, place, padding.ceil() as i32);
        let border = (border > 0.0).then(|| {
            let shape = Vec::from_iter(pixels.pixels().map(|p| p.0[3] >= 128));
            let columns = pixels.width() as usize;
            let bridged = BRIDGED.map(|bridged| bridged * size);
            let bridged = if bird.is_in_pieces() {
                &bridged[..]
            } else {
                &[]
            };
            let border = around(&shape, columns, border, closed, bridged);
            let [r, g, b] = finish.border_color;
            for (pixel, opacity) in pixels.pixels_mut().zip(&border) {
                *pixel = over(*pixel, Rgba([r, g, b, *opacity]));
            }
            border
        });
        let shadow = (shadow > 0.0).then(|| shadow_of(&pixels, size, shadow, stance));
        let sticker = Self {
            corner,
            pixels,
            shadow,
        };
        (sticker, border)
    }

    /// The bird and its shadow in one picture, for a program that draws it as a texture.
    pub fn picture(&self) -> RgbaImage {
        let (width, height) = self.pixels.dimensions();
        RgbaImage::from_fn(width, height, |x, y| self.on(Rgba([0; 4]), x, y))
    }

    /// The color of a pixel of the sticker on a color below it.
    pub(crate) fn on(&self, below: Rgba<u8>, x: u32, y: u32) -> Rgba<u8> {
        let mut color = below;
        if let Some(shadow) = &self.shadow {
            let [r, g, b] = SHADOW;
            color = over(Rgba([r, g, b, shadow.get_pixel(x, y).0[0]]), color);
        }
        over(*self.pixels.get_pixel(x, y), color)
    }

    /// Draws the shadow and then the bird.
    pub fn put_on(&self, canvas: &mut RgbaImage) {
        let [left, top] = self.corner;
        let (columns, rows) = self.pixels.dimensions();
        let wide = canvas.width() as usize;
        if wide == 0 {
            return;
        }
        // The columns of the sticker that are on the canvas.
        let first = (-left).clamp(0, columns as i32) as usize;
        let last = (wide as i32 - left).clamp(0, columns as i32) as usize;
        let row_length = 4 * wide;
        let canvas: &mut [u8] = canvas;
        let on_row = |(y, row): (usize, &mut [u8])| {
            let y = y as i32 - top;
            if !(0..rows as i32).contains(&y) {
                return;
            }
            for x in first..last {
                let at = 4 * (x as i32 + left) as usize;
                let Some(Ok(below)) = row.get(at..at + 4).map(<[u8; 4]>::try_from) else {
                    continue;
                };
                let color = self.on(Rgba(below), x as u32, y as u32);
                row[at..at + 4].copy_from_slice(&color.0);
            }
        };
        canvas
            .par_chunks_exact_mut(row_length)
            .enumerate()
            .for_each(on_row);
    }
}

/// One color on top of another.
pub(crate) fn over(top: Rgba<u8>, bottom: Rgba<u8>) -> Rgba<u8> {
    let (a, b) = (u32::from(top.0[3]), u32::from(bottom.0[3]));
    if a == 255 || b == 0 {
        return top;
    }
    if a == 0 {
        return bottom;
    }
    // The opacity of each in 255 * 255ths.
    let (a, b) = (a * 255, b * (255 - a));
    let both = a + b;
    let mixed = |k: usize| {
        let sum = u32::from(top.0[k]) * a + u32::from(bottom.0[k]) * b;
        ((sum + both / 2) / both) as u8
    };
    Rgba([mixed(0), mixed(1), mixed(2), ((both + 127) / 255) as u8])
}

/// The bird on a picture of its own with some space around it, and where that is on the canvas.
fn rendered(bird: &Bird, place: &Place, padding: i32) -> ([i32; 2], RgbaImage) {
    let scale = place.size / bird.unit;
    let (width, height) = bird.pixels.dimensions();
    let bounds = Rect::around(place.corners(bird));
    let padded = |[left, top]: [i32; 2], [width, height]: [u32; 2]| {
        let more = 2 * padding as u32;
        let corner = [left - padding, top - padding];
        (corner, RgbaImage::new(width + more, height + more))
    };
    if place.turn == 0.0 {
        // On whole pixels, so that nothing gets blurred.
        let corner = [bounds.left, bounds.top].map(|at| at.round() as i32);
        let [width, height] =
            [width, height].map(|side| ((side as f32 * scale).round() as u32).max(1));
        let mut picture = resized(&bird.pixels, width, height);
        if place.is_mirrored {
            picture = flip_horizontal(&picture);
        }
        let (corner, mut pixels) = padded(corner, [width, height]);
        let padding = i64::from(padding);
        image::imageops::replace(&mut pixels, &picture, padding, padding);
        return (corner, pixels);
    }

    let finer = (scale * FINER).min(1.0);
    let [new_width, new_height] =
        [width, height].map(|side| ((side as f32 * finer).round() as u32).max(1));
    let picture = resized(&bird.pixels, new_width, new_height);
    let first = [bounds.left, bounds.top].map(|at| at.floor() as i32);
    let last = [bounds.right, bounds.bottom].map(|at| at.ceil() as i32);
    let (corner, mut pixels) = padded(first, [0, 1].map(|k| (last[k] - first[k]) as u32));
    let frame = place.frame();
    let to_picture = |x: f32, y: f32| {
        let at = Point::new(corner[0] as f32 + x + 0.5, corner[1] as f32 + y + 0.5);
        let p = frame.to_bird(at) * bird.unit + bird.middle;
        Point::new(
            p.x * new_width as f32 / width as f32,
            p.y * new_height as f32 / height as f32,
        )
    };
    let origin = to_picture(0.0, 0.0);
    let (across, down) = (to_picture(1.0, 0.0) - origin, to_picture(0.0, 1.0) - origin);
    for (x, y, pixel) in pixels.enumerate_pixels_mut() {
        *pixel = sample(&picture, origin + across * x as f32 + down * y as f32);
    }
    (corner, pixels)
}

/// The color at a point of a picture, between its pixels (Catmull-Rom).
fn sample(picture: &RgbaImage, at: Point) -> Rgba<u8> {
    let (x, y) = (at.x - 0.5, at.y - 0.5);
    let (width, height) = (picture.width() as f32, picture.height() as f32);
    if x < -2.0 || y < -2.0 || x > width + 1.0 || y > height + 1.0 {
        return Rgba([0; 4]);
    }
    let weights = |t: f32| {
        let (t2, t3) = (t * t, t * t * t);
        [
            (-t3 + 2.0 * t2 - t) / 2.0,
            (3.0 * t3 - 5.0 * t2 + 2.0) / 2.0,
            (-3.0 * t3 + 4.0 * t2 + t) / 2.0,
            (t3 - t2) / 2.0,
        ]
    };
    let (left, top) = (x.floor(), y.floor());
    let (across, down) = (weights(x - left), weights(y - top));
    let mut sums = [0.0; 4];
    for (j, down) in down.iter().enumerate() {
        for (i, across) in across.iter().enumerate() {
            let (u, v) = (left as i32 + i as i32 - 1, top as i32 + j as i32 - 1);
            // Outside the picture, all is transparent.
            if let Some(pixel) = picture.get_pixel_checked(u as u32, v as u32) {
                let [r, g, b, alpha] = pixel.0.map(f32::from);
                let weight = across * down * alpha;
                for (sum, value) in sums.iter_mut().zip([r, g, b, 1.0]) {
                    *sum += weight * value;
                }
            }
        }
    }
    let alpha = sums[3];
    if alpha < 0.5 {
        return Rgba([0; 4]);
    }
    let color = |k: usize| (sums[k] / alpha).round() as u8;
    Rgba([color(0), color(1), color(2), alpha.round() as u8])
}

/// The opacity of the border that surrounds a shape and lies under it. Gaps of up to twice `closed` are
/// filled, or more if a value in `bridged` joins all pieces.
fn around(shape: &[bool], columns: usize, border: f32, closed: f32, bridged: &[f32]) -> Vec<u8> {
    let outside = distances(shape.iter().copied(), columns);
    let grown = |closed: f32| outside.iter().map(move |d| *d < border + closed);
    let is_joined = |closed: f32| {
        let grown = Vec::from_iter(grown(closed));
        let all = grown.iter().filter(|is_in| **is_in).count() as f32;
        largest_piece(&grown, columns) as f32 >= IN_ONE_PIECE * all
    };
    let mut closed = closed;
    if !bridged.is_empty() && !is_joined(closed) {
        let enough = bridged.iter().copied().find(|bridged| is_joined(*bridged));
        closed = enough.unwrap_or(closed);
    }
    let inside = distances(grown(closed).map(|is_in| !is_in), columns);
    let inside = smoothed(inside, columns);
    let opacity = |inside: f32| (255.0 * (inside - closed + 0.5).clamp(0.0, 1.0)) as u8;
    inside.into_iter().map(opacity).collect()
}

/// The shadow of a sticker that somebody will turn to `stance`.
fn shadow_of(pixels: &RgbaImage, size: f32, strength: f32, stance: Stance) -> GrayImage {
    let (width, height) = pixels.dimensions();
    let layers = SHADOWS.map(|([right, down], blur, opacity)| {
        let frame = Place::new(0, Point::default(), 1.0).with(stance).frame();
        let by = frame.to_bird(Point::new(right, down)) * size;
        let (right, down) = (by.x.round() as i32, by.y.round() as i32);
        let moved = GrayImage::from_fn(width, height, |x, y| {
            // What is left of the picture or above it becomes a large number.
            let from = [x as i32 - right, y as i32 - down].map(|k| k as u32);
            let below = pixels.get_pixel_checked(from[0], from[1]);
            Luma([below.map_or(0, |pixel| pixel.0[3])])
        });
        (
            fast_blur(&moved, (blur * size).max(0.5)),
            opacity * strength,
        )
    });
    GrayImage::from_fn(width, height, |x, y| {
        let light = |(layer, opacity): &(GrayImage, f32)| {
            1.0 - opacity * f32::from(layer.get_pixel(x, y).0[0]) / 255.0
        };
        let light: f32 = layers.iter().map(light).product();
        Luma([((1.0 - light) * 255.0).round() as u8])
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::made_up;

    #[test]
    fn a_gap_is_only_around_the_bird() {
        let birds = [made_up::disc(20.0)];
        let places = [40.0, 50.0].map(|x| Place::new(0, Point::new(x, 40.0), birds[0].unit));
        let mut canvas = RgbaImage::new(100, 100);
        draw_apart(&mut canvas, &birds, &places, 3.0);
        let opacity = |x: u32, y: u32| canvas.get_pixel(x, y).0[3];
        // On the second disc, in the gap to its left, and on the first one, in the box of the second.
        let seen = [
            opacity(50, 40),
            opacity(28, 40),
            opacity(21, 40),
            opacity(28, 26),
        ];
        assert_eq!(seen, [255, 0, 255, 255]);
    }

    /// A bird at its own size with its top left pixel there, and nothing around it.
    fn as_it_was(bird: &Bird, x: f32, y: f32) -> Place {
        Place::new(0, Point::new(x, y) + bird.middle, bird.unit)
    }

    #[test]
    fn a_bird_keeps_its_pixels() {
        let bird = made_up::birds(1).remove(0);
        let (width, height) = bird.pixels.dimensions();
        let mut canvas = RgbaImage::new(width + 30, height + 20);
        let place = as_it_was(&bird, 12.0, 7.0);
        let birds = [bird];
        draw(&mut canvas, &birds, &[place], &Finish::PLAIN);
        for (x, y, pixel) in birds[0].pixels.enumerate_pixels() {
            let drawn = canvas.get_pixel(x + 12, y + 7);
            assert!(drawn == pixel || pixel.0[3] == 0, "{x}, {y}");
        }
        // Mirrored, the last column comes first.
        let mut mirrored = RgbaImage::new(width, height);
        let at = Point::new(width as f32 - birds[0].middle.x, birds[0].middle.y);
        let place = Place {
            is_mirrored: true,
            ..Place::new(0, at, birds[0].unit)
        };
        draw(&mut mirrored, &birds, &[place], &Finish::PLAIN);
        for (x, y, pixel) in birds[0].pixels.enumerate_pixels() {
            let drawn = mirrored.get_pixel(width - 1 - x, y);
            assert!(drawn == pixel || pixel.0[3] == 0, "{x}, {y}");
        }
    }

    #[test]
    fn a_border_thinner_than_a_pixel_stays_at_the_bird() {
        let bird = made_up::disc(20.0);
        let place = Place::new(0, Point::new(50.0, 50.0), bird.unit);
        for border in [0.001, 0.008, 0.02] {
            let finish = Finish {
                border,
                shadow: 1.0,
                ..Finish::default()
            };
            let sticker = Sticker::new(&bird, &place, bird.unit, &finish);
            assert_eq!(sticker.pixels.get_pixel(0, 0).0[3], 0, "{border}");
        }
    }

    #[test]
    fn borders_have_the_given_width() {
        let disc = made_up::disc(100.0);
        let finish = Finish {
            border: 0.1,
            border_color: [255, 0, 0],
            shadow: 0.0,
            ..Finish::PLAIN
        };
        let place = Place::new(0, Point::new(200.0, 200.0), disc.unit);
        for turn in [0.0, 33.0] {
            let mut canvas = RgbaImage::from_pixel(400, 400, Rgba([0, 0, 255, 255]));
            let place = Place { turn, ..place };
            draw(&mut canvas, std::slice::from_ref(&disc), &[place], &finish);
            let red = canvas.pixels().filter(|p| p.0[0] > 200).count() as f32;
            let width = 0.1 * disc.unit;
            let expected = std::f32::consts::PI * ((100.0 + width).powi(2) - 100.0_f32.powi(2));
            assert!((red / expected - 1.0).abs() < 0.05, "{red} {expected}");
        }
    }

    #[test]
    fn birds_may_lie_partly_or_wholly_outside() {
        let birds = made_up::birds(2);
        let mut canvas = RgbaImage::new(100, 80);
        for at in [(-50.0, 40.0), (100.0, 80.0), (5000.0, -900.0)] {
            for turn in [0.0, 20.0] {
                let place = Place {
                    turn,
                    ..Place::new(1, Point::new(at.0, at.1), 60.0)
                };
                draw(&mut canvas, &birds, &[place], &Finish::default());
            }
        }
        let place = Place::new(0, Point::default(), 0.01);
        draw(&mut canvas, &birds, &[place], &Finish::default());
        draw(
            &mut RgbaImage::new(0, 0),
            &birds,
            &[place],
            &Finish::default(),
        );
    }
}
