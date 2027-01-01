//! Small texts on the frames of a file. A GUI has a font of its own and doesn't need this.

use ab_glyph::{point, Font, FontRef, PxScale, ScaleFont};
use beaker_collage::geometry::{Point, Rect};
use beaker_collage::image::{Rgba, RgbaImage};
use beaker_collage::text::NOTO_SANS;

/// Around the text on a plate.
const MARGIN: Point = Point::new(8.0, 3.0);
/// The distance between two lines, and the part of it that the letters fill, in heights of a line.
const LINE: f32 = 0.88;
/// Where the letters stand below the upper edge of a line, in heights of the tallest letters.
const DOWN: f32 = 0.90;
const DARK: [u8; 3] = [16, 24, 32];
const WHITE: [u8; 3] = [255; 3];

pub(super) struct Writer {
    font: FontRef<'static>,
    scale: PxScale,
}

/// The size of a plate that somebody else writes on with a font of this size, which has about the same width as Noto Sans.
pub(super) fn plate(lines: &[String], font: f32) -> Point {
    /// The height of Noto Sans, in sizes of the font.
    const HEIGHT: f32 = 1.362;
    let writer = Writer::of_size(HEIGHT * font);
    writer.size(lines) + MARGIN * 2.0 * (font / 16.0 - 1.0)
}

impl Writer {
    /// The letters suit a canvas of this height.
    pub fn new(height: f32) -> Self {
        Self::of_size(22.0 * (height / 600.0).max(0.8))
    }

    /// From the top of the tallest letters to the bottom of the lowest ones, there are so many pixels.
    fn of_size(size: f32) -> Self {
        let font = FontRef::try_from_slice(NOTO_SANS).expect("a bundled font is valid");
        let scale = PxScale::from(size);
        Self { font, scale }
    }

    fn line(&self) -> f32 {
        LINE * self.font.as_scaled(self.scale).height()
    }

    /// The size of a plate for these lines.
    pub fn size<T: AsRef<str>>(&self, lines: &[T]) -> Point {
        let font = self.font.as_scaled(self.scale);
        let letter = |letter| font.h_advance(font.glyph_id(letter));
        let wide = |line: &T| line.as_ref().chars().map(letter).sum::<f32>();
        let widest = lines.iter().map(wide).fold(0.0, f32::max);
        Point::new(widest, lines.len() as f32 * self.line()) + MARGIN * 2.0
    }

    /// `corner` is the upper left one of the plate, whether it is drawn or not.
    fn write(
        &self,
        canvas: &mut RgbaImage,
        text: &str,
        corner: Point,
        color: [u8; 3],
        opacity: f32,
    ) {
        let font = self.font.as_scaled(self.scale);
        let mut at = corner + MARGIN + Point::new(0.0, DOWN * font.ascent());
        for letter in text.chars() {
            let id = font.glyph_id(letter);
            let glyph = id.with_scale_and_position(self.scale, point(at.x, at.y));
            at.x += font.h_advance(id);
            let Some(outline) = self.font.outline_glyph(glyph) else {
                continue;
            };
            let first = outline.px_bounds().min;
            outline.draw(|x, y, covered| {
                let at = Point::new(first.x + x as f32, first.y + y as f32);
                blend(canvas, at, color, covered.min(1.0) * opacity);
            });
        }
    }

    /// White with a soft dark edge, so that it is legible on every picture.
    pub fn word(&self, canvas: &mut RgbaImage, text: &str, corner: Point) {
        for (x, y) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
            self.write(canvas, text, corner + Point::new(x, y), DARK, 0.35);
        }
        self.write(canvas, text, corner, WHITE, 0.95);
    }

    /// Lines on a dark plate with round corners. `area` has the [`size`](Self::size) of these lines.
    pub fn plate<T: AsRef<str>>(
        &self,
        canvas: &mut RgbaImage,
        lines: &[T],
        area: &Rect,
        opacity: f32,
    ) {
        let (half, middle) = (area.size() / 2.0, area.center());
        let round = half.y.min(MARGIN.y + self.line() / 2.0);
        for y in area.top.floor() as i32..=area.bottom.ceil() as i32 {
            for x in area.left.floor() as i32..=area.right.ceil() as i32 {
                let at = Point::new(x as f32, y as f32);
                let off = at + Point::new(0.5, 0.5) - middle;
                let beyond = Point::new(
                    (off.x.abs() - (half.x - round)).max(0.0),
                    (off.y.abs() - (half.y - round)).max(0.0),
                );
                let inside = (round - beyond.length() + 0.5).clamp(0.0, 1.0);
                blend(canvas, at, DARK, 0.66 * opacity * inside);
            }
        }
        for (k, line) in lines.iter().enumerate() {
            let corner = Point::new(area.left, area.top + k as f32 * self.line());
            self.write(canvas, line.as_ref(), corner, WHITE, opacity);
        }
    }
}

/// Mixes a color into the pixel at this place, if there is one.
fn blend(canvas: &mut RgbaImage, at: Point, color: [u8; 3], opacity: f32) {
    if at.x < 0.0 || at.y < 0.0 {
        return;
    }
    if let Some(Rgba([pixel @ .., alpha])) = canvas.get_pixel_mut_checked(at.x as u32, at.y as u32)
    {
        let all = opacity + f32::from(*alpha) / 255.0 * (1.0 - opacity);
        let share = if all > 0.0 { opacity / all } else { 0.0 };
        for (below, above) in pixel.iter_mut().zip(color) {
            let mixed = f32::from(*below) + (f32::from(above) - f32::from(*below)) * share;
            *below = mixed.round() as u8;
        }
        *alpha = (255.0 * all).round() as u8;
    }
}
