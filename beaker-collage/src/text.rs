//! Words as outlines, for captions and for shapes that are filled with birds.

use std::sync::LazyLock;

use ab_glyph::{Font, FontRef, OutlineCurve};

use crate::bird::Names;
use crate::geometry::{on_curve, Point, Rect};

pub const NOTO_SANS: &[u8] = include_bytes!("../fonts/NotoSans-Regular.ttf");

/// Each style in the font that suits it, and in one that has more alphabets.
static CAPTIONS: LazyLock<[FontRef; 2]> =
    LazyLock::new(|| fonts(include_bytes!("../fonts/Alegreya-Medium.ttf")));
static HEAVY: LazyLock<[FontRef; 2]> =
    LazyLock::new(|| fonts(include_bytes!("../fonts/NationalPark-ExtraBold.ttf")));

/// Lines into which a curve of a letter is divided.
const PIECES: usize = 8;
/// How far slanted letters lean to the right, as a fraction of their height.
const SLANT: f32 = 0.2;

fn fonts(first: &'static [u8]) -> [FontRef<'static>; 2] {
    [first, NOTO_SANS].map(|font| FontRef::try_from_slice(font).expect("a bundled font is valid"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Weight {
    Caption,
    Heavy,
}

impl Weight {
    fn fonts(self) -> &'static [FontRef<'static>; 2] {
        match self {
            Weight::Caption => &CAPTIONS,
            Weight::Heavy => &HEAVY,
        }
    }
}

/// A line of text in a size at which an em has length 1. It starts at the origin, on the baseline.
#[derive(Debug, Clone, Default)]
pub(crate) struct Line {
    /// The edges of the letters. Those of holes run in the other direction.
    pub edges: Vec<[Point; 2]>,
    pub width: f32,
}

impl Line {
    pub fn new(text: &str, weight: Weight) -> Self {
        let fonts = weight.fonts();
        let font = fonts.iter().find(|font| has_all(font, text));
        let font = font.unwrap_or(&fonts[1]);
        let em = font.units_per_em().unwrap_or(1000.0);
        let mut line = Self::default();
        for glyph in text.chars().map(|letter| font.glyph_id(letter)) {
            // Letters that no font has are left out.
            if glyph.0 == 0 {
                continue;
            }
            let left = line.width;
            let point = |p: ab_glyph::Point| Point::new(left + p.x / em, -p.y / em);
            for curve in font.outline(glyph).into_iter().flat_map(|o| o.curves) {
                let points = match curve {
                    OutlineCurve::Line(a, b) => vec![a, b],
                    OutlineCurve::Quad(a, b, c) => vec![a, b, c],
                    OutlineCurve::Cubic(a, b, c, d) => vec![a, b, c, d],
                };
                let points = Vec::from_iter(points.into_iter().map(point));
                let pieces = if points.len() == 2 { 1 } else { PIECES };
                let at = |k: usize| on_curve(&points, k as f32 / pieces as f32);
                line.edges.extend((0..pieces).map(|k| [at(k), at(k + 1)]));
            }
            line.width += font.h_advance_unscaled(glyph) / em;
        }
        line
    }

    pub fn slanted(mut self) -> Self {
        for p in self.edges.iter_mut().flatten() {
            p.x -= p.y * SLANT;
        }
        self
    }

    /// The box around what can be seen.
    pub fn bounds(&self) -> Rect {
        Rect::around(self.edges.iter().flatten().copied())
    }
}

/// The letters of a text that [`Shape::Text`](crate::Shape::Text) leaves out, because the fonts do not have them.
/// They have the Latin, Greek and Cyrillic alphabets.
pub fn missing(text: &str) -> Vec<char> {
    let [_, font] = Weight::Heavy.fonts();
    let is_missing = |letter: &char| !has_all(font, letter.encode_utf8(&mut [0; 4]));
    text.chars().filter(is_missing).collect()
}

fn has_all(font: &FontRef, text: &str) -> bool {
    let is_there = |letter: char| letter.is_whitespace() || font.glyph_id(letter).0 != 0;
    text.chars().all(is_there)
}

/// The names of a bird that a caption can show: the first is the main one, and the second, if there is
/// one, the scientific name. Names in alphabets that the fonts do not have are left out.
pub(crate) fn captions(names: &Names) -> Vec<&str> {
    let names = [names.english.as_deref(), Some(&names.scientific)];
    let can_write = |name: &&str| {
        let mut fonts = Weight::Caption.fonts().iter();
        !name.trim().is_empty() && fonts.any(|font| has_all(font, name))
    };
    names.into_iter().flatten().filter(can_write).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_has_the_size_that_it_should() {
        let line = Line::new("Hx", Weight::Caption);
        let bounds = line.bounds();
        assert!((0.55..0.75).contains(&-bounds.top), "{bounds:?}");
        assert!(bounds.bottom.abs() < 0.02 && bounds.right <= line.width);
        let longer = Line::new("Hxx", Weight::Caption);
        assert!(longer.width > line.width);
    }

    #[test]
    fn names_that_cannot_be_written_are_left_out() {
        let names = |english: &str| Names {
            english: Some(english.into()),
            scientific: "Parus major".into(),
        };
        assert_eq!(captions(&names("Great Tit")), ["Great Tit", "Parus major"]);
        assert_eq!(captions(&names("Большая синица")).len(), 2);
        assert_eq!(captions(&names("大山雀")), ["Parus major"]);
        assert!(Line::new("大山雀", Weight::Caption).edges.is_empty());
        assert!(!Line::new("Большая", Weight::Caption).edges.is_empty());
    }
}
