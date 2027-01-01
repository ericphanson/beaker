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

/// The characters of Noto Sans, as the first and last of each range. The website's page asks for them without having the font.
#[rustfmt::skip]
const LETTERS: &[(char, char)] = &[
    ('\u{0}', '\u{0}'), ('\u{d}', '\u{d}'), ('\u{20}', '\u{7e}'), ('\u{a0}', '\u{377}'), ('\u{37a}', '\u{37f}'),
    ('\u{384}', '\u{38a}'), ('\u{38c}', '\u{38c}'), ('\u{38e}', '\u{3a1}'), ('\u{3a3}', '\u{3e1}'),
    ('\u{3f0}', '\u{52f}'), ('\u{900}', '\u{97f}'), ('\u{10fb}', '\u{10fb}'), ('\u{1ab0}', '\u{1ac0}'),
    ('\u{1ac5}', '\u{1ac5}'), ('\u{1ac7}', '\u{1ace}'), ('\u{1c80}', '\u{1c88}'), ('\u{1d00}', '\u{1df9}'),
    ('\u{1dfb}', '\u{1f15}'), ('\u{1f18}', '\u{1f1d}'), ('\u{1f20}', '\u{1f45}'), ('\u{1f48}', '\u{1f4d}'),
    ('\u{1f50}', '\u{1f57}'), ('\u{1f59}', '\u{1f59}'), ('\u{1f5b}', '\u{1f5b}'), ('\u{1f5d}', '\u{1f5d}'),
    ('\u{1f5f}', '\u{1f7d}'), ('\u{1f80}', '\u{1fb4}'), ('\u{1fb6}', '\u{1fc4}'), ('\u{1fc6}', '\u{1fd3}'),
    ('\u{1fd6}', '\u{1fdb}'), ('\u{1fdd}', '\u{1fef}'), ('\u{1ff2}', '\u{1ff4}'), ('\u{1ff6}', '\u{1ffe}'),
    ('\u{2000}', '\u{2064}'), ('\u{2066}', '\u{2071}'), ('\u{2074}', '\u{208e}'), ('\u{2090}', '\u{209c}'),
    ('\u{20a0}', '\u{20c0}'), ('\u{20f0}', '\u{20f0}'), ('\u{2100}', '\u{215f}'), ('\u{2183}', '\u{2184}'),
    ('\u{2189}', '\u{2189}'), ('\u{2212}', '\u{2212}'), ('\u{25cc}', '\u{25cc}'), ('\u{2c60}', '\u{2c7f}'),
    ('\u{2de0}', '\u{2e5d}'), ('\u{a640}', '\u{a69f}'), ('\u{a700}', '\u{a7ca}'), ('\u{a7d0}', '\u{a7d1}'),
    ('\u{a7d3}', '\u{a7d3}'), ('\u{a7d5}', '\u{a7d9}'), ('\u{a7f2}', '\u{a7ff}'), ('\u{a8ff}', '\u{a8ff}'),
    ('\u{a92e}', '\u{a92e}'), ('\u{ab30}', '\u{ab6b}'), ('\u{fb00}', '\u{fb06}'), ('\u{fe00}', '\u{fe00}'),
    ('\u{fe20}', '\u{fe2f}'), ('\u{feff}', '\u{feff}'), ('\u{fffc}', '\u{fffd}'), ('\u{10780}', '\u{10785}'),
    ('\u{10787}', '\u{107b0}'), ('\u{107b2}', '\u{107ba}'), ('\u{1df00}', '\u{1df1e}'),
];

/// The letters of a text that [`Shape::Text`](crate::Shape::Text) leaves out, because the fonts do not have them.
/// They have the Latin, Greek and Cyrillic alphabets.
pub fn missing(text: &str) -> Vec<char> {
    let is_missing = |letter: &char| {
        let mut ranges = LETTERS.iter();
        !letter.is_whitespace() && !ranges.any(|(first, last)| (first..=last).contains(&letter))
    };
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
    fn it_is_known_which_letters_the_font_has() {
        let [_, font] = Weight::Heavy.fonts();
        for letter in (char::MIN..=char::MAX).filter(|letter| !letter.is_whitespace()) {
            let is_missing = !missing(&letter.to_string()).is_empty();
            let is_there = font.glyph_id(letter).0 != 0;
            assert_eq!(is_missing, !is_there, "{:x}", letter as u32);
        }
    }

    #[test]
    fn names_that_cannot_be_written_are_left_out() {
        let names = |english: &str| Names {
            english: Some(english.into()),
            scientific: "Parus major".into(),
            ..Names::default()
        };
        assert_eq!(captions(&names("Great Tit")), ["Great Tit", "Parus major"]);
        assert_eq!(captions(&names("Большая синица")).len(), 2);
        assert_eq!(captions(&names("大山雀")), ["Parus major"]);
        assert!(Line::new("大山雀", Weight::Caption).edges.is_empty());
        assert!(!Line::new("Большая", Weight::Caption).edges.is_empty());
    }
}
