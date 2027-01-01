//! The fonts of the page, and text that is broken into lines.

use std::ops::Range;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::LazyLock;
#[cfg(target_arch = "wasm32")]
use std::sync::OnceLock;

use ab_glyph::{Font, FontRef, GlyphId};
use serde::{Deserialize, Serialize};

use crate::geometry::Point;
use crate::text::NOTO_SANS;
use crate::typeface::{has_all, OTHER};

/// Millimeters in a point, the unit of font sizes.
pub(super) const POINT: f32 = 25.4 / 72.0;
/// Words that are longer than this can continue on the next line, if they are addresses.
const LONG: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Face {
    Serif,
    Italic,
    Sans,
    /// For letters that the others lack.
    Other,
}

#[cfg(not(target_arch = "wasm32"))]
static FONTS: LazyLock<[FontRef; 3]> = LazyLock::new(|| {
    [Face::Serif, Face::Italic, Face::Sans]
        .map(|face| FontRef::try_from_slice(face.file()).expect("a font of beaker is valid"))
});

/// A website downloads the fonts when it needs them. Until then, Noto Sans takes their place.
#[cfg(target_arch = "wasm32")]
static FILES: [OnceLock<(&[u8], FontRef)>; 3] = [const { OnceLock::new() }; 3];

impl Face {
    pub const ALL: [Self; 4] = [Self::Serif, Self::Italic, Self::Sans, Self::Other];

    /// The file of the font in TrueType.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn file(self) -> &'static [u8] {
        match self {
            Self::Serif => include_bytes!("../../fonts/literata.ttf"),
            Self::Italic => include_bytes!("../../fonts/literata-italic.ttf"),
            Self::Sans => include_bytes!("../../fonts/source-sans.ttf"),
            Self::Other => NOTO_SANS,
        }
    }

    #[cfg(target_arch = "wasm32")]
    pub(super) fn file(self) -> &'static [u8] {
        let file = FILES.get(self as usize).and_then(OnceLock::get);
        file.map_or(NOTO_SANS, |(file, _)| file)
    }

    /// Gives a website the file of a font, which it has downloaded.
    #[cfg(target_arch = "wasm32")]
    pub fn install(self, file: Vec<u8>) {
        let file: &[u8] = file.leak();
        let font = FontRef::try_from_slice(file);
        if let (Some(place), Ok(font)) = (FILES.get(self as usize), font) {
            let _ = place.set((file, font));
        }
    }

    /// The name of its file, if a website has to download it.
    pub fn file_name(self) -> Option<&'static str> {
        match self {
            Self::Serif => Some("literata"),
            Self::Italic => Some("literata-italic"),
            Self::Sans => Some("source-sans"),
            Self::Other => None,
        }
    }

    pub(super) fn font(self) -> &'static FontRef<'static> {
        match self {
            Self::Other => &OTHER,
            #[cfg(not(target_arch = "wasm32"))]
            _ => &FONTS[self as usize],
            #[cfg(target_arch = "wasm32")]
            _ => FILES[self as usize].get().map_or(&OTHER, |(_, font)| font),
        }
    }

    pub(super) fn family(self) -> &'static str {
        match self {
            Self::Serif => "Literata",
            Self::Italic => "Literata-Italic",
            Self::Sans => "SourceSans3",
            Self::Other => "NotoSans",
        }
    }

    /// The same one, or another one that has all letters of a word.
    fn with(self, word: &str) -> Self {
        match has_all(self.font(), word) {
            true => self,
            false => Self::Other,
        }
    }

    pub(super) fn per_em(self) -> f32 {
        self.font().units_per_em().unwrap_or(1000.0)
    }

    /// The glyphs of a text, and how far each is from the start in ems. At the end comes the width of all.
    pub(super) fn glyphs(self, text: &str) -> (Vec<(GlyphId, char, f32)>, f32) {
        let font = self.font();
        let em = self.per_em();
        let (mut at, mut last) = (0.0, None);
        let glyphs = text.chars().map(|letter| {
            let glyph = font.glyph_id(letter);
            at += last.map_or(0.0, |last| font.kern_unscaled(last, glyph)) / em;
            last = Some(glyph);
            let here = at;
            at += font.h_advance_unscaled(glyph) / em;
            (glyph, letter, here)
        });
        let glyphs = Vec::from_iter(glyphs);
        (glyphs, at)
    }

    fn width(self, text: &str) -> f32 {
        self.glyphs(text).1
    }
}

/// Whether the page can show all letters of a text.
pub(super) fn can_write(text: &str) -> bool {
    has_all(&OTHER, text)
}

/// A part of a word with one font and one link. Its width is in ems.
#[derive(Debug, Clone)]
struct Piece {
    text: String,
    face: Face,
    link: Option<String>,
    width: f32,
}

#[derive(Debug, Clone, Default)]
struct Word {
    pieces: Vec<Piece>,
    width: f32,
    /// The width of the space that follows, if there is one.
    space: f32,
}

/// Centered text in one size.
#[derive(Debug, Clone)]
pub(super) struct Paragraph {
    words: Vec<Word>,
    /// The next piece belongs to the last word.
    is_open: bool,
    /// The size of the font in points.
    pub size: f32,
    /// The distance between two lines, as a multiple of the size.
    lead: f32,
    /// The space above it in millimeters, if it isn't the first one.
    gap: f32,
    pub is_soft: bool,
    /// Whether lines are about equally long. Addresses fill the lines, so that one sees where they continue.
    is_even: bool,
}

impl Paragraph {
    pub fn new(size: f32, lead: f32) -> Self {
        Self {
            words: Vec::new(),
            is_open: false,
            size,
            lead,
            gap: 0.0,
            is_soft: false,
            is_even: true,
        }
    }

    pub fn soft(mut self) -> Self {
        self.is_soft = true;
        self
    }

    pub fn below(mut self, gap: f32) -> Self {
        self.gap = gap;
        self
    }

    pub fn text(self, text: &str, face: Face) -> Self {
        self.linked(text, face, None)
    }

    /// Adds text, which belongs to the last word unless there is a space between them.
    pub fn linked(mut self, text: &str, face: Face, link: Option<&str>) -> Self {
        let parts = text.split(' ');
        for (k, part) in parts.enumerate() {
            if k > 0 {
                self.end_word(face, true);
            }
            if !part.is_empty() {
                self.add(part, face, link);
            }
        }
        self
    }

    fn add(&mut self, text: &str, face: Face, link: Option<&str>) {
        if !std::mem::replace(&mut self.is_open, true) {
            self.words.push(Word::default());
        }
        let face = face.with(text);
        let piece = Piece {
            text: text.into(),
            face,
            link: link.map(Into::into),
            width: face.width(text),
        };
        if let Some(word) = self.words.last_mut() {
            word.width += piece.width;
            word.pieces.push(piece);
        }
    }

    fn end_word(&mut self, face: Face, has_space: bool) {
        self.is_open = false;
        if let Some(word) = self.words.last_mut().filter(|_| has_space) {
            word.space = face.width(" ");
        }
    }

    /// Adds the address of a page as a link, without what every address has. It can be broken at its slashes, or elsewhere if
    /// it is very long.
    pub fn address(mut self, link: &str) -> Self {
        self.is_even = false;
        let short = short(link);
        let mut part = String::new();
        for letter in short.chars() {
            part.push(letter);
            let may_end = match letter {
                '/' => true,
                '-' | '_' | '?' | '=' | '&' => part.len() > LONG,
                _ => false,
            };
            if may_end {
                self.add(&std::mem::take(&mut part), Face::Sans, Some(link));
                self.end_word(Face::Sans, false);
            }
        }
        if !part.is_empty() {
            self.add(&part, Face::Sans, Some(link));
        }
        self
    }

    /// Which words are on each line, and the widths of the lines in ems.
    fn lines(&self, width: f32) -> Vec<(Range<usize>, f32)> {
        let fill = |width: f32| {
            let mut lines: Vec<(Range<usize>, f32)> = Vec::new();
            let mut space = 0.0;
            for (k, word) in self.words.iter().enumerate() {
                match lines.last_mut() {
                    Some((line, long)) if *long + space + word.width <= width => {
                        line.end = k + 1;
                        *long += space + word.width;
                    }
                    _ => lines.push((k..k + 1, word.width)),
                }
                space = word.space;
            }
            lines
        };
        let width = width / (self.size * POINT);
        let mut lines = fill(width);
        if lines.len() > 1 && self.is_even {
            for part in (50..100).rev() {
                let narrower = fill(width * part as f32 / 100.0);
                if narrower.len() > lines.len() {
                    break;
                }
                lines = narrower;
            }
        }
        lines
    }
}

/// An address without what every address has, and with the letters that it stands for.
pub(super) fn short(link: &str) -> String {
    let link = link.split_once("://").map_or(link, |(_, rest)| rest);
    let link = link.strip_prefix("www.").unwrap_or(link);
    let link = link.strip_suffix('/').unwrap_or(link);
    let mut bytes = Vec::new();
    let mut rest = link.as_bytes();
    while let [first, others @ ..] = rest {
        let code = others.get(..2).filter(|_| *first == b'%');
        let code = code.and_then(|code| u8::from_str_radix(str::from_utf8(code).ok()?, 16).ok());
        bytes.push(code.unwrap_or(*first));
        rest = &others[if code.is_some() { 2 } else { 0 }..];
    }
    let decoded = String::from_utf8(bytes).ok();
    let is_plain = |text: &String| !text.contains(char::is_whitespace) && can_write(text);
    decoded.filter(is_plain).unwrap_or_else(|| link.into())
}

/// A piece of a line.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Run {
    pub text: String,
    pub face: Face,
    pub link: Option<String>,
    /// The left end of its baseline, from the top of the text and its center.
    pub at: Point,
    pub width: f32,
    pub size: f32,
    pub is_soft: bool,
}

/// Paragraphs with the same center, one below the other.
#[derive(Debug, Clone, Default)]
pub(super) struct Block(pub Vec<Paragraph>);

impl Block {
    /// The width and the height if it may have this width, in millimeters. It is wider if a word is.
    pub fn size(&self, width: f32) -> [f32; 2] {
        let (mut widest, mut height) = (0.0_f32, 0.0);
        for (k, paragraph) in self.0.iter().enumerate() {
            let lines = paragraph.lines(width);
            let scale = paragraph.size * POINT;
            let longest = lines.iter().map(|(_, width)| *width).fold(0.0, f32::max);
            widest = widest.max(longest * scale);
            height += lines.len() as f32 * scale * paragraph.lead;
            height += if k > 0 { paragraph.gap } else { 0.0 };
        }
        [widest, height]
    }

    pub fn height(&self, width: f32) -> f32 {
        self.size(width)[1]
    }

    pub fn runs(&self, width: f32) -> Vec<Run> {
        let mut runs: Vec<Run> = Vec::new();
        let mut y = 0.0;
        for (k, paragraph) in self.0.iter().enumerate() {
            y += if k > 0 { paragraph.gap } else { 0.0 };
            let scale = paragraph.size * POINT;
            for (line, long) in paragraph.lines(width) {
                let mut x = -long * scale / 2.0;
                let base = y + scale * (paragraph.lead * 0.5 + 0.33);
                let first = runs.len();
                let mut space = 0.0;
                for word in &paragraph.words[line] {
                    for (k, piece) in word.pieces.iter().enumerate() {
                        let has_space = k == 0 && space > 0.0;
                        let last = runs[first..].last_mut();
                        let same =
                            last.filter(|last| last.face == piece.face && last.link == piece.link);
                        if let Some(last) = same {
                            last.text += if has_space { " " } else { "" };
                            last.text += &piece.text;
                            let end =
                                x + (piece.width + if has_space { space } else { 0.0 }) * scale;
                            last.width = end - last.at.x;
                            x = end;
                            continue;
                        }
                        x += if has_space { space * scale } else { 0.0 };
                        runs.push(Run {
                            text: piece.text.clone(),
                            face: piece.face,
                            link: piece.link.clone(),
                            at: Point::new(x, base),
                            width: piece.width * scale,
                            size: paragraph.size,
                            is_soft: paragraph.is_soft,
                        });
                        x += piece.width * scale;
                    }
                    space = word.space;
                }
                y += scale * paragraph.lead;
            }
        }
        runs
    }
}
