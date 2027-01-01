//! What is written above or below the birds.

use serde::{Deserialize, Serialize};

use crate::text::Line;
use crate::typeface::Typeface;

/// The height of a line of the usual size, as a fraction of the shorter side of the picture, and how large its letters are.
const HEIGHT: f32 = 0.11;
const LETTERS: f32 = 0.52;
/// Where the letters stand in the line.
const BASELINE: f32 = 0.68;
/// The part of the width that a title can take.
pub(crate) const WIDE: f32 = 0.9;
/// From one line to the next, in sizes of the letters.
const LEADING: f32 = 1.12;
/// The part of the height that is left for the birds.
const BIRDS: f32 = 0.55;
const MOST_LINES: usize = 3;
/// Words beyond these stay on the last line.
const MOST_WORDS: usize = 12;

/// Where a title is.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Spot {
    #[default]
    Top,
    TopLeft,
    TopRight,
    Bottom,
    BottomLeft,
    BottomRight,
}

impl Spot {
    pub const ALL: [Self; 6] = [
        Self::TopLeft,
        Self::Top,
        Self::TopRight,
        Self::BottomLeft,
        Self::Bottom,
        Self::BottomRight,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Top => "top",
            Self::TopLeft => "top-left",
            Self::TopRight => "top-right",
            Self::Bottom => "bottom",
            Self::BottomLeft => "bottom-left",
            Self::BottomRight => "bottom-right",
        }
    }

    pub fn is_below(self) -> bool {
        matches!(self, Self::Bottom | Self::BottomLeft | Self::BottomRight)
    }

    /// From 0 at the left to 1 at the right.
    pub(crate) fn along(self) -> f32 {
        match self {
            Self::TopLeft | Self::BottomLeft => 0.0,
            Self::Top | Self::Bottom => 0.5,
            Self::TopRight | Self::BottomRight => 1.0,
        }
    }
}

/// What is around letters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Edge {
    /// Nothing on paper. On a picture, what is around the letters is a little lighter or darker.
    #[default]
    Auto,
    Outline,
    Shadow,
}

impl Edge {
    pub const ALL: [Self; 3] = [Self::Auto, Self::Outline, Self::Shadow];

    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Outline => "outline",
            Self::Shadow => "shadow",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Title {
    pub text: String,
    pub font: Typeface,
    /// Compared with the usual size. A large title can have several lines, and a long one is smaller if it has to be.
    pub size: f32,
    /// By default, one that can be read on the background.
    pub color: Option<[u8; 3]>,
    pub spot: Spot,
    pub edge: Edge,
}

impl Default for Title {
    fn default() -> Self {
        Self {
            text: String::new(),
            font: Typeface::default(),
            size: 1.0,
            color: None,
            spot: Spot::default(),
            edge: Edge::default(),
        }
    }
}

/// A title for a picture of some size.
#[derive(Debug, Clone, Default)]
pub(crate) struct Set {
    pub lines: Vec<String>,
    /// The size of the letters, in pixels.
    pub letters: f32,
    /// The height of the title, in whole pixels.
    pub room: f32,
}

impl Set {
    /// The baselines of the lines, from the upper end of the title.
    pub fn baselines(&self) -> impl Iterator<Item = f32> + use<> {
        let count = self.lines.len();
        let line = self.room * high(1, 1.0) / high(count.max(1), 1.0);
        let letters = self.letters;
        (0..count).map(move |k| BASELINE * line + k as f32 * LEADING * letters)
    }
}

/// The height of so many lines with letters of this size.
fn high(lines: usize, letters: f32) -> f32 {
    letters * (1.0 / LETTERS + (lines - 1) as f32 * LEADING)
}

impl Title {
    /// How much of the height of a picture of this size the title takes, in pixels.
    pub fn room(&self, size: [u32; 2]) -> f32 {
        self.set(size).room
    }

    pub(crate) fn set(&self, size: [u32; 2]) -> Set {
        let usual = self.usual(size, 1.0);
        let size = size.map(|side| side as f32);
        if self.text.trim().is_empty() {
            return Set::default();
        }
        let mut best = self.set_in(vec![self.text.clone()], size, usual);
        let words = Vec::from_iter(self.text.split_whitespace());
        let most = if self.size > 1.0 { MOST_LINES } else { 1 };
        for count in 2..=most.min(words.len()) {
            // What has enough room on fewer lines stays there.
            let set = self.set_in(broken(&words, count), size, usual);
            if set.letters > 1.01 * best.letters {
                best = set;
            }
        }
        best
    }

    /// The height of a line of the usual size in a picture of this size that was enlarged so many times.
    pub(crate) fn usual(&self, size: [u32; 2], times: f32) -> f32 {
        let all = (HEIGHT * size[0].min(size[1]) as f32).round();
        (all * times).round().max(1.0)
    }

    /// The same lines in a picture of another size, in which a line has this height if the title has the usual size.
    pub(crate) fn set_in(&self, lines: Vec<String>, [width, height]: [f32; 2], usual: f32) -> Set {
        let widths = lines.iter().map(|line| Line::new(line, self.font).width);
        let longest = self.font.fit() * widths.fold(0.1, f32::max);
        let wanted = LETTERS * usual * self.size;
        let most = (1.0 - BIRDS) * height / high(lines.len(), 1.0);
        let letters = wanted.min(WIDE * width / longest).min(most);
        // With the usual size, the birds stay where they are however long the title is.
        let room = match self.size {
            1.0 => usual,
            _ => high(lines.len(), letters).round(),
        };
        Set {
            lines,
            letters,
            room: room.max(1.0),
        }
    }
}

/// The words in so many lines, of which the longest has as few letters as possible.
fn broken(words: &[&str], count: usize) -> Vec<String> {
    let breaks = words.len().min(MOST_WORDS) - 1;
    let ways = (0..1_u32 << breaks).filter(|way| way.count_ones() as usize + 1 == count);
    let lines = ways.map(|way| {
        let mut lines = vec![String::new()];
        for (k, word) in words.iter().enumerate() {
            let line = lines.last_mut().expect("there is a line");
            line.push_str(word);
            if k < breaks && way >> k & 1 == 1 {
                lines.push(String::new());
            } else if k + 1 < words.len() {
                line.push(' ');
            }
        }
        lines
    });
    let longest = |lines: &Vec<String>| lines.iter().map(|line| line.chars().count()).max();
    lines.min_by_key(longest).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: [u32; 2] = [2400, 3000];

    fn title(text: &str, size: f32) -> Title {
        Title {
            text: text.into(),
            size,
            ..Title::default()
        }
    }

    #[test]
    fn a_large_title_has_several_lines_if_it_needs_them() {
        let text = "Birds of Lake Constance 2026";
        let count = |size: f32| title(text, size).set(SIZE).lines.len();
        assert_eq!([0.5, 1.0, 1.6, 2.4].map(count), [1, 1, 2, 2]);
        let long = "All the birds of Lake Constance and the Rhine in 2026";
        assert_eq!(title(long, 2.4).set(SIZE).lines.len(), 3);
        assert_eq!(title("Herons", 2.4).set(SIZE).lines, ["Herons"]);
        let lines = title(text, 1.6).set(SIZE).lines;
        assert_eq!(lines, ["Birds of Lake", "Constance 2026"]);
        let sizes = [0.5, 1.0, 1.6, 2.4].map(|size| title(text, size).set(SIZE).letters);
        assert!(sizes.is_sorted(), "{sizes:?}");
    }

    #[test]
    fn a_title_leaves_room_for_the_birds() {
        assert_eq!(title("  ", 1.0).room(SIZE), 0.0);
        assert_eq!(title("Heron", 1.0).room(SIZE), 264.0);
        for font in Typeface::ALL {
            let title = Title {
                font: *font,
                ..title(&"Birds and more birds ".repeat(5), 3.0)
            };
            for size in [[3600, 1200], [1440, 2560], [400, 400]] {
                let set = title.set(size);
                assert!(set.room <= 0.5 * size[1] as f32, "{font:?} {size:?}");
                let widths = set.lines.iter().map(|line| Line::new(line, *font).width);
                let wide = widths.fold(0.0, f32::max) * set.letters * font.fit();
                assert!(wide <= 0.91 * size[0] as f32, "{font:?} {size:?}");
            }
        }
    }
}
