//! A page to lie or hang beside a finished picture: the birds stand on its upper edge, and below it are the whole plates and
//! paintings that the plants and the background come from, each with what is known about it.
//!
//! ```no_run
//! # use beaker_collage::{page::{Paper, Piece}, Credit};
//! # fn save(piece: Piece) -> anyhow::Result<()> {
//! let page = piece.page(Paper::A4);
//! std::fs::write("credits.pdf", page.pdf())?;
//! page.picture(0, 300.0).save("credits.png")?;
//! # Ok(())
//! # }
//! ```
//!
//! * [`words`] makes sentences of the [`Credit`]s. It leaves out what nobody knows, and never shows the name of a file.
//! * [`layout`] finds the places. The result is a list of pictures and lines of text, in millimeters.
//! * [`pdf`] and [`png`] draw the list.

mod layout;
mod letters;
mod pdf;
mod png;
#[cfg(test)]
mod tests;
mod words;

use image::{Rgb, RgbaImage};
use serde::{Deserialize, Serialize};

use crate::bird::{resized, Bird};
use crate::credit::Credit;
use crate::geometry::{Point, Rect};
use crate::ground::{from_lab, lab};
use crate::{Decoration, Design};
pub use letters::Face;
pub use pdf::ROOM;

/// A finished picture and what it was made of.
#[derive(Debug, Clone)]
pub struct Piece {
    pub picture: RgbaImage,
    /// Each bird that the picture shows, once.
    pub birds: Vec<Sitter>,
    /// The background and the decorations, each once.
    pub sheets: Vec<Sheet>,
    /// The font of the title in the picture.
    pub font: Option<Credit>,
    pub design: Option<Design>,
    pub is_print: bool,
    /// The picture is one moment of an animation.
    pub moves: bool,
    pub words: Words,
}

/// A bird as it was cut out, with what is known about it: its names, its pose and its joints.
#[derive(Debug, Clone)]
pub struct Sitter {
    pub bird: Bird,
    /// Birds with the same number come from the same photo.
    pub photo: usize,
    pub credit: Credit,
    /// The large bird of a [mosaic](crate::Pattern::Mosaic), which is made of the others.
    pub is_large: bool,
}

/// The source of a background or a decoration.
#[derive(Debug, Clone)]
pub struct Sheet {
    pub credit: Credit,
    /// The whole plate or painting. If a part of it is transparent, it isn't drawn as a sheet of paper.
    pub picture: RgbaImage,
    /// Whether birds sit on it.
    pub holds_birds: bool,
}

impl Sheet {
    /// The whole plates of the plants in a picture. Several cutouts can come from the same plate.
    /// The plants on which birds sit come first, so that the caption mentions them even if the plate occurs again.
    pub fn plates(
        decorations: &[Decoration],
        boughs: usize,
        load: impl Fn(usize, Decoration) -> anyhow::Result<RgbaImage>,
    ) -> anyhow::Result<Vec<Self>> {
        let mut sheets = Vec::new();
        for (k, &decoration) in decorations.iter().enumerate() {
            let credit = decoration.credit();
            if !sheets.iter().any(|sheet: &Self| sheet.credit == credit) {
                sheets.push(Self {
                    credit,
                    picture: load(k, decoration)?,
                    holds_birds: k < boughs,
                });
            }
        }
        Ok(sheets)
    }
}

/// What a person can choose about the text.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Words {
    /// By default, it says what is in the picture.
    pub title: Option<String>,
    /// A sentence below the title.
    pub note: Option<String>,
    /// Who took the photos whose photographer isn't known.
    pub name: Option<String>,
    /// White instead of a pale color that suits the picture.
    pub is_white: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Paper {
    #[default]
    A4,
    Letter,
}

impl Paper {
    pub const ALL: [Self; 2] = [Self::A4, Self::Letter];

    pub fn name(self) -> &'static str {
        match self {
            Self::A4 => "a4",
            Self::Letter => "letter",
        }
    }

    /// The height, compared with the width.
    pub fn ratio(self) -> f32 {
        let size = self.size();
        size.y / size.x
    }

    /// The width and the height in millimeters.
    fn size(self) -> Point {
        match self {
            Self::A4 => Point::new(210.0, 297.0),
            Self::Letter => Point::new(215.9, 279.4),
        }
    }
}

/// One or several pages, ready to be drawn.
pub struct Page<'a> {
    piece: &'a Piece,
    title: String,
    size: Point,
    colors: Colors,
    /// What is on each page, from back to front.
    sides: Vec<Vec<Item>>,
}

#[derive(Debug, Clone, PartialEq)]
enum Item {
    Picture(Source, Rect),
    Text(letters::Run),
}

/// Which picture of a [`Piece`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Source {
    Finished,
    Bird(usize),
    Sheet(usize),
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Colors {
    paper: [u8; 3],
    ink: [u8; 3],
    /// For small text.
    soft: [u8; 3],
}

impl Piece {
    pub fn page(&self, paper: Paper) -> Page<'_> {
        let size = paper.size();
        let words = words::Sayings::new(self);
        Page {
            piece: self,
            title: words.title(),
            size,
            colors: Colors::of(&self.picture, self.words.is_white),
            sides: layout::sides(self, &words, size),
        }
    }

    /// The title that the page has: the chosen one, or one that says what is in the picture.
    pub fn title(&self) -> String {
        words::Sayings::new(self).title()
    }

    fn source(&self, source: Source) -> &RgbaImage {
        match source {
            Source::Finished => &self.picture,
            Source::Bird(k) => &self.birds[k].bird.pixels,
            Source::Sheet(k) => &self.sheets[k].picture,
        }
    }
}

impl Page<'_> {
    /// How many pages there are. All birds of a collage have room on the first one, unless there are very many.
    pub fn count(&self) -> usize {
        self.sides.len()
    }

    /// The width and the height in inches.
    pub fn inches(&self) -> [f32; 2] {
        [self.size.x, self.size.y].map(|side| side / 25.4)
    }
}

impl Colors {
    /// The paper continues the upper part of the picture, because the birds stand there, and the ink has the same hue. If that
    /// part has many colors, the paper is almost gray.
    fn of(picture: &RgbaImage, is_white: bool) -> Self {
        const ACROSS: u32 = 120;
        /// A stronger color counts as much as this one.
        const STRONG: f32 = 18.0;
        let rows = (picture.height() / 10).max(1);
        let step = (picture.width() / ACROSS).max(1) as usize;
        let pixels = (0..rows).step_by(step).flat_map(|y| {
            let columns = (0..picture.width()).step_by(step);
            columns.map(move |x| picture.get_pixel(x, y).0)
        });
        let (mut sum, mut all) = (Point::default(), 0.0);
        for [r, g, b, alpha] in pixels {
            let [light, a, b] = lab([r, g, b]);
            if alpha > 128 && light < 98.5 {
                let color = Point::new(a, b);
                let color = color * (color.length().min(STRONG) / color.length().max(1e-3));
                sum += color;
                all += color.length();
            }
        }
        let agree = sum.length() / f32::max(all, 1e-3);
        let hue = sum.unit() * (2.0 * agree - 1.0).clamp(0.1, 1.0);
        let color = |light: f32, chroma: f32| from_lab([light, hue.x * chroma, hue.y * chroma]);
        Self {
            paper: if is_white { [255; 3] } else { color(93.0, 5.0) },
            ink: color(17.0, 8.0),
            soft: color(33.0, 9.0),
        }
    }
}

/// A picture with at most this many pixels per inch, for an area in millimeters.
fn fitted(picture: &RgbaImage, area: &Rect, density: f32) -> RgbaImage {
    let size = area.size() * (density / 25.4);
    let [width, height] = [size.x, size.y].map(|side| (side.round() as u32).max(1));
    match width < picture.width() {
        true => resized(picture, width, height),
        false => picture.clone(),
    }
}

/// Whether nothing of what is behind a picture can be seen.
fn is_opaque(picture: &RgbaImage) -> bool {
    picture.pixels().all(|pixel| pixel.0[3] == 255)
}

fn flat(picture: &RgbaImage) -> image::RgbImage {
    image::RgbImage::from_fn(picture.width(), picture.height(), |x, y| {
        let [r, g, b, _] = picture.get_pixel(x, y).0;
        Rgb([r, g, b])
    })
}
