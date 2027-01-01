//! The fonts of titles and words. On the website, each of them is a file of its own, which is downloaded when somebody
//! chooses it or sees it in the list. `Fonts` waits for the files and gives them to the studios and to egui.

use beaker::collage::Typeface;
use egui::epaint::text::{FontInsert, FontPriority, InsertFontFamily};
use egui::{Context, FontData, FontFamily, FontId};

use super::piece::Place;
use crate::collage::studio::Desk;

// Returns nothing until the file is there.
#[cfg(target_arch = "wasm32")]
use crate::web::{font, is_missing};

#[cfg(not(target_arch = "wasm32"))]
fn font(name: &str) -> Option<Vec<u8>> {
    let font = Typeface::ALL.iter().find(|font| font.name() == name)?;
    Some(font.file().to_vec())
}
#[cfg(not(target_arch = "wasm32"))]
fn is_missing(_: &str) -> bool {
    false
}

#[derive(Default)]
pub struct Fonts {
    files: Vec<(Typeface, Vec<u8>)>,
    /// Those that the collage needs, and since when.
    wanted: Vec<(Typeface, f64)>,
    /// What each studio has.
    are_there: [Vec<Typeface>; 2],
}

/// Studios always have these.
fn is_usual(font: Typeface) -> bool {
    matches!(font, Typeface::Book | Typeface::Sign)
}

impl Fonts {
    fn file(&self, face: Typeface) -> Option<&Vec<u8>> {
        let mut files = self.files.iter();
        files.find_map(|(font, file)| (*font == face).then_some(file))
    }

    /// Asks for a file that is not there yet.
    fn ask(&mut self, face: Typeface) {
        if self.file(face).is_none() {
            self.files
                .extend(font(face.name()).map(|file| (face, file)));
        }
    }

    /// Asks for the files that the collage needs.
    pub fn look(&mut self, needed: &[Typeface], time: f64) {
        self.wanted.retain(|(font, _)| needed.contains(font));
        for &font in needed.iter().filter(|font| !is_usual(**font)) {
            if self.wanted.iter().all(|(wanted, _)| *wanted != font) {
                self.wanted.push((font, time));
            }
            self.ask(font);
        }
    }

    /// Those that the collage has to do without so far, and since when.
    pub fn waiting(&self) -> Vec<(Typeface, f64)> {
        let mut waiting = self.wanted.clone();
        waiting.retain(|(font, _)| self.file(*font).is_none());
        waiting
    }

    /// Whether the last download has failed. It is tried again a few seconds later.
    pub fn is_missing(&self) -> bool {
        let waiting = self.waiting();
        waiting.iter().any(|(font, _)| is_missing(font.name()))
    }

    /// Before a studio makes a picture: gives it the files that it needs.
    pub fn bring(&mut self, desk: &Desk, place: Place) {
        for (font, _) in &self.wanted {
            let Some(file) = self.file(*font) else {
                continue;
            };
            if !self.are_there[place as usize].contains(font) {
                desk.install(*font, file);
                self.are_there[place as usize].push(*font);
            }
        }
    }

    /// The studios were opened again.
    pub fn forget_studios(&mut self) {
        self.are_there = Default::default();
    }

    /// For text of this size on the page, as soon as the file is there.
    pub fn shown(&mut self, ctx: &Context, face: Typeface, size: f32) -> Option<FontId> {
        let name = format!("Title, {}", face.name());
        let family = FontFamily::Name(name.as_str().into());
        // New letters for the page replace all its fonts, also these.
        if ctx.fonts(|fonts| fonts.definitions().families.contains_key(&family)) {
            return Some(FontId::new(size, family));
        }
        self.ask(face);
        let data = FontData::from_owned(self.file(face)?.clone());
        let priority = FontPriority::Highest;
        ctx.add_font(FontInsert::new(
            &name,
            data,
            vec![InsertFontFamily { family, priority }],
        ));
        ctx.request_repaint();
        None
    }
}
