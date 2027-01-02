//! The page beside a collage, which names its parts

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use beaker::collage::credit::Role;
use beaker::collage::joints::Joints;
use beaker::collage::page::{Piece, Sheet, Sitter, Words};
use beaker::collage::{About, Backdrop, Bird, Credit, Decoration, Design, Names, Point};
use beaker::mark::may_replace;
use beaker::outputs::{self, marked_pdf, save_bytes};
use beaker::photo::name_of;
use beaker::record::Record;
use image::RgbaImage;

use super::cast::Told;
use crate::cli::{Background, Collage};

/// Pixels per inch of a page in PNG.
const DENSITY: f32 = 300.0;

/// What only the page needs to know about a bird. It is kept apart, so that the collage is the same with and without a page.
#[derive(Default)]
pub struct Aside {
    names: Option<Names>,
    joints: Option<Joints>,
    /// The joints are on a cutout with this many pixels from side to side.
    width: u32,
}

/// What was known about the birds of a photo before the page needed more.
#[derive(Clone, Copy)]
pub struct Before {
    has_names: bool,
    has_joints: bool,
}

impl Before {
    /// `has_names`: the collage itself needs the names.
    pub fn of(record: &Record, has_names: bool) -> Self {
        let birds = record.birds();
        Self {
            has_names: has_names || birds.iter().any(|bird| bird.species.is_some()),
            has_joints: birds.iter().any(|bird| bird.joints.is_some()),
        }
    }

    pub fn set_aside(self, bird: &mut Bird) -> Aside {
        let About { names, joints, .. } = &mut bird.about;
        Aside {
            names: if self.has_names { None } else { names.take() },
            joints: if self.has_joints { None } else { joints.take() },
            width: bird.pixels.width(),
        }
    }
}

impl Aside {
    fn back_to(&self, bird: &Bird) -> Bird {
        let mut bird = bird.clone();
        let scale = bird.pixels.width() as f32 / self.width.max(1) as f32;
        let joints = self
            .joints
            .map(|joints| joints.moved(|at: Point| at * scale));
        bird.about.joints = joints.or(bird.about.joints);
        bird.about.names = self.names.clone().or(bird.about.names);
        bird
    }
}

/// A finished collage, and what the page needs of it.
pub struct Finished<'a> {
    pub picture: RgbaImage,
    pub birds: &'a [Bird],
    pub asides: &'a [Aside],
    pub photos: &'a [Told],
    /// Positions of the birds that it shows, and of the one that is made of others.
    pub shown: Vec<usize>,
    pub large: Option<usize>,
    pub design: Option<Design>,
    pub backdrop: Option<&'a Backdrop>,
    pub decorations: &'a [Decoration],
    /// How many of the decorations birds sit on. They come first.
    pub boughs: usize,
    /// It is an animation, and this is one moment of it.
    pub moves: bool,
}

impl Finished<'_> {
    pub fn save(self, args: &Collage, to: &Path) -> Result<Vec<String>> {
        let piece = self.piece(args)?;
        let page = piece.page(args.page.credits_paper);
        if to
            .extension()
            .is_some_and(|end| end.eq_ignore_ascii_case("pdf"))
        {
            save_bytes(to, &marked_pdf(page.pdf()), may_replace)?;
            return Ok(vec![name_of(to)]);
        }
        let pictures = (0..page.count()).map(|number| {
            let to = match number {
                0 => to.into(),
                _ => numbered(to, number + 1),
            };
            let picture = page.picture(number, DENSITY).into();
            outputs::save(&to, &picture, None, may_replace)?;
            Ok(name_of(&to))
        });
        pictures.collect()
    }

    fn piece(self, args: &Collage) -> Result<Piece> {
        let sitter = |k: usize| {
            let photo = self
                .photos
                .iter()
                .position(|photo| photo.birds.contains(&k));
            let photo = photo.context("each bird is from a photo")?;
            let record = &self.photos[photo].record;
            let unknown = || Credit::of(Role::Photo, record.photo.clone());
            anyhow::Ok(Sitter {
                bird: self.asides[k].back_to(&self.birds[k]),
                photo,
                credit: record.credit.clone().unwrap_or_else(unknown),
                is_large: self.large == Some(k),
            })
        };
        let birds = self
            .shown
            .iter()
            .map(|k| sitter(*k))
            .collect::<Result<_>>()?;
        let mut sheets = Vec::new();
        for (k, decoration) in self.decorations.iter().enumerate() {
            let credit = decoration.credit();
            if sheets.iter().any(|sheet: &Sheet| sheet.credit == credit) {
                continue;
            }
            sheets.push(Sheet {
                credit,
                picture: image::load_from_memory(decoration.plate())?.into_rgba8(),
                holds_birds: k < self.boughs,
            });
        }
        let title = args.title.title();
        let plate = match &args.background {
            Background::Scenery(scenery) => Some(scenery.plate()),
            _ => None,
        };
        let plate = plate.map(image::load_from_memory).transpose()?;
        let plate = plate.map(|plate| plate.into_rgba8());
        let whole = plate.or_else(|| self.backdrop?.pixels().cloned());
        let credit = super::collage::behind(&args.background);
        sheets.extend(whole.zip(credit).map(|(picture, credit)| Sheet {
            credit,
            picture,
            holds_birds: false,
        }));
        let page = &args.page;
        Ok(Piece {
            picture: self.picture,
            birds,
            sheets,
            font: title.as_ref().map(|title| title.font.credit()),
            design: self.design,
            is_print: args.print.is_some(),
            moves: self.moves,
            words: Words {
                title: page.credits_title.clone().or(title.map(|title| title.text)),
                note: page.credits_note.clone(),
                name: page.credits_name.clone(),
                is_white: page.credits_white,
            },
        })
    }
}

/// The name of a further page: `credits-2.png`.
fn numbered(file: &Path, number: usize) -> PathBuf {
    let [stem, end] = [file.file_stem(), file.extension()]
        .map(|part| part.unwrap_or_default().to_string_lossy().into_owned());
    file.with_file_name(format!("{stem}-{number}.{end}"))
}
