//! The page with the credits of a collage. `sheets::credits` shows it.

use std::collections::BTreeSet;

use anyhow::{ensure, Context, Result};
use beaker::collage::credit::Credit;
use beaker::collage::page::{Paper, Piece, Sheet, Sitter, Words};
use beaker::collage::print::{self, Printed};
#[cfg(not(target_arch = "wasm32"))]
use beaker::collage::{Decoration, Scenery};
use beaker::collage::{Design, Names};
use beaker::species::Name;
use image::{DynamicImage, RgbaImage};
use serde::{Deserialize, Serialize};

use super::{in_the_middle, premultiplied, Studio, Told, PLANTS};
use crate::collage::{self, Plan};
use crate::examples;

/// What the page shows, and how.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Order {
    pub of: Box<Contents>,
    pub words: Words,
    pub paper: Paper,
    /// How many pixels the preview has from side to side.
    pub wide: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Contents {
    pub source: Source,
    pub sitters: Vec<Sitting>,
    /// A photo chosen from the collection as the background.
    pub background: Option<Credit>,
    pub moves: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Source {
    Collage {
        plan: Box<Plan>,
        /// Changes when a bird gets another cutout or its joints, or a plant its file.
        version: [u32; 4],
    },
    /// The same plan and size as for saving a picture.
    Scene { number: u64, size: [u32; 2] },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sitting {
    pub number: u32,
    /// Birds with the same number come from the same photo.
    pub photo: usize,
    pub name: Option<Name>,
    pub credit: Credit,
}

/// The first page in RGBA comes beside it, and after that the PDF.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Ready {
    /// Of the preview.
    pub size: [u32; 2],
    pub pages: usize,
    /// The title that the page has if nobody writes another one.
    pub title: String,
}

#[derive(Default)]
pub struct Work {
    /// It replaces the last one if that is not made yet.
    pub order: Option<(u64, Order)>,
    /// The last piece, because only the words change while somebody types.
    known: Option<(Box<Contents>, Piece)>,
    /// The bird in the last pattern that is made of the others.
    pub large: Option<usize>,
    /// The small pictures of whole plates and paintings, by the names of their parts.
    #[cfg(target_arch = "wasm32")]
    plates: std::collections::BTreeMap<String, Vec<u8>>,
}

impl Work {
    #[cfg(target_arch = "wasm32")]
    fn plate(&self, name: &str) -> Option<RgbaImage> {
        Some(examples::picture(self.plates.get(name)?)?.into_rgba8())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn plate(&self, name: &str) -> Option<RgbaImage> {
        let scenery = Scenery::ALL.iter().find(|one| one.name() == name);
        let decoration = || Decoration::ALL.iter().find(|one| one.name() == name);
        let plate = match scenery {
            Some(scenery) => scenery.plate(),
            None => decoration()?.plate(),
        };
        Some(examples::picture(plate)?.into_rgba8())
    }
}

impl Studio {
    /// The website has downloaded the small picture of a plate.
    #[cfg(target_arch = "wasm32")]
    pub fn lay_out(&mut self, name: String, file: Vec<u8>) {
        self.page.plates.insert(name, file);
    }

    /// The finished picture of a plan, and how it was printed.
    pub(super) fn finished(
        &mut self,
        plan: &Plan,
        is_wanted: &(dyn Fn() -> bool + Sync),
    ) -> Result<(DynamicImage, Option<Printed>)> {
        // As on the screen, although better cutouts may have come since.
        let stays = self.pictures.back().map(|(number, _)| (*number, false));
        let (scene, picture, _) = self.unprinted(plan, None, stays, is_wanted)?;
        let Some(how) = &plan.print else {
            return Ok((picture.into(), None));
        };
        let scene = scene.unwrap_or_else(|| in_the_middle(picture));
        let printed = print::print(&scene, how, &|_, _| is_wanted())?;
        Ok((printed.picture.clone().into(), Some(printed)))
    }

    /// Makes the page that was ordered last.
    pub(super) fn make_page(&mut self, is_wanted: &(dyn Fn() -> bool + Sync)) -> Option<Told> {
        let (number, order) = self.page.order.take()?;
        Some(match self.page_of(order, is_wanted) {
            Ok((ready, bytes)) => (super::Answer::Page(number, Ok(ready)), Some(bytes)),
            Err(error) => (super::Answer::Page(number, Err(format!("{error:#}"))), None),
        })
    }

    fn page_of(
        &mut self,
        order: Order,
        is_wanted: &(dyn Fn() -> bool + Sync),
    ) -> Result<(Ready, Vec<u8>)> {
        let Order {
            of,
            words,
            paper,
            wide,
        } = order;
        let known = self.page.known.take().filter(|(its, _)| *its == of);
        let mut piece = match known {
            Some((_, piece)) => piece,
            None => self.piece(&of, is_wanted)?,
        };
        let chosen = words.title.clone().filter(|title| !title.trim().is_empty());
        let usual = match &of.source {
            Source::Collage { plan, .. } if !plan.title.text.trim().is_empty() => {
                Some(plan.title.text.clone())
            }
            _ => None,
        };
        piece.words = Words {
            title: usual.clone(),
            ..words
        };
        let title = piece.title();
        piece.words.title = chosen.or(usual);
        let page = piece.page(paper);
        let density = wide as f32 / page.inches()[0];
        let picture = DynamicImage::from(page.picture(0, density)).into_rgba8();
        let ready = Ready {
            size: picture.dimensions().into(),
            pages: page.count(),
            title,
        };
        let mut bytes = premultiplied(picture);
        bytes.extend(page.pdf());
        self.page.known = Some((of, piece));
        Ok((ready, bytes))
    }

    fn piece(&mut self, of: &Contents, is_wanted: &(dyn Fn() -> bool + Sync)) -> Result<Piece> {
        let mut design = None;
        let mut font = None;
        let mut is_print = false;
        let mut own = None;
        let mut scenery = None;
        let (mut boughs, mut decorations, mut large) = (Vec::new(), Vec::new(), None);
        let (picture, shown) = match &of.source {
            Source::Scene { number, size } => {
                let set = self
                    .scene
                    .set(*number)
                    .context("the scene is no longer available")?;
                let (picture, moment) = self.of_scene(set, false)?.picture(*size);
                let scene = &set.scene;
                let visible = if of.moves {
                    scene.cast().collect::<BTreeSet<_>>()
                } else {
                    let size = picture.dimensions().into();
                    let places = scene.places_at(moment, &set.birds, &set.skins, size);
                    places.iter().map(|place| place.bird).collect()
                };
                let shown = visible.into_iter().map(|k| set.numbers[k]).collect();
                boughs.extend(scene.decorations().map(|one| (one, PLANTS + one as u32)));
                if set.photo.is_some() {
                    own = self
                        .whole_stage(set)
                        .map(|image| DynamicImage::from(image).into_rgba8());
                } else {
                    scenery = scene.stage.scenery;
                }
                (picture, shown)
            }
            Source::Collage { plan, .. } => {
                let (picture, _) = self.finished(plan, is_wanted)?;
                let shown: BTreeSet<u32> = match plan.design {
                    Design::Pattern(pattern) if pattern.is_from_photo() => {
                        plan.birds.iter().take(1).copied().collect()
                    }
                    Design::Pattern(_) => {
                        let shown = plan.birds.iter().filter(|bird| !self.unused.contains(bird));
                        let (numbers, _) = self.birds_of(plan);
                        large = self
                            .page
                            .large
                            .and_then(|large| numbers.get(large).copied());
                        shown.copied().collect()
                    }
                    Design::Layout(_) => {
                        let stays = self.pictures.back().map(|(number, _)| (*number, false));
                        let found = self.arranged(plan, 0, stays, is_wanted)?;
                        let plants = found.arrangement.setting.boughs.iter();
                        boughs.extend(
                            plants.map(|one| (one.decoration, PLANTS + one.decoration as u32)),
                        );
                        boughs.sort();
                        boughs.dedup();
                        let places = found.arrangement.places.iter();
                        let there =
                            BTreeSet::from_iter(places.map(|place| found.numbers[place.bird]));
                        let around = plan.decorations.iter().map(|(one, _)| one);
                        let around = around.filter(|one| there.contains(&one.number));
                        decorations.extend(around.map(|one| (one.what, one.number)));
                        there
                    }
                };
                design = Some(plan.design.clone());
                is_print = plan.print.is_some();
                if !plan.title.text.trim().is_empty() && matches!(plan.design, Design::Layout(_)) {
                    font = Some(plan.title.font.credit());
                }
                match plan.paper {
                    collage::Paper::Picture(one) => scenery = Some(one),
                    collage::Paper::Photo(number) => {
                        let found = self.own.as_ref().filter(|(photo, _)| *photo == number);
                        own = found.and_then(|(_, behind)| behind.pixels().cloned());
                    }
                    _ => {}
                }
                (picture.into_rgba8(), shown)
            }
        };
        let mut birds = Vec::new();
        for sitting in &of.sitters {
            let number = &sitting.number;
            let Some(member) = self.birds.get(number).filter(|_| shown.contains(number)) else {
                continue;
            };
            let mut bird = member.bird.clone();
            let name = sitting.name.as_ref().map(Names::from);
            bird.about.names = name.or(bird.about.names);
            birds.push(Sitter {
                bird,
                photo: sitting.photo,
                credit: sitting.credit.clone(),
                is_large: large == Some(*number),
            });
        }
        ensure!(!birds.is_empty(), "there are no birds");
        let count = boughs.len();
        boughs.extend(decorations);
        let plants = Vec::from_iter(boughs.iter().map(|(what, _)| *what));
        let mut sheets = Sheet::plates(&plants, count, |k, what| {
            let cutout = || Some(RgbaImage::clone(&self.birds.get(&boughs[k].1)?.bird.pixels));
            self.page
                .plate(what.name())
                .or_else(cutout)
                .context("the plant is missing")
        })?;
        if let Some(scenery) = scenery {
            let file = || Some(examples::picture(self.sceneries.get(&scenery)?)?.into_rgba8());
            let picture = self.page.plate(scenery.name()).or_else(file);
            sheets.push(Sheet {
                credit: scenery.credit(),
                picture: picture.context("the background is missing")?,
                holds_birds: false,
            });
        }
        if let Some(credit) = &of.background {
            sheets.push(Sheet {
                credit: credit.clone(),
                picture: own.context("the background photo is missing")?,
                holds_birds: false,
            });
        }
        Ok(Piece {
            picture,
            birds,
            sheets,
            font,
            design,
            is_print,
            moves: of.moves,
            words: Words::default(),
        })
    }
}
