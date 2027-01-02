//! Prepare the credits while the save sheet is open.

use std::sync::Arc;

use beaker::collage::credit::{Credit, Kind, Role};
use beaker::collage::page::Words;
use beaker::species::Name;
use egui::{ColorImage, Context, TextureHandle, TextureOptions, Ui};

use super::{is_saving, Collages, PAUSE};
use crate::collage::animation::FileKind;
use crate::collage::studio;
use crate::collage::studio::page::{Contents, Order, Ready, Sitting, Source};
use crate::collage::{Leaf, Paper};
use crate::examples;
use crate::sheets::credits::WIDEST;
use crate::view::Cx;

/// A page that is ready.
struct Made {
    picture: Option<TextureHandle>,
    file: Arc<Vec<u8>>,
    pages: usize,
    title: String,
}

#[derive(Default)]
pub struct Credits {
    /// The title and the sentence below it. They belong to one collage.
    words: [String; 2],
    /// Everything that a person can type, and since when it is so.
    typed: Option<([String; 3], f64)>,
    /// What was ordered last, and its number.
    ordered: Option<(u64, Order)>,
    /// Whether the last order is carried out.
    is_done: bool,
    /// Whether something else is wanted since then, so that the file of the last page is not offered.
    is_old: bool,
    /// The last page stays until the next one is there.
    page: Option<Made>,
    problem: Option<String>,
    #[cfg(target_arch = "wasm32")]
    files: files::Files,
}

impl Credits {
    pub fn write(&mut self, words: [String; 2]) {
        self.words = words;
        self.is_old = true;
    }

    pub fn take(
        &mut self,
        ctx: &Context,
        number: u64,
        result: Result<Ready, String>,
        bytes: Option<Vec<u8>>,
    ) {
        if self
            .ordered
            .as_ref()
            .is_none_or(|(last, _)| *last != number)
        {
            return;
        }
        self.is_done = true;
        self.problem = None;
        match result {
            Ok(Ready { size, pages, title }) => {
                let size = size.map(|side| side as usize);
                let mut pixels = bytes.unwrap_or_default();
                let file = pixels.split_off((4 * size[0] * size[1]).min(pixels.len()));
                let is_whole = pixels.len() == 4 * size[0] * size[1];
                let image = is_whole.then(|| ColorImage::from_rgba_premultiplied(size, &pixels));
                let picture =
                    image.map(|image| ctx.load_texture("credits", image, TextureOptions::LINEAR));
                self.page = Some(Made {
                    picture,
                    file: file.into(),
                    pages,
                    title,
                });
            }
            Err(problem) => (self.page, self.problem) = (None, Some(problem)),
        }
    }

    /// The studio was opened again.
    pub fn forget_studio(&mut self) {
        (self.ordered, self.is_done) = (None, false);
        #[cfg(target_arch = "wasm32")]
        {
            self.files = Default::default();
        }
    }
}

impl Collages {
    /// What `sheets::credits` shows.
    pub fn leaf(&self) -> Leaf {
        let Credits {
            words,
            page,
            problem,
            is_done,
            is_old,
            ordered,
            ..
        } = &self.credits;
        let page = page.as_ref();
        let is_own = |sitting: &Sitting| sitting.credit.author.is_none();
        let has_own = |(_, order): &(u64, Order)| order.of.sitters.iter().any(is_own);
        Leaf {
            words: words.clone(),
            title: page.map(|page| page.title.clone()).unwrap_or_default(),
            picture: page.and_then(|page| page.picture.clone()),
            file: page
                .filter(|_| *is_done && !is_old)
                .map(|page| page.file.clone()),
            pages: page.map_or(1, |page| page.pages),
            has_own: ordered.as_ref().is_some_and(has_own),
            problem: problem
                .clone()
                .or(self.gives_up().then(|| super::STOPPED.into())),
            name: format!("{}-credits.pdf", self.file_name(self.kind())),
        }
    }

    /// The studio says that it could not make the last page that was ordered.
    #[cfg(test)]
    pub fn fail_page(&mut self, ctx: &Context) {
        let ordered = self.credits.ordered.as_ref();
        let number = ordered.expect("a page was ordered").0;
        self.credits
            .take(ctx, number, Err("no memory".into()), None);
    }

    /// Whether the page is there as it is wanted now, or why there is none.
    pub(super) fn has_page(&self) -> bool {
        self.credits.is_done && !self.credits.is_old
    }

    /// Orders the page if its sheet is open and something has changed.
    pub(super) fn make_page(&mut self, ui: &Ui, cx: &Cx) {
        if !is_saving(cx) {
            return;
        }
        self.credits.is_old = true;
        let Some(live) = &self.live else { return };
        let scene = self.scenes.planned_scene();
        let (source, birds, paper) = if self.kind().has_ground() {
            let Some(plan) = scene else { return };
            let source = Source::Scene {
                number: plan.number,
                size: self.size,
            };
            let paper = self
                .choice
                .background
                .map(Paper::Photo)
                .or_else(|| plan.scenery.map(Paper::Picture))
                .unwrap_or_default();
            (
                source,
                plan.birds.iter().map(|(bird, _)| *bird).collect(),
                paper,
            )
        } else {
            let Some((.., asked)) = &self.ordered else {
                return;
            };
            let plan = &asked.plan;
            let waits = self
                .cast
                .without_joints(&self.in_place(), &self.choice.wanted);
            if !self.original.has_all(plan, plan.size)
                || self.waits_for_files(plan)
                || !waits.is_empty()
            {
                return;
            }
            let source = Source::Collage {
                plan: Box::new(plan.clone()),
                version: [
                    asked.cut as u32,
                    asked.fits,
                    self.cast.joints,
                    asked.planted,
                ],
            };
            (source, plan.birds.clone(), plan.paper)
        };
        let settings = &cx.settings.credits;
        let [title, note] = &self.credits.words;
        let typed = [title, note, &settings.name].map(Clone::clone);
        let time = ui.input(|input| input.time);
        let known = self.credits.typed.take();
        let known = known.filter(|(known, _)| *known == typed);
        let (typed, since) = known.unwrap_or((typed, time));
        let [title, note, name] = typed.clone().map(Some);
        self.credits.typed = Some((typed, since));
        let credit = |number| {
            let photo = &cx.collection.photos[self.cast.item(number).photo];
            let example = examples::at(&photo.source.path).filter(|_| cx.has_examples);
            example.map_or_else(|| Credit::of(Role::Photo, ""), examples::Example::credit)
        };
        let sitting = |bird: &u32| {
            let item = self.cast.item(*bird);
            Sitting {
                number: *bird,
                photo: item.photo,
                name: cx.collection.name(item).1.map(|name| Name {
                    probability: 1.0,
                    ..name.clone()
                }),
                credit: credit(*bird),
            }
        };
        let order = Order {
            of: Box::new(Contents {
                source,
                sitters: birds.iter().map(sitting).collect(),
                background: match paper {
                    Paper::Photo(number) => Some(Credit {
                        role: Role::Background,
                        kind: Some(Kind::Photo),
                        ..credit(number)
                    }),
                    _ => None,
                },
                moves: self.output() != FileKind::Picture,
            }),
            words: Words {
                title,
                note,
                name,
                is_white: settings.is_white,
            },
            paper: settings.paper(),
            wide: (WIDEST * ui.pixels_per_point().min(3.0)) as u32,
        };
        let last = self.credits.ordered.as_ref();
        self.credits.is_old = last.is_none_or(|(_, last)| *last != order);
        if !self.credits.is_old {
            return;
        }
        let rest = since + PAUSE - time;
        if last.is_some_and(|(_, last)| last.words != order.words) && rest > 0.0 {
            let rest = std::time::Duration::from_secs_f64(rest);
            return ui.ctx().request_repaint_after(rest);
        }
        #[cfg(target_arch = "wasm32")]
        {
            let plants = match scene.filter(|_| self.kind().has_ground()) {
                Some(scene) => scene.plants.clone(),
                None => self.needed(),
            };
            if !self.credits.files.bring(live, &plants, paper) {
                return;
            }
        }
        if last.is_none_or(|(_, last)| last.of != order.of) {
            self.credits.page = None;
            self.credits.problem = None;
        }
        let number = last.map_or(0, |(number, _)| *number) + 1;
        live.order(studio::Order::Page(number, order.clone().into()));
        self.credits.ordered = Some((number, order));
        (self.credits.is_done, self.credits.is_old) = (false, false);
    }
}

/// What a website downloads for the page: its fonts, and small pictures of whole plates and paintings.
#[cfg(target_arch = "wasm32")]
mod files {
    use std::collections::BTreeSet;

    use beaker::collage::page::Face;
    use beaker::collage::Decoration;

    use crate::collage::studio::Desk;
    use crate::collage::Paper;
    use crate::web::{background, font, is_missing};

    /// Those that the studio has.
    #[derive(Default)]
    pub struct Files(BTreeSet<&'static str>);

    impl Files {
        /// Asks for those that the page needs and gives them to the studio. Returns whether all are there. Whatever cannot be
        /// downloaded is replaced.
        pub fn bring(&mut self, desk: &Desk, decorations: &[Decoration], paper: Paper) -> bool {
            let mut has_all = true;
            for face in Face::ALL {
                let Some(name) = face.file_name().filter(|name| !self.0.contains(name)) else {
                    continue;
                };
                match font(name) {
                    Some(file) => {
                        desk.install_letters(face, &file);
                        self.0.insert(name);
                    }
                    None => has_all &= is_missing(name),
                }
            }
            let plates = decorations.iter().map(|one| one.name());
            let painting = match paper {
                Paper::Picture(scenery) => Some(scenery.name()),
                _ => None,
            };
            for name in plates.chain(painting) {
                if self.0.contains(name) {
                    continue;
                }
                let path = format!("plates/{name}");
                match background(&path) {
                    Some(file) => {
                        desk.lay_out(name, &file);
                        self.0.insert(name);
                    }
                    None => has_all &= is_missing(&path),
                }
            }
            has_all
        }
    }
}
