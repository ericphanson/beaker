//! Copies photos to a folder, and writes stars to XMP files.

use beaker::count;
use egui::Ui;

use super::{line, quiet, End, Sheet};
use crate::collection::{photos_of, Fate, Item};
use crate::style::pencil;
use crate::view::{Action, Cx};

#[derive(Default)]
pub struct Save {
    /// What the view shows. The selection goes first.
    pub items: Vec<Item>,
}

impl Save {
    fn photos(&self, cx: &Cx) -> Vec<usize> {
        photos_of(cx.chosen(|| self.items.clone()))
    }
}

impl Sheet for Save {
    fn title(&self, cx: &Cx) -> String {
        let photos = self.photos(cx).len();
        let selected = if cx.collection.selection.is_empty() {
            ""
        } else {
            "selected "
        };
        format!("Save {}", count(photos, &format!("{selected}photo")))
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let photos = self.photos(cx);
        let fates = |photos: &[usize], is_all: bool| -> Vec<Fate> {
            let fates = photos.iter();
            let fates = fates.filter_map(|&photo| {
                let fate = cx.collection.fate(photo);
                // A photo without birds can be copied all the same.
                fate.or(is_all.then_some(Fate {
                    photo,
                    keep: false,
                    stars: None,
                    is_decided: false,
                }))
            });
            fates.collect()
        };
        let (all, rated) = (fates(&photos, true), fates(&photos, false));
        let kept = Vec::from_iter(rated.iter().filter(|fate| fate.keep).cloned());
        let copies = "Copies of the original files";
        let title = format!("Copy {}…", count(all.len(), "photo"));
        if !all.is_empty() && line(ui, &title, copies, End::Nothing) {
            cx.act(Action::Copy(all));
        }
        if !kept.is_empty() {
            let title = format!("Copy the {}…", count(kept.len(), "best shot"));
            let note = "Those that you keep, and what beaker suggests for the rest";
            if line(ui, &title, note, End::Nothing) {
                cx.act(Action::Copy(kept));
            }
        }
        let stars = rated.iter().filter(|fate| fate.stars.is_some()).count();
        if stars > 0 {
            let title = format!("Write stars for {}", count(stars, "photo"));
            let note =
                "Into XMP files beside the photos. Lightroom, darktable and digiKam read them";
            if line(ui, &title, note, End::Nothing) {
                cx.act(Action::WriteStars(rated));
            }
        }
        let own = cx.collection.unsaved_stars();
        if own > 0 {
            let title = format!("Write only your own ratings ({})", count(own, "photo"));
            if line(ui, &title, "In all of what is open", End::Nothing) {
                cx.act(Action::SaveStars);
            }
        }
        ui.add_space(12.0);
        quiet(ui, "Your photos themselves are never changed.", pencil());
    }
}
