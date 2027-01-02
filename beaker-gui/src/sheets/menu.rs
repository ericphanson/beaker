//! What can be opened, and the ways to everything that is needed rarely.

use egui::Ui;

use super::{line, End, Sheet};
use crate::nav::Over;
use crate::recent;
use crate::view::{Action, Cx, Pick};

#[derive(Default)]
pub struct Menu;

const IS_WEB: bool = cfg!(target_arch = "wasm32");

impl Sheet for Menu {
    fn title(&self, cx: &Cx) -> String {
        cx.name.into()
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        if IS_WEB {
            let note = "They stay on this device.";
            if line(ui, "Add photos", note, End::Nothing) {
                cx.act(Action::Ask(Pick::Files));
            }
            if crate::work::can_pick_folders() && line(ui, "Add a folder", "", End::Nothing) {
                cx.act(Action::Ask(Pick::Folder));
            }
        } else {
            if line(ui, "Open a folder…", "", End::Nothing) {
                cx.act(Action::Ask(Pick::Folder));
            }
            if line(ui, "Open photos…", "", End::Nothing) {
                cx.act(Action::Ask(Pick::Files));
            }
            // The first one is open now.
            for paths in cx.recent.items().iter().skip(1).take(8) {
                if line(ui, &recent::title(paths), "Opened before", End::Nothing) {
                    cx.act(Action::Open(paths.clone()));
                }
            }
        }
        if !cx.has_examples && !cx.collection.photos.is_empty() {
            let photos = beaker::count(cx.collection.photos.len(), "photo");
            let note = match IS_WEB {
                true => format!("Forgets {photos} here. The files stay where they are"),
                false => format!("Closes {photos}. The files stay as they are"),
            };
            if line(ui, "Start over", &note, End::Nothing) {
                cx.act(Action::Close);
                cx.act(Action::StartOver);
            }
        }
        for (title, note, over) in [
            (
                "The Great Tree",
                "Grow a tree for the birds in your collage",
                Over::Tree,
            ),
            ("Settings", "", Over::Settings),
            (
                "Work and failures",
                "What beaker is doing, and which photos it could not read",
                Over::Work,
            ),
            (
                "How it works",
                "What happens to your photos, and what the models do",
                Over::How,
            ),
            (
                "Sources and licenses",
                "Example photos, fonts and models",
                Over::Licenses,
            ),
        ] {
            if line(ui, title, note, End::Nothing) {
                cx.act(Action::Show(over));
            }
        }
    }
}
