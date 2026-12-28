//! What can be opened, and the ways to everything that is needed rarely.

use egui::Ui;

use super::{line, End, Sheet};
use crate::nav::Over;
use crate::recent;
use crate::view::{Action, Cx, Pick};

#[derive(Default)]
pub struct Menu {
    /// Whether somebody is about to remove the photos.
    #[cfg(target_arch = "wasm32")]
    is_removing: bool,
}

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
            #[cfg(target_arch = "wasm32")]
            self.own(ui, cx);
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
        for (title, note, over) in [
            ("Settings", "", Over::Settings),
            (
                "Work and failures",
                "What beaker is doing, and which photos it could not read",
                Over::Work,
            ),
        ] {
            if line(ui, title, note, End::Nothing) {
                cx.act(Action::Show(over));
            }
        }
        let count = crate::examples::list().len();
        let note = format!("Who took the {count} photos, and the fonts and models in beaker");
        if line(ui, "Sources and licenses", &note, End::Nothing) {
            cx.act(Action::Show(Over::Licenses));
        }
    }
}

#[cfg(target_arch = "wasm32")]
impl Menu {
    /// What this browser has of the owner's photos.
    fn own(&mut self, ui: &mut Ui, cx: &mut Cx) {
        use crate::widgets::Button;
        use beaker::watch::{grouped, megabytes};

        let own = crate::work::own();
        if !cx.has_examples && line(ui, "Look at the examples", "", End::Nothing) {
            cx.act(Action::Examples);
        }
        if own.paths.is_empty() {
            return;
        }
        let photos = beaker::count(own.paths.len(), "photo");
        if cx.has_examples && line(ui, "Go back to your photos", &photos, End::Nothing) {
            cx.act(Action::Open(own.paths.clone()));
        }
        let size = match megabytes(own.bytes) {
            0 => "less than 1".into(),
            size => grouped(size),
        };
        let mut note = format!(
            "This browser keeps {photos}, with their names and your ratings, in {size} MB. They are here when you \
             come back, also offline."
        );
        if own.without_original > 0 {
            let without = beaker::count(own.without_original, "photo");
            note += &format!(
                " There was no room for all of {without}, so only small pictures of them stay."
            );
        }
        if line(ui, "Remove from this device", &note, End::Nothing) {
            self.is_removing = true;
        }
        if self.is_removing {
            ui.add_space(8.0);
            super::say(
                ui,
                "Remove them, and the names and ratings you gave? The original files stay where they are.",
            );
            ui.horizontal(|ui| {
                if Button::new("Keep")
                    .fill(crate::style::field())
                    .show(ui)
                    .clicked()
                {
                    self.is_removing = false;
                }
                let button = Button::new("Remove").fill(crate::style::field());
                if button.color(crate::style::red()).show(ui).clicked() {
                    self.is_removing = false;
                    cx.act(Action::RemoveOwn);
                }
            });
            ui.add_space(8.0);
        }
    }
}
