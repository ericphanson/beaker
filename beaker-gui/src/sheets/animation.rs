//! What kind of file an animation is saved as.

use egui::Ui;

use super::{choice, quiet, Sheet};
use crate::collage::animation::{self, FileKind};
use crate::collage::Make;
use crate::style::{ink, pencil};
use crate::view::{Action, Cx, Verb};
use crate::widgets::{self, Look};

#[derive(Default)]
pub struct Save {
    /// What the file is called without its ending. `None` while there is nothing to save.
    pub name: Option<String>,
    kind: FileKind,
}

impl Sheet for Save {
    fn title(&self, _: &Cx) -> String {
        "Save the animation".into()
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let chosen = FileKind::ALL.iter().position(|kind| *kind == self.kind);
        if let Some(k) = choice(
            ui,
            "",
            &FileKind::ALL.map(FileKind::title),
            chosen.unwrap_or(0),
        ) {
            self.kind = FileKind::ALL[k];
        }
        ui.add_space(10.0);
        let note = match self.kind {
            FileKind::Gif => "A film that every program can show. It has 256 colors.",
            FileKind::Script => "For your own website. A browser draws the birds on a canvas, so they move smoothly, and the file is much smaller than a GIF. Put it beside your page, and this line where the animation should be:",
            FileKind::Page => "The same as the script, as a small page of its own. Open it in a browser, or put it on a website as it is.",
        };
        quiet(ui, note, pencil());
        if let (FileKind::Script, Some(name)) = (self.kind, &self.name) {
            let tag = format!("<script src=\"{name}.{}\"></script>", self.kind.extension());
            ui.add_space(8.0);
            quiet(ui, &tag, ink());
            ui.add_space(4.0);
            if widgets::link(ui, "Copy this line").clicked() {
                cx.act(Action::CopyText(tag));
            }
        }
    }

    /// That of the script, which has the longest text.
    fn fixed(&self, width: f32) -> Option<f32> {
        Some(170.0 + 26_000.0 / width)
    }

    fn foot(&self, _: &Cx) -> Vec<Verb> {
        let make = Action::Make(Make::Animate(animation::Make::File(self.kind)));
        let look = if self.name.is_some() {
            Look::Main
        } else {
            Look::Off
        };
        vec![Verb::new(format!("Make the {}", self.kind.noun()), make).look(look)]
    }
}
