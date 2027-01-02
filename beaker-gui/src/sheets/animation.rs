//! What kind of file a scene or an animation is saved as.

use egui::Ui;

use super::{choice, quiet, Sheet};
use crate::collage::animation::{self, FileKind};
use crate::collage::Make;
use crate::style::{ink, pencil};
use crate::view::{Action, Cx, Verb};
use crate::widgets::{self, Look};

#[derive(Default)]
pub struct Save {
    /// What the file is called without its ending, or `None` while there is nothing to save, and which kinds there are.
    pub offer: (Option<String>, &'static [FileKind]),
    /// The one that somebody has chosen last.
    kind: FileKind,
}

impl Save {
    fn kind(&self) -> FileKind {
        let kinds = self.offer.1;
        let is_there = kinds.contains(&self.kind);
        let first = kinds.first().copied().unwrap_or_default();
        if is_there {
            self.kind
        } else {
            first
        }
    }
}

impl Sheet for Save {
    fn title(&self, _: &Cx) -> String {
        match self.offer.1 {
            [FileKind::Picture] => "Save the picture".into(),
            _ => "Save the animation".into(),
        }
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let (kind, kinds) = (self.kind(), self.offer.1);
        if kinds.len() > 1 {
            let names = Vec::from_iter(kinds.iter().map(|kind| kind.title()));
            let chosen = kinds.iter().position(|one| *one == kind);
            if let Some(k) = choice(ui, "", &names, chosen.unwrap_or(0)) {
                self.kind = kinds[k];
            }
            ui.add_space(10.0);
        }
        let note = match kind {
            FileKind::Picture => "The moment in which the birds can be seen best.",
            FileKind::Gif => "A film that every program can show. It has 256 colors.",
            FileKind::Script => "For your own website. A browser draws the birds on a canvas, so they move smoothly, and the file is much smaller than a GIF. Put it beside your page, and this line where the animation should be:",
            FileKind::Page => "The same as the script, as a small page of its own. Open it in a browser, or put it on a website as it is.",
        };
        quiet(ui, note, pencil());
        if let (FileKind::Script, Some(name)) = (kind, &self.offer.0) {
            let tag = format!("<script src=\"{name}.{}\"></script>", kind.extension());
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
        let make = Action::Make(Make::Animate(animation::Make::File(self.kind())));
        let look = if self.offer.0.is_some() {
            Look::Main
        } else {
            Look::Off
        };
        vec![Verb::new(format!("Make the {}", self.kind().noun()), make).look(look)]
    }
}
