//! Saves a collage. The file is made as soon as this opens, so that the share sheet of a phone can follow the touch.

use std::sync::Arc;

use beaker::watch::grouped;
use egui::Ui;

use super::{choice, quiet, say, Sheet};
use crate::collage::studio::Kind;
use crate::collage::{Make, Offer};
use crate::nav::Over;
use crate::style::{pencil, red};
use crate::view::{Action, Cx, Verb};
use crate::widgets::Look;

#[derive(Default)]
pub struct Save {
    pub offer: Offer,
}

fn title(kind: Kind) -> &'static str {
    match kind {
        Kind::Jpeg => "JPEG",
        Kind::Png => "PNG",
        Kind::Svg => "SVG",
    }
}

impl Sheet for Save {
    fn title(&self, _: &Cx) -> String {
        "Save the collage".into()
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let Offer {
            kinds,
            kind,
            size,
            file,
            problem,
            ..
        } = &self.offer;
        if let Some([width, height]) = size {
            let pixels = [width, height].map(|side| grouped(u64::from(*side)));
            let size = format!("{} × {} pixels", pixels[0], pixels[1]);
            say(
                ui,
                &match file {
                    Some(file) => {
                        let bytes = file.len() as f64 / 1e6;
                        format!("{size}, {bytes:.1} MB")
                    }
                    None => size,
                },
            );
        }
        if kinds.len() > 1 {
            let names = Vec::from_iter(kinds.iter().map(|kind| title(*kind)));
            let chosen = kinds.iter().position(|one| one == kind).unwrap_or(0);
            if let Some(k) = choice(ui, "", &names, chosen) {
                cx.act(Action::Make(Make::File(kinds[k])));
            }
            ui.add_space(10.0);
        }
        let note = match kind {
            Kind::Jpeg => "Small, and every program opens it.",
            Kind::Png if kinds.len() == 1 => "With a transparent background.",
            Kind::Png => "Without any loss, but the file is several times larger.",
            Kind::Svg if self.offer.has_text => {
                "The lines themselves, for a plotter or a laser cutter, at any size. The words are left out."
            }
            Kind::Svg => "The lines themselves, for a plotter or a laser cutter, at any size.",
        };
        let lacks = self.offer.lacks.first().filter(|_| file.is_some());
        match (problem, lacks) {
            (Some(problem), _) => quiet(ui, &format!("This does not work: {problem}"), red()),
            (None, Some(what)) => {
                let text = format!("The {what} did not load, so it is not in this file.");
                quiet(ui, &text, red());
            }
            (None, None) => quiet(ui, note, pencil()),
        }
        if !cx.frame.is_desk() {
            ui.add_space(12.0);
            if crate::widgets::link(ui, "A page with the credits").clicked() {
                cx.act(Action::Show(Over::Credits));
            }
        } else if !self.offer.command.is_empty() {
            ui.add_space(12.0);
            if crate::widgets::link(ui, "Copy as a command").clicked() {
                cx.act(Action::CopyText(self.offer.command.clone()));
            }
            if !self.offer.differs.is_empty() {
                let text = format!("The command {}.", self.offer.differs.join(" and "));
                quiet(ui, &text, pencil());
            }
        }
    }

    fn foot(&self, _: &Cx) -> Vec<Verb> {
        let Offer {
            kind,
            file,
            name,
            problem,
            ..
        } = &self.offer;
        let making = "Making the file…";
        buttons(name, kind.mime(), file.as_ref(), problem.is_some(), making)
    }
}

/// The buttons that give a person a file. Until it is there, they say `making`.
pub fn buttons(
    name: &str,
    mime: &'static str,
    file: Option<&Arc<Vec<u8>>>,
    has_failed: bool,
    making: &str,
) -> Vec<Verb> {
    let give = |text: &str, is_shared: bool| match file {
        Some(file) => Verb::new(
            text,
            Action::Give(name.into(), mime, file.clone(), is_shared),
        ),
        None => Verb::new(text, Action::Close).look(Look::Off),
    };
    let main = |verb: Verb| {
        if file.is_some() {
            verb.look(Look::Main)
        } else {
            verb
        }
    };
    if file.is_none() && !has_failed {
        return vec![Verb::new(making, Action::Close).look(Look::Off)];
    }
    if can_share(name, mime) {
        vec![give("Download", false), main(give("Share…", true))]
    } else if cfg!(target_arch = "wasm32") {
        vec![main(give("Download", false))]
    } else {
        vec![main(give("Save…", false))]
    }
}

pub fn can_share(name: &str, mime: &str) -> bool {
    #[cfg(target_arch = "wasm32")]
    return crate::web::can_share(name, mime);
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = (name, mime);
        false
    }
}
