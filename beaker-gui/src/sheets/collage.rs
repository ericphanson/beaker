//! Saves pictures, animations and the page with their credits. Pictures and PDFs are prepared when the sheet opens.

use std::sync::Arc;

use beaker::watch::grouped;
use egui::Ui;

use super::{
    choice,
    credits::{self, Credits},
    quiet, say, Sheet,
};
use crate::collage::animation::{self, FileKind};
use crate::collage::studio::Kind;
use crate::collage::{Make, Offer};
use crate::nav::Over;
use crate::style::{ink, pencil, red};
use crate::view::{Action, Cx, Verb};
use crate::widgets::{self, Look};

#[derive(Default)]
pub struct Save {
    /// Scenes use the film renderer even for a single picture.
    pub offer: Option<Offer>,
    pub film: Option<String>,
    pub moves: bool,
    pub kind: FileKind,
    pub credits: Credits,
    pub is_page: bool,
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
        match () {
            _ if self.is_page => credits::TITLE,
            _ if self.moves => "Save the animation",
            _ if self.offer.is_some() => "Save the collage",
            _ => "Save the picture",
        }
        .into()
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        if self.is_page {
            return self.credits.edit(ui, cx);
        }
        if self.moves {
            let (kind, kinds) = (self.kind, FileKind::ALL);
            let names = Vec::from_iter(kinds.iter().map(|kind| kind.title()));
            let chosen = kinds.iter().position(|one| *one == kind);
            if let Some(k) = choice(ui, "", &names, chosen.unwrap_or(0)) {
                cx.act(Action::Make(Make::Output(kinds[k])));
            }
            ui.add_space(12.0);
        }
        if let Some(offer) = &self.offer {
            picture(ui, cx, offer);
        } else {
            film(ui, cx, self.kind, self.film.as_deref());
        }
        ui.add_space(16.0);
        if self.credits.preview(ui, cx.settings.credits.paper()) {
            cx.act(Action::Show(Over::Credits));
        }
    }

    fn foot(&self, _: &Cx) -> Vec<Verb> {
        if self.is_page {
            return self.credits.buttons();
        }
        if let Some(offer) = &self.offer {
            return buttons(
                &offer.name,
                offer.kind.mime(),
                offer.file.as_ref(),
                offer.problem.is_some(),
                "Making the file…",
            );
        }
        let kind = self.kind;
        let make = Action::Make(Make::Animate(animation::Make::File(kind)));
        vec![Verb::new(format!("Make the {}", kind.noun()), make)
            .look(Look::Main)
            .enabled(self.film.is_some())]
    }
}

fn picture(ui: &mut Ui, cx: &mut Cx, offer: &Offer) {
    let Offer {
        kinds,
        kind,
        size,
        file,
        problem,
        ..
    } = offer;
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
            Kind::Svg if offer.has_text => {
                "The lines themselves, for a plotter or a laser cutter, at any size. The words are left out."
            }
            Kind::Svg => "The lines themselves, for a plotter or a laser cutter, at any size.",
        };
    let lacks = offer.lacks.first().filter(|_| file.is_some());
    match (problem, lacks) {
        (Some(problem), _) => quiet(ui, &format!("This does not work: {problem}"), red()),
        (None, Some(what)) => {
            let text = format!("The {what} did not load, so it is not in this file.");
            quiet(ui, &text, red());
        }
        (None, None) => quiet(ui, note, pencil()),
    }
    if cx.frame.is_desk() && !offer.command.is_empty() {
        ui.add_space(12.0);
        if crate::widgets::link(ui, "Copy as a command").clicked() {
            cx.act(Action::CopyText(offer.command.clone()));
        }
        if !offer.differs.is_empty() {
            let text = format!("The command {}.", offer.differs.join(" and "));
            quiet(ui, &text, pencil());
        }
    }
}

fn film(ui: &mut Ui, cx: &mut Cx, kind: FileKind, name: Option<&str>) {
    let note = match kind {
        FileKind::Picture => "The moment in which the birds can be seen best.",
        FileKind::Gif => "A short looping film with up to 256 colors per frame.",
        FileKind::Script => {
            "Put the script beside your web page. Add this line where you want the birds to appear."
        }
        FileKind::Page => {
            "A web page with the moving birds. Open it in a browser or put it on your website."
        }
    };
    quiet(ui, note, pencil());
    if let (FileKind::Script, Some(name)) = (kind, name) {
        let tag = format!("<script src=\"{name}.{}\"></script>", kind.extension());
        ui.add_space(8.0);
        quiet(ui, &tag, ink());
        ui.add_space(4.0);
        if widgets::link(ui, "Copy this line").clicked() {
            cx.act(Action::CopyText(tag));
        }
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
