//! Finds species, families and photos by name.

use egui::{pos2, vec2, Id, Rect, RichText, Ui};

use super::{line, line_with, End, Sheet};
use crate::collection::{around, family_title, Kind, Query, Shown};
use crate::nav::{Place, Step};
use crate::style::{pencil, sans, BODY};
use crate::view::{Action, Cx};
use crate::widgets;

#[derive(Default)]
pub struct Find {
    text: String,
    /// Whether the field had the focus once.
    has_begun: bool,
    /// Everything, also what a filter hides, for a version of the collection.
    all: Option<(u64, Shown)>,
}

/// Nobody reads more, and each takes time to draw.
const MOST: usize = 60;

impl Sheet for Find {
    fn title(&self, _: &Cx) -> String {
        "Find by name".into()
    }

    fn is_tall(&self) -> bool {
        true
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let id = Id::unique("find by name");
        // The first time, egui only measures the sheet, and then nothing in it can have the focus.
        if !self.has_begun && !ui.is_sizing_pass() {
            (self.has_begun, self.text) = (true, cx.query.filter.text.clone());
            ui.memory_mut(|memory| memory.request_focus(id));
        }
        let hint = "A species, a family or a file";
        let field = widgets::search(ui, id, &mut self.text, hint, 46.0);
        ui.add_space(6.0);
        if self.text.starts_with('/') {
            // The slash that opened the sheet can come as text, too, also with the next frame.
            self.text.remove(0);
        }
        let words = self.text.trim().to_lowercase();
        let version = cx.collection.version();
        if self.all.as_ref().is_none_or(|(known, _)| *known != version) {
            self.all = Some((version, cx.collection.shown(&Query::default())));
        }
        let kinds = &self.all.as_ref().expect("it was just made").1.kinds;
        let fits = |text: &str| text.to_lowercase().contains(&words);
        let mut families: Vec<(&'static beaker::species::Family, usize)> = Vec::new();
        for kind in kinds {
            if let Some(family) = kind.family() {
                match families
                    .iter_mut()
                    .find(|(one, _)| one.scientific == family.scientific)
                {
                    Some((_, count)) => *count += 1,
                    None => families.push((family, 1)),
                }
            }
        }
        families.retain(|(family, _)| {
            !words.is_empty() && (fits(&family_title(family)) || fits(family.scientific))
        });
        families.sort_by_key(|(family, _)| family_title(family));
        let mut found = Vec::from_iter(kinds.iter().filter(|kind| {
            let scientific = kind.name.as_ref().map(|name| name.scientific.as_str());
            fits(kind.title()) || scientific.is_some_and(fits)
        }));
        found.sort_by_key(|kind| {
            (
                !kind.title().to_lowercase().starts_with(&words),
                kind.title(),
            )
        });
        // Enter takes the first one.
        let is_done = field.lost_focus() && ui.input(|input| input.key_pressed(egui::Key::Enter));
        if !words.is_empty() {
            let title = format!("Show all with “{}”", self.text.trim());
            let number = found.iter().filter(|kind| kind.is_species()).count();
            let number = format!("{number} species");
            if line(ui, &title, "", End::Text(&number)) || is_done && found.len() != 1 {
                let mut filter = cx.query.filter.clone();
                filter.text = self.text.trim().into();
                cx.act(Action::BackTo(0, None));
                cx.act(Action::Filter(filter));
                return;
            }
        }
        for (family, count) in families {
            if line(
                ui,
                &family_title(family),
                "Family",
                End::Text(&count.to_string()),
            ) {
                let step = Step::Family(family.scientific.into());
                cx.act(Action::Visit(Place::LifeList, step));
            }
        }
        for kind in found.iter().take(MOST) {
            if species(ui, cx, kind) || is_done && found.len() == 1 {
                let step = Step::Kind(kind.key().into());
                cx.act(Action::Visit(Place::LifeList, step));
            }
        }
        if found.len() > MOST {
            let text = format!("and {} more", found.len() - MOST);
            ui.add_space(10.0);
            ui.label(RichText::new(text).font(sans(BODY)).color(pencil()));
        }
    }
}

fn species(ui: &mut Ui, cx: &mut Cx, kind: &Kind) -> bool {
    let scientific = kind.name.as_ref().map(|name| name.scientific.clone());
    let note = scientific.filter(|name| name != kind.title());
    let note = note.unwrap_or_else(|| match kind.name {
        Some(_) => "The species is not certain".into(),
        None => "Beaker is not sure what these are".into(),
    });
    let photos = kind.photos.to_string();
    let best = kind.best;
    let end = End::Text(&photos);
    line_with(ui, kind.title(), &note, end, 40.0, |ui, rect| {
        let rect = Rect::from_center_size(pos2(rect.center().x, rect.center().y), vec2(40.0, 40.0));
        let one = &cx.collection.photos[best.photo];
        let part = one
            .size()
            .zip(best.bird)
            .map(|(size, bird)| around(size, &one.birds()[bird], false, 1.0, 0.8));
        cx.paint(ui, rect, best.photo, part);
    })
}
