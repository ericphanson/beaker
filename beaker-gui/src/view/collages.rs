//! The place for collages. The maker is not here yet, so this says how to make one with the command.

use egui::{vec2, Ui, UiBuilder};

use super::{Aside, Cx, Title, Verb, View};
use crate::collection::Item;

#[derive(Default)]
pub struct Collages;

impl View for Collages {
    fn title(&self, _: &Cx) -> Title {
        Title {
            text: "Collages".into(),
            aside: Aside::Nothing,
        }
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let text = "Until then, the command beaker collage makes them: beaker collage photos/ -o collage.png";
        let area = ui.available_rect_before_wrap();
        let margin = vec2(cx.frame.margin(), 0.0);
        let inner = egui::Rect::from_min_max(area.min + margin, area.max - margin);
        ui.scope_builder(UiBuilder::new().max_rect(inner), |ui| {
            ui.add_space(cx.room);
            let title = "Collages cannot be made here yet";
            super::note(ui, inner.width(), title, text, None);
        });
    }

    fn all(&self, _: &Cx) -> Vec<Item> {
        Vec::new()
    }

    fn verbs(&self, _: &Cx) -> Vec<Verb> {
        Vec::new()
    }
}
