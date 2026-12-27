//! The place for collages. The maker is not here yet, so this says how to make one with the command.

use egui::Ui;

use super::{Cx, View};
use crate::collection::Item;
use crate::widgets;

#[derive(Default)]
pub struct Collages;

impl View for Collages {
    fn sentence(&mut self, ui: &mut Ui, _: &mut Cx) {
        widgets::said(ui, "Collages");
    }

    fn body(&mut self, ui: &mut Ui, _: &mut Cx) {
        let text = "Until then, the command beaker collage makes them: beaker collage photos/ -o collage.png";
        super::empty(ui, "Collages cannot be made here yet", text);
    }

    fn all(&self, _: &Cx) -> Vec<Item> {
        Vec::new()
    }

    fn bottom(&mut self, _: &mut Ui, _: &mut Cx) {}
}
