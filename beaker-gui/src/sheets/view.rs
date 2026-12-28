//! How a list is arranged.

use egui::Ui;

use super::{choice, line, quiet, End, Sheet};
use crate::collection::{KindOrder, PhotoOrder};
use crate::nav::Place;
use crate::settings::Size;
use crate::style::{bold, pencil, SMALL};
use crate::view::{photos, toggle_parts, Action, Cx};
use crate::widgets;

#[derive(Default)]
pub struct Arrange;

impl Sheet for Arrange {
    fn title(&self, _: &Cx) -> String {
        "View".into()
    }

    fn close(&self) -> &'static str {
        "Done"
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let is_list = cx.nav.place == Place::LifeList && cx.nav.steps().is_empty();
        if !is_list {
            ui.add_space(8.0);
            let width = ui.available_width();
            photos::near(ui, cx, width);
        }
        let sizes = Size::ALL.map(Size::title);
        if let Some(k) = choice(ui, "Size", &sizes, cx.settings.size as usize) {
            cx.act(Action::Resize(Size::ALL[k]));
        }
        ui.add_space(14.0);
        ui.label(egui::RichText::new("Sort by").font(bold(SMALL)));
        ui.add_space(4.0);
        if is_list {
            let all = KindOrder::ALL.map(|order| (order.title(), cx.query.kinds == order));
            if let Some(k) = pairs(ui, &all) {
                cx.act(Action::SortKinds(KindOrder::ALL[k]));
            }
            return;
        }
        let all = PhotoOrder::ALL.map(|order| (order.title(), cx.query.photos == order));
        if let Some(k) = pairs(ui, &all) {
            cx.act(Action::SortPhotos(PhotoOrder::ALL[k]));
        }
        ui.add_space(8.0);
        let title = "Mark the birds and their heads";
        if line(ui, title, "", End::Check(cx.settings.parts)) {
            cx.act(toggle_parts(cx));
        }
        if cx.frame.is_desk() {
            ui.add_space(8.0);
            quiet(ui, "Hold Z over a photo to see its pixels.", pencil());
        }
    }
}

/// Choices, two beside each other. Returns the one that was touched.
fn pairs(ui: &mut Ui, all: &[(&str, bool)]) -> Option<usize> {
    let mut touched = None;
    let width = (ui.available_width() - 6.0) / 2.0;
    for (row, pair) in all.chunks(2).enumerate() {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            for (k, (text, is_on)) in pair.iter().enumerate() {
                if widgets::option(ui, text, *is_on, None, width).clicked() {
                    touched = Some(2 * row + k);
                }
            }
        });
        ui.add_space(6.0);
    }
    touched
}
