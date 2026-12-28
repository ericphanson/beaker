//! How a list is arranged.

use egui::Ui;

use super::{choice, line, quiet, End, Sheet};
use crate::collection::{KindOrder, PhotoOrder};
use crate::nav::Place;
use crate::settings::{Size, TileOf};
use crate::style::{bold, pencil, SMALL};
use crate::view::{photos::tile_of, Action, Cx};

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
        let sizes = Size::ALL.map(Size::title);
        if let Some(k) = choice(ui, "Size", &sizes, cx.settings.size as usize) {
            cx.act(Action::Resize(Size::ALL[k]));
        }
        ui.add_space(4.0);
        let text = if cx.frame.is_desk() {
            "Or hold Ctrl and turn the wheel."
        } else {
            "Or pinch the pictures with two fingers."
        };
        quiet(ui, text, pencil());
        let is_list = cx.nav.place == Place::LifeList;
        if !is_list {
            let shows = TileOf::ALL.map(TileOf::title);
            let own = tile_of(cx);
            let chosen = TileOf::ALL.iter().position(|one| *one == own);
            if let Some(k) = choice(ui, "Show", &shows, chosen.unwrap_or(0)) {
                let mut settings = cx.settings.clone();
                settings.tiles = Some(TileOf::ALL[k]);
                cx.act(Action::Set(Box::new(settings)));
            }
        }
        ui.add_space(14.0);
        ui.label(egui::RichText::new("Sort by").font(bold(SMALL)));
        if is_list {
            for order in KindOrder::ALL {
                let is_on = cx.query.kinds == order;
                if line(ui, order.title(), "", End::Radio(is_on)) {
                    cx.act(Action::SortKinds(order));
                }
            }
        } else {
            for order in PhotoOrder::ALL {
                let is_on = cx.query.photos == order;
                if line(ui, order.title(), "", End::Radio(is_on)) {
                    cx.act(Action::SortPhotos(order));
                }
            }
        }
    }
}
