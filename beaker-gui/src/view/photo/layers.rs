//! What is drawn on a photo, and the switches for it.

use egui::{pos2, vec2, Align2, Color32, Painter, Rect, Role, Sense, Ui, UiBuilder, WidgetInfo};

use super::capital;
use crate::collection::Item;
use crate::outline::Outlines;
use crate::parts;
use crate::settings::Layer;
use crate::style::{medium, SMALL};
use crate::view::{Action, Cx};
use crate::widgets::{self, Button};

/// The height of the switches, with the room above them.
pub const ROOM: f32 = 54.0;

/// A switch for each layer. `button` is the one that shows and hides all of them, at the other end of the same line.
pub fn switches(ui: &mut Ui, cx: &mut Cx, area: Rect, button: Rect) {
    let place = Rect::from_min_max(
        pos2(area.left() + 10.0, area.top() + 10.0),
        pos2(button.left() - 6.0, area.top() + ROOM),
    );
    let layout = egui::Layout::left_to_right(egui::Align::Center);
    let builder = UiBuilder::new().max_rect(place.expand(widgets::BESIDE));
    ui.scope_builder(builder.layout(layout).id_salt("layers"), |ui| {
        widgets::on_photo(ui, |ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            for layer in Layer::ALL {
                let is_on = cx.settings.layers.has(layer);
                let switch = Button::new(layer.title()).on(is_on).height(44.0);
                if switch.show(ui).clicked() {
                    let mut settings = cx.settings.clone();
                    settings.switch(layer);
                    cx.act(Action::Set(Box::new(settings)));
                }
            }
        });
    });
}

/// Draws the outlines of the birds in a photo that are known. `place` is where the whole photo is on the screen.
pub fn outlines(painter: &Painter, cx: &Cx, outlines: &Outlines, item: Item, place: Rect) {
    for bird in 0..cx.collection.photos[item.photo].birds().len() {
        let own = Item::bird(item.photo, bird);
        if let Some(Ok(lines)) = outlines.get(cx.collection, own) {
            for line in lines {
                let on_screen = line
                    .iter()
                    .map(|at| place.min + at.to_vec2() * place.width());
                parts::closed(painter, on_screen.collect());
            }
        }
    }
}

/// Says below the switches that the outline of the bird is still to come, or why it has none.
pub fn say_why_not(ui: &Ui, cx: &Cx, outlines: &Outlines, item: Item, area: Rect) {
    let text = match outlines.get(cx.collection, item) {
        Some(Ok(lines)) if !lines.is_empty() => return,
        Some(Ok(_)) => "This bird has no outline.".into(),
        Some(Err(problem)) => format!("{}.", capital(problem.trim_end_matches('.'))),
        None => "Looking for the outline…".to_owned(),
    };
    let (painter, ink) = (ui.painter(), Color32::from_gray(0x12));
    let galley = widgets::elided(painter, &text, medium(SMALL), ink, area.width() - 40.0);
    let corner = pos2(area.right() - 10.0, area.top() + ROOM + 8.0);
    let place = Align2::RIGHT_TOP.anchor_size(corner, galley.size() + vec2(16.0, 8.0));
    painter.rect_filled(place, 0.0, Color32::from_white_alpha(230));
    painter.galley(place.center() - galley.size() / 2.0, galley, ink);
    let response = ui.interact(place, ui.scope_id().with("outline"), Sense::hover());
    response.widget_info(|| WidgetInfo::labeled(Role::Label, true, &text));
}
