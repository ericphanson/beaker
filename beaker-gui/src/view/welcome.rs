//! What somebody sees first when the site opens with the examples: a few birds that look at the button that adds photos.

use egui::{pos2, vec2, Rect, RichText, Ui, UiBuilder};

use super::{Action, Cx, Pick};
use crate::flock::Flock;
use crate::frame::Frame;
use crate::style::{ink, medium, pencil, sans, serif, BODY, HEADLINE, TITLE};
use crate::widgets::{Button, Look};

/// The height of the text and the button on a phone, and of what is above the birds. The name of the program is there, but
/// the birds may reach up beside it.
const TEXT: f32 = 224.0;
const TOP: f32 = 26.0;

#[derive(Default)]
pub struct Welcome {
    flock: Flock,
}

/// It leaves room for the first birds of the list.
pub fn height(frame: Frame, area: Rect) -> f32 {
    match frame {
        Frame::Hand => {
            let birds = 0.65 * area.width() + TOP;
            TEXT + birds.min(0.62 * area.height() - TEXT).max(150.0)
        }
        Frame::Side => 0.8 * area.height(),
        Frame::Desk => (0.55 * area.height()).clamp(320.0, 540.0),
    }
}

impl Welcome {
    pub fn show(&mut self, ui: &mut Ui, cx: &mut Cx, area: Rect) {
        let margin = cx.frame.margin();
        let inner = area.shrink2(vec2(margin, 0.0));
        let (birds, text) = if cx.frame == Frame::Hand {
            let top = area.bottom() - TEXT;
            (
                Rect::from_min_max(
                    pos2(area.left() + 12.0, area.top() + 44.0),
                    pos2(area.right() - 12.0, top - 10.0),
                ),
                inner.with_min_y(top + 8.0),
            )
        } else {
            let split = inner.left() + (0.36 * inner.width()).clamp(280.0, 520.0);
            let middle = area.center().y;
            (
                Rect::from_min_max(pos2(split, area.top() + 12.0), inner.max - vec2(0.0, 12.0)),
                Rect::from_min_max(
                    pos2(inner.left(), middle - 118.0),
                    pos2(split - 24.0, area.bottom()),
                ),
            )
        };
        let goal = words(&mut ui.new_child(UiBuilder::new().max_rect(text)), cx);
        self.flock.show(ui, birds, goal);
        if cx.frame == Frame::Hand {
            let at = pos2(inner.left(), area.top() + 10.0);
            let name = ui
                .painter()
                .layout_no_wrap("beaker".into(), serif(TITLE), ink());
            ui.painter().galley(at, name, ink());
        }
    }
}

/// Returns the middle of the button, where the birds look.
fn words(ui: &mut Ui, cx: &mut Cx) -> egui::Pos2 {
    let is_desk = cx.frame == Frame::Desk;
    ui.spacing_mut().item_spacing.y = 0.0;
    let (size, line) = if is_desk {
        (52.0, 58.0)
    } else {
        (HEADLINE, 39.0)
    };
    let headline = RichText::new("Have fun with your bird photos").font(serif(size));
    ui.add(egui::Label::new(headline.line_height(Some(line))).wrap());
    ui.add_space(if is_desk { 14.0 } else { 9.0 });
    let text =
        "Make a collage, name the species, pick the sharpest shots, or cut the birds out. Your \
                photos stay on this device.";
    let text = RichText::new(text).font(sans(BODY)).color(pencil());
    ui.add(egui::Label::new(text.line_height(Some(22.0))).wrap());
    ui.add_space(if is_desk { 22.0 } else { 14.0 });
    let button = Button::new("Add photos").look(Look::Main).height(50.0);
    // On a phone, either thumb reaches it.
    let width = if cx.frame == Frame::Hand {
        ui.available_width()
    } else {
        168.0
    };
    let response = button.font(medium(BODY)).wide(Some(width)).show(ui);
    if response.clicked() {
        cx.act(Action::Ask(Pick::Files));
    }
    response.rect.center()
}
