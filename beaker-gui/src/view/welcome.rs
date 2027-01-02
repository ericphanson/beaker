//! What somebody sees first when the site opens with the examples: a few birds that look at the button that adds photos.

use egui::{pos2, vec2, Align, Align2, Layout, Rect, RichText, Sense, Ui, UiBuilder, WidgetInfo};

use super::{Action, Cx, Pick};
use crate::flock::Flock;
use crate::frame::Frame;
use crate::nav::{Over, Place};
use crate::save::What;
use crate::style::{ink, medium, pencil, sans, serif, BODY, HEADLINE, TITLE};
use crate::widgets::{self, Button, Icon, Look};

/// The height of the text and the button on a phone, and of what is above the birds. The name of the program is there, but
/// the birds may reach up beside it.
const TEXT: f32 = 298.0;
const TOP: f32 = 26.0;

#[derive(Default)]
pub struct Welcome {
    flock: Flock,
}

const HEADING: &str = "Have fun with your bird photos";

/// Everything in `words` except for the headline, on a desk.
const BELOW: f32 = 220.0;

/// The height of a line of text below the headline.
const LINE: f32 = 22.0;

/// The size of the headline and the height of its lines.
fn headline(ui: &Ui, frame: Frame, room: egui::Vec2) -> (f32, f32) {
    let small = (HEADLINE, 39.0);
    if frame != Frame::Desk {
        return small;
    }
    let (size, line) = (52.0, 58.0);
    if lines(ui, size, room.x) * line + BELOW > room.y {
        small
    } else {
        (size, line)
    }
}

fn lines(ui: &Ui, size: f32, width: f32) -> f32 {
    let text = ui
        .painter()
        .layout(HEADING.into(), serif(size), ink(), width);
    text.rows.len() as f32
}

/// It leaves room for the first birds of the list.
pub fn height(frame: Frame, area: Rect) -> f32 {
    match frame {
        Frame::Hand => {
            let birds = 0.65 * area.width() + TOP;
            TEXT + birds.min(0.62 * area.height() - TEXT).max(150.0)
        }
        // At least three lines of the headline and what is below it.
        Frame::Side => (0.8 * area.height()).max(331.0),
        Frame::Desk => (0.55 * area.height()).clamp(332.0, 540.0),
    }
}

impl Welcome {
    /// Returns whether to go to the first of the birds below.
    pub fn show(&mut self, ui: &mut Ui, cx: &mut Cx, area: Rect) -> bool {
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
            let room = vec2(split - 24.0 - inner.left(), area.height());
            let (size, line) = headline(ui, cx.frame, room);
            let height = lines(ui, size, room.x) * line + BELOW;
            let top = area.top() + ((room.y - height) / 2.0).max(0.0);
            (
                Rect::from_min_max(pos2(split, area.top() + 12.0), inner.max - vec2(0.0, 12.0)),
                Rect::from_min_max(pos2(inner.left(), top), pos2(split - 24.0, area.bottom())),
            )
        };
        let (goal, wants_names) = words(&mut ui.new_child(UiBuilder::new().max_rect(text)), cx);
        self.flock.show(ui, birds, goal);
        if cx.frame == Frame::Hand {
            let at = pos2(inner.left(), area.top() + 10.0);
            let name = ui
                .painter()
                .layout_no_wrap("beaker".into(), serif(TITLE), ink());
            ui.painter().galley(at, name, ink());
        }
        wants_names
    }
}

/// Shows the text and the buttons. Returns the middle of the main button, where the birds look, and whether somebody wants
/// to see the names of the birds.
fn words(ui: &mut Ui, cx: &mut Cx) -> (egui::Pos2, bool) {
    let is_desk = cx.frame == Frame::Desk;
    ui.spacing_mut().item_spacing.y = 0.0;
    let (size, line) = headline(ui, cx.frame, ui.max_rect().size());
    let text = RichText::new(HEADING).font(serif(size));
    ui.add(egui::Label::new(text.line_height(Some(line))).wrap());
    ui.add_space(if is_desk { 14.0 } else { 8.0 });
    ui.horizontal(|ui| {
        let text = RichText::new("They stay on this device.").font(sans(BODY));
        ui.label(text.color(pencil()).line_height(Some(LINE)));
        ui.add_space(14.0);
        link(ui, cx, "How it works", Over::How);
    });
    ui.add_space(if is_desk { 20.0 } else { 12.0 });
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
    ui.add_space(4.0);
    // The progress has a place of its own, which is always there. So nothing moves, and nobody touches it instead of something else.
    let size = vec2(ui.available_width(), LINE);
    ui.allocate_ui_with_layout(size, Layout::left_to_right(Align::Min), |ui| {
        ui.set_min_size(size);
        let is_loading = cx.status.is_fetching() || cx.status.lacks_program();
        if let Some(text) = cx.status.short().filter(|_| is_loading) {
            link(ui, cx, &text, Over::Work);
        } else {
            link(ui, cx, "Play The Great Tree", Over::Tree);
        }
    });
    (response.rect.center(), ways(ui, cx))
}

/// Text that opens a sheet, not higher than the text beside it.
fn link(ui: &mut Ui, cx: &mut Cx, text: &str, over: Over) {
    let text = RichText::new(text).font(sans(BODY)).color(ink());
    let text = egui::Label::new(text.underline().line_height(Some(LINE)));
    if ui.add(text.sense(Sense::click())).clicked() {
        cx.act(Action::Show(over));
    }
}

/// What one can do, shown with the examples. Returns whether somebody wants to see the names, which are on the same page.
fn ways(ui: &mut Ui, cx: &mut Cx) -> bool {
    let ways = [
        (Icon::Collages, "Make a collage"),
        (Icon::Species, "Name the birds"),
        (Icon::Series, "Pick the best shots"),
        (Icon::Scissors, "Cut out birds"),
    ];
    let width = (ui.available_width() / 2.0).min(200.0);
    let mut wants_names = false;
    for pair in ways.chunks(2) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            for &(icon, text) in pair {
                let (rect, response) = ui.allocate_exact_size(vec2(width, 44.0), Sense::click());
                let painter = ui.painter();
                let color = if response.hovered() { ink() } else { pencil() };
                let at = pos2(rect.left() + Icon::SIDE / 2.0, rect.center().y);
                icon.paint(painter, at, color, false);
                let at = pos2(rect.left() + Icon::SIDE + 9.0, rect.center().y);
                painter.text(at, Align2::LEFT_CENTER, text, medium(BODY), ink());
                widgets::focus_ring(ui, &response, rect.shrink(4.0));
                response.widget_info(|| WidgetInfo::labeled(egui::Role::Button, true, text));
                if !response.clicked() {
                    continue;
                }
                match icon {
                    Icon::Collages => cx.act(Action::Go(Place::Collages)),
                    Icon::Series => cx.act(Action::Go(Place::Series)),
                    Icon::Scissors => cx.act(Action::ShowSave(What::Cutouts)),
                    _ => wants_names = true,
                }
            }
        });
    }
    wants_names
}
