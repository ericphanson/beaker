//! The first screen, while nothing is open.

use beaker::models::Role;
use beaker::watch::megabytes;
use egui::{pos2, vec2, Rect, RichText, Ui, UiBuilder};

use super::{Action, Cx, Pick};
use crate::flock::Flock;
use crate::nav::Over;
use crate::style::{medium, pencil, sans, serif, BODY};
use crate::widgets::{self, Button, Look};
use crate::{recent, work};

#[derive(Default)]
pub struct Start {
    flock: Flock,
}

impl Start {
    pub fn show(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let area = ui.max_rect();
        let is_wide = area.width() >= 860.0;
        let margin = if is_wide { 56.0 } else { 24.0 };
        let split = area.left() + 0.4 * area.width();
        let (birds, words) = if is_wide {
            let birds = Rect::from_min_max(pos2(split, area.top() + 24.0), area.max);
            let words = area.with_max_x(split).shrink2(vec2(margin, 0.0));
            (birds.with_max_x(area.right() - 24.0), words)
        } else {
            let edge = area.top() + (0.4 * area.height()).min(340.0);
            let birds = area.with_max_y(edge).shrink2(vec2(margin, 12.0));
            let words = area.with_min_y(edge + 8.0).shrink2(vec2(margin, 0.0));
            (birds, words)
        };
        let mut goal = words.center();
        ui.scope_builder(UiBuilder::new().max_rect(words), |ui| {
            let area = egui::ScrollArea::vertical().auto_shrink(false);
            area.show(ui, |ui| {
                if is_wide {
                    ui.add_space((words.height() / 2.0 - 230.0).max(24.0));
                }
                goal = ways(ui, cx);
            });
        });
        self.flock.show(ui, birds, goal);
    }
}

/// The ways to open photos. Returns the middle of the first button.
fn ways(ui: &mut Ui, cx: &mut Cx) -> egui::Pos2 {
    ui.spacing_mut().item_spacing.y = 0.0;
    let headline = RichText::new("Have fun with your bird photos").font(serif(46.0));
    ui.add(egui::Label::new(headline.line_height(Some(52.0))).wrap());
    ui.add_space(12.0);
    let text = "Make a collage, name the birds, pick the best shots, or cut birds out.";
    let text = RichText::new(text).font(sans(BODY)).color(pencil());
    ui.add(egui::Label::new(text.line_height(Some(23.0))).wrap());
    ui.add_space(24.0);
    let mut goal = ui.cursor().min;
    ui.horizontal(|ui| {
        let folder = Button::new("Open a folder…").look(Look::Main).height(46.0);
        let folder = folder.font(medium(BODY)).show(ui);
        goal = folder.rect.center();
        if folder.clicked() {
            cx.act(Action::Ask(Pick::Folder));
        }
        let photos = Button::new("Open photos…").height(46.0);
        if photos.font(medium(BODY)).show(ui).clicked() {
            cx.act(Action::Ask(Pick::Files));
        }
    });
    ui.add_space(12.);
    if widgets::link(ui, "Play The Great Tree").clicked() {
        cx.act(Action::Show(Over::Tree));
    }
    if crate::app::can_drop() {
        ui.add_space(10.0);
        ui.label(RichText::new("Or drop them here.").color(pencil()));
    }
    if !cx.recent.items().is_empty() {
        ui.add_space(24.0);
        widgets::heading(ui, "Opened before");
        ui.add_space(4.0);
        for paths in cx.recent.items().iter().take(5) {
            if widgets::link(ui, &recent::title(paths)).clicked() {
                cx.act(Action::Open(paths.clone()));
            }
            ui.add_space(4.0);
        }
    }
    ui.add_space(22.0);
    let roles = [Role::Detect, Role::Identify];
    let roles = &roles[..if cx.settings.options.names { 2 } else { 1 }];
    let missing: u64 = roles
        .iter()
        .filter_map(|&role| work::missing_of(role, &cx.settings.options))
        .sum();
    let mut text = String::new();
    if missing > 0 {
        let size = megabytes(missing);
        text = format!("The first time, beaker downloads its models ({size} MB). After that it works offline. ");
    }
    text += "Your photos stay on this computer and are never changed.";
    ui.label(RichText::new(text).color(pencil()).line_height(Some(21.0)));
    ui.add_space(6.0);
    if widgets::link(ui, "How it works").clicked() {
        cx.act(Action::Show(Over::How));
    }
    goal
}
