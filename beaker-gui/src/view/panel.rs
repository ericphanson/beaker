//! The panel at the right: what beaker is doing, what it saved, and which photos failed.

use beaker::count;
use beaker::watch::grouped;
use egui::{pos2, vec2, Rect, RichText, ScrollArea, Sense, Ui};

use super::{Action, Cx};
use crate::status::State;
use crate::style::{sans, serif, INK, PENCIL, RED, WELL};
use crate::widgets::{self, Button, Look};

pub const WIDTH: f32 = 392.0;

/// Buttons in the panel stand on the color that buttons have elsewhere.
const FILL: egui::Color32 = egui::Color32::from_gray(0xcf);

pub fn show(ui: &mut Ui, cx: &mut Cx) {
    let area = ScrollArea::vertical().auto_shrink(false).id_salt("panel");
    area.show(ui, |ui| {
        progress(ui, cx);
        saving(ui, cx);
        problems(ui, cx);
    });
}

fn title(ui: &mut Ui, text: &str, buttons: impl FnOnce(&mut Ui)) {
    ui.horizontal_top(|ui| {
        let width = ui.available_width() - 90.0;
        ui.scope(|ui| {
            ui.set_width(width);
            ui.label(RichText::new(text).font(serif(21.0)));
        });
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), buttons);
    });
}

fn quiet(ui: &mut Ui, text: &str) {
    ui.add(egui::Label::new(RichText::new(text).color(PENCIL)).wrap());
}

fn bar(ui: &mut Ui, text: &str, numbers: &str, share: f32) {
    ui.add_space(8.0);
    ui.horizontal(|ui| {
        ui.label(text);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(RichText::new(numbers).color(PENCIL));
        });
    });
    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), 6.0), Sense::hover());
    ui.painter().rect_filled(rect, 0.0, WELL);
    let done = Rect::from_min_max(
        rect.min,
        pos2(
            rect.left() + rect.width() * share.clamp(0.0, 1.0),
            rect.bottom(),
        ),
    );
    ui.painter().rect_filled(done, 0.0, INK);
    let percent = f64::from(100.0 * share).round();
    response.widget_info(|| {
        let info = egui::WidgetInfo::labeled(egui::Role::ProgressIndicator, true, text);
        egui::WidgetInfo {
            value: Some(percent),
            ..info
        }
    });
}

fn progress(ui: &mut Ui, cx: &mut Cx) {
    let status = cx.status;
    let photos = count(status.all, "photo");
    let left = status.all - status.done;
    let (text, button) = match &status.state {
        State::Working if status.all == 0 => {
            ("Looking for photos".into(), Some(("Stop", Action::Stop)))
        }
        State::Working => (format!("Reading {photos}"), Some(("Stop", Action::Stop))),
        State::Stopping => ("Stopping".into(), None),
        State::Stopped => ("Stopped".into(), Some(("Go on", Action::GoOn))),
        State::Failed(_) => (
            "beaker had to stop".into(),
            Some(("Try again", Action::GoOn)),
        ),
        State::Idle if left > 0 => (
            format!("{} not read yet", count(left, "photo")),
            Some(("Go on", Action::GoOn)),
        ),
        State::Idle => (format!("Finished {photos}"), None),
    };
    title(ui, &text, |ui| {
        if let Some((text, action)) = button {
            if Button::new(text).look(Look::Main).show(ui).clicked() {
                cx.act(action);
            }
        }
    });
    match &status.state {
        State::Working => match status.left() {
            Some(left) => quiet(
                ui,
                &format!("About {left}. You can already look at everything that is done."),
            ),
            None => quiet(ui, "You can already look at everything that is done."),
        },
        State::Stopping => quiet(ui, "beaker finishes the photos it has started."),
        State::Stopped => quiet(ui, &format!("{} are not read yet.", count(left, "photo"))),
        State::Failed(problem) => drop(ui.label(RichText::new(problem).color(RED))),
        State::Idle => {}
    }
    if status.all > 0 && status.done < status.all {
        bar(
            ui,
            "Find birds and identify species",
            &status.numbers(),
            status.share(),
        );
    }
    if let Some((text, share)) = status.stage.text().filter(|_| status.is_working()) {
        match share {
            Some(share) => bar(ui, &text, "", share),
            None => quiet(ui, &text),
        }
    }
    if let Some(problem) = &status.nameless {
        ui.add_space(12.0);
        ui.label(
            RichText::new("Species are not identified")
                .color(RED)
                .font(crate::style::bold(15.0)),
        );
        quiet(ui, problem);
        if !status.is_working() && Button::new("Try again").fill(FILL).show(ui).clicked() {
            cx.act(Action::GoOn);
        }
    }
}

fn saving(ui: &mut Ui, cx: &mut Cx) {
    let status = cx.status;
    if let Some(stage) = &status.saving {
        let (text, share) = stage.text().unwrap_or(("Saving".into(), None));
        ui.add_space(12.0);
        bar(ui, &text, "", share.unwrap_or(0.0));
        if Button::new("Stop")
            .fill(FILL)
            .name("Stop saving")
            .show(ui)
            .clicked()
        {
            cx.act(Action::StopSaving);
        }
    }
    let Some(saved) = &status.saved else {
        return;
    };
    ui.add_space(18.0);
    widgets::heading(ui, "Saved files");
    match saved {
        Ok(saved) => {
            quiet(ui, &saved.text);
            for error in &saved.errors {
                ui.add(egui::Label::new(RichText::new(error).color(RED)).wrap());
            }
        }
        Err(problem) => drop(ui.add(egui::Label::new(RichText::new(problem).color(RED)).wrap())),
    }
    if Button::new("Dismiss").fill(FILL).show(ui).clicked() {
        cx.act(Action::Dismiss);
    }
}

fn problems(ui: &mut Ui, cx: &mut Cx) {
    for trouble in cx.status.trouble.iter().chain(&cx.status.lost) {
        ui.add_space(18.0);
        ui.add(egui::Label::new(RichText::new(trouble).color(RED)).wrap());
    }
    let failed = cx.status.failed;
    if failed == 0 {
        return;
    }
    ui.add_space(18.0);
    let title = format!("{} failed", count(failed, "photo"));
    ui.label(
        RichText::new(title)
            .color(RED)
            .font(crate::style::bold(15.0)),
    );
    // Nobody reads hundreds of them, and each takes time to draw.
    const MOST: usize = 100;
    for (photo, problem) in cx.collection.failed().take(MOST) {
        ui.add_space(3.0);
        let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 5.0), Sense::hover());
        widgets::line(
            ui.painter(),
            rect.left(),
            rect.right(),
            rect.top(),
            egui::Color32::from_gray(0xb5),
        );
        let one = &cx.collection.photos[photo];
        let name = ui.label(RichText::new(one.file_name()).font(crate::style::bold(15.0)));
        name.on_hover_text(one.source.path.display().to_string());
        ui.spacing_mut().item_spacing.y = 0.0;
        quiet(ui, problem);
    }
    if failed > MOST {
        quiet(ui, &format!("and {} more", grouped((failed - MOST) as u64)));
    }
    ui.add_space(10.0);
    if !cx.status.is_working()
        && Button::new("Try again")
            .fill(FILL)
            .name("Read the failed photos again")
            .show(ui)
            .clicked()
    {
        cx.act(Action::TryAgain);
    }
    ui.add_space(4.0);
    ui.label(
        RichText::new("beaker never changes your photos.")
            .font(sans(13.5))
            .color(PENCIL),
    );
}
