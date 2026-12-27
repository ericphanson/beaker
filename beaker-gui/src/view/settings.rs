//! The settings, the files that are kept, and the list of keys.

use egui::{Color32, RichText, ScrollArea, Ui};

use super::{Action, Cx, View};
use crate::collection::Item;
use crate::style::{sans, serif, INK, MARGIN, PENCIL, STAGES};
use crate::widgets::{self, Button};
use crate::work::Options;

const KEYS: [(&str, &str); 14] = [
    ("/", "Search"),
    ("F", "Show or hide the filters"),
    ("Esc", "Back"),
    ("Arrows", "Go from picture to picture"),
    ("Enter", "Open a picture"),
    (
        "Space",
        "Select a picture; at a single photo, switch to 100%",
    ),
    ("[  ]", "Previous and next species"),
    ("K  X  U", "Keep, reject, or leave the choice to beaker"),
    ("V", "Show only the photos to keep of each series"),
    ("1 to 5", "Give stars"),
    ("B", "Show or hide the boxes around birds"),
    ("Ctrl Z", "Undo; with Shift, redo"),
    ("Ctrl S", "Save your ratings to XMP files"),
    ("Ctrl O", "Open a folder"),
];

/// The size of the kept files is worked out once each time the page is opened.
#[derive(Default)]
pub struct Page {
    bytes: Option<u64>,
}

impl Page {
    pub fn close(&mut self) {
        self.bytes = None;
    }
}

impl View for Page {
    fn sentence(&mut self, ui: &mut Ui, cx: &mut Cx) {
        widgets::said(ui, "Settings");
        ui.add_space(8.0);
        if Button::new("Done").key("Esc").show(ui).clicked() {
            cx.act(Action::Settings);
        }
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let area = ScrollArea::vertical().auto_shrink(false);
        area.show(ui, |ui| {
            egui::Frame::NONE
                .inner_margin(egui::Margin::symmetric(MARGIN as i8, 0))
                .show(ui, |ui| {
                    ui.set_max_width(ui.available_width().min(620.0));
                    analysis(ui, cx);
                    background(ui, cx);
                    self.files(ui, cx);
                    if !widgets::is_narrow(ui) {
                        keys(ui);
                    }
                    ui.add_space(24.0);
                });
        });
    }

    fn all(&self, _: &Cx) -> Vec<Item> {
        Vec::new()
    }

    fn bottom(&mut self, _: &mut Ui, _: &mut Cx) {}
}

fn section(ui: &mut Ui, title: &str) {
    ui.add_space(22.0);
    ui.label(RichText::new(title).font(serif(19.0)));
    let (rect, _) =
        ui.allocate_exact_size(egui::vec2(ui.available_width(), 6.0), egui::Sense::hover());
    widgets::line(ui.painter(), rect.left(), rect.right(), rect.top(), INK);
}

fn explain(ui: &mut Ui, text: &str) {
    ui.add(egui::Label::new(RichText::new(text).font(sans(13.5)).color(PENCIL)).wrap());
}

fn analysis(ui: &mut Ui, cx: &mut Cx) {
    section(ui, "Analysis");
    let options = &cx.settings.options;
    let mut switch =
        |ui: &mut Ui, text: &str, note: &str, is_on: bool, set: fn(&mut Options, bool)| {
            ui.scope(|ui| {
                ui.spacing_mut().item_spacing.y = 0.0;
                if widgets::check(ui, text, is_on, None) {
                    let mut settings = cx.settings.clone();
                    set(&mut settings.options, !is_on);
                    cx.actions.push(Action::Set(Box::new(settings)));
                }
                // Below the text beside the box.
                let margin = egui::Margin {
                    left: 23,
                    ..egui::Margin::ZERO
                };
                egui::Frame::NONE
                    .inner_margin(margin)
                    .show(ui, |ui| explain(ui, note));
            });
            ui.add_space(4.0);
        };
    switch(
        ui,
        "Identify the species",
        "Uses the location and date of the photo, if available.",
        options.names,
        |options, on| {
            options.names = on;
        },
    );
    switch(
        ui,
        "Look for small birds",
        "Also searches each photo in parts. Takes several times as long.",
        options.small_birds,
        |options, on| {
            options.small_birds = on;
        },
    );
    let note =
        "Finds heads and eyes of small birds better. Takes longer for photos with many birds.";
    switch(
        ui,
        "Run detection again on each bird",
        note,
        options.close_ups > 0,
        |options, on| {
            // As many as `beaker detect --close-ups`.
            options.close_ups = if on { 8 } else { 0 };
        },
    );
    let note = "From 0 to 100. Scores the whole photo, not the bird.";
    switch(
        ui,
        "Score the technical quality of photos",
        note,
        options.quality,
        |options, on| options.quality = on,
    );
}

fn background(ui: &mut Ui, cx: &mut Cx) {
    section(ui, "Background behind single photos");
    ui.horizontal(|ui| {
        for (k, name) in ["Gray", "Light gray", "Black", "White"]
            .into_iter()
            .enumerate()
        {
            if Button::new(name)
                .on(cx.settings.stage == k)
                .show(ui)
                .clicked()
            {
                let mut settings = cx.settings.clone();
                settings.stage = k;
                cx.act(Action::Set(Box::new(settings)));
            }
        }
        let (rect, _) = ui.allocate_exact_size(egui::vec2(48.0, 32.0), egui::Sense::hover());
        let color: Color32 = STAGES[cx.settings.stage.min(STAGES.len() - 1)];
        ui.painter().rect_filled(rect, 3.0, color);
    });
}

impl Page {
    fn files(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let Some(folder) = cx.kept.folder() else {
            return;
        };
        section(ui, "Cached files");
        let bytes = *self.bytes.get_or_insert_with(|| cx.kept.bytes());
        let size = match bytes {
            0 => "There are none at the moment.".into(),
            1..1_000_000 => "They take up less than 1 MB.".into(),
            _ => format!(
                "They take up {} MB.",
                beaker::watch::grouped(beaker::watch::megabytes(bytes))
            ),
        };
        let text = format!(
            "The results of the analysis and small copies of your photos are in {}, so that a folder opens at once \
             the next time. {size} You can delete these files at any time. beaker makes them again when it needs them.",
            folder.display()
        );
        ui.add(egui::Label::new(text).wrap());
        ui.add_space(4.0);
        if bytes > 0 && Button::new("Delete these files").show(ui).clicked() {
            cx.act(Action::DeleteKept);
            self.bytes = None;
        }
    }
}

fn keys(ui: &mut Ui) {
    section(ui, "Keys");
    for (key, text) in KEYS {
        ui.horizontal(|ui| {
            ui.scope(|ui| {
                ui.set_min_width(76.0);
                widgets::key(ui, key);
            });
            ui.label(text);
        });
    }
}
