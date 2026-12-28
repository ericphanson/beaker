//! The settings, the files that are kept, and the list of keys. Every change applies at once.

use egui::{Color32, RichText, Sense, Ui};

use super::{choice, line, quiet, section, End, Sheet};
use crate::style::{field, ink, pencil, STAGES};
use crate::view::{Action, Cx};
use crate::widgets::{self, Button};
use crate::work::Options;

const KEYS: [(&str, &str); 14] = [
    ("/", "Find by name"),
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
    ("V", "Show only the best shots of each series"),
    ("1 to 5", "Give stars"),
    ("B", "Show or hide the boxes around birds"),
    ("Ctrl Z", "Undo; with Shift, redo"),
    ("Ctrl S", "Save your ratings to XMP files"),
    ("Ctrl O", "Open a folder"),
];

/// Seconds after which a new series begins, and how many shots to keep of each.
const GAPS: [(f64, &str); 4] = [(1.0, "1 s"), (2.0, "2 s"), (5.0, "5 s"), (30.0, "30 s")];
const KEEPS: [(u16, &str); 4] = [(1, "1"), (2, "2"), (3, "3"), (5, "5")];

/// The size of the kept files is worked out once each time the sheet is opened.
#[derive(Default)]
pub struct Page {
    bytes: Option<u64>,
}

fn change(cx: &mut Cx, change: impl FnOnce(&mut crate::settings::Settings)) {
    let mut settings = cx.settings.clone();
    change(&mut settings);
    cx.act(Action::Set(Box::new(settings)));
}

impl Sheet for Page {
    fn title(&self, _: &Cx) -> String {
        "Settings".into()
    }

    fn close(&self) -> &'static str {
        "Done"
    }

    fn is_tall(&self) -> bool {
        true
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        analysis(ui, cx);
        section(ui, "Series");
        let rules = cx.settings.rules;
        let chosen = |k: Option<usize>| k.unwrap_or(usize::MAX);
        let gap = GAPS.iter().position(|(gap, _)| *gap == rules.gap);
        let title = "A new series begins after";
        if let Some(k) = choice(ui, title, &GAPS.map(|(_, text)| text), chosen(gap)) {
            change(cx, |settings| settings.rules.gap = GAPS[k].0);
        }
        let keep = KEEPS.iter().position(|(keep, _)| *keep == rules.keep);
        let title = "Shots to keep of each series";
        if let Some(k) = choice(ui, title, &KEEPS.map(|(_, text)| text), chosen(keep)) {
            change(cx, |settings| settings.rules.keep = KEEPS[k].0);
        }
        section(ui, "Background behind single photos");
        ui.add_space(8.0);
        let names = ["Gray", "Light gray", "Black", "White"];
        if let Some(k) = choice(ui, "", &names, cx.settings.stage) {
            change(cx, |settings| settings.stage = k);
        }
        ui.add_space(6.0);
        let size = egui::vec2(ui.available_width(), 28.0);
        let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
        let color: Color32 = STAGES[cx.settings.stage.min(STAGES.len() - 1)];
        ui.painter().rect_filled(rect, 3.0, color);
        self.files(ui, cx);
        if cx.frame.is_desk() {
            keys(ui);
        }
    }
}

fn analysis(ui: &mut Ui, cx: &mut Cx) {
    section(ui, "Finding birds");
    let options = &cx.settings.options;
    type Set = fn(&mut Options, bool);
    let mut switches: Vec<(&str, &str, bool, Set)> = vec![
        (
            "Small birds",
            "Also searches each photo in parts. Takes several times as long.",
            options.small_birds,
            |options, on| options.small_birds = on,
        ),
        (
            "Look again at each bird",
            "Finds heads and eyes of small birds better. Takes longer for photos with many birds.",
            options.close_ups > 0,
            // As many as `beaker detect --close-ups`.
            |options, on| options.close_ups = if on { 8 } else { 0 },
        ),
    ];
    switches.insert(
        0,
        (
            "Name the species",
            "Uses the place and the date of the photo, if it has them.",
            options.names,
            |options, on| options.names = on,
        ),
    );
    switches.push((
        "Technical quality",
        "Scores the whole photo from 0 to 100, not the bird.",
        options.quality,
        |options, on| options.quality = on,
    ));
    for (title, note, is_on, set) in switches {
        if line(ui, title, note, End::Check(is_on)) {
            change(cx, |settings| set(&mut settings.options, !is_on));
        }
    }
}

impl Page {
    fn files(&mut self, ui: &mut Ui, cx: &mut Cx) {
        if let Some(reason) = crate::work::unavailable(beaker::models::Role::Cutout) {
            section(ui, "This device");
            ui.add_space(8.0);
            quiet(ui, reason, crate::style::pencil());
        }
        let Some(folder) = cx.kept.folder() else {
            return;
        };
        section(ui, "Cached files");
        ui.add_space(8.0);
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
             the next time. {size} You can delete these files at any time. Beaker makes them again when it needs them.",
            folder.display()
        );
        quiet(ui, &text, pencil());
        ui.add_space(6.0);
        let button = Button::new("Delete these files").fill(field());
        if bytes > 0 && button.show(ui).clicked() {
            cx.act(Action::DeleteKept);
            self.bytes = None;
        }
    }
}

fn keys(ui: &mut Ui) {
    section(ui, "Keys");
    ui.add_space(8.0);
    for (key, text) in KEYS {
        ui.horizontal(|ui| {
            ui.scope(|ui| {
                ui.set_min_width(76.0);
                widgets::key(ui, key);
            });
            ui.label(RichText::new(text).color(ink()));
        });
        ui.add_space(4.0);
    }
}
