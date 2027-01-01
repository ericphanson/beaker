//! The settings, the files that are kept, and the list of keys. Every change applies at once.

use beaker::count;
use beaker::models::Role;
use beaker::session::Device;
use beaker::watch::megabytes;
use egui::{Color32, RichText, Sense, Ui};

use super::rules::Choosing;
use super::{choice, line, quiet, section, End, Sheet};
use crate::style::{bold, field, ink, pencil, red, SMALL, STAGES};
use crate::view::{Action, Cx};
use crate::widgets::{self, Button};
use crate::work::{self, Options};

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
    (
        "B",
        "Show or hide boxes, outlines, directions and bones of birds",
    ),
    ("Ctrl Z", "Undo; with Shift, redo"),
    (
        "Ctrl S",
        "Save photos, cutouts, names, ratings or the collage",
    ),
    ("Ctrl O", "Open a folder"),
];

/// The least confidence for a bird, and how many of 100 names should be right.
const BIRDS: [(Option<f32>, &str); 3] = [
    (Some(0.3), "Even a guess"),
    (None, "Normal"),
    (Some(0.7), "Only sure ones"),
];
const SURE: [(&str, &str); 2] = [("98", "98%, fewer names"), ("95", "95%, more names")];
#[cfg(not(target_arch = "wasm32"))]
const THREADS: [(Option<usize>, &str); 4] = [
    (None, "Automatic"),
    (Some(1), "1"),
    (Some(2), "2"),
    (Some(4), "4"),
];

/// Seconds after which a new series begins, and how many shots to keep of each.
const GAPS: [(f64, &str); 4] = [(1.0, "1 s"), (2.0, "2 s"), (5.0, "5 s"), (30.0, "30 s")];

/// The size of the kept files is worked out once each time the sheet is opened.
#[derive(Default)]
pub struct Page {
    bytes: Option<u64>,
    choosing: Choosing,
    /// The place for photos without one, as it was typed.
    near: Option<String>,
    /// Whether to begin there.
    pub wants_place: bool,
    /// Whether somebody has heard that their photos would be removed.
    #[cfg(target_arch = "wasm32")]
    is_warned: bool,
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
        self.analysis(ui, cx);
        section(ui, "Series");
        let rules = cx.settings.rules;
        let chosen = |k: Option<usize>| k.unwrap_or(usize::MAX);
        let gap = GAPS.iter().position(|(gap, _)| *gap == rules.gap);
        let title = "A new series begins after";
        if let Some(k) = choice(ui, title, &GAPS.map(|(_, text)| text), chosen(gap)) {
            change(cx, |settings| settings.rules.gap = GAPS[k].0);
        }
        self.choosing.keep(ui, cx);
        section(ui, "Appearance");
        let looks = [None, Some(false), Some(true)];
        let own = looks
            .iter()
            .position(|is_dark| *is_dark == cx.settings.is_dark);
        if let Some(k) = choice(ui, "Colors", &["Automatic", "Light", "Dark"], chosen(own)) {
            change(cx, |settings| settings.is_dark = looks[k]);
        }
        let names = ["Gray", "Light gray", "Black", "White"];
        let title = "Background behind single photos";
        if let Some(k) = choice(ui, title, &names, cx.settings.stage) {
            change(cx, |settings| settings.stage = k);
        }
        ui.add_space(6.0);
        let size = egui::vec2(ui.available_width(), 28.0);
        let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
        let color: Color32 = STAGES[cx.settings.stage.min(STAGES.len() - 1)];
        ui.painter().rect_filled(rect, 3.0, color);
        models(ui, cx);
        #[cfg(target_arch = "wasm32")]
        self.first_visit(ui, cx);
        self.files(ui, cx);
        if cx.frame.is_desk() {
            keys(ui);
        }
    }
}

impl Page {
    pub fn begin(&mut self) {
        *self = Self {
            wants_place: self.wants_place,
            ..Self::default()
        };
    }

    fn analysis(&mut self, ui: &mut Ui, cx: &mut Cx) {
        section(ui, "Finding birds");
        let options = &cx.settings.options;
        switches(
            ui,
            cx,
            &[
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
                (
                    "Technical quality",
                    "Scores the whole photo from 0 to 100, not the bird.",
                    options.quality,
                    |options, on| options.quality = on,
                ),
            ],
        );
        let own = BIRDS
            .iter()
            .position(|(least, _)| *least == cx.settings.options.confidence);
        let texts = BIRDS.map(|(_, text)| text);
        let title = "What counts as a bird";
        if let Some(k) = choice(ui, title, &texts, own.unwrap_or(usize::MAX)) {
            change(cx, |settings| settings.options.confidence = BIRDS[k].0);
        }
        section(ui, "Names");
        let options = &cx.settings.options;
        let (has_names, is_wild) = (options.names, !options.anywhere);
        switches(
            ui,
            cx,
            &[(
                "Name the species",
                "Uses the place and the date of the photo, if it has them.",
                has_names,
                |options, on| options.names = on,
            )],
        );
        if !has_names {
            return;
        }
        let wild: Switch = (
            "Wild birds",
            "Turn this off for zoos and pets. Then the place of the photo does not matter.",
            is_wild,
            |options, on| options.anywhere = !on,
        );
        switches(ui, cx, &[wild]);
        let own = SURE
            .iter()
            .position(|(sure, _)| *sure == cx.settings.options.sure);
        let texts = SURE.map(|(_, text)| text);
        if let Some(k) = choice(
            ui,
            "Names that are right",
            &texts,
            own.unwrap_or(usize::MAX),
        ) {
            change(cx, |settings| settings.options.sure = SURE[k].0.into());
        }
        if is_wild {
            self.place(ui, cx);
        }
    }

    /// The place to assume for photos that do not say where they were taken.
    fn place(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let own = cx.settings.options.near;
        let text = self.near.get_or_insert_with(|| {
            own.map_or(String::new(), |[latitude, longitude]| {
                format!("{latitude}, {longitude}")
            })
        });
        ui.add_space(12.0);
        let title = ui.label(RichText::new("Place of photos without one").font(bold(SMALL)));
        ui.add_space(4.0);
        let id = egui::Id::unique("place of photos");
        let field = widgets::search(ui, id, text, "Latitude, longitude", 46.0);
        if std::mem::take(&mut self.wants_place) {
            title.scroll_to_me(Some(egui::Align::Center));
            if cx.frame.is_desk() {
                field.request_focus();
            }
        }
        let place = place_in(text);
        // Each change starts the work again, so it waits until the place is complete.
        if field.lost_focus() && place != own && (place.is_some() || text.trim().is_empty()) {
            change(cx, |settings| settings.options.near = place);
        }
        ui.add_space(4.0);
        let is_wrong = place.is_none() && !text.trim().is_empty() && !field.has_focus();
        let (note, color) = match is_wrong {
            true => ("This is not a place. Write it like 52.37, 4.9.", red()),
            false => (
                "Maps show these numbers. Beaker names birds better if it knows the place.",
                pencil(),
            ),
        };
        quiet(ui, note, color);
    }
}

/// `52.37, 4.9`, also with a space instead of the comma.
fn place_in(text: &str) -> Option<[f64; 2]> {
    let parts = text.split([',', ' ']).filter(|part| !part.is_empty());
    let [latitude, longitude] = Vec::from_iter(parts)[..] else {
        return None;
    };
    let (latitude, longitude) = (latitude.parse().ok()?, longitude.parse().ok()?);
    let is_place = f64::abs(latitude) <= 90.0 && f64::abs(longitude) <= 180.0;
    is_place.then_some([latitude, longitude])
}

type Switch<'a> = (&'a str, &'a str, bool, fn(&mut Options, bool));

fn switches(ui: &mut Ui, cx: &mut Cx, all: &[Switch]) {
    for (title, note, is_on, set) in all {
        if line(ui, title, note, End::Check(*is_on)) {
            change(cx, |settings| set(&mut settings.options, !is_on));
        }
    }
}

/// The models with their sizes, and where they run.
fn models(ui: &mut Ui, cx: &mut Cx) {
    section(ui, "Models");
    let needed = [Role::Detect, Role::Identify, Role::Quality, Role::Cutout];
    let mut missing = 0;
    for role in needed {
        let (title, note) = super::models::about(role);
        let options = &cx.settings.options;
        let bytes = work::missing_of(role, options);
        let load = super::models::load(role, cx.status, options);
        let end = match (bytes, load) {
            (None, _) => "Downloaded".into(),
            (_, Some(load)) => load.numbers(),
            (Some(bytes), _) => format!("{} MB", megabytes(bytes)),
        };
        // A browser downloads all of them, and the analysis those that it needs.
        let is_needed = options.roles().contains(&role) && work::missing(role, options).is_some();
        if work::ASKS || is_needed {
            missing += bytes.unwrap_or(0);
        }
        line(ui, title, note, End::Text(&end));
    }
    if cx.status.is_fetching() {
        ui.add_space(8.0);
        let stop = Button::new("Stop").name("Stop the download").fill(field());
        if stop.show(ui).clicked() {
            cx.act(Action::Stop);
        }
    } else if missing > 0 && !cx.status.is_working() {
        ui.add_space(8.0);
        let text = format!("Download {} MB", megabytes(missing));
        if Button::new(&text).fill(field()).show(ui).clicked() {
            cx.act(Action::Download(true));
        }
    }
    if work::HAS_EXAMPLES {
        section(ui, "Speed on this device");
    }
    let devices = devices();
    let own = devices
        .iter()
        .position(|(device, _)| *device == cx.settings.options.device);
    let texts = Vec::from_iter(devices.iter().map(|(_, text)| *text));
    let title = "Where the models run";
    if let Some(k) = choice(ui, title, &texts, own.unwrap_or(usize::MAX)) {
        change(cx, |settings| settings.options.device = devices[k].0);
    }
    if work::HAS_EXAMPLES {
        fresh_examples(ui, cx);
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let own = THREADS
            .iter()
            .position(|(count, _)| *count == cx.settings.options.threads);
        let texts = THREADS.map(|(_, text)| text);
        let title = "How many cores they may use";
        if let Some(k) = choice(ui, title, &texts, own.unwrap_or(usize::MAX)) {
            change(cx, |settings| settings.options.threads = THREADS[k].0);
        }
    }
}

/// Those that this kind of computer can have.
fn devices() -> Vec<(Device, &'static str)> {
    let fastest = match cfg!(target_arch = "wasm32") {
        true => "GPU if possible",
        false => "The fastest",
    };
    Vec::from([
        (Device::Auto, fastest),
        (Device::Cpu, "CPU"),
        #[cfg(target_os = "macos")]
        (Device::Coreml, "CoreML"),
    ])
}

/// The website comes with the results for its examples. Whoever wants to see how fast the models are on their device can
/// have them analyzed again.
fn fresh_examples(ui: &mut Ui, cx: &mut Cx) {
    let is_on = cx.settings.options.fresh_examples;
    let note = match cx.has_examples {
        true => "Otherwise you see results that come with the website.",
        false => "They are back after \"Start over\" in the menu.",
    };
    ui.add_space(8.0);
    let title = "Analyze the example photos here";
    let set: fn(&mut Options, bool) = |options, on| options.fresh_examples = on;
    switches(ui, cx, &[(title, note, is_on, set)]);
    if !is_on || !cx.has_examples {
        return;
    }
    ui.add_space(8.0);
    let status = cx.status;
    if status.is_working() {
        let text = status.short().unwrap_or_else(|| status.short_numbers());
        return quiet(ui, &text, pencil());
    }
    let text = match status.took.zip(status.device) {
        Some((took, device)) if !status.has_rest() => {
            let (photos, seconds) = (count(status.all, "photo"), took.as_secs_f32());
            let place = if device == Device::Cpu { "CPU" } else { "GPU" };
            let download = match status.has_downloaded {
                true => ", with the download of the models",
                false => "",
            };
            format!("{photos} took {seconds:.1} seconds on the {place}{download}.")
        }
        _ => "Not all photos are analyzed.".into(),
    };
    quiet(ui, &text, pencil());
    ui.add_space(6.0);
    if Button::new("Analyze again")
        .fill(field())
        .show(ui)
        .clicked()
    {
        cx.act(Action::AnalyzeAgain);
    }
}

impl Page {
    /// Without this, what earlier visits have stored would make every comparison unfair.
    #[cfg(target_arch = "wasm32")]
    fn first_visit(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let photos = work::own().paths.len();
        ui.add_space(16.0);
        let (text, note, color) = match self.is_warned {
            true => (
                "Remove them and start",
                format!(
                    "This also removes {} and your choices from this browser. The files stay where they are.",
                    count(photos, "photo")
                ),
                red(),
            ),
            false => (
                "Start like a first visit",
                "Deletes everything that beaker has stored in this browser, such as the models, and loads the page \
                 again. The settings stay."
                    .into(),
                pencil(),
            ),
        };
        quiet(ui, &note, color);
        ui.add_space(6.0);
        if Button::new(text).fill(field()).show(ui).clicked() {
            if photos > 0 && !self.is_warned {
                self.is_warned = true;
            } else {
                cx.act(Action::StartAnew);
            }
        }
    }

    fn files(&mut self, ui: &mut Ui, cx: &mut Cx) {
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
                beaker::watch::grouped(megabytes(bytes))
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
