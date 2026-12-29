//! Saves what somebody takes away: photos, birds, cutouts, names and ratings. One chooses by pictures of what one gets.

use beaker::count;
use beaker::sharpness::Verdict;
use beaker::watch::{grouped, megabytes};
use egui::{pos2, vec2, Color32, Rect, Sense, Stroke, StrokeKind, Ui, UiBuilder, WidgetInfo};

use super::{bar, choice, line, main, quiet, End, Sheet};
use crate::collection::{around, photos_of, Item, Within};
use crate::flock;
use crate::nav::Place;
use crate::save::{shots, Called, Part, Plan, What};
use crate::style::{blue, bold, field, ink, medium, pencil, red, sans, serif, SMALL};
use crate::view::{Action, Cx, Verb};
use crate::widgets::{self, link, Look};

const COLUMNS: usize = 4;
const GAP: f32 = 8.0;
/// The space between a picture and the frame that marks it.
const EDGE: f32 = 2.0;

/// Margins around birds, and backgrounds of cutouts.
const MARGINS: [(f32, &str); 3] = [(0.0, "None"), (0.25, "Some"), (0.75, "A lot")];
const GROUNDS: [(Option<[u8; 3]>, &str); 3] = [
    (None, "Transparent"),
    (Some([255; 3]), "White"),
    (Some([0; 3]), "Black"),
];
const CALLED: [Called; 3] = [Called::AsBefore, Called::BySpecies, Called::InFolders];

/// On a phone, this many photos are made ready before somebody asks, because phones share only files that exist.
#[cfg(target_arch = "wasm32")]
const AHEAD: usize = 40;

#[derive(Default)]
pub struct Save {
    /// What the view shows. The selection goes first.
    pub items: Vec<Item>,
    /// What to begin with, if the button that opened the sheet has said so.
    pub wanted: Option<What>,
    plan: Plan,
    /// The photos that somebody has chosen, and otherwise those that the page suggests.
    part: Option<Part>,
    usual: Part,
    /// On the page of species: the best photo of each instead of all.
    is_one_each: bool,
    is_more: bool,
    known: Option<Known>,
}

/// What a plan makes of the photos.
struct Known {
    version: u64,
    plan: Plan,
    items: Vec<Item>,
    /// Those of which there is a file.
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    photos: usize,
    first: Option<String>,
    files: usize,
    bytes: u64,
    /// `3 cutouts`
    count: String,
    command: Option<String>,
    text: String,
    /// A bird to show, one that is sharp if there is one.
    sample: Option<Item>,
    /// How many of the photos are among the best, and how many there are.
    best: [usize; 2],
    has_species: bool,
}

impl Save {
    /// Chooses what somebody most likely wants from the page that is open.
    pub fn begin(&mut self, cx: &Cx) {
        let is_species = cx.nav.place == Place::Species;
        let is_series = cx.nav.place == Place::Series;
        let plan = cx.settings.plan.clone();
        let one = cx.nav.photo();
        let what = match one.map(|item| item.bird) {
            None | Some(None) => What::Photos,
            Some(_) => What::Cutouts,
        };
        *self = Self {
            plan: Plan {
                what: self.wanted.take().unwrap_or(what),
                called: match is_species && one.is_none() {
                    true => Called::BySpecies,
                    false => Called::AsBefore,
                },
                ..plan
            },
            usual: match is_series && one.is_none() {
                true => Part::Best,
                false => Part::All,
            },
            ..Self::default()
        };
    }

    fn chosen(&self, cx: &Cx) -> Vec<Item> {
        cx.chosen(|| match has_species_page(cx) && !self.is_one_each {
            true => all_of(cx),
            false => self.items.clone(),
        })
    }

    fn look(&mut self, cx: &Cx) {
        let items = self.chosen(cx);
        let all = photos_of(items.iter().copied());
        let best = all.iter().filter(|&&photo| cx.collection.keeps(photo));
        let best = [best.count(), all.len()];
        self.plan.part = self.part.unwrap_or(match self.plan.what {
            // Whoever wants to know which photos are bad needs a list of all.
            what if best[0] == 0 || !what.is_picture() => Part::All,
            _ => self.usual,
        });
        let version = cx.collection.version();
        let is_known = |known: &Known| {
            known.version == version && known.plan == self.plan && known.items == items
        };
        if self.known.as_ref().is_some_and(is_known) {
            return;
        }
        let shots = shots(cx.collection, &items, &self.plan);
        let names = Vec::from_iter(self.plan.names(&shots).into_iter().flatten());
        let is_all = all.len() == cx.collection.photos.len();
        let folder = cx
            .folder
            .filter(|_| is_all)
            .map(|folder| vec![folder.to_path_buf()]);
        let path = |&photo: &usize| cx.collection.photos[photo].source.path.clone();
        let paths = folder.unwrap_or_else(|| all.iter().map(path).collect());
        let paths = paths
            .into_iter()
            .map(|path| match cfg!(target_arch = "wasm32") {
                // A browser does not say where a file is.
                true => path.file_name().unwrap_or_default().into(),
                false => path,
            });
        let paths = Vec::from_iter(paths);
        let (options, rules) = (&cx.settings.options, &cx.settings.rules);
        let has_text = self.plan.what == What::Names && self.plan.is_text;
        let text = self.plan.sum(&shots).filter(|_| has_text);
        self.known = Some(Known {
            version,
            photos: shots.len(),
            files: names.len(),
            first: names.into_iter().next(),
            bytes: self.plan.bytes(&shots),
            count: self.plan.count(&shots),
            command: match self.plan.is_by_hand(cx.collection, &all) {
                true => None,
                false => self.plan.command(&paths, options, rules),
            },
            text: text.map_or(String::new(), |(_, text)| {
                String::from_utf8_lossy(&text).into()
            }),
            sample: sample(cx, &items),
            best,
            has_species: items
                .iter()
                .any(|&item| cx.collection.name(item).1.is_some()),
            plan: self.plan.clone(),
            items,
        });
    }

    /// What was saved last, or is being saved now, if it is what the sheet shows.
    fn is_mine(&self, cx: &Cx) -> bool {
        let (Some(known), Some((plan, items))) = (&self.known, &cx.status.saved_what) else {
            return false;
        };
        *plan == known.plan && *items == known.items
    }

    fn act(&self) -> Option<Action> {
        let known = self.known.as_ref().filter(|known| known.files > 0)?;
        Some(Action::Save(
            Box::new(known.plan.clone()),
            known.items.clone(),
        ))
    }
}

/// Whether the page has one tile for each species.
fn has_species_page(cx: &Cx) -> bool {
    let is_list = cx.nav.place == Place::Species && cx.nav.within() == Within::Everything;
    is_list && cx.nav.photo().is_none()
}

fn all_of(cx: &Cx) -> Vec<Item> {
    let kinds = cx.shown.kinds.iter();
    kinds.flat_map(|kind| kind.items.iter().copied()).collect()
}

/// The bird that shows best what one gets.
fn sample(cx: &Cx, items: &[Item]) -> Option<Item> {
    let few = items.iter().take(200).copied();
    let birds = few.filter(|item| item.bird.is_some());
    let worth = |item: &Item| {
        let bird = &cx.collection.photos[item.photo].birds()[item.bird.unwrap_or(0)];
        let judged = bird.sharpness.map(|judged| judged.verdict);
        let is_sharp = bird.head.is_some() && judged == Some(Verdict::Sharp);
        (is_sharp, std::cmp::Reverse(item.photo))
    };
    let first = items.first().copied();
    birds.max_by_key(worth).or(first)
}

impl Sheet for Save {
    fn title(&self, cx: &Cx) -> String {
        let items = self.chosen(cx);
        if items.len() == 1 && cx.nav.photo().is_some() {
            return "Save this photo".into();
        }
        let selected = if cx.collection.selection.is_empty() {
            ""
        } else {
            "selected "
        };
        let photos = match (&self.known, self.plan.part) {
            (Some(known), Part::Best) => known.best[0],
            (Some(known), Part::Others) => known.best[1] - known.best[0],
            _ => photos_of(items).len(),
        };
        format!("Save {}", count(photos, &format!("{selected}photo")))
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        self.look(cx);
        let before = self.plan.clone();
        ui.add_space(6.0);
        self.kinds(ui, cx);
        self.which(ui, cx);
        self.options(ui);
        self.look(cx);
        self.result(ui, cx);
        if self.plan != before {
            let plan = self.plan.clone();
            let mut settings = cx.settings.clone();
            settings.plan = plan;
            cx.act(Action::Set(Box::new(settings)));
        }
        #[cfg(target_arch = "wasm32")]
        self.make_ahead(ui, cx);
    }

    /// Two rows of pictures, two choices below them, and which files that makes.
    fn fixed(&self, width: f32) -> Option<f32> {
        Some(0.4 * width + 390.0)
    }

    fn foot(&self, cx: &Cx) -> Vec<Verb> {
        let Some(known) = &self.known else {
            return Vec::new();
        };
        let is_mine = self.is_mine(cx);
        let progress = cx.status.progress().filter(|_| is_busy(cx) || is_mine);
        if let Some((text, _)) = progress {
            let mut verbs = vec![Verb::new("Stop", Action::StopSaving)];
            if !cx.frame.is_desk() {
                verbs.push(Verb::new(short(&text), Action::StopSaving).look(Look::Off));
            }
            return verbs;
        }
        let is_there = matches!(&cx.status.saved, Some(Ok(saved)) if !saved.text.is_empty());
        let is_kept = cfg!(target_arch = "wasm32") || cx.status.handed.is_none();
        if is_mine && is_there && is_kept {
            let count = &known.count;
            let download = Verb::new(format!("Download {count}"), Action::HandOver(false));
            return match can_share_files() {
                true => vec![
                    Verb::new("Download", Action::HandOver(false)),
                    main(format!("Share {count}"), Action::HandOver(true)),
                ],
                false => vec![download.look(Look::Main)],
            };
        }
        let Some(act) = self.act() else {
            return Vec::new();
        };
        let text = match known.plan.what {
            _ if shares(&known.plan) => format!("Prepare {}", known.count),
            _ if cfg!(target_arch = "wasm32") => format!("Download {}", known.count),
            What::Ratings => format!("Write {}", known.count),
            _ => format!("Save {}…", known.count),
        };
        vec![main(text, act)]
    }
}

/// On a computer, one save follows the other. In a browser, a new one takes the place of the last.
fn is_busy(cx: &Cx) -> bool {
    !cfg!(target_arch = "wasm32") && cx.status.saving.is_some()
}

/// `Preparing 2 of 8`, for a button.
fn short(text: &str) -> String {
    let (doing, numbers) = text.split_once(": ").unwrap_or((text, ""));
    let [doing, numbers] = [(doing, " "), (numbers, ", ")]
        .map(|(text, end)| text.split(end).next().unwrap_or_default());
    format!("{doing} {numbers}").trim_end().into()
}

fn can_share_files() -> bool {
    #[cfg(target_arch = "wasm32")]
    return crate::web::can_share_files();
    #[cfg(not(target_arch = "wasm32"))]
    false
}

/// Whether the files go to the share sheet of a phone.
pub fn shares(plan: &Plan) -> bool {
    #[cfg(target_arch = "wasm32")]
    {
        let (name, mime) = match plan.what {
            What::Names if plan.is_text => ("a.txt", "text/plain"),
            What::Names => ("a.csv", "text/csv"),
            What::Ratings | What::Data => return false,
            _ => ("a.jpg", "image/jpeg"),
        };
        crate::web::can_share(name, mime)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = plan;
        false
    }
}

impl Save {
    #[cfg(target_arch = "wasm32")]
    fn make_ahead(&self, ui: &Ui, cx: &mut Cx) {
        let Some(known) = &self.known else {
            return;
        };
        let needs_model = known.plan.what == What::Cutouts;
        let is_light = known.photos <= AHEAD && !needs_model;
        let is_free = !self.is_mine(cx) && !ui.input(|input| input.pointer.any_down());
        if is_light && is_free && shares(&known.plan) {
            if let Some(act) = self.act() {
                cx.act(act);
            }
        }
    }

    /// One picture for each of `What::ALL`, in two rows.
    fn kinds(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let sample = self.known.as_ref().and_then(|known| known.sample);
        let has_birds = sample.is_some_and(|item| item.bird.is_some());
        let width = (ui.available_width() - GAP * (COLUMNS - 1) as f32) / COLUMNS as f32;
        let size = vec2(width, 0.8 * width + 26.0);
        ui.spacing_mut().item_spacing = vec2(GAP, GAP);
        for row in What::ALL.chunks(COLUMNS) {
            ui.horizontal(|ui| {
                for &what in row {
                    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
                    let is_possible = match what {
                        What::Photos | What::Data | What::Names => true,
                        _ => has_birds,
                    };
                    let is_on = self.plan.what == what;
                    let picture = rect.with_max_y(rect.bottom() - 26.0);
                    let builder = UiBuilder::new()
                        .max_rect(picture.shrink(EDGE))
                        .id_salt(what.title());
                    let mut child = ui.new_child(builder);
                    if !is_possible {
                        child.multiply_opacity(0.35);
                    }
                    example(&mut child, cx, picture.shrink(EDGE), what, sample);
                    let color = if is_possible { ink() } else { pencil() };
                    let font = if is_on { bold(SMALL) } else { medium(SMALL) };
                    let text = widgets::elided(ui.painter(), what.title(), font, color, width);
                    let at = pos2(
                        rect.center().x - text.size().x / 2.0,
                        picture.bottom() + 4.0,
                    );
                    ui.painter().galley(at, text, color);
                    if is_on {
                        let line = Stroke::new(3.0_f32, blue());
                        let outside = StrokeKind::Middle;
                        ui.painter().rect_stroke(picture, 0.0, line, outside);
                    }
                    widgets::focus_ring(ui, &response, rect);
                    let role = egui::Role::RadioButton;
                    response.widget_info(|| WidgetInfo::selected(role, true, is_on, what.title()));
                    if response.clicked() {
                        (self.plan.what, self.is_more) = (what, false);
                    }
                }
            });
        }
    }

    fn which(&mut self, ui: &mut Ui, cx: &Cx) {
        ui.spacing_mut().item_spacing.y = 4.0;
        let title = "Which photos";
        let number = |start: &str, photos: usize| format!("{start} {}", grouped(photos as u64));
        if !has_species_page(cx) {
            let [best, all] = self.known.as_ref().map_or([0; 2], |known| known.best);
            if best > 0 && best < all {
                let texts = [
                    number("All", all),
                    number("The best", best),
                    number("The other", all - best),
                ];
                let texts = texts.each_ref().map(String::as_str);
                let chosen = Part::ALL.iter().position(|part| *part == self.plan.part);
                if let Some(k) = choice(ui, title, &texts, chosen.unwrap_or(0)) {
                    self.part = Some(Part::ALL[k]);
                }
            }
            return;
        }
        if !cx.collection.selection.is_empty() {
            return;
        }
        let [one_each, all] =
            [&self.items, &all_of(cx)].map(|items| photos_of(items.iter().copied()).len());
        if one_each < all {
            let texts = [&number("All", all), "The best of each"];
            if let Some(k) = choice(ui, title, &texts, usize::from(self.is_one_each)) {
                self.is_one_each = k == 1;
            }
        }
    }

    fn options(&mut self, ui: &mut Ui) {
        let has_species = self.known.as_ref().is_some_and(|known| known.has_species);
        let plan = &mut self.plan;
        let place = |found: Option<usize>| found.unwrap_or(usize::MAX);
        ui.spacing_mut().item_spacing.y = 4.0;
        match plan.what {
            What::Birds | What::Heads => {
                let chosen = MARGINS
                    .iter()
                    .position(|(margin, _)| *margin == plan.margin);
                let texts = MARGINS.map(|(_, text)| text);
                if let Some(k) = choice(ui, "Room around it", &texts, place(chosen)) {
                    plan.margin = MARGINS[k].0;
                }
            }
            What::Cutouts => {
                let chosen = GROUNDS
                    .iter()
                    .position(|(color, _)| *color == plan.background);
                let texts = GROUNDS.map(|(_, text)| text);
                if let Some(k) = choice(ui, "Background", &texts, place(chosen)) {
                    plan.background = GROUNDS[k].0;
                }
            }
            What::Names => {
                let texts = ["Table", "List of species"];
                if let Some(k) = choice(ui, "Format", &texts, usize::from(plan.is_text)) {
                    plan.is_text = k == 1;
                }
            }
            What::Ratings => {
                ui.add_space(6.0);
                let note = match plan.part {
                    Part::All => "5 for the photos to keep, 1 for the others",
                    Part::Best => "5, because you keep these photos",
                    Part::Others => "1, because you do not keep these photos",
                };
                if line(ui, "Stars", note, End::Check(plan.stars)) {
                    plan.stars = !plan.stars;
                }
                let note = "The species as keywords";
                if line(ui, "Names", note, End::Check(plan.keywords)) {
                    plan.keywords = !plan.keywords;
                }
            }
            What::Photos | What::Boxes | What::Data => {}
        }
        if !plan.what.is_picture() {
            return;
        }
        let is_named = plan.called != Called::AsBefore;
        if has_species && (self.is_more || is_named || plan.what == What::Photos) {
            let texts = ["As they are", "Species first", "In folders"];
            // A share sheet knows no folders.
            let texts = &texts[..if shares(plan) { 2 } else { 3 }];
            let chosen = CALLED.iter().position(|called| *called == plan.called);
            if let Some(k) = choice(ui, "File names", texts, place(chosen)) {
                plan.called = CALLED[k];
            }
        }
        if self.is_more && plan.what == What::Cutouts {
            let texts = ["The bird", "The whole photo"];
            if let Some(k) = choice(ui, "As large as", &texts, usize::from(!plan.is_trimmed)) {
                plan.is_trimmed = k == 0;
            }
            ui.add_space(6.0);
            let note = "A second picture with the birds in white, for other programs";
            if line(ui, "Also save the mask", note, End::Check(plan.has_mask)) {
                plan.has_mask = !plan.has_mask;
            }
        }
        let has_more = matches!(
            plan.what,
            What::Birds | What::Heads | What::Cutouts | What::Boxes
        );
        let has_more = has_more && (plan.what == What::Cutouts || has_species && !is_named);
        if has_more && !self.is_more {
            ui.add_space(6.0);
            self.is_more = link(ui, "More options").clicked();
        }
    }

    /// Which files that makes, how far they are, and what became of them.
    fn result(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let Some(known) = &self.known else {
            return;
        };
        let plan = &known.plan;
        ui.add_space(14.0);
        ui.spacing_mut().item_spacing.y = 3.0;
        let is_mine = self.is_mine(cx);
        let size = match megabytes(known.bytes) {
            0 => "less than 1 MB".to_string(),
            bytes => format!("about {} MB", grouped(bytes)),
        };
        match (&known.first, known.files) {
            (Some(first), files) => {
                let width = ui.available_width();
                let font = sans(crate::style::BODY);
                let shown = widgets::lines(ui.painter(), first, font, ink(), width, 2, None);
                let size_of_it = vec2(width, shown.size().y);
                let (rect, response) = ui.allocate_exact_size(size_of_it, Sense::hover());
                response.widget_info(|| WidgetInfo::labeled(egui::Role::Label, true, first));
                ui.painter().galley(rect.min, shown, ink());
                let text = match files {
                    1 => capital(&size),
                    files => format!("and {}, {size}", count(files - 1, "more file")),
                };
                // On a phone there may be no room below it, and nothing should move.
                let is_done = is_mine && !cx.frame.is_desk();
                match cx.status.outcome().filter(|_| is_done) {
                    Some(text) => quiet(ui, &text, ink()),
                    None => quiet(ui, &text, pencil()),
                }
            }
            (None, _) => {
                let text = match plan.what {
                    What::Ratings => "None of these photos has a rating or a species yet.",
                    What::Heads => "No heads were found in these photos.",
                    _ => "No birds were found in these photos.",
                };
                quiet(ui, text, pencil());
            }
        }
        if is_mine || is_busy(cx) {
            outcome(ui, cx);
        }
        let note = match plan.what {
            What::Names if !plan.is_text => "For Excel, Numbers and other spreadsheets.",
            What::Data => {
                "Everything that beaker found, for the command and for your own programs."
            }
            What::Ratings if cfg!(target_arch = "wasm32") => {
                "Put them next to your photos. Lightroom, darktable and digiKam read them."
            }
            What::Ratings => {
                "They go next to your photos. Lightroom, darktable and digiKam read them."
            }
            _ => "",
        };
        if !note.is_empty() {
            quiet(ui, note, pencil());
        }
        let mut copy = None;
        if !known.text.is_empty() {
            copy = link(ui, "Copy the list")
                .clicked()
                .then(|| known.text.clone());
        }
        // Nobody has a terminal on a phone.
        if let Some(command) = known.command.as_ref().filter(|_| cx.frame.is_desk()) {
            ui.add_space(4.0);
            if link(ui, "Copy as a command").clicked() {
                copy = Some(command.clone());
            }
        }
        if let Some(text) = copy {
            cx.act(Action::CopyText(text));
        }
        ui.add_space(6.0);
    }
}

fn capital(text: &str) -> String {
    crate::view::photo::capital(text)
}

/// The progress, and what failed.
fn outcome(ui: &mut Ui, cx: &mut Cx) {
    let status = cx.status;
    match status.progress() {
        Some((text, share)) if cx.frame.is_desk() => bar(ui, &text, "", share),
        Some((_, share)) => drop(crate::frame::progress(ui, share)), // The button has the numbers
        None => {}
    }
    if cx.frame.is_desk() {
        if let Some(text) = status.outcome() {
            ui.add_space(6.0);
            super::say(ui, &text);
        }
    }
    let errors = match &status.saved {
        Some(Ok(saved)) => &saved.errors[..],
        Some(Err(problem)) => std::slice::from_ref(problem),
        None => &[],
    };
    const MOST: usize = 20;
    for error in errors.iter().take(MOST) {
        quiet(ui, error, red());
    }
    if errors.len() > MOST {
        quiet(ui, &format!("and {} more", errors.len() - MOST), red());
    }
}

/// A picture of what one gets.
fn example(ui: &mut Ui, cx: &mut Cx, rect: Rect, what: What, sample: Option<Item>) {
    let shape = rect.aspect_ratio();
    let Some(item) = sample else {
        ui.painter().rect_filled(rect, 0.0, field());
        return;
    };
    let one = &cx.collection.photos[item.photo];
    let (size, bird) = (one.size(), item.bird.map(|bird| one.birds()[bird].clone()));
    let close = |is_head: bool, share: f32| {
        let (size, bird) = (size?, bird.as_ref()?);
        Some(around(size, bird, is_head, shape, share))
    };
    let text = |text: &str, font: egui::FontId, down: f32| {
        let painter = ui.painter();
        let shown = widgets::elided(painter, text, font, ink(), rect.width() - 10.0);
        let at = rect.left_center() + vec2(6.0, down - shown.size().y / 2.0);
        painter.galley(at, shown, ink());
    };
    match what {
        What::Photos => cx.paint(ui, rect, item.photo, whole(size, shape)),
        What::Birds => cx.paint(ui, rect, item.photo, close(false, 0.8)),
        What::Heads => cx.paint(ui, rect, item.photo, close(true, 0.7)),
        What::Cutouts => {
            ui.painter().rect_filled(rect, 0.0, field());
            flock::one(ui, rect.shrink(3.0), &one.file_name());
        }
        What::Boxes => {
            let part = whole(size, shape);
            cx.paint(ui, rect, item.photo, part);
            if let (Some(part), Some(bird)) = (part, &bird) {
                let scale = rect.width() / part.width as f32;
                let corner = rect.min - vec2(part.x as f32, part.y as f32) * scale;
                let painter = ui.painter().with_clip_rect(rect);
                for part in [Some(&bird.body), bird.head.as_ref()].into_iter().flatten() {
                    let [min, max] = [
                        vec2(part.bbox.x1, part.bbox.y1),
                        vec2(part.bbox.x2, part.bbox.y2),
                    ];
                    let place = Rect::from_min_max(corner + min * scale, corner + max * scale);
                    let line = Stroke::new(2.0_f32, Color32::WHITE);
                    painter.rect_stroke(place, 0.0, line, StrokeKind::Middle);
                }
            }
        }
        What::Names => {
            ui.painter().rect_filled(rect, 0.0, field());
            let mut names: Vec<String> = Vec::new();
            let is_one = cx.nav.photo().is_some();
            let kinds = cx
                .shown
                .kinds
                .iter()
                .filter(|kind| kind.is_species() && !is_one);
            for kind in kinds {
                names.push(kind.title().to_string());
                if names.len() == 3 {
                    break;
                }
            }
            if names.is_empty() {
                names.push(cx.collection.title_of(item));
            }
            let middle = (names.len() - 1) as f32 / 2.0;
            for (k, name) in names.iter().enumerate() {
                text(name, serif(SMALL), 19.0 * (k as f32 - middle));
            }
        }
        What::Ratings => {
            ui.painter().rect_filled(rect, 0.0, field());
            let step = rect.width() / 6.0;
            for k in 0..5 {
                let at = rect.center() + vec2(step * (k as f32 - 2.0), 0.0);
                widgets::star(ui.painter(), at, 0.45 * step, ink(), true);
            }
        }
        What::Data => {
            ui.painter().rect_filled(rect, 0.0, field());
            let shown = ui.painter().layout_no_wrap("{ }".into(), sans(26.0), ink());
            let at = rect.center() - shown.size() / 2.0;
            ui.painter().galley(at, shown, ink());
        }
    }
}

/// The middle of a photo in the shape of a tile.
fn whole(size: Option<[u32; 2]>, shape: f32) -> Option<beaker::geometry::PixelRect> {
    let [width, height] = size?;
    let wide = (height as f32 * shape).min(width as f32);
    let high = wide / shape;
    Some(beaker::geometry::PixelRect {
        x: ((width as f32 - wide) / 2.0) as u32,
        y: ((height as f32 - high) / 2.0) as u32,
        width: wide.max(1.0) as u32,
        height: high.max(1.0) as u32,
    })
}
