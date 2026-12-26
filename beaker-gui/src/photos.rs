//! The open photos: bars with words and buttons, the large photo, and the strip of its series.

use std::collections::{hash_map::Entry, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver, SyncSender, TryRecvError};
use std::sync::Arc;
use std::time::{Duration, Instant};

use beaker::commands::cull::Place;
use beaker::commands::left_out;
use beaker::models::{self, Role};
use beaker::photo::Source;
use beaker::report::count;
use egui::{
    text::LayoutJob, Align, Align2, Button, Color32, Event, FontId, Key, Label, Layout, Modifiers,
    Painter, Pos2, Rect, RichText, Stroke, TextFormat, TextureHandle, Vec2,
};

use crate::choice::Choice;
use crate::picture::{Picture, EVERYTHING};
use crate::style::{GROUND, QUIET, RED, TEXT};
use crate::work::{self, Full, News, Post, Saved, Target, Unnamed};

/// Memory for photos with all their pixels, in bytes. The one shown and its two neighbours are at hand
/// in any case.
const AT_HAND: u64 = 600_000_000;
/// Photos that are read at a time for the window, beside those that are judged.
const READERS: usize = 2;
const THUMBNAIL_HEIGHT: f32 = 88.0;

const KEYS: &str = "← → shot    ↑ ↓ series    Space 100%    K keep    X reject    \
    U leave to beaker    B boxes and sharpness    V only the kept    S save";

/// Until a look at how far a download is.
const SOON: Duration = Duration::from_millis(200);

pub struct Photos {
    /// What was opened.
    paths: Vec<PathBuf>,
    news: Receiver<News>,
    post: Post,
    reading: HashSet<usize>,
    state: State,
    pub choice: Choice,
    left_out: String,
    thumbnails: HashMap<usize, TextureHandle>,
    full: HashMap<usize, Result<Arc<Full>, String>>,
    picture: Picture,
    /// The photo that `picture` showed last.
    shown: Option<usize>,
    /// Where the strip was last scrolled to: the place there, and the photo.
    scrolled_to: Option<(usize, usize)>,
    names: Option<Names>,
    /// Why there are none.
    nameless: Option<String>,
    saving: Option<Saving>,
}

enum State {
    Looking,
    /// Since the first photo was judged.
    Judging(Option<Instant>),
    Done,
    Stopped(String),
}

/// The species, once the photographer has asked for them.
struct Names {
    jobs: SyncSender<Unnamed>,
    /// `None` while the birds of a photo are looked up.
    known: HashMap<usize, Option<String>>,
}

/// The dialog with the ways to save.
#[derive(Default)]
struct Saving {
    folder: Option<Receiver<Vec<PathBuf>>>,
    /// The share of the photos that is done.
    progress: Option<f32>,
    result: Option<Result<Saved, String>>,
}

impl Photos {
    /// Opens photos and folders and has them judged.
    pub fn open(paths: Vec<PathBuf>, ctx: &egui::Context) -> Self {
        let photos = Self::new(paths, ctx);
        work::judge(photos.paths.clone(), photos.post.clone());
        photos
    }

    fn new(paths: Vec<PathBuf>, ctx: &egui::Context) -> Self {
        let (sender, news) = channel();
        let post = Post {
            news: sender,
            ctx: ctx.clone(),
        };
        Self {
            paths,
            news,
            reading: HashSet::new(),
            post,
            state: State::Looking,
            choice: Choice::default(),
            left_out: String::new(),
            thumbnails: HashMap::new(),
            full: HashMap::new(),
            picture: Picture::new(),
            shown: None,
            scrolled_to: None,
            names: None,
            nameless: None,
            saving: None,
        }
    }

    fn hear(&mut self) {
        while let Ok(news) = self.news.try_recv() {
            match news {
                News::Found(found) => {
                    self.left_out = left_out(&found.left_out).unwrap_or_default();
                    self.choice = Choice::new(found.photos, found.problems);
                    self.state = match self.choice.photos {
                        0 => State::Done,
                        _ => State::Judging(None),
                    };
                }
                News::Judged(i, answer) => {
                    if let State::Judging(since) = &mut self.state {
                        since.get_or_insert_with(Instant::now);
                    }
                    let answer = answer.map(|(seen, thumbnail)| {
                        self.thumbnails.insert(i, thumbnail);
                        seen
                    });
                    self.choice.answer(i, answer);
                }
                News::Done => self.state = State::Done,
                News::Stopped(problem) => self.state = State::Stopped(problem),
                News::Read(i, full) => {
                    self.reading.remove(&i);
                    let size = self.choice.seen(i).map(|seen| seen.size);
                    let full = full.and_then(|full| {
                        let is_same = size == Some(full.photo.pixels.dimensions().into());
                        let changed =
                            "The file has changed since beaker judged it. Open the photos again.";
                        is_same.then_some(full).ok_or(changed.to_string())
                    });
                    self.full.insert(i, full);
                }
                News::Named(i, text) => {
                    if let Some(names) = &mut self.names {
                        names.known.insert(i, Some(text));
                    }
                }
                News::Nameless(problem) => {
                    self.names = None;
                    self.nameless = Some(problem);
                }
                News::Saving(share) => {
                    self.saving.get_or_insert_default().progress = Some(share);
                }
                News::Saved(result) => {
                    let is_whole = result.as_ref().is_ok_and(|saved| saved.errors.is_empty());
                    self.choice.is_unsaved = !is_whole;
                    self.saving = Some(Saving {
                        result: Some(result),
                        ..Saving::default()
                    });
                }
            }
        }
    }

    /// Forgets the photos that are far away, asks for those that are near, and has the one shown named.
    fn read_ahead(&mut self) {
        let mut near = self.choice.at_hand();
        let sizes = near.iter().filter_map(|&i| self.choice.seen(i));
        let sizes = sizes.map(|seen| u64::from(seen.size[0]) * u64::from(seen.size[1]) * 3);
        let sums = sizes.scan(0, |sum, size| {
            *sum += size;
            Some(*sum)
        });
        let fitting = sums.take_while(|&sum| sum <= AT_HAND).count();
        near.truncate(fitting.max(3));
        self.full.retain(|i, _| near.contains(i));
        near.retain(|i| !self.full.contains_key(i));
        for i in near {
            if self.reading.len() < READERS && self.reading.insert(i) {
                work::read(i, self.choice.files[i].path.clone(), self.post.clone());
            }
        }

        if let (Some(names), Some(i)) = (&mut self.names, self.choice.current()) {
            if let (Some(Ok(full)), Some(seen)) = (self.full.get(&i), self.choice.seen(i)) {
                if let Entry::Vacant(entry) = names.known.entry(i) {
                    let job = (i, full.clone(), seen.birds.clone());
                    // While another one waits, this is tried again with each piece of news.
                    if names.jobs.try_send(job).is_ok() {
                        entry.insert(None);
                    }
                }
            }
        }
    }

    fn go_to(&mut self, photo: Option<usize>) {
        if let Some(photo) = photo {
            self.choice.go_to(photo);
        }
    }

    fn keys(&mut self, ctx: &egui::Context) {
        let focused = ctx.memory(|memory| memory.focused());
        for event in ctx.input(|input| input.events.clone()) {
            let egui::Event::Key {
                key,
                pressed: true,
                repeat,
                modifiers: Modifiers::NONE,
                ..
            } = event
            else {
                continue;
            };
            match key {
                Key::ArrowRight => self.go_to(self.choice.shot_beside(true)),
                Key::ArrowLeft => self.go_to(self.choice.shot_beside(false)),
                Key::ArrowDown => self.go_to(self.choice.series_beside(true)),
                Key::ArrowUp => self.go_to(self.choice.series_beside(false)),
                // A key held down goes on, but decides only once.
                _ if repeat => continue,
                // Otherwise it presses the button that the tab key led to.
                Key::Space if focused.is_none() => self.picture.switch(),
                Key::K => self.choice.decide(Some(true)),
                Key::X => self.choice.decide(Some(false)),
                Key::U => self.choice.decide(None),
                Key::B => self.picture.with_findings ^= true,
                Key::V => self.choice.show_only_kept(!self.choice.only_kept()),
                Key::S if self.choice.series_count() > 0 => self.saving = Some(Saving::default()),
                _ => continue,
            }
            focused.inspect(|&button| ctx.memory_mut(|memory| memory.surrender_focus(button)));
        }
    }

    pub fn is_saving(&self) -> bool {
        let progress = |saving: &Saving| saving.progress;
        self.saving.as_ref().and_then(progress).is_some()
    }

    /// Shows all below the menu.
    pub fn show(&mut self, ctx: &egui::Context, is_covered: bool) {
        // Keys and clicks are about the photo that is on the screen, and news can bring another one. So
        // news waits for a frame without them, which egui draws at once.
        let is_act = |event: &Event| {
            matches!(
                event,
                Event::Key { repeat: false, .. }
                    | Event::PointerButton { .. }
                    | Event::AccessKitActionRequest(_)
            )
        };
        if !ctx.input(|input| input.events.iter().any(is_act)) {
            self.hear();
        }
        if self.saving.is_none() && !is_covered {
            self.keys(ctx);
        }
        self.read_ahead();
        egui::TopBottomPanel::bottom("status").show(ctx, |ui| self.status(ui));
        if let Some(i) = self.choice.current() {
            egui::TopBottomPanel::bottom("strip").show(ctx, |ui| {
                ui.add_space(4.0);
                ui.horizontal(|ui| self.about(ui, i));
                self.strip(ui, i);
            });
        }
        let ground = egui::Frame::none().fill(GROUND);
        let ground = egui::CentralPanel::default().frame(ground);
        ground.show(ctx, |ui| self.photo(ui));
        self.save(ctx);
    }

    /// The menu, but for the ways to open something.
    pub fn menu(&mut self, ui: &mut egui::Ui) {
        if self.choice.series_count() == 0 {
            return;
        }
        if switch(ui, "100%", self.picture.is_close) {
            self.picture.switch();
        }
        if switch(ui, "Boxes and sharpness", self.picture.with_findings) {
            self.picture.with_findings ^= true;
        }
        let only_kept = self.choice.only_kept();
        let text = format!("Only the {} kept", self.choice.kept());
        if switch(ui, text, only_kept) {
            self.choice.show_only_kept(!only_kept);
        }
        self.names_button(ui);
        if ui.button("Save…").clicked() {
            self.saving = Some(Saving::default());
        }
    }

    fn where_in_all(&self, i: usize) -> String {
        let strip = self.choice.strip();
        let at = strip.iter().position(|&k| k == i).unwrap_or(0) + 1;
        let of = strip.len();
        let series = self.choice.series_count();
        match self.choice.place(i) {
            _ if self.choice.only_kept() => format!("Kept photo {at} of {of}"),
            None => format!("File {at} of {of} that cannot be read"),
            Some(place) if of == 1 => format!("Series {} of {series}, one shot", place.series),
            Some(Place { series: k, .. }) => {
                format!("Series {k} of {series}, shot {at} of {of}, sharpest first")
            }
        }
    }

    fn names_button(&mut self, ui: &mut egui::Ui) {
        let is_on = self.names.is_some();
        let text = match models::missing(Role::Identify) {
            None => "Names of the birds".to_string(),
            Some((_, size)) if !is_on => {
                format!("Names of the birds (download {})", megabytes(size))
            }
            Some((have, size)) => {
                ui.ctx().request_repaint_after(SOON);
                format!("Downloaded {} of {}", megabytes(have), megabytes(size))
            }
        };
        if switch(ui, text, is_on) {
            self.nameless = None;
            self.names = (!is_on).then(|| Names {
                jobs: work::name(self.post.clone()),
                known: HashMap::new(),
            });
        }
    }

    /// What is known about the photo shown, and what to do with it.
    fn about(&mut self, ui: &mut egui::Ui, i: usize) {
        let mut line = LayoutJob::default();
        let mut add = |text: &str, colour| {
            let gap = if line.is_empty() { 0.0 } else { 16.0 };
            let format = TextFormat::simple(FontId::proportional(14.0), colour);
            line.append(text, gap, format);
        };
        add(&self.where_in_all(i), TEXT);
        // A name can have a line break.
        let name = self.choice.files[i].relative.to_string_lossy();
        add(&name.replace(char::is_control, "?"), TEXT);
        let place = self.choice.place(i).copied();
        if let Some(place) = place.filter(|_| self.picture.with_findings) {
            let judged = self.choice.seen(i).and_then(|seen| seen.look.head);
            let other = judged.zip(self.choice.focus(i));
            let is_other = other.is_some_and(|(judged, focus)| !judged.contains(focus));
            let whose = if is_other && self.picture.is_close {
                ", another bird"
            } else {
                ""
            };
            add(&(place.judgement() + whose), QUIET);
        }
        let is_broken = self.choice.seen(i).is_none() || matches!(self.full.get(&i), Some(Err(_)));
        if let Some(names) = self.names.as_ref().filter(|_| !is_broken) {
            let name = names.known.get(&i).cloned().flatten();
            add(&name.unwrap_or("Looking up the name…".to_string()), TEXT);
        } else if let Some(problem) = &self.nameless {
            add(problem, RED);
        }
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if let Some(place) = place {
                let proposal = match place.sharpness {
                    _ if place.keep => "Leave to beaker: keep",
                    Some(_) => "Leave to beaker: not the best",
                    None => "Leave to beaker: no bird to judge",
                };
                let decision = self.choice.decision(i);
                for (text, keep) in [
                    (proposal, None),
                    ("Reject", Some(false)),
                    ("Keep", Some(true)),
                ] {
                    if switch(ui, text, decision == keep) {
                        self.choice.decide(keep);
                    }
                }
            }
            ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                ui.add(Label::new(line).truncate())
            });
        });
    }

    fn strip(&mut self, ui: &mut egui::Ui, current: usize) {
        let mut clicked = None;
        let area = egui::ScrollArea::horizontal().auto_shrink([false, true]);
        area.show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 0.0;
                for (at, i) in self.choice.strip().into_iter().enumerate() {
                    let response = self.thumbnail(ui, i, i == current);
                    if response.clicked() {
                        clicked = Some(i);
                    }
                    if i == current && self.scrolled_to != Some((at, i)) {
                        response.scroll_to_me(Some(Align::Center));
                        self.scrolled_to = Some((at, i));
                    }
                }
            });
        });
        self.go_to(clicked);
        ui.add_space(4.0);
    }

    fn thumbnail(&self, ui: &mut egui::Ui, i: usize, is_current: bool) -> egui::Response {
        let texture = self.thumbnails.get(&i);
        let shape = texture.map_or(1.5, |texture| texture.aspect_ratio());
        let size = egui::vec2(THUMBNAIL_HEIGHT * shape, THUMBNAIL_HEIGHT) + Vec2::splat(8.0);
        let (rect, response) = ui.allocate_exact_size(size, egui::Sense::click());
        if !ui.is_rect_visible(rect) {
            return response;
        }
        let picture = rect.shrink(4.0);
        let painter = ui.painter();
        let small = FontId::proportional(12.0);
        let keeps = self.choice.keeps(i);
        if let Some(texture) = texture {
            let light = if keeps || is_current { 255 } else { 130 };
            painter.image(texture.id(), picture, EVERYTHING, Color32::from_gray(light));
        } else {
            let (middle, text) = (picture.center(), "cannot be read");
            painter.rect_filled(picture, 0.0, GROUND);
            painter.text(middle, Align2::CENTER_CENTER, text, small.clone(), QUIET);
        }
        if is_current {
            painter.rect_stroke(rect.shrink(2.0), 2.0, Stroke::new(2.0_f32, TEXT));
        }
        // What the photographer decided is a filled tag, what beaker proposes an outlined one.
        let (text, ink, fill) = match self.choice.decision(i) {
            Some(true) => ("keep", GROUND, TEXT),
            Some(false) => ("reject", GROUND, RED),
            None if keeps => ("keep?", TEXT, GROUND),
            None => return response,
        };
        let corner = picture.left_bottom() + egui::vec2(10.0, -22.0);
        tag(painter, corner, text, 12.0, ink, fill);
        response
    }

    fn photo(&mut self, ui: &mut egui::Ui) {
        let Some(i) = self.choice.current() else {
            return self.nothing(ui);
        };
        // The head stays where it is on the screen only within a series.
        let series = |photo: usize| self.choice.place(photo).map(|place| place.series);
        if self.shown.and_then(series) != series(i) {
            self.picture.moved = Vec2::ZERO;
        }
        self.shown = Some(i);
        let seen = match self.choice.answer_of(i) {
            Some(Ok(seen)) => seen,
            Some(Err(problem)) => return say(ui, "This file cannot be read", problem),
            None => return,
        };
        let (pixels, text) = match self.full.get(&i) {
            Some(Ok(full)) => (Some(&**full), ""),
            Some(Err(problem)) => (None, &problem[..]),
            None => (None, "Reading the photo…"),
        };
        let thumbnail = &self.thumbnails[&i];
        let focus = self.choice.focus(i);
        self.picture.show(ui, i, seen, focus, thumbnail, pixels);
        if !text.is_empty() {
            let corner = ui.max_rect().left_top() + egui::vec2(12.0, 10.0);
            tag(ui.painter(), corner, text, 14.0, TEXT, GROUND);
        }
    }

    /// Says why there is no photo to show.
    fn nothing(&mut self, ui: &mut egui::Ui) {
        if self.choice.only_kept() {
            return say(ui, "No photo is kept", "Press V to see all photos again.");
        }
        match &self.state {
            State::Looking => say(ui, "Looking for photos…", ""),
            State::Judging(_) => {
                let Some((have, size)) = models::missing(Role::Detect) else {
                    return say(ui, "Judging the first photos…", "");
                };
                let text = format!("{} of {}", megabytes(have), megabytes(size));
                say(
                    ui,
                    "Downloading the model that finds birds, only this once",
                    &text,
                );
                let bar = egui::ProgressBar::new(have as f32 / size as f32).desired_width(400.0);
                ui.vertical_centered(|ui| ui.add(bar));
                ui.ctx().request_repaint_after(SOON);
            }
            State::Done => {
                let problem = |i: usize| {
                    let problem = self.choice.answer_of(i)?.as_ref().err()?;
                    Some(format!(
                        "{}: {problem}\n",
                        self.choice.files[i].path.display()
                    ))
                };
                let problems: String = self.choice.failed().filter_map(problem).collect();
                let text = problems + "\nOpen another folder, or other photos.";
                say(ui, "There are no photos to show", &text);
            }
            State::Stopped(problem) => {
                say(ui, "Beaker cannot judge the photos", problem);
                let button = ui.vertical_centered(|ui| ui.button("Try again")).inner;
                if button.clicked() {
                    *self = Self::open(self.paths.clone(), ui.ctx());
                }
            }
        }
    }

    fn status(&mut self, ui: &mut egui::Ui) {
        ui.style_mut().override_font_id = Some(FontId::proportional(12.5));
        ui.horizontal_wrapped(|ui| {
            quiet(ui, KEYS);
            ui.separator();
            let (done, all) = (self.choice.answered(), self.choice.photos);
            let mut text = format!("Judged {done} of {}", count(all, "photo"));
            if let State::Judging(Some(since)) = self.state {
                if (5..all).contains(&done) {
                    let each = since.elapsed().as_secs_f64() / (done - 1) as f64;
                    text += &format!(", {} left", time(each * (all - done) as f64));
                }
            }
            if all > 0 {
                ui.label(text);
            }
            let failed = Vec::from_iter(self.choice.failed());
            if self.choice.series_count() > 0 && !failed.is_empty() {
                let text = format!("{} cannot be read", failed.len());
                if ui.link(RichText::new(text).color(RED)).clicked() {
                    self.choice.show_only_kept(false);
                    self.go_to(Some(failed[0]));
                }
            }
            match self.choice.earlier_decisions() {
                0 => {}
                n => quiet(ui, format!("{} from earlier stars", count(n, "decision"))),
            }
            quiet(ui, &self.left_out);
        });
    }

    /// The dialog with the ways to save.
    fn save(&mut self, ctx: &egui::Context) {
        let Some(saving) = &mut self.saving else {
            return;
        };
        let folder = answer(&mut saving.folder).and_then(|folders| folders.into_iter().next());
        let mut target = folder.map(Target::Folder);
        let is_busy = saving.progress.is_some() || saving.folder.is_some();
        let is_judged = matches!(self.state, State::Done);
        let mut is_over = false;
        let window = egui::Modal::new("save".into()).show(ctx, |ui| {
            ui.set_width(520.0);
            let (kept, all) = (self.choice.kept(), self.choice.fates().len());
            let title = format!("{kept} of {} to keep", count(all, "photo"));
            ui.label(RichText::new(title).size(20.0));
            if !is_judged {
                ui.label("Beaker is still judging. You can save when it is done.");
            }
            ui.add_enabled_ui(is_judged && !is_busy, |ui| {
                if ui.button("Write stars").clicked() {
                    target = Some(Target::Stars);
                }
                quiet(
                    ui,
                    "Into an XMP file beside each photo, where photo programs look for them: 5 for a \
                     photo to keep, 1 for the rest.",
                );
                if ui.button("Copy the kept photos to a folder…").clicked() {
                    let start = parent_of(&self.choice.files);
                    saving.folder = Some(ask(ctx, move |dialog| {
                        Vec::from_iter(dialog.set_directory(start).pick_folder())
                    }));
                }
                quiet(ui, "With the RAW files beside them. No file there is replaced.");
            });
            ui.label("The photos themselves are never changed.");
            if let Some(share) = saving.progress {
                ui.add(egui::ProgressBar::new(share));
            }
            let errors = match &saving.result {
                Some(Ok(saved)) => {
                    ui.label(&saved.text);
                    if !saved.errors.is_empty() {
                        let failed = count(saved.errors.len(), "photo");
                        ui.label(RichText::new(format!("{failed} failed:")).color(RED));
                    }
                    &saved.errors[..]
                }
                Some(Err(problem)) => std::slice::from_ref(problem),
                None => &[],
            };
            egui::ScrollArea::vertical().max_height(160.0).show(ui, |ui| {
                for error in errors {
                    ui.label(RichText::new(error).color(RED));
                }
            });
            is_over = ui.button("Close").clicked();
        });
        if let Some(target) = target {
            self.start(target);
        } else if (is_over || window.should_close()) && !is_busy {
            self.saving = None;
        }
    }

    /// Starts to save.
    fn start(&mut self, target: Target) {
        self.saving = Some(Saving {
            progress: Some(0.0),
            ..Saving::default()
        });
        let photos = self.choice.files[..self.choice.photos].to_vec();
        work::save(photos, self.choice.fates(), target, self.post.clone());
    }
}

/// Opens the system's dialog for files on a thread of its own, where it blocks nothing.
pub fn ask(
    ctx: &egui::Context,
    pick: impl FnOnce(rfd::FileDialog) -> Vec<PathBuf> + Send + 'static,
) -> Receiver<Vec<PathBuf>> {
    let (answer, dialog) = channel();
    let ctx = ctx.clone();
    std::thread::spawn(move || {
        let _ = answer.send(pick(rfd::FileDialog::new()));
        ctx.request_repaint();
    });
    dialog
}

/// What was chosen, once the dialog is closed; nothing if the user changed their mind.
pub fn answer(dialog: &mut Option<Receiver<Vec<PathBuf>>>) -> Option<Vec<PathBuf>> {
    let answer = match dialog.as_ref()?.try_recv() {
        Err(TryRecvError::Empty) => return None,
        answer => answer.unwrap_or_default(),
    };
    *dialog = None;
    Some(answer)
}

/// The folder that holds what was opened: copies among the photos would be found the next time.
fn parent_of(files: &[Source]) -> PathBuf {
    let folder = files.first().map(Source::named);
    let folder = folder.and_then(|folder| std::path::absolute(folder).ok());
    let parent = folder.and_then(|folder| Some(folder.parent()?.to_path_buf()));
    parent.unwrap_or_default()
}

/// A button that is on or off. Tells whether it was clicked.
fn switch(ui: &mut egui::Ui, text: impl Into<egui::WidgetText>, is_on: bool) -> bool {
    let button = Button::new(text).selected(is_on).rounding(4.0);
    ui.add(button).clicked()
}

pub fn quiet(ui: &mut egui::Ui, text: impl Into<String>) {
    ui.label(RichText::new(text).color(QUIET));
}

/// Text on a plate, legible on any photo.
fn tag(painter: &Painter, corner: Pos2, text: &str, size: f32, ink: Color32, fill: Color32) {
    let text = painter.layout_no_wrap(text.into(), FontId::proportional(size), ink);
    let plate = Rect::from_min_size(corner, text.size()).expand2(egui::vec2(5.0, 1.0));
    painter.rect(plate, 3.0, fill, Stroke::new(1.0_f32, ink));
    painter.galley(corner, text, ink);
}

/// A few words in the middle of an empty view.
fn say(ui: &mut egui::Ui, title: &str, text: &str) {
    ui.add_space(ui.available_height() * 0.4);
    ui.vertical_centered(|ui| {
        ui.set_max_width(700.0);
        ui.label(RichText::new(title).size(20.0));
        quiet(ui, text);
    });
}

pub fn megabytes(bytes: u64) -> String {
    format!("{} MB", (bytes as f64 / 1e6).round())
}

fn time(seconds: f64) -> String {
    if seconds < 90.0 {
        format!("{:.0} seconds", (seconds / 10.0).ceil() * 10.0)
    } else {
        format!("about {:.0} minutes", (seconds / 60.0).ceil())
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::choice::tests::{answers, sources};
    use crate::choice::Seen;
    use beaker::photo::Found;
    use egui_kittest::kittest::Queryable;
    use std::sync::mpsc::sync_channel;

    /// The photos of `choice::tests`, judged, without a thread that looks for more.
    pub fn judged(photos: Vec<Source>, ctx: &egui::Context) -> Photos {
        let open = Photos::new(Vec::new(), ctx);
        let found = Found {
            photos,
            ..Found::default()
        };
        let _ = open.post.news.send(News::Found(found));
        for (i, answer) in answers().enumerate() {
            send(&open, judgement(i, answer, ctx));
        }
        let _ = open.post.news.send(News::Done);
        open
    }

    pub fn judgement(i: usize, answer: Result<Seen, String>, ctx: &egui::Context) -> News {
        let image = egui::ColorImage::new([6, 4], Color32::GRAY);
        let thumbnail = ctx.load_texture("photo", image, egui::TextureOptions::LINEAR);
        News::Judged(i, answer.map(|seen| (seen, thumbnail)))
    }

    /// Lets the window hear something.
    pub fn send(photos: &Photos, news: News) {
        photos.post.news.send(news).unwrap();
    }

    #[test]
    fn a_photo_that_has_changed_is_not_shown_at_the_old_places() {
        let folder = tempfile::tempdir().unwrap();
        let photo = Source {
            path: folder.path().join("0.png"),
            relative: "0.png".into(),
        };
        image::RgbImage::new(300, 200).save(&photo.path).unwrap();
        let ctx = egui::Context::default();
        let mut open = judged(vec![photo; 7], &ctx);
        while open.full.is_empty() {
            open.hear();
            open.read_ahead();
        }
        let problem = open.full.values().next().unwrap().as_ref().err().unwrap();
        assert!(problem.contains("has changed"), "{problem}");
    }

    #[test]
    fn the_head_stays_where_it_is_only_within_a_series() {
        let ctx = egui::Context::default();
        let mut open = judged(sources(), &ctx);
        open.hear();
        let moved_after = |open: &mut Photos, act: fn(&mut Choice)| {
            let show = |open: &mut Photos| {
                let _ = ctx.run(Default::default(), |ctx| open.show(ctx, false));
            };
            show(open);
            open.picture.moved = egui::vec2(-300.0, -200.0);
            act(&mut open.choice);
            show(open);
            open.picture.moved
        };
        assert_ne!(moved_after(&mut open, |choice| choice.go_to(0)), Vec2::ZERO);
        // The kept shot of the same series.
        let only_kept = |choice: &mut Choice| choice.show_only_kept(true);
        assert_ne!(moved_after(&mut open, only_kept), Vec2::ZERO);
        let reject = |choice: &mut Choice| choice.decide(Some(false));
        assert_eq!(moved_after(&mut open, reject), Vec2::ZERO);
    }

    /// The photos of `choice::tests`, judged, with the names of their birds asked for: which photos
    /// wait for one.
    fn with_names(folder: &std::path::Path) -> (Photos, Receiver<Unnamed>) {
        let photos = sources().into_iter().map(|photo| {
            let path = folder.join(&photo.relative);
            image::RgbImage::new(600, 400).save(&path).unwrap();
            Source { path, ..photo }
        });
        let mut open = judged(photos.collect(), &egui::Context::default());
        let (jobs, waiting) = sync_channel(1);
        let known = HashMap::new();
        open.names = Some(Names { jobs, known });
        open.hear();
        (open, waiting)
    }

    #[test]
    fn a_name_is_awaited_only_where_one_can_come() {
        let folder = tempfile::tempdir().unwrap();
        let (open, _waiting) = with_names(folder.path());
        let show = |ctx: &egui::Context, open: &mut Photos| open.show(ctx, false);
        let mut window = egui_kittest::Harness::new_state(show, open);
        for (photo, is_awaited) in [(2, true), (6, false), (0, false)] {
            let open = window.state_mut();
            open.full.insert(0, Err("it has changed".into()));
            open.go_to(Some(photo));
            window.run();
            let text = window.query_by_label_contains("Looking up the name");
            assert_eq!(text.is_some(), is_awaited, "{photo}");
        }
    }

    #[test]
    fn photos_passed_by_do_not_wait_for_their_names() {
        let folder = tempfile::tempdir().unwrap();
        let (mut open, waiting) = with_names(folder.path());
        for i in [2, 0, 1, 4] {
            open.go_to(Some(i));
            while !open.full.contains_key(&i) {
                open.hear();
                open.read_ahead();
            }
            open.read_ahead();
        }
        let asked = || Vec::from_iter(waiting.try_iter().map(|(i, ..)| i));
        assert_eq!(asked(), [2]);
        // Now there is room for the one that is shown.
        open.read_ahead();
        assert_eq!(asked(), [4]);
    }

    /// The JPEG with an EXIF block that says at which minute it was taken.
    fn with_minute(jpeg: &[u8], minute: u8) -> Vec<u8> {
        let mut exif = b"Exif\0\0II*\0\x08\0\0\0".to_vec();
        // One entry that leads to the EXIF directory, and one there: DateTimeOriginal, 20 letters.
        exif.extend([1, 0, 0x69, 0x87, 4, 0, 1, 0, 0, 0, 26, 0, 0, 0, 0, 0, 0, 0]);
        exif.extend([1, 0, 0x03, 0x90, 2, 0, 20, 0, 0, 0, 44, 0, 0, 0, 0, 0, 0, 0]);
        exif.extend(format!("2026:05:01 06:{minute:02}:00\0").as_bytes());
        let length = (exif.len() as u16 + 2).to_be_bytes();
        [&jpeg[..2], b"\xff\xe1", &length, &exif, &jpeg[2..]].concat()
    }

    #[test]
    #[ignore = "needs the model that finds birds"]
    fn the_window_saves_what_cull_does() {
        use clap::Parser;
        let folder = tempfile::tempdir().unwrap();
        let at = |name: &str| folder.path().join(name);
        let bird = image::open("../example.jpg").unwrap();
        for (i, (blur, minute)) in [(4.0, 0), (0.0, 0), (2.0, 0), (1.0, 9)].iter().enumerate() {
            let mut jpeg = std::io::Cursor::new(Vec::new());
            let shot = if *blur > 0.0 {
                bird.blur(*blur)
            } else {
                bird.clone()
            };
            shot.write_to(&mut jpeg, image::ImageFormat::Jpeg).unwrap();
            for day in ["cull", "window"] {
                std::fs::create_dir_all(at(day)).unwrap();
                let photo = with_minute(jpeg.get_ref(), *minute);
                std::fs::write(at(day).join(format!("{i}.jpg")), photo).unwrap();
            }
        }
        let best = at("best of cull");
        let best = best.to_str().unwrap();
        let day = at("cull");
        let arguments = [
            "beaker",
            "cull",
            "--xmp",
            "--copy-to",
            best,
            day.to_str().unwrap(),
        ];
        let cull = beaker::cli::Cli::parse_from(arguments);
        let _ = beaker::commands::run(&cull).unwrap();

        let ctx = egui::Context::default();
        let mut open = Photos::open(vec![at("window")], &ctx);
        let wait = |open: &mut Photos| {
            while !matches!(open.state, State::Done) || open.is_saving() {
                assert!(!matches!(open.state, State::Stopped(_)));
                std::thread::sleep(SOON);
                open.hear();
            }
        };
        for target in [Target::Stars, Target::Folder(at("best of window"))] {
            wait(&mut open);
            open.start(target);
        }
        wait(&mut open);
        let files = |folder: &str| {
            let files = std::fs::read_dir(at(folder)).unwrap().flatten();
            let files = files.map(|file| (file.file_name(), std::fs::read(file.path()).unwrap()));
            std::collections::BTreeMap::from_iter(files)
        };
        assert_eq!(files("window").len(), 8);
        assert_eq!(files("best of window").len(), 2);
        assert!(files("window") == files("cull"));
        assert!(files("best of window") == files("best of cull"));
    }

    #[test]
    fn times_are_rough() {
        let told = [3.0, 61.0, 89.0, 130.0].map(time);
        let rough = ["10 seconds", "70 seconds", "90 seconds", "about 3 minutes"];
        assert_eq!(told, rough);
    }
}
