//! The open photos: bars with words and buttons, the large photo, and the strip of its series.

use std::collections::{hash_map::Entry, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver, SyncSender, TryRecvError};
use std::sync::Arc;
use std::time::Duration;

use beaker::models::Role;
use beaker::photo::{left_out, Found, Source};
use beaker::series::{judgement, Place};
use beaker::watch::{grouped, Event as Watched, Pace, Stage};
use beaker::{count, species};
use egui::{
    text::LayoutJob, Align, Button, Color32, Event, FontId, Key, Label, Layout, Modifiers, Painter,
    Pos2, Rect, RichText, Stroke, TextFormat, TextureHandle, Vec2,
};

use crate::choice::{Choice, Seen};
use crate::picture::{Picture, EVERYTHING};
use crate::style::{GROUND, QUIET, RED, TEXT};
use crate::work::{self, missing, tell, Full, Handle, News, Post, Saved, Target, Unnamed};

/// Memory for photos with all their pixels, in bytes. The one shown and its two neighbours are at hand
/// in any case.
const AT_HAND: u64 = 600_000_000;
/// Photos that are read at a time for the window, beside those that are judged.
const READERS: usize = 2;
const THUMBNAIL_HEIGHT: f32 = 88.0;

const KEYS: &str = "← → shot    ↑ ↓ series    Space 100%    K keep    X reject    \
    U leave to beaker    B boxes and sharpness    V only the kept    S save";

pub struct Photos {
    /// What was opened.
    paths: Vec<PathBuf>,
    news: Receiver<News>,
    post: Post,
    reading: HashSet<usize>,
    state: State,
    /// What beaker does beside judging photos, and how fast it judges them.
    stage: Stage,
    pace: Pace,
    found: Arc<Found>,
    pub choice: Choice,
    /// Whether the list of what failed is open.
    with_problems: bool,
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
    /// Looking for photos, or judging them.
    Working(Handle),
    /// By the photographer.
    Stopped,
    Failed(String),
    Done,
}

/// The species, once the photographer has asked for them.
struct Names {
    jobs: SyncSender<Unnamed>,
    _handle: Handle,
    /// What has to happen before beaker can name birds.
    stage: Stage,
    /// `None` while the birds of a photo are looked up.
    known: HashMap<usize, Option<String>>,
}

/// The dialog with the ways to save.
#[derive(Default)]
struct Saving {
    folder: Option<Receiver<Vec<PathBuf>>>,
    /// How far it is.
    stage: Option<Stage>,
    /// `None` also once it is told to stop.
    run: Option<Handle>,
    result: Option<Result<Saved, String>>,
}

impl Photos {
    /// Opens photos, folders and files of lines, and has the photos judged.
    pub fn open(paths: Vec<PathBuf>, ctx: &egui::Context) -> Self {
        let mut photos = Self::new(paths, ctx);
        let run = work::find_and_judge(photos.paths.clone(), photos.post.clone());
        photos.state = State::Working(run);
        photos.stage.hear(Watched::Searching { photos: 0 });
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
            state: State::Stopped,
            stage: Stage::default(),
            pace: Pace::default(),
            found: Arc::default(),
            choice: Choice::default(),
            with_problems: false,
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

    /// Goes on after a stop, or tries again.
    fn go_on(&mut self) {
        if self.choice.photos.is_empty() {
            *self = Self::open(self.paths.clone(), &self.post.ctx);
            return;
        }
        let (found, photos) = (self.found.clone(), self.choice.unjudged());
        self.stage = Stage::default();
        self.pace = Pace::default();
        self.state = State::Working(work::judge(found, photos, self.post.clone()));
    }

    fn hear(&mut self) {
        let mut is_sorted = true;
        while let Ok(news) = self.news.try_recv() {
            is_sorted &= !matches!(news, News::Read(..) | News::Judged(..));
            match news {
                News::Doing(event) => self.stage.hear(event),
                News::Found(found) => {
                    self.stage = Stage::default();
                    self.choice = Choice::new(found.photos.clone());
                    self.found = found;
                }
                News::Read(i, seen, thumbnail) => {
                    self.thumbnails.insert(i, thumbnail);
                    // One that was begun before a stop is judged also when beaker goes on.
                    if !self.choice.is_judged(i) {
                        self.choice.note(i, Ok(seen));
                    }
                }
                News::Judged(i, answer) => {
                    self.choice.note(i, answer);
                    self.pace.note(self.judged() as u64);
                }
                News::Ended(run, result) => {
                    // A run that was stopped can end after the next one began.
                    if matches!(&self.state, State::Working(Handle(stop)) if Arc::ptr_eq(stop, &run))
                    {
                        self.state = result.map_or_else(State::Failed, |()| State::Done);
                    }
                }
                News::Full(i, full) => {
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
                News::Naming(event) => {
                    if let Some(names) = &mut self.names {
                        names.stage.hear(event);
                    }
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
                News::Saving(event) => {
                    let saving = self.saving.get_or_insert_default();
                    saving.stage.get_or_insert_default().hear(event);
                }
                News::Saved(result) => {
                    let is_whole = |saved: &Saved| saved.errors.is_empty() && !saved.is_stopped;
                    self.choice.is_unsaved = !result.as_ref().is_ok_and(is_whole);
                    self.saving = Some(Saving {
                        result: Some(result),
                        ..Saving::default()
                    });
                }
            }
        }
        if !is_sorted {
            self.choice.sort();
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
                work::read(i, self.choice.photos[i].path.clone(), self.post.clone());
            }
        }

        if let (Some(names), Some(i)) = (&mut self.names, self.choice.current()) {
            let unnamed = self.choice.seen(i).filter(|seen| can_be_named(seen));
            if let (Some(Ok(full)), Some(seen)) = (self.full.get(&i), unnamed) {
                if let Entry::Vacant(entry) = names.known.entry(i) {
                    let job = (i, full.clone(), seen.clone());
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
            let Event::Key {
                key,
                pressed: true,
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
        let stage = |saving: &Saving| saving.stage.is_some();
        self.saving.as_ref().is_some_and(stage)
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
        if self.saving.is_none() && !self.with_problems && !is_covered {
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
        if self.with_problems {
            self.problem_list(ctx);
        }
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
            None => String::new(),
            Some(place) if of == 1 => format!("Series {} of {series}, one shot", place.series),
            Some(Place { series: k, .. }) => {
                format!("Series {k} of {series}, shot {at} of {of}, sharpest first")
            }
        }
    }

    fn names_button(&mut self, ui: &mut egui::Ui) {
        let is_on = self.names.is_some();
        let text = match missing(Role::Identify).filter(|_| !is_on) {
            Some(size) => format!("Names of the birds (download {})", megabytes(size)),
            None => "Names of the birds".to_string(),
        };
        if switch(ui, text, is_on) {
            self.nameless = None;
            self.names = (!is_on).then(|| {
                let (jobs, handle) = work::name(self.post.clone());
                Names::new(jobs, handle)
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
        let name = self.choice.photos[i].relative.to_string_lossy();
        add(&name.replace(char::is_control, "?"), TEXT);
        let place = self.choice.place(i).copied();
        let seen = self.choice.seen(i);
        let birds = seen.and_then(|seen| seen.birds.as_deref());
        let is_judged = birds.is_some();
        if let Some(seen) = seen.filter(|_| is_judged && self.picture.with_findings) {
            let other = seen.judged().zip(self.choice.focus(i));
            let is_other = other.is_some_and(|(judged, focus)| !judged.contains(focus));
            let whose = if is_other && self.picture.is_close {
                ", another bird"
            } else {
                ""
            };
            add(&(judgement(seen.birds()) + whose), QUIET);
        }
        let can_be_named = seen.is_some_and(can_be_named);
        let is_broken = matches!(self.full.get(&i), Some(Err(_)));
        if birds.is_some_and(|birds| birds.iter().any(|bird| bird.species.is_some())) {
            add(&species::line(birds.unwrap_or_default()), TEXT);
        } else if let Some(names) = self.names.as_ref().filter(|_| can_be_named && !is_broken) {
            let name = names.known.get(&i).cloned().flatten();
            add(&name.unwrap_or("Looking up the name…".to_string()), TEXT);
        } else if let Some(problem) = &self.nameless {
            add(problem, RED);
        }
        let has_verdict = seen.is_some_and(|seen| seen.shot.sharpness.is_some());
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if let Some(place) = place {
                let proposal = match has_verdict {
                    _ if place.keep => "Leave to beaker: keep",
                    _ if !is_judged => "Leave to beaker: not judged yet",
                    true => "Leave to beaker: not the best",
                    false => "Leave to beaker: no bird to judge",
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
        let texture = &self.thumbnails[&i];
        let width = THUMBNAIL_HEIGHT * texture.aspect_ratio();
        let size = egui::vec2(width, THUMBNAIL_HEIGHT) + Vec2::splat(8.0);
        let (rect, response) = ui.allocate_exact_size(size, egui::Sense::click());
        if !ui.is_rect_visible(rect) {
            return response;
        }
        let picture = rect.shrink(4.0);
        let painter = ui.painter();
        let keeps = self.choice.keeps(i);
        let is_judged = self.choice.is_judged(i);
        let is_bright = keeps || is_current || !is_judged;
        let light = if is_bright { 255 } else { 130 };
        painter.image(texture.id(), picture, EVERYTHING, Color32::from_gray(light));
        if is_current {
            painter.rect_stroke(rect.shrink(2.0), 2.0, Stroke::new(2.0_f32, TEXT));
        }
        // What the photographer decided is a filled tag, what beaker proposes an outlined one.
        let (text, ink, fill) = match self.choice.decision(i) {
            Some(true) => ("keep", GROUND, TEXT),
            Some(false) => ("reject", GROUND, RED),
            None if keeps => ("keep?", TEXT, GROUND),
            None if is_judged => return response,
            None if self.is_judging() => ("judging…", QUIET, GROUND),
            None => ("not judged", QUIET, GROUND),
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
        let Some(seen) = self.choice.seen(i) else {
            return;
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
        if self.choice.series_count() > 0 {
            return say(ui, "No photo is kept", "Press V to see all photos again.");
        }
        if let State::Done = self.state {
            let text = self.problems().join("\n") + "\n\nOpen another folder, or other photos.";
            return say(ui, "There are no photos to show", &text);
        }
        ui.add_space(ui.available_height() * 0.4);
        ui.vertical_centered(|ui| {
            ui.set_max_width(700.0);
            let (text, share, button) = self.doing();
            let is_failure = matches!(self.state, State::Failed(_));
            ui.label(text.size(if is_failure { 14.0 } else { 20.0 }));
            self.bar(ui, share);
            if ui.button(button).clicked() {
                self.stop_or_go_on();
            }
        });
    }

    /// What failed, and why.
    fn problems(&self) -> Vec<String> {
        let line = |name: &str, problem: &str| {
            let is_named = problem.contains(name);
            let name = name.replace(char::is_control, "?");
            if is_named {
                problem.to_string()
            } else {
                format!("{name}: {problem}")
            }
        };
        let nowhere = self.found.problems.iter();
        let nowhere = nowhere.map(|(name, problem)| line(name, &tell(problem)));
        let failed = self.choice.failed();
        let failed = failed.map(|(photo, problem)| line(&photo.path.to_string_lossy(), problem));
        nowhere.chain(failed).collect()
    }

    /// How many photos are judged.
    fn judged(&self) -> usize {
        self.choice.photos.len() - self.choice.unjudged().len()
    }

    /// Whether beaker judges photos now, and does nothing else before.
    fn is_judging(&self) -> bool {
        matches!(self.state, State::Working(_)) && self.stage.text().is_none()
    }

    /// What beaker does, how much of it is done, and the button that stops it or lets it go on.
    fn doing(&self) -> (RichText, Option<f32>, &str) {
        let (done, all) = (self.judged(), self.choice.photos.len());
        let numbers = format!("{} of {}", grouped(done as u64), grouped(all as u64));
        let judging = || {
            let line = self.pace.speed().map(|_| self.pace.line(all as u64));
            let line = line.unwrap_or(numbers.clone());
            let share = done as f32 / all.max(1) as f32;
            (format!("Judging the photos: {line}"), Some(share))
        };
        let (text, share, button) = match &self.state {
            State::Working(_) => {
                let (text, share) = self.stage.text().unwrap_or_else(judging);
                (text, share, "Stop")
            }
            State::Stopped if all == 0 => ("Stopped looking for photos".into(), None, "Go on"),
            State::Stopped => (format!("Stopped: {numbers} judged"), None, "Go on"),
            State::Failed(problem) => {
                return (RichText::new(problem).color(RED), None, "Try again");
            }
            State::Done => {
                let judged = done - self.choice.failed().count();
                (format!("Judged {}", count(judged, "photo")), None, "")
            }
        };
        (RichText::new(text), share, button)
    }

    fn stop_or_go_on(&mut self) {
        match self.state {
            State::Working(_) => self.state = State::Stopped,
            _ => self.go_on(),
        }
    }

    /// Shows that beaker is at work.
    fn bar(&self, ui: &mut egui::Ui, share: Option<f32>) {
        if let State::Working(_) = self.state {
            bar(ui, share);
            // The time left changes also while nothing is heard.
            ui.ctx().request_repaint_after(Duration::from_secs(1));
        }
    }

    fn status(&mut self, ui: &mut egui::Ui) {
        if self.choice.series_count() > 0 {
            ui.horizontal_wrapped(|ui| {
                let (text, share, button) = self.doing();
                let is_clicked = !button.is_empty() && ui.button(button).clicked();
                self.bar(ui, share);
                ui.label(text);
                if is_clicked {
                    self.stop_or_go_on();
                }
                let stage = self.names.as_ref().and_then(|names| names.stage.text());
                if let Some((text, share)) = stage {
                    ui.add_space(12.0);
                    bar(ui, share);
                    ui.label(text);
                }
                let failed = self.problems().len();
                if failed > 0 {
                    let text = RichText::new(format!("{failed} failed…")).color(RED);
                    if ui.button(text).clicked() {
                        self.with_problems = true;
                    }
                }
            });
        }
        ui.style_mut().override_font_id = Some(FontId::proportional(12.5));
        ui.horizontal_wrapped(|ui| {
            quiet(ui, KEYS);
            match self.choice.earlier_decisions() {
                0 => {}
                n => quiet(ui, format!("{} from earlier stars", count(n, "decision"))),
            }
            quiet(ui, left_out(&self.found.left_out).unwrap_or_default());
        });
    }

    /// The list of what failed.
    fn problem_list(&mut self, ctx: &egui::Context) {
        let window = egui::Modal::new("problems".into()).show(ctx, |ui| {
            ui.set_width(520.0);
            let problems = self.problems();
            ui.label(RichText::new(format!("{} failed", problems.len())).size(20.0));
            egui::ScrollArea::vertical()
                .max_height(300.0)
                .show(ui, |ui| {
                    for problem in problems {
                        ui.label(problem);
                    }
                });
            ui.button("Close").clicked()
        });
        self.with_problems = !(window.inner || window.should_close());
    }

    /// The dialog with the ways to save.
    fn save(&mut self, ctx: &egui::Context) {
        let Some(saving) = &mut self.saving else {
            return;
        };
        let folder = answer(&mut saving.folder).and_then(|folders| folders.into_iter().next());
        let mut target = folder.map(Target::Folder);
        let is_busy = saving.stage.is_some() || saving.folder.is_some();
        let is_working = matches!(self.state, State::Working(_));
        let mut is_over = false;
        let window = egui::Modal::new("save".into()).show(ctx, |ui| {
            ui.set_width(520.0);
            let (kept, all) = (self.choice.kept(), self.choice.fates().len());
            let title = format!("{kept} of {} to keep", count(all, "photo"));
            ui.label(RichText::new(title).size(20.0));
            let others = self.choice.photos.len() - self.choice.failed().count() - all;
            if is_working {
                ui.label("Beaker is still judging. You can save when it is done, or stop it.");
                if ui.button("Stop judging").clicked() {
                    self.state = State::Stopped;
                }
            } else if others > 0 {
                let others = count(others, "photo");
                ui.label(format!("{others} not judged yet: nothing is saved for them."));
            }
            ui.add_enabled_ui(all > 0 && !is_working && !is_busy, |ui| {
                if ui.button("Write stars").clicked() {
                    target = Some(Target::Stars);
                }
                quiet(
                    ui,
                    "Into an XMP file beside each photo, where photo programs look for them: 5 for a \
                     photo to keep, 1 for the rest.",
                );
                if ui.button("Copy the kept photos to a folder…").clicked() {
                    let start = parent_of(&self.choice.photos);
                    saving.folder = Some(ask(ctx, move |dialog| {
                        Vec::from_iter(dialog.set_directory(start).pick_folder())
                    }));
                }
                quiet(ui, "With the RAW files beside them. No file there is replaced.");
            });
            ui.label("The photos themselves are never changed.");
            if let Some((text, share)) = saving.stage.as_ref().and_then(Stage::text) {
                ui.horizontal(|ui| {
                    bar(ui, share);
                    ui.label(text);
                });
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
            if saving.stage.is_none() {
                is_over = ui.button("Close").clicked();
            } else if ui.button("Stop").clicked() {
                saving.run = None;
            }
        });
        if let Some(target) = target {
            self.start(target);
        } else if (is_over || window.should_close()) && !is_busy {
            self.saving = None;
        }
    }

    /// Starts to save.
    fn start(&mut self, target: Target) {
        let photos = self.choice.photos.clone();
        let run = work::save(photos, self.choice.fates(), target, self.post.clone());
        self.saving = Some(Saving {
            stage: Some(Stage::default()),
            run: Some(run),
            ..Saving::default()
        });
    }
}

impl Names {
    fn new(jobs: SyncSender<Unnamed>, handle: Handle) -> Self {
        Self {
            jobs,
            _handle: handle,
            stage: Stage::default(),
            known: HashMap::new(),
        }
    }
}

/// Whether it has birds, and no line gave their names.
fn can_be_named(seen: &Seen) -> bool {
    let birds = seen.birds();
    !birds.is_empty() && birds.iter().all(|bird| bird.species.is_none())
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

/// How much is done, or that something goes on if that is not known.
fn bar(ui: &mut egui::Ui, share: Option<f32>) {
    match share {
        Some(share) => {
            let bar = egui::ProgressBar::new(share).fill(QUIET);
            ui.add(bar.desired_width(160.0).desired_height(6.0))
        }
        None => ui.add(egui::Spinner::new().size(16.0)),
    };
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

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::choice::tests::{answers, sources};
    use crate::work::Stop;
    use beaker::series::Shot;
    use egui_kittest::{kittest::Queryable, Harness};
    use std::sync::mpsc::sync_channel;

    /// The photos of `choice::tests`, judged, without a thread that looks for more.
    pub fn judged(photos: Vec<Source>, ctx: &egui::Context) -> Photos {
        let mut open = found(photos, ctx);
        for (i, answer) in answers().enumerate() {
            judge(&open, i, answer);
        }
        open.state = State::Done;
        open
    }

    fn found(photos: Vec<Source>, ctx: &egui::Context) -> Photos {
        let open = Photos::new(Vec::new(), ctx);
        let found = Found {
            photos,
            ..Found::default()
        };
        send(&open, News::Found(Arc::new(found)));
        open
    }

    /// Lets the window hear that a photo was read.
    fn read(open: &Photos, i: usize, seen: &Seen) {
        let image = egui::ColorImage::new([6, 4], Color32::GRAY);
        let ctx = &open.post.ctx;
        let thumbnail = ctx.load_texture("photo", image, egui::TextureOptions::LINEAR);
        let unjudged = Shot {
            sharpness: None,
            ..seen.shot.clone()
        };
        let seen = Seen {
            shot: unjudged,
            birds: None,
            ..seen.clone()
        };
        send(open, News::Read(i, seen, thumbnail));
    }

    /// Lets the window hear what came of a photo.
    pub fn judge(open: &Photos, i: usize, answer: Result<Seen, String>) {
        if let Ok(seen) = &answer {
            read(open, i, seen);
        }
        send(open, News::Judged(i, answer));
    }

    /// Lets the window hear something.
    pub fn send(photos: &Photos, news: News) {
        photos.post.news.send(news).unwrap();
    }

    fn window(open: Photos) -> Harness<'static, Photos> {
        let show = |ctx: &egui::Context, open: &mut Photos| open.show(ctx, false);
        let mut window = Harness::new_state(show, open);
        window.run();
        window
    }

    /// Waits until beaker is done with what was opened.
    fn wait(open: &mut Photos) {
        while !matches!(open.state, State::Done) || open.is_saving() {
            assert!(matches!(open.state, State::Working(_) | State::Done));
            std::thread::sleep(Duration::from_millis(5));
            open.hear();
        }
    }

    #[test]
    fn each_stage_has_its_name_and_can_be_stopped() {
        let run = Stop::default();
        let mut open = Photos::new(Vec::new(), &egui::Context::default());
        open.state = State::Working(Handle(run.clone()));
        let mut window = window(open);
        let hears = |window: &mut Harness<Photos>, news, told: &str| {
            send(window.state(), news);
            window.run();
            window.get_by_label(told);
            window.get_by_label("Stop");
        };
        let role = Role::Detect;
        let doing = News::Doing;
        let looking = doing(Watched::Searching { photos: 1240 });
        hears(&mut window, looking, "Looking for photos: 1,240 so far");
        let found = Found {
            photos: sources(),
            ..Found::default()
        };
        let found = News::Found(Arc::new(found));
        hears(&mut window, found, "Judging the photos: 0 of 7");

        // The photos that are read are on the screen during all that comes before the first is judged.
        let seen = answers().next().unwrap().unwrap();
        read(window.state(), 0, &seen);
        let (done, total) = (12_000_000, Some(31_360_052));
        let downloading = doing(Watched::Downloading { role, done, total });
        let told = "Downloading the bird detector: 12 of 31 MB";
        hears(&mut window, downloading, told);
        window.get_by_label_contains("0.jpg");
        window.get_by_label("Leave to beaker: not judged yet");
        let opening = doing(Watched::Opening { role });
        hears(&mut window, opening, "Opening the bird detector");
        let told = "Preparing the bird detector for this Mac's GPU, only this once: up to 15 s";
        hears(&mut window, doing(Watched::Preparing { role }), told);
        assert!(!window.state().is_judging());
        let (device, seconds) = (beaker::session::Device::Cpu, 0.3);
        let opened = doing(Watched::Opened {
            role,
            device,
            seconds,
        });
        hears(&mut window, opened, "Judging the photos: 0 of 7");
        assert!(window.state().is_judging());
        let judged = News::Judged(0, Ok(seen));
        hears(&mut window, judged, "Judging the photos: 1 of 7");

        window.get_by_label("Stop").click();
        window.run();
        window.get_by_label("Stopped: 1 of 7 judged");
        assert!(run.load(std::sync::atomic::Ordering::Relaxed));
        window.get_by_label("Go on").click();
        window.run();
        // The end of the first run is not that of the second.
        let late = News::Ended(run, Err("too late".into()));
        send(window.state(), late);
        // There are no such files.
        wait(window.state_mut());
        window.run();
        window.get_by_label("Judged 1 photo");
        window.get_by_label("6 failed…");
    }

    #[test]
    fn a_search_can_be_stopped_and_begun_again() {
        let folder = tempfile::tempdir().unwrap();
        let open = Photos::new(vec![folder.path().into()], &egui::Context::default());
        let mut window = window(open);
        window.get_by_label("Stopped looking for photos");
        window.get_by_label("Go on").click();
        window.run();
        wait(window.state_mut());
        window.run();
        window.get_by_label("There are no photos to show");
        window.get_by_label_contains("no photos in this folder");
    }

    #[test]
    fn birds_and_names_come_from_lines() {
        let folder = tempfile::tempdir().unwrap();
        let photo = folder.path().join("a.png");
        image::RgbImage::new(60, 40).save(&photo).unwrap();
        let bird = r#"{"bbox":{"x1":10,"y1":5,"x2":50,"y2":35},"confidence":0.9,"species":{
            "rank":"species","scientific":"Pica pica","english":"Eurasian Magpie",
            "probability":0.97,"guesses":[]}}"#;
        let line = format!(r#"{{"photo":"a.png","width":60,"height":40,"birds":[{bird}]}}"#);
        let lines = folder.path().join("birds.jsonl");
        std::fs::write(&lines, line).unwrap();
        let ctx = egui::Context::default();
        let mut open = Photos::open(vec![lines], &ctx);
        wait(&mut open);
        let window = window(open);
        window.get_by_label("Judged 1 photo");
        window.get_by_label_contains("Eurasian Magpie (Pica pica) 97%");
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
        open.names = Some(Names::new(jobs, Handle(Stop::default())));
        open.hear();
        (open, waiting)
    }

    #[test]
    fn a_name_is_awaited_only_where_one_can_come() {
        let folder = tempfile::tempdir().unwrap();
        let (open, _waiting) = with_names(folder.path());
        let mut window = window(open);
        for (photo, is_awaited) in [(2, true), (5, false), (0, false)] {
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
}
