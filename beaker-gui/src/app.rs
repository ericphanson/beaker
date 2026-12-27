//! The app: it holds everything that is open, listens to the work in the background, draws the frame around the
//! views, and applies their actions.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::sync::Arc;

use beaker::photo::Found;
use beaker::watch::Stage;
use egui::{
    vec2, Align, Event, FocusDirection, Key, Layout, Margin, Modifiers, Panel, Ui, ViewportCommand,
};

use crate::collection::{title, Collection, Edit, Fate, Filter, Query, Shown, Within};
use crate::full::FullPhotos;
use crate::kept::{self, Diary, Entry, Kept};
use crate::nav::{Nav, Place, Step};
use crate::recent::{self, Recent};
use crate::settings::Settings;
use crate::status::{State, Status};
use crate::style::{serif, BAND, BOTTOM, LABEL, MARGIN, PAGE, RED, TOP};
use crate::tiles::Tiles;
use crate::view::{self, Action, Cx, Pick, View};
use crate::widgets::{self, Button, Look};
use crate::work::{self, Handle, Known, News, Post, Saved, Target};

/// The folders for beaker's own files. In a browser and in tests there are none, and then nothing is kept.
#[derive(Default)]
pub struct Folders {
    /// For settings and the list of what was opened.
    pub config: Option<PathBuf>,
    /// For what can be computed again.
    pub cache: Option<PathBuf>,
    /// For what cannot.
    pub data: Option<PathBuf>,
}

#[derive(Default)]
struct Views {
    start: view::start::Start,
    life: view::life::LifeList,
    photos: view::photos::Photos,
    photo: view::photo::OnePhoto,
    series: view::series::Series,
    collages: view::collages::Collages,
    settings: view::settings::Page,
}

pub struct App {
    /// What was opened. Nothing if the first screen is shown.
    paths: Vec<PathBuf>,
    found: Option<Arc<Found>>,
    collection: Collection,
    nav: Nav,
    filter: Filter,
    acts_on_all: bool,
    has_column: bool,
    has_panel: bool,
    has_settings: bool,

    /// What is shown, for which version of the collection and which query.
    shown: Shown,
    shown_for: Option<(u64, Query)>,
    neighbors: [Option<String>; 2],
    views: Views,
    tiles: Tiles,
    full: FullPhotos,

    settings: Settings,
    recent: Recent,
    kept: Arc<Kept>,
    diary: Arc<Diary>,
    /// What the diary said when the photos were opened.
    entries: HashMap<PathBuf, Entry>,

    status: Status,
    work: Option<Handle>,
    saving: Option<Handle>,
    /// What is being written.
    fates: Vec<Fate>,
    dialog: Option<(Pick, Receiver<Vec<PathBuf>>)>,
    news: Receiver<News>,
    post: Post,
    /// Waits until everything is saved.
    is_closing: bool,
    /// The slash that opened the search is still to come as text.
    has_slash: bool,
}

impl App {
    pub fn new(ctx: &egui::Context, paths: Vec<PathBuf>, folders: Folders) -> Self {
        crate::style::apply(ctx);
        let (sender, news) = channel();
        let post = Post {
            news: sender,
            ctx: ctx.clone(),
        };
        let config = |name: &str| folders.config.as_ref().map(|folder| folder.join(name));
        let kept = Arc::new(Kept::new(folders.cache.clone()));
        let settings = Settings::load(config("settings.json"));
        let mut app = Self {
            paths: Vec::new(),
            found: None,
            collection: Collection::default(),
            nav: Nav::default(),
            filter: Filter::default(),
            acts_on_all: false,
            has_column: false,
            has_panel: false,
            has_settings: false,
            shown: Shown::default(),
            shown_for: None,
            neighbors: [None, None],
            views: Views::default(),
            tiles: Tiles::default(),
            full: FullPhotos::new(post.clone()),
            settings,
            recent: Recent::load(config("recent.json")),
            kept,
            diary: Arc::new(Diary::new(
                folders.data.map(|folder| folder.join("decisions.jsonl")),
            )),
            entries: HashMap::new(),
            status: Status::default(),
            work: None,
            saving: None,
            fates: Vec::new(),
            dialog: None,
            news,
            post,
            is_closing: false,
            has_slash: false,
        };
        app.open(paths);
        app
    }

    fn open(&mut self, paths: Vec<PathBuf>) {
        if paths.is_empty() {
            return;
        }
        let absolute = |path: &PathBuf| std::path::absolute(path).unwrap_or(path.clone());
        let paths = Vec::from_iter(paths.iter().map(absolute));
        // The list is a convenience, so failing to write it is no reason to stop.
        let _ = self.recent.add(paths.clone());
        self.paths = paths;
        self.close();
        self.start();
    }

    /// Forgets what is open, together with all news about it.
    fn close(&mut self) {
        let (sender, news) = channel();
        self.news = news;
        self.post.news = sender;
        self.tiles = Tiles::new(self.kept.clone(), self.post.clone());
        self.full = FullPhotos::new(self.post.clone());
        (self.work, self.found, self.status) = (None, None, Status::default());
        self.collection = Collection::default();
        (self.shown, self.shown_for) = (Shown::default(), None);
        (self.nav, self.filter, self.views) = (Nav::default(), Filter::default(), Views::default());
        (self.has_panel, self.acts_on_all) = (false, false);
    }

    fn start(&mut self) {
        self.status.begin();
        let (kept, diary, options) = (
            self.kept.clone(),
            self.diary.clone(),
            self.settings.options.clone(),
        );
        self.work = Some(work::open(
            self.paths.clone(),
            options,
            kept,
            diary,
            self.post.clone(),
        ));
    }

    /// Analyzes the photos that are left.
    fn go_on(&mut self) {
        let Some(found) = self.found.clone() else {
            self.start();
            return;
        };
        let has_names = |photo: usize| {
            self.collection.photos[photo]
                .birds()
                .iter()
                .all(|bird| bird.species.is_some())
        };
        let mut photos = self.collection.unanalyzed();
        if self.status.nameless.take().is_some() {
            let all = 0..self.collection.photos.len();
            let nameless =
                |&photo: &usize| self.collection.photos[photo].is_analyzed() && !has_names(photo);
            photos.extend(all.filter(nameless));
        }
        self.status.begin();
        let (options, kept) = (self.settings.options.clone(), self.kept.clone());
        self.work = Some(work::analyze(
            found,
            photos,
            options,
            kept,
            self.post.clone(),
        ));
    }

    /// Takes the news from the background.
    fn hear(&mut self, ctx: &egui::Context) {
        // What somebody clicks or types is about what was on the screen, so nothing changes in that moment.
        let acts = |event: &Event| matches!(event, Event::Key { .. } | Event::PointerButton { .. });
        if ctx.input(|input| input.events.iter().any(acts)) {
            ctx.request_repaint();
            return;
        }
        // Uploading many pictures at once would stop the scrolling.
        let mut room = 400;
        let mut has_changed = false;
        while room > 0 {
            let Ok(news) = self.news.try_recv() else {
                break;
            };
            room -= if matches!(news, News::Tile(..) | News::Full(..)) {
                25
            } else {
                1
            };
            has_changed |= !matches!(
                news,
                News::Tile(..) | News::Full(..) | News::Doing(_) | News::Saving(_)
            );
            self.take(ctx, news);
        }
        if room <= 0 {
            ctx.request_repaint();
        }
        if has_changed {
            self.status.count(&self.collection);
        }
    }

    fn take(&mut self, ctx: &egui::Context, news: News) {
        match news {
            News::Doing(event) => self.status.hear(event),
            News::Found(found) => {
                self.collection = Collection::new(found.photos.clone());
                self.collection.set_rules(self.settings.rules);
                let problem = |(path, error): &(String, _)| format!("{path}: {error:#}");
                self.status.lost = found.problems.iter().map(problem).collect();
                self.found = Some(found);
            }
            News::Known(known) => self.know(known),
            News::Read(photo, record) => self.collection.note(photo, record),
            News::Analyzed(photo, Ok(record)) => {
                self.collection.note(photo, record);
                let own = kept::own(&self.collection, [photo], &self.entries);
                if !own.names.is_empty() {
                    self.collection.note_own(own);
                }
            }
            News::Analyzed(photo, Err(problem)) => self.collection.note_problem(photo, problem),
            News::Nameless(problem) => self.status.nameless = Some(problem),
            News::Ended(result) => {
                self.work = None;
                self.status.state = match result {
                    _ if self.status.state == State::Stopping => State::Stopped,
                    Err(problem) => {
                        self.has_panel = true;
                        State::Failed(problem)
                    }
                    Ok(()) => State::Idle,
                };
            }
            News::Tile(want, picture) => self.tiles.take(ctx, want, picture),
            News::Full(photo, full) => self.full.take(photo, full),
            News::Saving(event) => self.status.saving.get_or_insert_default().hear(event),
            News::Saved(result) => self.saved(result),
            News::Trouble(problem) => {
                self.status.trouble = Some(problem);
                self.has_panel = true;
            }
        }
    }

    fn know(&mut self, known: Known) {
        for (photo, record) in known.records {
            self.collection.note(photo, record);
        }
        self.collection.note_saved_stars(&known.stars);
        self.entries = known.diary;
        let own = kept::own(
            &self.collection,
            0..self.collection.photos.len(),
            &self.entries,
        );
        self.collection.note_own(own);
    }

    fn save(&mut self, fates: Vec<Fate>, target: Target) {
        if self.saving.is_some() || fates.is_empty() {
            return;
        }
        let photos = self
            .collection
            .photos
            .iter()
            .map(|photo| photo.source.clone());
        self.fates = fates.clone();
        self.status.saving = Some(Stage::default());
        self.status.saved = None;
        self.has_panel = true;
        self.saving = Some(work::save(
            photos.collect(),
            fates,
            target,
            self.post.clone(),
        ));
    }

    fn saved(&mut self, result: Result<Saved, String>) {
        (self.saving, self.status.saving) = (None, None);
        if let Ok(saved) = &result {
            let is_written = |fate: &&Fate| saved.written.contains(&fate.photo);
            let written = self.fates.iter().filter(is_written);
            // Only stars of the owner's are read back.
            let stars = written.map(|fate| (fate.photo, fate.stars.filter(|_| fate.is_decided)));
            self.collection.note_saved_stars(&Vec::from_iter(stars));
            self.write_down(&saved.written);
        }
        let is_fine = matches!(&result, Ok(saved) if saved.errors.is_empty());
        self.has_panel |= !is_fine;
        self.status.saved = Some(result);
    }

    /// Writes what the owner decided about these photos into the diary.
    fn write_down(&self, photos: &[usize]) {
        let entries = kept::entries(&self.collection, photos);
        work::keep(self.diary.clone(), entries, self.post.clone());
    }

    fn query(&self) -> Query {
        Query {
            filter: self.filter.clone(),
            within: self.nav.within(),
            kinds: self.settings.kinds,
            photos: self.settings.photos,
        }
    }

    /// Works out what is shown, if anything changed.
    fn update(&mut self) {
        self.collection.refresh();
        let now = (self.collection.version(), self.query());
        if self.shown_for.as_ref() == Some(&now) {
            return;
        }
        self.shown = self.collection.shown(&now.1);
        self.neighbors = [None, None];
        if let Within::Kind(key) = &now.1.within {
            let within = self.nav.steps().iter().find_map(|step| match step {
                Step::Family(family) => Some(Within::Family(family.clone())),
                _ => None,
            });
            let all = self.collection.shown(&Query {
                within: within.unwrap_or_default(),
                ..now.1.clone()
            });
            let here = all.kinds.iter().position(|kind| kind.key() == key);
            let key = |k: Option<usize>| Some(all.kinds.get(k?)?.key().to_string());
            self.neighbors = [
                key(here.and_then(|here| here.checked_sub(1))),
                key(here.map(|here| here + 1)),
            ];
        }
        self.shown_for = Some(now);
    }

    /// The only place where the owner's actions change anything.
    fn apply(&mut self, action: Action, ctx: &egui::Context) {
        match action {
            Action::Go(place) => {
                self.nav.go(place);
                self.has_settings = false;
            }
            Action::Enter(step) => self.nav.enter(step),
            Action::Up => {
                if self.has_settings {
                    self.apply(Action::Settings, ctx);
                } else if !self.nav.up() && self.has_panel {
                    self.has_panel = false;
                }
            }
            Action::Back(steps) => self.nav.back(steps),
            Action::Settings => {
                self.has_settings = !self.has_settings;
                self.views.settings.close();
            }
            Action::Panel => self.has_panel = !self.has_panel,
            Action::Column => self.has_column = !self.has_column,

            Action::Ask(pick) => self.ask(pick, ctx),
            Action::Open(paths) => self.open(paths),
            Action::Stop => {
                // Dropping it stops the work.
                self.work = None;
                self.status.state = State::Stopping;
            }
            Action::GoOn => self.go_on(),
            Action::TryAgain => {
                self.full.forget_failures();
                for photo in self.collection.forget_problems() {
                    self.tiles.forget(photo);
                }
                self.status.count(&self.collection);
                self.go_on();
            }

            Action::Toggle(items) => {
                let selection = &mut self.collection.selection;
                let is_on = items.iter().any(|item| selection.contains(item));
                for item in items {
                    if is_on {
                        selection.remove(&item);
                    } else {
                        selection.insert(item);
                    }
                }
                self.acts_on_all = false;
            }
            Action::Select(items) => {
                self.collection.selection.extend(items);
                self.acts_on_all = false;
            }
            Action::Unselect => self.collection.selection.clear(),
            Action::ActOnAll(all) => self.acts_on_all = all,

            Action::Filter(filter) => self.filter = filter,
            Action::SortKinds(order) => self.set(|settings| settings.kinds = order),
            Action::SortPhotos(order) => self.set(|settings| settings.photos = order),
            Action::TileSize(size) => self.settings.tile_size = size,
            Action::Set(settings) => {
                let has_other_options = settings.options != self.settings.options;
                self.set(|own| *own = *settings);
                self.collection.set_rules(self.settings.rules);
                if has_other_options && !self.paths.is_empty() {
                    // The parts that were made in the same way are kept, so this can be over at once.
                    self.reopen();
                }
            }

            Action::Rate(photos, stars) => {
                let edit = Edit {
                    stars: photos.iter().map(|&photo| (photo, stars)).collect(),
                    ..Edit::default()
                };
                if self.collection.edit(edit) {
                    self.write_down(&photos);
                }
            }
            Action::Undo => {
                let photos = self.collection.undo();
                photos
                    .into_iter()
                    .for_each(|photos| self.write_down(&photos));
            }
            Action::Redo => {
                let photos = self.collection.redo();
                photos
                    .into_iter()
                    .for_each(|photos| self.write_down(&photos));
            }

            Action::SaveStars => {
                let photos = self.collection.own().stars.keys();
                let fate = |&photo: &usize| self.collection.fate(photo);
                let fates = photos.filter_map(fate).collect();
                self.save(fates, Target::Stars);
            }
            Action::WriteStars(fates) => self.save(fates, Target::Stars),
            Action::Copy(fates) => {
                self.fates = fates;
                self.ask(Pick::Target, ctx);
            }
            Action::StopSaving => self.saving = None,
            Action::Dismiss => (self.status.saved, self.has_panel) = (None, false),
            Action::DeleteKept => self.kept.shrink(0),
        }
    }

    fn set(&mut self, change: impl FnOnce(&mut Settings)) {
        change(&mut self.settings);
        if let Err(error) = self.settings.save() {
            self.status.trouble = Some(format!("Beaker cannot save its settings: {error}"));
        }
    }

    /// Starts the work again with other options, without going anywhere else.
    fn reopen(&mut self) {
        let nav = std::mem::take(&mut self.nav);
        let filter = std::mem::take(&mut self.filter);
        self.close();
        (self.nav, self.filter) = (nav, filter);
        // The numbers of photos can be other ones after the search.
        self.nav.leave_photos();
        self.start();
    }

    fn ask(&mut self, pick: Pick, ctx: &egui::Context) {
        if self.dialog.is_none() {
            let start = self
                .paths
                .first()
                .and_then(|path| Some(path.parent()?.to_path_buf()));
            self.dialog = Some((pick, work::ask(ctx, pick, start)));
        }
    }

    /// Opens or saves what was chosen in a dialog.
    fn answer(&mut self) {
        let Some((pick, dialog)) = &self.dialog else {
            return;
        };
        let (pick, paths) = match dialog.try_recv() {
            Err(TryRecvError::Empty) => return,
            answer => (*pick, answer.unwrap_or_default()),
        };
        self.dialog = None;
        match (pick, paths.first()) {
            (_, None) => {}
            (Pick::Target, Some(folder)) => {
                let fates = std::mem::take(&mut self.fates);
                self.save(fates, Target::Folder(folder.clone()));
            }
            _ => self.open(paths),
        }
    }

    /// Keys that work everywhere, dropped files, and the end.
    fn events(&mut self, ctx: &egui::Context) {
        // A key that is held down moves on through the photos, but it decides and presses buttons only once.
        let arrows = [
            Key::ArrowLeft,
            Key::ArrowRight,
            Key::ArrowUp,
            Key::ArrowDown,
        ];
        let is_typing = ctx.text_edit_focused();
        ctx.input_mut(|input| {
            input.events.retain(|event| match event {
                Event::Key { key, repeat, .. } => !repeat || is_typing || arrows.contains(key),
                _ => true,
            })
        });
        let mut dropped = ctx.input(|input| input.raw.dropped_files.clone());
        if cfg!(target_arch = "wasm32") {
            // Dropped files have no path in a browser.
            dropped.clear();
        }
        self.open(
            dropped
                .into_iter()
                .map(|file| file.path().to_path_buf())
                .collect(),
        );
        self.answer();

        let pressed = |modifiers: Modifiers, key: Key| {
            ctx.input_mut(|input| input.consume_key(modifiers, key))
        };
        let redo = Modifiers::COMMAND | Modifiers::SHIFT;
        for (modifiers, key, action) in [
            (Modifiers::COMMAND, Key::O, Action::Ask(Pick::Folder)),
            (Modifiers::COMMAND, Key::S, Action::SaveStars),
            (Modifiers::COMMAND, Key::Num1, Action::Go(Place::LifeList)),
            (Modifiers::COMMAND, Key::Num2, Action::Go(Place::Photos)),
            (Modifiers::COMMAND, Key::Num3, Action::Go(Place::Series)),
            (Modifiers::COMMAND, Key::Num4, Action::Go(Place::Collages)),
        ] {
            if pressed(modifiers, key) {
                self.apply(action, ctx);
            }
        }
        if !is_typing {
            if pressed(redo, Key::Z) || pressed(Modifiers::COMMAND, Key::Y) {
                self.apply(Action::Redo, ctx);
            } else if pressed(Modifiers::COMMAND, Key::Z) {
                self.apply(Action::Undo, ctx);
            }
        }
        if pressed(Modifiers::COMMAND, Key::Q) {
            ctx.send_viewport_cmd(ViewportCommand::Close);
        }
        if widgets::has_keys(ctx) {
            // The arrow keys are for the view. egui would also move the focus to the next button with them.
            if ctx.input(|input| arrows.iter().any(|&key| input.key_pressed(key))) {
                ctx.memory_mut(|memory| memory.move_focus(FocusDirection::None));
            }
            if pressed(Modifiers::NONE, Key::Escape) {
                self.apply(Action::Up, ctx);
            }
            if pressed(Modifiers::NONE, Key::Slash) && !self.paths.is_empty() {
                self.has_slash = true;
                ctx.memory_mut(|memory| memory.request_focus(widgets::search_id()));
            }
        }

        if self.has_slash {
            // The field would get the character, too, which may come with the next frame.
            let mut is_first = true;
            ctx.input_mut(|input| {
                input.events.retain(|event| {
                    let Event::Text(text) = event else {
                        return true;
                    };
                    !std::mem::take(&mut is_first) || text != "/"
                })
            });
            self.has_slash = is_first;
        }

        if ctx.input(|input| input.viewport().close_requested()) && self.saving.is_some() {
            ctx.send_viewport_cmd(ViewportCommand::CancelClose);
            self.is_closing = true;
        }
        if self.is_closing && self.saving.is_none() {
            self.is_closing = false;
            // If something went wrong, it can be read first.
            let is_fine = matches!(&self.status.saved, Some(Ok(saved)) if saved.errors.is_empty());
            if is_fine {
                ctx.send_viewport_cmd(ViewportCommand::Close);
            }
        }
    }

    pub fn show(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        self.events(&ctx);
        self.hear(&ctx);
        self.update();
        let actions = self.draw(ui);
        self.tiles.end_frame(&self.collection);
        self.full.end_frame(&self.collection);
        let has_actions = !actions.is_empty();
        for action in actions {
            self.apply(action, &ctx);
        }
        if has_actions {
            // What they changed is shown at once.
            ctx.request_repaint();
        } else if self.status.is_working() || self.saving.is_some() {
            // The time left changes also while there are no news.
            ctx.request_repaint_after(std::time::Duration::from_secs(1));
        }
        if can_drop() && ctx.input(|input| !input.raw.hovered_files.is_empty()) {
            drop_here(&ctx);
        }
    }

    fn draw(&mut self, ui: &mut Ui) -> Vec<Action> {
        let mut views = std::mem::take(&mut self.views);
        let is_closing = self.is_closing;
        let (has_panel, has_settings) = (self.has_panel && !self.has_settings, self.has_settings);
        let name = title(&self.paths);
        let is_open = !self.paths.is_empty();
        let place = self.nav.place;
        let mut cx = Cx {
            collection: &self.collection,
            shown: &self.shown,
            query: self
                .shown_for
                .as_ref()
                .map(|(_, query)| query)
                .expect("`update` was called"),
            nav: &self.nav,
            settings: &self.settings,
            status: &self.status,
            recent: &self.recent,
            kept: &self.kept,
            neighbors: &self.neighbors,
            acts_on_all: self.acts_on_all,
            has_column: self.has_column,
            tiles: &mut self.tiles,
            full: &mut self.full,
            actions: Vec::new(),
        };
        if !is_open && !has_settings {
            views.start.show(ui, &mut cx);
        } else {
            let is_narrow = widgets::is_narrow(ui);
            top(ui, &mut cx, &name, has_settings, is_narrow);
            if is_narrow {
                let band = egui::Frame::NONE.fill(BAND);
                Panel::bottom("places")
                    .frame(band)
                    .exact_size(TOP)
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.x = 3.0;
                        ui.horizontal(|ui| tabs(ui, &mut cx, has_settings, true));
                    });
            }
            let view: &mut dyn View = match (place, cx.nav.steps().last()) {
                _ if has_settings => &mut views.settings,
                (_, Some(Step::Photo(_))) => &mut views.photo,
                (Place::LifeList, Some(Step::Kind(_))) | (Place::Photos, _) => &mut views.photos,
                (Place::LifeList, _) => &mut views.life,
                (Place::Series, _) => &mut views.series,
                (Place::Collages, _) => &mut views.collages,
            };
            let line = egui::Frame::NONE.fill(PAGE).inner_margin(Margin {
                left: MARGIN as i8,
                right: 16,
                top: 14,
                bottom: 12,
            });
            Panel::top("sentence")
                .frame(line)
                .show_separator_line(false)
                .show(ui, |ui| sentence(ui, &mut cx, view));
            let has_band = !has_settings && place != Place::Collages;
            if has_band {
                let band = egui::Frame::NONE
                    .fill(BAND)
                    .inner_margin(Margin::symmetric(16, 11));
                let band = Panel::bottom("actions")
                    .frame(band)
                    .show_separator_line(false)
                    .exact_size(BOTTOM);
                band.show(ui, |ui| {
                    // Where there is no room for all buttons, the band can be pushed to the side.
                    let is_long = ui.available_width() < 1000.0;
                    let area = egui::ScrollArea::new([is_long, false]).id_salt("actions");
                    let area = area.auto_shrink(false);
                    area.scroll_bar_visibility(
                        egui::scroll_area::ScrollBarVisibility::AlwaysHidden,
                    )
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 8.0;
                            view.bottom(ui, &mut cx);
                        });
                    });
                });
            }
            if has_panel {
                let panel = egui::Frame::NONE
                    .fill(LABEL)
                    .inner_margin(Margin::symmetric(24, 18));
                let width = view::panel::WIDTH.min(ui.max_rect().width());
                let panel = Panel::right("panel")
                    .frame(panel)
                    .show_separator_line(false)
                    .exact_size(width);
                panel.show(ui, |ui| view::panel::show(ui, &mut cx));
            }
            let body = egui::CentralPanel::default().frame(egui::Frame::NONE.fill(PAGE));
            body.show(ui, |ui| {
                // On a phone the panel covers everything.
                if ui.available_width() > 1.0 {
                    view.body(ui, &mut cx);
                }
            });
        }
        if is_closing {
            egui::Modal::new(egui::Id::unique("closing")).show(ui.ctx(), |ui| {
                ui.set_width(380.0);
                ui.label(egui::RichText::new("Beaker is still saving").font(serif(21.0)));
                ui.label("It closes as soon as that is done.");
            });
        }
        let actions = cx.actions;
        self.views = views;
        actions
    }
}

/// The band at the top: what is open, the places, the search, and what beaker is doing.
fn top(ui: &mut Ui, cx: &mut Cx, name: &str, has_settings: bool, is_narrow: bool) {
    let band = egui::Frame::NONE.fill(BAND).inner_margin(Margin {
        left: 8,
        right: 10,
        top: 7,
        bottom: 0,
    });
    let band = Panel::top("top")
        .frame(band)
        .show_separator_line(false)
        .exact_size(TOP);
    band.show(ui, |ui| {
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = 2.0;
            open_menu(ui, cx, name);
            ui.add_space(6.0);
            if !is_narrow {
                tabs(ui, cx, has_settings, false);
            }
            ui.with_layout(Layout::right_to_left(Align::Min), |ui| {
                if Button::new("Settings").look(Look::Bare).show(ui).clicked() {
                    cx.act(Action::Settings);
                }
                doing(ui, cx, is_narrow);
                ui.add_space(6.0);
                let mut filter = cx.query.filter.clone();
                let width = (ui.available_width() - 12.0).min(270.0);
                if width > 90.0 && widgets::search(ui, &mut filter.text, width).changed() {
                    // Names are searched for in the whole list.
                    if matches!(cx.query.within, Within::Kind(_)) || cx.nav.photo().is_some() {
                        cx.act(Action::Back(0));
                    }
                    cx.act(Action::Filter(filter));
                }
            });
        });
    });
}

fn tabs(ui: &mut Ui, cx: &mut Cx, has_settings: bool, fills: bool) {
    let width = if fills {
        ui.available_width() / 4.0 - 3.0
    } else {
        0.0
    };
    for place in Place::ALL {
        let is_open = cx.nav.place == place && !has_settings;
        if widgets::tab(ui, place.title(), is_open, vec2(width, TOP - 7.0)).clicked() {
            cx.act(Action::Go(place));
        }
    }
}

/// The name of what is open, as a menu with the ways to open something else.
fn open_menu(ui: &mut Ui, cx: &mut Cx, name: &str) {
    let mut short: String = name.chars().take(32).collect();
    if short.len() < name.len() {
        short.push('…');
    }
    let button = Button::new(&short).font(serif(16.0)).look(Look::Bare);
    let label = format!("{name}. Open something else");
    widgets::menu(ui, button.name(&label), |ui| {
        if widgets::menu_item(ui, "Open a folder…", false).clicked() {
            cx.act(Action::Ask(Pick::Folder));
        }
        if widgets::menu_item(ui, "Open photos…", false).clicked() {
            cx.act(Action::Ask(Pick::Files));
        }
        // The first one is open now.
        let mut others = cx.recent.items().iter().skip(1).take(8).peekable();
        if others.peek().is_some() {
            widgets::menu_line(ui);
        }
        for paths in others {
            if widgets::menu_item(ui, &recent::title(paths), false).clicked() {
                cx.act(Action::Open(paths.clone()));
            }
        }
    });
}

/// A few words about the work, which open the panel with the rest.
fn doing(ui: &mut Ui, cx: &mut Cx, is_narrow: bool) {
    let status = cx.status;
    if status.is_quiet() {
        return;
    }
    let (text, is_bad) = match &status.state {
        _ if status.saving.is_some() => ("Saving".into(), false),
        State::Failed(_) => ("Stopped by an error".into(), true),
        State::Stopping => ("Stopping".into(), false),
        State::Stopped => (format!("Stopped at {}", status.numbers()), false),
        State::Working if status.all == 0 => ("Looking for photos".into(), false),
        State::Working => match status.stage.text() {
            Some((text, _)) => (text, false),
            _ => (
                status.left().map_or(status.numbers(), |left| {
                    format!("{}, {left}", status.numbers())
                }),
                false,
            ),
        },
        State::Idle if status.trouble.is_some() => ("Not saved".into(), true),
        State::Idle if status.failed > 0 => (format!("{} failed", status.failed), true),
        State::Idle if status.nameless.is_some() => ("No names".into(), true),
        State::Idle if !status.lost.is_empty() => ("Not found".into(), true),
        State::Idle => ("Saved".into(), false),
    };
    // On a phone there is only room for a word, and the panel has the rest.
    let is_long = is_narrow && text.len() > 14;
    let button = Button::new(if is_long { "Working" } else { &text });
    let button = button.name(&text).look(Look::Bare);
    let button = if is_bad { button.color(RED) } else { button };
    if button
        .show(ui)
        .on_hover_text("Show the progress and what failed")
        .clicked()
    {
        cx.act(Action::Panel);
    }
}

/// The first line: the sentence at the left and the sorting at the right. If the sentence is long, it gets more lines.
fn sentence(ui: &mut Ui, cx: &mut Cx, view: &mut dyn View) {
    ui.spacing_mut().item_spacing = vec2(8.0, 6.0);
    let width = ui.available_width();
    let has_sorting = width > 640.0;
    ui.horizontal_top(|ui| {
        let left = if has_sorting { width - 330.0 } else { width };
        ui.scope(|ui| {
            ui.set_max_width(left);
            ui.horizontal_wrapped(|ui| {
                ui.set_min_height(32.0);
                view.sentence(ui, cx);
            });
        });
        if has_sorting {
            ui.with_layout(Layout::right_to_left(Align::Min), |ui| view.sorting(ui, cx));
        }
    });
}

fn drop_here(ctx: &egui::Context) {
    let layer = egui::LayerId::new(egui::Order::Foreground, egui::Id::unique("drop"));
    let (painter, screen) = (ctx.layer_painter(layer), ctx.content_rect());
    painter.rect_filled(screen, 0.0, LABEL.gamma_multiply(0.9));
    let middle = egui::Align2::CENTER_CENTER;
    painter.text(
        screen.center(),
        middle,
        "Drop to open",
        serif(30.0),
        crate::style::INK,
    );
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut Ui, _: &mut eframe::Frame) {
        self.show(ui);
    }

    /// The usual way out takes ONNX Runtime apart while a thread may still load a model with it, which crashes.
    #[cfg(not(target_arch = "wasm32"))]
    fn on_exit(&mut self, _: Option<&eframe::glow::Context>) {
        let _ = self.diary.write();
        // SAFETY: it ends the process, and nothing runs after it.
        unsafe { libc::_exit(0) }
    }
}

/// egui receives no files on Wayland, and in a browser they have no path.
pub fn can_drop() -> bool {
    !cfg!(target_arch = "wasm32") && std::env::var_os("WAYLAND_DISPLAY").is_none()
}

#[cfg(test)]
mod tests;
