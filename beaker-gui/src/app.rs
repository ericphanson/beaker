//! The app: it holds everything that is open, listens to the work in the background, puts the views into the frame, and
//! applies their actions.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::sync::Arc;

use beaker::models::Role;
use beaker::photo::{is_photo, real, Found, Why};
use beaker::sort::{gather, Sort};
use beaker::watch::{self, megabytes, Stage};
use egui::{Event, FocusDirection, Key, Modifiers, Ui, ViewportCommand};

use crate::collage::cutouts::Cut;
use crate::collage::{animation, Make};
use crate::collection::{title, Collection, Edit, Filter, Item, Query, Shown, Within};
use crate::coming::{Coming, NextFrame};
use crate::examples;
use crate::flight::Flights;
use crate::frame::{self, Away, DrawerSize, Frame, Message};
use crate::full::FullPhotos;
use crate::kept::{self, Diary, Entry, Kept};
use crate::nav::{Nav, Over, Place, Step};
use crate::outline::Outlines;
use crate::recent::Recent;
use crate::save::{self, Plan, What};
use crate::settings::Settings;
use crate::sheets::Sheets;
use crate::status::{Load, State, Status};
use crate::style::{self, ground, serif, TITLE};
use crate::tiles::Tiles;
use crate::view::{self, collages::Collages, facets::Filters, Action, Cx, Drawer, Pick, View};
use crate::wait::{Missing, Wait};
use crate::widgets;
use crate::work::cuts::{self, Survey, Told, Wants};
use crate::work::{self, Handle, Job, Known, News, Options, Post, Saved};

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
    species: view::species::Species,
    photos: view::photos::Photos,
    photo: view::photo::OnePhoto,
    all_series: view::all_series::AllSeries,
    series: view::series::OneSeries,
    end: view::all_series::End,
    collages: Collages,
    filters: Filters,
}

/// The name of a tab, if one is open. An empty name is for the first one.
type OpenTab = Option<&'static str>;

/// Which tab of each drawer is open.
struct Open {
    filters: OpenTab,
    view: OpenTab,
    collage: OpenTab,
    /// On the same page while a bird is selected.
    bird: OpenTab,
}

impl Default for Open {
    fn default() -> Self {
        // A photo gets all of the room until somebody touches a tab.
        Self {
            filters: Some(""),
            view: None,
            collage: Some(""),
            bird: Some(""),
        }
    }
}

/// When so many photos can be seen, beaker asks for its models.
const ENOUGH: usize = 8;

/// A list often comes to rest a little below its top.
const AT_TOP: f32 = 4.0;

const UNDO: Option<(&str, Action)> = Some(("Undo", Action::Undo));

/// The families of birds, which are a file of the website.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Families {
    /// Birds wait for them.
    Awaited,
    /// Birds are shown without them.
    Late,
    Known,
}

pub struct App {
    /// What was opened. Nothing if the first screen is shown.
    paths: Vec<PathBuf>,
    found: Option<Arc<Found>>,
    /// Whether what earlier sessions left behind has arrived.
    is_known: bool,
    collection: Collection,
    nav: Nav,
    filter: Filter,
    /// Whether the photos are the examples of the site.
    has_examples: bool,
    /// Whether beaker has asked for the models that these photos need, and how many photos it has read since the start.
    has_asked: bool,
    read: usize,
    /// Whether the detector, or all models, were to be downloaded ahead since the page was loaded, and since when nothing
    /// else goes on.
    has_fetched_first: bool,
    has_fetched: bool,
    quiet_since: Option<f64>,
    /// Whether touching a tile selects it.
    is_selecting: bool,
    /// The first photos of the series that the owner is done with.
    passed: HashSet<usize>,

    families: Families,
    /// What is shown, for which version of the collection and which query.
    shown: Shown,
    shown_for: Option<(u64, Query)>,
    /// Whether it stays as it is until one leaves the page.
    is_held: bool,
    views: Views,
    tree: crate::tree::Tree,
    sheets: Sheets,
    open: Open,
    message: Option<Message>,
    /// The collage of the photos before, until those that are open now have been found.
    last_collage: Option<(Collages, Vec<PathBuf>)>,
    /// The photos that were open before somebody started over, as long as that can be undone.
    left: Option<Vec<PathBuf>>,
    /// How far the view was scrolled in the last frame.
    scrolled: f32,
    /// Whether it has scrolled since the frame before.
    is_moving: bool,
    away: Away,
    /// The place and the level for which `away` holds.
    away_at: (Place, usize),
    /// The page that is open, and how many there were before.
    page: (Place, Vec<Step>),
    visit: u64,
    flights: Flights,
    tiles: Tiles,
    full: FullPhotos,

    settings: Settings,
    recent: Recent,
    kept: Arc<Kept>,
    diary: Arc<Diary>,
    /// What the diary said when the photos were opened.
    entries: HashMap<PathBuf, Entry>,

    status: Status,
    /// What the open page still needs, and the line for it.
    wait: Wait,
    work: Option<Handle>,
    saving: Option<Saving>,
    /// Cuts out the birds of the collage, and those of the photo that is open.
    cutting: Option<work::Cutting>,
    /// Those about which it has not told everything yet, and the photos in which it looks for water and ground.
    cuts: Vec<Cut>,
    surveys: Vec<Survey>,
    /// What is being written.
    wanted: Option<(Plan, Vec<Item>)>,
    dialog: Option<(Pick, Receiver<Vec<PathBuf>>)>,
    news: Receiver<News>,
    post: Post,
    next_frame: NextFrame,
    /// Waits until everything is saved.
    is_closing: bool,
}

/// Files that are being written. This goes on when other photos are opened, so it has news of its own.
struct Saving {
    /// The work stops when this is dropped, and then says how far it has come.
    handle: Option<Handle>,
    /// A browser sends them with the others.
    news: Receiver<News>,
    /// Whether the photos are not open any more.
    is_past: bool,
}

impl App {
    pub fn new(ctx: &egui::Context, paths: Vec<PathBuf>, folders: Folders) -> Self {
        Self::with(Post::new(ctx), paths, folders)
    }

    /// Others can do the work, and what they say arrives here.
    pub fn with(
        (post, news): (Post, Receiver<News>),
        paths: Vec<PathBuf>,
        folders: Folders,
    ) -> Self {
        crate::style::apply(&post.ctx);
        let next_frame = NextFrame::new(&post.ctx);
        let config = |name: &str| folders.config.as_ref().map(|folder| folder.join(name));
        let kept = Arc::new(Kept::new(folders.cache.clone()));
        let settings = Settings::load(config("settings.json"));
        let mut app = Self {
            paths: Vec::new(),
            found: None,
            is_known: false,
            collection: Collection::default(),
            nav: Nav::default(),
            filter: Filter::default(),
            has_examples: false,
            has_asked: false,
            read: 0,
            has_fetched_first: false,
            families: match crate::names::take_families() {
                true => Families::Known,
                false => Families::Awaited,
            },
            has_fetched: false,
            quiet_since: None,
            is_selecting: false,
            passed: HashSet::new(),
            shown: Shown::default(),
            shown_for: None,
            is_held: false,
            views: Views::default(),
            tree: crate::tree::Tree::new(folders.data.clone()),
            sheets: Sheets::default(),
            open: Open::default(),
            message: None,
            last_collage: None,
            left: None,
            scrolled: 0.0,
            is_moving: false,
            away: Away::default(),
            away_at: (Place::Species, 0),
            page: (Place::Species, Vec::new()),
            visit: 0,
            flights: Flights::default(),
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
            wait: Wait::default(),
            work: None,
            saving: None,
            cutting: None,
            cuts: Vec::new(),
            surveys: Vec::new(),
            wanted: None,
            dialog: None,
            news,
            post,
            next_frame,
            is_closing: false,
        };
        if paths.is_empty() && work::HAS_EXAMPLES {
            app.show_examples();
        } else {
            app.open(paths);
        }
        app
    }

    fn open(&mut self, mut paths: Vec<PathBuf>) {
        if paths.is_empty() {
            return;
        }
        if work::ADDS {
            // On a phone, photos are chosen a few at a time.
            paths.retain(|path| !self.paths.contains(path));
            if paths.is_empty() {
                return;
            }
            #[cfg(target_arch = "wasm32")]
            if self.left.take().is_some() {
                work::remove_own(&paths);
            }
            paths.extend(self.paths.iter().cloned());
            // Those that this browser has kept, if the examples were shown.
            #[cfg(target_arch = "wasm32")]
            paths.extend(work::own().paths);
            paths.order_by(Ord::cmp);
            paths.dedup();
        }
        let absolute = |path: &PathBuf| std::path::absolute(path).unwrap_or(path.clone());
        let paths = Vec::from_iter(paths.iter().map(absolute));
        // The list is a convenience, so failing to write it is no reason to stop.
        let _ = self.recent.add(paths.clone());
        // An address that was opened stays, but the examples lead nowhere in other photos.
        // Whoever adds photos to make a collage goes on with that.
        if !self.paths.is_empty() || self.has_examples {
            self.nav.restart(self.nav.place);
        }
        let collage = self.collage();
        self.close();
        self.last_collage = collage;
        self.filter = Filter::default();
        (self.paths, self.has_examples, self.left) = (paths, false, None);
        self.start();
    }

    /// Opens the photos that come with the site.
    fn show_examples(&mut self) {
        if !self.paths.is_empty() {
            self.nav.restart(Place::default());
        }
        self.close();
        self.filter = Filter::default();
        (self.paths, self.has_examples) = (Vec::new(), true);
        self.start();
    }

    fn start_over(&mut self, ctx: &egui::Context) {
        let left = std::mem::take(&mut self.paths);
        self.nav.restart(Place::default());
        self.close();
        self.filter = Filter::default();
        if work::HAS_EXAMPLES {
            self.show_examples();
        }
        self.left = Some(left);
        self.say(ctx, "Started over".into(), UNDO);
    }

    /// Once "Undo" is gone, a browser deletes the photos that were left.
    #[cfg(target_arch = "wasm32")]
    fn forget_left(&mut self) {
        if self.message.is_none() && self.left.take().is_some() {
            work::remove_own(&[]);
        }
    }

    fn is_empty(&self) -> bool {
        self.paths.is_empty() && !self.has_examples
    }

    /// The collage, and the paths of the photos that it is made of. It stays when photos are added.
    fn collage(&mut self) -> Option<(Collages, Vec<PathBuf>)> {
        let photos = self.collection.photos.iter();
        let paths = Vec::from_iter(photos.map(|photo| photo.source.path.clone()));
        if paths.is_empty() {
            // The last photos have not been read yet.
            return self.last_collage.take();
        }
        Some((std::mem::take(&mut self.views.collages), paths))
    }

    /// Forgets what is open, together with all news about it.
    fn close(&mut self) {
        self.tree.close();
        let (sender, news) = channel();
        self.news = news;
        self.post.news = sender;
        self.tiles = Tiles::new(self.kept.clone(), self.post.clone());
        self.full = FullPhotos::new(self.post.clone());
        if cfg!(target_arch = "wasm32") {
            // The files are not finished, and nobody waits for them any more.
            self.saving = None;
        }
        let progress = self.status.saving.take();
        let before = std::mem::take(&mut self.status);
        // A download goes on without photos.
        (self.status.fetching, self.status.loads) = (before.fetching, before.loads);
        self.status.now = before.now;
        (self.work, self.found) = (None, None);
        if let Some(saving) = &mut self.saving {
            saving.is_past = true;
            self.status.saving = progress;
        }
        // The numbers of the photos are other ones now.
        self.wanted = None;
        self.dialog.take_if(|(pick, _)| *pick == Pick::Target);
        self.stop_cutting();
        (self.collection, self.is_known) = (Collection::default(), false);
        (self.shown, self.shown_for, self.is_held) = (Shown::default(), None, false);
        (self.views, self.message, self.is_selecting) = (Views::default(), None, false);
        self.last_collage = None;
        self.passed.clear();
    }

    fn start(&mut self) {
        if self.has_examples && !self.settings.options.fresh_examples {
            // Nothing has to be computed or downloaded for them but their pixels.
            return examples::open(&self.post);
        }
        self.status.begin();
        self.fetch();
        let may_download = self.may_download();
        self.status.needs_models = !may_download && self.missing() > 0;
        (self.has_asked, self.read) = (false, 0);
        let (kept, diary, options) = (
            self.kept.clone(),
            self.diary.clone(),
            self.settings.options.clone(),
        );
        let paths = match self.has_examples {
            true => examples::paths().collect(),
            false => self.paths.clone(),
        };
        self.work = Some(work::open(
            paths,
            options,
            may_download,
            kept,
            diary,
            self.post.clone(),
        ));
        if self.status.is_fetching() {
            let missing = self.missing_models().into_iter();
            let missing = missing.filter_map(|role| work::missing(role, &self.settings.options));
            let text = format!("Downloading models ({} MB)", megabytes(missing.sum()));
            self.say(&self.post.ctx.clone(), text, Some(("Stop", Action::Stop)));
        }
    }

    /// Analyzes the photos that are left, or asks for the models that this needs.
    fn go_on(&mut self) {
        let is_costly = work::is_costly() && !self.has_agreed();
        if is_costly && self.missing() > 0 {
            self.has_asked = true;
            self.nav.open(Over::Models);
            return;
        }
        self.agree(true);
        self.analyze();
    }

    /// Notes whether beaker may download its models.
    fn agree(&mut self, may_download: bool) {
        let agreed_to = match may_download {
            true => work::made_by(&Default::default()),
            false => Default::default(),
        };
        let own = &self.settings;
        if work::ASKS && (own.has_declined == may_download || own.agreed_to != agreed_to) {
            self.set(|settings| {
                (settings.agreed_to, settings.has_declined) = (agreed_to, !may_download)
            });
        }
    }

    /// Whether beaker may download its models without a question.
    fn may_download(&self) -> bool {
        let is_fine = self.has_agreed() || !work::is_costly();
        !work::ASKS || !self.settings.has_declined && is_fine
    }

    /// Downloads the models that are missing and what runs them, also while somebody still chooses photos, unless they do not
    /// want that.
    fn fetch(&mut self) {
        self.has_fetched = true;
        self.fetch_only(self.missing_models());
    }

    fn fetch_only(&mut self, models: Vec<Role>) {
        if work::ASKS && self.may_download() {
            (self.status.fetching, self.status.unfetched) = (models.clone(), None);
            work::fetch(self.settings.options.clone(), models);
        }
    }

    /// On a good connection, the detector comes as soon as the page rests, so that it is there before the first photo. The
    /// other models wait until somebody wants to add photos, because many only look at the examples.
    fn fetch_if_quiet(&mut self, ctx: &egui::Context) {
        /// Seconds
        const REST: f64 = 3.0;
        if !self.will_fetch() {
            return;
        }
        let is_cutting = !self.cuts.is_empty() || !self.surveys.is_empty();
        let is_working = self.status.is_working() || self.saving.is_some() || is_cutting;
        if is_working || self.is_moving || !self.tiles.is_complete() {
            self.quiet_since = None;
            return;
        }
        let now = ctx.input(|input| input.time);
        let left = REST - (now - *self.quiet_since.get_or_insert(now));
        if left > 0.0 {
            ctx.request_repaint_after(std::time::Duration::from_secs_f64(left));
        } else {
            self.has_fetched_first = true;
            let mut models = self.missing_models();
            models.retain(|role| work::files(Role::Detect).any(|file| file == *role));
            if self.has_examples && !models.is_empty() {
                work::look_ahead();
            }
            self.fetch_only(models);
        }
    }

    /// Whether that is still to come.
    fn will_fetch(&self) -> bool {
        !self.has_fetched && !self.has_fetched_first && work::is_fast()
    }

    /// How many bytes have to be downloaded for the present settings.
    fn missing(&self) -> u64 {
        let needed = self.settings.options.roles();
        let missing = |role| work::missing(role, &self.settings.options);
        needed.into_iter().filter_map(missing).sum()
    }

    /// The models that have to be downloaded, in the order in which their results are wanted. Only collages need the one for
    /// cutouts. The other files of the detector come last, so that nobody waits longer for names.
    fn missing_models(&self) -> Vec<Role> {
        let needed = self.settings.options.roles();
        let mut all = vec![Role::Detect, Role::Identify, Role::Cutout, Role::Quality];
        all.retain(|role| *role == Role::Cutout || needed.contains(role));
        all.extend(work::files(Role::Detect).skip(1));
        all.retain(|role| work::missing(*role, &self.settings.options).is_some());
        all
    }

    /// Whether the owner has agreed to download the models of this version of beaker. If the page was closed during the
    /// download, it goes on without asking again.
    fn has_agreed(&self) -> bool {
        self.settings.agreed_to == work::made_by(&Default::default())
    }

    /// Whether these photos wait for a question that has not been asked yet.
    fn is_to_ask(&self) -> bool {
        self.status.needs_models && !self.has_asked && !self.settings.has_declined
    }

    /// Whether a photo has not been searched for birds, or has birds that nobody has tried to name.
    fn is_unfinished(&self) -> bool {
        let is_nameless = |photo: &crate::collection::Photo| {
            let mut birds = photo.birds().iter();
            self.settings.options.names && birds.any(|bird| bird.species.is_none())
        };
        !self.collection.unanalyzed().is_empty() || self.collection.photos.iter().any(is_nameless)
    }

    fn analyze(&mut self) {
        let Some(found) = self.found.clone() else {
            self.start();
            return;
        };
        let was_nameless = self.status.nameless.take().is_some();
        let needs_names = |photo: &usize| {
            let mut birds = self.collection.photos[*photo].birds().iter();
            self.status.outdated.contains(photo)
                || was_nameless && birds.any(|bird| bird.species.is_none())
        };
        let mut photos = self.collection.unanalyzed();
        photos.extend((0..self.collection.photos.len()).filter(needs_names));
        self.status.begin();
        self.fetch();
        let (options, kept) = (self.settings.options.clone(), self.kept.clone());
        self.work = Some(work::analyze(
            found,
            photos,
            options,
            kept,
            self.post.clone(),
        ));
    }

    /// Whether the birds can change their places without moving what somebody is looking at.
    fn may_sort_again(&self, ctx: &egui::Context) -> bool {
        if self.is_moving {
            ctx.request_repaint(); // To ask again when it has come to rest
            return false;
        }
        let is_list = self.nav.place == Place::Species && self.nav.steps().is_empty();
        let is_at_top = is_list && self.nav.over.is_none() && self.scrolled < AT_TOP;
        is_at_top || self.nav.place != self.page.0
    }

    /// Takes the news from the background.
    fn hear(&mut self, ctx: &egui::Context) {
        // What somebody clicks or types is about what was on the screen, so nothing changes in that moment.
        let acts = |event: &Event| matches!(event, Event::Key { .. } | Event::PointerButton { .. });
        if ctx.input(|input| input.events.iter().any(acts)) {
            ctx.request_repaint();
            return;
        }
        // Uploading many pictures at once would stop the scrolling. While the view moves, one large tile fills the room.
        let mut room = if self.is_moving { 50 } else { 400 };
        let mut has_changed = false;
        // What is known about birds waits for the families, or the birds would change their places when these arrive. But it
        // does not wait for long, because the download can fail.
        let may_take = match self.families {
            Families::Awaited => true,
            Families::Late => self.may_sort_again(ctx),
            Families::Known => false,
        };
        if may_take && crate::names::take_families() {
            self.families = Families::Known;
            self.collection.renew_families();
        }
        if self.families == Families::Awaited && crate::names::are_families_late() {
            self.families = Families::Late;
        }
        let goes_on = self.families != Families::Awaited;
        while room > 0 && goes_on {
            let news = self.news.try_recv().ok();
            let of_save = || self.saving.as_ref()?.news.try_recv().ok();
            let Some(news) = news.or_else(of_save) else {
                break;
            };
            // Phones take a millisecond for a picture of 500 x 500 pixels.
            room -= match &news {
                News::Tile(_, Ok(picture)) => 25 + (picture.pixels().len() / 5000) as i32,
                News::Tile(..) | News::Full(..) => 25,
                News::Told(..) | News::Excerpt(..) => 100,
                _ => 1,
            };
            has_changed |= !matches!(
                news,
                News::Tile(..)
                    | News::Full(..)
                    | News::Doing(_)
                    | News::Saving(_)
                    | News::Told(..)
                    | News::Excerpt(..)
                    | News::Cutting(_)
            );
            self.take(ctx, news);
        }
        if room <= 0 {
            ctx.request_repaint();
        }
        if has_changed {
            self.status
                .count(&self.collection, self.settings.options.names);
        }
    }

    fn take(&mut self, ctx: &egui::Context, news: News) {
        match news {
            News::Doing(event) => {
                // If the download ahead broke, the other models follow as soon as the connection is back.
                let has_detector = matches!(
                    event,
                    watch::Event::Opened {
                        role: Role::Detect,
                        ..
                    }
                );
                if has_detector && !self.status.is_fetching() {
                    self.fetch();
                }
                self.status.hear(event);
            }
            News::Here(role) => self.status.loads.retain(|load| load.role != role),
            News::Fetched(result) => {
                self.status.fetching.clear();
                // Photos that wait for a model try again now, and say what is wrong.
                if !self.status.is_working() {
                    self.status.loads.clear();
                    self.status.unfetched = result.err();
                }
            }
            News::Found(found) => {
                self.collection = Collection::new(found.photos.clone());
                self.collection.set_rules(self.settings.rules);
                if let Some((collage, paths)) = self.last_collage.take() {
                    self.views.collages = collage.move_to(&paths, &self.collection);
                    let now = self.collection.photos.iter();
                    if !now.map(|photo| &photo.source.path).eq(&paths) {
                        self.nav.leave_photos();
                    }
                }
                let problem = |(path, error): &(String, _)| format!("{path}: {error:#}");
                self.status.lost = found.problems.iter().map(problem).collect();
                // Others were left out for a reason that nobody needs to know, such as a RAW file beside its JPEG.
                let unreadable = found.left_out.iter();
                let unreadable = unreadable.filter(|(_, why)| **why == Why::Unreadable);
                let unreadable = gather(unreadable.map(|(path, why)| (path.clone(), *why)));
                self.status
                    .lost
                    .extend(beaker::photo::left_out(&unreadable));
                self.found = Some(found);
            }
            News::Known(known) => self.know(known),
            News::Glanced(all) => {
                let photos = Vec::from_iter(all.iter().map(|(photo, _)| *photo));
                self.collection.note_glances(all);
                self.forget_others(photos);
            }
            News::Read(photo, mut record) => {
                // Birds that are only named again can be selected, so they stay.
                let known = &self.collection.photos[photo].record.birds;
                record.birds = record.birds.or_else(|| known.clone());
                self.collection.note(photo, record);
                self.forget_others([photo]);
                self.read += 1;
                // Nobody should wait for the question until all of many photos have been read.
                let is_time = self.read >= ENOUGH.min(self.collection.photos.len());
                if self.is_to_ask() && is_time {
                    self.go_on();
                }
            }
            News::Analyzed(photo, Ok(record)) => {
                self.status.outdated.remove(&photo);
                self.collection.note(photo, record);
                self.forget_others([photo]);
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
                        self.nav.open(Over::Work);
                        State::Failed(problem)
                    }
                    Ok(()) => {
                        self.status.note_time();
                        State::Idle
                    }
                };
                let is_idle = self.status.state == State::Idle;
                if is_idle && self.is_to_ask() && self.is_unfinished() {
                    self.go_on();
                }
            }
            News::Tile(want, picture) => self.tiles.take(ctx, want, picture),
            News::Full(photo, full) => self.full.take(photo, full),
            #[cfg(target_arch = "wasm32")]
            News::Block(photo, block, pixels) => {
                if let Some(Ok(full)) = self.full.get(photo) {
                    full.take(ctx, block, pixels);
                }
            }
            News::Saving(event) => self.status.saving.get_or_insert_default().hear(event),
            News::Saved(result) => self.saved(result),
            News::Shared => self.status.handed = Some("Shared"),
            News::Told(number, told) => {
                cuts::note(&mut self.cuts, number, &told);
                self.note_cuts();
                match told {
                    Told::Cutout(cutout) => {
                        self.views.collages.put(&self.post, number, cutout);
                    }
                    Told::Traced(traced) => self.views.photo.outlines.put(number, traced),
                    Told::Joints(joints) => self.views.collages.put_joints(number, joints),
                }
            }
            News::Surveyed(survey, found) => {
                self.surveys.retain(|own| *own != survey);
                self.note_cuts();
                self.views.collages.know_places(survey, found);
            }
            News::Excerpt(bird, closeness, detail) => {
                self.views.collages.see(ctx, bird, closeness, detail);
            }
            News::Cutting(event) => self.status.hear_cutting(event),
            News::Given(Ok(name)) => self.say(ctx, format!("Saved {name}"), None),
            News::Given(Err(problem)) => {
                (self.status.trouble, self.status.is_seen) = (Some(problem), false);
                self.nav.open(Over::Work);
            }
            News::Trouble(problem) => {
                (self.status.trouble, self.status.is_seen) = (Some(problem), false);
                self.nav.open(Over::Work);
            }
        }
    }

    fn stop_cutting(&mut self) {
        (self.cutting, self.cuts, self.surveys) = Default::default();
    }

    /// Once every bird and every photo has its answer, nobody waits for these models any more.
    fn note_cuts(&mut self) {
        if self.cuts.is_empty() && self.surveys.is_empty() {
            self.status.end_cutting(None);
        }
    }

    /// Sends what the open page needs, unless it is on its way already. The birds of the page before come after its own. Returns
    /// whether it did.
    fn cut(&mut self, Wants { mut cuts, surveys }: Wants) -> bool {
        let is_outline = |cut: &Cut| Outlines::is_own(cut.number);
        let is_for_photo = cuts.first().map(is_outline);
        let others = self.cuts.iter();
        let others = others.filter(|cut| Some(is_outline(cut)) != is_for_photo);
        cuts.extend(others.cloned().map(|cut| Cut {
            is_rest: true,
            ..cut
        }));
        let what = |cut: &Cut| (cut.number, cut.has_cutout, cut.with_joints, cut.is_rest);
        let is_same = cuts.iter().map(what).eq(self.cuts.iter().map(what));
        if is_same && surveys == self.surveys {
            return false;
        }
        (self.cuts, self.surveys) = (cuts.clone(), surveys.clone());
        let start = || {
            let options = self.settings.options.clone();
            work::Cutting::start(options, self.kept.clone(), self.post.clone())
        };
        let cutting = self.cutting.get_or_insert_with(start);
        cutting.replace(Wants { cuts, surveys });
        true
    }

    fn know(&mut self, known: Known) {
        self.is_known = true;
        self.status.outdated = known.outdated;
        for (photo, record) in known.records {
            self.collection.note(photo, record);
        }
        if self.has_examples {
            self.collection.note_glances(examples::glances());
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

    /// Forgets the ratings of other photos that had the same paths, once it is known when these were taken.
    fn forget_others(&mut self, photos: impl IntoIterator<Item = usize>) {
        if self.entries.is_empty() {
            return;
        }
        for photo in photos {
            let one = &self.collection.photos[photo];
            let entry = self.entries.get(&real(&one.source.path));
            if entry.is_some_and(|entry| entry.is_of_another(&one.record)) {
                self.collection.forget_stars(photo);
            }
        }
    }

    /// Saves what is wanted. Everything but XMP files goes into the folder.
    fn save(&mut self, folder: Option<PathBuf>) {
        // On a computer, what is being saved is finished first. In a browser, the new files replace the others.
        if self.saving.is_some() && !cfg!(target_arch = "wasm32") {
            return;
        }
        let Some((plan, items)) = self.wanted.clone() else {
            return;
        };
        let shots = save::shots(&self.collection, &items, &plan);
        if shots.is_empty() {
            return;
        }
        let photos = self.collection.photos.iter();
        let job = Job {
            shots,
            options: self.settings.options.clone(),
            photos: photos.map(|photo| photo.source.clone()).collect(),
            plan,
        };
        self.status.saving = Some(Stage::default());
        self.status.saved = None;
        // A share sheet opens only after a touch.
        self.status.handed = (!crate::sheets::save::shares(&job.plan)).then_some("Downloaded");
        self.status.saved_what = self.wanted.clone();
        // The one before stops first.
        self.saving = None;
        let (sender, news) = channel();
        let post = Post {
            news: sender,
            ..self.post.clone()
        };
        self.saving = Some(Saving {
            handle: Some(work::save(job, folder, post)),
            news,
            is_past: false,
        });
    }

    fn saved(&mut self, result: Result<Saved, String>) {
        self.status.saving = None;
        let is_past = self.saving.take().is_some_and(|saving| saving.is_past);
        if let Some(saved) = result.as_ref().ok().filter(|_| !is_past) {
            self.collection.note_written_stars(&saved.written);
            let photos = saved.written.iter().map(|(photo, _)| *photo);
            self.write_down(&Vec::from_iter(photos));
        }
        #[cfg(target_arch = "wasm32")]
        if result.is_ok() && self.status.handed.is_some() {
            crate::web::hand_over(false);
        }
        // The sheet in which somebody saves says what became of it.
        self.status.is_seen = self.nav.over == Some(Over::Save);
        if result.is_err() && !self.status.is_seen {
            self.nav.open(Over::Work);
        }
        self.status.saved = Some(result);
    }

    /// After the owner has decided something about these photos. Whoever rates or names one photo after the other goes on
    /// in the same list, even if a photo does not belong to it anymore.
    fn decided(&mut self, photos: &[usize]) {
        self.write_down(photos);
        let open = self.nav.photo();
        self.is_held |= open.is_some_and(|item| self.shown.photos.contains(&item.photo));
    }

    /// Writes what the owner decided about these photos into the diary.
    fn write_down(&mut self, photos: &[usize]) {
        let entries = kept::entries(&self.collection, photos, &self.entries);
        // A photo can be analyzed again, or get its names later.
        let known = entries
            .iter()
            .map(|entry| (entry.photo.clone(), entry.clone()));
        self.entries.extend(known);
        work::keep(self.diary.clone(), entries, self.post.clone());
    }

    fn query(&self) -> Query {
        Query {
            filter: self.filter.clone(),
            within: self.nav.within(&self.collection),
            kinds: self.settings.kinds,
            photos: self.settings.photos,
        }
    }

    /// Works out what is shown, if anything changed.
    fn update(&mut self) {
        let page = (self.nav.place, self.nav.steps().to_vec());
        if self.page != page {
            // The next photo is on the same page.
            let of_photo = |(place, steps): &(Place, Vec<Step>)| {
                steps.last()?.photo()?;
                Some((*place, steps.len()))
            };
            if of_photo(&page).is_none_or(|here| of_photo(&self.page) != Some(here)) {
                self.visit += 1;
                self.is_held = false;
            }
            self.page = page;
            // "This" is another shot now.
            let is_past = |message: &mut Message| matches!(message.act, Some((_, Action::Only(_))));
            self.message.take_if(is_past);
        }
        self.collection.refresh();
        if self.is_held {
            return;
        }
        let now = (self.collection.version(), self.query());
        if self.shown_for.as_ref() == Some(&now) {
            return;
        }
        self.shown = self.collection.shown(&now.1);
        self.shown_for = Some(now);
    }

    /// The only place where the owner's actions change anything.
    fn apply(&mut self, action: Action, ctx: &egui::Context) {
        match action {
            // A collage of the selected birds.
            Action::Go(Place::Collages) if self.collection.selected_photos() > 0 => {
                let items = self.collection.selection.iter().copied().collect();
                self.apply(Action::Make(Make::Of(items)), ctx);
            }
            Action::Go(place) => {
                let is_other = self.nav.place != place;
                self.nav.forget_empty(&self.collection);
                if self.nav.go(place) {
                    if is_other {
                        self.end_selecting();
                    }
                } else {
                    // A touch on the tab that is open leads to the top.
                    self.views.species.scroll_to_top();
                    self.views.photos.scroll_to_top();
                    self.views.all_series.scroll_to_top();
                }
            }
            Action::Enter(step) => self.nav.enter(step),
            Action::Up => {
                if self.nav.over.is_some() {
                    self.nav.close();
                } else if self.is_collage() && self.views.collages.let_go() {
                    // A bird was selected.
                } else if self.is_selecting || !self.collection.selection.is_empty() {
                    self.end_selecting();
                } else {
                    self.nav.up();
                }
            }
            Action::BackTo(steps, step) => self.nav.back_to(steps, step),
            Action::Visit(place, step) => self.nav.visit(place, vec![step]),
            Action::Show(over) if self.nav.over == Some(over) => self.nav.close(),
            Action::Show(over) => self.nav.open(over),
            Action::ShowSave(what) => {
                self.sheets.save.wanted = Some(what);
                self.nav.open(Over::Save);
            }
            Action::ShowPlace => {
                self.sheets.settings.wants_place = true;
                self.nav.open(Over::Settings);
            }
            Action::Close => self.nav.close(),
            Action::Beside(by) => self.go_beside(by),
            Action::Choose(item) => self.nav.choose(item),
            Action::Home(place) => {
                self.nav.visit(place, Vec::new());
                self.views.photos.scroll_to_top();
            }

            Action::Ask(pick) => self.ask(pick),
            Action::Open(paths) => self.open(paths),
            Action::StartOver => self.start_over(ctx),
            Action::Download(is_wanted) => {
                self.nav.close();
                self.agree(is_wanted);
                if is_wanted && self.paths.is_empty() && !self.is_unfinished() {
                    self.fetch();
                } else if is_wanted {
                    self.analyze();
                }
            }
            Action::Stop => {
                if self.status.is_fetching() {
                    self.status.fetching.clear();
                    self.agree(false);
                    work::stop_fetching();
                    self.status.loads.clear();
                }
                if self.work.take().is_some() {
                    self.status.state = State::Stopping;
                } else if self.nav.over == Some(Over::Work) {
                    self.nav.close();
                }
            }
            Action::GoOn => self.go_on(),
            Action::TryAgain => {
                self.full.forget_failures();
                for photo in self.collection.forget_problems() {
                    self.tiles.forget(photo);
                }
                self.status
                    .count(&self.collection, self.settings.options.names);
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
                self.is_selecting |= !self.collection.selection.is_empty();
            }
            Action::Select(items) => {
                self.is_selecting |= !items.is_empty();
                self.collection.selection.extend(items);
            }
            Action::Selecting(true) => self.is_selecting = true,
            Action::Selecting(false) => self.end_selecting(),

            Action::Filter(filter) => self.filter = filter,
            Action::SortKinds(order) => self.set(|settings| settings.kinds = order),
            Action::SortPhotos(order) => self.set(|settings| settings.photos = order),
            Action::Resize(size) => self.set(|settings| settings.size = size),
            Action::Set(settings) => {
                let before = self.settings.options.clone();
                self.set(|own| *own = *settings);
                self.collection.set_rules(self.settings.rules);
                if self.settings.options != before {
                    // The next birds need models for these options.
                    self.stop_cutting();
                }
                let now = &self.settings.options;
                let is_fresh = before.fresh_examples || now.fresh_examples;
                let is_about_these = match self.has_examples {
                    true => is_fresh,
                    false => !self.paths.is_empty() && now.fresh_examples == before.fresh_examples,
                };
                if *now != before && is_about_these {
                    // The parts that were made in the same way are kept, so this can be over at once.
                    self.reopen(&before);
                    if self.status.needs_models && !before.fresh_examples {
                        // Whoever wants to see the models work wants to have them.
                        self.go_on();
                    }
                }
            }
            Action::AnalyzeAgain => self.reopen(&self.settings.options.clone()),
            #[cfg(target_arch = "wasm32")]
            Action::StartAnew => {
                self.set(|settings| {
                    (settings.agreed_to, settings.has_declined) = Default::default();
                    (settings.knows_collages, settings.plays) = (false, false);
                });
                work::start_anew(self.post.clone());
            }

            Action::Rate(photos, stars) => {
                let edit = Edit {
                    stars: photos.iter().map(|&photo| (photo, stars)).collect(),
                    ..Edit::default()
                };
                if self.collection.edit(edit) {
                    self.decided(&photos);
                    // In a series, one sees what has changed, and "Undo" is a button.
                    let is_series = matches!(self.nav.steps().last(), Some(Step::Series(..)));
                    if is_series {
                        self.message = None;
                        self.end_selecting();
                        if let ([photo], Some(5)) = (&photos[..], stars) {
                            self.offer_only(ctx, *photo);
                        }
                    } else if self.is_selecting {
                        let photos = beaker::count(photos.len(), "photo");
                        let text = match stars {
                            Some(5) => format!("{photos} kept"),
                            Some(1) => format!("{photos} rejected"),
                            _ => format!("{photos} rated"),
                        };
                        self.end_selecting();
                        self.say(ctx, text, UNDO);
                    }
                }
            }
            Action::Undo if self.is_collage() => self.views.collages.undo(),
            Action::Redo if self.is_collage() => self.views.collages.redo(),
            Action::Name(names) => {
                let photos = Vec::from_iter(names.iter().map(|(item, _)| item.photo));
                let edit = Edit {
                    names,
                    ..Edit::default()
                };
                let new = edit.names.first().cloned();
                if self.collection.edit(edit) {
                    self.decided(&photos);
                    if let Some((item, _)) = new {
                        let title = self.collection.title_of(item);
                        self.say(ctx, format!("Named {title}"), UNDO);
                    }
                }
            }
            Action::Only(photo) => {
                let shots = self
                    .collection
                    .series_of(photo)
                    .cloned()
                    .unwrap_or_default();
                let stars = |shot: usize| (shot, Some(if shot == photo { 5 } else { 1 }));
                let edit = Edit {
                    stars: shots.iter().copied().map(stars).collect(),
                    ..Edit::default()
                };
                if self.collection.edit(edit) {
                    self.decided(&shots);
                }
            }
            Action::Accept(series) => {
                self.passed.extend(series);
                self.end_selecting();
                self.nav.visit(Place::Series, vec![Step::End]);
            }
            Action::Done(series, next) => {
                self.passed.insert(series);
                self.end_selecting();
                match next {
                    Step::End => {
                        self.nav.visit(Place::Series, vec![Step::End]);
                        let mut photos = 0..self.collection.photos.len();
                        if photos.any(|photo| self.collection.keeps(photo)) {
                            self.nav.open(Over::Save);
                        }
                    }
                    next => self.nav.enter(next),
                }
            }
            Action::Undo if self.left.is_some() => {
                let left = self.left.take().unwrap_or_default();
                self.open(left);
            }
            Action::Undo => {
                if let Some(photos) = self.collection.undo() {
                    self.decided(&photos);
                    self.go_to_series(&photos);
                    self.say(ctx, changed(&photos, "undone"), None);
                }
            }
            Action::Redo => {
                if let Some(photos) = self.collection.redo() {
                    self.decided(&photos);
                    self.say(ctx, changed(&photos, "redone"), None);
                }
            }

            Action::Make(make) => {
                if matches!(make, Make::Of(_)) {
                    self.end_selecting();
                    self.nav.go(Place::Collages);
                }
                let is_play = matches!(make, Make::Animate(animation::Make::Play));
                // One can watch the birds while the file is made.
                if matches!(make, Make::Animate(animation::Make::File(_))) {
                    self.nav.close();
                }
                self.views.collages.make(make, &self.collection);
                if is_play && crate::is_calm() {
                    let plays = !self.views.collages.is_paused();
                    self.set(|settings| settings.plays = plays);
                }
            }
            Action::Excerpt(excerpt) => work::excerpt(excerpt, self.post.clone()),
            Action::Give(name, mime, bytes, is_shared) => {
                self.nav.close();
                work::give(name, mime, bytes.to_vec(), is_shared, self.post.clone());
            }

            Action::Save(plan, items) => {
                let is_folder = plan.what != What::Ratings && !cfg!(target_arch = "wasm32");
                self.wanted = Some((*plan, items));
                if is_folder {
                    self.ask(Pick::Target);
                } else {
                    self.save(None);
                }
            }
            Action::HandOver(is_shared) => {
                #[cfg(target_arch = "wasm32")]
                crate::web::hand_over(is_shared);
                // Whoever closes the share sheet has shared nothing.
                if !is_shared {
                    self.status.handed = Some("Downloaded");
                }
                self.status.is_seen = true;
            }
            Action::CopyText(text) => {
                ctx.copy_text(text);
                self.say(ctx, "Copied".into(), None);
            }
            Action::Say(text) => self.say(ctx, text, None),
            Action::StopSaving => {
                // On a computer, `News::Saved` still says how much there is. A browser has no files before the end.
                if cfg!(target_arch = "wasm32") {
                    (self.saving, self.status.saving) = (None, None);
                } else if let Some(saving) = &mut self.saving {
                    saving.handle = None;
                }
            }
            Action::Dismiss => {
                self.status.saved = None;
                self.nav.close();
            }
            Action::DeleteKept => self.kept.shrink(0),
        }
    }

    fn is_collage(&self) -> bool {
        let step = self.nav.steps().last();
        self.nav.place == Place::Collages
            && matches!(
                step,
                None | Some(Step::Birds | Step::Library(_) | Step::Background | Step::Places)
            )
    }

    fn end_selecting(&mut self) {
        self.is_selecting = false;
        self.collection.selection.clear();
    }

    /// Shows a message for a few seconds.
    fn say(&mut self, ctx: &egui::Context, text: String, act: Option<(&'static str, Action)>) {
        let now = ctx.input(|input| input.time);
        let until = now + if act.is_some() { 6.0 } else { 3.0 };
        self.message = Some(Message { text, act, until });
    }

    /// Whoever keeps another shot than beaker's may want only that one. On a computer, there is a button for it.
    fn offer_only(&mut self, ctx: &egui::Context, photo: usize) {
        let is_beakers = |place: &beaker::series::Place| place.keep;
        let shots = self
            .collection
            .series_of(photo)
            .map_or(&[][..], |shots| shots);
        let kept = shots
            .iter()
            .filter(|&&shot| self.collection.keeps(shot))
            .count();
        let is_own = !self.collection.place(photo).is_some_and(is_beakers);
        if is_own && kept > 1 && !Frame::of(ctx).is_desk() {
            let text = format!("{kept} of {} kept", shots.len());
            self.say(ctx, text, Some(("Only this", Action::Only(photo))));
        }
    }

    /// Whoever takes back a decision about a series sees it.
    fn go_to_series(&mut self, photos: &[usize]) {
        let here = match self.nav.steps().last() {
            Some(Step::Series(_, photo)) => Some(photo),
            Some(Step::End) => None,
            _ => return,
        };
        // If it was also about the shot in front, that one stays there.
        let here = here.filter(|photo| photos.contains(photo));
        let Some(&photo) = here.or(photos.first()) else {
            return;
        };
        let Some(first) = self
            .collection
            .series_of(photo)
            .and_then(|all| all.iter().min())
        else {
            return;
        };
        let first = *first;
        self.passed.remove(&first);
        let step = Step::Series(first, photo);
        match self.nav.steps().last() {
            Some(Step::End) => self.nav.visit(Place::Series, vec![step]),
            _ => self.nav.enter(step),
        }
    }

    /// Goes to the photo before or after the one that is open.
    fn go_beside(&mut self, by: i32) {
        let (photos, Some((_, query))) = (&self.shown.photos, &self.shown_for) else {
            return;
        };
        let here = self.nav.photo().map(|item| item.photo);
        let here = photos.iter().position(|&photo| Some(photo) == here);
        let next = here.and_then(|here| here.checked_add_signed(by as isize));
        if let Some(&photo) = next.and_then(|next| photos.get(next)) {
            let item = self.collection.focus(&self.shown, query, photo);
            self.nav.choose(item);
        }
    }

    /// Goes to the best photo of the species before or after the one whose photos are open.
    fn go_to_species(&mut self, by: isize) {
        let Some((Step::OfKind(item), before)) = self.nav.steps().split_last() else {
            return;
        };
        let within = match before.last() {
            Some(Step::Family(family)) => Within::Family(family.clone()),
            _ => Within::Everything,
        };
        let query = Query {
            within,
            ..self.query()
        };
        let kinds = self.collection.shown(&query).kinds;
        let id = self.collection.same(*item);
        let here = kinds.iter().position(|kind| kind.id == id);
        let next = here.and_then(|here| kinds.get(here.checked_add_signed(by)?));
        if let Some(kind) = next {
            self.is_held = false;
            self.nav.choose(kind.best);
        }
    }

    fn set(&mut self, change: impl FnOnce(&mut Settings)) {
        change(&mut self.settings);
        if let Err(error) = self.settings.save() {
            let problem = format!("Beaker cannot save its settings: {error}");
            (self.status.trouble, self.status.is_seen) = (Some(problem), false);
        }
    }

    /// Starts the work again with other options than `before`, without going anywhere else.
    fn reopen(&mut self, before: &Options) {
        let [found_by, _, _] = work::made_by(before);
        // Another search for birds gives them other numbers.
        let has_same_birds = work::made_by(&self.settings.options)[0] == found_by;
        // Examples are analyzed here to see how long everything takes, also the cutouts.
        let stays = has_same_birds && !self.has_examples;
        let collage = self.collage().filter(|_| stays);
        self.close();
        self.last_collage = collage;
        self.nav.hide_photos();
        self.start();
    }

    fn ask(&mut self, pick: Pick) {
        if self.dialog.is_none() {
            if pick != Pick::Target {
                self.fetch();
            }
            let start = self
                .paths
                .first()
                .and_then(|path| Some(path.parent()?.to_path_buf()));
            self.dialog = Some((pick, work::ask(self.post.clone(), pick, start)));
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
            (Pick::Target, Some(folder)) => self.save(Some(folder.clone())),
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
        #[cfg(target_arch = "wasm32")]
        let dropped = crate::web::dropped();
        #[cfg(not(target_arch = "wasm32"))]
        let dropped = ctx.input(|input| {
            let files = input.raw.dropped_files.iter();
            Vec::from_iter(files.map(|file| file.path().to_path_buf()))
        });
        self.open(dropped);
        self.answer();

        let pressed = |modifiers: Modifiers, key: Key| {
            ctx.input_mut(|input| input.consume_key(modifiers, key))
        };
        if self.nav.over == Some(Over::Tree) {
            if pressed(Modifiers::NONE, Key::Escape) && self.tree.back() {
                self.nav.close();
            }
            if pressed(Modifiers::COMMAND, Key::Z) {
                self.tree.undo();
            }
            if pressed(Modifiers::NONE, Key::Space) {
                self.tree.pause();
            }
            if pressed(Modifiers::COMMAND, Key::Q) {
                ctx.send_viewport_cmd(ViewportCommand::Close);
            }
            self.handle_close(ctx);
            return;
        }
        let redo = Modifiers::COMMAND | Modifiers::SHIFT;
        // As the button "Save" does there
        let save = match self.nav.place {
            Place::Collages => Action::Show(Over::Collage),
            _ => Action::Show(Over::Save),
        };
        let can_save = self.nav.place != Place::Games
            && (self.nav.place != Place::Collages || self.views.collages.can_be_saved());
        if pressed(Modifiers::COMMAND, Key::S) && can_save {
            self.apply(save, ctx);
        }
        for (modifiers, key, action) in [(Modifiers::COMMAND, Key::O, Action::Ask(Pick::Folder))]
            .into_iter()
            .chain(frame::keys().map(|(key, place)| (Modifiers::COMMAND, key, Action::Go(place))))
        {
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
            if pressed(Modifiers::NONE, Key::Slash) && !self.is_empty() {
                self.apply(Action::Show(Over::Find), ctx);
            }
            for (key, by) in [(Key::OpenBracket, -1), (Key::CloseBracket, 1)] {
                if pressed(Modifiers::NONE, key) {
                    self.go_to_species(by);
                }
            }
        }

        self.handle_close(ctx);
    }

    fn handle_close(&mut self, ctx: &egui::Context) {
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
        self.next_frame.begin(&ctx);
        self.status.now = self.post.now();
        self.events(&ctx);
        self.hear(&ctx);
        self.status.program = work::program();
        // Steps to species and birds have to wait until the photos are known, which takes a while if the website still
        // downloads the program for that. "Back" and "Close" work before.
        let can_follow = self.is_known || self.is_empty() || self.nav.is_clear(&self.collection);
        let before = (self.nav.place, self.nav.steps().to_vec());
        let is_other = can_follow && self.nav.follow(&self.collection);
        // What a sheet has changed is still true when the sheet is gone.
        if is_other && before != (self.nav.place, self.nav.steps().to_vec()) {
            self.message = None;
        }
        #[cfg(target_arch = "wasm32")]
        self.forget_left();
        self.update();
        if self.nav.over != Some(Over::Tree) {
            if self.nav.place == Place::Games {
                self.tree.leave_play();
            } else {
                self.tree.close();
            }
        }
        let (actions, wants) = self.draw(ui);
        if let Some(recipe) = self.views.collages.recipe(&self.settings.collage) {
            self.set(|settings| settings.collage = recipe);
        }
        self.tiles.end_frame(&self.collection);
        self.full.end_frame(&self.collection);
        let has_wants = self.cut(wants);
        let has_actions = has_wants || !actions.is_empty();
        for action in actions {
            self.apply(action, &ctx);
        }
        if has_actions {
            // What they changed is shown at once.
            ctx.request_repaint();
        } else if self.status.is_working() || self.saving.is_some() {
            // The time left changes also while there are no news.
            ctx.request_repaint_after(widgets::ALIVE);
        } else if !self.tiles.is_complete() || self.full.is_reading() {
            ctx.request_repaint_after_secs(crate::tiles::PATIENCE as f32);
        }
        if can_drop() && ctx.input(|input| !input.raw.hovered_files.is_empty()) {
            drop_here(&ctx);
            if !self.has_fetched {
                self.fetch();
            }
        }
        self.fetch_if_quiet(&ctx);
    }

    /// What is still to come by itself. With nothing, all stays as it is until somebody does something, apart from birds that move. What
    /// has failed doesn't come, until somebody or beaker tries it again. Only tests ask, in a browser as well.
    #[cfg_attr(not(any(test, target_arch = "wasm32")), expect(dead_code))]
    pub fn to_come(&self) -> Vec<Coming> {
        let collages = &self.views.collages;
        let is_collage = self.nav.place == Place::Collages;
        let has_field = is_collage && self.nav.steps().is_empty();
        let is_cutting = !self.cuts.is_empty() || !self.surveys.is_empty();
        let steps = self.wait.missing.steps_left();
        let others = [
            (Coming::Program, self.status.program.is_some()),
            (
                Coming::Models,
                self.status.is_fetching() || self.will_fetch(),
            ),
            (Coming::Analysis, self.work.is_some()),
            (Coming::Cutouts, is_cutting),
            (
                Coming::Words,
                has_field && collages.waits_for_words(self.status.now),
            ),
            (Coming::Previews, is_collage && collages.has_ordered_small()),
            (Coming::Film, is_collage && collages.is_filming()),
            (Coming::Files, self.saving.is_some()),
            (
                Coming::Photos,
                !self.tiles.is_complete() || self.full.is_reading(),
            ),
            (
                Coming::Frame,
                self.sheets.needs_frame(self.nav.over)
                    || self.next_frame.is_soon() && !self.has_motion(),
            ),
        ];
        let others = others.into_iter().filter(|(_, is_coming)| *is_coming);
        let others = others.map(|(what, _)| what);
        steps.map(Coming::Page).chain(others).collect()
    }

    /// What is on the screen, for tests in browsers: the address of the page, how full the line for the progress is, and on the page
    /// Collages the piece with the place of each bird. See `beaker-gui/web/live.mjs`.
    #[cfg(target_arch = "wasm32")]
    pub fn on_screen(&self) -> serde_json::Value {
        let collages = (self.nav.place == Place::Collages).then_some(&self.views.collages);
        serde_json::json!({
            "page": self.nav.address(),
            "line": self.wait.share(),
            "piece": collages.and_then(Collages::on_canvas),
        })
    }

    /// Whether birds move on the open page, for which it always needs another frame.
    pub fn has_motion(&self) -> bool {
        if self.nav.over == Some(Over::Tree) {
            return self.tree.running();
        }
        self.nav.place == Place::Collages && !self.views.collages.is_at_rest()
    }

    /// Notes what the open page still needs, once its view is drawn.
    fn note_missing(ui: &Ui, cx: &mut Cx, page: Missing) {
        let status = cx.status;
        let is_awaited = |load: &Load| match load.role {
            Role::Cutout | Role::Joints | Role::Surfaces => true,
            _ => status.is_working(),
        };
        let has_load = status.program.is_some() || status.loads.iter().any(is_awaited);
        let text = status.short().filter(|_| has_load);
        let missing = |role| work::missing(role, &cx.settings.options);
        let loading = (status.loading(missing), text);
        let time = ui.input(|input| input.time);
        if let Some(soon) = cx.wait.go_on(status.missing(page), loading, time) {
            ui.ctx().request_repaint_after(soon);
        }
    }

    fn draw(&mut self, ui: &mut Ui) -> (Vec<Action>, Wants) {
        self.status.is_seen |= self.nav.over == Some(Over::Work) && !self.status.is_working();
        let area = ui.ctx().content_rect();
        let frame = Frame::of(ui.ctx());
        style::follow(ui.ctx(), self.settings.is_dark);
        let mut views = std::mem::take(&mut self.views);
        let mut sheets = std::mem::take(&mut self.sheets);
        let is_empty = self.is_empty();
        let name = if self.has_examples {
            "Examples".into()
        } else {
            // Pickers of phones make up the names of files.
            match self.paths.len() {
                2.. if work::ADDS => "Your photos".into(),
                _ => title(&self.paths),
            }
        };
        let mut cx = Cx {
            frame,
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
            wait: &mut self.wait,
            recent: &self.recent,
            kept: &self.kept,
            name: &name,
            folder: match &self.paths[..] {
                [folder] if !is_photo(folder) => Some(folder),
                _ => None,
            },
            has_examples: self.has_examples,
            is_selecting: self.is_selecting,
            passed: &self.passed,
            visit: self.visit,
            room: 0.0,
            foot: 0.0,
            above: 0.0,
            scrolled: self.scrolled,
            tiles: &mut self.tiles,
            full: &mut self.full,
            painted: Vec::new(),
            cuts: Vec::new(),
            surveys: Vec::new(),
            actions: Vec::new(),
        };
        if cx.nav.over == Some(Over::Tree) {
            self.tree.show(ui, &mut cx, &mut views.collages, is_empty);
            Self::note_missing(ui, &mut cx, Missing::default());
        } else if is_empty && cx.nav.place != Place::Games {
            frame::within(ui, area, "start", |ui| views.start.show(ui, &mut cx));
            sheets.show(ui, &mut cx, area, &[]);
            Self::note_missing(ui, &mut cx, Missing::default());
        } else {
            let place = cx.nav.place;
            let steps = cx.nav.steps();
            let open = match place {
                Place::Collages if steps.is_empty() && views.collages.held.is_some() => {
                    &mut self.open.bird
                }
                Place::Collages if steps.is_empty() => {
                    self.open.bird = self.open.collage.map(|_| "");
                    &mut self.open.collage
                }
                _ => &mut self.open.view,
            };
            let view: &mut dyn View = match (place, steps.last()) {
                _ if cx.nav.photo().is_some() => &mut views.photo,
                _ if view::shows_photos(&cx) => &mut views.photos,
                (Place::Photos, _) => &mut views.photos,
                (Place::Species, _) => &mut views.species,
                (Place::Series, Some(Step::Series(..))) => &mut views.series,
                (Place::Series, Some(Step::End)) => &mut views.end,
                (Place::Series, _) => &mut views.all_series,
                (Place::Collages, _) => &mut views.collages,
                (Place::Games, _) => {
                    self.tree.prepare(&mut cx, &mut views.collages, is_empty);
                    &mut self.tree
                }
            };
            let has_filters = cx.nav.over == Some(Over::Filter) && view.has_filters();
            let verbs = |view: &dyn View, cx: &Cx| match has_filters && !frame.is_desk() {
                true => view::filter_verbs(cx),
                false => view.verbs(cx),
            };
            let has_verbs = !verbs(view, &cx).is_empty();
            let size = |tab: OpenTab| tab.map_or(DrawerSize::Tabs, |_| DrawerSize::Open);
            let drawer = if has_filters {
                if frame.is_desk() {
                    DrawerSize::Left
                } else {
                    size(self.open.filters)
                }
            } else if view.drawer(&cx).is_some() {
                size(*open)
            } else {
                DrawerSize::None
            };
            let scrolls = view.scrolls();
            let keyboard = frame::keyboard(ui.ctx());
            let has_sheet = cx.nav.over.is_some_and(|over| over != Over::Filter);
            // Behind a sheet with a text field, nothing moves.
            let page = area.with_max_y(area.max.y + if has_sheet { keyboard } else { 0.0 });
            let drawer = match drawer {
                DrawerSize::Open if keyboard > 0.0 && !has_sheet && !frame.is_desk() => {
                    DrawerSize::Field
                }
                other => other,
            };
            let parts = frame::parts(frame, page, scrolls, has_verbs, drawer);
            if scrolls {
                cx.room = parts.line.height();
                cx.foot = parts.strip.intersect(parts.body).height().max(0.0);
                cx.above = match drawer {
                    DrawerSize::None => view.above(&cx, area),
                    // Whoever filters looks at the tiles.
                    _ => 0.0,
                };
            } else {
                cx.scrolled = 0.0;
            }
            let before = cx.scrolled;
            let all = view.all(&cx);
            frame::within(ui, parts.body, "view", |ui| view.body(ui, &mut cx));
            let missing = view.missing(&cx);
            Self::note_missing(ui, &mut cx, missing);
            self.flights.draw(ui, &mut cx, parts.body);
            let place = (cx.nav.place, steps.len());
            let is_other = std::mem::replace(&mut self.away_at, place) != place;
            let is_fixed =
                frame.is_desk() || !scrolls || cx.is_selecting || drawer != DrawerSize::None;
            if is_other || is_fixed {
                self.away = Away::default();
            } else {
                let (by, past) = (cx.scrolled - before, cx.scrolled - cx.above);
                self.away.follow(ui, by, past);
            }
            let title = view.title(&cx);
            frame::line(ui, &mut cx, &parts, &title, &self.away);
            if drawer != DrawerSize::Field {
                if has_verbs {
                    let verbs = verbs(view, &cx);
                    frame::strip(ui, &mut cx, parts.strip, verbs, &self.away);
                }
                // The strip goes down behind the places.
                frame::band(ui, &mut cx, parts.band, view.progress());
            }
            if has_filters {
                let (filters, open) = (&mut views.filters, &mut self.open.filters);
                frame::drawer(ui, &mut cx, &parts, filters, open);
            } else if let Some(drawer) = view.drawer(&cx).filter(|_| drawer != DrawerSize::None) {
                let drawer: &mut dyn Drawer = drawer;
                frame::drawer(ui, &mut cx, &parts, drawer, open);
            }
            if let Some(message) = &self.message {
                let place = match place.0 {
                    // It covers no part of the picture.
                    Place::Collages => parts.line.with_max_y(parts.line.center().y + 35.0),
                    _ => parts.body.with_max_y(parts.body.bottom() - cx.foot),
                };
                if frame::message(ui, &mut cx, place, message) {
                    self.message = None;
                    // Photos that were left are deleted in the next frame.
                    ui.ctx().request_repaint();
                }
            }
            if matches!(cx.nav.over, Some(Over::Collage | Over::Credits)) {
                let save = &mut sheets.collage;
                let piece = &views.collages;
                save.moves = piece.moves();
                save.kind = piece.output();
                save.offer = piece.saves_collage().then(|| piece.offer(cx.collection));
                save.is_page = cx.nav.over == Some(Over::Credits);
                save.film = piece.film_to_save();
                save.credits.leaf = piece.leaf();
            }
            sheets.show(ui, &mut cx, area, &all);
        }
        if self.is_closing {
            egui::Modal::new(egui::Id::unique("closing")).show(ui.ctx(), |ui| {
                ui.set_width(380.0);
                ui.label(egui::RichText::new("Beaker is still saving").font(serif(TITLE)));
                ui.label("It closes as soon as that is done.");
            });
        }
        self.is_moving = cx.scrolled != self.scrolled;
        self.scrolled = cx.scrolled;
        let Cx {
            actions,
            cuts,
            surveys,
            ..
        } = cx;
        (self.views, self.sheets) = (views, sheets);
        (actions, Wants { cuts, surveys })
    }
}

fn drop_here(ctx: &egui::Context) {
    let layer = egui::LayerId::new(egui::Order::Foreground, egui::Id::unique("drop"));
    let (painter, screen) = (ctx.layer_painter(layer), ctx.content_rect());
    painter.rect_filled(screen, 0.0, ground().gamma_multiply(0.94));
    let middle = egui::Align2::CENTER_CENTER;
    painter.text(
        screen.center(),
        middle,
        "Drop to open",
        serif(TITLE),
        crate::style::ink(),
    );
}

/// egui measures how long a finger was down from frame to frame. If a frame takes longer than a tap may, no tap would count.
/// So a finger that had neither moved nor been held in the last frame, and is lifted now, has tapped.
fn keep_tap(ctx: &egui::Context, input: &egui::RawInput) {
    use egui::Event::PointerButton;
    let is_up = |event: &egui::Event| matches!(event, PointerButton { pressed: false, .. });
    let could_tap = ctx.input(|input| {
        let pointer = &input.pointer;
        pointer.any_down() && pointer.could_any_button_be_click()
    });
    let usual = egui::InputOptions::default().max_click_duration;
    let longest = match could_tap && input.events.iter().any(is_up) {
        true => f64::INFINITY,
        false => usual,
    };
    ctx.options_mut(|options| options.input_options.max_click_duration = longest);
}

/// Lifts a finger that the system has taken away, for example because it opened the list of apps. eframe leaves it down,
/// and then whatever it held would jump to the next touch. The small step to the side keeps this from being a click.
#[cfg(any(target_arch = "wasm32", test))]
fn lift_cancelled(events: &mut Vec<egui::Event>) {
    use egui::{Event, PointerButton, TouchPhase};
    let all = std::mem::take(events).into_iter();
    *events = Vec::from_iter(all.flat_map(|event| {
        let lift = match event {
            Event::Touch {
                phase: TouchPhase::Cancel,
                pos,
                ..
            } => Some([
                Event::PointerMoved(pos + egui::vec2(8.0, 0.0)),
                Event::PointerButton {
                    pos: pos + egui::vec2(8.0, 0.0),
                    button: PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
                Event::PointerGone,
            ]),
            _ => None,
        };
        std::iter::once(event).chain(lift.into_iter().flatten())
    }));
}

impl eframe::App for App {
    /// The ground of every view. Painting it would take a graphics chip as long as everything else together.
    fn clear_color(&self, _: &egui::Visuals) -> [f32; 4] {
        ground().to_normalized_gamma_f32()
    }

    fn ui(&mut self, ui: &mut Ui, _: &mut eframe::Frame) {
        #[cfg(target_arch = "wasm32")]
        crate::web::typing(0.0, 0.0, 0.0, 0.0);
        self.show(ui);
    }

    #[cfg(target_arch = "wasm32")]
    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }

    fn raw_input_hook(&mut self, ctx: &egui::Context, input: &mut egui::RawInput) {
        #[cfg(target_arch = "wasm32")]
        {
            // The parts of the screen that a phone covers, such as the line at the bottom.
            input.safe_area_insets = Some(crate::web::covered());
            crate::web::follow_trackpad(&mut input.events);
            lift_cancelled(&mut input.events);
        }
        keep_tap(ctx, input);
    }

    /// The usual way out takes ONNX Runtime apart while a thread may still load a model with it, which crashes.
    #[cfg(not(target_arch = "wasm32"))]
    fn on_exit(&mut self, _: Option<&eframe::glow::Context>) {
        self.tree.close();
        let _ = self.diary.write();
        // SAFETY: it ends the process, and nothing runs after it.
        unsafe { libc::_exit(0) }
    }
}

/// What a message says after an edit was taken back, or made again.
fn changed(photos: &[usize], how: &str) -> String {
    match photos.len() {
        0 => format!("Change {how}"),
        photos => format!("Change to {} {how}", beaker::count(photos, "photo")),
    }
}

/// egui receives no files on Wayland.
pub fn can_drop() -> bool {
    std::env::var_os("WAYLAND_DISPLAY").is_none()
}

#[cfg(test)]
mod tests;
