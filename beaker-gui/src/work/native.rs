//! The work on threads.

use std::collections::{HashMap, HashSet, VecDeque};
use std::io::Read as _;
use std::panic::resume_unwind;
use std::path::{Path, PathBuf};
use std::slice;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Error, Result};
use beaker::animation::scene::Stage;
use beaker::collage::cut_out;
use beaker::collage::joints::Joints;
use beaker::cutout::Cutter;
use beaker::detector::{self, Detector};
use beaker::geometry::PixelRect;
use beaker::joints::Finder;
use beaker::models::{self, Choice, Role};
use beaker::outputs::Outputs;
use beaker::photo::{self, Found, Photo, Place, Source};
use beaker::pipeline::{self, workers};
use beaker::quality::Scorer;
use beaker::record::Record;
use beaker::session::{self, Model};
use beaker::sidecar;
use beaker::species::Namer;
use beaker::surfaces;
use beaker::watch::{Event, Watch};
use egui::{ColorImage, Rect, TextureHandle, TextureOptions};

use super::cuts::{problem, Cuts, Step, Survey, Told, Wants};
use super::hands::{once, Next, Wake, Work};
use super::{
    check_part, copy, copy_name, crop, cutout_name, files, joints_file, joints_name, made_by,
    on_screen, read_joints, read_stage, stage_name, tile_from_copy, tile_of, Excerpt, Known, News,
    Options, Post, Program, Want, LEVELS, NO_OUTLINE,
};
use crate::collage::cutouts::{Cut, Cutout, MOST};
use crate::collage::Detail;
use crate::collection::{merit, portrait};
use crate::kept::{id, Diary, Entry, Kept, Line, MOST_BYTES};
use crate::view::Pick;

mod save;

pub use save::save;

/// Pictures for tiles that are made at the same time, beside the photos that are being analyzed.
const TILE_MAKERS: usize = 4;

/// Models for cutouts stay open for so long after the last bird, because other birds are often wanted soon.
const REST: Duration = Duration::from_secs(10);

/// The longest side of the picture of a whole photo that goes to the graphics card.
const SCREEN: u32 = 4096;

pub type Stop = Arc<AtomicBool>;

/// Work goes on until it is done or this is dropped. Work that is at rest has to be woken to notice that.
pub struct Handle(pub Stop, Wake);

impl Drop for Handle {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
        self.wake();
    }
}

impl Handle {
    /// Somebody begins this work, which gets to know when it has to stop.
    pub fn of(post: &Post, name: &'static str, work: impl FnOnce(Stop) -> Box<dyn Work>) -> Self {
        let stop = Stop::default();
        let work = work(stop.clone());
        Self(stop, post.hands.take(name, work))
    }

    /// For work that a test does.
    #[cfg(test)]
    pub fn of_nobody(stop: Stop) -> Self {
        Self(stop, Arc::new(|| {}))
    }

    pub fn wake(&self) {
        (self.1)();
    }
}

/// The pictures that are wanted now, most urgent last. The window replaces the list in every frame, so what has been
/// scrolled out of view is forgotten.
#[derive(Default)]
pub struct Queue {
    list: Mutex<List>,
    makers: OnceLock<Vec<Wake>>,
}

#[derive(Default)]
struct List {
    wants: Vec<(Want, PathBuf)>,
    /// Those that are being made.
    in_hand: HashSet<Want>,
    is_closed: bool,
}

impl Queue {
    fn list(&self) -> std::sync::MutexGuard<'_, List> {
        self.list.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The photos on the screen are only of interest in a browser.
    pub fn replace(&self, wants: Vec<(Want, PathBuf)>, _: &[usize]) {
        self.list().wants = wants;
        self.wake();
    }

    pub fn close(&self) {
        self.list().is_closed = true;
        self.wake();
    }

    fn wake(&self) {
        for wake in self.makers.get().into_iter().flatten() {
            wake();
        }
    }

    fn done(&self, want: Want) {
        self.list().in_hand.remove(&want);
    }
}

/// A photo with all its pixels.
pub struct Full {
    /// Width and height.
    pub size: [u32; 2],
    /// The whole photo, small enough for the graphics card.
    pub screen: TextureHandle,
    photo: Photo,
    /// The pixels that were in view last, and which they are.
    close: Mutex<Option<([usize; 4], TextureHandle)>>,
}

impl Full {
    /// Textures for a part of the photo at 100%, and their places in it. Only this part goes to the graphics card, which
    /// could not hold many photos, nor a very large one.
    pub fn close(&self, ctx: &egui::Context, part: Rect) -> Vec<(TextureHandle, Rect)> {
        let numbers = [part.min.x, part.min.y, part.width(), part.height()];
        let place = numbers.map(|n| n.round() as usize);
        let mut close = self.close.lock().unwrap_or_else(PoisonError::into_inner);
        let texture = match close.take() {
            Some((known, texture)) if known == place => texture,
            _ => {
                let image = crop(&self.photo, place);
                ctx.load_texture("pixels", image, TextureOptions::NEAREST)
            }
        };
        *close = Some((place, texture.clone()));
        vec![(texture, part)]
    }
}

/// Begins work that is done in one step.
fn start(post: &Post, name: &'static str, work: impl FnOnce(&Stop) + Send + 'static) -> Handle {
    Handle::of(post, name, |stop| once(move || work(&stop)))
}

/// Models are downloaded without asking, because the first screen says so.
pub const ASKS: bool = false;
pub const HAS_EXAMPLES: bool = false;
/// Opening photos replaces those that are open.
pub const ADDS: bool = false;

pub fn can_pick_folders() -> bool {
    true
}

/// How many bytes of this file have to be downloaded.
pub fn missing(role: Role, _: &Options) -> Option<u64> {
    models::missing(role, &Choice::from_env(role))
}

pub fn is_costly() -> bool {
    false
}

pub fn is_fast() -> bool {
    false
}

/// Only a browser downloads models before they are needed, because the first photos wait for that there.
pub fn fetch(_: Options, _: Vec<Role>) {}
pub fn look_ahead() {}
pub fn program() -> Option<Program> {
    None
}
pub fn stop_fetching() {}

/// Describes the model that would be used, for `Line`.
pub fn model_name(role: Role) -> String {
    let choice = Choice::from_env(role);
    match (choice.path, choice.url) {
        (Some(path), _) => id(&path),
        (None, Some(url)) => format!("{url} {:?}", choice.md5),
        (None, None) => models::default_model(role).md5.into(),
    }
}

/// Finds the photos in `paths`, tells what is known about them from before, and analyzes the others.
pub fn open(
    paths: Vec<PathBuf>,
    options: Options,
    _: bool,
    kept: Arc<Kept>,
    diary: Arc<Diary>,
    post: Post,
) -> Handle {
    working(post, move |post, watch| {
        let found = Arc::new(find(&paths, watch)?);
        post.send(News::Found(found.clone()));
        let lines = lines(&found, &options, &kept);
        let outputs = Outputs::new(&found.photos, None);
        let is_done = |i: &usize| lines[*i].is_complete(&options);
        let (done, open): (Vec<usize>, Vec<usize>) = (0..lines.len()).partition(is_done);
        // Birds keep their names until they have others.
        let is_outdated = |i: &usize| {
            let line = &lines[*i];
            line.record.birds.is_some() && line.needs_names(&options)
        };
        let outdated = HashSet::from_iter(open.iter().copied().filter(is_outdated));
        let stars = found
            .photos
            .iter()
            .map(|photo| sidecar::decided_stars(photo, &outputs));
        post.send(News::Known(Known {
            records: done
                .iter()
                .chain(&outdated)
                .map(|&i| (i, lines[i].record.clone()))
                .collect(),
            stars: stars
                .enumerate()
                .filter(|(_, stars)| stars.is_some())
                .collect(),
            outdated,
            diary: diary.entries(),
        }));
        let is_new = |photo: &&usize| lines[**photo].record.width.is_none();
        let new = Vec::from_iter(open.iter().filter(is_new).copied());
        let jobs = open
            .into_iter()
            .map(|index| Job::new(index, &found, lines[index].clone()));
        std::thread::scope(|scope| {
            scope.spawn(|| glance_at(&new, &found, post, watch));
            analyze_all(Vec::from_iter(jobs), &options, &kept, post, watch)
        })
    })
}

/// Finds out when the photos were taken and what shape they have, so that each has its place from the beginning.
fn glance_at(new: &[usize], found: &Found, post: &Post, watch: &Watch) {
    let one = |photo: usize| {
        let file = std::fs::File::open(&found.photos[photo].path).ok()?;
        let mut start = Vec::new();
        file.take(photo::GLANCE).read_to_end(&mut start).ok()?;
        Some((photo, photo::glance(&start)))
    };
    for some in new.chunks(256) {
        if watch.is_stopped() {
            return;
        }
        let some = some.iter().filter_map(|&photo| one(photo));
        post.send(News::Glanced(some.collect()));
    }
}

/// The photos in `paths` and in all folders below them. Of a shot that is there as a JPEG and as a RAW file, the RAW
/// file is left out.
fn find(paths: &[PathBuf], watch: &Watch) -> Result<Found> {
    let mut found = photo::find(paths, true, None, None, watch)?;
    found.keep_shots(None);
    Ok(found)
}

/// Analyzes some of the photos, after a stop or a failure or because the options changed.
pub fn analyze(
    found: Arc<Found>,
    photos: Vec<usize>,
    options: Options,
    kept: Arc<Kept>,
    post: Post,
) -> Handle {
    working(post, move |post, watch| {
        let mut lines = lines(&found, &options, &kept);
        let jobs = photos
            .into_iter()
            .map(|index| Job::new(index, &found, std::mem::take(&mut lines[index])));
        analyze_all(Vec::from_iter(jobs), &options, &kept, post, watch)
    })
}

/// Tells what `work` is doing and how it ends.
fn working(post: Post, work: impl FnOnce(&Post, &Watch) -> Result<()> + Send + 'static) -> Handle {
    start(&post.clone(), "analysis", move |stop| {
        let watch = Watch {
            tell: &|event| {
                // The window hears about photos by other news.
                if !matches!(event, Event::Photo { .. }) {
                    post.send(News::Doing(event));
                }
            },
            stop,
        };
        let result = work(&post, &watch).map_err(|error| format!("{error:#}"));
        post.send(News::Ended(result));
    })
}

/// What is known about each photo: from the records that were opened, or else from the cache.
fn lines(found: &Found, options: &Options, kept: &Kept) -> Vec<Line> {
    let mut cache = kept.records(&found.photos);
    let made_by = made_by(options);
    let line = |photo: &Source| {
        let id = id(&photo.path);
        let Some(record) = found.known.get(&photo.path) else {
            return Line::from_cache(id, photo, &made_by, &mut cache);
        };
        // What somebody opened counts, however it was made.
        let is_named = record.birds().iter().any(|bird| bird.species.is_some());
        let [found_by, named_by, scored_by] = made_by.clone();
        Line {
            id,
            found_by,
            named_by: if is_named { named_by } else { String::new() },
            scored_by,
            record: record.clone(),
        }
    };
    found.photos.iter().map(line).collect()
}

/// A photo to analyze.
struct Job {
    index: usize,
    source: Source,
    line: Line,
}

impl Job {
    fn new(index: usize, found: &Found, line: Line) -> Self {
        Self {
            index,
            source: found.photos[index].clone(),
            line,
        }
    }
}

impl pipeline::Item for Job {
    fn memory(&self) -> Result<f64> {
        self.source.memory()
    }
}

/// A model that is opened, and downloaded, by the first thread that needs it, while others read photos.
struct Lazy<T>(OnceLock<Result<T, String>>);

impl<T> Lazy<T> {
    fn get(&self, open: impl FnOnce() -> Result<T>) -> Result<&T> {
        let model = self
            .0
            .get_or_init(|| open().map_err(|error| format!("{error:#}")));
        model.as_ref().map_err(|error| anyhow!("{error}"))
    }
}

fn analyze_all(
    jobs: Vec<Job>,
    options: &Options,
    kept: &Kept,
    post: &Post,
    watch: &Watch,
) -> Result<()> {
    let session = session::Options {
        device: options.device,
        threads: options.threads,
    };
    let is_first = missing(Role::Detect, options).is_some();
    let open = |role: Role| {
        let file = models::locate(role, &Choice::from_env(role), watch)?;
        Model::open(&file, session, watch)
    };
    let (detector, namer, scorer) = (
        Lazy(OnceLock::new()),
        Lazy(OnceLock::new()),
        Lazy(OnceLock::new()),
    );
    let open_detector = || {
        let detector = open(Role::Detect).and_then(Detector::new);
        // Without a detector there is no reason to read the other photos.
        detector.inspect_err(|_| watch.stop.store(true, Ordering::Relaxed))
    };
    let open_namer = || {
        let namer = open(Role::Identify).and_then(|model| Namer::new(model, &options.sure));
        namer.inspect_err(|error| {
            if !watch.is_stopped() {
                post.send(News::Nameless(format!("{error:#}")));
            }
        })
    };
    let open_scorer = || open(Role::Quality).and_then(Scorer::new);
    let [_, named_by, _] = made_by(options);
    let named_by = &named_by;
    // The merit of the best bird so far of each species. When a better one comes, its portrait is kept, because that is
    // what the list of species shows, and the photo is in memory now.
    let best = Mutex::new(HashMap::new());

    let analyze = |job: &Job, photo: &Photo, record: &mut Record| -> Result<Line> {
        watch.check()?;
        let mut line = job.line.clone();
        if record.birds.is_none() {
            let search = detector::Options {
                confidence: options.confidence,
                tiles: options.small_birds,
                close_ups: options.close_ups,
            };
            record.set_detections(detector.get(open_detector)?.find(photo, search)?);
        }
        if line.needs_names(options) && record.may_have_birds() {
            watch.check()?;
            if let Ok(namer) = namer.get(open_namer) {
                let near = options
                    .near
                    .and_then(|[latitude, longitude]| Place::new(latitude, longitude));
                let birds = record.birds.as_deref_mut().unwrap_or_default();
                let place = namer.name(photo, record.taken, birds, near, options.anywhere)?;
                record.location_source = Some(place);
                line.named_by = named_by.clone();
            } else {
                // If there is no model because of a stop, the old names are not the new ones.
                watch.check()?;
            }
        }
        if options.quality && record.quality.is_none() {
            watch.check()?;
            record.quality = Some(scorer.get(open_scorer)?.score(&photo.pixels)?);
        }
        for bird in record.birds() {
            let name = bird
                .species
                .as_ref()
                .and_then(|answer| answer.name.as_ref());
            let Some(name) = name else {
                continue;
            };
            let merit = merit(None, bird);
            let mut best = best.lock().unwrap_or_else(PoisonError::into_inner);
            if best.get(&name.scientific).is_none_or(|old| merit > *old) {
                best.insert(name.scientific.clone(), merit);
                drop(best);
                let part = portrait(photo.pixels.dimensions().into(), bird);
                keep_copy(&line.id, Some(part), LEVELS[0], kept, photo);
            }
        }
        line.record = record.clone();
        kept.keep_record(&job.source.path, &line);
        Ok(line)
    };

    thread::scope(|scope| {
        if jobs.iter().any(|job| job.line.needs_names(options)) {
            // Both downloads begin at once.
            scope.spawn(|| namer.get(open_namer).is_ok());
        }
        pipeline::run(
            jobs.into_iter(),
            workers(options.threads),
            watch,
            |job| {
                let photo = photo::read(&job.source.path)?;
                let mut record = job.line.record.clone();
                record.check(&photo)?;
                record.note(&photo);
                keep_copy(&job.line.id, None, LEVELS[0], kept, &photo);
                let seen = Record {
                    birds: None,
                    ..record.clone()
                };
                post.send(News::Read(job.index, seen));
                Ok((photo, record))
            },
            |job, (photo, mut record)| analyze(job, &photo, &mut record).map(|line| line.record),
            |_, job, result| {
                // After a stop, a failure need not be the photo's fault.
                if result.is_ok() || !watch.is_stopped() {
                    // Its name stands above the reason.
                    let own = format!("cannot read {}: ", job.source.path.display());
                    let result = result.map_err(|error| format!("{error:#}").replacen(&own, "", 1));
                    post.send(News::Analyzed(job.index, result));
                }
            },
        );
    });
    if let Some(Err(error)) = detector.0.into_inner() {
        bail!(error);
    }
    if is_first {
        // The other files of the detector. If this fails, they are downloaded when they are needed.
        let watch = Watch {
            tell: &|_| {},
            ..*watch
        };
        for file in files(Role::Detect).skip(1) {
            models::locate(file, &Choice::from_env(file), &watch).ok();
        }
    }
    Ok(())
}

/// Makes the pictures that are in the queue until it is closed.
pub fn make_tiles(queue: Arc<Queue>, kept: Arc<Kept>, post: Post) {
    let makers = (0..TILE_MAKERS).map(|_| {
        let (queue, kept, own) = (queue.clone(), kept.clone(), post.clone());
        let work = move || {
            let (want, path) = match next(&queue) {
                Ok(next) => next,
                Err(rest) => return rest,
            };
            let tile = make_tile(want, &path, &kept).map_err(|error| format!("{error:#}"));
            own.send(News::Tile(want, tile));
            queue.done(want);
            Next::Again
        };
        post.hands.take("tiles", Box::new(work))
    });
    let _ = queue.makers.set(makers.collect());
    // Once per start is enough, and other work goes first.
    let shrink = move || kept.shrink(MOST_BYTES);
    post.hands.take("cache", once(shrink));
}

/// The next picture to make, or what to do without one.
fn next(queue: &Queue) -> Result<(Want, PathBuf), Next> {
    let mut list = queue.list();
    if list.is_closed {
        return Err(Next::Done);
    }
    while let Some((want, path)) = list.wants.pop() {
        if list.in_hand.insert(want) {
            return Ok((want, path));
        }
    }
    Err(Next::Rest(None))
}

fn make_tile(want: Want, path: &Path, kept: &Kept) -> Result<ColorImage> {
    let id = id(path);
    let longest = want.width.max(want.height);
    let level = LEVELS.into_iter().find(|&level| level >= longest);
    let levels = LEVELS.into_iter().filter(|&level| level >= longest);
    let kept_copy = levels
        .filter_map(|level| kept.copy(&copy_name(&id, want.part, level)))
        .next();
    if let Some(tile) = kept_copy.and_then(|copy| tile_from_copy(want, &copy)) {
        return Ok(tile);
    }
    let photo = photo::read(path)?;
    check_part(&photo.pixels, want.part)?;
    if let Some(level) = level {
        keep_copy(&id, want.part, level, kept, &photo);
    }
    Ok(tile_of(&photo, want))
}

fn keep_copy(id: &str, part: Option<PixelRect>, level: u32, kept: &Kept, photo: &Photo) {
    let name = copy_name(id, part, level);
    if !kept.has_copy(&name) {
        if let Some(jpeg) = copy(photo, part, level) {
            kept.keep_copy(&name, jpeg);
        }
    }
}

/// Opens the system's dialog for files on another thread, because it blocks.
pub fn ask(post: Post, pick: Pick, start: Option<PathBuf>) -> Receiver<Vec<PathBuf>> {
    let (answer, dialog) = channel();
    thread::spawn(move || {
        let mut files = rfd::FileDialog::new();
        if let Some(start) = start {
            files = files.set_directory(start);
        }
        let advice = match pick {
            Pick::Target => "Install zenity to save files.",
            _ => "Install zenity, or drop your photos on this window.",
        };
        let chosen = shown(&post, advice, || match pick {
            Pick::Folder => files.pick_folders(),
            Pick::Files => files.pick_files(),
            Pick::Target => files.pick_folder().map(|folder| vec![folder]),
        });
        let _ = answer.send(chosen.unwrap_or_default());
        post.ctx.request_repaint();
    });
    dialog
}

/// What was chosen in a dialog. If it is over sooner than anybody could close it, Linux had no way to show it.
fn shown<T>(post: &Post, advice: &str, dialog: impl FnOnce() -> Option<T>) -> Option<T> {
    const TOO_SOON: Duration = Duration::from_millis(300);
    // The thread of the dialog waits for a person, and no test opens one.
    #[allow(clippy::disallowed_methods)]
    let start = Instant::now();
    let chosen = dialog();
    if cfg!(target_os = "linux") && chosen.is_none() && start.elapsed() < TOO_SOON {
        post.send(News::Trouble(format!(
            "Beaker cannot show a file dialog, because this computer has neither a desktop portal nor zenity. {advice}"
        )));
    }
    chosen
}

/// Uploads a picture of a whole photo, made smaller if the graphics card needs that.
fn picture(ctx: &egui::Context, photo: &Photo, longest_side: u32) -> TextureHandle {
    let most = ctx.input(|input| input.max_texture_side) as u32;
    let small = on_screen(photo, longest_side.min(most));
    ctx.load_texture("photo", small, TextureOptions::LINEAR)
}

/// Decodes one photo.
pub fn read(i: usize, path: PathBuf, post: Post) {
    let hands = post.hands.clone();
    let work = move || {
        let monitor = post.ctx.input(|input| {
            let points = input.viewport().monitor_size?;
            Some(points * input.pixels_per_point)
        });
        let full = photo::read(&path).map(|photo| {
            let (width, height) = photo.pixels.dimensions();
            let size = egui::vec2(width as f32, height as f32);
            // A picture much larger than its place on the screen loses pixels when it is drawn, which looks like
            // detail that is not there. So this one fits the monitor.
            let side = monitor.map_or(SCREEN, |monitor| {
                (size * (monitor / size).min_elem()).max_elem().round() as u32
            });
            let screen = picture(&post.ctx, &photo, side.min(SCREEN));
            Arc::new(Full {
                size: [width, height],
                screen,
                photo,
                close: Mutex::default(),
            })
        });
        post.send(News::Full(i, full.map_err(|error| format!("{error:#}"))));
    };
    hands.take("photo", once(work));
}

/// Reads parts of a photo.
pub fn excerpt(Excerpt { bird, path, parts }: Excerpt, post: Post) {
    let hands = post.hands.clone();
    let work = move || {
        let photo = photo::read(&path).map_err(|error| format!("{error:#}"));
        for (closeness, area, density) in parts {
            let detail = photo.as_ref().map(|photo| Detail::of(photo, area, density));
            let detail = detail.map_err(String::clone);
            post.send(News::Excerpt(bird, closeness, detail));
        }
    };
    hands.take("excerpt", once(work));
}

/// Works on what the page wanted last until this is dropped.
pub struct Cutting {
    work: Handle,
    lists: Sender<Wants>,
}

impl Cutting {
    pub fn start(options: Options, kept: Arc<Kept>, post: Post) -> Self {
        Self::of(&post.clone(), |stop, lists| {
            Box::new(Cutters {
                lists,
                options,
                kept,
                post,
                stop,
                cuts: Cuts::default(),
                told: VecDeque::new(),
                tools: Tools::default(),
            })
        })
    }

    /// Somebody begins this work, which hears the lists of what the page wants.
    pub fn of(post: &Post, work: impl FnOnce(Stop, Receiver<Wants>) -> Box<dyn Work>) -> Self {
        let (lists, wanted) = channel();
        let work = Handle::of(post, "cutouts", |stop| work(stop, wanted));
        Self { work, lists }
    }

    pub fn replace(&self, wants: Wants) {
        let _ = self.lists.send(wants);
        self.work.wake();
    }

    /// A test does the work.
    #[cfg(test)]
    pub fn by_hand() -> (Self, Receiver<Wants>) {
        let (lists, wanted) = channel();
        let work = Handle::of_nobody(Stop::default());
        (Self { work, lists }, wanted)
    }
}

struct Cutters {
    lists: Receiver<Wants>,
    options: Options,
    kept: Arc<Kept>,
    post: Post,
    stop: Stop,
    cuts: Cuts,
    /// What is done but not sent yet.
    told: VecDeque<News>,
    tools: Tools,
}

impl Work for Cutters {
    /// Surveys a photo, or does the next thing for one or several birds.
    fn step(&mut self) -> Next {
        let Self {
            options,
            kept,
            post,
            cuts,
            told: done,
            tools,
            ..
        } = self;
        let watch = Watch {
            tell: &|event| post.send(News::Cutting(event)),
            stop: &self.stop,
        };
        if watch.is_stopped() {
            return Next::Done;
        }
        // That is a step of its own, because the page can want something else before it hears this.
        if let Some(news) = done.pop_front() {
            post.send(news);
            return Next::Again;
        }
        for wants in self.lists.try_iter() {
            cuts.replace(wants);
        }
        if let Some(survey) = cuts.survey() {
            let found = tools.survey(&survey, options, kept, &watch);
            let told = cuts.surveyed(&survey, found, &watch);
            let told = told.into_iter().flatten();
            done.extend(told.map(|(survey, found)| News::Surveyed(survey, found)));
            return Next::Again;
        }
        let Some((step, cut)) = cuts.next() else {
            return Next::Rest(Some(REST));
        };
        let told = match step {
            Step::Look => Ok(look(cuts, kept)),
            Step::Cut => tools.cut(&cut, options, kept, &watch).map(|cutout| {
                let told = cuts.put(&cut, cutout);
                told.into_iter().collect()
            }),
            // No bird needs it.
            Step::Survey => return Next::Again,
            Step::Joints => tools.find_joints(&cut.path, cuts, options, kept, &watch),
        };
        // All birds that need this model next have the same problem.
        let told = told.or_else(|error| {
            let problem = problem(&error, &watch)?;
            Ok::<_, Error>(cuts.fail(&cuts.at(step), &problem))
        });
        let told = told.into_iter().flatten();
        done.extend(told.map(|(number, told)| News::Told(number, told)));
        Next::Again
    }

    /// Open models take a lot of memory.
    fn rested(&mut self) {
        self.tools = Tools::default();
    }
}

/// Tells what is there about the next birds without a model. Those without a cutout get a round piece of their photo.
fn look(cuts: &mut Cuts, kept: &Kept) -> Vec<(u32, Told)> {
    let look = |cut: &Cut, known: Option<Cutout>| {
        let stored = || Cutout::read(&kept.cutout(&cutout_name(cut))?);
        let round = || {
            let photo = photo::read(&cut.path)?;
            Cutout::round(&photo, &cut.bird).context("the bird is too small")
        };
        let cutout = || known.or_else(stored).map_or_else(round, Ok);
        let joints = cut.with_joints.then(|| known_joints(cut, kept));
        (joints, (!cut.has_cutout).then(cutout))
    };
    let mut birds = cuts.at(Step::Look);
    birds.truncate(TILE_MAKERS);
    let mut told = Vec::new();
    thread::scope(|scope| {
        let all = birds.iter().map(|cut| {
            let known = cuts.cutout(cut);
            (cut, scope.spawn(move || look(cut, known)))
        });
        for (cut, found) in Vec::from_iter(all) {
            let (joints, cutout) = found.join().unwrap_or_else(|panic| resume_unwind(panic));
            told.extend(joints.and_then(|joints| cuts.know(cut, joints)));
            told.extend(cutout.and_then(|cutout| cuts.put(cut, cutout)));
        }
    });
    told
}

/// The models that are open, and the photo that was read last, because the birds of a flock usually come one after the other.
#[derive(Default)]
struct Tools {
    cutter: Option<Cutter>,
    finder: Option<Finder>,
    surveyor: Option<surfaces::Finder>,
    photo: Option<(PathBuf, Photo)>,
}

impl Tools {
    /// Looks for the sky, the water and the ground in a photo. Fails if the model doesn't work. The result is an error if only this
    /// photo cannot be read.
    fn survey(
        &mut self,
        survey: &Survey,
        options: &Options,
        kept: &Kept,
        watch: &Watch,
    ) -> Result<Result<Stage>> {
        let name = stage_name(survey);
        let stored = kept.cutout(&name);
        if let Some(stage) = stored.and_then(|file| read_stage(survey, &file)) {
            return Ok(Ok(stage));
        }
        let surveyor = match &mut self.surveyor {
            Some(surveyor) => surveyor,
            none => {
                let [detector, head] = [Role::Detect, Role::Surfaces].map(Choice::from_env);
                let threads = options.threads;
                none.insert(surfaces::Finder::open(&detector, &head, threads, watch)?)
            }
        };
        let photo = match read_again(&mut self.photo, &survey.path) {
            Ok(photo) => photo,
            Err(error) => return Ok(Err(error)),
        };
        let stage = survey.stage(&surveyor.find(photo)?);
        kept.keep_cutout(&name, &serde_json::to_vec(&stage)?);
        Ok(Ok(stage))
    }

    /// Fails if the model doesn't work. The result is an error if only this bird has no cutout.
    fn cut(
        &mut self,
        cut: &Cut,
        options: &Options,
        kept: &Kept,
        watch: &Watch,
    ) -> Result<Result<Cutout>> {
        let cutter = match &mut self.cutter {
            Some(cutter) => cutter,
            none => {
                let session = session::Options {
                    device: options.device,
                    threads: options.threads,
                };
                let file = Choice::from_env(Role::Cutout);
                let file = models::locate(Role::Cutout, &file, watch)?;
                none.insert(Cutter::new(Model::open(&file, session, watch)?)?)
            }
        };
        let photo = match read_again(&mut self.photo, &cut.path) {
            Ok(photo) => photo,
            Err(error) => return Ok(Err(error)),
        };
        let birds = cut_out(photo, slice::from_ref(&cut.bird), cutter, Some(MOST))?;
        let bird = birds.into_iter().flatten().next();
        let cutout = bird.map(|bird| Cutout::new(&bird, false));
        if let Some(file) = cutout.as_ref().and_then(Cutout::file) {
            kept.keep_cutout(&cutout_name(cut), &file);
        }
        Ok(cutout.context(NO_OUTLINE))
    }

    /// Looks for the joints of birds in this photo. Fails if the model doesn't work.
    fn find_joints(
        &mut self,
        path: &Path,
        cuts: &mut Cuts,
        options: &Options,
        kept: &Kept,
        watch: &Watch,
    ) -> Result<Vec<(u32, Told)>> {
        let finder = match &mut self.finder {
            Some(finder) => finder,
            none => {
                let [detector, head] = [Role::Detect, Role::Joints].map(Choice::from_env);
                none.insert(Finder::open(&detector, &head, options.threads, watch)?)
            }
        };
        let birds = cuts.group(path);
        let photo = match read_again(&mut self.photo, path) {
            Ok(photo) => photo,
            Err(error) => return Ok(cuts.fail(&birds, &problem(&error, watch)?)),
        };
        let boxes = Vec::from_iter(birds.iter().map(|cut| cut.bird.body.bbox));
        let found = finder.find(photo, &boxes)?;
        for (cut, joints) in birds.iter().zip(&found) {
            if let Some(file) = joints_file(cut, *joints) {
                kept.keep_cutout(&joints_name(cut), &file);
            }
        }
        Ok(cuts.join(&birds, &found))
    }
}

/// Reads a photo, unless it is the last one that was read.
fn read_again<'a>(last: &'a mut Option<(PathBuf, Photo)>, path: &Path) -> Result<&'a Photo> {
    let known = last.take().filter(|(known, _)| known == path);
    let read = || Ok::<_, Error>((path.into(), photo::read(path)?));
    Ok(&last.insert(known.map_or_else(read, Ok)?).1)
}

/// The joints of a bird, if they are there without a model.
fn known_joints(cut: &Cut, kept: &Kept) -> Option<Option<Joints>> {
    let stored = || read_joints(cut, &kept.cutout(&joints_name(cut))?);
    cut.bird.joints.map(Some).or_else(stored)
}

/// Saves a finished file where the owner wants it.
pub fn give(name: String, _: &'static str, bytes: Vec<u8>, _: bool, post: Post) {
    #[cfg(target_os = "macos")]
    let dialog = rfd::FileDialog::new().set_file_name(&name).save_file();
    thread::spawn(move || {
        #[cfg(not(target_os = "macos"))]
        let dialog = shown(&post, "Install zenity to save files.", || {
            rfd::FileDialog::new().set_file_name(&name).save_file()
        });
        let Some(file) = dialog else {
            return;
        };
        let written = std::fs::write(&file, bytes).map(|()| photo::name_of(&file));
        let problem = |error| format!("Beaker cannot write {}: {error}", file.display());
        post.send(News::Given(written.map_err(problem)));
    });
}

/// Writes what the owner decided into the diary.
pub fn keep(diary: Arc<Diary>, entries: Vec<Entry>, post: Post) {
    diary.add(entries);
    let hands = post.hands.clone();
    let work = move || {
        if let Err(error) = diary.write() {
            post.send(News::Trouble(format!("cannot save your changes: {error}")));
        }
    };
    hands.take("diary", once(work));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collage::cutouts::NoCutout;
    use crate::examples;
    use image::RgbImage;
    use std::fs;

    /// Nobody waits for a model before the photos are there, with the names that their birds have had, and a stop ends the download.
    /// The environment belongs to all tests of a process, so this one has its own.
    #[test]
    fn photos_are_there_while_a_server_is_silent() {
        const OWN: &str = "BEAKER_TEST";
        if std::env::var_os(OWN).is_none() {
            let mut alone = std::process::Command::new(std::env::current_exe().unwrap());
            let test = "work::native::tests::photos_are_there_while_a_server_is_silent";
            alone.args(["--exact", test]).env(OWN, test);
            return assert!(alone.status().unwrap().success());
        }
        let folder = tempfile::tempdir().unwrap();
        let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/model.onnx", server.local_addr().unwrap());
        std::env::set_var("ONNX_MODEL_CACHE_DIR", folder.path().join("models"));
        std::env::set_var("BEAKER_DETECT_MODEL_URL", &url);
        std::env::set_var("BEAKER_IDENTIFY_MODEL_URL", url);
        let options = Options::default();
        let kept = Arc::new(Kept::new(Some(folder.path().join("cache"))));
        let day = folder.path().join("day");
        fs::create_dir(&day).unwrap();
        for k in 0..4 {
            let photo = day.join(format!("{k}.png"));
            RgbImage::new(60, 40).save(&photo).unwrap();
            // The names of the first two are from before somebody has said where the photos were taken.
            if k < 2 {
                let [found_by, _, scored_by] = made_by(&options);
                let line = Line {
                    id: id(&photo),
                    found_by,
                    named_by: "without a place".into(),
                    scored_by,
                    record: Record {
                        birds: Some(vec![examples::birds().remove(0).2]),
                        ..Record::default()
                    },
                };
                kept.keep_record(&photo, &line);
            }
        }
        let (post, told) = Post::new(&egui::Context::default());
        let begin = || {
            let (options, kept) = (options.clone(), kept.clone());
            let diary = Arc::new(Diary::new(None));
            open(vec![day.clone()], options, true, kept, diary, post.clone())
        };
        let work = begin();
        let (mut known, mut read, mut is_waiting) = (Vec::new(), HashSet::new(), false);
        while known.is_empty() || read.len() < 2 || !is_waiting {
            match told.recv().unwrap() {
                News::Known(all) => {
                    assert_eq!(all.outdated, [0, 1].into());
                    known = all.records;
                }
                News::Read(photo, _) => drop(read.insert(photo)),
                News::Doing(Event::Downloading { .. }) => is_waiting = true,
                News::Ended(_) => panic!("there is no model"),
                _ => {}
            }
        }
        assert!(known
            .iter()
            .all(|(_, known)| known.birds()[0].species.is_some()));
        assert_eq!(read, [2, 3].into());
        drop(work);
        let end = |told: &Receiver<News>| {
            told.iter().find_map(|news| match news {
                News::Ended(result) => Some(result),
                _ => None,
            })
        };
        assert!(end(&told).is_some());
        drop(server);
        let _work = begin();
        let problem = end(&told).unwrap().unwrap_err();
        assert!(
            problem.contains("cannot download the bird detector"),
            "{problem}"
        );
    }

    /// What comes with the website is what the model finds.
    #[test]
    fn the_ground_in_an_example_is_where_the_website_has_it() {
        let mut all = examples::list().iter();
        let k = all.position(|example| example.file.starts_with("killdeer"));
        let k = k.unwrap();
        let (size, birds) = (examples::glances()[k].1.size, &examples::all_birds()[k]);
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(examples::list()[k].path());
        let survey = Survey::new(k, path, size.unwrap(), birds);
        let (post, told) = Post::new(&egui::Context::default());
        let cutting = Cutting::start(Options::default(), Kept::new(None).into(), post);
        cutting.replace(Wants {
            surveys: vec![survey.clone()],
            ..Wants::default()
        });
        let found = told.iter().find_map(|news| match news {
            News::Surveyed(asked, found) => Some((asked, found.unwrap())),
            _ => None,
        });
        let (asked, stage) = found.unwrap();
        assert_eq!(asked, survey);
        let example = examples::stage(&survey).unwrap();
        // The website and the command that prepares the examples can use different WebP decoders.
        let mut known = example.tones.values();
        for found in stage.tones.values() {
            assert!(found.abs_diff(known.next().unwrap()) <= 1);
        }
        assert_eq!(known.next(), None);
        let known = example.ground.unwrap();
        for (found, known) in stage.ground.unwrap().into_iter().zip(known) {
            assert!((found - known).abs() < 0.02, "{found} instead of {known}");
        }
    }

    /// The thread goes on after that, because other birds are wanted later.
    #[test]
    fn a_bird_whose_photo_is_gone_has_an_answer_too() {
        let (post, told) = Post::new(&egui::Context::default());
        let cutting = Cutting::start(Options::default(), Kept::new(None).into(), post);
        for number in [0, 1 << 31, 1] {
            let cut = Cut {
                number,
                path: "/gone.jpg".into(),
                width: 1400,
                index: 0,
                bird: examples::birds().remove(0).2,
                habitat: None,
                has_round: false,
                has_cutout: false,
                with_joints: true,
                is_rest: false,
            };
            cutting.replace(Wants {
                cuts: vec![cut],
                ..Wants::default()
            });
            let of = match told.recv().unwrap() {
                News::Told(of, Told::Cutout(Err(NoCutout::Bird(_))) | Told::Traced(Err(_))) => of,
                _ => panic!("there is no photo"),
            };
            assert_eq!(of, number);
        }
    }

    #[test]
    fn a_folder_of_photos_that_beaker_cannot_read_is_not_empty() {
        let folder = tempfile::tempdir().unwrap();
        let problem = || {
            let found = find(&[folder.path().into()], &Watch::default()).unwrap();
            found.problems[0].1.to_string()
        };
        assert_eq!(problem(), "no photos in this directory");
        fs::write(folder.path().join("a.heic"), "").unwrap();
        assert_eq!(
            problem(),
            "no photos to process, because beaker skipped all the files it found"
        );
    }

    #[test]
    fn folders_are_searched_together_with_those_inside_them() {
        let root = tempfile::tempdir().unwrap();
        for photo in ["a/100/1.jpg", "b/2.jpg", "b/old/3.jpg", "c/no.txt"] {
            let photo = root.path().join(photo);
            fs::create_dir_all(photo.parent().unwrap()).unwrap();
            fs::write(photo, "").unwrap();
        }
        let folders = ["a", "b", "c"].map(|folder| root.path().join(folder));
        let found = find(&folders, &Watch::default()).unwrap();
        let names = Vec::from_iter(found.photos.iter().map(|photo| &photo.relative));
        assert_eq!(names, ["100/1.jpg", "2.jpg", "old/3.jpg"].map(Path::new));
        let (folder, problem) = &found.problems[0];
        assert!(folder.ends_with("c"));
        assert_eq!(problem.to_string(), "no photos in this directory");
    }

    #[test]
    fn a_picture_is_no_larger_than_the_graphics_card_takes() {
        let (ctx, photo) = (
            egui::Context::default(),
            Photo::from(RgbImage::new(5000, 10)),
        );
        for (most, side) in [(2048, 2048), (16384, SCREEN)] {
            let card = egui::RawInput {
                max_texture_side: Some(most),
                ..Default::default()
            };
            ctx.run_ui(card, |_| {}).textures_delta.clear();
            let picture = picture(&ctx, &photo, SCREEN);
            assert_eq!(picture.resolution()[0], side as usize);
        }
    }

    #[test]
    fn a_whole_photo_is_read_no_larger_than_the_monitor_shows_it() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("upright.png");
        RgbImage::new(400, 600).save(&path).unwrap();
        let (post, heard) = Post::new(&egui::Context::default());
        let mut input = egui::RawInput::default();
        let viewport = input.viewports.get_mut(&input.viewport_id).unwrap();
        viewport.monitor_size = Some(egui::vec2(300.0, 200.0));
        post.ctx.run_ui(input, |_| {}).textures_delta.clear();
        read(0, path, post);
        let Ok(News::Full(_, Ok(full))) = heard.recv() else {
            panic!("it cannot be read");
        };
        assert_eq!(full.screen.resolution(), [133, 200]);
    }

    #[test]
    fn a_crop_has_the_pixels_of_its_place() {
        let pixels = RgbImage::from_fn(5, 4, |x, y| image::Rgb([x as u8, y as u8, 7]));
        let image = crop(&Photo::from(pixels), [1, 2, 3, 2]);
        assert_eq!(image.resolution(), [3, 2]);
        assert_eq!(image.pixels()[0], egui::Color32::from_rgb(1, 2, 7));
        assert_eq!(image.pixels()[5], egui::Color32::from_rgb(3, 3, 7));
    }

    /// Otherwise a bird changes its color when its cutout takes the place of its round piece in a collage.
    #[test]
    fn a_photo_of_a_phone_has_its_colors_on_the_screen() {
        let orange = RgbImage::from_pixel(64, 64, image::Rgb([204, 102, 51]));
        let phone = moxcms::ColorProfile::new_display_p3().encode().unwrap();
        let photo = Photo {
            icc_profile: Some(phone),
            ..Photo::from(orange)
        };
        let want = Want {
            photo: 0,
            part: None,
            width: 32,
            height: 32,
        };
        let copy = copy(&photo, None, LEVELS[0]).unwrap();
        let mut bird = beaker::detector::Bird::default();
        bird.body.bbox = beaker::geometry::BBox::new(8.0, 8.0, 56.0, 56.0);
        let round = Cutout::round(&photo, &bird).unwrap();
        let middle = round
            .pixels
            .get_pixel(round.pixels.width() / 2, round.pixels.height() / 2);
        let [r, g, b, _] = middle.0;
        let all = [
            on_screen(&photo, 32).pixels()[9],
            crop(&photo, [8, 8, 16, 16]).pixels()[9],
            tile_of(&photo, want).pixels()[9],
            tile_from_copy(want, &copy).unwrap().pixels()[9],
            egui::Color32::from_rgb(r, g, b),
        ];
        for found in all {
            // JPEG moves colors a little.
            let is_near = |(a, b): (u8, u8)| a.abs_diff(b) <= 2;
            let [r, g, b, _] = found.to_array();
            assert!(
                [r, g, b].into_iter().zip([219, 94, 31]).all(is_near),
                "{all:?}"
            );
        }
    }
}
