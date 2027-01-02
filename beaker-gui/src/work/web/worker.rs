//! The web worker's side: it decodes and measures photos, makes all pictures, and runs the models. The models have workers
//! of their own (see `session_web.rs`), so pictures are made while a model runs.
//!
//! Decoded photos take most of the memory, and WebAssembly never gives memory back. So there is one decoder, and it waits
//! until the photos in use leave enough room. `web/worker.js` asks for a new worker when this one is idle and large.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet, VecDeque};
use std::future::poll_fn;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::task::{Poll, Waker};

use anyhow::{anyhow, Context, Result};
use beaker::animation::scene::Stage;
use beaker::collage::cut_out_async;
use beaker::collage::joints::Joints;
use beaker::cutout::Cutter;
use beaker::detector::{self, Bird, Detector};
use beaker::geometry::PixelRect;
use beaker::joints::Finder;
use beaker::models::Role;
use beaker::photo::{self, glance, Photo, Place, Source, GLANCE};
use beaker::quality::{self, Scorer};
use beaker::record::Record;
use beaker::session::{self, Model};
use beaker::species::{Namer, Portraits, FRAME};
use beaker::surfaces;
use beaker::watch::Watch;
use egui::ColorImage;
use futures_lite::future;
use image::{ImageReader, RgbImage};
use js_sys::Uint8Array;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::spawn_local;

use super::super::cuts::{problem, Cuts, Step, Survey, Told};
use super::super::{
    check_part, copy, copy_name, crop, cutout_name, joints_file, joints_name, made_by, on_screen,
    read_joints, read_stage, stage_name, tile, tile_from_copy, tile_of, Excerpt, Options, Want,
    LEVELS, NO_OUTLINE,
};
use super::{log, session_options, Answer, Order, BLOCK};
use crate::collage::cutouts::{Cut, Cutout, MOST};
use crate::collage::Detail;
use crate::collection::portrait;
use crate::examples::{self, Example};
use crate::kept::{id, Entry, Line};
use crate::status::SMALL_FILE;

mod save;

/// What `web/worker.js` does.
#[wasm_bindgen(js_namespace = beaker)]
extern "C" {
    /// Sends an answer to the page.
    fn tell(text: &str, pixels: Option<Uint8Array>);
    /// Lets the worker hear new orders.
    async fn breathe();
    /// Adds photos to those that are kept in this browser. Their files are copied while other work goes on.
    #[wasm_bindgen(js_name = addPhotos)]
    async fn add_photos(paths: Vec<String>, ids: Vec<String>);
    /// The file of a photo, or only its first bytes.
    #[wasm_bindgen(catch, js_name = readPhoto)]
    async fn read_photo(path: &str, id: &str, most: Option<f64>) -> Result<JsValue, JsValue>;
    /// Begins to download these example photos.
    #[wasm_bindgen(js_name = lookAhead)]
    fn look_ahead(paths: Vec<String>);
    /// Which photo to blame if the program stops, and which one if the browser closes the page.
    fn holds(path: Option<String>, large: Option<String>);
    /// A file about the photos, or nothing.
    async fn load(name: &str) -> JsValue;
    /// Returns whether it was stored.
    #[wasm_bindgen(js_name = save)]
    async fn store(name: &str, bytes: &[u8]) -> JsValue;
    async fn append(name: &str, text: &str);
    /// Whether what is found out about a photo is stored. The examples come with the site.
    #[wasm_bindgen(js_name = isOwn)]
    fn is_own(path: &str) -> bool;
    /// Whether this browser stores files. In a private window, some do not.
    #[wasm_bindgen(js_name = canStore)]
    fn can_store() -> bool;
    /// The pixels of the screen for each point.
    fn density() -> f64;
    /// Nothing is left to do.
    fn rest();
}

const RECORDS: &str = "records.jsonl";
/// Photos to decode at a time, in pixels, unless a single one is larger. Those that were used last stay.
const MOST_PIXELS: u64 = 120_000_000;
const MOST_PIXELS_WITH_LITTLE_MEMORY: u64 = 30_000_000;
const LARGE: u64 = 20_000_000;
/// Small copies that cannot be stored are kept in memory, up to this many bytes.
const MOST_COPIES: usize = 60_000_000;
/// How many small pictures of birds (0.24 MB each) and of photos (0.15 MB) wait for the models that name and score them.
const MOST_PORTRAITS: usize = 120;
const MOST_MINIATURES: usize = 200;
/// How many photos are finished first, if none is on the screen. On a phone, each change of the model takes a second, so
/// more follow in larger and larger batches.
const FIRST: usize = 8;
const MOST_IN_BATCH: usize = 64;
/// How many example photos to download while beaker still works on another.
const AHEAD: usize = 3;
/// Of how many birds in a photo the pictures for the lists are made while the photo is in memory.
const PORTRAITS: usize = 4;

#[derive(Default)]
struct State {
    collection: u32,
    run: Option<Rc<Run>>,
    /// Stops the saving.
    saving: Option<Rc<AtomicBool>>,
    /// Most urgent last.
    tiles: Vec<(Want, PathBuf)>,
    /// Pictures of whole photos and blocks of them.
    large: VecDeque<Order>,
    seen: Vec<usize>,

    photos: Vec<(PathBuf, Rc<Photo>)>,
    is_decoding: bool,
    copies: HashMap<String, Vec<u8>>,
    /// The models that are downloaded one after the other, the present one first, and what stops this.
    downloading: VecDeque<Role>,
    fetching: Option<Rc<AtomicBool>>,
    /// Examples that are more urgent than the models.
    ahead: Vec<String>,
    waiting: Vec<Waker>,
    cutting: Option<Rc<Cutting>>,
}

thread_local! {
    static STATE: RefCell<State> = RefCell::default();
}

fn with<T>(act: impl FnOnce(&mut State) -> T) -> T {
    STATE.with_borrow_mut(act)
}

/// Lets those who wait in `until` look again.
fn ring() {
    let waiting = with(|state| std::mem::take(&mut state.waiting));
    waiting.into_iter().for_each(Waker::wake);
}

/// Waits until `ready` returns something.
async fn until<T>(mut ready: impl FnMut(&mut State) -> Option<T>) -> T {
    poll_fn(|context| {
        with(|state| match ready(state) {
            Some(found) => Poll::Ready(found),
            None => {
                state.waiting.push(context.waker().clone());
                Poll::Pending
            }
        })
    })
    .await
}

fn failed(error: JsValue) -> anyhow::Error {
    match error.dyn_ref::<js_sys::Error>() {
        Some(error) => anyhow!(String::from(error.message())),
        None => anyhow!("{error:?}"),
    }
}

fn answer(collection: u32, what: &Answer, pixels: Option<&ColorImage>) {
    answer_with(collection, what, pixels.map(ColorImage::as_raw));
}

fn answer_with(collection: u32, answer: &Answer, pixels: Option<&[u8]>) {
    let text = serde_json::to_string(&(collection, answer));
    let pixels = pixels.map(Uint8Array::from);
    tell(&text.expect("answers can be written as JSON"), pixels);
}

pub fn start() {
    spawn_local(async {
        loop {
            let (collection, picture) = until(|state| {
                let large = state.large.pop_front();
                let next = large.or_else(|| {
                    state.tiles.pop().map(|(want, path)| Order::Tiles {
                        wants: vec![(want, path)],
                        seen: Vec::new(),
                    })
                });
                Some((state.collection, next?))
            })
            .await;
            make_picture(collection, picture).await;
            rest_if_idle();
            // The analysis goes on when no picture is wanted.
            ring();
            breathe().await;
        }
    });
}

fn is_downloading(role: Role) -> bool {
    with(|state| state.downloading.contains(&role))
}

fn rest_if_idle() {
    tell_held(None);
    if with(|state| state.is_idle()) {
        rest();
    }
}

/// Takes an order of the page.
#[cfg_attr(not(feature = "page"), wasm_bindgen)]
pub fn take_order(text: &str) {
    let (collection, order) = serde_json::from_str(text).expect("the page writes its orders");
    with(|state| {
        if collection != state.collection {
            state.collection = collection;
            state.stop(|_| true);
            state.stop_saving();
            state.stop_cutting();
            state.tiles.clear();
            state.large.clear();
        }
        match order {
            Order::Open {
                paths,
                options,
                failed,
                may_download,
                is_first,
                run,
            } => {
                state.stop(|_| true);
                let run = Rc::new(Run {
                    collection,
                    number: run,
                    made_by: made_by(&options),
                    options,
                    paths,
                    stop: AtomicBool::new(false),
                    problem: RefCell::default(),
                    lines: RefCell::default(),
                    failed: RefCell::new(failed.into_iter().collect()),
                    taken: RefCell::default(),
                    is_helped: Cell::default(),
                    portraits: RefCell::default(),
                    miniatures: RefCell::default(),
                });
                state.run = Some(run.clone());
                spawn_local(run.work(is_first, may_download));
            }
            Order::Stop(number) => state.stop(|run| run.number == number),
            Order::Fetch(Some((options, models))) => fetch(state, options, models),
            Order::LookAhead => {
                state.ahead = examples::list().iter().map(Example::small_path).collect();
                look_ahead(state.ahead.clone());
            }
            Order::Fetch(None) => {
                if let Some(stop) = state.fetching.take() {
                    stop.store(true, Ordering::Relaxed);
                    state.downloading.clear();
                }
            }
            Order::Cut { wants, options } => {
                let is_same = |cutting: &Rc<Cutting>| {
                    cutting.collection == collection && cutting.options == options
                };
                if wants.is_empty() || !state.cutting.as_ref().is_some_and(is_same) {
                    state.stop_cutting();
                }
                if !wants.is_empty() {
                    let cutting = state.cutting.get_or_insert_with(|| {
                        let cutting = Rc::new(Cutting {
                            collection,
                            options,
                            stop: AtomicBool::new(false),
                            cuts: RefCell::default(),
                        });
                        spawn_local(cutting.clone().work());
                        cutting
                    });
                    cutting.cuts.borrow_mut().replace(wants);
                }
            }
            Order::Tiles { wants, seen } => (state.tiles, state.seen) = (wants, seen),
            Order::Save {
                plan,
                shots,
                options,
            } => {
                state.stop_saving();
                let stop = Rc::new(AtomicBool::new(false));
                state.saving = Some(stop.clone());
                spawn_local(async move {
                    save::save(collection, plan, shots, options, &stop).await;
                    // The decoder may wait for the memory of the last photo.
                    ring();
                    rest_if_idle();
                });
            }
            Order::StopSaving => state.stop_saving(),
            order => state.large.push_back(order),
        }
    });
    ring();
    rest_if_idle();
}

/// The owner's photos were removed, and others can come under the same paths.
#[cfg_attr(not(feature = "page"), wasm_bindgen)]
pub fn forget_photos() {
    with(|state| {
        state.photos.clear();
        state.copies.clear();
    });
}

impl State {
    fn is_idle(&self) -> bool {
        let is_seen = self.tiles.is_empty() && self.large.is_empty();
        let is_working = self.run.is_some() || self.saving.is_some() || self.cutting.is_some();
        is_seen && !is_working && self.fetching.is_none()
    }

    fn stop(&self, which: impl Fn(&Run) -> bool) {
        if let Some(run) = self.run.as_ref().filter(|run| which(run)) {
            run.stop.store(true, Ordering::Relaxed);
        }
    }

    fn stop_saving(&mut self) {
        if let Some(saving) = self.saving.take() {
            saving.store(true, Ordering::Relaxed);
        }
    }

    fn stop_cutting(&mut self) {
        if let Some(cutting) = self.cutting.take() {
            cutting.stop.store(true, Ordering::Relaxed);
        }
    }

    fn photo(&mut self, path: &Path) -> Option<Rc<Photo>> {
        let k = self.photos.iter().position(|(known, _)| known == path)?;
        let known = self.photos.remove(k);
        let photo = known.1.clone();
        self.photos.push(known);
        Some(photo)
    }
}

// Models --------------------------------------------------------------------------------------------------------------

/// Downloads models that are needed later. They are only stored, because open models take a lot of memory. Without storage
/// this would be of no use.
fn fetch(state: &mut State, options: Options, models: Vec<Role>) {
    for role in models {
        if can_store() && !state.downloading.contains(&role) {
            state.downloading.push_back(role);
        }
    }
    if state.fetching.is_none() {
        let stop = Rc::new(AtomicBool::new(false));
        state.fetching = Some(stop.clone());
        spawn_local(async move {
            let result = fetch_all(&session_options(options.device), &stop).await;
            if !stop.load(Ordering::Relaxed) {
                let collection = with(|state| {
                    state.fetching = None;
                    state.downloading.clear();
                    state.collection
                });
                let result = result.map_err(|error| format!("{error:#}"));
                answer(collection, &Answer::Fetched(result), None);
            }
            ring();
            rest_if_idle();
        });
    }
}

async fn fetch_all(options: &session::Options, stop: &AtomicBool) -> Result<()> {
    // The page draws a frame for each event, so it hears of each megabyte, or of each tenth of one if the file is small, and
    // once a second while nothing arrives.
    let (last, times) = (AtomicU64::new(0), AtomicU64::new(0));
    let tell = |event| {
        let beaker::watch::Event::Downloading { role, done, total } = event else {
            return;
        };
        let is_small = total.is_some_and(|all| all < SMALL_FILE);
        let step = if is_small { 100_000 } else { 1_000_000 };
        let now = 1 + done / step + ((role as u64) << 32);
        let is_new = last.swap(now, Ordering::Relaxed) != now;
        if is_new || times.fetch_add(1, Ordering::Relaxed) % 10 == 9 {
            answer(
                with(|state| state.collection),
                &Answer::Fetching(event),
                None,
            );
        }
    };
    for file in with(|state| std::mem::take(&mut state.ahead)) {
        example_file(&file).await; // The service worker keeps it
    }
    // Nothing works without the program that runs the models. A new version of the site needs another one, although the models are
    // here.
    let ahead = options.clone();
    spawn_local(async move { session::download_runtime(&ahead).await.unwrap_or(()) });
    while let Some(role) = with(|state| state.downloading.front().copied()) {
        if session::missing(role, options).await.is_some() {
            let watch = Watch { tell: &tell, stop };
            let result = session::download(role, options, &watch).await;
            if result.is_err() && role.base().is_some() {
                // Nobody waits for bones, water and ground. Whoever wants them later starts another download.
                return Ok(());
            }
            result?;
        }
        if stop.load(Ordering::Relaxed) {
            break;
        }
        with(|state| {
            state.downloading.pop_front();
            answer(state.collection, &Answer::Here(role), None);
        });
        ring();
    }
    Ok(())
}

// Photos --------------------------------------------------------------------------------------------------------------

fn most_pixels() -> u64 {
    if session::has_little_memory() {
        MOST_PIXELS_WITH_LITTLE_MEMORY
    } else {
        MOST_PIXELS
    }
}

fn pixels(photo: &Photo) -> u64 {
    let (width, height) = photo.pixels.dimensions();
    u64::from(width) * u64::from(height)
}

/// Tells which photo is to blame if the program stops: the one that is decoded `next`, or else the largest one in use. If the
/// browser closes the page, it is probably because of the largest one.
fn tell_held(next: Option<(&Path, u64)>) {
    let [held, large] = with(|state| {
        let is_used = |(_, photo): &&(PathBuf, Rc<Photo>)| Rc::strong_count(photo) > 1;
        let used = state.photos.iter().filter(is_used);
        let used = used.map(|(path, photo)| (path.as_path(), pixels(photo)));
        let largest = used.chain(next).max_by_key(|(_, size)| *size);
        let large = largest.filter(|(_, size)| *size > LARGE);
        [next.or(largest), large].map(|one| Some(one?.0.to_string_lossy().into_owned()))
    });
    holds(held, large);
}

/// A photo with all its pixels.
async fn photo_at(path: &Path) -> Result<Rc<Photo>> {
    if let Some(photo) = with(|state| state.photo(path)) {
        return Ok(photo);
    }
    until(|state| (!std::mem::replace(&mut state.is_decoding, true)).then_some(())).await;
    // Another task may have decoded it meanwhile.
    let photo = match with(|state| state.photo(path)) {
        Some(photo) => Ok(photo),
        None => decode(path).await,
    };
    with(|state| state.is_decoding = false);
    ring();
    photo
}

async fn decode(path: &Path) -> Result<Rc<Photo>> {
    let name = path.to_string_lossy();
    let file = read_photo(&name, &id(path), None).await.map_err(failed)?;
    let file = Uint8Array::new(&file).to_vec();
    let reader = ImageReader::new(Cursor::new(&file[..])).with_guessed_format();
    let size = reader.ok().and_then(|reader| reader.into_dimensions().ok());
    // The preview in a RAW file is about as large as the file.
    let size = size.map_or(file.len() as u64, |(width, height)| {
        u64::from(width) * u64::from(height)
    });
    until(|state| {
        let mut all = size
            + state
                .photos
                .iter()
                .map(|(_, photo)| pixels(photo))
                .sum::<u64>();
        state.photos.retain(|(_, photo)| {
            let stays = all <= most_pixels() || Rc::strong_count(photo) > 1;
            all -= if stays { 0 } else { pixels(photo) };
            stays
        });
        (all <= most_pixels() || state.photos.is_empty()).then_some(())
    })
    .await;
    tell_held(Some((path, size)));
    let photo = photo::decode(&file, path);
    drop(file);
    // The path stands above the message.
    let photo = photo.map_err(|error| {
        let own = format!("cannot read {}: ", path.display());
        anyhow!("{}", format!("{error:#}").replacen(&own, "", 1))
    });
    let photo = photo.map(Rc::new);
    if let Ok(photo) = &photo {
        with(|state| state.photos.push((path.into(), photo.clone())));
    }
    breathe().await;
    photo
}

// Pictures ------------------------------------------------------------------------------------------------------------

async fn make_picture(collection: u32, order: Order) {
    match order {
        Order::Tiles { wants, .. } => {
            for (want, path) in wants {
                let (tile, result) = split(make_tile(want, &path).await);
                answer(collection, &Answer::Tile(want, result), tile.as_ref());
            }
        }
        Order::Full(photo, path, side) => {
            let full = photo_at(&path).await.map(|photo| {
                let screen = on_screen(&photo, side);
                (photo.pixels.dimensions().into(), screen)
            });
            let (full, error) = split(full);
            let (size, screen) = full.unzip();
            let sizes = size.zip(
                screen
                    .as_ref()
                    .map(|screen: &ColorImage| screen.resolution()),
            );
            let result = sizes.ok_or(error.err().unwrap_or_default());
            answer(collection, &Answer::Full(photo, result), screen.as_ref());
        }
        Order::Block(photo, path, at) => {
            // The page asked for it because it has the photo, so it can only fail for lack of memory.
            let Ok(full) = photo_at(&path).await else {
                return;
            };
            let [x, y] = at.map(|at| at * BLOCK);
            let (width, height) = full.pixels.dimensions();
            if x >= width || y >= height {
                return;
            }
            let part = [x, y, BLOCK.min(width - x), BLOCK.min(height - y)];
            let block = crop(&full, part.map(|side| side as usize));
            answer(
                collection,
                &Answer::Block(photo, at, block.resolution()),
                Some(&block),
            );
        }
        Order::Excerpt(Excerpt { bird, path, parts }) => {
            let photo = photo_at(&path).await;
            for (closeness, area, density) in parts {
                let detail = photo.as_ref().map(|photo| Detail::of(photo, area, density));
                let detail = detail.map_err(|error| format!("{error:#}"));
                let size = |detail: &Detail| (detail.area, detail.pixels.dimensions().into());
                let result = detail.as_ref().map(size).map_err(String::clone);
                let pixels = detail.as_ref().ok().map(|detail| &*detail.pixels);
                answer_with(
                    collection,
                    &Answer::Excerpt(bird, closeness, result),
                    pixels,
                );
            }
        }
        _ => {}
    }
}

fn split<T>(result: Result<T>) -> (Option<T>, Result<(), String>) {
    match result {
        Ok(value) => (Some(value), Ok(())),
        Err(error) => (None, Err(format!("{error:#}"))),
    }
}

async fn make_tile(want: Want, path: &Path) -> Result<ColorImage> {
    let id = id(path);
    let longest = want.width.max(want.height);
    let mut levels = LEVELS.into_iter().filter(|&level| level >= longest);
    for level in levels.clone() {
        let copy = kept_copy(&copy_name(&id, want.part, level)).await;
        if let Some(tile) = copy.and_then(|copy| tile_from_copy(want, &copy)) {
            return Ok(tile);
        }
    }
    if let Some(tile) = tile_from_example(want, path).await {
        return Ok(tile);
    }
    let photo = match photo_at(path).await {
        Ok(photo) => photo,
        // Better a blurred picture than none, if the photo itself did not fit into this browser
        Err(error) => return tile_from_any_copy(want, path, &id).await.ok_or(error),
    };
    check_part(&photo.pixels, want.part)?;
    if let Some(level) = levels.next() {
        keep_copy(path, &id, want, level, &photo).await;
    }
    Ok(tile_of(&photo, want))
}

async fn tile_from_any_copy(want: Want, path: &Path, id: &str) -> Option<ColorImage> {
    let run = with(|state| state.run.clone())?;
    let width = run.size_of(path)?;
    let mut copy = None;
    for level in LEVELS {
        copy = kept_copy(&copy_name(id, None, level)).await.or(copy);
    }
    let copy = image::load_from_memory(&copy?).ok()?.into_rgb8();
    let scale = f64::from(copy.width()) / f64::from(width);
    let part = want.part.map(|part| {
        let least = |side: u32, most: u32| ((f64::from(side) * scale) as u32).min(most - 1);
        let (x, y) = (least(part.x, copy.width()), least(part.y, copy.height()));
        PixelRect {
            x,
            y,
            width: least(part.width, copy.width() - x + 1).max(1),
            height: least(part.height, copy.height() - y + 1).max(1),
        }
    });
    Some(tile(&copy, part, want))
}

/// A tile from the smaller version of an example.
async fn tile_from_example(want: Want, path: &Path) -> Option<ColorImage> {
    let file = small_example(want, path)?;
    let next = with(|state| {
        let next = state.tiles.iter().rev().take(AHEAD);
        Vec::from_iter(next.filter_map(|(want, path)| small_example(*want, path)))
    });
    look_ahead([vec![file.clone()], next].concat());
    let small = example_file(&file).await?;
    let small = image::load_from_memory(&small).ok()?.into_rgb8();
    let part = want.part.map(examples::small_part);
    check_part(&small, part).ok()?;
    Some(tile(&small, part, want))
}

/// The smaller version of the example at this path, unless the tile would look blurred.
fn small_example(want: Want, path: &Path) -> Option<String> {
    let example = example(path)?;
    examples::is_small_enough(&want).then(|| example.small_path())
}

/// The example photo at this path.
fn example(path: &Path) -> Option<&'static Example> {
    let is_example = !is_own(&path.to_string_lossy());
    examples::at(path).filter(|_| is_example)
}

async fn example_file(path: &str) -> Option<Vec<u8>> {
    let file = read_photo(path, "", None).await.ok()?;
    Some(Uint8Array::new(&file).to_vec())
}

async fn kept_copy(name: &str) -> Option<Vec<u8>> {
    if let Some(copy) = with(|state| state.copies.get(name).cloned()) {
        return Some(copy);
    }
    let copy = load(&format!("copies/{name}")).await;
    (!copy.is_undefined()).then(|| Uint8Array::new(&copy).to_vec())
}

async fn keep_copy(path: &Path, id: &str, want: Want, level: u32, photo: &Photo) {
    let name = copy_name(id, want.part, level);
    let Some(jpeg) = copy(photo, want.part, level) else {
        return;
    };
    let is_stored = is_own(&path.to_string_lossy())
        && store(&format!("copies/{name}"), &jpeg).await.is_truthy();
    if !is_stored {
        with(|state| {
            let bytes: usize = state.copies.values().map(Vec::len).sum();
            if bytes + jpeg.len() > MOST_COPIES {
                state.copies.clear();
            }
            state.copies.insert(name, jpeg);
        });
    }
}

// The analysis --------------------------------------------------------------------------------------------------------

/// The analysis of the photos that are open, from an `Order::Open` until it is done or stopped.
struct Run {
    collection: u32,
    number: u32,
    options: Options,
    made_by: [String; 3],
    paths: Vec<PathBuf>,
    stop: AtomicBool,
    /// Why it ended early, if it was not stopped by the page.
    problem: RefCell<Option<String>>,
    /// What is known about each photo.
    lines: RefCell<Vec<Line>>,
    failed: RefCell<HashSet<usize>>,
    /// The photos that a detector is looking at.
    taken: RefCell<HashSet<usize>>,
    /// Whether there is a second detector.
    is_helped: Cell<bool>,
    /// What the other models need of the photos that were searched, so that these don't have to be decoded again.
    portraits: RefCell<HashMap<usize, Portraits>>,
    miniatures: RefCell<HashMap<usize, RgbImage>>,
}

/// A photo that a detector is looking at, so that the other one takes another photo.
struct Taken<'a> {
    run: &'a Run,
    photo: usize,
}

impl Drop for Taken<'_> {
    fn drop(&mut self) {
        self.run.taken.borrow_mut().remove(&self.photo);
        ring();
    }
}

fn is_new(line: &Line) -> bool {
    line.record.birds.is_none()
}

/// The models for birds that were found, and which of them do not work. The browser gives the memory of a model back when it
/// is dropped.
#[derive(Default)]
struct Models {
    namer: Option<Namer>,
    scorer: Option<Scorer>,
    is_nameless: bool,
    is_scoreless: bool,
}

impl Models {
    fn has(&self, role: Role) -> bool {
        match role {
            Role::Identify => self.namer.is_some(),
            _ => self.scorer.is_some(),
        }
    }
}

impl Run {
    fn tell(&self, what: Answer) {
        answer(self.collection, &what, None);
    }

    fn size_of(&self, path: &Path) -> Option<u32> {
        let photo = self.paths.iter().position(|other| other == path)?;
        self.lines.borrow().get(photo)?.record.width
    }

    fn is_stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }

    /// Stops everything because of a problem. After a stop, a failure is only that.
    fn fail(&self, error: anyhow::Error) {
        if !self.stop.swap(true, Ordering::Relaxed) {
            self.problem.replace(Some(format!("{error:#}")));
        }
    }

    async fn work(self: Rc<Self>, is_first: bool, may_download: bool) {
        let names = self.paths.iter().map(|path| path.to_string_lossy());
        let ids = self.paths.iter().map(|path| id(path)).collect();
        add_photos(names.map(String::from).collect(), ids).await;
        self.look_up().await;
        if is_first {
            let entries: Vec<Entry> = lines_of("decisions.jsonl").await;
            let entries = entries
                .into_iter()
                .map(|entry| (entry.photo.clone(), entry));
            let lines = self.lines.borrow();
            let known = lines.iter().enumerate();
            let known = known.filter(|(_, line)| line.record.birds.is_some());
            let is_old = |line: &Line| line.needs_names(&self.options);
            let old = known.clone().filter(|(_, line)| is_old(line));
            let old = old.map(|(photo, _)| photo).collect();
            let known = known.map(|(photo, line)| (photo, line.record.clone()));
            self.tell(Answer::Known(known.collect(), entries.collect(), old));
        }
        if let Err(error) = self.clone().analyze(may_download).await {
            self.fail(error);
        }
        let result = self.problem.take().map_or(Ok(()), Err);
        // Another run may have taken its place.
        let is_current =
            |state: &State| state.run.as_ref().is_some_and(|run| Rc::ptr_eq(run, &self));
        if with(|state| is_current(state)) {
            self.tell(Answer::Ended(result));
            with(|state| state.run = None);
            // Others wait for this.
            ring();
        }
        rest_if_idle();
    }

    /// Reads what earlier visits have found out.
    async fn look_up(&self) {
        let all: Vec<Line> = lines_of(RECORDS).await;
        let count = all.len();
        let mut cache: HashMap<String, Line> = all
            .into_iter()
            .map(|line| (line.id.clone(), line))
            .collect();
        // Photos that were analyzed again leave their old lines behind.
        if count > 200 + 4 * cache.len() {
            let lines = cache
                .values()
                .filter_map(|line| serde_json::to_string(line).ok());
            let text = Vec::from_iter(lines).join("\n") + "\n";
            store(RECORDS, text.as_bytes()).await;
        }
        let line = |path: &PathBuf| {
            let source = Source {
                relative: path.file_name().unwrap_or_default().into(),
                path: path.clone(),
            };
            Line::from_cache(id(path), &source, &self.made_by, &mut cache)
        };
        *self.lines.borrow_mut() = self.paths.iter().map(line).collect();
    }

    /// The photos that still need something, those on the screen first.
    fn left(&self, needs: impl Fn(&Line) -> bool) -> Vec<usize> {
        let (lines, failed) = (self.lines.borrow(), self.failed.borrow());
        let is_open =
            |photo: &usize| !failed.contains(photo) && lines.get(*photo).is_some_and(&needs);
        let seen = with(|state| state.seen.clone());
        let mut left = Vec::from_iter(seen.into_iter().filter(is_open));
        let is_new = HashSet::<usize>::from_iter(left.iter().copied());
        left.extend((0..lines.len()).filter(|photo| is_open(photo) && !is_new.contains(photo)));
        let mut known = HashSet::new();
        left.retain(|photo| known.insert(*photo));
        left
    }

    async fn analyze(self: Rc<Self>, may_download: bool) -> Result<()> {
        let options = &self.options;
        let session = session_options(options.device);
        let roles = [
            (Role::Detect, !self.left(is_new).is_empty()),
            (Role::Identify, options.names),
            (Role::Quality, options.quality),
        ];
        let roles = Vec::from_iter(roles.iter().filter(|(_, is_needed)| *is_needed));
        if !may_download {
            for (role, _) in &roles {
                if session::missing(*role, &session).await.is_some() {
                    self.glance().await;
                    return self.look_at_all(|| true).await;
                }
            }
        }
        if self.left(|line| !line.is_complete(options)).is_empty() {
            return Ok(());
        }

        self.glance().await;
        // The photos can be read while the detector is downloaded.
        self.look_at_all(|| is_downloading(Role::Detect)).await?;
        let takes_turns = session::takes_turns(&session).await;
        let mut detector = None;
        let mut models = Models::default();
        if takes_turns {
            // Only one model is open at a time, and opening the next one takes long.
            let mut batch = with(|state| state.seen.len()).clamp(FIRST, 2 * FIRST);
            loop {
                self.search(&mut detector, batch).await?;
                batch = (2 * batch).min(MOST_IN_BATCH);
                let is_last = self.left(is_new).is_empty();
                for role in [Role::Identify, Role::Quality] {
                    let is_wanted = role == Role::Identify || is_last;
                    while is_wanted && !self.describe(&mut models, &[role]).await? && is_last {
                        self.change().await?;
                    }
                }
                if is_last {
                    return Ok(());
                }
            }
        }
        // The other models look at a photo while the detector has the next one. Each part goes on until its own end, also after
        // a stop or a problem, because others may wait for what it is doing.
        let is_searched = Cell::new(false);
        let search = async {
            if let Err(error) = self.search(&mut detector, usize::MAX).await {
                self.fail(error);
            }
            is_searched.set(true);
            ring();
        };
        let describe = async {
            let roles = [Role::Identify, Role::Quality];
            while !(self.describe(&mut models, &roles).await? && is_searched.get()) {
                self.change().await?;
            }
            Ok(())
        };
        let help = async {
            // After any problem, the first detector goes on alone.
            self.help(&session).await.ok();
            self.is_helped.set(false);
        };
        let both = futures_lite::future::zip(search, help);
        futures_lite::future::zip(both, describe).await.1
    }

    /// The most urgent photo that was not searched, unless a detector is looking at it.
    fn take(&self) -> Option<Taken<'_>> {
        let mut left = self.left(is_new).into_iter();
        let photo = left.find(|photo| !self.taken.borrow().contains(photo))?;
        self.taken.borrow_mut().insert(photo);
        Some(Taken { run: self, photo })
    }

    /// Finds the birds in the next photos.
    async fn search(&self, detector: &mut Option<Detector>, most: usize) -> Result<()> {
        for _ in 0..most {
            let taken = loop {
                match self.take() {
                    Some(taken) => break taken,
                    None if self.left(is_new).is_empty() => return Ok(()),
                    // The second detector has the last photo, and may give it back.
                    None => self.change().await?,
                }
            };
            let photo = taken.photo;
            if detector.is_none() {
                self.look(photo).await.ok();
                *detector = Some(Detector::new(self.open(Role::Detect).await?)?);
            }
            self.turn().await?;
            let detector = detector.as_ref().expect("it was just opened");
            self.finish(photo, self.detect(photo, detector).await);
        }
        Ok(())
    }

    /// Searches photos with a second detector, because this takes longer than everything else. The results are the same without
    /// it.
    async fn help(&self, session: &session::Options) -> Result<()> {
        if !session::fits_twice(session).await {
            return Ok(());
        }
        // Somebody waits for the first bird and its name, so these get the whole processor.
        let needs_name = |line: &Line| is_new(line) || line.needs_names(&self.options);
        let count = || (self.left(is_new).len(), self.left(needs_name).len());
        let before = count();
        loop {
            let now = count();
            if now.0 < 2 {
                return Ok(());
            }
            let has_name = now.1 < before.1 || is_downloading(Role::Identify);
            if now.0 < before.0 && has_name {
                break;
            }
            self.change().await?;
        }
        // Without storage, the detector would be downloaded again.
        if session::missing(Role::Detect, session).await.is_some() {
            return Ok(());
        }
        self.is_helped.set(true);
        let watch = self.watch(&|_| {}); // The page shows how the first one is opened
        let detector = Detector::new(Model::open(Role::Detect, session, &watch).await?)?;
        while self.is_helped.get() {
            let Some(taken) = self.take() else {
                break;
            };
            self.turn().await?;
            self.finish(taken.photo, self.detect(taken.photo, &detector).await);
        }
        Ok(())
    }

    /// Names and scores the birds that were found, with the models that are here. Returns whether nothing is left to do.
    async fn describe(&self, models: &mut Models, roles: &[Role]) -> Result<bool> {
        loop {
            let is_left =
                |role: &Role| !self.left(|line| self.needs(models, *role, line)).is_empty();
            let left = Vec::from_iter(roles.iter().copied().filter(is_left));
            let is_new = |role: &Role| !models.has(*role) && !is_downloading(*role);
            if let Some(role) = left.iter().copied().find(is_new) {
                self.open_for(role, models).await?;
                continue;
            }
            let can = |role, line: &Line| models.has(role) && self.needs(models, role, line);
            let next = self.left(|line| left.iter().any(|role| can(*role, line)));
            let Some(&photo) = next.first() else {
                return Ok(left.is_empty());
            };
            // Both at once, because the photo may have to be decoded again, which takes long.
            for role in left {
                let is_open = !self.failed.borrow().contains(&photo);
                if !is_open || !can(role, &self.lines.borrow()[photo]) {
                    continue;
                }
                self.turn().await?;
                let result = match (role, &models.namer, &models.scorer) {
                    (Role::Identify, Some(namer), _) => self.name(photo, namer).await,
                    (_, _, Some(scorer)) => self.score(photo, scorer).await,
                    _ => continue,
                };
                self.finish(photo, result);
            }
        }
    }

    fn needs(&self, models: &Models, role: Role, line: &Line) -> bool {
        let is_open = match role {
            Role::Identify => !models.is_nameless && line.needs_names(&self.options),
            _ => !models.is_scoreless && line.needs_score(&self.options),
        };
        is_open && line.record.birds.is_some()
    }

    async fn open_for(&self, role: Role, models: &mut Models) -> Result<()> {
        let model = self.open(role).await;
        if role == Role::Identify {
            match model.and_then(|model| Namer::new(model, &self.options.sure)) {
                Ok(namer) => models.namer = Some(namer),
                Err(error) => {
                    self.turn().await?;
                    models.is_nameless = true;
                    self.tell(Answer::Nameless(format!("{error:#}")));
                }
            }
        } else {
            // Nothing else depends on it.
            models.scorer = model.and_then(Scorer::new).ok();
            models.is_scoreless = models.scorer.is_none();
        }
        Ok(())
    }

    /// Waits until something has changed. Fails after a stop.
    async fn change(&self) -> Result<()> {
        let mut is_later = self.is_stopped();
        until(|_| std::mem::replace(&mut is_later, true).then_some(())).await;
        match self.is_stopped() {
            true => Err(anyhow!("it was stopped")),
            false => Ok(()),
        }
    }

    /// Waits until no picture is wanted. Fails after a stop.
    async fn turn(&self) -> Result<()> {
        until(|state| {
            let is_free = state.tiles.is_empty() && state.large.is_empty();
            (is_free || self.is_stopped()).then_some(())
        })
        .await;
        breathe().await;
        match self.is_stopped() {
            true => Err(anyhow!("it was stopped")),
            false => Ok(()),
        }
    }

    async fn open(&self, role: Role) -> Result<Model> {
        until(|state| {
            let is_free = !state.downloading.contains(&role) || self.is_stopped();
            is_free.then_some(())
        })
        .await;
        let options = session_options(self.options.device);
        let tell = self.teller();
        let watch = self.watch(&tell);
        let result = Model::open(role, &options, &watch).await;
        // The second detector may have taken the memory for it.
        if result.is_err() && self.is_helped.replace(false) {
            return Model::open(role, &options, &watch).await;
        }
        result
    }

    fn teller(&self) -> impl Fn(beaker::watch::Event) + Sync {
        let collection = self.collection;
        move |event| answer(collection, &Answer::Doing(event), None)
    }

    fn watch<'a>(&'a self, tell: &'a (dyn Fn(beaker::watch::Event) + Sync)) -> Watch<'a> {
        Watch {
            tell,
            stop: &self.stop,
        }
    }

    /// Tells what became of a photo, and stores it. If a model fails while there are two detectors, the memory may not be enough
    /// for both. Then the second one ends, and the photo is looked at again.
    fn finish(&self, photo: usize, result: Result<()>) {
        tell_held(None);
        // The decoder may wait for the memory of this one.
        ring();
        let is_failed = |error: &anyhow::Error| error.is::<session::Failed>();
        if result.as_ref().is_err_and(is_failed) && self.is_helped.replace(false) {
            return;
        }
        let result = match result {
            Ok(()) => Ok(self.lines.borrow()[photo].record.clone()),
            // After a stop, a failure need not be the photo's fault.
            Err(_) if self.is_stopped() => return,
            Err(error) => {
                self.failed.borrow_mut().insert(photo);
                Err(format!("{error:#}"))
            }
        };
        if result.is_ok() && is_own(&self.paths[photo].to_string_lossy()) {
            if let Ok(text) = serde_json::to_string(&self.lines.borrow()[photo]) {
                spawn_local(async move { append(RECORDS, &text).await });
            }
        }
        self.tell(Answer::Analyzed(photo, result));
    }

    /// Finds out when the new photos were taken and what shape they have, so that each has its place from the beginning.
    async fn glance(&self) {
        let mut all = Vec::new();
        for photo in self.left(|line| line.record.width.is_none()) {
            let path = &self.paths[photo];
            if example(path).is_some() {
                continue; // The page knows it already.
            }
            let start = read_photo(&path.to_string_lossy(), &id(path), Some(GLANCE as f64)).await;
            if let Ok(start) = start {
                all.push((photo, glance(&Uint8Array::new(&start).to_vec())));
            }
            if self.is_stopped() {
                return;
            }
        }
        if !all.is_empty() {
            self.tell(Answer::Glanced(all));
        }
    }

    /// Reads photos that are new while `goes_on`, so that they can be seen and have dates before there is a model.
    async fn look_at_all(&self, goes_on: impl Fn() -> bool) -> Result<()> {
        for photo in self.left(|line| line.record.width.is_none()) {
            if !goes_on() {
                break;
            }
            self.turn().await?;
            if let Err(error) = self.look(photo).await {
                self.finish(photo, Err(error));
            }
            ring();
        }
        Ok(())
    }

    /// Reads a photo.
    async fn look(&self, photo: usize) -> Result<Rc<Photo>> {
        let path = &self.paths[photo];
        let full = photo_at(path).await?;
        let is_new = self.lines.borrow()[photo].record.width.is_none();
        if is_new {
            let record = {
                let line = &mut self.lines.borrow_mut()[photo];
                line.record.note(&full);
                Record {
                    birds: None,
                    ..line.record.clone()
                }
            };
            self.keep_copy(photo, None, LEVELS[0], &full).await;
            self.tell(Answer::Read(photo, record));
        }
        Ok(full)
    }

    async fn keep_copy(&self, photo: usize, part: Option<PixelRect>, level: u32, full: &Photo) {
        let want = Want {
            photo,
            part,
            width: level,
            height: level,
        };
        let path = &self.paths[photo];
        keep_copy(path, &id(path), want, level, full).await;
    }

    async fn detect(&self, photo: usize, detector: &Detector) -> Result<()> {
        let full = self.look(photo).await?;
        let search = detector::Options {
            confidence: self.options.confidence,
            tiles: self.options.small_birds,
            close_ups: self.options.close_ups,
        };
        let found = detector.find_async(&full, search).await?;
        let mut birds = found.birds.clone();
        self.lines.borrow_mut()[photo].record.set_detections(found);
        // Decoding the photo again for these would take much longer.
        self.keep_for_others(photo, &full, &birds)?;
        birds.sort_by(|a, b| b.body.bbox.area().total_cmp(&a.body.bbox.area()));
        let level = LEVELS[usize::from(density() > 1.5)];
        for bird in birds.iter().take(PORTRAITS) {
            let part = portrait(full.pixels.dimensions().into(), bird);
            self.keep_copy(photo, Some(part), level, &full).await;
        }
        Ok(())
    }

    /// Keeps what the other models need of a photo.
    fn keep_for_others(&self, photo: usize, full: &Photo, birds: &[Bird]) -> Result<()> {
        let line = &self.lines.borrow()[photo];
        let mut portraits = self.portraits.borrow_mut();
        let count: usize = portraits.values().map(Portraits::count).sum();
        if line.needs_names(&self.options) && count + birds.len() <= MOST_PORTRAITS {
            portraits.insert(photo, Portraits::new(full, birds, FRAME)?);
        }
        let mut miniatures = self.miniatures.borrow_mut();
        if line.needs_score(&self.options) && miniatures.len() < MOST_MINIATURES {
            miniatures.insert(photo, quality::miniature(&full.pixels)?);
        }
        Ok(())
    }

    async fn name(&self, photo: usize, namer: &Namer) -> Result<()> {
        let near = self.options.near;
        let near = near.and_then(|[latitude, longitude]| Place::new(latitude, longitude));
        let record = self.lines.borrow()[photo].record.clone();
        let mut birds = record.birds.context("it has not been searched for birds")?;
        let anywhere = self.options.anywhere;
        let known = self.portraits.borrow_mut().remove(&photo);
        let portraits = match known {
            Some(portraits) => portraits,
            None => Portraits::new(&*photo_at(&self.paths[photo]).await?, &birds, namer.frame())?,
        };
        let place = namer.name_portraits(portraits, record.taken, &mut birds, near, anywhere);
        let place = place.await?;
        let line = &mut self.lines.borrow_mut()[photo];
        (line.record.birds, line.record.location_source) = (Some(birds), Some(place));
        line.named_by = self.made_by[1].clone();
        Ok(())
    }

    async fn score(&self, photo: usize, scorer: &Scorer) -> Result<()> {
        let known = self.miniatures.borrow_mut().remove(&photo);
        let score = match known {
            Some(miniature) => scorer.score_async(&miniature).await?,
            None => {
                let full = photo_at(&self.paths[photo]).await?;
                scorer.score_async(&full.pixels).await?
            }
        };
        self.lines.borrow_mut()[photo].record.quality = Some(score);
        Ok(())
    }
}

// Cutouts -------------------------------------------------------------------------------------------------------------

/// What an `Order::Cut` wants, until it is done or not wanted any more.
struct Cutting {
    collection: u32,
    options: Options,
    stop: AtomicBool,
    /// The page can replace them at any time.
    cuts: RefCell<Cuts>,
}

impl Cutting {
    async fn work(self: Rc<Self>) {
        let result = self.cut_all().await;
        // The decoder may wait for the memory of the last photo.
        ring();
        if result.is_ok() {
            with(|state| state.cutting = None);
            rest_if_idle();
        }
    }

    fn tell(&self, told: impl IntoIterator<Item = (u32, Told)>) {
        for (number, told) in told {
            let (what, cutout) = match told {
                Told::Traced(traced) => (Answer::Traced(number, traced), None),
                Told::Joints(joints) => (Answer::Joints(number, joints), None),
                Told::Cutout(Err(problem)) => (Answer::Cut(number, Err(problem)), None),
                Told::Cutout(Ok(cutout)) => {
                    let size = cutout.pixels.dimensions().into();
                    let about = (cutout.about.clone().into(), size, cutout.is_round);
                    (Answer::Cut(number, Ok(about)), Some(cutout))
                }
            };
            let pixels = cutout.as_ref().map(|cutout| &*cutout.pixels);
            answer_with(self.collection, &what, pixels);
        }
    }

    fn put(&self, cut: &Cut, cutout: Result<Cutout>) {
        let told = self.cuts.borrow_mut().put(cut, cutout);
        self.tell(told);
    }

    /// The model for this step doesn't work, so this is the answer for all birds that need it. Fails after a stop.
    fn fail(&self, step: Step, error: &anyhow::Error, watch: &Watch<'_>) -> Result<()> {
        let birds = self.cuts.borrow().at(step);
        self.fail_for(&birds, error, watch)
    }

    fn fail_for(&self, birds: &[Cut], error: &anyhow::Error, watch: &Watch<'_>) -> Result<()> {
        let problem = problem(error, watch)?;
        log(&problem);
        let told = self.cuts.borrow_mut().fail(birds, &problem);
        self.tell(told);
        Ok(())
    }

    /// Lets pictures be made first. Fails after a stop.
    async fn turn(&self) -> Result<()> {
        // The decoder may wait for the memory of the photo before.
        ring();
        until(|state| {
            let is_free = state.tiles.is_empty() && state.large.is_empty();
            (is_free || self.stop.load(Ordering::Relaxed)).then_some(())
        })
        .await;
        breathe().await;
        match self.stop.load(Ordering::Relaxed) {
            true => Err(anyhow!("it was stopped")),
            false => Ok(()),
        }
    }

    /// Looks for the sky, the water and the ground in a photo. Returns whether it could: without the model, it only can if that is
    /// known already.
    async fn survey(
        &self,
        survey: &Survey,
        surveyor: Option<&surfaces::Finder>,
        watch: &Watch<'_>,
    ) -> Result<bool> {
        let found = match (known_stage(survey, &self.options).await, surveyor) {
            (Some(stage), _) => Ok(Ok(stage)),
            (None, None) => return Ok(false),
            (None, Some(surveyor)) => self.look_around(survey, surveyor).await,
        };
        self.tell_survey(survey, found, watch)?;
        Ok(true)
    }

    /// Asks the model. The inner error is only about this photo.
    async fn look_around(
        &self,
        survey: &Survey,
        surveyor: &surfaces::Finder,
    ) -> Result<Result<Stage>> {
        let photo = match photo_at(&survey.path).await {
            Ok(photo) => photo,
            Err(error) => return Ok(Err(error)),
        };
        let stage = survey.stage(&surveyor.find_async(&photo).await?);
        if is_own(&survey.path.to_string_lossy()) {
            let name = format!("copies/{}", stage_name(survey));
            store(&name, &serde_json::to_vec(&stage)?).await;
        }
        Ok(Ok(stage))
    }

    /// The outer error is the answer for all photos.
    fn tell_survey(
        &self,
        survey: &Survey,
        found: Result<Result<Stage>>,
        watch: &Watch<'_>,
    ) -> Result<()> {
        let told = self.cuts.borrow_mut().surveyed(survey, found, watch)?;
        for (survey, found) in told {
            answer(self.collection, &Answer::Surveyed(survey, found), None);
        }
        Ok(())
    }

    /// Goes on until nothing is left. Fails after a stop.
    async fn cut_all(&self) -> Result<()> {
        let collection = self.collection;
        let tell = move |event| answer(collection, &Answer::Cutting(event), None);
        let watch = Watch {
            tell: &tell,
            stop: &self.stop,
        };
        let options = session_options(self.options.device);
        let saves_memory = session::has_little_memory();
        let (mut cutter, mut finder, mut surveyor) = (None, None, None);
        // The model that is being downloaded and opened, and the step for which it is
        let mut opening = None;
        loop {
            self.turn().await?;
            let (survey, next) = {
                let cuts = self.cuts.borrow();
                (cuts.survey(), cuts.next())
            };
            let step = match (&survey, next) {
                (None, None) => return Ok(()),
                (Some(survey), _) => {
                    if self.survey(survey, surveyor.as_ref(), &watch).await? {
                        continue;
                    }
                    Step::Survey
                }
                (None, Some((step, cut))) => match (step, &mut cutter, &finder) {
                    (Step::Look, ..) => {
                        self.look(&cut).await;
                        continue;
                    }
                    (Step::Cut, Some(open), _) => {
                        match self.cut(&cut, open).await {
                            Ok(cutout) => self.put(&cut, cutout),
                            Err(error) => {
                                cutter = None;
                                self.fail(step, &error, &watch)?;
                            }
                        }
                        continue;
                    }
                    (Step::Joints, _, Some(finder)) => {
                        self.find_joints(&cut.path, finder, &watch).await?;
                        continue;
                    }
                    _ => step,
                },
            };
            if opening.as_ref().is_none_or(|(of, _)| *of != step) {
                if !self.has_room(step, &options).await {
                    continue;
                }
                if saves_memory {
                    (cutter, finder, surveyor) = (None, None, None);
                }
                let role = match step {
                    Step::Joints => Role::Joints,
                    Step::Survey => Role::Surfaces,
                    _ => Role::Cutout,
                };
                opening = Some((step, Box::pin(Model::open(role, &options, &watch))));
            }
            let Some((_, model)) = &mut opening else {
                continue;
            };
            // If there is something else to do meanwhile, it goes on after that.
            let opened = async { Some(model.await) };
            let other = async {
                until(|_| self.cuts.borrow().has_before(step).then_some(())).await;
                None
            };
            let Some(opened) = future::or(opened, other).await else {
                continue;
            };
            opening = None;
            let opened = match step {
                Step::Joints => opened.and_then(Finder::new).map(|own| finder = Some(own)),
                Step::Survey => opened
                    .and_then(surfaces::Finder::new)
                    .map(|own| surveyor = Some(own)),
                _ => opened.and_then(Cutter::new).map(|own| cutter = Some(own)),
            };
            match (opened, &survey) {
                (Ok(()), _) => {}
                (Err(error), Some(survey)) => self.tell_survey(survey, Err(error), &watch)?,
                (Err(error), None) => self.fail(step, &error, &watch)?,
            }
        }
    }

    /// Waits until another model can be open. Returns whether it can: before that, the page may want something else.
    async fn has_room(&self, step: Step, options: &session::Options) -> bool {
        let takes_turns = session::takes_turns(options).await;
        until(|state| {
            let has_room = !takes_turns || state.run.is_none();
            let is_over = self.stop.load(Ordering::Relaxed);
            let has_other = self.cuts.borrow().has_before(step);
            (has_room || is_over || has_other).then_some(has_room)
        })
        .await
    }

    /// Takes what is there about a bird without a model.
    async fn look(&self, cut: &Cut) {
        if cut.with_joints {
            let joints = known_joints(cut, &self.options).await;
            let told = self.cuts.borrow_mut().know(cut, joints);
            self.tell(told);
        }
        if cut.has_cutout {
            return;
        }
        let own = self.cuts.borrow().cutout(cut);
        let cutout = match own {
            Some(cutout) => Ok(cutout),
            None => known(cut, &self.options).await,
        };
        self.put(cut, cutout);
    }

    /// Looks for the joints of some birds of a photo that only lack those.
    async fn find_joints(&self, path: &Path, finder: &Finder, watch: &Watch<'_>) -> Result<()> {
        let birds = self.cuts.borrow().group(path);
        let boxes = Vec::from_iter(birds.iter().map(|cut| cut.bird.body.bbox));
        let found = async { finder.find_async(&*photo_at(path).await?, &boxes).await };
        let found = match found.await {
            Ok(found) => found,
            Err(error) => return self.fail_for(&birds, &error, watch),
        };
        let is_own = is_own(&path.to_string_lossy());
        for (cut, joints) in birds.iter().zip(&found) {
            if let Some(file) = joints_file(cut, *joints).filter(|_| is_own) {
                store(&format!("copies/{}", joints_name(cut)), &file).await;
            }
        }
        let told = self.cuts.borrow_mut().join(&birds, &found);
        self.tell(told);
        Ok(())
    }

    /// Cuts out a bird with the model. The inner error is only about this bird.
    async fn cut(&self, cut: &Cut, cutter: &Cutter) -> Result<Result<Cutout>> {
        let photo = match photo_at(&cut.path).await {
            Ok(photo) => photo,
            Err(error) => return Ok(Err(error)),
        };
        let birds =
            cut_out_async(&photo, std::slice::from_ref(&cut.bird), cutter, Some(MOST)).await?;
        let Some(bird) = birds.into_iter().flatten().next() else {
            return Ok(Err(anyhow!(NO_OUTLINE)));
        };
        let cutout = Cutout::new(&bird, false);
        if is_own(&cut.path.to_string_lossy()) {
            if let Some(file) = cutout.file() {
                store(&format!("copies/{}", cutout_name(cut)), &file).await;
            }
        }
        Ok(Ok(cutout))
    }
}

/// The best cutout that is there without a model.
async fn known(cut: &Cut, options: &Options) -> Result<Cutout> {
    let stored = load(&format!("copies/{}", cutout_name(cut))).await;
    if !stored.is_undefined() {
        if let Some(cutout) = Cutout::read(&Uint8Array::new(&stored).to_vec()) {
            return Ok(cutout);
        }
    }
    // The examples come with theirs.
    let example = example(&cut.path).filter(|_| !options.fresh_examples);
    if let Some((file, part)) = example.and_then(|example| example.cutout(cut.index)) {
        if let Some(file) = example_file(&file).await {
            let mut bird = cut.bird.clone();
            bird.joints = bird.joints.or(examples::joints(&cut.path, cut.index));
            return Cutout::stored(&file, part, cut.width, &bird);
        }
    }
    let photo = photo_at(&cut.path).await?;
    Cutout::round(&photo, &cut.bird).context("the bird is too small")
}

/// The stage in a photo, if it is there without a model.
async fn known_stage(survey: &Survey, options: &Options) -> Option<Stage> {
    if !options.fresh_examples && example(&survey.path).is_some() {
        return examples::stage(survey);
    }
    let stored = load(&format!("copies/{}", stage_name(survey))).await;
    let file = (!stored.is_undefined()).then(|| Uint8Array::new(&stored).to_vec())?;
    read_stage(survey, &file)
}

/// The joints of a bird, if they are there without a model.
async fn known_joints(cut: &Cut, options: &Options) -> Option<Option<Joints>> {
    if cut.bird.joints.is_some() {
        return Some(cut.bird.joints);
    }
    if !options.fresh_examples && example(&cut.path).is_some() {
        return Some(examples::joints(&cut.path, cut.index));
    }
    let stored = load(&format!("copies/{}", joints_name(cut))).await;
    let is_there = !stored.is_undefined();
    is_there.then(|| read_joints(cut, &Uint8Array::new(&stored).to_vec()))?
}

/// The lines of a file, without those that were cut off when the page was closed.
async fn lines_of<T: serde::de::DeserializeOwned>(name: &str) -> Vec<T> {
    let text = load(name).await;
    if text.is_undefined() {
        return Vec::new();
    }
    let text = Uint8Array::new(&text).to_vec();
    let lines = text.split(|&byte| byte == b'\n');
    let lines = lines.filter_map(|line| serde_json::from_slice(line).ok());
    lines.collect()
}
