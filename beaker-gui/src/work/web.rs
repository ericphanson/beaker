//! The work in a browser. A web worker does all of it, so that the page can always draw. The worker has a program of its
//! own (see `worker`), and `web/page.js` starts it. This side sends it `Order`s and turns its answers into `News`.
//!
//! The page's program is downloaded first. On a slow connection, the one for the workers arrives some seconds later, and
//! orders wait for it. Until then, the page makes the tiles of the examples itself: see `Page::make_tiles`.
//!
//! The worker can be replaced at any time: when it has run out of memory, or because it holds memory that a phone needs.
//! So this side remembers what has not been answered yet, and `resume` asks the new worker for it.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver};
use std::sync::{Arc, Mutex};

use anyhow::anyhow;
use beaker::animation::scene::Stage;
use beaker::collage::joints::Joints;
use beaker::collage::{About, Rect as Area};
use beaker::models::{self, Role};
use beaker::photo::{is_photo, Found, Glance, Source};
use beaker::record::Record;
use beaker::session::{self, Device};
use beaker::watch::Event;
use egui::{pos2, vec2, Color32, ColorImage, Rect, TextureHandle, TextureOptions};
use image::{RgbImage, RgbaImage};
use js_sys::{Array, Uint8Array};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::{future_to_promise, spawn_local, JsFuture};

use super::cuts::{failed, Survey, Wants};
use super::{Excerpt, Job, Known, News, Options, Post, Program, Saved, Want};
use crate::collage::cutouts::{self, Cutout, NoCutout};
use crate::collage::{Closeness, Detail};
use crate::examples;
use crate::kept::{Diary, Entry, Kept};
use crate::outline::{self, Traced};
use crate::save::{Plan, Shot};
use crate::view::Pick;
use crate::web;
pub use crate::web::{is_costly, is_fast};

pub mod worker;

/// The models that work in a browser.
const ROLES: [Role; 3] = [Role::Detect, Role::Identify, Role::Quality];
/// A phone may be on mobile data.
pub const ASKS: bool = true;
pub const HAS_EXAMPLES: bool = true;
/// Photos that are opened are added to the owner's others.
pub const ADDS: bool = true;
/// How many tiles the page makes at a time. Downloading them takes the most time.
const MOST_TILES: usize = 6;

/// `[collection, order]` goes to the worker, and `[collection, answer]` comes back. Answers about photos that are no longer
/// open are ignored.
#[derive(Clone, Serialize, Deserialize)]
enum Order {
    /// Tells what is known about these photos, and analyzes those that are not finished if `may_download`, or if no model
    /// has to be downloaded for it. `failed` are not tried again.
    Open {
        paths: Vec<PathBuf>,
        options: Options,
        failed: Vec<usize>,
        may_download: bool,
        /// Whether the page has not heard yet what is known about the photos.
        is_first: bool,
        run: u32,
    },
    /// Stops the work of an `Open`, unless there was another one since.
    Stop(u32),
    /// Downloads these models, or stops that.
    Fetch(Option<(Options, Vec<Role>)>),
    /// Downloads the smaller versions of all examples before the next `Fetch`.
    LookAhead,
    /// Replaces the list of tiles, most urgent last. `seen` are the photos on the screen.
    Tiles {
        wants: Vec<(Want, PathBuf)>,
        seen: Vec<usize>,
    },
    /// The whole photo, so that its longest side has this many pixels.
    Full(usize, PathBuf, u32),
    Block(usize, PathBuf, [u32; 2]),
    /// Replaces the list of birds to cut out. An empty one stops the work.
    Cut {
        wants: Wants,
        options: Options,
    },
    /// Makes files of photos, instead of those that are being made.
    Save {
        plan: Plan,
        shots: Vec<Shot>,
        options: Options,
    },
    StopSaving,
    Excerpt(Excerpt),
}

#[derive(Serialize, Deserialize)]
enum Answer {
    Known(
        Vec<(usize, Record)>,
        HashMap<PathBuf, Entry>,
        HashSet<usize>,
    ),
    Doing(Event),
    Glanced(Vec<(usize, Glance)>),
    Read(usize, Record),
    Analyzed(usize, Result<Record, String>),
    Nameless(String),
    Ended(Result<(), String>),
    /// A model is being downloaded for later.
    Fetching(Event),
    /// It has been downloaded, or was here.
    Here(Role),
    /// Nothing is downloaded any more.
    Fetched(Result<(), String>),
    /// Pixels come beside the text.
    Tile(Want, Result<(), String>),
    /// The size of the photo and that of the picture.
    Full(usize, Result<([u32; 2], [usize; 2]), String>),
    Block(usize, [u32; 2], [usize; 2]),
    /// What is known about a bird, the size of its picture, and whether that is only round.
    Cut(u32, Result<(Box<About>, [u32; 2], bool), NoCutout>),
    Traced(u32, Result<Traced, String>),
    Joints(u32, Option<Box<Joints>>),
    Surveyed(Survey, Result<Stage, String>),
    Cutting(Event),
    Saving(Event),
    Saved(Result<Saved, String>),
    /// The area of a part of a photo, and its size in pixels.
    Excerpt(u32, Closeness, Result<(Area, [u32; 2]), String>),
}

/// The state of this side.
#[derive(Default)]
struct Page {
    /// Which photos are open: goes up whenever others are opened.
    collection: u32,
    post: Option<Post>,
    /// The number of the last `Open`.
    run: u32,
    /// What a new worker has to hear again.
    open: Option<Order>,
    fetch: Option<Order>,
    tiles: Option<Order>,
    unanswered: Vec<Order>,
    /// The birds about which the worker has not told everything yet.
    cuts: Option<Order>,
    /// Whether the last `Open` has ended.
    is_idle: bool,
    /// The models that have to be downloaded for each device. The GPU and the CPU need different files.
    missing: Vec<(Device, Role, u64)>,
    own: Own,
    /// Whether the worker has its program.
    has_program: bool,
    /// The tiles that the page has tried to make, and how many it is making.
    tried: HashSet<Want>,
    making: usize,
}

/// What is stored in this browser.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct Own {
    /// The owner's photos.
    pub paths: Vec<PathBuf>,
    /// Of the photos, small pictures, results and decisions. The models are not among them.
    pub bytes: u64,
    /// How many photos were too large for the room that the browser gives. They have to be added again to be seen in full.
    pub without_original: usize,
}

thread_local! {
    static PAGE: RefCell<Page> = RefCell::default();
}

fn with<T>(act: impl FnOnce(&mut Page) -> T) -> T {
    PAGE.with_borrow_mut(act)
}

impl Page {
    fn send(&self, order: &Order) {
        let text = serde_json::to_string(&(self.collection, order));
        web::order(&text.expect("orders can be written as JSON"));
    }

    fn news(&self, news: News) {
        if let Some(post) = &self.post {
            post.send(news);
        }
    }

    fn open(&mut self, order: Order) {
        self.is_idle = false;
        self.send(&order);
        self.open = Some(order);
    }

    fn ask(&mut self, order: Order) {
        self.send(&order);
        self.unanswered.push(order);
    }

    /// What the worker has not done yet for the open page.
    fn wants(&mut self) -> Option<&mut Wants> {
        match &mut self.cuts {
            Some(Order::Cut { wants, .. }) => Some(wants),
            _ => None,
        }
    }

    /// A model has been downloaded, as this answer says.
    fn is_here(&mut self, role: Role, answer: &Answer) {
        let orders = match answer {
            Answer::Here(_) => [&self.fetch, &self.open, &self.cuts],
            Answer::Cutting(_) => [&self.cuts, &self.open, &self.fetch],
            _ => [&self.open, &self.fetch, &self.cuts],
        };
        let device = orders.into_iter().flatten().find_map(|order| match order {
            Order::Fetch(Some((options, _)))
            | Order::Cut { options, .. }
            | Order::Open { options, .. } => Some(options.device),
            _ => None,
        });
        // Without a GPU it is the same file for both devices, and then it has the same size.
        if let Some(here) = device.and_then(|device| self.missing(role, device)) {
            self.missing
                .retain(|&(_, other, bytes)| (other, bytes) != (role, here));
        }
    }

    fn missing(&self, role: Role, device: Device) -> Option<u64> {
        let mut all = self.missing.iter();
        all.find_map(|&(on, other, bytes)| ((on, other) == (device, role)).then_some(bytes))
    }

    fn is_answered(&mut self, is_it: impl Fn(&Order) -> bool) {
        self.unanswered.retain(|order| !is_it(order));
    }

    /// Makes thumbnails of the examples with the browser's own decoder until the worker has its program. If one fails, the
    /// worker makes it later.
    fn make_tiles(&mut self) {
        // Only the worker can read the owner's photos.
        let (Some(Order::Tiles { wants, .. }), None) = (&self.tiles, &self.open) else {
            return;
        };
        let most = if self.has_program { 0 } else { MOST_TILES };
        for (want, path) in wants.iter().rev() {
            let Some(example) = examples::at(path).filter(|_| self.making < most) else {
                return;
            };
            if !self.tried.insert(*want) {
                continue;
            }
            self.making += 1;
            let (path, part) = match examples::is_small_enough(want) {
                true => (example.small_path(), want.part.map(examples::small_part)),
                false => (example.path(), want.part),
            };
            let part = part.map(|part| vec![part.x, part.y, part.width, part.height]);
            let (want, collection) = (*want, self.collection);
            spawn_local(async move {
                let pixels =
                    web::tile(&path, part.unwrap_or_default(), want.width, want.height).await;
                with(|page| {
                    page.making -= 1;
                    if let (Ok(pixels), true) = (pixels, page.collection == collection) {
                        let size = [want.width as usize, want.height as usize];
                        let picture = picture(size, Some(&Uint8Array::from(pixels)));
                        page.news(News::Tile(want, Ok(picture)));
                    }
                    page.make_tiles();
                });
            });
        }
    }
}

/// Copied once and without looking at each pixel, because this may happen in the middle of a scroll. Photos have no
/// transparent parts.
fn picture(size: [usize; 2], pixels: Option<&Uint8Array>) -> ColorImage {
    let mut all = vec![Color32::BLACK; size[0] * size[1]];
    if let Some(pixels) = pixels {
        pixels.copy_to(bytemuck::cast_slice_mut(&mut all));
    }
    ColorImage::new(size, all)
}

/// Finds out what is stored, before the program starts.
pub async fn look() {
    let own = web::own().await;
    let missing = missing_models().await;
    with(|page| {
        page.own = serde_json::from_str(&own.as_string().unwrap_or_default()).unwrap_or_default();
        page.missing = missing;
    });
}

fn session_options(device: Device) -> session::Options {
    session::Options {
        device,
        models: web::models(),
        runtime: web::runtime(),
    }
}

async fn missing_models() -> Vec<(Device, Role, u64)> {
    let mut asked = Vec::new();
    for device in [Device::Auto, Device::Cpu] {
        for role in [&ROLES[..], &[Role::Cutout, Role::Joints, Role::Surfaces]].concat() {
            let bytes = async move {
                let bytes = session::missing(role, &session_options(device)).await;
                Ok(bytes.map(|bytes| bytes as f64).into())
            };
            // This starts at once, because each can wait a second for the list of files
            asked.push((device, role, future_to_promise(bytes)));
        }
    }
    let mut missing = Vec::new();
    for (device, role, bytes) in asked {
        let bytes = JsFuture::from(bytes).await.ok();
        let bytes = bytes.and_then(|bytes| bytes.as_f64());
        missing.extend(bytes.map(|bytes| (device, role, bytes as u64)));
    }
    missing
}

/// Tells that the worker has done what it can without a download. The models that were here can be gone: a browser without
/// storage keeps none, and another version of the site replaces them.
async fn end(collection: u32, run: u32, result: Result<(), String>) {
    let missing = missing_models().await;
    with(|page| {
        if (page.collection, page.run) == (collection, run) {
            page.missing = missing;
            page.news(News::Ended(result));
        }
    });
}

/// The owner's photos in this browser, and how much room they take.
pub fn own() -> Own {
    with(|page| page.own.clone())
}

/// Deletes the owner's photos and everything about them from this browser, except for `new` ones that were just chosen. The
/// models stay.
pub fn remove_own(new: &[PathBuf]) {
    with(|page| {
        page.own = Own::default();
        page.open = None;
    });
    let new = new.iter().map(|path| path.to_string_lossy().into_owned());
    web::remove_own(new.collect());
}

/// Deletes everything but the settings from this browser, also the models, and loads the page again.
pub fn start_anew(post: Post) {
    spawn_local(async move {
        if !web::start_anew().await.is_truthy() {
            let problem = "Another tab uses beaker's files. Close it and try again";
            post.send(News::Trouble(problem.into()));
        }
    });
}

pub fn can_pick_folders() -> bool {
    web::can_pick_folders()
}

/// How many bytes of this file have to be downloaded.
pub fn missing(role: Role, options: &Options) -> Option<u64> {
    with(|page| page.missing(role, options.device))
}

/// Downloads models one after the other, while somebody still looks at something else. Photos that are opened meanwhile
/// wait for them.
pub fn fetch(options: Options, models: Vec<Role>) {
    with(|page| {
        let order = Order::Fetch(Some((options, models)));
        page.send(&order);
        page.fetch = Some(order);
    });
}

/// Downloads the smaller versions of all examples before the models, so that no tile has to share the connection with them.
pub fn look_ahead() {
    with(|page| page.send(&Order::LookAhead));
}

/// What has arrived stays, and the next download goes on from there.
pub fn stop_fetching() {
    with(|page| {
        page.fetch = None;
        page.send(&Order::Fetch(None));
    });
}

/// Describes the model that would be used, for `Line`.
pub fn model_name(role: Role) -> String {
    models::default_model(role).md5.into()
}

/// Work goes on until it is done or this is dropped.
pub enum Handle {
    Run(u32),
    Saving,
}

impl Drop for Handle {
    fn drop(&mut self) {
        with(|page| match self {
            Handle::Run(run) => page.send(&Order::Stop(*run)),
            Handle::Saving => {
                let is_it = |order: &Order| matches!(order, Order::Save { .. });
                if page.unanswered.iter().any(is_it) {
                    page.is_answered(is_it);
                    page.send(&Order::StopSaving);
                }
            }
        });
    }
}

/// What is wanted now, for the worker.
pub struct Cutting(Options);

impl Cutting {
    pub fn start(options: Options, _: Arc<Kept>, _: Post) -> Self {
        Self(options)
    }

    pub fn replace(&self, wants: Wants) {
        with(|page| {
            let options = self.0.clone();
            let order = Order::Cut { wants, options };
            page.send(&order);
            page.cuts = Some(order);
        });
    }
}

/// Gives a finished file to the owner: with the share sheet of a phone, or as a download.
pub fn give(name: String, mime: &'static str, bytes: Vec<u8>, is_shared: bool, _: Post) {
    if is_shared {
        web::share(&name, mime, &bytes);
    } else {
        web::download(&name, mime, &bytes);
    }
}

/// Keeps the page visible, because browsers stop those that are not.
fn stay_awake(is_wanted: bool) {
    spawn_local(web::stay_awake(is_wanted));
}

fn begin(paths: Vec<PathBuf>, options: Options, is_first: bool, may_download: bool) -> Handle {
    with(|page| {
        page.run += 1;
        let run = page.run;
        page.open(Order::Open {
            paths,
            options,
            failed: Vec::new(),
            may_download,
            is_first,
            run,
        });
        Handle::Run(run)
    })
}

/// Shows the photos with everything that is known about them, and analyzes the others if the models are here or may be
/// downloaded. Otherwise it only looks at them, so that they can be seen before somebody agrees to the download.
pub fn open(
    paths: Vec<PathBuf>,
    options: Options,
    may_download: bool,
    _: Arc<Kept>,
    _: Arc<Diary>,
    post: Post,
) -> Handle {
    let (photos, others): (Vec<_>, Vec<_>) = paths.into_iter().partition(|path| is_photo(path));
    let problems = others.into_iter().map(|path| {
        let problem = anyhow!("beaker cannot read files of this kind. Export it as a JPEG");
        (path.display().to_string(), problem)
    });
    let sources = photos.iter().map(|path| Source {
        relative: path.file_name().unwrap_or_default().into(),
        path: path.clone(),
    });
    post.send(News::Found(Arc::new(Found {
        photos: sources.collect(),
        problems: problems.collect(),
        ..Found::default()
    })));
    stay_awake(true);
    begin(photos, options, true, may_download)
}

/// Goes on with all photos that are not finished. The first time, this downloads the models.
pub fn analyze(
    found: Arc<Found>,
    _: Vec<usize>,
    options: Options,
    _: Arc<Kept>,
    _: Post,
) -> Handle {
    stay_awake(true);
    let paths = found.photos.iter().map(|photo| photo.path.clone());
    begin(paths.collect(), options, false, true)
}

/// The pictures that are wanted now, for the worker.
#[derive(Default)]
pub struct Queue;

impl Queue {
    pub fn replace(&self, wants: Vec<(Want, PathBuf)>, seen: &[usize]) {
        with(|page| {
            let seen = seen.to_vec();
            let order = Order::Tiles { wants, seen };
            if page.has_program {
                page.send(&order);
            }
            page.tiles = Some(order);
            page.make_tiles();
        });
    }

    pub fn close(&self) {}
}

/// Everything after this is about other photos.
pub fn make_tiles(_: Arc<Queue>, _: Arc<Kept>, post: Post) {
    with(|page| {
        page.collection += 1;
        page.post = Some(post);
        (page.open, page.tiles, page.cuts) = (None, None, None);
        page.unanswered.clear();
        page.tried.clear();
    });
}

/// A photo of which the worker has the pixels.
pub struct Full {
    /// Width and height.
    pub size: [u32; 2],
    /// The whole photo, as large as the screen.
    pub screen: TextureHandle,
    photo: usize,
    path: PathBuf,
    blocks: Mutex<Blocks>,
}

/// The parts of a photo at 100% that were in view lately, by their column and row. `None` while the worker cuts them out.
#[derive(Default)]
struct Blocks {
    textures: HashMap<[u32; 2], (f64, Option<TextureHandle>)>,
}

/// The sides of a block, in pixels.
const BLOCK: u32 = 512;
/// A screen of a phone has up to 28.
const MOST_BLOCKS: usize = 80;

impl Full {
    /// Textures for a part of the photo at 100%, and their places in it. The others follow.
    pub fn close(&self, ctx: &egui::Context, part: Rect) -> Vec<(TextureHandle, Rect)> {
        let now = ctx.input(|input| input.time);
        let mut blocks = self.blocks.lock().expect("nothing panics with it");
        let block = |at: f32| (at.max(0.0) / BLOCK as f32) as u32;
        let last = |at: f32| block((at - 1.0).max(0.0));
        let mut there = Vec::new();
        for row in block(part.min.y)..=last(part.max.y) {
            for column in block(part.min.x)..=last(part.max.x) {
                let known = blocks.textures.entry([column, row]).or_insert_with(|| {
                    let order = Order::Block(self.photo, self.path.clone(), [column, row]);
                    with(|page| page.ask(order));
                    (now, None)
                });
                known.0 = now;
                if let Some(texture) = &known.1 {
                    let corner = pos2((column * BLOCK) as f32, (row * BLOCK) as f32);
                    let [width, height] = texture.resolution().map(|side| side as f32);
                    there.push((
                        texture.clone(),
                        Rect::from_min_size(corner, vec2(width, height)),
                    ));
                }
            }
        }
        if blocks.textures.len() > MOST_BLOCKS {
            blocks
                .textures
                .retain(|_, (used, texture)| *used == now || texture.is_none());
        }
        there
    }

    pub fn take(&self, ctx: &egui::Context, block: [u32; 2], pixels: ColorImage) {
        let texture = ctx.load_texture("pixels", pixels, TextureOptions::NEAREST);
        let mut blocks = self.blocks.lock().expect("nothing panics with it");
        if let Some(known) = blocks.textures.get_mut(&block) {
            known.1 = Some(texture);
        }
    }
}

/// Reads parts of a photo.
pub fn excerpt(excerpt: Excerpt, _: Post) {
    with(|page| page.ask(Order::Excerpt(excerpt)));
}

/// Reads one photo.
pub fn read(photo: usize, path: PathBuf, post: Post) {
    let (screen, most) = post.ctx.input(|input| {
        let screen = input.viewport_rect().size() * input.pixels_per_point;
        (screen.max_elem() as u32, input.max_texture_side as u32)
    });
    let side = screen.clamp(1024, 4096).min(most);
    with(|page| page.ask(Order::Full(photo, path, side)));
}

/// Takes an answer of the worker.
#[cfg_attr(not(feature = "workers"), wasm_bindgen)]
pub fn hear(text: &str, pixels: Option<Uint8Array>) {
    let Ok((collection, answer)) = serde_json::from_str::<(u32, Answer)>(text) else {
        log(&format!(
            "beaker does not understand its worker: {text:.200}"
        ));
        return;
    };
    let picture = |size| picture(size, pixels.as_ref());
    // Whatever is downloaded stays, also if other photos are open by now.
    if let Answer::Here(role)
    | Answer::Doing(Event::Opened { role, .. })
    | Answer::Cutting(Event::Opened { role, .. }) = &answer
    {
        with(|page| page.is_here(*role, &answer));
    }
    with(|page| {
        // Models do not belong to the photos that were open.
        let is_model = matches!(
            answer,
            Answer::Fetching(_) | Answer::Here(_) | Answer::Fetched(_)
        );
        if collection != page.collection && !is_model || is_model && page.fetch.is_none() {
            return;
        }
        let news = match answer {
            Answer::Known(records, diary, outdated) => {
                if let Some(Order::Open { is_first, .. }) = &mut page.open {
                    *is_first = false;
                }
                News::Known(Known {
                    records,
                    outdated,
                    diary,
                    ..Known::default()
                })
            }
            Answer::Doing(event) | Answer::Fetching(event) => News::Doing(event),
            Answer::Here(role) => News::Here(role),
            Answer::Fetched(result) => {
                page.fetch = None;
                News::Fetched(result)
            }
            Answer::Glanced(all) => News::Glanced(all),
            Answer::Read(photo, record) => News::Read(photo, record),
            Answer::Analyzed(photo, record) => {
                if let (Some(Order::Open { failed, .. }), Err(_)) = (&mut page.open, &record) {
                    failed.push(photo);
                }
                News::Analyzed(photo, record)
            }
            Answer::Nameless(problem) => News::Nameless(problem),
            Answer::Ended(result) => {
                page.is_idle = true;
                stay_awake(false);
                if let Some(Order::Open {
                    may_download: false,
                    ..
                }) = page.open
                {
                    spawn_local(end(page.collection, page.run, result));
                    return;
                }
                News::Ended(result)
            }
            Answer::Tile(want, result) => News::Tile(
                want,
                result.map(|()| picture([want.width as usize, want.height as usize])),
            ),
            Answer::Full(photo, result) => {
                let is_it = |order: &Order| matches!(order, Order::Full(i, ..) if *i == photo);
                let order = page.unanswered.iter().find(|order| is_it(order)).cloned();
                page.is_answered(is_it);
                let (Some(Order::Full(_, path, _)), Some(post)) = (order, &page.post) else {
                    return;
                };
                let full = result.map(|(size, screen)| {
                    let (screen, options) = (picture(screen), TextureOptions::LINEAR);
                    Arc::new(Full {
                        size,
                        screen: post.ctx.load_texture("photo", screen, options),
                        photo,
                        path,
                        blocks: Mutex::default(),
                    })
                });
                News::Full(photo, full)
            }
            Answer::Saving(event) => {
                // The worker hears later that it should stop.
                let is_it = |order: &Order| matches!(order, Order::Save { .. });
                if !page.unanswered.iter().any(is_it) {
                    return;
                }
                News::Saving(event)
            }
            Answer::Saved(saved) => {
                page.is_answered(|order| matches!(order, Order::Save { .. }));
                News::Saved(saved)
            }
            Answer::Block(photo, block, size) => {
                page.is_answered(
                    |order| matches!(order, Order::Block(i, _, at) if (*i, *at) == (photo, block)),
                );
                News::Block(photo, block, picture(size))
            }
            Answer::Cut(number, result) => {
                if let Some(wants) = page.wants() {
                    let is_round = result.as_ref().is_ok_and(|(.., is_round)| *is_round);
                    cutouts::note(&mut wants.cuts, number, is_round);
                }
                let cutout = result.and_then(|(about, [width, height], is_round)| {
                    let pixels = pixels.as_ref().map(Uint8Array::to_vec).unwrap_or_default();
                    let pixels = RgbaImage::from_raw(width, height, pixels);
                    let incomplete = || NoCutout::Model("the picture is incomplete".into());
                    let pixels = pixels.ok_or_else(incomplete)?;
                    Ok(Box::new(Cutout {
                        pixels,
                        about: *about,
                        is_round,
                    }))
                });
                News::Cut(number, cutout)
            }
            Answer::Traced(number, traced) => {
                if let Some(wants) = page.wants() {
                    outline::note(&mut wants.cuts, number, &traced);
                }
                News::Traced(number, traced)
            }
            Answer::Joints(number, joints) => {
                if let Some(wants) = page.wants() {
                    wants.cuts.retain(|cut| cut.number != number);
                }
                News::Joints(number, joints)
            }
            Answer::Surveyed(survey, found) => {
                if let Some(wants) = page.wants() {
                    wants.surveys.retain(|own| *own != survey);
                }
                News::Surveyed(survey, found)
            }
            Answer::Excerpt(bird, closeness, result) => {
                page.unanswered.retain_mut(|order| match order {
                    Order::Excerpt(excerpt) if excerpt.bird == bird => {
                        excerpt.parts.retain(|part| part.0 != closeness);
                        !excerpt.parts.is_empty()
                    }
                    _ => true,
                });
                let detail = result.and_then(|(area, [width, height])| {
                    let pixels = pixels.as_ref().map(Uint8Array::to_vec).unwrap_or_default();
                    let pixels = RgbImage::from_raw(width, height, pixels);
                    let pixels = pixels.ok_or("the picture is incomplete")?;
                    Ok(Detail { pixels, area })
                });
                News::Excerpt(bird, closeness, detail)
            }
            Answer::Cutting(event) => News::Cutting(event),
        };
        page.news(news);
    });
}

/// Hears how much is stored, as JSON for `Own`.
#[cfg_attr(not(feature = "workers"), wasm_bindgen)]
pub fn hear_own(text: &str) {
    with(|page| {
        if let (Ok(own), Some(post)) = (serde_json::from_str(text), &page.post) {
            page.own = own;
            post.ctx.request_repaint();
        }
    });
}

/// Tells a new worker what the last one has not done.
#[cfg_attr(not(feature = "workers"), wasm_bindgen)]
pub fn resume() {
    with(|page| {
        // Finished photos cost nothing, so this only goes on with the others.
        let open = page.open.iter().filter(|_| !page.is_idle);
        // Photos wait for the models that are on their way, so these are first.
        let work = page.fetch.iter().chain(open).chain(&page.tiles);
        for order in work.chain(&page.unanswered).chain(&page.cuts) {
            page.send(order);
        }
    });
}

/// The worker's program has arrived, so the worker makes all tiles from now on.
#[cfg_attr(not(feature = "workers"), wasm_bindgen)]
pub fn has_program() {
    with(|page| {
        page.has_program = true;
        page.tiles.iter().for_each(|order| page.send(order));
    });
}

/// The download of the workers' program, until it is complete.
pub fn program() -> Option<Program> {
    serde_json::from_str(&web::program()?).ok()
}

/// Somebody has shared the files, and not closed the share sheet.
#[cfg_attr(not(feature = "workers"), wasm_bindgen)]
pub fn shared() {
    with(|page| page.news(News::Shared));
}

/// The worker fails again and again.
#[cfg_attr(not(feature = "workers"), wasm_bindgen)]
pub fn give_up(problem: &str) {
    with(|page| {
        page.is_idle = true;
        let problem = format!("This browser stopped beaker: {problem}");
        if let Some(Order::Cut { wants, .. }) = page.cuts.take() {
            for cut in wants.cuts {
                page.news(News::told(cut.number, failed(&cut, &problem)));
            }
            for survey in wants.surveys {
                page.news(News::Surveyed(survey, Err(problem.clone())));
            }
        }
        page.news(News::Ended(Err(problem)));
    });
}

fn log(text: &str) {
    web_sys::console::warn_1(&text.into());
}

/// Adds to the log of what the owner decided. This works while the worker is busy, and before it has started.
pub fn keep(_: Arc<Diary>, entries: Vec<Entry>, _: Post) {
    let lines = entries
        .iter()
        .filter_map(|entry| serde_json::to_string(entry).ok());
    web::append("decisions.jsonl", &Vec::from_iter(lines).join("\n"));
}

/// Makes the files. The page has them when `News::Saved` arrives, and `web::hand_over` gives them to the owner.
pub fn save(job: Job, _: Option<PathBuf>, _: Post) -> Handle {
    let Job {
        plan,
        shots,
        options,
        ..
    } = job;
    with(|page| {
        page.ask(Order::Save {
            plan,
            shots,
            options,
        })
    });
    Handle::Saving
}

/// The page's file dialog. Browsers cannot ask where to save, so `Target` never comes here.
pub fn ask(post: Post, pick: Pick, _: Option<PathBuf>) -> Receiver<Vec<PathBuf>> {
    let (answer, dialog) = channel();
    spawn_local(async move {
        let paths = web::pick(pick != Pick::Files).await;
        let paths = Array::from(&paths.unwrap_or_default());
        let paths = paths.iter().filter_map(|path| path.as_string());
        let _ = answer.send(paths.map(PathBuf::from).collect());
        post.ctx.request_repaint();
    });
    dialog
}
