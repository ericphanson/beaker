//! The work in a browser. The page runs the model in a web worker, but decoding, sharpness and tiles run on the page's
//! own thread, which cannot draw meanwhile. They take turns with drawing, one photo or tile at a time.

use std::cell::RefCell;
use std::collections::HashMap;
use std::future::{poll_fn, Future};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::Ordering;
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;
use std::task::Poll;

use anyhow::{anyhow, Result};
use beaker::detector::{self, Detector};
use beaker::geometry::PixelRect;
use beaker::models::{self, Role};
use beaker::photo::{self, is_photo, Found, Photo, Source};
use beaker::record::Record;
use beaker::session::{Answer, Device, Engine, Model, ModelRun};
use beaker::watch::Event;
use js_sys::{Array, Float32Array, Function, Promise, Uint8Array, Uint8ClampedArray};
use ndarray::{ArrayD, IxDyn};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::{spawn_local, JsFuture};

use super::{
    keep_copy, tile_from_copy, tile_from_photo, Full, Handle, Known, News, Options, Post, Queue,
    Stop, Target, Want, LEVELS, SCREEN,
};
use crate::collection::Fate;
use crate::kept::{id, Diary, Entry, Kept};
use crate::view::Pick;
use crate::web;

fn failed(error: JsValue) -> anyhow::Error {
    anyhow!("{error:?}")
}

struct Page;

impl Engine for Page {
    fn infer(
        &self,
        inputs: Vec<ArrayD<f32>>,
    ) -> Pin<Box<dyn Future<Output = Result<Answer>> + '_>> {
        Box::pin(async move {
            let side = inputs[0].shape()[3];
            let input = Float32Array::from(inputs[0].as_slice().expect("the input is contiguous"));
            let outputs = web::detect(input, side).await.map_err(failed)?;
            // The outputs of `page.js`. The habitat is about the whole photo.
            let sizes = [4, 4, 2, 6, 10];
            let outputs = Array::from(&outputs)
                .into_iter()
                .zip(sizes)
                .map(|(output, size)| {
                    let data = Float32Array::new(&output).to_vec();
                    let shape = match size {
                        10 => IxDyn(&[1, size]),
                        _ => IxDyn(&[1, data.len() / size, size]),
                    };
                    Ok(ArrayD::from_shape_vec(shape, data)?)
                });
            outputs.collect()
        })
    }
}

/// Downloads the model, if it is not kept in the browser, and opens it.
async fn open_detector(post: &Post) -> Result<Detector> {
    let role = Role::Detect;
    let told = post.clone();
    let tell = Closure::<dyn Fn(f64, f64)>::new(move |done: f64, all: f64| {
        let total = Some(all as u64).filter(|all| *all > 0);
        let done = done as u64;
        told.send(News::Doing(Event::Downloading { role, done, total }));
    });
    let file = web::detector(tell.as_ref().unchecked_ref()).await;
    let file = Uint8Array::new(&file.map_err(failed)?).to_vec();
    let run = ModelRun {
        name: "the bird detector".into(),
        md5: String::new(),
        device: Device::Cpu,
        load_seconds: 0.0,
    };
    Detector::new(Model::new(&file, run, Box::new(Page))?)
}

async fn photo_at(path: &Path) -> Result<Photo> {
    let bytes = web::read(&path.to_string_lossy()).await.map_err(failed)?;
    photo::decode(&Uint8Array::new(&bytes).to_vec(), path)
}

/// Lets the browser draw and handle events.
async fn breathe() {
    let soon = Promise::new(&mut |resolve: Function, _| {
        if let Some(window) = web_sys::window() {
            let _ = window.set_timeout_with_callback(&resolve);
        }
    });
    let _ = JsFuture::from(soon).await;
}

/// The models that work in a browser.
pub const ROLES: [Role; 1] = [Role::Detect];
/// A phone may be on mobile data.
pub const ASKS: bool = true;
pub const HAS_EXAMPLES: bool = true;
/// Photos that are opened are added to the owner's others.
pub const ADDS: bool = true;

pub fn can_pick_folders() -> bool {
    web::can_pick_folders()
}

pub fn missing(role: Role) -> Option<u64> {
    let is_missing = role == Role::Detect && !web::has_detector();
    is_missing.then(|| models::default_model(role).bytes)
}

thread_local! {
    /// What is known about the owner's photos as long as the page is open: by their paths, what beaker found, and what
    /// the owner decided.
    static KNOWN: RefCell<HashMap<PathBuf, Record>> = RefCell::default();
    static ENTRIES: RefCell<HashMap<PathBuf, Entry>> = RefCell::default();
}

pub fn open(
    paths: Vec<PathBuf>,
    options: Options,
    kept: Arc<Kept>,
    _: Arc<Diary>,
    post: Post,
) -> Handle {
    let (photos, others): (Vec<_>, Vec<_>) = paths.into_iter().partition(|path| is_photo(path));
    let photos = photos.into_iter().map(|path| Source {
        relative: path.file_name().unwrap_or_default().into(),
        path,
    });
    let problems = others.into_iter().map(|path| {
        let problem = anyhow!("beaker cannot read files of this kind. Export it as a JPEG");
        (path.display().to_string(), problem)
    });
    let found = Arc::new(Found {
        photos: photos.collect(),
        problems: problems.collect(),
        ..Found::default()
    });
    post.send(News::Found(found.clone()));
    let all = found.photos.iter().enumerate();
    let records = KNOWN.with_borrow(|known| {
        let known = all.filter_map(|(k, photo)| Some((k, known.get(&photo.path)?.clone())));
        Vec::from_iter(known)
    });
    let is_new = |k: &usize| !records.iter().any(|(known, _)| known == k);
    let new = Vec::from_iter((0..found.photos.len()).filter(is_new));
    post.send(News::Known(Known {
        records,
        diary: ENTRIES.with_borrow(Clone::clone),
        ..Known::default()
    }));
    if missing(Role::Detect).is_none() || new.is_empty() {
        return analyze(found, new, options, kept, post);
    }
    // The photos can be seen before the model is there.
    let stop = Stop::default();
    let handle = Handle(stop.clone());
    spawn_local(async move {
        for index in new {
            breathe().await;
            if stop.load(Ordering::Relaxed) {
                break;
            }
            let source = &found.photos[index];
            if let Ok(photo) = photo_at(&source.path).await {
                let mut record = Record::new(source);
                record.note(&photo);
                post.send(News::Read(index, record));
            }
        }
        post.send(News::Ended(Ok(())));
    });
    handle
}

pub fn analyze(
    found: Arc<Found>,
    photos: Vec<usize>,
    options: Options,
    kept: Arc<Kept>,
    post: Post,
) -> Handle {
    let stop = Stop::default();
    let handle = Handle(stop.clone());
    spawn_local(async move {
        if photos.is_empty() {
            return post.send(News::Ended(Ok(())));
        }
        web::stay_awake(true).await;
        let role = Role::Detect;
        post.send(News::Doing(Event::Opening { role }));
        let detector = match open_detector(&post).await {
            Ok(detector) => detector,
            Err(error) => return post.send(News::Ended(Err(format!("{error:#}")))),
        };
        post.send(News::Doing(Event::Opened {
            role,
            device: Device::Cpu,
            seconds: 0.0,
        }));
        if options.names {
            post.send(News::Nameless(
                "Beaker cannot name birds in a browser yet.".into(),
            ));
        }
        let search = detector::Options {
            confidence: options.confidence,
            tiles: options.small_birds,
            close_ups: options.close_ups,
        };
        for index in photos {
            breathe().await;
            if stop.load(Ordering::Relaxed) {
                break;
            }
            let source = &found.photos[index];
            let analyze = async {
                let photo = photo_at(&source.path).await?;
                let mut record = Record::new(source);
                record.note(&photo);
                keep_copy(&id(&source.path), None, LEVELS[0], &kept, &photo.pixels);
                post.send(News::Read(index, record.clone()));
                record.set_detections(detector.find_async(&photo, search).await?);
                anyhow::Ok(record)
            };
            let record = analyze.await.map_err(|error| format!("{error:#}"));
            if let Ok(record) = &record {
                let (path, record) = (source.path.clone(), record.clone());
                KNOWN.with_borrow_mut(|known| known.insert(path, record));
            }
            post.send(News::Analyzed(index, record));
        }
        web::stay_awake(false).await;
        post.send(News::Ended(Ok(())));
    });
    handle
}

/// How many tiles are made at the same time. The browser decodes photos on threads of its own.
const TILES: usize = 4;

pub fn make_tiles(queue: Arc<Queue>, kept: Arc<Kept>, post: Post) {
    for _ in 0..TILES {
        let (queue, kept, post) = (queue.clone(), kept.clone(), post.clone());
        spawn_local(async move {
            while let Some((want, path)) = next(&queue).await {
                let tile = match tile_by_browser(want, &path).await {
                    Some(tile) => Ok(tile),
                    None => tile_by_beaker(want, &path, &kept).await,
                };
                let tile = tile.map_err(|error| format!("{error:#}"));
                post.send(News::Tile(want, tile));
                queue.done(want);
                breathe().await;
            }
        });
    }
}

/// `None` for photos that only beaker can read, such as TIFF and RAW files.
async fn tile_by_browser(want: Want, path: &Path) -> Option<egui::ColorImage> {
    let part = want.part.unwrap_or(PixelRect {
        x: 0,
        y: 0,
        width: 0,
        height: 0,
    });
    let (path, width, height) = (path.to_string_lossy(), want.width, want.height);
    let tile = web::tile(
        &path,
        part.x,
        part.y,
        part.width,
        part.height,
        width,
        height,
    );
    let pixels = Uint8ClampedArray::new(&tile.await.ok()?).to_vec();
    let size = [width as usize, height as usize];
    // They have no transparent parts.
    (pixels.len() == 4 * size[0] * size[1])
        .then(|| egui::ColorImage::from_rgba_premultiplied(size, &pixels))
}

async fn tile_by_beaker(want: Want, path: &Path, kept: &Kept) -> Result<egui::ColorImage> {
    let id = id(path);
    if let Some(tile) = tile_from_copy(want, &id, kept) {
        return Ok(tile);
    }
    let photo = photo_at(path).await?;
    tile_from_photo(want, &id, kept, &photo.pixels)
}

/// Waits for the next picture to make. Returns `None` once the queue is closed.
async fn next(queue: &Queue) -> Option<(Want, PathBuf)> {
    poll_fn(|context| {
        let mut list = queue.list();
        if list.is_closed {
            return Poll::Ready(None);
        }
        let next = Queue::try_next(&mut list);
        if next.is_none() {
            list.waiting.push(context.waker().clone());
            return Poll::Pending;
        }
        Poll::Ready(next)
    })
    .await
}

pub fn read(photo: usize, path: PathBuf, post: Post) {
    spawn_local(async move {
        let full = photo_at(&path).await.map(|photo| {
            let screen = post.picture(&photo.pixels, SCREEN);
            Arc::new(Full { photo, screen })
        });
        post.send(News::Full(
            photo,
            full.map_err(|error| format!("{error:#}")),
        ));
    });
}

/// Nothing is kept in a browser yet, so decisions last as long as the page is open.
pub fn keep(_: Arc<Diary>, entries: Vec<Entry>, _: Post) {
    ENTRIES.with_borrow_mut(|known| {
        for entry in entries {
            known.insert(entry.photo.clone(), entry);
        }
    });
}

pub fn save(_: Vec<Source>, _: Vec<Fate>, _: Target, post: Post) -> Handle {
    post.send(News::Saved(Err(
        "Beaker cannot save files in a browser yet.".into(),
    )));
    Handle(Stop::default())
}

/// The page's file dialog. Browsers cannot ask where to save, so `Target` opens the one for folders.
pub fn ask(ctx: &egui::Context, pick: Pick, _: Option<PathBuf>) -> Receiver<Vec<PathBuf>> {
    let (answer, dialog) = channel();
    let ctx = ctx.clone();
    spawn_local(async move {
        let paths = web::pick(pick != Pick::Files).await;
        let paths = Array::from(&paths.unwrap_or_default());
        let paths = paths.iter().filter_map(|path| path.as_string());
        let _ = answer.send(paths.map(PathBuf::from).collect());
        ctx.request_repaint();
    });
    dialog
}
