//! The work in a browser. The page runs the model in a web worker, but decoding, sharpness and tiles run on the page's
//! own thread, which cannot draw meanwhile. They take turns with drawing, one photo or tile at a time.

use std::future::{poll_fn, Future};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::Ordering;
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;
use std::task::Poll;

use anyhow::{anyhow, Result};
use beaker::detector::{self, Detector};
use beaker::models::Role;
use beaker::photo::{self, is_photo, Found, Photo, Source};
use beaker::record::Record;
use beaker::session::{Answer, Device, Engine, Model, ModelRun};
use beaker::watch::Event;
use js_sys::{Array, Float32Array, Function, Promise, Uint8Array};
use ndarray::{ArrayD, IxDyn};
use wasm_bindgen::JsValue;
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
            let sizes = [4, 4, 2];
            let outputs = Array::from(&outputs)
                .into_iter()
                .zip(sizes)
                .map(|(output, size)| {
                    let data = Float32Array::new(&output).to_vec();
                    let shape = IxDyn(&[1, data.len() / size, size]);
                    Ok(ArrayD::from_shape_vec(shape, data)?)
                });
            outputs.collect()
        })
    }
}

async fn open_detector() -> Result<Detector> {
    let file = Uint8Array::new(&web::detector().await.map_err(failed)?).to_vec();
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

pub fn missing(_: Role) -> Option<u64> {
    None
}

pub fn open(
    paths: Vec<PathBuf>,
    options: Options,
    kept: Arc<Kept>,
    _: Arc<Diary>,
    post: Post,
) -> Handle {
    let photos = paths.into_iter().filter(|path| is_photo(path));
    let photos = photos.map(|path| Source {
        relative: path.file_name().unwrap_or_default().into(),
        path,
    });
    let found = Arc::new(Found {
        photos: photos.collect(),
        ..Found::default()
    });
    post.send(News::Found(found.clone()));
    post.send(News::Known(Known::default()));
    let all = (0..found.photos.len()).collect();
    analyze(found, all, options, kept, post)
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
        let role = Role::Detect;
        post.send(News::Doing(Event::Opening { role }));
        let detector = match open_detector().await {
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
            post.send(News::Analyzed(index, record));
        }
        post.send(News::Ended(Ok(())));
    });
    handle
}

pub fn make_tiles(queue: Arc<Queue>, kept: Arc<Kept>, post: Post) {
    spawn_local(async move {
        while let Some((want, path)) = next(&queue).await {
            let tile = async {
                let id = id(&path);
                if let Some(tile) = tile_from_copy(want, &id, &kept) {
                    return Ok(tile);
                }
                let photo = photo_at(&path).await?;
                tile_from_photo(want, &id, &kept, &photo.pixels)
            };
            let tile = tile
                .await
                .map_err(|error: anyhow::Error| format!("{error:#}"));
            post.send(News::Tile(want, tile));
            queue.done(want);
            breathe().await;
        }
    });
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
            list.waiting = Some(context.waker().clone());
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
pub fn keep(_: Arc<Diary>, _: Vec<Entry>, _: Post) {}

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
