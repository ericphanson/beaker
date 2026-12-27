//! The work in a browser. The model runs in a web worker, but decoding and sharpness run on the page's own
//! thread, which cannot draw meanwhile. A real app should move those to the worker, too.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::mpsc::{sync_channel, SyncSender};
use std::sync::Arc;

use anyhow::{anyhow, Result};
use beaker::detector::{self, Detector};
use beaker::models::Role;
use beaker::photo::{self, is_photo, Found, Photo, Source};
use beaker::series::Shot;
use beaker::session::{Model, Options};
use beaker::watch::Watch;
use js_sys::Uint8Array;
use wasm_bindgen::JsValue;
use wasm_bindgen_futures::spawn_local;

use super::{Full, Handle, News, Post, Stop, Target, Unnamed, SCREEN, THUMBNAIL};
use crate::choice::{Fate, Seen};
use crate::web;

fn failed(error: JsValue) -> anyhow::Error {
    anyhow!("{error:?}")
}

async fn open(post: &Post, stop: &Stop) -> Result<Detector> {
    let options = Options {
        models: web::models(),
        runtime: web::runtime(),
        ..Options::default()
    };
    let watch = Watch {
        tell: &|event| post.send(News::Doing(event)),
        stop,
    };
    Detector::new(Model::open(Role::Detect, &options, &watch).await?)
}

async fn photo_at(path: &Path) -> Result<Photo> {
    let bytes = web::read(&path.to_string_lossy()).await.map_err(failed)?;
    photo::decode(&Uint8Array::new(&bytes).to_vec(), path)
}

pub fn missing(_: Role) -> Option<u64> {
    None
}

pub fn find_and_judge(paths: Vec<PathBuf>, post: Post) -> Handle {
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
    judge(found.clone(), (0..found.photos.len()).collect(), post)
}

pub fn judge(found: Arc<Found>, photos: Vec<usize>, post: Post) -> Handle {
    let stop = Stop::default();
    let handle = Handle(stop.clone());
    spawn_local(async move {
        let detector = match open(&post, &stop).await {
            Ok(detector) => detector,
            Err(_) if stop.load(Ordering::Relaxed) => return post.send(News::Ended(Ok(()))),
            Err(error) => return post.send(News::Ended(Err(format!("{error:#}")))),
        };
        for index in photos {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            let path = &found.photos[index].path;
            let judge = async {
                let photo = photo_at(path).await?;
                let mut seen = Seen {
                    shot: Shot::new(path, photo.taken, photo.focal_mm, &[]),
                    birds: None,
                    size: photo.pixels.dimensions().into(),
                    stars: None,
                };
                let thumbnail = post.picture(&photo.pixels, THUMBNAIL);
                post.send(News::Read(index, seen.clone(), thumbnail));
                let options = detector::Options::default();
                let birds = detector.find_async(&photo, options).await?.birds;
                seen.shot = Shot::new(path, photo.taken, photo.focal_mm, &birds);
                seen.birds = Some(birds);
                anyhow::Ok(seen)
            };
            let seen = judge.await.map_err(|error| format!("{error:#}"));
            post.send(News::Judged(index, seen));
        }
        post.send(News::Ended(Ok(())));
    });
    handle
}

pub fn read(i: usize, path: PathBuf, post: Post) {
    spawn_local(async move {
        let full = photo_at(&path).await.map(|photo| {
            let screen = post.picture(&photo.pixels, SCREEN);
            Arc::new(Full { photo, screen })
        });
        post.send(News::Full(i, full.map_err(|error| format!("{error:#}"))));
    });
}

pub fn name(post: Post) -> (SyncSender<Unnamed>, Handle) {
    let nameless = "Beaker does not name birds in a browser yet.";
    post.send(News::Nameless(nameless.into()));
    (sync_channel(1).0, Handle(Stop::default()))
}

pub fn save(_: Vec<Source>, _: Vec<Fate>, _: Target, post: Post) -> Handle {
    let cannot = "Beaker does not save in a browser yet.";
    post.send(News::Saved(Err(cannot.into())));
    Handle(Stop::default())
}
