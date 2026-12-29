//! Makes the files that somebody wants to save. They stay in the browser, which gives them to the page.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{ensure, Context, Result};
use beaker::cutout::Cutter;
use beaker::models::Role;
use beaker::outputs;
use beaker::session::{self, Model};
use beaker::watch::{Event, Watch};
use js_sys::Uint8Array;
use wasm_bindgen::prelude::*;

use super::super::{Answer, Saved};
use super::{answer, breathe, failed, holds, id, photo_at, read_photo, ring, until, web, with};
use crate::save::{Plan, Shot, What};
use crate::work::Options;
use crate::zip::Zip;

#[wasm_bindgen(js_namespace = beaker)]
extern "C" {
    /// Forgets the files that were made before.
    #[wasm_bindgen(js_name = beginFiles)]
    fn begin_files();
    /// Adds a file. `start` comes before it in the archive.
    #[wasm_bindgen(js_name = addFile)]
    fn add_file(name: &str, start: &[u8], bytes: &[u8]);
    /// Adds a photo as it is.
    #[wasm_bindgen(catch, js_name = addOriginal)]
    async fn add_original(name: &str, start: &[u8], path: &str, id: &str) -> Result<(), JsValue>;
    /// Sends all files to the page, also as an archive with this name.
    #[wasm_bindgen(js_name = giveFiles)]
    fn give_files(archive: &str, end: &[u8]);
}

pub async fn save(
    collection: u32,
    plan: Plan,
    shots: Vec<Shot>,
    options: Options,
    stop: &AtomicBool,
) {
    let tell = move |event| answer(collection, &Answer::Saving(event), None);
    let watch = Watch { tell: &tell, stop };
    let saved = make(&plan, &shots, &options, &watch).await;
    holds(None, false);
    if stop.load(Ordering::Relaxed) {
        return;
    }
    with(|state| state.saving = None);
    let saved = saved.map_err(|error| format!("{error:#}"));
    answer(collection, &Answer::Saved(saved), None);
}

async fn make(plan: &Plan, shots: &[Shot], options: &Options, watch: &Watch<'_>) -> Result<Saved> {
    begin_files();
    let mut zip = Zip::default();
    let (mut errors, mut written) = (Vec::new(), Vec::new());
    if let Some((name, bytes)) = plan.sum(shots) {
        add_file(&name, &zip.next(&name, None, &bytes), &bytes);
        written.extend(shots.iter().cloned());
    } else {
        let cutter = match plan.role() {
            Some(role) => Some(open(role, options, watch).await?),
            None => None,
        };
        let all = shots.len();
        for (done, (shot, names)) in shots.iter().zip(plan.names(shots)).enumerate() {
            watch.tell(Event::Saving { done, all });
            // The decoder may wait for the memory of the photo before.
            ring();
            // Pictures for the screen go first.
            until(|state| (state.tiles.is_empty() && state.large.is_empty()).then_some(())).await;
            breathe().await;
            go_on(watch)?;
            match add(plan, shot, &names, cutter.as_ref(), &mut zip, watch).await {
                Ok(()) => written.push(shot.clone()),
                Err(error) => errors.push(format!("{}: {error:#}", shot.path.display())),
            }
        }
    }
    go_on(watch)?;
    let end = zip.end();
    let end = end.context("the files are larger than 4 GB together. Choose fewer photos")?;
    give_files(&plan.archive(), &end);
    Ok(Saved {
        text: match written.len() {
            0 => String::new(),
            _ => plan.count(&written),
        },
        errors,
        written: Vec::new(),
    })
}

/// Fails after a stop. The files would be mixed with those of the next save, which may have begun.
fn go_on(watch: &Watch) -> Result<()> {
    ensure!(!watch.is_stopped(), "Stopped. No files were made.");
    Ok(())
}

/// Adds the files that are made from one photo.
async fn add(
    plan: &Plan,
    shot: &Shot,
    names: &[String],
    cutter: Option<&Cutter>,
    zip: &mut Zip,
    watch: &Watch<'_>,
) -> Result<()> {
    let taken = shot.record.taken;
    let mut put = |name: &str, bytes: &[u8]| add_file(name, &zip.next(name, taken, bytes), bytes);
    match plan.what {
        What::Photos => {
            let (path, id) = (shot.path.to_string_lossy(), id(&shot.path));
            let bytes = read_photo(&path, &id, None).await.map_err(failed)?;
            go_on(watch)?;
            let start = zip.next(&names[0], taken, &Uint8Array::new(&bytes).to_vec());
            add_original(&names[0], &start, &path, &id)
                .await
                .map_err(failed)?;
        }
        What::Ratings => {
            let sidecar = shot.sidecar(plan);
            put(&names[0], sidecar.text().as_bytes());
        }
        _ => {
            let photo = photo_at(&shot.path).await?;
            shot.record.check(&photo)?;
            let mask = match cutter {
                Some(cutter) => Some(cutter.mask_async(&photo, Some(&shot.boxes())).await?),
                None => None,
            };
            go_on(watch)?;
            let pictures = plan.pictures(shot, &photo, mask)?;
            for (((_, extension), picture), name) in pictures.into_iter().zip(names) {
                let file = PathBuf::from(name);
                put(
                    name,
                    &outputs::encode(&picture, extension, Some(&photo), Some(&file))?,
                );
            }
        }
    }
    Ok(())
}

/// Phones have no room for this model beside the others.
async fn open(role: Role, options: &Options, watch: &Watch<'_>) -> Result<Cutter> {
    if session::has_little_memory() {
        until(|state| state.run.is_none().then_some(())).await;
    }
    let options = session::Options {
        device: options.device,
        models: web::models(),
        runtime: web::runtime(),
    };
    Cutter::new(Model::open(role, &options, watch).await?)
}
