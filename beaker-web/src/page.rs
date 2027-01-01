//! The JavaScript interface. Pixels stay in wasm memory, and the models run in web workers of their own. Results are JSON records, the same as those of `beaker --json`.

use std::cell::RefCell;

use anyhow::{bail, Context, Result};
use beaker::collage::{arrange, cut_out_async, save_memory, Bird, Finish, Layout, Style};
use beaker::cutout::Cutter;
use beaker::detector::{self, Detector};
use beaker::joints;
use beaker::models::{self, Role};
use beaker::photo::{self, Source};
use beaker::quality::Scorer;
use beaker::record::Record;
use beaker::series::{self, rank, Rules, Shot};
use beaker::session::{self, Device, Model, Options};
use beaker::species::{self, Namer};
use beaker::watch::{Event, Stage, Watch};
use beaker::{outputs, overlay};
use image::DynamicImage;
use js_sys::{Date, Function, Reflect};
use wasm_bindgen::prelude::*;

type Answered<T> = std::result::Result<T, JsError>;

fn told(error: anyhow::Error) -> JsError {
    JsError::new(&format!("{error:#}"))
}

#[wasm_bindgen(start)]
fn start() {
    console_error_panic_hook::set_once();
}

/// See `parts.rs`.
#[wasm_bindgen]
pub fn parts(bytes: &[u8], name: &str) -> Answered<String> {
    crate::parts::parts(bytes, name, now).map_err(told)
}

/// `performance.now()`, which also exists in workers.
fn now() -> f64 {
    let performance = Reflect::get(&js_sys::global(), &"performance".into());
    let clock = performance.and_then(|p| Reflect::get(&p, &"now".into()).map(|now| (p, now)));
    let time = clock.and_then(|(p, now)| now.unchecked_into::<Function>().call0(&p));
    time.ok()
        .and_then(|time| time.as_f64())
        .unwrap_or_else(Date::now)
}

/// RGBA pixels, for a canvas.
#[wasm_bindgen]
pub struct Picture {
    pub width: u32,
    pub height: u32,
    rgba: Vec<u8>,
}

#[wasm_bindgen]
impl Picture {
    pub fn rgba(&self) -> js_sys::Uint8ClampedArray {
        js_sys::Uint8ClampedArray::from(&self.rgba[..])
    }
}

impl From<DynamicImage> for Picture {
    fn from(picture: DynamicImage) -> Self {
        Self {
            width: picture.width(),
            height: picture.height(),
            rgba: picture.into_rgba8().into_raw(),
        }
    }
}

/// A decoded photo and its record.
#[wasm_bindgen]
pub struct Photo {
    photo: photo::Photo,
    record: Record,
}

#[wasm_bindgen]
impl Photo {
    /// `path` is the file's name, or its relative path if the user opened a directory.
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: &[u8], path: &str) -> Answered<Photo> {
        let photo = photo::decode(bytes, path.as_ref()).map_err(told)?;
        let mut record = Record::new(&Source {
            path: path.into(),
            relative: path.into(),
        });
        record.note(&photo);
        Ok(Photo { photo, record })
    }

    pub fn record(&self) -> String {
        self.record.line()
    }

    /// The photo, scaled down so that neither side is longer than `longest_side`.
    pub fn shrunk(&self, longest_side: u32) -> Picture {
        DynamicImage::from(overlay::shrunk(&self.photo.pixels, longest_side)).into()
    }

    /// A crop of a bird, or of its head, as a JPEG with the photo's metadata. The margin is a fraction of the box size.
    pub fn crop(&self, bird: usize, head: bool, margin: f32) -> Answered<Vec<u8>> {
        let bird = self.record.birds().get(bird).context("no such bird");
        let crop = || {
            let bird = bird?;
            let found = if head { bird.head } else { Some(bird.body) };
            let bbox = found.context("its head is not seen")?.bbox;
            let crop = self.photo.crop(bbox, margin, false);
            let crop = crop.context("the box is not in the photo")?;
            outputs::encode(&crop, "jpg", Some(&self.photo), None)
        };
        crop().map_err(told)
    }
}

thread_local! {
    static TELL: RefCell<Option<(Function, Stage)>> = const { RefCell::new(None) };
}

/// Calls `tell(text, fraction)` while a model is being downloaded and opened. The fraction is undefined if it is not known,
/// and so are both once the model is open.
#[wasm_bindgen(js_name = onProgress)]
pub fn on_progress(tell: Function) {
    TELL.set(Some((tell, Stage::default())));
}

fn tell(event: Event) {
    TELL.with_borrow_mut(|told| {
        let Some((tell, stage)) = told else { return };
        stage.hear(event);
        let (text, fraction) = stage.text().unzip();
        let _ = tell.call2(&JsValue::NULL, &text.into(), &fraction.flatten().into());
    });
}

/// `models` and `runtime` are absolute URLs of directories: see `session::Options`. `device` is `cpu` or `webgpu`; by
/// default, beaker uses the fastest one that works.
async fn open(
    role: Role,
    models: String,
    runtime: String,
    device: Option<String>,
) -> Result<Model> {
    let device = match device.as_deref() {
        None => Device::Auto,
        Some("cpu") => Device::Cpu,
        Some("webgpu") => Device::Webgpu,
        Some(other) => bail!("{other} is not a device"),
    };
    let options = Options {
        device,
        models,
        runtime,
    };
    let watch = Watch {
        tell: &tell,
        ..Watch::default()
    };
    Model::open(role, &options, &watch).await
}

/// The size in bytes of a model (`detect`, `joints`, `identify`, `cutout` or `quality`) that still has to be downloaded. `runtime` is an
/// absolute URL: see `session::Options`.
#[wasm_bindgen]
pub async fn missing(role: String, runtime: String) -> Option<f64> {
    let known = models::known()
        .iter()
        .find(|known| known.role.name() == role)?;
    let options = Options {
        runtime,
        ..Options::default()
    };
    let bytes = session::missing(known.role, &options).await;
    bytes.map(|bytes| bytes as f64)
}

#[wasm_bindgen]
pub struct Finder {
    detector: Detector,
    device: Device,
}

#[wasm_bindgen]
impl Finder {
    /// See `open`.
    pub async fn open(models: String, runtime: String, device: Option<String>) -> Answered<Finder> {
        let model = open(Role::Detect, models, runtime, device).await;
        let model = model.map_err(told)?;
        Ok(Self {
            device: model.run.device,
            detector: Detector::new(model).map_err(told)?,
        })
    }

    /// Where the model runs, such as `WebGPU`.
    pub fn device(&self) -> String {
        self.device.to_string()
    }

    /// Detects the birds and returns the updated record.
    pub async fn find(&self, photo: &mut Photo, tiles: bool, close_ups: usize) -> Answered<String> {
        let options = detector::Options {
            tiles,
            close_ups,
            ..Default::default()
        };
        let found = self.detector.find_async(&photo.photo, options).await;
        photo.record.set_detections(found.map_err(told)?);
        let model = &self.detector.model.run;
        photo.record.set_made_by("detect", model, options);
        Ok(photo.record.line())
    }
}

/// Finds the joints of birds, such as their feet and wing tips.
#[wasm_bindgen]
pub struct Joints(joints::Finder);

#[wasm_bindgen]
impl Joints {
    /// See `open`.
    pub async fn open(models: String, runtime: String, device: Option<String>) -> Answered<Joints> {
        let model = open(Role::Joints, models, runtime, device).await;
        Ok(Self(model.and_then(joints::Finder::new).map_err(told)?))
    }

    /// Looks for the joints of the detected birds and returns the updated record.
    pub async fn find(&self, photo: &mut Photo) -> Answered<String> {
        let mut birds = photo.record.birds().to_vec();
        let boxes = Vec::from_iter(birds.iter().map(|bird| bird.body.bbox));
        let found = self.0.find_async(&photo.photo, &boxes).await;
        for (bird, joints) in birds.iter_mut().zip(found.map_err(told)?) {
            bird.joints = joints;
        }
        photo.record.birds = Some(birds);
        photo.record.set_made_by("joints", &self.0.model.run, ());
        Ok(photo.record.line())
    }
}

#[wasm_bindgen]
pub struct Names(Namer);

#[wasm_bindgen]
impl Names {
    /// See `open`.
    pub async fn open(models: String, runtime: String, device: Option<String>) -> Answered<Names> {
        let model = open(Role::Identify, models, runtime, device).await;
        let namer = model.and_then(|model| Namer::new(model, species::SURE));
        Ok(Self(namer.map_err(told)?))
    }

    /// Identifies the detected birds and returns the updated record.
    pub async fn name(&self, photo: &mut Photo) -> Answered<String> {
        let mut birds = photo.record.birds().to_vec();
        let taken = photo.record.taken;
        let place = self
            .0
            .name_async(&photo.photo, taken, &mut birds, None, false);
        photo.record.location_source = Some(place.await.map_err(told)?);
        photo.record.birds = Some(birds);
        photo.record.set_made_by("identify", &self.0.model.run, ());
        Ok(photo.record.line())
    }
}

#[wasm_bindgen]
pub struct Quality(Scorer);

#[wasm_bindgen]
impl Quality {
    /// See `open`.
    pub async fn open(
        models: String,
        runtime: String,
        device: Option<String>,
    ) -> Answered<Quality> {
        let model = open(Role::Quality, models, runtime, device).await;
        Ok(Self(model.and_then(Scorer::new).map_err(told)?))
    }

    /// Scores the technical quality of the photo and returns the updated record.
    pub async fn score(&self, photo: &mut Photo) -> Answered<String> {
        let score = self.0.score_async(&photo.photo.pixels).await;
        photo.record.quality = Some(score.map_err(told)?);
        photo.record.set_made_by("quality", &self.0.model.run, ());
        Ok(photo.record.line())
    }
}

/// The birds for a collage.
#[wasm_bindgen]
pub struct Collage {
    cutter: Option<Cutter>,
    birds: Vec<Bird>,
}

#[wasm_bindgen]
impl Collage {
    /// See `open`.
    pub async fn open(
        models: String,
        runtime: String,
        device: Option<String>,
    ) -> Answered<Collage> {
        let model = open(Role::Cutout, models, runtime, device).await;
        let cutter = model.and_then(Cutter::new);
        Ok(Self {
            cutter: Some(cutter.map_err(told)?),
            birds: Vec::new(),
        })
    }

    /// Cuts out the detected birds of a photo, scaled down to what a canvas of this size needs.
    pub async fn add(&mut self, photo: &Photo, width: u32, height: u32) -> Answered<()> {
        let cutter = self.cutter.as_ref().expect("it has one from the start");
        let birds = photo.record.birds();
        let most = Some(width.max(height));
        let cuts = cut_out_async(&photo.photo, birds, cutter, most).await;
        self.birds.extend(cuts.map_err(told)?.into_iter().flatten());
        save_memory(&mut self.birds, [width, height], false);
        Ok(())
    }

    /// Each `seed` gives a different arrangement.
    pub fn compose(&self, width: u32, height: u32, seed: u32) -> Answered<Picture> {
        let size = [width, height];
        let style = Style {
            seed: seed.into(),
            ..Style::of(Layout::Packed)
        };
        let arranged = arrange(&self.birds, size, &style, &|_| true).map_err(told)?;
        // Transparent, like the picture of the native program that `evaluation/web/whole.mjs` compares it with
        let finish = Finish {
            ground: None,
            ..Finish::default()
        };
        let picture = arranged.picture(&self.birds, &finish);
        Ok(DynamicImage::from(picture).into())
    }
}

/// Takes and returns JSON Lines. Adds to each record its series and whether to keep the photo. The options are those of
/// `beaker cull`.
#[wasm_bindgen]
pub fn cull(
    records: &str,
    gap: Option<f64>,
    keep: Option<u16>,
    min_detail: Option<f32>,
    by_pose: Option<bool>,
) -> Answered<String> {
    let rules = Rules {
        gap: gap.unwrap_or(series::GAP),
        by_pose: by_pose.unwrap_or_default(),
        keep: keep.unwrap_or(series::KEEP),
        detail: min_detail,
    };
    let records: Result<Vec<Record>, _> = records.lines().map(serde_json::from_str).collect();
    let mut records = records?;
    let shot = |record: &Record| {
        let path = record.photo.as_ref();
        Shot::new(path, record.taken, record.focal_mm, record.birds())
    };
    let shots = Vec::from_iter(records.iter().map(shot));
    let ranked = rank(&Vec::from_iter(&shots), &rules);
    let mut lines = String::new();
    for (i, place) in ranked.into_iter().flatten() {
        records[i].cull = Some(place);
        lines += &records[i].line();
    }
    Ok(lines)
}
