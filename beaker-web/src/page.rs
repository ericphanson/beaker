//! The JavaScript interface. Pixels stay in wasm memory. Results are JSON records, the same as those of `beaker --json`.

use std::future::Future;
use std::pin::Pin;

use anyhow::{anyhow, Context, Result};
use beaker::collage::{arrange, cut_out_async, save_memory, Bird, Finish, Layout, Style};
use beaker::cutout::Cutter;
use beaker::detector::{self, Detector};
use beaker::photo::{self, Source};
use beaker::record::Record;
use beaker::series::{self, rank, Shot};
use beaker::session::{Answer, Device, Engine, Model, ModelRun};
use beaker::species::{self, Namer};
use beaker::{outputs, overlay};
use image::DynamicImage;
use js_sys::{Array, Date, Float32Array, Function, Object, Promise, Reflect};
use ndarray::{ArrayD, IxDyn};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;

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

/// A JavaScript function that runs a model. It takes an array of `{ data: Float32Array, dims: number[] }` and returns a
/// promise of another such array.
struct Page(Function);

impl Engine for Page {
    fn infer(
        &self,
        inputs: Vec<ArrayD<f32>>,
    ) -> Pin<Box<dyn Future<Output = Result<Answer>> + '_>> {
        Box::pin(async move {
            let answer = async {
                let inputs: Array = inputs.iter().map(to_page).collect::<Result<_, _>>()?;
                let promise: Promise = self.0.call1(&JsValue::NULL, &inputs)?.dyn_into()?;
                Ok(Array::from(&JsFuture::from(promise).await?))
            };
            let answer = answer.await.map_err(|error: JsValue| {
                let message = Reflect::get(&error, &"message".into());
                let message = message.ok().and_then(|message| message.as_string());
                anyhow!(message.unwrap_or_else(|| format!("{error:?}")))
            })?;
            answer.iter().map(|output| from_page(&output)).collect()
        })
    }
}

fn to_page(input: &ArrayD<f32>) -> Result<JsValue, JsValue> {
    let data = input.as_slice().expect("beaker's inputs lie row by row");
    let dims: Array = input.shape().iter().map(|&n| JsValue::from(n)).collect();
    let tensor = Object::new();
    Reflect::set(&tensor, &"data".into(), &Float32Array::from(data))?;
    Reflect::set(&tensor, &"dims".into(), &dims)?;
    Ok(tensor.into())
}

fn from_page(output: &JsValue) -> Result<ArrayD<f32>> {
    let get = |name: &str| {
        let value = Reflect::get(output, &name.into()).ok();
        value.with_context(|| format!("the page gave an output without {name}"))
    };
    let data = Float32Array::new(&get("data")?).to_vec();
    let dims = Array::from(&get("dims")?);
    let dims: Vec<usize> = dims
        .iter()
        .filter_map(|size| Some(size.as_f64()? as usize))
        .collect();
    Ok(ArrayD::from_shape_vec(IxDyn(&dims), data)?)
}

fn model(file: &[u8], name: &str, run: Function) -> Result<Model> {
    let run_by = ModelRun {
        name: name.into(),
        md5: String::new(),
        device: Device::Auto,
        load_seconds: 0.0,
    };
    Model::new(file, run_by, Box::new(Page(run)))
}

#[wasm_bindgen]
pub struct Finder(Detector);

#[wasm_bindgen]
impl Finder {
    /// `run` runs the model in the ONNX file `file`: see `Page`.
    #[wasm_bindgen(constructor)]
    pub fn new(file: &[u8], run: Function) -> Answered<Finder> {
        let detector = model(file, "the bird detector", run).and_then(Detector::new);
        Ok(Self(detector.map_err(told)?))
    }

    /// Detects the birds and returns the updated record.
    pub async fn find(&self, photo: &mut Photo, tiles: bool, close_ups: usize) -> Answered<String> {
        let options = detector::Options {
            tiles,
            close_ups,
            ..Default::default()
        };
        let found = self.0.find_async(&photo.photo, options).await;
        photo.record.set_detections(found.map_err(told)?);
        Ok(photo.record.line())
    }
}

#[wasm_bindgen]
pub struct Names(Namer);

#[wasm_bindgen]
impl Names {
    #[wasm_bindgen(constructor)]
    pub fn new(file: &[u8], run: Function) -> Answered<Names> {
        let namer = model(file, "the species model", run)
            .and_then(|model| Namer::new(model, species::SURE));
        Ok(Self(namer.map_err(told)?))
    }

    /// Identifies the detected birds and returns the updated record.
    pub async fn name(&self, photo: &mut Photo) -> Answered<String> {
        let mut birds = photo.record.birds().to_vec();
        let taken = photo.record.taken;
        let place = self
            .0
            .name_async(&photo.photo, taken, &mut birds, None, false);
        photo.record.place = Some(place.await.map_err(told)?);
        photo.record.birds = Some(birds);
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
    #[wasm_bindgen(constructor)]
    pub fn new(file: &[u8], run: Function) -> Answered<Collage> {
        let cutter = model(file, "the cutout model", run).and_then(Cutter::new);
        Ok(Self {
            cutter: Some(cutter.map_err(told)?),
            birds: Vec::new(),
        })
    }

    /// Cuts out the detected birds of a photo, scaled down to what a canvas of this size needs.
    pub async fn add(&mut self, photo: &Photo, width: u32, height: u32) -> Answered<()> {
        let cutter = self.cutter.as_ref().expect("it has one from the start");
        let birds = photo.record.birds();
        let cuts = cut_out_async(&photo.photo, birds, cutter).await;
        self.birds.extend(cuts.map_err(told)?.into_iter().flatten());
        save_memory(&mut self.birds, [width, height]);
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
        let picture = arranged.picture(&self.birds, &Finish::default());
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
) -> Answered<String> {
    let gap = gap.unwrap_or(series::GAP);
    let keep = keep.unwrap_or(series::KEEP);
    let records: Result<Vec<Record>, _> = records.lines().map(serde_json::from_str).collect();
    let mut records = records?;
    let shot = |record: &Record| {
        let path = record.photo.as_ref();
        Shot::new(path, record.taken, record.focal_mm, record.birds())
    };
    let shots = Vec::from_iter(records.iter().map(shot));
    let ranked = rank(&Vec::from_iter(&shots), gap, keep, min_detail);
    let mut lines = String::new();
    for (i, place) in ranked.into_iter().flatten() {
        records[i].cull = Some(place);
        lines += &records[i].line();
    }
    Ok(lines)
}
