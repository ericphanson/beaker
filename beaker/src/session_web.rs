//! `session` for browsers. `session_web.js` downloads the models, stores them, and runs them in web workers: with ONNX Runtime
//! Web on the GPU if possible, or else with beaker's own engine on the CPU.
//!
//! `Failed`, `ModelRun`, `numbers`, `image_input` and most of `Device` are copied from `session.rs`, where they are
//! mixed with ONNX Runtime. Once ONNX Runtime has a file of its own in `engines`, they can be shared.

use std::collections::HashMap;
use std::fmt;
use std::io::Read;
use std::str::FromStr;

use anyhow::{anyhow, ensure, Context, Result};
use fast_image_resize::images::{CroppedImage, Image, ImageRef};
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use half::f16;
use js_sys::{Array, Float32Array};
use ndarray::{concatenate, Array2, Array4, ArrayD, Axis};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;
use web_time::Instant;

use crate::agree::agree;
use crate::geometry::PixelRect;
use crate::models::{default_model, Role};
use crate::species::UNKNOWN_FACT;
use crate::watch::{Event, Watch};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Device {
    #[default]
    Auto,
    Cpu,
    Webgpu,
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            Device::Auto => "the fastest device",
            Device::Cpu => "the CPU",
            Device::Webgpu => "WebGPU",
        })
    }
}

/// What failed on which device. Another one may do.
#[derive(Debug)]
pub struct Failed {
    what: String,
    pub device: Device,
}

impl fmt::Display for Failed {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{} on {}", self.what, self.device)
    }
}

/// What ran, for the report.
#[derive(Debug, Clone, Serialize)]
pub struct ModelRun {
    pub name: String,
    pub md5: String,
    pub device: Device,
    pub load_seconds: f64,
}

/// How to run a model, and where the site has its files.
#[derive(Debug, Clone, Default)]
pub struct Options {
    pub device: Device,
    /// The absolute URL of the directory that contains the models as `<release>/<file>`, with a slash at the end. It has to
    /// be on the same site, because GitHub does not let other sites download the files of its releases.
    pub models: String,
    /// The absolute URL of the directory with what runs the models, with a slash at the end: the files that `just web-runtime
    /// DIR` collects.
    pub runtime: String,
}

/// The outputs of a model, in its order.
pub type Answer = Vec<ArrayD<f32>>;

/// Documented in `session_web.js`.
#[wasm_bindgen(module = "/src/session_web.js")]
extern "C" {
    type WebModel;
    #[wasm_bindgen(constructor)]
    fn new(
        role: &str,
        name: &str,
        url: &str,
        bytes: f64,
        sha256: &str,
        ways: &str,
        runtime: &str,
    ) -> WebModel;
    #[wasm_bindgen(method, getter)]
    fn way(this: &WebModel) -> String;
    #[wasm_bindgen(method, getter)]
    fn bytes(this: &WebModel) -> Option<f64>;
    #[wasm_bindgen(method)]
    async fn missing(this: &WebModel) -> JsValue;
    #[wasm_bindgen(method, catch)]
    async fn load(this: &WebModel) -> Result<JsValue, JsValue>;
    #[wasm_bindgen(method, catch)]
    async fn open(this: &WebModel) -> Result<JsValue, JsValue>;
    #[wasm_bindgen(method, catch)]
    async fn run(this: &WebModel, inputs: Vec<Float32Array>) -> Result<JsValue, JsValue>;
    #[wasm_bindgen(method, catch)]
    async fn judge(this: &WebModel, is_right: bool) -> Result<JsValue, JsValue>;
    #[wasm_bindgen(method)]
    fn close(this: &WebModel);

    #[wasm_bindgen(catch, js_name = fetchRuntime)]
    async fn fetch_runtime(ways: &str, runtime: &str) -> Result<JsValue, JsValue>;
    #[wasm_bindgen(js_name = takesTurns)]
    async fn takes_turns_with(ways: &str) -> JsValue;
    #[wasm_bindgen(js_name = hasRoom)]
    async fn has_room_with(ways: &str) -> JsValue;
    /// Whether the device has 4 GB of memory or less.
    #[wasm_bindgen(js_name = hasLittleMemory)]
    pub fn has_little_memory() -> bool;
}

fn error(error: JsValue) -> anyhow::Error {
    match error.dyn_ref::<js_sys::Error>() {
        Some(error) => anyhow!(String::from(error.message())),
        None => anyhow!("{error:?}"),
    }
}

fn ways(device: Device) -> &'static str {
    match device {
        Device::Auto => "webgpu cpu",
        Device::Cpu => "cpu",
        Device::Webgpu => "webgpu",
    }
}

/// Ends the worker.
struct Engine(WebModel);

impl Engine {
    fn new(role: Role, options: &Options) -> Self {
        let known = default_model(role);
        let mut address = known.url.rsplit('/');
        let (file, release) = (address.next(), address.next());
        Self(WebModel::new(
            role.name(),
            &format!("{}-{}.onnx", known.name, known.md5),
            &[
                &options.models,
                release.unwrap_or_default(),
                "/",
                file.unwrap_or_default(),
            ]
            .concat(),
            known.bytes as f64,
            known.sha256,
            ways(options.device),
            &options.runtime,
        ))
    }

    /// Downloads the file unless it is stored.
    async fn load(&self, role: Role, watch: &Watch<'_>) -> Result<()> {
        while let Some(done) = self
            .0
            .load()
            .await
            .map_err(|e| error(e).context(format!("cannot download {}", role.title())))?
            .as_f64()
        {
            watch.check()?;
            watch.tell(Event::Downloading {
                role,
                done: done as u64,
                total: self.0.bytes().map(|bytes| bytes as u64),
            });
        }
        Ok(())
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.0.close();
    }
}

/// A model whose first input is a float image, `[1, 3, height, width]`.
pub struct Model {
    pub run: ModelRun,
    engine: Engine,
    file: Facts,
}

#[derive(Default, Deserialize)]
struct Facts {
    inputs: Vec<Vec<usize>>,
    outputs: Vec<Vec<usize>>,
    metadata: HashMap<String, String>,
    trusted: bool,
}

/// The size in bytes of beaker's model for `role`, if it still has to be downloaded. On a phone, ask before you open such a
/// model.
pub async fn missing(role: Role, options: &Options) -> Option<u64> {
    let bytes = Engine::new(role, options).0.missing().await;
    bytes.as_f64().map(|bytes| bytes as u64)
}

/// Whether only one model is open at a time, so that it takes long to change to another one: on a GPU with little memory.
pub async fn takes_turns(options: &Options) -> bool {
    takes_turns_with(ways(options.device)).await.is_truthy()
}

/// Whether it is faster to open a model twice and to run both at the same time: on the CPU.
pub async fn has_room(options: &Options) -> bool {
    has_room_with(ways(options.device)).await.is_truthy()
}

/// Downloads beaker's model for `role` without opening it, so that `Model::open` finds it in the storage of the browser.
/// Another model can run meanwhile, and `Model::open` can wait for it. If the browser stores nothing, this has no effect.
pub async fn download(role: Role, options: &Options, watch: &Watch<'_>) -> Result<()> {
    Engine::new(role, options).load(role, watch).await
}

/// Downloads the program that runs the models for later. This only helps if a service worker or the browser's cache keeps it.
pub async fn download_runtime(options: &Options) -> Result<()> {
    let result = fetch_runtime(ways(options.device), &options.runtime).await;
    result.map(drop).map_err(error)
}

impl Model {
    /// Opens beaker's model for `role`, after downloading it if this browser does not have it yet.
    pub async fn open(role: Role, options: &Options, watch: &Watch<'_>) -> Result<Self> {
        let start = Instant::now();
        let known = default_model(role);
        let failed = |e| error(e).context(format!("cannot load {}", role.title()));
        let mut model = Self {
            run: ModelRun {
                name: known.name.into(),
                md5: known.md5.into(),
                device: Device::Cpu,
                load_seconds: 0.0,
            },
            engine: Engine::new(role, options),
            file: Facts::default(),
        };
        // Again if the model does not work on the GPU, because the CPU needs another file
        loop {
            model.engine.load(role, watch).await?;
            watch.check()?;
            watch.tell(Event::Opening { role });
            let facts = model.engine.0.open().await.map_err(failed)?;
            let Some(facts) = facts.as_string() else {
                continue;
            };
            model.file = serde_json::from_str(&facts)?;
            if model.engine.0.way() != "webgpu" || model.file.trusted {
                break;
            }
            watch.tell(Event::Preparing { role });
            let is_right = match model.is_right(role).await {
                Err(_) if model.engine.0.way() != "webgpu" => continue,
                is_right => is_right?,
            };
            let judged = model.engine.0.judge(is_right).await;
            judged.map_err(failed)?;
            if is_right {
                break;
            }
        }
        if model.engine.0.way() == "webgpu" {
            model.run.device = Device::Webgpu;
        }
        let ModelRun {
            name,
            device,
            load_seconds,
            ..
        } = &mut model.run;
        *load_seconds = start.elapsed().as_secs_f64();
        log::info!("Opened {name} on {device} in {load_seconds:.2} s");
        watch.tell(Event::Opened {
            role,
            device: *device,
            seconds: *load_seconds,
        });
        Ok(model)
    }

    /// Compares the outputs for two photos with those of the original model in ONNX Runtime on the CPU. The scripts that
    /// made the files stored them there, or for the cutout model in an image, one mask above the other.
    async fn is_right(&self, role: Role) -> Result<bool> {
        let photos: [&[u8]; 2] = [
            include_bytes!("engines/check.jpg"),
            include_bytes!("engines/check2.jpg"),
        ];
        // The second input: where the bird is in the photo, or where and when the photo was taken
        let places = match role {
            Role::Cutout => [[0.27, 0.38, 0.8, 0.82], [0.2, 0.1, 0.8, 0.86]].map(Vec::from),
            _ => [[UNKNOWN_FACT; 3], [-33.87, 151.21, 98.0]].map(Vec::from),
        };
        let [mean, sd] = match role {
            Role::Quality | Role::Cutout => [[0.0; 3], [1.0; 3]],
            _ => [[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]],
        };
        let size = self.input_size().context("its input has no size")?;
        let mut expected = if role == Role::Cutout {
            let masks = image::load_from_memory(include_bytes!("engines/check-masks.png"))?;
            Vec::from_iter(masks.into_luma8().iter().map(|&v| f32::from(v) / 255.0))
        } else {
            let expected = self.metadata("beaker.check");
            floats(&expected.context("it has no outputs to compare with")?)?
        }
        .into_iter();
        for (photo, place) in photos.into_iter().zip(places) {
            let photo = image::load_from_memory(photo)?.into_rgb8();
            let input = image_input(&photo, None, size, mean, sd)?;
            let place = Array2::from_shape_vec((1, place.len()), place)?;
            let place = (self.input_ranks().len() == 2).then_some(place);
            let ours = self.ask(input, place).await?;
            let theirs = ours.iter().map(|output| {
                let values = expected.by_ref().take(output.len()).collect();
                Ok(ArrayD::from_shape_vec(output.raw_dim(), values)?)
            });
            if !agree(&ours, &theirs.collect::<Result<_>>()?) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub fn output_ranks(&self) -> Vec<usize> {
        self.file.outputs.iter().map(Vec::len).collect()
    }

    pub fn input_ranks(&self) -> Vec<usize> {
        self.file.inputs.iter().map(Vec::len).collect()
    }

    pub fn input_size(&self) -> Option<(usize, usize)> {
        match self.file.inputs[0][..] {
            [_, _, height, width] => Some((height, width)),
            _ => None,
        }
    }

    pub fn metadata(&self, key: &str) -> Option<String> {
        self.file.metadata.get(key).cloned()
    }

    /// The outputs in the model's order. `facts` is the second input, if the model has one: a row for each image.
    pub async fn ask(&self, images: Array4<f32>, facts: Option<Array2<f32>>) -> Result<Answer> {
        // These sessions take one image at a time
        let mut answers: Vec<Answer> = Vec::new();
        for (i, image) in images.outer_iter().enumerate() {
            let mut inputs = vec![floats_of(image.iter())];
            if let Some(facts) = &facts {
                inputs.push(floats_of(facts.row(i).iter()));
            }
            let outputs = self.engine.0.run(inputs).await.map_err(error);
            let outputs = outputs.with_context(|| Failed {
                what: format!("{} failed", self.run.name),
                device: self.run.device,
            })?;
            let outputs = Array::from(&outputs).into_iter().zip(&self.file.outputs);
            let outputs = outputs.map(|(values, shape)| {
                Ok(ArrayD::from_shape_vec(
                    &shape[..],
                    Float32Array::new(&values).to_vec(),
                )?)
            });
            answers.push(outputs.collect::<Result<_>>()?);
        }
        let joined = (0..self.file.outputs.len()).map(|output| {
            let parts: Vec<_> = answers.iter().map(|answer| answer[output].view()).collect();
            Ok(concatenate(Axis(0), &parts)?)
        });
        joined.collect()
    }
}

fn floats_of<'a>(values: impl Iterator<Item = &'a f32>) -> Float32Array {
    Float32Array::from(&Vec::from_iter(values.copied())[..])
}

/// Numbers with 16 bits, compressed with zlib, as hexadecimal digits.
fn floats(hex: &str) -> Result<Vec<f32>> {
    let bytes = hex
        .as_bytes()
        .chunks(2)
        .map(|byte| Ok(u8::from_str_radix(std::str::from_utf8(byte)?, 16)?));
    let bytes = bytes.collect::<Result<Vec<_>>>()?;
    let mut values = Vec::new();
    flate2::read::ZlibDecoder::new(&bytes[..]).read_to_end(&mut values)?;
    let values = values.chunks_exact(2);
    Ok(values
        .map(|pair| f16::from_le_bytes([pair[0], pair[1]]).to_f32())
        .collect())
}

/// Numbers in a model's metadata, with commas in between.
pub fn numbers<T: FromStr, const N: usize>(text: &str) -> Result<[T; N]> {
    let numbers: Option<Vec<T>> = text.split(',').map(|n| n.trim().parse().ok()).collect();
    numbers
        .and_then(|numbers| numbers.try_into().ok())
        .with_context(|| format!("\"{text}\" should be numbers, {N} of them"))
}

/// An image squashed to `height` × `width` as `[1, 3, height, width]`, with `(value / 255 - mean) / sd`
/// per channel.
pub fn image_input(
    pixels: &image::RgbImage,
    region: Option<PixelRect>,
    (height, width): (usize, usize),
    mean: [f32; 3],
    sd: [f32; 3],
) -> Result<Array4<f32>> {
    let small = resized(pixels, region, height as u32, width as u32)?;
    let mut input = Array4::zeros((1, 3, height, width));
    for (channel, mut plane) in input.axis_iter_mut(Axis(1)).enumerate() {
        let values: [f32; 256] =
            std::array::from_fn(|byte| (byte as f32 / 255.0 - mean[channel]) / sd[channel]);
        let bytes = small.iter().skip(channel).step_by(3);
        for (value, &byte) in plane.iter_mut().zip(bytes) {
            *value = values[usize::from(byte)];
        }
    }
    Ok(input)
}

fn resized(
    pixels: &image::RgbImage,
    region: Option<PixelRect>,
    height: u32,
    width: u32,
) -> Result<Vec<u8>> {
    let region = region.unwrap_or(PixelRect {
        x: 0,
        y: 0,
        width: pixels.width(),
        height: pixels.height(),
    });
    // The resizer's own check overflows, and a region that is far too wide then crashes beaker
    let inside = |start: u32, length: u32, limit: u32| {
        length > 0 && start.checked_add(length).is_some_and(|end| end <= limit)
    };
    ensure!(
        inside(region.x, region.width, pixels.width())
            && inside(region.y, region.height, pixels.height()),
        "{region:?} is not in a photo of {}x{} pixels",
        pixels.width(),
        pixels.height()
    );
    let photo = ImageRef::new(
        pixels.width(),
        pixels.height(),
        pixels.as_raw(),
        PixelType::U8x3,
    )?;
    let crop = CroppedImage::new(&photo, region.x, region.y, region.width, region.height)?;
    let mut small = Image::new(width, height, PixelType::U8x3);
    let bilinear = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Bilinear));
    Resizer::new().resize(&crop, &mut small, &bilinear)?;
    Ok(small.into_vec())
}
