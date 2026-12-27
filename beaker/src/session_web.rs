//! `session` for browsers. The page runs the models, for example with ONNX Runtime Web, and hands beaker a function
//! that does so as an `Engine`.
//!
//! `Failed`, `ModelRun`, `numbers`, `image_input` and most of `Device` are copied from `session.rs`, where they are
//! mixed with ONNX Runtime. Once ONNX Runtime has a file of its own in `engines`, only `Facts` is needed here.

use std::collections::HashMap;
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::str::FromStr;

use anyhow::{ensure, Context, Result};
use fast_image_resize::images::{CroppedImage, Image, ImageRef};
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use ndarray::{Array2, Array4, ArrayD, Axis};
use serde::{Deserialize, Serialize};

use crate::geometry::PixelRect;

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

/// The outputs of a model, in its order.
pub type Answer = Vec<ArrayD<f32>>;

/// Runs a model. Inputs and outputs are in the model's order.
pub trait Engine {
    fn infer(&self, inputs: Vec<ArrayD<f32>>)
        -> Pin<Box<dyn Future<Output = Result<Answer>> + '_>>;
}

/// A model whose first input is float images, `[batch, 3, height, width]`.
pub struct Model {
    pub run: ModelRun,
    engine: Box<dyn Engine>,
    file: Facts,
}

/// Shapes and metadata, read from the ONNX file because ONNX Runtime Web does not expose the metadata.
struct Facts {
    /// A negative size means any size.
    inputs: Vec<Vec<i64>>,
    outputs: Vec<Vec<i64>>,
    metadata: HashMap<String, String>,
}

impl Model {
    /// `file` is the ONNX file that `engine` runs.
    pub fn new(file: &[u8], run: ModelRun, engine: Box<dyn Engine>) -> Result<Self> {
        let name = &run.name;
        let file = Facts::read(file).with_context(|| format!("{name} is no whole ONNX file"))?;
        ensure!(
            file.inputs.first().is_some_and(|shape| shape.len() == 4),
            "{name} does not take images"
        );
        Ok(Self { run, engine, file })
    }

    pub fn output_ranks(&self) -> Vec<usize> {
        self.file.outputs.iter().map(Vec::len).collect()
    }

    pub fn input_ranks(&self) -> Vec<usize> {
        self.file.inputs.iter().map(Vec::len).collect()
    }

    pub fn input_size(&self) -> Option<(usize, usize)> {
        let [_, _, height, width] = self.file.inputs[0][..] else {
            return None;
        };
        Some((height.try_into().ok()?, width.try_into().ok()?))
    }

    pub fn metadata(&self, key: &str) -> Option<String> {
        self.file.metadata.get(key).cloned()
    }

    /// The outputs in the model's order. `facts` is the second input, if the model has one: a row for each image.
    pub async fn ask(&self, input: Array4<f32>, facts: Option<Array2<f32>>) -> Result<Answer> {
        let facts = facts.map(Array2::into_dyn);
        let inputs = [input.into_dyn()].into_iter().chain(facts).collect();
        let answer = self.engine.infer(inputs).await;
        answer.with_context(|| Failed {
            what: format!("{} failed", self.run.name),
            device: self.run.device,
        })
    }
}

impl Facts {
    fn read(file: &[u8]) -> Result<Self> {
        let model = Message(file);
        let graph = model.find(7)?.context("it has no graph")?;
        let shapes =
            |field| -> Result<Vec<Vec<i64>>> { graph.all(field)?.into_iter().map(shape).collect() };
        let mut metadata = HashMap::new();
        for entry in model.all(14)? {
            let text = |field| -> Result<String> {
                let bytes = entry.find(field)?.map_or(&[][..], |text| text.0);
                Ok(String::from_utf8(bytes.to_vec())?)
            };
            metadata.insert(text(1)?, text(2)?);
        }
        Ok(Self {
            inputs: shapes(11)?,
            outputs: shapes(12)?,
            metadata,
        })
    }
}

/// The shape of an input or output, with -1 for a dimension of any size.
fn shape(value: Message) -> Result<Vec<i64>> {
    let mut place = value;
    // Type, tensor, shape
    for field in [2, 1, 2] {
        place = place.find(field)?.context("an input has no shape")?;
    }
    let size = |size: Message| {
        let fields: Vec<_> = size.fields().collect::<Result<_>>()?;
        let known = fields.iter().find(|(field, ..)| *field == 1);
        Ok(known.map_or(-1, |(_, number, _)| *number as i64))
    };
    place.all(1)?.into_iter().map(size).collect()
}

/// A Protocol Buffers message in an ONNX file.
#[derive(Clone, Copy)]
struct Message<'a>(&'a [u8]);

impl<'a> Message<'a> {
    /// Each field's number and its value, which is either an integer or bytes.
    fn fields(self) -> impl Iterator<Item = Result<(u64, u64, Message<'a>)>> {
        let mut rest = self.0;
        std::iter::from_fn(move || (!rest.is_empty()).then(|| Self::field(&mut rest)))
    }

    fn field(rest: &mut &'a [u8]) -> Result<(u64, u64, Message<'a>)> {
        let tag = Self::number(rest)?;
        let size = match tag & 7 {
            0 => return Ok((tag >> 3, Self::number(rest)?, Message(&[]))),
            1 => 8,
            2 => Self::number(rest)? as usize,
            5 => 4,
            _ => anyhow::bail!("unknown field"),
        };
        let (bytes, after) = rest.split_at_checked(size).context("it ends too early")?;
        *rest = after;
        Ok((tag >> 3, 0, Message(bytes)))
    }

    fn number(rest: &mut &[u8]) -> Result<u64> {
        let mut value = 0;
        for shift in (0..64).step_by(7) {
            let (byte, after) = rest.split_first().context("it ends too early")?;
            *rest = after;
            value |= u64::from(byte & 127) << shift;
            if *byte < 128 {
                break;
            }
        }
        Ok(value)
    }

    fn all(self, wanted: u64) -> Result<Vec<Message<'a>>> {
        let mut found = Vec::new();
        for field in self.fields() {
            let (field, _, message) = field?;
            if field == wanted {
                found.push(message);
            }
        }
        Ok(found)
    }

    fn find(self, wanted: u64) -> Result<Option<Message<'a>>> {
        Ok(self.all(wanted)?.first().copied())
    }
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
