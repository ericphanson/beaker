#![cfg(target_os = "macos")]
//! Runs beaker's released models on a Mac's GPU, through Core ML.
//!
//! Core ML cannot read ONNX files. For each released model there is a plan, made by `tools/coreml.py`: a
//! Core ML model without its weights, and where in the ONNX file they are. The two are put together once,
//! in the user's cache folder.

use std::ffi::c_void;
use std::fs::{self, File, TryLockError};
use std::io::{self, Read, Write};
use std::iter;
use std::mem;
use std::path::{Path, PathBuf};
use std::process;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};

use anyhow::{anyhow, bail, ensure, Context, Result};
use half::f16;
use lzma_rust2::LzmaReader;
use ndarray::{Array2, Array4, ArrayD, ArrayViewD, Axis, IxDyn, ShapeBuilder};
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2::AnyThread;
use objc2_core_ml::{
    MLComputeUnits, MLDictionaryFeatureProvider, MLFeatureProvider, MLFeatureValue, MLModel,
    MLModelConfiguration, MLMultiArray, MLMultiArrayDataType,
};
use objc2_foundation::{
    NSArray, NSDictionary, NSError, NSNumber, NSOperatingSystemVersion, NSProcessInfo, NSString,
    NSURL,
};
use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice, MTLGPUFamily};
use serde::Deserialize;

use crate::models::ModelFile;
use crate::watch::{Event, Watch};

use super::check::{Check, Verdict, WRONG};
use super::metadata::metadata;
use super::{Answer, Engine, Opened, Other};

const PLANS: [&[u8]; 4] = [
    include_bytes!("coreml/detect.plan"),
    include_bytes!("coreml/cutout.plan"),
    include_bytes!("coreml/any_subject.plan"),
    include_bytes!("coreml/identify.plan"),
];
/// The first line of a plan.
#[derive(Debug, Deserialize)]
struct Head {
    /// Of the ONNX file.
    md5: String,
    /// Of the first input; -1 is any size.
    shape: [i64; 4],
    /// Of all files of the Core ML model.
    bytes: u64,
    /// Names, and how many dimensions they have.
    inputs: Vec<(String, usize)>,
    outputs: Vec<(String, usize)>,
}

impl Head {
    /// The name of the second input, if there is one.
    fn second(&self) -> Option<&str> {
        self.inputs.get(1).map(|(name, _)| &**name)
    }
}

/// The second line.
#[derive(Debug, Deserialize)]
struct Content {
    /// Names and sizes of all but the weights.
    files: Vec<(String, usize)>,
    /// How many bytes they have, and their checksum.
    weights: usize,
    weights_md5: String,
    parts: Vec<Part>,
}

/// A weight that is in the ONNX file: `rows` x `columns` x `depth` numbers, starting at byte `from`.
#[derive(Debug, Deserialize)]
struct Part {
    /// Where it belongs among Core ML's weights.
    at: usize,
    from: usize,
    /// Where the low bytes are, if `from` only has the high ones.
    low: Option<usize>,
    r#type: Kind,
    rows: usize,
    columns: usize,
    depth: usize,
    /// Of the numbers as Core ML wants them, 16 or 32.
    bits: usize,
    #[serde(default)]
    turned: bool,
    /// Where the 32-bit scales are that 8-bit numbers go with, one for each row or for each column.
    scales: Option<usize>,
    #[serde(default)]
    by_column: bool,
    /// What Core ML has multiplied each row by.
    factors: Option<Vec<f32>>,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Kind {
    I8,
    F16,
    F32,
    /// Three numbers from -19 to 19 in two bytes, as digits with the base 40. Each row starts anew.
    Thirds,
}

struct Plan {
    head: Head,
    rest: &'static [u8],
    /// Names this plan and no other.
    key: String,
    gpu: String,
}

/// How to run this model on the GPU, if beaker knows both.
fn plan(file: &ModelFile) -> Option<Plan> {
    // The plans use operations that came with it
    const MACOS: NSOperatingSystemVersion = NSOperatingSystemVersion {
        majorVersion: 15,
        minorVersion: 0,
        patchVersion: 0,
    };
    if !NSProcessInfo::processInfo().isOperatingSystemAtLeastVersion(MACOS) {
        return None;
    }
    let (head, rest, bytes) = PLANS.into_iter().find_map(|bytes| {
        let end = bytes.iter().position(|&byte| byte == b'\n')?;
        let head: Head = serde_json::from_slice(&bytes[..end]).ok()?;
        (head.md5 == file.md5).then_some((head, &bytes[end + 1..], bytes))
    })?;
    // Every Mac with Apple's own processor; not the made-up GPU of a virtual machine. This comes last,
    // because reaching the GPU takes 25 ms.
    let gpu = MTLCreateSystemDefaultDevice()?;
    gpu.supportsFamily(MTLGPUFamily::Apple7).then(|| Plan {
        head,
        rest,
        key: format!("{}-{:x}", file.name, md5::compute(bytes)),
        gpu: gpu.name().to_string(),
    })
}

/// A model that is being opened, or is open.
struct CoreMl {
    plan: Arc<Plan>,
    state: Mutex<State>,
}

enum State {
    Opening(JoinHandle<Result<Loaded>>),
    Open(Loaded),
    Failed,
}

struct Loaded(Retained<MLModel>);

// SAFETY: Apple allows a model on any thread, but on one at a time. `Loaded` is not `Sync`, and is moved
// only from the thread that opens it to `CoreMl`, which has it behind a lock.
unsafe impl Send for Loaded {}

/// Opens a model, if beaker has a plan for it and this Mac can use that. Usually this goes on in the
/// background while the caller reads its first photo.
///
/// The first time on this Mac, and after each update of macOS, Core ML prepares the model for the GPU,
/// which takes seconds.
pub fn open(file: &ModelFile, watch: &Watch, other: Other) -> Result<Option<Opened>> {
    let Some(plan) = plan(file) else {
        return Ok(None);
    };
    let folder = dirs::cache_dir().context("this user has no cache folder")?;
    let folder = folder.join("beaker/coreml");
    fs::create_dir_all(&folder).with_context(|| format!("cannot make {}", folder.display()))?;
    let files = Files {
        model: folder.join(format!("{}.mlmodelc", plan.key)),
        lock: folder.join(format!("{}.lock", plan.key)),
        check: Check::new(&folder, &plan.key, &plan.gpu),
    };
    let verdict = files.check.verdict();
    ensure!(verdict != Some(Verdict::Wrong), WRONG);

    let ranks = |values: &[(String, usize)]| values.iter().map(|(_, rank)| *rank).collect();
    let (input_ranks, output_ranks) = (ranks(&plan.head.inputs), ranks(&plan.head.outputs));
    let shape = plan.head.shape;
    let plan = Arc::new(plan);
    let is_ready = verdict.is_some() && is_whole(&files.model, plan.head.bytes);
    let state = if is_ready {
        let (onnx, plan) = (file.path.clone(), plan.clone());
        State::Opening(thread::spawn(move || {
            let _alone = alone(&files.lock, false)?;
            files.open(&plan, &onnx, &other)
        }))
    } else {
        watch.tell(Event::Preparing { role: file.role });
        let _alone = alone(&files.lock, true)?;
        forget_others(&folder, &file.name, &plan.key);
        State::Open(files.open(&plan, &file.path, &other)?)
    };
    let state = Mutex::new(state);
    Ok(Some(Opened {
        engine: Box::new(CoreMl { plan, state }),
        shape,
        input_ranks,
        output_ranks,
        metadata: metadata(&file.path)?,
    }))
}

impl Engine for CoreMl {
    fn infer(&self, images: Array4<f32>, facts: Option<Array2<f32>>) -> Result<Answer> {
        let head = &self.plan.head;
        let rows = (0..images.len_of(Axis(0))).map(|row| {
            let image = images.slice_axis(Axis(0), (row..=row).into());
            let mut inputs = vec![image.into_dyn()];
            if let Some(facts) = &facts {
                inputs.push(facts.slice_axis(Axis(0), (row..=row).into()).into_dyn());
            }
            // Others get a turn between the images
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            predict(state.model()?, head, &inputs)
        });
        let rows: Vec<Answer> = rows.collect::<Result<_>>()?;
        (0..head.outputs.len())
            .map(|k| {
                let rows: Vec<_> = rows.iter().map(|row| row[k].view()).collect();
                Ok(ndarray::concatenate(Axis(0), &rows)?)
            })
            .collect()
    }
}

impl State {
    /// Waits until the model is open.
    fn model(&mut self) -> Result<&Loaded> {
        if let State::Opening(_) = self {
            if let State::Opening(thread) = mem::replace(self, State::Failed) {
                let model = thread.join().map_err(|_| anyhow!("Core ML crashed"))??;
                *self = State::Open(model);
            }
        }
        match self {
            State::Open(model) => Ok(model),
            _ => bail!("the model could not be opened"),
        }
    }
}

/// Keeps other beakers from opening this model until the file is dropped, or the program ends.
///
/// When several programs open a model that is not in Core ML's own cache, they can find it half written
/// there. Then some crash, and others get wrong answers. macOS may empty that cache at any time, so this is
/// needed each time.
fn alone(lock: &Path, is_first: bool) -> Result<File> {
    let file = File::create(lock)?;
    match file.try_lock() {
        Ok(()) => {}
        Err(TryLockError::WouldBlock) => {
            if is_first {
                log::warn!("Another beaker is preparing this model: waiting");
            }
            file.lock()?;
        }
        // Some network drives have no locks
        Err(TryLockError::Error(error)) => log::debug!("Opening without a lock: {error}"),
    }
    Ok(file)
}

/// What beaker keeps of a model in the user's cache folder.
struct Files {
    model: PathBuf,
    lock: PathBuf,
    check: Check,
}

impl Files {
    /// Opens a model whose answers are right. If something in the cache is broken, it is made again.
    fn open(&self, plan: &Plan, onnx: &Path, other: &Other) -> Result<Loaded> {
        if is_whole(&self.model, plan.head.bytes) {
            match self.try_open(plan, other) {
                Ok(Some(model)) => return Ok(model),
                Ok(None) => log::debug!("{} answers wrongly", self.model.display()),
                Err(error) => log::debug!("{error:#}"),
            }
            fs::remove_dir_all(&self.model)?;
        }
        build(plan, onnx, &self.model)?;
        let model = self.try_open(plan, other)?;
        if model.is_none() {
            self.check.refuse();
        }
        model.context(WRONG)
    }

    /// `None` if its answers are wrong. This also sets up the GPU, so that the first photo need not wait.
    fn try_open(&self, plan: &Plan, other: &Other) -> Result<Option<Loaded>> {
        let model = load(&self.model)?;
        let head = &plan.head;
        let ours = |image, facts| predict_one(&model, head, image, facts);
        let is_right = (self.check).is_right(head.shape, head.second(), ours, other)?;
        Ok(is_right.then_some(model))
    }
}

fn predict_one(
    model: &Loaded,
    head: &Head,
    image: Array4<f32>,
    facts: Option<Array2<f32>>,
) -> Result<Answer> {
    let facts = facts.map(Array2::into_dyn);
    let image = image.into_dyn();
    let inputs = iter::once(image.view()).chain(facts.as_ref().map(|facts| facts.view()));
    predict(model, head, &inputs.collect::<Vec<_>>())
}

// Building ----------------------------------------------------------------------------------------------

/// Puts a plan and the weights of the ONNX file together, as a folder that Core ML can open.
fn build(plan: &Plan, onnx: &Path, to: &Path) -> Result<()> {
    try_build(plan, onnx, to).with_context(|| format!("cannot make {}", to.display()))
}

fn try_build(plan: &Plan, onnx: &Path, to: &Path) -> Result<()> {
    let folder = to.parent().context("no folder")?;
    let part = folder.join(format!("unfinished-{}", process::id()));
    for left in [to, &part] {
        if left.exists() {
            fs::remove_dir_all(left)?;
        }
    }

    let onnx = fs::read(onnx)?;
    let mut rest = Vec::new();
    LzmaReader::new_mem_limit(plan.rest, u32::MAX, None)?.read_to_end(&mut rest)?;
    let end = rest.iter().position(|&byte| byte == b'\n');
    let (content, mut rest) = rest.split_at(end.context("the plan has no content")? + 1);
    let content: Content = serde_json::from_slice(content)?;
    let write = |name: &str, bytes: &[u8]| -> Result<()> {
        let path = part.join(name);
        fs::create_dir_all(path.parent().context("no folder")?)?;
        let mut file = File::create(path)?;
        file.write_all(bytes)?;
        // So that a power cut leaves no file with the right size and the wrong content
        Ok(file.sync_all()?)
    };
    for (name, size) in &content.files {
        let (file, others) = rest.split_at(*size);
        write(name, file)?;
        rest = others;
    }
    write("weights/weight.bin", &weights(&content, rest, &onnx)?)?;
    fs::rename(&part, to).or_else(|error| {
        // Without a lock, another beaker may have been faster
        let _ = fs::remove_dir_all(&part);
        if is_whole(to, plan.head.bytes) {
            return Ok(());
        }
        Err(error.into())
    })
}

/// Whether nothing of a model is missing. Cleaning programs may delete some files of a cache.
fn is_whole(model: &Path, bytes: u64) -> bool {
    fn size(folder: &Path) -> io::Result<u64> {
        let entries = fs::read_dir(folder)?;
        let sizes = entries.map(|entry| {
            let entry = entry?;
            if entry.file_type()?.is_dir() {
                return size(&entry.path());
            }
            Ok(entry.metadata()?.len())
        });
        sizes.sum()
    }
    size(model).is_ok_and(|size| size == bytes)
}

/// Core ML's weights. `literal` are those that are not in the ONNX file, in order.
fn weights(content: &Content, mut literal: &[u8], onnx: &[u8]) -> Result<Vec<u8>> {
    let mut weights = Vec::with_capacity(content.weights);
    for part in &content.parts {
        let (before, others) = literal
            .split_at_checked(part.at - weights.len())
            .context("the plan is too short")?;
        weights.extend_from_slice(before);
        literal = others;
        part.copy(onnx, &mut weights)?;
    }
    weights.extend_from_slice(literal);
    ensure!(
        weights.len() == content.weights
            && format!("{:x}", md5::compute(&weights)) == content.weights_md5,
        "the weights came out wrong"
    );
    Ok(weights)
}

impl Part {
    fn copy(&self, onnx: &[u8], to: &mut Vec<u8>) -> Result<()> {
        let (rows, columns, depth) = (self.rows, self.columns, self.depth);
        let bytes = |from: usize, count: usize, size: usize| {
            onnx.get(from..from + count * size)
                .context("the ONNX file is too short")
        };
        let floats = |from: usize, count: usize| -> Result<Vec<f32>> {
            let (values, _) = bytes(from, count, 4)?.as_chunks();
            Ok(values
                .iter()
                .map(|&value| f32::from_le_bytes(value))
                .collect())
        };
        let count = rows * columns * depth;
        let mut values: Vec<f32> = match self.r#type {
            Kind::I8 => {
                let values = bytes(self.from, count, 1)?.iter();
                values.map(|&value| f32::from(value as i8)).collect()
            }
            Kind::F16 => {
                let (values, _) = bytes(self.from, count, 2)?.as_chunks();
                let values = values.iter().map(|&value| f16::from_le_bytes(value));
                values.map(f16::to_f32).collect()
            }
            Kind::F32 => floats(self.from, count)?,
            Kind::Thirds => {
                let across = columns * depth;
                let stored = across.div_ceil(3);
                let low = self
                    .low
                    .context("the plan has no place for the low bytes")?;
                let high = bytes(self.from, rows * stored, 1)?.chunks_exact(stored);
                let low = bytes(low, rows * stored, 1)?.chunks_exact(stored);
                let row = |(high, low): (&[u8], &[u8])| {
                    let values = high.iter().zip(low);
                    let values = values.map(|(&high, &low)| u16::from_be_bytes([high, low]));
                    let digits = values.flat_map(|v| [v / 1600, v / 40 % 40, v % 40]);
                    let digits = digits.take(across).map(|digit| f32::from(digit) - 19.0);
                    digits.collect::<Vec<_>>()
                };
                high.zip(low).flat_map(row).collect()
            }
        };
        if let Some(from) = self.scales {
            let scales = floats(from, if self.by_column { columns } else { rows })?;
            for (k, value) in values.iter_mut().enumerate() {
                let (row, column) = (k / (columns * depth), k / depth % columns);
                *value *= scales[if self.by_column { column } else { row }];
            }
        }
        if let Some(factors) = &self.factors {
            ensure!(factors.len() == rows, "the plan has too few factors");
            for (row, factor) in values.chunks_exact_mut(columns * depth).zip(factors) {
                row.iter_mut().for_each(|value| *value *= factor);
            }
        }
        if self.turned {
            let across = (0..columns).flat_map(|c| (0..rows).map(move |r| r * columns + c));
            values = across.map(|k| values[k]).collect();
        }
        match self.bits {
            16 => to.extend(values.iter().flat_map(|&v| f16::from_f32(v).to_le_bytes())),
            32 => to.extend(values.iter().flat_map(|v| v.to_le_bytes())),
            bits => bail!("the plan asks for {bits} bits"),
        }
        Ok(())
    }
}

/// Whether nobody can still be at work in this folder.
fn is_old(entry: &fs::DirEntry) -> bool {
    let modified = entry.metadata().and_then(|data| data.modified());
    modified.is_ok_and(|time| time.elapsed().is_ok_and(|age| age.as_secs() > 3600))
}

/// Deletes what earlier plans for this model, and programs that were stopped, left in the cache.
fn forget_others(folder: &Path, name: &str, key: &str) {
    for entry in fs::read_dir(folder).into_iter().flatten().flatten() {
        let file = entry.file_name().to_string_lossy().into_owned();
        if file.starts_with("unfinished-") && is_old(&entry) {
            let _ = fs::remove_dir_all(entry.path());
        }
        let hash = file.strip_prefix(&format!("{name}-"));
        let _ = match hash.and_then(|rest| rest.split_once('.')) {
            Some((hash, _)) if hash.len() != 32 || file.starts_with(key) => Ok(()),
            Some((_, "mlmodelc")) => fs::remove_dir_all(entry.path()),
            Some((_, rest)) if rest.ends_with("checked") => fs::remove_file(entry.path()),
            _ => Ok(()),
        };
    }
}

// Core ML -----------------------------------------------------------------------------------------------

fn load(path: &Path) -> Result<Loaded> {
    autoreleasepool(|_| {
        let path = NSString::from_str(path.to_str().context("the cache folder has an odd name")?);
        // SAFETY: plain calls with valid objects.
        unsafe {
            let how = MLModelConfiguration::new();
            // On the Neural Engine, the detector and the cutout model are slower, and the species model is
            // wrong: evaluation/speed/RESULTS.md
            how.setComputeUnits(MLComputeUnits::CPUAndGPU);
            let url = NSURL::fileURLWithPath(&path);
            let model = MLModel::modelWithContentsOfURL_configuration_error(&url, &how);
            Ok(Loaded(model.map_err(told)?))
        }
    })
}

/// Runs a model on one image, given as the inputs in the order of the plan.
fn predict(model: &Loaded, head: &Head, inputs: &[ArrayViewD<f32>]) -> Result<Answer> {
    autoreleasepool(|_| {
        let names: Vec<_> = (head.inputs.iter())
            .map(|(name, _)| NSString::from_str(name))
            .collect();
        let names: Vec<&NSString> = names.iter().map(|name| &**name).collect();
        let values = inputs.iter().map(|input| {
            // SAFETY: `inputs` outlives the prediction, and Core ML does not write to it.
            let array = unsafe { borrowed(input) }?;
            let value = unsafe { MLFeatureValue::featureValueWithMultiArray(&array) };
            Ok(Retained::into_super(value).into())
        });
        let values: Vec<Retained<AnyObject>> = values.collect::<Result<_>>()?;
        let inputs = NSDictionary::from_retained_objects(&names, &values);
        // SAFETY: the names are strings and the values are feature values, as this asks for.
        let outputs = unsafe {
            let inputs = MLDictionaryFeatureProvider::initWithDictionary_error(
                MLDictionaryFeatureProvider::alloc(),
                &inputs,
            );
            let inputs = inputs.map_err(told)?;
            let inputs = ProtocolObject::from_ref(&*inputs);
            model.0.predictionFromFeatures_error(inputs).map_err(told)?
        };
        let output = |(name, _): &(String, usize)| {
            // SAFETY: a plain call with a valid string.
            let value = unsafe { outputs.featureValueForName(&NSString::from_str(name)) };
            let array = value.and_then(|value| unsafe { value.multiArrayValue() });
            copied(&*array.with_context(|| format!("the model gave no {name}"))?)
        };
        head.outputs.iter().map(output).collect()
    })
}

/// A Core ML array on the memory of `values`.
///
/// # Safety
/// `values` must live longer than the array, and nobody may write to the array.
unsafe fn borrowed(values: &ArrayViewD<f32>) -> Result<Retained<MLMultiArray>> {
    let first = values.as_slice().context("the input is not in one piece")?;
    let numbers = |numbers: &mut dyn Iterator<Item = isize>| {
        let numbers: Vec<_> = numbers.map(NSNumber::new_isize).collect();
        NSArray::from_retained_slice(&numbers)
    };
    MLMultiArray::initWithDataPointer_shape_dataType_strides_deallocator_error(
        MLMultiArray::alloc(),
        NonNull::from(first).cast::<c_void>(),
        &numbers(&mut values.shape().iter().map(|&size| size as isize)),
        MLMultiArrayDataType::Float32,
        &numbers(&mut values.strides().iter().copied()),
        None,
    )
    .map_err(told)
}

fn copied(array: &MLMultiArray) -> Result<ArrayD<f32>> {
    // SAFETY: Core ML says what is in the array and where; the values are copied while it lives.
    unsafe {
        let sizes = |list: &NSArray<NSNumber>| -> Vec<usize> {
            list.iter().map(|size| size.as_usize()).collect()
        };
        let (shape, strides) = (sizes(&array.shape()), sizes(&array.strides()));
        ensure!(
            array.dataType() == MLMultiArrayDataType::Float32,
            "the model gives no 32-bit numbers"
        );
        let shape = IxDyn(&shape).strides(IxDyn(&strides));
        // What Apple has in its place needs a closure of Objective-C and does the same
        #[allow(deprecated)]
        let first = array.dataPointer().cast::<f32>().as_ptr();
        Ok(ArrayViewD::from_shape_ptr(shape, first).to_owned())
    }
}

fn told(error: Retained<NSError>) -> anyhow::Error {
    anyhow!("{}", error.localizedDescription())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engines::check::{agree, answers};
    use crate::models::is_known;
    use std::time::Duration;

    fn part(json: &str) -> Part {
        let rest = r#""at": 0, "from": 1, "columns": 2, "depth": 1"#;
        serde_json::from_str(&format!("{{{rest}, {json}}}")).unwrap()
    }

    fn copied_by(part: &str, onnx: &[u8]) -> Vec<f32> {
        let mut weights = Vec::new();
        self::part(part).copy(onnx, &mut weights).unwrap();
        let (halves, _) = weights.as_chunks();
        let halves = halves.iter().map(|&half| f16::from_le_bytes(half));
        halves.map(f16::to_f32).collect()
    }

    #[test]
    fn weights_are_scaled_and_turned() {
        // One byte that is something else, 2 x 2 numbers of 8 bits, and two scales
        let mut file = vec![9, 1, 254, 3, 4];
        file.extend([0.5_f32, 10.0].into_iter().flat_map(f32::to_le_bytes));
        let numbers = r#""type": "i8", "rows": 2, "bits": 16"#;
        let copied = |more: &str| copied_by(&format!("{numbers}{more}"), &file);
        assert_eq!(copied(""), [1.0, -2.0, 3.0, 4.0]);
        assert_eq!(copied(r#", "scales": 5"#), [0.5, -1.0, 30.0, 40.0]);
        let by_column = r#", "scales": 5, "by_column": true"#;
        assert_eq!(copied(by_column), [0.5, -20.0, 1.5, 40.0]);
        assert_eq!(copied(r#", "turned": true"#), [1.0, 3.0, -2.0, 4.0]);
        assert_eq!(copied(r#", "factors": [2, 3]"#), [2.0, -4.0, 9.0, 12.0]);
    }

    #[test]
    fn three_numbers_can_share_two_bytes() {
        // 2 x 2 numbers; the third of each row is only there to fill it
        let packed = |[a, b, c]: [i16; 3]| ((a + 19) * 40 + b + 19) as u16 * 40 + (c + 19) as u16;
        let [[a, b], [c, d]] = [[-19, 19, 0], [3, -4, 0]].map(|row| packed(row).to_be_bytes());
        let mut file = vec![9, a, c, b, d];
        file.extend([0.5_f32, 10.0].map(f32::to_le_bytes).concat());
        let part = r#""type": "thirds", "low": 3, "rows": 2, "bits": 16, "scales": 5"#;
        assert_eq!(copied_by(part, &file), [-9.5, 9.5, 30.0, -40.0]);
    }

    #[test]
    fn a_file_that_is_too_short_is_an_error() {
        let part = part(r#""type": "f32", "rows": 2, "bits": 32"#);
        assert!(part.copy(&[0; 16], &mut Vec::new()).is_err());
        assert!(part.copy(&[0; 17], &mut Vec::new()).is_ok());
    }

    #[test]
    fn what_stands_between_the_parts_is_kept() {
        let mut part = part(r#""type": "i8", "rows": 1, "bits": 16"#);
        part.at = 3;
        let mut expected = b"abc".to_vec();
        expected.extend(
            [1.0_f32, 2.0]
                .map(f16::from_f32)
                .map(f16::to_le_bytes)
                .concat(),
        );
        expected.extend(b"de");
        let mut content = Content {
            files: vec![],
            weights: expected.len(),
            weights_md5: format!("{:x}", md5::compute(&expected)),
            parts: vec![part],
        };
        assert_eq!(weights(&content, b"abcde", &[0, 1, 2]).unwrap(), expected);
        assert!(weights(&content, b"abcdX", &[0, 1, 2]).is_err());
        content.parts[0].at = 6;
        assert!(weights(&content, b"abcde", &[0, 1, 2]).is_err());
    }

    #[test]
    fn a_model_is_opened_by_one_at_a_time() {
        let folder = tempfile::tempdir().unwrap();
        let lock = folder.path().join("a.lock");
        let first = alone(&lock, true).unwrap();
        let second = thread::spawn(move || alone(&lock, false).unwrap());
        thread::sleep(Duration::from_millis(50));
        assert!(!second.is_finished());
        drop(first);
        second.join().unwrap();
    }

    #[test]
    fn a_model_with_a_missing_file_is_not_whole() {
        let folder = tempfile::tempdir().unwrap();
        assert!(!is_whole(&folder.path().join("nothing"), 0));
        fs::create_dir(folder.path().join("weights")).unwrap();
        fs::write(folder.path().join("weights/a"), [0; 5]).unwrap();
        fs::write(folder.path().join("b"), [0; 2]).unwrap();
        assert!(is_whole(folder.path(), 7));
        fs::remove_file(folder.path().join("b")).unwrap();
        assert!(!is_whole(folder.path(), 7));
    }

    #[test]
    fn only_older_versions_of_the_same_model_are_forgotten() {
        let folder = tempfile::tempdir().unwrap();
        let hash = |digit: &str| digit.repeat(32);
        let key = format!("birds-v1-{}", hash("a"));
        let old = [format!("birds-v1-{}", hash("b")), key.clone()];
        let others = [
            format!("birds-v1-large-{}", hash("c")),
            hash("d") + "-0.7.0",
        ];
        for name in old.iter().chain(&others) {
            fs::create_dir(folder.path().join(format!("{name}.mlmodelc"))).unwrap();
            fs::write(folder.path().join(format!("{name}.0.7.0.checked")), "").unwrap();
        }
        forget_others(folder.path(), "birds-v1", &key);
        for (name, is_there) in old.iter().chain(&others).zip([false, true, true, true]) {
            for extension in ["mlmodelc", "0.7.0.checked"] {
                let path = folder.path().join(format!("{name}.{extension}"));
                assert_eq!(path.exists(), is_there, "{name}");
            }
        }
    }

    #[test]
    fn each_plan_is_for_a_model_that_beaker_downloads() {
        for bytes in PLANS {
            let head = bytes.split(|&byte| byte == b'\n').next().unwrap();
            let head: Head = serde_json::from_slice(head).unwrap();
            assert!(
                is_known(&head.md5),
                "{head:?}: make it with tools/coreml.py"
            );
        }
    }

    /// Builds each model from its plan, and compares it with ONNX Runtime.
    #[test]
    #[ignore = "needs the models and a GPU"]
    fn the_gpu_says_the_same_as_the_processor() {
        use crate::models::{default_model, fetch, Choice, Role, ANY_SUBJECT};
        use crate::session::{Device, Model, Options};
        use crate::watch::Watch;

        let models = [Role::Detect, Role::Cutout, Role::Identify].map(default_model);
        for known in models.into_iter().chain([&ANY_SUBJECT]) {
            let file = fetch(known, &Choice::default(), &Watch::default()).unwrap();
            let folder = tempfile::tempdir().unwrap();
            let plan = plan(&file).unwrap();
            let path = folder.path().join("a.mlmodelc");
            build(&plan, &file.path, &path).unwrap();
            let engine = load(&path).unwrap();
            let options = Options {
                device: Device::Cpu,
                threads: None,
            };
            let model = Model::open(&file, options, &Watch::default()).unwrap();
            for key in ["beaker.classes", "beaker.mean", "beaker.thresholds"] {
                let ours = metadata(&file.path).unwrap().remove(key);
                assert_eq!(ours, model.metadata(key));
            }
            let (shape, second) = (plan.head.shape, plan.head.second());
            let ours = answers(shape, second, |image, facts| {
                predict_one(&engine, &plan.head, image, facts)
            })
            .unwrap();
            let theirs = |image, facts| model.infer(image, facts);
            let theirs = answers(shape, second, theirs).unwrap();
            let mut pairs = ours.iter().zip(&theirs);
            assert!(pairs.all(|(a, b)| agree(a, b)), "{}", file.name);
        }
    }
}
