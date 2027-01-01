//! Opening a model on a device.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::{Mutex, PoisonError};
use std::time::Instant;

use anyhow::{anyhow, bail, ensure, Context, Result};
use half::f16;
use log::Level;
use ndarray::{Array2, Array4, ArrayD};
use once_cell::sync::OnceCell;
use ort::environment::Environment;
use ort::ep::{ExecutionProviderDispatch, CPU};
use ort::logging::LogLevel;
use ort::session::builder::{AutoDevicePolicy, SessionBuilder};
use ort::session::{Session, SessionInputValue};
use ort::value::{DynValue, Outlet, Tensor, TensorElementType};
use serde::{Deserialize, Serialize};

use crate::engines::{Answer, Engine, Opened, Other, Way, WAYS};
use crate::models::ModelFile;
use crate::watch::{Event, Watch};

/// Where a model runs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Device {
    /// The fastest one that is available.
    #[default]
    Auto,
    Cpu,
    Coreml,
    Cuda,
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            Device::Auto => "the fastest device",
            Device::Cpu => "the CPU",
            Device::Coreml => "CoreML",
            Device::Cuda => "CUDA",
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

#[derive(Debug, Clone, Copy, Default)]
pub struct Options {
    pub device: Device,
    /// `None` lets ONNX Runtime choose.
    pub threads: Option<usize>,
}

/// What ran, for the report.
#[derive(Debug, Clone, Serialize)]
pub struct ModelRun {
    pub name: String,
    pub md5: String,
    /// Never `Auto`.
    pub device: Device,
    /// How long the run waited for it. A Mac's GPU also gets ready in the background.
    pub load_seconds: f64,
}

/// A model whose first input is float images, `[batch, 3, height, width]`.
pub struct Model {
    pub run: ModelRun,
    opened: Opened,
    /// How many outputs of an add-on are those of its base.
    skipped: usize,
}

impl Model {
    pub fn open(file: &ModelFile, options: Options, watch: &Watch) -> Result<Self> {
        watch.check()?;
        watch.tell(Event::Opening { role: file.role });
        let start = Instant::now();
        let mut model = match options.device {
            Device::Auto => open_on_fastest(file, options.threads, watch)?,
            device => open_on(file, device, options.threads, watch)?,
        };
        model.run.load_seconds = start.elapsed().as_secs_f64();
        let ModelRun {
            name,
            device,
            load_seconds: seconds,
            ..
        } = &model.run;
        log::info!("Opened {name} on {device} in {seconds:.2} s");
        watch.tell(Event::Opened {
            role: file.role,
            device: *device,
            seconds: *seconds,
        });
        Ok(model)
    }

    /// In one of the `WAYS`.
    fn with(
        (device, open): Way,
        file: &ModelFile,
        threads: Option<usize>,
        watch: &Watch,
    ) -> Result<Option<Self>> {
        let same_file = file.clone();
        let other: Other = Box::new(move |images, facts| {
            Self::with_onnx(&same_file, Device::Cpu, threads)?.infer(images, facts)
        });
        Ok(open(file, watch, other)?.map(|opened| Self {
            run: ModelRun::new(file, device),
            opened,
            skipped: 0,
        }))
    }

    fn with_onnx(file: &ModelFile, device: Device, threads: Option<usize>) -> Result<Self> {
        Self::of(open_session(file, device, threads)?, file, device)
    }

    /// Opens an add-on together with the model that it extends (see [`Role::base`](crate::models::Role::base)), on the processor. It
    /// only has the outputs of the add-on.
    pub fn open_add_on(
        base: &ModelFile,
        file: &ModelFile,
        threads: Option<usize>,
        watch: &Watch,
    ) -> Result<Self> {
        watch.tell(Event::Opening { role: file.role });
        let start = Instant::now();
        let read = |file: &ModelFile| {
            fs::read(&file.path).with_context(|| format!("cannot read {}", file.path.display()))
        };
        let own = read(file)?;
        // Its metadata says for which file it was made. With another one, it might run and find nonsense.
        let mut texts = own.windows(base.md5.len());
        ensure!(
            texts.any(|text| text == base.md5.as_bytes()),
            "{} was made for another version of {}, and does not work with {} (MD5 {})",
            file.name,
            base.role.title(),
            base.name,
            base.md5
        );
        // If a Protocol Buffers message has a field twice, readers add the lists of the second one to those of the first. An ONNX
        // file is such a message, so the two files in a row are a model with the steps, weights and outputs of both.
        let both = [read(base)?, own].concat();
        let session = builder(None, threads)
            .and_then(|mut builder| builder.commit_from_memory(&both))
            .with_context(|| cannot_open(file, Device::Cpu))?;
        let mut model = Self::of(session, file, Device::Cpu)?;
        let outputs = model.metadata(&format!("{}.outputs", file.role.name()));
        let own = outputs.map_or(0, |names| names.split(',').count());
        model.skipped = model.opened.output_ranks.len().saturating_sub(own);
        model.opened.output_ranks.drain(..model.skipped);
        let seconds = start.elapsed().as_secs_f64();
        model.run.load_seconds = seconds;
        log::info!("Opened {} on {} in {seconds:.2} s", file.name, Device::Cpu);
        watch.tell(Event::Opened {
            role: file.role,
            device: Device::Cpu,
            seconds,
        });
        Ok(model)
    }

    fn of(session: Session, file: &ModelFile, device: Device) -> Result<Self> {
        let (shape, half_input) = image_shape(&session)
            .with_context(|| format!("beaker cannot use the model {}", file.path.display()))?;
        let metadata = {
            let metadata = session.metadata()?;
            let keys = metadata.custom_keys()?.into_iter();
            keys.filter_map(|key| Some((key.clone(), metadata.custom(&key)?)))
                .collect()
        };
        Ok(Self {
            run: ModelRun::new(file, device),
            opened: Opened {
                metadata,
                shape,
                input_ranks: ranks(session.inputs()),
                output_ranks: ranks(session.outputs()),
                engine: Box::new(Onnx {
                    session: Mutex::new(session),
                    half_input,
                }),
            },
            skipped: 0,
        })
    }

    /// How many dimensions each output has, which tells a detector from a mask or a score.
    pub fn output_ranks(&self) -> Vec<usize> {
        self.opened.output_ranks.clone()
    }

    /// The same for the inputs: one that names species also wants to know the place.
    pub fn input_ranks(&self) -> Vec<usize> {
        self.opened.input_ranks.clone()
    }

    /// Height and width the model wants, or `None` if it takes any size.
    pub fn input_size(&self) -> Option<(usize, usize)> {
        let [_, _, height, width] = self.opened.shape;
        Some((height.try_into().ok()?, width.try_into().ok()?))
    }

    /// A value stored in the model file, such as `beaker.classes`.
    pub fn metadata(&self, key: &str) -> Option<String> {
        self.opened.metadata.get(key).cloned()
    }

    /// The outputs in the model's order, as 32-bit floats. Whole numbers keep their value: a mask
    /// of bytes comes out as 0 to 255. `facts` are for a model with a second input: a row for each
    /// image.
    ///
    /// Several threads may ask at once. They take turns as far as one prediction keeps the device busy.
    pub fn infer(
        &self,
        input: Array4<f32>,
        facts: Option<Array2<f32>>,
    ) -> Result<Vec<ArrayD<f32>>> {
        ensure!(
            fits(self.opened.shape, input.shape()),
            "{} takes an input of {:?} (negative: any size), not {:?}",
            self.run.name,
            self.opened.shape,
            input.shape()
        );
        let outputs = self.opened.engine.infer(input, facts);
        let mut outputs = outputs.with_context(|| Failed {
            what: format!("{} failed", self.run.name),
            device: self.run.device,
        })?;
        outputs.drain(..self.skipped);
        Ok(outputs)
    }
}

impl ModelRun {
    fn new(file: &ModelFile, device: Device) -> Self {
        Self {
            name: file.name.clone(),
            md5: file.md5.clone(),
            device,
            load_seconds: 0.0,
        }
    }
}

/// A model in ONNX Runtime.
struct Onnx {
    session: Mutex<Session>,
    half_input: bool,
}

impl Engine for Onnx {
    /// Models in ONNX Runtime also take turns with each other, so that together they use no more threads
    /// than `Options` allows.
    fn infer(&self, images: Array4<f32>, facts: Option<Array2<f32>>) -> Result<Answer> {
        static TURN: Mutex<()> = Mutex::new(());
        let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
        let mut session = self.session.lock().unwrap_or_else(PoisonError::into_inner);
        run(&mut session, self.half_input, images, facts)
    }
}

fn run(
    session: &mut Session,
    half_input: bool,
    input: Array4<f32>,
    facts: Option<Array2<f32>>,
) -> Result<Vec<ArrayD<f32>>> {
    let input = if half_input {
        Tensor::from_array(input.mapv(f16::from_f32))?.into_dyn()
    } else {
        Tensor::from_array(input)?.into_dyn()
    };
    let mut inputs: Vec<SessionInputValue> = vec![input.into()];
    if let Some(facts) = facts {
        inputs.push(Tensor::from_array(facts)?.into());
    }
    let outputs = session.run(&inputs[..])?;
    outputs.values().map(|output| floats(&output)).collect()
}

/// Opens a model on an NVIDIA card or a Mac's GPU if beaker can use one for it, or else on the CPU. It
/// chooses once: a run that changed the device half-way would give other numbers each time.
fn open_on_fastest(file: &ModelFile, threads: Option<usize>, watch: &Watch) -> Result<Model> {
    let mut has_failed = false;
    let mut not_using = |device, error| {
        has_failed = true;
        log::warn!("Not using {device}: {error:#}");
    };
    if provider(Device::Cuda, None).is_some() {
        match Model::with_onnx(file, Device::Cuda, threads) {
            Ok(model) => return Ok(model),
            Err(error) => not_using(Device::Cuda, error),
        }
    }
    // Not CoreML through ONNX Runtime, which is slower than the CPU with most of beaker's models
    for &way in WAYS {
        match Model::with(way, file, threads, watch) {
            Ok(Some(model)) => return Ok(model),
            Ok(None) => {}
            Err(error) => not_using(way.0, error),
        }
    }
    if has_failed {
        log::warn!("Using the CPU instead for {}", file.name);
    }
    Model::with_onnx(file, Device::Cpu, threads)
}

fn open_on(
    file: &ModelFile,
    device: Device,
    threads: Option<usize>,
    watch: &Watch,
) -> Result<Model> {
    for &way in WAYS.iter().filter(|way| way.0 == device) {
        let model = Model::with(way, file, threads, watch);
        if let Some(model) = model.with_context(|| cannot_open(file, device))? {
            return Ok(model);
        }
    }
    Model::with_onnx(file, device, threads)
}

fn cannot_open(file: &ModelFile, device: Device) -> Failed {
    Failed {
        what: format!("cannot open {}", file.path.display()),
        device,
    }
}

fn open_session(file: &ModelFile, device: Device, threads: Option<usize>) -> Result<Session> {
    let failed = |why: String| {
        let hint = match device {
            Device::Cuda if cfg!(feature = "cuda") => {
                "are the NVIDIA driver, CUDA and cuDNN installed?"
            }
            Device::Cuda => "beaker was built without its feature `cuda`",
            Device::Coreml => "CoreML is part of macOS",
            Device::Auto | Device::Cpu => {
                "is this a whole ONNX file? If beaker downloaded it, delete it to download it again"
            }
        };
        let why = why.trim().trim_end_matches('.');
        anyhow!("{why}; {hint}").context(cannot_open(file, device))
    };
    let cache = match device {
        Device::Coreml if provider(device, None).is_some() => coreml_cache(&file.md5),
        _ => None,
    };
    let accelerator = provider(device, cache.as_deref());
    if accelerator.is_none() && device != Device::Cpu {
        return Err(failed("this beaker cannot use it here".into()));
    }
    start(&file.path, accelerator, threads)
        .or_else(|error| {
            if cache.is_none() {
                return Err(error);
            }
            // Two beakers that compile a model at the same time get in each other's way.
            log::debug!("Trying CoreML without a cache, because of: {error}");
            start(&file.path, provider(device, None), threads)
        })
        .map_err(|error| failed(error.to_string()))
}

/// What makes ONNX Runtime use `device`, if this beaker and this machine can. The CPU needs nothing.
fn provider(
    device: Device,
    #[cfg_attr(not(target_os = "macos"), allow(unused_variables))] coreml_cache: Option<&Path>,
) -> Option<ExecutionProviderDispatch> {
    #[cfg(any(feature = "cuda", target_os = "macos"))]
    use ort::ep::{self, ExecutionProvider};
    match device {
        #[cfg(feature = "cuda")]
        Device::Cuda if ep::CUDA::is_available().unwrap_or(false) => {
            Some(ep::CUDA::default().build().error_on_failure())
        }
        #[cfg(target_os = "macos")]
        Device::Coreml if ep::CoreML::is_available().unwrap_or(false) => {
            let mut provider = ep::CoreML::default();
            if let Some(folder) = coreml_cache {
                provider = provider.with_model_cache_dir(folder.display());
            }
            Some(provider.build().error_on_failure())
        }
        _ => None,
    }
}

/// Where CoreML keeps a model it has compiled. Other models, and other versions of ONNX Runtime
/// (for which beaker's version stands in), need their own.
fn coreml_cache(md5: &str) -> Option<PathBuf> {
    let version = env!("CARGO_PKG_VERSION");
    let folder = dirs::cache_dir()?.join(format!("beaker/coreml/{md5}-{version}"));
    std::fs::create_dir_all(&folder).ok()?;
    Some(folder)
}

/// Opens a model with `accelerator`, and the CPU for whatever that cannot do.
fn start(
    path: &Path,
    accelerator: Option<ExecutionProviderDispatch>,
    threads: Option<usize>,
) -> ort::Result<Session> {
    builder(accelerator, threads)?.commit_from_file(path)
}

pub(crate) fn builder(
    accelerator: Option<ExecutionProviderDispatch>,
    threads: Option<usize>,
) -> ort::Result<SessionBuilder> {
    let cpu = CPU::default().build();
    let providers: Vec<_> = accelerator.into_iter().chain([cpu]).collect();
    // Threads that spin while they wait use a third to a half of a model's CPU time, which the threads
    // that read and write photos need. On a busy machine, the model is hardly faster for it.
    // Without a policy, ort adds CoreML on a Mac, also for the CPU, and compiles the model in each run.
    let mut builder = Session::builder(environment()?)?
        .with_auto_device(AutoDevicePolicy::PreferCPU)?
        .with_execution_providers(providers)?
        .with_intra_op_spinning(false)?;
    if let Some(threads) = threads {
        builder = builder.with_intra_threads(threads)?;
    }
    Ok(builder)
}

/// ONNX Runtime for this process. Sessions keep only a weak reference to it, so it is held here.
fn environment() -> ort::Result<&'static Environment> {
    static ENVIRONMENT: OnceCell<Environment> = OnceCell::new();
    ENVIRONMENT.get_or_try_init(|| {
        let environment = ort::init()
            .with_name("beaker")
            .with_telemetry(false)
            .with_logger(Arc::new(|level, _, _, _, message| {
                log::log!(our_level(level), "ONNX Runtime: {message}")
            }))
            .build()?;
        let wanted = [LogLevel::Verbose, LogLevel::Warning]
            .into_iter()
            .find(|&level| log::log_enabled!(our_level(level)));
        environment.set_log_level(wanted.unwrap_or(LogLevel::Fatal));
        Ok(environment)
    })
}

/// ONNX Runtime is talkative, and what it calls an error also reaches us as an `Err`.
fn our_level(level: LogLevel) -> Level {
    match level {
        LogLevel::Verbose | LogLevel::Info => Level::Trace,
        LogLevel::Warning | LogLevel::Error => Level::Debug,
        LogLevel::Fatal => Level::Error,
    }
}

fn ranks(outlets: &[Outlet]) -> Vec<usize> {
    let rank = |outlet: &Outlet| outlet.dtype().tensor_shape().map_or(0, |shape| shape.len());
    outlets.iter().map(rank).collect()
}

/// The shape of a model's first input, and whether it takes 16-bit floats.
fn image_shape(session: &Session) -> Result<([i64; 4], bool)> {
    let input = session.inputs().first().context("it has no input")?;
    let shape = input.dtype().tensor_shape().map(|shape| shape.to_vec());
    let half = match input.dtype().tensor_type() {
        Some(TensorElementType::Float32) => Some(false),
        Some(TensorElementType::Float16) => Some(true),
        _ => None,
    };
    match (shape.as_deref(), half) {
        (Some(&[batch, channels, height, width]), Some(half)) if channels == 3 || channels < 0 => {
            Ok(([batch, channels, height, width], half))
        }
        _ => bail!(
            "its input is {}, not float images of [batch, 3, height, width]",
            input.dtype()
        ),
    }
}

/// Whether an input of `actual` size suits a model that wants `wanted`, where negative is any size.
fn fits(wanted: [i64; 4], actual: &[usize]) -> bool {
    wanted
        .iter()
        .zip(actual)
        .all(|(&wanted, &actual)| wanted < 0 || wanted == actual as i64)
}

fn floats(output: &DynValue) -> Result<ArrayD<f32>> {
    Ok(match output.dtype().tensor_type() {
        Some(TensorElementType::Float32) => output.try_extract_array::<f32>()?.to_owned(),
        Some(TensorElementType::Float16) => output.try_extract_array::<f16>()?.mapv(f16::to_f32),
        Some(TensorElementType::Uint8) => output.try_extract_array::<u8>()?.mapv(f32::from),
        _ => bail!("beaker cannot read a model output of {}", output.dtype()),
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::models::Role;

    // Types of numbers in an ONNX file
    pub const FLOAT: u64 = 1;
    const UINT8: u64 = 2;
    const INT64: u64 = 7;
    const FLOAT16: u64 = 10;

    fn number(field: u64, value: u64) -> Vec<u8> {
        [varint(field << 3), varint(value)].concat()
    }

    fn varint(mut value: u64) -> Vec<u8> {
        let mut bytes = Vec::new();
        while value >= 128 {
            bytes.push(value as u8 | 128);
            value >>= 7;
        }
        bytes.push(value as u8);
        bytes
    }

    fn part(field: u64, content: &[&[u8]]) -> Vec<u8> {
        let content = content.concat();
        let head = [varint(field << 3 | 2), varint(content.len() as u64)].concat();
        [head, content].concat()
    }

    /// An input or output of a graph. Sizes that are `None` are free.
    pub fn tensor(name: &str, kind: u64, shape: &[Option<u64>]) -> Vec<u8> {
        let sizes = shape
            .iter()
            .map(|size| size.map_or(vec![], |size| number(1, size)));
        let sizes: Vec<u8> = sizes.flat_map(|size| part(1, &[&size])).collect();
        let kind = part(1, &[&number(1, kind), &part(2, &[&sizes])]);
        [part(1, &[name.as_bytes()]), part(2, &[&kind])].concat()
    }

    /// A step of a graph, with attributes that are whole numbers.
    pub fn node(operation: &str, from: &str, to: &str, attributes: &[(&str, u64)]) -> Vec<u8> {
        let mut node = part(1, &[from.as_bytes()]);
        node.extend(part(2, &[to.as_bytes()]));
        node.extend(part(4, &[operation.as_bytes()]));
        for (name, value) in attributes {
            let name = part(1, &[name.as_bytes()]);
            node.extend(part(5, &[&name, &number(3, *value), &number(20, 2)]));
        }
        node
    }

    /// A small ONNX file, written by hand.
    pub fn onnx(
        nodes: &[Vec<u8>],
        inputs: &[Vec<u8>],
        outputs: &[Vec<u8>],
        metadata: &[(&str, &str)],
    ) -> Vec<u8> {
        let list = |field: u64, items: &[Vec<u8>]| -> Vec<u8> {
            items.iter().flat_map(|item| part(field, &[item])).collect()
        };
        let name = part(2, &[b"graph"]);
        let graph = [list(1, nodes), name, list(11, inputs), list(12, outputs)].concat();
        let metadata: Vec<Vec<u8>> = (metadata.iter())
            .map(|(key, value)| [part(1, &[key.as_bytes()]), part(2, &[value.as_bytes()])].concat())
            .collect();
        let opset = part(8, &[&number(2, 17)]);
        [number(1, 8), part(7, &[&graph]), opset, list(14, &metadata)].concat()
    }

    /// Each output is the input, cast to the output's type.
    fn onnx_file(input: u64, shape: [Option<u64>; 4], outputs: &[u64]) -> Vec<u8> {
        let name = |index: usize| format!("output{index}");
        let numbered = || outputs.iter().enumerate();
        let casts = numbered().map(|(k, &kind)| node("Cast", "photo", &name(k), &[("to", kind)]));
        let declared = numbered().map(|(k, &kind)| tensor(&name(k), kind, &shape));
        onnx(
            &casts.collect::<Vec<_>>(),
            &[tensor("photo", input, &shape)],
            &declared.collect::<Vec<_>>(),
            &[("beaker.classes", "bird,tête")],
        )
    }

    fn saved(folder: &Path, role: Role, content: &[u8]) -> Result<ModelFile> {
        let path = folder.join(format!("{}.onnx", role.name()));
        fs::write(&path, content)?;
        Ok(ModelFile {
            role,
            path,
            name: "test".into(),
            md5: format!("{:x}", md5::compute(content)),
        })
    }

    pub fn open(content: &[u8], device: Device) -> Result<Model> {
        let folder = tempfile::tempdir()?;
        let file = saved(folder.path(), Role::Detect, content)?;
        let threads = Some(1);
        Model::open(&file, Options { device, threads }, &Watch::default())
    }

    const TWO_BY_TWO: [Option<u64>; 4] = [Some(1), Some(3), Some(2), Some(2)];

    fn input() -> Array4<f32> {
        Array4::from_shape_fn((1, 3, 2, 2), |(_, c, y, x)| (4 * c + 2 * y + x) as f32)
    }

    #[test]
    fn outputs_of_all_types_become_floats_in_order() {
        let file = onnx_file(FLOAT, TWO_BY_TWO, &[FLOAT16, UINT8, FLOAT]);
        let model = open(&file, Device::Cpu).unwrap();
        let input = input() + 0.5;
        let outputs = model.infer(input.clone(), None).unwrap();
        assert_eq!(outputs[0], input.clone().into_dyn());
        assert_eq!(outputs[1], input.mapv(f32::floor).into_dyn());
        assert_eq!(outputs[2], input.into_dyn());
    }

    #[test]
    fn a_model_may_take_16_bit_floats() {
        let file = onnx_file(FLOAT16, TWO_BY_TWO, &[FLOAT]);
        let model = open(&file, Device::Cpu).unwrap();
        assert_eq!(model.infer(input(), None).unwrap(), [input().into_dyn()]);
    }

    #[test]
    fn inputs_of_the_wrong_size_are_refused() {
        let model = open(&onnx_file(FLOAT, TWO_BY_TWO, &[FLOAT]), Device::Cpu).unwrap();
        assert_eq!(model.input_size(), Some((2, 2)));
        let error = model.infer(Array4::zeros((1, 3, 2, 4)), None).unwrap_err();
        assert!(error.to_string().contains("[1, 3, 2, 4]"), "{error}");
    }

    #[test]
    fn a_model_may_take_any_size() {
        let shape = [None, Some(3), None, None];
        let model = open(&onnx_file(FLOAT, shape, &[FLOAT]), Device::Cpu).unwrap();
        assert_eq!(model.input_size(), None);
        let outputs = model.infer(Array4::zeros((2, 3, 5, 7)), None).unwrap();
        assert_eq!(outputs[0].shape(), [2, 3, 5, 7]);
    }

    #[test]
    fn metadata_is_read() {
        let model = open(&onnx_file(FLOAT, TWO_BY_TWO, &[FLOAT]), Device::Cpu).unwrap();
        assert_eq!(model.metadata("beaker.classes").unwrap(), "bird,tête");
        assert_eq!(model.metadata("beaker.threshold"), None);
    }

    #[test]
    fn an_add_on_continues_the_model_that_it_was_made_for() {
        let folder = tempfile::tempdir().unwrap();
        let output = |name| tensor(name, FLOAT, &TWO_BY_TWO);
        let base = onnx(
            &[node("Neg", "photo", "negative", &[])],
            &[tensor("photo", FLOAT, &TWO_BY_TWO)],
            &[output("negative")],
            &[("beaker.classes", "bird")],
        );
        let base = saved(folder.path(), Role::Detect, &base).unwrap();
        let open = |md5: &str| {
            let facts = [("joints.base_md5", md5), ("joints.outputs", "size")];
            let steps = [node("Abs", "negative", "size", &[])];
            let add_on = onnx(&steps, &[], &[output("size")], &facts);
            let add_on = saved(folder.path(), Role::Joints, &add_on)?;
            Model::open_add_on(&base, &add_on, Some(1), &Watch::default())
        };
        let model = open(&base.md5).unwrap();
        assert_eq!(model.output_ranks(), [4], "only its own output");
        assert_eq!(model.infer(-input(), None).unwrap(), [input().into_dyn()]);
        let error = open(&"0".repeat(32)).err().unwrap().to_string();
        assert!(error.contains("made for another version"), "{error}");
    }

    #[test]
    fn unsuitable_models_are_refused_when_opened() {
        let grey = [Some(1), Some(1), Some(2), Some(2)];
        for file in [
            onnx_file(INT64, TWO_BY_TWO, &[FLOAT]),
            onnx_file(FLOAT, grey, &[FLOAT]),
        ] {
            let error = open(&file, Device::Cpu).err().unwrap();
            assert!(format!("{error:#}").contains("not float images"));
        }
        assert!(open(b"<html>", Device::Cpu).is_err());
    }

    #[test]
    fn auto_says_what_it_chose() {
        let model = open(&onnx_file(FLOAT, TWO_BY_TWO, &[FLOAT]), Device::Auto).unwrap();
        assert_ne!(model.run.device, Device::Auto);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn an_error_says_which_device_is_missing() {
        let file = onnx_file(FLOAT, TWO_BY_TWO, &[FLOAT]);
        let error = open(&file, Device::Coreml).err().unwrap();
        let failed: &Failed = error.downcast_ref().unwrap();
        assert_eq!(failed.device, Device::Coreml, "{error:#}");
        #[cfg(not(feature = "cuda"))]
        assert!(open(&file, Device::Cuda).is_err());
    }
}
