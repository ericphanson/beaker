//! The network on the GPU: opening it, and asking it about a photo.
//!
//! Metal does not track the memory here, so this file keeps the order. Within a photo a pass waits for those before it
//! that `network.rs` says it needs. Each photo has its own memory, which is lent out until the GPU is done with it.

use std::collections::HashMap;
use std::fmt;
use std::slice;
use std::sync::{Condvar, Mutex, PoisonError};

use anyhow::{anyhow, bail, ensure, Context, Result};
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSError, NSString};
use objc2_metal::{
    MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineDescriptor,
    MTLComputePipelineState, MTLDevice, MTLDispatchType, MTLLanguageVersion, MTLLibrary,
    MTLPipelineOption, MTLResourceOptions, MTLSize,
};
use rayon::prelude::*;

use super::network::{At, Buffer, Network, ROWS, SIDE};
use super::weights::Onnx;

/// The numbers of a photo: 3 channels, each with `SIDE` rows of `SIDE`.
pub const PHOTO: usize = 3 * SIDE * SIDE;

/// Photos on the GPU at once, so that it need not wait for the next. On an M5 Max two take 5% longer than three, and
/// four are no faster.
const AT_ONCE: usize = 3;

type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type Encoder = ProtocolObject<dyn MTLComputeCommandEncoder>;

/// Why the engine can never work with this GPU and this version of macOS.
#[derive(Debug)]
pub struct Unfit(String);

impl Unfit {
    pub fn new(why: &str) -> Self {
        Self(why.into())
    }
}

impl fmt::Display for Unfit {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Unfit {}

pub struct Gpu {
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    network: Network,
    /// One for each pass.
    pipelines: Vec<Pipeline>,
    weights: Memory,
    idle: Mutex<Vec<Memory>>,
    returned: Condvar,
}

/// A buffer that the processor sees too.
struct Memory(Retained<ProtocolObject<dyn MTLBuffer>>);

// SAFETY: Metal's buffers may be used on any thread. Who writes when is up to beaker: the weights are only read once
// the engine is open, and the memory of a photo belongs to one thread at a time.
unsafe impl Send for Memory {}
unsafe impl Sync for Memory {}

impl Memory {
    /// All zeros. The network counts on it: some numbers are read that nothing writes.
    fn new(gpu: &ProtocolObject<dyn MTLDevice>, bytes: usize) -> Result<Self> {
        let how =
            MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked;
        let buffer = gpu.newBufferWithLength_options(bytes, how);
        Ok(Self(buffer.context("the GPU has no memory left")?))
    }

    /// # Safety
    /// The GPU must not write to it meanwhile.
    unsafe fn bytes(&self) -> &[u8] {
        slice::from_raw_parts(self.0.contents().as_ptr().cast(), self.0.length())
    }

    /// # Safety
    /// The GPU must not use it meanwhile.
    unsafe fn bytes_mut(&mut self) -> &mut [u8] {
        slice::from_raw_parts_mut(self.0.contents().as_ptr().cast(), self.0.length())
    }
}

/// Boxes, scores and directions: 4, 4 and 2 numbers for each of the `ROWS` boxes.
pub type Answer = [Vec<f32>; 3];

impl Gpu {
    /// Errors that hold `Unfit` will come again each time.
    pub fn open(gpu: &ProtocolObject<dyn MTLDevice>, shaders: &str, onnx: Vec<u8>) -> Result<Self> {
        let network = Network::new();
        let (pipelines, weights) = rayon::join(
            || compile(gpu, shaders, &network),
            || {
                let mut weights = Memory::new(gpu, network.weights.bytes)?;
                // SAFETY: the GPU does not know of it yet.
                let to = unsafe { weights.bytes_mut() };
                network.weights.write(&Onnx::read(onnx)?, to)?;
                anyhow::Ok(weights)
            },
        );
        let idle: Result<_> = (0..AT_ONCE)
            .map(|_| Memory::new(gpu, network.work))
            .collect();
        let mut pipelines = pipelines?;
        let layout = pipelines.remove("layout").context("no layout")?;
        let of_passes = network.passes.iter().map(|pass| {
            let pipeline = &pipelines[pass.kernel];
            if pipeline.maxTotalThreadsPerThreadgroup() < pass.threads {
                bail!(Unfit::new("it runs too few threads together"));
            }
            Ok(pipeline.clone())
        });
        let opened = Self {
            queue: gpu.newCommandQueue().context("the GPU takes no work")?,
            pipelines: of_passes.collect::<Result<_>>()?,
            weights: weights?,
            idle: Mutex::new(idle?),
            returned: Condvar::new(),
            network,
        };
        opened.check_layout(gpu, &layout)?;
        Ok(opened)
    }

    /// The answer for a photo, given as `PHOTO` numbers. Several threads may ask at once.
    pub fn predict(&self, photo: &[f32]) -> Result<Answer> {
        ensure!(photo.len() == PHOTO, "the photo has the wrong size");
        let mut memory = self.borrow();
        let answer = self.ask(&mut memory, photo);
        // Also after an error: the GPU is done with it
        self.idle
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(memory);
        self.returned.notify_one();
        answer
    }

    fn borrow(&self) -> Memory {
        let mut idle = self.idle.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if let Some(memory) = idle.pop() {
                return memory;
            }
            idle = self
                .returned
                .wait(idle)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn ask(&self, memory: &mut Memory, photo: &[f32]) -> Result<Answer> {
        // SAFETY: the GPU does not use it: it is lent to this thread, and `run` has returned for the photo before.
        let start = &mut unsafe { memory.bytes_mut() }[self.network.photo.offset..];
        for (to, value) in start.as_chunks_mut().0.iter_mut().zip(photo) {
            *to = value.to_ne_bytes();
        }
        run(&self.queue, |encoder| {
            for (pass, pipeline) in self.network.passes.iter().zip(&self.pipelines) {
                if pass.waits {
                    encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                }
                encoder.setComputePipelineState(pipeline);
                for (k, span) in pass.spans.iter().enumerate() {
                    let buffer = match span.at.buffer {
                        Buffer::Weights => &self.weights,
                        Buffer::Work => &*memory,
                    };
                    // SAFETY: the network keeps each span within its buffer, and the shader has as many.
                    unsafe {
                        encoder.setBuffer_offset_atIndex(Some(&buffer.0), span.at.offset, k);
                    }
                }
                for (k, &bytes) in pass.shared.iter().enumerate() {
                    // SAFETY: as above.
                    unsafe { encoder.setThreadgroupMemoryLength_atIndex(bytes, k) };
                }
                let [width, height, depth] = pass.groups;
                encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width,
                        height,
                        depth,
                    },
                    in_a_row(pass.threads),
                );
            }
        })?;
        // SAFETY: the GPU is done.
        let bytes = unsafe { memory.bytes() };
        let numbers = |at: At, count: usize| {
            let numbers = bytes[at.offset..][..4 * count].as_chunks().0;
            numbers
                .iter()
                .map(|&number| f32::from_ne_bytes(number))
                .collect()
        };
        let Network {
            boxes,
            logits,
            directions,
            ..
        } = self.network;
        Ok([
            numbers(boxes, 4 * ROWS),
            numbers(logits, 4 * ROWS),
            numbers(directions, 2 * ROWS),
        ])
    }

    /// The shaders know by heart in which registers the GPU keeps the parts of a matrix. That may change with the
    /// GPU and with macOS.
    fn check_layout(&self, gpu: &ProtocolObject<dyn MTLDevice>, layout: &Pipeline) -> Result<()> {
        let wrong = Memory::new(gpu, 4)?;
        run(&self.queue, |encoder| {
            encoder.setComputePipelineState(layout);
            // SAFETY: the shader has one buffer, of four bytes.
            unsafe { encoder.setBuffer_offset_atIndex(Some(&wrong.0), 0, 0) };
            encoder.dispatchThreadgroups_threadsPerThreadgroup(in_a_row(1), in_a_row(32));
        })?;
        // SAFETY: the GPU is done.
        if unsafe { wrong.bytes() } != [0; 4] {
            bail!(Unfit::new("it keeps matrices in another order"));
        }
        Ok(())
    }
}

fn in_a_row(width: usize) -> MTLSize {
    MTLSize {
        width,
        height: 1,
        depth: 1,
    }
}

/// Gives the GPU what `encode` says, and waits until it is done. Then it does not use the buffers any more, with or without
/// an error.
fn run(queue: &ProtocolObject<dyn MTLCommandQueue>, encode: impl FnOnce(&Encoder)) -> Result<()> {
    // Threads of beaker have no pool of their own
    autoreleasepool(|_| {
        let commands = queue
            .commandBuffer()
            .context("the GPU takes no more work")?;
        let encoder = commands.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent);
        let encoder = encoder.context("the GPU takes no more work")?;
        encode(&encoder);
        encoder.endEncoding();
        commands.commit();
        commands.waitUntilCompleted();
        if commands.status() != MTLCommandBufferStatus::Completed {
            let why = commands.error().map(|error| error.localizedDescription());
            bail!(
                "the GPU gave up: {}",
                why.map_or("no reason".into(), |why| why.to_string())
            );
        }
        Ok(())
    })
}

/// The shaders of all passes, and `layout`. The first time on this version of macOS that takes a second, and later
/// macOS has them ready.
fn compile(
    gpu: &ProtocolObject<dyn MTLDevice>,
    shaders: &str,
    network: &Network,
) -> Result<HashMap<&'static str, Pipeline>> {
    let text = |error: Retained<NSError>| error.localizedDescription().to_string();
    let options = MTLCompileOptions::new();
    options.setLanguageVersion(MTLLanguageVersion::Version4_0);
    let shaders = NSString::from_str(shaders);
    let library = gpu.newLibraryWithSource_options_error(&shaders, Some(&options));
    let library = library.map_err(|error| {
        let why = text(error);
        // With a place in the source it will not compile the next time either. Without one, the compiler
        // could not be started, although the error has the same code.
        match why.contains("program_source:") {
            true => anyhow!(Unfit::new(&why)),
            false => anyhow!(why),
        }
    })?;
    let mut kernels: Vec<_> = network.passes.iter().map(|pass| pass.kernel).collect();
    kernels.push("layout");
    kernels.sort_unstable();
    kernels.dedup();
    let pipelines = kernels.into_par_iter().map(|kernel| {
        autoreleasepool(|_| {
            let function = library.newFunctionWithName(&NSString::from_str(kernel));
            let function = function.with_context(|| format!("no shader {kernel}"))?;
            let how = MTLComputePipelineDescriptor::new();
            how.setComputeFunction(Some(&function));
            // SAFETY: a promise, kept by the network: its passes have 32 threads to a group, or a multiple.
            unsafe { how.setThreadGroupSizeIsMultipleOfThreadExecutionWidth(true) };
            let pipeline = gpu.newComputePipelineStateWithDescriptor_options_reflection_error(
                &how,
                MTLPipelineOption::None,
                None,
            );
            Ok((kernel, pipeline.map_err(|error| anyhow!(text(error)))?))
        })
    });
    pipelines.collect()
}

#[cfg(test)]
impl Gpu {
    /// What nothing writes must still be 0 after some photos.
    pub fn check_zeros(&self) {
        for memory in self.idle.lock().unwrap().iter() {
            // SAFETY: no photo is under way, because all the memory is here or belongs to other threads.
            let bytes = unsafe { memory.bytes() };
            for (at, count) in self.network.zeros() {
                assert!(bytes[at.offset..][..count].iter().all(|&byte| byte == 0));
            }
        }
    }
}
