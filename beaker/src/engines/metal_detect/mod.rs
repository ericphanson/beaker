#![cfg(target_os = "macos")]
//! The released detector on the GPU of an M5, by hand and without Core ML: about twice as fast.
//!
//! It is written for one model and for hardware that begins with the M5. Everything else runs as if it were not there.
//!
//! **To remove it**, when there is a new detector or Core ML has become as fast: delete this folder, and what
//! `git grep metal_detect` finds. `evaluation/speed/METAL-PLAN.md` tells why it is as it is, and the branch
//! `eph/metal-detect` has the experiments that led to it.

mod gpu;
mod network;
mod weights;

use std::fs;

use anyhow::{bail, ensure, Context, Result};
use ndarray::{Array2, Array4, ArrayD};
use objc2_foundation::{NSOperatingSystemVersion, NSProcessInfo};
use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice, MTLGPUFamily};

use crate::models::ModelFile;
use crate::watch::{Event, Watch};

use super::check::{Check, Verdict, WRONG};
use super::metadata::metadata;
use super::{Answer, Engine, Opened, Other};
use gpu::{Gpu, Unfit};
use network::{OUTPUTS, SIDE};

/// The MD5 of the detector that this is written for.
const MODEL: &str = "1320f5f27b3682a1837531ac303c54ea";
const SHADERS: &str = include_str!("shaders.metal");
/// All that decides about the answers.
const SOURCES: [&str; 5] = [
    MODEL,
    SHADERS,
    include_str!("gpu.rs"),
    include_str!("network.rs"),
    include_str!("weights.rs"),
];

/// Opens the detector, if this Mac can run it.
///
/// This goes on before the first photo, not beside it as with Core ML: it takes about 50 ms, and if it fails, beaker can
/// still choose Core ML.
pub fn open(file: &ModelFile, watch: &Watch, other: Other) -> Result<Option<Opened>> {
    // The shaders use tensors, which came with it
    const MACOS: NSOperatingSystemVersion = NSOperatingSystemVersion {
        majorVersion: 26,
        minorVersion: 0,
        patchVersion: 0,
    };
    let system = NSProcessInfo::processInfo();
    if file.md5 != MODEL || !system.isOperatingSystemAtLeastVersion(MACOS) {
        return Ok(None);
    }
    // The first with hardware for products of matrices. The same calls work on older ones, but slowly.
    let gpu = MTLCreateSystemDefaultDevice();
    let Some(gpu) = gpu.filter(|gpu| gpu.supportsFamily(MTLGPUFamily::Apple10)) else {
        return Ok(None);
    };
    let folder = dirs::cache_dir().context("this user has no cache folder")?;
    let folder = folder.join("beaker/metal_detect");
    // Another version of this engine has a note of its own
    let engine = format!("{:x}", md5::compute(SOURCES.concat()));
    let check = Check::new(&folder, &engine, &gpu.name().to_string());
    match check.verdict() {
        Some(Verdict::Right(_)) => {}
        Some(Verdict::Wrong) => {
            log::debug!("The detector's own engine does not work on this Mac");
            return Ok(None);
        }
        None => watch.tell(Event::Preparing { role: file.role }),
    }

    let shape = [1, 3, SIDE as i64, SIDE as i64];
    let opened = Gpu::open(&gpu, SHADERS, fs::read(&file.path)?).and_then(|engine| {
        let ours = |images, facts| engine.infer(images, facts);
        ensure!(
            check.is_right(shape, None, ours, &other)?,
            Unfit::new(WRONG)
        );
        Ok(engine)
    });
    let engine = match opened {
        Ok(engine) => Box::new(engine),
        Err(error) => {
            if error.is::<Unfit>() {
                check.refuse();
            }
            bail!(error);
        }
    };
    Ok(Some(Opened {
        engine,
        shape,
        input_ranks: vec![4],
        output_ranks: OUTPUTS.map(<[usize]>::len).to_vec(),
        metadata: metadata(&file.path)?,
    }))
}

impl Engine for Gpu {
    fn infer(&self, images: Array4<f32>, _: Option<Array2<f32>>) -> Result<Answer> {
        let images = images.as_standard_layout();
        let photo = images.as_slice().context("the photo is not in one piece")?;
        let outputs = self.predict(photo)?.into_iter().zip(OUTPUTS);
        outputs
            .map(|(numbers, shape)| Ok(ArrayD::from_shape_vec(shape, numbers)?))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{is_known, locate, Choice, Role};
    use crate::session::{Device, Model, Options};
    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;
    use std::collections::HashSet;
    use std::thread;

    #[test]
    fn it_is_for_a_model_that_beaker_downloads() {
        assert!(is_known(MODEL), "delete this folder, or make it anew");
    }

    type Metal = Retained<ProtocolObject<dyn MTLDevice>>;

    /// The GPU and the detector's file, or `None` where the engine cannot run.
    fn here() -> Option<(Metal, ModelFile)> {
        let gpu = MTLCreateSystemDefaultDevice();
        let gpu = gpu.filter(|gpu| gpu.supportsFamily(MTLGPUFamily::Apple10));
        if gpu.is_none() {
            eprintln!("not tested: this needs an M5");
        }
        Some((
            gpu?,
            locate(Role::Detect, &Choice::default(), &Watch::default()).unwrap(),
        ))
    }

    /// Photos of nothing, each another.
    fn photo(k: usize) -> Vec<f32> {
        let value = |i: usize| ((i * (k + 1)) % 1009) as f32 / 250.0 - 2.0;
        (0..gpu::PHOTO).map(value).collect()
    }

    #[test]
    #[ignore = "needs the detector and an M5"]
    fn it_answers_as_the_processor_does() {
        let Some((gpu, file)) = here() else { return };
        let folder = tempfile::tempdir().unwrap();
        let check = Check::new(folder.path(), "note", "test");
        let engine = Gpu::open(&gpu, SHADERS, fs::read(&file.path).unwrap()).unwrap();
        let (device, threads) = (Device::Cpu, None);
        let processor = Model::open(&file, Options { device, threads }, &Watch::default()).unwrap();
        let other: Other = Box::new(move |images, facts| processor.infer(images, facts));
        let ours = |images, facts| engine.infer(images, facts);
        assert!(check
            .is_right([1, 3, 576, 576], None, ours, &other)
            .unwrap());
        // The next time it is not asked
        let nobody: Other = Box::new(|_, _| bail!("asked"));
        assert!(check
            .is_right([1, 3, 576, 576], None, ours, &nobody)
            .unwrap());
    }

    #[test]
    #[ignore = "needs the detector and an M5"]
    fn photos_do_not_disturb_each_other() {
        let Some((gpu, file)) = here() else { return };
        let engine = Gpu::open(&gpu, SHADERS, fs::read(&file.path).unwrap()).unwrap();
        let photos: Vec<_> = (0..5).map(photo).collect();
        let alone: Vec<_> = photos
            .iter()
            .map(|photo| engine.predict(photo).unwrap())
            .collect();
        thread::scope(|scope| {
            for first in 0..8 {
                let (engine, photos, alone) = (&engine, &photos, &alone);
                scope.spawn(move || {
                    for k in (first..first + 40).map(|k| k % 5) {
                        assert!(engine.predict(&photos[k]).unwrap() == alone[k], "photo {k}");
                    }
                });
            }
        });
        engine.check_zeros();
    }

    #[test]
    #[ignore = "needs the detector and an M5"]
    fn shaders_that_do_not_fit_are_noticed() {
        let Some((gpu, file)) = here() else { return };
        let open = |shaders: &str| Gpu::open(&gpu, shaders, fs::read(&file.path).unwrap());
        let lane = "ushort(i / 2 % 4 + i / 16 * 4)";
        for (from, to) in [("kernel void", "colonel void"), (lane, "ushort(i / 2 % 4)")] {
            assert!(SHADERS.contains(from));
            let error = open(&SHADERS.replace(from, to)).err().unwrap();
            assert!(error.is::<Unfit>(), "{error:#}");
        }
    }

    #[test]
    fn each_pass_has_a_shader_with_as_many_buffers() {
        let network = network::Network::new();
        let kernels: HashSet<_> = network.passes.iter().map(|pass| pass.kernel).collect();
        for kernel in kernels {
            let plain = format!("kernel void {kernel}(");
            // Or a template: KERNEL(join, leave<...>)
            let of_template = |rest: &str| {
                let name = rest.trim_start().split('<').next().unwrap().to_owned();
                format!("void {name}(")
            };
            let start = SHADERS.split_once(&format!("KERNEL({kernel},"));
            let start = start.map_or(plain, |(_, rest)| of_template(rest));
            let (_, shader) = SHADERS
                .split_once(&start)
                .unwrap_or_else(|| panic!("no {start}"));
            let arguments = shader.split_once('{').unwrap().0;
            for pass in network.passes.iter().filter(|pass| pass.kernel == kernel) {
                assert_eq!(
                    arguments.matches("[[buffer(").count(),
                    pass.spans.len(),
                    "{kernel}"
                );
                let shared = arguments.matches("[[threadgroup(").count();
                assert_eq!(shared, pass.shared.len(), "{kernel}");
            }
        }
    }
}
