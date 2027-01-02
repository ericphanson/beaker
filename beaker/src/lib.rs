//! Detect birds in photos, identify their species, measure how sharp they are, pick the best shots of a series, and
//! remove the background.
//!
//! This example detects the birds in a photo and crops each of them:
//!
//! ```no_run
//! use beaker::detector::Detector;
//! use beaker::models::{self, Choice, Role};
//! use beaker::session::{Model, Options};
//! use beaker::watch::Watch;
//! use beaker::{outputs, photo};
//!
//! # fn main() -> anyhow::Result<()> {
//! let watch = Watch::default(); // use your own `Watch` to show progress or to cancel
//! let file = models::locate(Role::Detect, &Choice::default(), &watch)?; // downloads the model the first time
//! let detector = Detector::new(Model::open(&file, Options::default(), &watch)?)?;
//!
//! let photo = photo::read("magpie.jpg".as_ref())?; // or photo::decode(&bytes, "magpie.jpg".as_ref())
//! for bird in detector.find(&photo, Default::default())?.birds {
//!     println!("{:?}, {:?}", bird.body.bbox, bird.sharpness);
//!     if let Some(crop) = photo.crop(bird.body.bbox, 0.25, false) {
//!         let jpeg: Vec<u8> = outputs::encode(&crop, "jpg", Some(&photo), None)?;
//!     }
//! }
//! # Ok(())
//! # }
//! ```
//!
//! The other models work in the same way: load the model once, and then run it on each photo. [`species::Namer`]
//! identifies the birds that the detector has found, [`cutout::Cutter`] removes the background, and [`quality::Scorer`]
//! scores the technical quality of a photo. [`series::rank`] and [`sharpness`] do not need a model. See
//! `examples/names.rs` for a small program that detects and identifies birds.
//!
//! # Using beaker in your own program
//!
//! - **Files:** [`photo::decode`] and [`outputs::encode`] work on bytes in memory, so you do not have to use files. If
//!   you do, [`photo::find`] finds the photos in directories, and [`outputs::Outputs`] chooses output paths that do not
//!   overwrite other files.
//! - **Many photos:** [`pipeline::run`] processes several photos in parallel. It returns the results in order, limits
//!   the memory use, and turns errors and panics into the result of the affected photo.
//! - **Threads:** you can use a model from several threads. ONNX Runtime only runs one model at a time, so the calls
//!   take turns, even if they use different models, and loading a model twice does not make it faster. Load each model
//!   only once, and set the number of threads with [`session::Options::threads`]. On the GPU of a Mac, different models
//!   can run at the same time. Decoding and resizing photos uses the global thread pool of rayon, which you can
//!   configure yourself.
//! - **Environment variables:** beaker's own environment variables are only read by [`models::Choice::from_env`]. Use it
//!   if your program should use the same models as the `beaker` command. Models are stored in the user's cache directory,
//!   unless you set [`models::Choice::cache`]. Downloads always use the proxy settings from the environment, such as
//!   `HTTPS_PROXY`.
//! - **Exiting:** if a thread is still loading a model, wait for it before you return from `main`. Otherwise ONNX
//!   Runtime can crash.
//! - **ONNX Runtime:** beaker depends on an exact version of the `ort` crate, because it is a release candidate. If you
//!   use `ort` as well, you need the same version.
//! - **Privacy:** images created from a photo keep its EXIF data, including the GPS location. To remove it, set
//!   [`photo::Photo::exif`] to `None` before saving them. The color profile is stored separately and is not affected.
//! - **License of the models:** the models for detecting and identifying birds may only be used for non-commercial
//!   purposes. See the README for the terms.
//!
//! From other languages, you can run `beaker identify --json` as a subprocess and send it one line of JSON per photo, as
//! described in `docs/guide/json.md`. The structure of the code is described in `docs/development/architecture.md`.

#[cfg(any(target_os = "macos", target_arch = "wasm32", test))]
mod agree;
mod ask;
pub mod collage;
pub mod colors;
pub mod cutout;
pub mod detector;
#[cfg(not(target_arch = "wasm32"))]
mod engines;
mod families;
pub mod geometry;
mod input;
pub mod joints;
pub mod mark;
pub mod models;
pub mod outputs;
pub mod overlay;
pub mod photo;
pub mod pipeline;
pub mod quality;
pub mod record;
pub mod scene;
pub mod series;
#[cfg(not(target_arch = "wasm32"))]
pub mod session;
#[cfg(target_arch = "wasm32")]
#[path = "session_web.rs"]
pub mod session;
pub mod sharpness;
pub mod sidecar;
#[doc(hidden)]
pub mod sort;
pub mod species;
pub mod surfaces;
pub mod traits;
pub mod watch;

/// Moving the birds that [`collage::cut_out`] has cut out of photos, in a collage or through a scene.
pub use beaker_animation as animation;

/// Formats a number with a noun, such as `1 bird` or `1,240 birds`.
pub fn count(n: usize, noun: &str) -> String {
    let number = watch::grouped(n as u64);
    format!("{number} {noun}{}", if n == 1 { "" } else { "s" })
}
