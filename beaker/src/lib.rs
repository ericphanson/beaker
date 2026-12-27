//! Finds birds in photos, names them, judges how sharp they are, picks the best shot of a series and
//! cuts birds out.
//!
//! ```no_run
//! use beaker::detector::Detector;
//! use beaker::models::{self, Choice, Role};
//! use beaker::session::{Model, Options};
//! use beaker::watch::Watch;
//! use beaker::{outputs, photo};
//!
//! # fn main() -> anyhow::Result<()> {
//! let watch = Watch::default(); // or one that hears what beaker does, and can stop it
//! let file = models::locate(Role::Detect, &Choice::default(), &watch)?; // downloads it the first time
//! let detector = Detector::new(Model::open(&file, Options::default(), &watch)?)?;
//!
//! let photo = photo::read("magpie.jpg".as_ref())?; // or photo::decode(&bytes, "magpie.jpg".as_ref())
//! for bird in detector.find(&photo, Default::default())? {
//!     println!("{:?}, {:?}", bird.body.bbox, bird.sharpness);
//!     if let Some(crop) = photo.crop(bird.body.bbox, 0.25, false) {
//!         let jpeg: Vec<u8> = outputs::encode(&crop, "jpg", Some(&photo), None)?;
//!     }
//! }
//! # Ok(())
//! # }
//! ```
//!
//! Every part works like this one: open a model once, then ask it about each photo. [`species::Namer`] names the
//! birds that a detector found, [`cutout::Cutter`] cuts them out, and [`quality::Scorer`] scores photos.
//! [`series::rank`] and [`sharpness`] need no model. `examples/names.rs` is a small program that uses two of them.
//!
//! # In your own program
//!
//! - **Files are a layer on top.** [`photo::decode`] and [`outputs::encode`] take and give bytes. For files,
//!   [`photo::find`] finds photos in folders, and [`outputs::Outputs`] chooses names under which nothing is lost.
//! - **Many photos:** [`pipeline::run`] takes several at once, keeps their order and the memory within bounds, and
//!   makes an error or a panic the result of that photo alone. Several threads may ask an open model, but all models
//!   take turns: open each once, and give it the threads in [`session::Options::threads`].
//! - **The environment:** beaker's own variables are read only by [`models::Choice::from_env`], with which a program
//!   uses the same models as the command `beaker`. The user's cache folder and a proxy are found as usual;
//!   [`models::Choice::cache`] names another folder.
//! - **Other threads:** photos are read and shrunk in rayon's global pool, which is yours to set up.
//! - **Before you leave `main`**, wait for threads that open a model. ONNX Runtime can crash if the process ends
//!   under it.
//! - **ONNX Runtime** comes through one exact version of the crate `ort`, a release candidate. If you use `ort`
//!   too, ask for the same.
//! - **The place** where a photo was taken stays in the EXIF data of the pictures made from it. If they are for
//!   others, set [`photo::Photo::exif`] to `None` first. The colour profile, which they need, stays.
//! - **The models** for finding and naming birds are for non-commercial use only; the README has the terms.
//! - Errors say what is wrong. What to do about it is said where it does not depend on the program.
//!
//! In another language, keep the command `beaker identify --json` running, and give it a line for each photo:
//! `docs/json.md`. `docs/architecture.md` says how the parts fit together.

mod ask;
pub mod collage;
pub mod cutout;
pub mod detector;
#[cfg(not(target_arch = "wasm32"))]
mod engines;
mod families;
pub mod geometry;
pub mod mark;
pub mod models;
pub mod outputs;
pub mod overlay;
pub mod photo;
pub mod pipeline;
pub mod quality;
pub mod record;
pub mod series;
#[cfg(not(target_arch = "wasm32"))]
pub mod session;
#[cfg(target_arch = "wasm32")]
#[path = "session_web.rs"]
pub mod session;
pub mod sharpness;
pub mod sidecar;
pub mod species;
pub mod watch;

/// `1 bird`, `1,240 birds`.
pub fn count(n: usize, noun: &str) -> String {
    let number = watch::grouped(n as u64);
    format!("{number} {noun}{}", if n == 1 { "" } else { "s" })
}
