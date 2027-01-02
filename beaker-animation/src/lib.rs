//! Moves cutouts of birds. This crate has no models and opens no files, so it also works in a browser.
//!
//! [`Rig::of`] finds the joints of a [`Bird`](beaker_collage::Bird), [`Skin`] is a mesh over its picture that follows them,
//! [`Pose`] says how the bird deviates from its photo at a moment, and [`Act`] is a loop of poses.
//! `docs/development/animation.md` explains the choices.

pub mod act;
mod bones;
pub mod boughs;
pub mod clip;
mod dice;
pub mod draw;
mod fill;
pub mod gif;
mod grid;
mod idle;
pub mod limbs;
pub mod live;
mod manner;
mod pace;
mod pins;
mod reason;
mod rhythm;
pub mod rig;
pub mod scene;
pub mod skin;
mod spread;
mod state;
pub mod sway;
mod takeoff;
mod walk;
mod wind;
mod wings;

pub use act::{Act, Moves, Part};
pub use bones::{Bone, End, Limb};
pub use boughs::Boughs;
pub use clip::Clip;
pub use dice::{distinct, key};
pub use pace::{Lively, Side, Way, Wish, SECONDS};
pub use reason::{sentences, Reason, Sentence, Source};
pub use rhythm::Rhythm;
pub use rig::{Fix, Joint, Rig};
pub use scene::Scene;
pub use skin::{Pose, Skin};
pub use state::{Begun, Camera, Gesture, Goes, On, State};
pub use takeoff::{Ascent, Moment, Takeoff};
pub use wind::Wind;
