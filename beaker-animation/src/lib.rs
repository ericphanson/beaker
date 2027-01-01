//! Finds the joints of a [`Bird`](beaker_collage::Bird), so that they can be shown, and later moved. This crate has no models and
//! opens no files, so it also works in a browser.
//!
//! [`Rig::of`] combines what the detector has found with what the outline of the bird shows, and leaves out what cannot be
//! right. [`Rig::bones`] are the lines between the joints.

mod bones;
mod grid;
pub mod limbs;
mod reason;
pub mod rig;
mod spread;

pub use bones::{Bone, End, Limb};
pub use reason::{Reason, Source};
pub use rig::{Fix, Joint, Rig};
