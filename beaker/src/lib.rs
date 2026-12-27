//! Finds birds in photos, names them, judges how sharp they are, picks the best shot of a series and
//! cuts birds out. `docs/architecture.md` says how the parts fit together.

pub mod cli;
pub mod collage;
pub mod commands;
#[cfg(target_os = "macos")]
mod coreml;
pub mod cutout;
pub mod detector;
pub mod geometry;
pub mod mark;
pub mod mask_encoding;
pub mod models;
pub mod outputs;
pub mod overlay;
pub mod photo;
pub mod pipeline;
pub mod progress;
pub mod quality;
pub mod report;
pub mod series;
pub mod session;
pub mod sharpness;
pub mod sidecar;
pub mod species;
pub mod watch;
