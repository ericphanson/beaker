#![cfg(target_os = "macos")]
//! Finds out whether an engine answers on this Mac's GPU as ONNX Runtime does on the processor.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::Result;
use ndarray::{Array2, Array4};
use objc2_foundation::NSProcessInfo;

use super::{Answer, Other};
pub use crate::agree::agree;
use crate::session::image_input;
use crate::species::UNKNOWN_FACT;

pub const WRONG: &str = "its answers on this Mac's GPU are not right";

/// A bird, to see whether a model answers on this Mac as it does in ONNX Runtime.
const CHECK: &[u8] = include_bytes!("check.jpg");

/// Finds out whether a model answers on this Mac's GPU as it does in ONNX Runtime, for a picture of a bird, and
/// notes it in a file.
///
/// After the first time, only the checksum of the answers is compared: they have to be the same as then, to the bit.
/// If they are not, or after an update of macOS, ONNX Runtime is asked again.
pub struct Check {
    note: PathBuf,
    /// How the note begins if it is about this Mac as it is now.
    here: String,
}

#[derive(Debug, PartialEq)]
pub enum Verdict {
    /// With the checksum of the answers.
    Right(String),
    Wrong,
}

impl Check {
    /// `name` is the engine's and the model's, as far as they matter, and `gpu` the GPU's.
    pub fn new(folder: &Path, name: &str, gpu: &str) -> Self {
        let system = NSProcessInfo::processInfo().operatingSystemVersionString();
        let here = format!("{system}, {gpu}: ");
        // Each version of beaker has its own, because it may have repaired the engine, or this comparison. In one
        // file, two versions on the same Mac would undo each other's.
        let version = env!("CARGO_PKG_VERSION");
        let note = folder.join(format!("{name}.{version}.checked"));
        Self { note, here }
    }

    /// What was found out earlier.
    pub fn verdict(&self) -> Option<Verdict> {
        let text = fs::read_to_string(&self.note).ok()?;
        Some(match text.strip_prefix(&self.here)? {
            "different" => Verdict::Wrong,
            sum => Verdict::Right(sum.into()),
        })
    }

    /// Notes that the GPU is not to run this model.
    pub fn refuse(&self) {
        self.write("different");
    }

    /// Without the note the next run compares again, which is no reason to stop.
    fn write(&self, text: &str) {
        let folder = self.note.parent().map_or(Ok(()), fs::create_dir_all);
        if let Err(error) = folder.and_then(|()| fs::write(&self.note, self.here.clone() + text)) {
            log::debug!("cannot write {}: {error}", self.note.display());
        }
    }

    /// Whether `ours` answers rightly, for a model with this shape of its first input, and this name of its second.
    pub fn is_right(
        &self,
        shape: [i64; 4],
        second: Option<&str>,
        ours: impl Fn(Array4<f32>, Option<Array2<f32>>) -> Result<Answer>,
        other: &Other,
    ) -> Result<bool> {
        let ours = answers(shape, second, ours)?;
        let sum = checksum(&ours);
        if self.verdict() == Some(Verdict::Right(sum.clone())) {
            return Ok(true);
        }
        let theirs = answers(shape, second, other)?;
        let is_right = ours.iter().zip(&theirs).all(|(a, b)| agree(a, b));
        if is_right {
            self.write(&sum);
        }
        Ok(is_right)
    }
}

/// The answers of `infer` for one picture of a bird. If the model has a second input, `second` is its name: it takes the
/// bounding box of the bird, or a place and a day, which are left out once.
pub fn answers(
    shape: [i64; 4],
    second: Option<&str>,
    infer: impl Fn(Array4<f32>, Option<Array2<f32>>) -> Result<Answer>,
) -> Result<Vec<Answer>> {
    let photo = image::load_from_memory(CHECK)?.into_rgb8();
    let size = (shape[2] as usize, shape[3] as usize);
    // The normalization that the model wants. ImageNet's, except for the one with a box
    let (mean, sd) = match second {
        Some("box") => ([0.0; 3], [1.0; 3]),
        _ => ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    };
    let image = image_input(&photo, None, size, mean, sd)?;
    let facts = match second {
        None => vec![None],
        Some("box") => vec![Some(Array2::from(vec![[0.27, 0.38, 0.8, 0.82]]))],
        // The second has numbers that 16 bits cannot hold
        Some(_) => [[UNKNOWN_FACT; 3], [-33.87, 151.21, 98.0]]
            .map(|facts| Some(Array2::from(vec![facts])))
            .into(),
    };
    let answers = facts.into_iter().map(|facts| infer(image.clone(), facts));
    answers.collect()
}

fn checksum(answers: &[Answer]) -> String {
    let mut sum = md5::Context::new();
    for value in answers.iter().flatten().flatten() {
        sum.consume(value.to_le_bytes());
    }
    format!("{:x}", sum.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::arr1;

    #[test]
    fn a_note_needs_no_folder_and_holds_for_one_gpu() {
        let folder = tempfile::tempdir().unwrap();
        let folder = folder.path().join("new");
        let check = Check::new(&folder, "a", "GPU");
        assert_eq!(check.verdict(), None);
        check.refuse();
        assert_eq!(check.verdict(), Some(Verdict::Wrong));
        assert_eq!(Check::new(&folder, "a", "other GPU").verdict(), None);
        assert_eq!(Check::new(&folder, "b", "GPU").verdict(), None);
    }

    #[test]
    fn the_checksum_tells_answers_apart() {
        let sum = |values: &[f32]| checksum(&[vec![arr1(values).into_dyn()]]);
        assert_eq!(sum(&[0.5, 1.0]), sum(&[0.5, 1.0]));
        assert_ne!(sum(&[0.5, 1.0]), sum(&[0.5, 1.000_000_1]));
    }
}
