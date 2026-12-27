#![cfg(target_os = "macos")]
//! Finds out whether an engine answers on this Mac's GPU as ONNX Runtime does on the processor.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::Result;
use ndarray::{Array2, Array4, ArrayD};
use objc2_foundation::NSProcessInfo;

use super::{Answer, Other};
use crate::session::image_input;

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

    /// Whether `ours` answers rightly, for a model with this shape of its first input, and so many inputs.
    pub fn is_right(
        &self,
        shape: [i64; 4],
        inputs: usize,
        ours: impl Fn(Array4<f32>, Option<Array2<f32>>) -> Result<Answer>,
        other: &Other,
    ) -> Result<bool> {
        let ours = answers(shape, inputs, ours)?;
        let sum = checksum(&ours);
        if self.verdict() == Some(Verdict::Right(sum.clone())) {
            return Ok(true);
        }
        let theirs = answers(shape, inputs, other)?;
        let is_right = ours.iter().zip(&theirs).all(|(a, b)| agree(a, b));
        if is_right {
            self.write(&sum);
        }
        Ok(is_right)
    }
}

/// The answers of `infer` for one picture of a bird: with and without a place and a day, if it takes them.
pub fn answers(
    shape: [i64; 4],
    inputs: usize,
    infer: impl Fn(Array4<f32>, Option<Array2<f32>>) -> Result<Answer>,
) -> Result<Vec<Answer>> {
    let photo = image::load_from_memory(CHECK)?.into_rgb8();
    let size = (shape[2] as usize, shape[3] as usize);
    // ImageNet's, which all of these models want
    let (mean, sd) = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]);
    let image = image_input(&photo, None, size, mean, sd)?;
    let facts = match inputs {
        1 => vec![None],
        // The second has numbers that 16 bits cannot hold
        _ => vec![Some([f32::NAN; 3]), Some([-33.87, 151.21, 98.0])],
    };
    let answers = facts.into_iter().map(|facts| {
        let facts = facts.map(|facts| Array2::from_shape_fn((1, 3), |(_, k)| facts[k]));
        infer(image.clone(), facts)
    });
    answers.collect()
}

fn checksum(answers: &[Answer]) -> String {
    let mut sum = md5::Context::new();
    for value in answers.iter().flatten().flatten() {
        sum.consume(value.to_le_bytes());
    }
    format!("{:x}", sum.finalize())
}

/// Whether two answers are the same but for rounding.
pub fn agree(ours: &Answer, theirs: &Answer) -> bool {
    let shapes = |answer: &Answer| -> Vec<Vec<usize>> {
        let shapes = answer.iter().map(|output| output.shape().to_vec());
        shapes.collect()
    };
    if shapes(ours) != shapes(theirs) {
        return false;
    }
    match (&ours[..], &theirs[..]) {
        ([_, _, _, scene @ ..], [_, _, _, their_scene @ ..]) => {
            // A detector: each box has a row in the first three outputs, and in the fourth if the model predicts poses.
            // The rows may come in another order. The fifth output is the habitat, with one row for the photo.
            let rows = |answer: &Answer| -> Vec<Vec<Vec<f32>>> {
                let rows = |output: &ArrayD<f32>| {
                    let rows = output.rows().into_iter().map(|row| row.to_vec());
                    rows.collect()
                };
                answer.iter().take(4).map(rows).collect()
            };
            // Not so if something is not a number
            let near = |a: &[f32], b: &[f32], most: f32| {
                a.iter().zip(b).all(|(a, b)| (a - b).abs() <= most)
            };
            let same = |a: &[Vec<Vec<f32>>], j: usize, b: &[Vec<Vec<f32>>], k: usize| {
                near(&a[0][j], &b[0][k], 0.01)
                    && near(&a[1][j], &b[1][k], 0.5)
                    && near(&a[2][j], &b[2][k], 0.1)
                    // For small boxes such as eyes, the pose changes by up to 0.14 if the box moves by a pixel. Errors in the
                    // shaders changed at least one row of the test image by 0.32 or more.
                    && (a.len() < 4 || near(&a[3][j], &b[3][k], 0.2))
            };
            // Before the sigmoid: a confidence of 0.23. Beaker reports nothing below 0.25.
            let count = |row: &[f32]| row.iter().any(|&sure| sure > -1.2 || sure.is_nan());
            let (ours, theirs) = (rows(ours), rows(theirs));
            let all_in = |a: &[Vec<Vec<f32>>], b: &[Vec<Vec<f32>>]| {
                (0..a[1].len())
                    .filter(|&j| count(&a[1][j]))
                    .all(|j| (0..b[1].len()).any(|k| same(a, j, b, k)))
            };
            let same_habitat = match (scene, their_scene) {
                ([_, a], [_, b]) => a.iter().zip(b).all(|(a, b)| (a - b).abs() <= 0.05),
                _ => true,
            };
            same_habitat
                && theirs[1].iter().any(|row| count(row))
                && all_in(&ours, &theirs)
                && all_in(&theirs, &ours)
        }
        // A mask, or a probability for each species
        _ => ours.iter().zip(theirs).all(|(ours, theirs)| {
            let apart: f32 = ours.iter().zip(theirs).map(|(a, b)| (a - b).abs()).sum();
            // Not so if something is not a number
            apart <= 0.05 * theirs.iter().map(|value| value.abs()).sum::<f32>()
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{arr1, Array3};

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

    #[test]
    fn answers_agree_only_if_each_value_is_in_its_place() {
        let answer = |values: &[f32]| vec![arr1(values).into_dyn()];
        let theirs = answer(&[0.0, 0.05, 0.95]);
        assert!(agree(&answer(&[0.01, 0.04, 0.95]), &theirs));
        for wrong in [&[0.95, 0.05, 0.0][..], &[0.0, 0.05, f32::NAN], &[0.0, 0.05]] {
            assert!(!agree(&answer(wrong), &theirs), "{wrong:?}");
        }
        assert!(!agree(&vec![], &theirs));
    }

    #[test]
    fn a_detector_may_list_its_boxes_in_another_order() {
        // Two boxes, and one that is none
        let rows = |order: [usize; 3], moved: f32, turned: f32| -> Answer {
            let boxes = [[0.2 + moved, 0.3], [0.7, 0.6], [0.9, 0.9]];
            let sure = [[3.0, -4.0], [-5.0, 1.0], [-6.0, -6.0]];
            let ways = [[1.0, 0.0], [turned, 1.0], [0.0, 1.0]];
            let sorted = |rows: [[f32; 2]; 3]| {
                Array3::from_shape_fn((1, 3, 2), |(_, k, c)| rows[order[k]][c]).into_dyn()
            };
            vec![sorted(boxes), sorted(sure), sorted(ways)]
        };
        let theirs = rows([0, 1, 2], 0.0, 0.0);
        assert!(agree(&rows([1, 0, 2], 0.001, 0.01), &theirs));
        assert!(!agree(&rows([1, 0, 2], 0.05, 0.0), &theirs));
        assert!(!agree(&rows([0, 1, 2], 0.0, 0.5), &theirs));
        assert!(!agree(&rows([0, 0, 2], 0.0, 0.0), &theirs));
        assert!(!agree(&theirs, &rows([0, 0, 2], 0.0, 0.0)), "one too many");
        let mut broken = rows([0, 1, 2], 0.0, 0.0);
        broken[1][[0, 2, 0]] = f32::NAN;
        assert!(!agree(&broken, &theirs));
        // With a pose for each box, and a habitat
        let scene = |order: [usize; 3], pose: f32, habitat: f32| -> Answer {
            let poses = [[0.9, 0.1], [pose, 1.0 - pose], [0.5, 0.5]];
            let poses = Array3::from_shape_fn((1, 3, 2), |(_, k, c)| poses[order[k]][c]);
            let habitat = Array2::from_shape_fn((1, 2), |(_, c)| [habitat, 1.0 - habitat][c]);
            let mut answer = rows(order, 0.0, 0.0);
            answer.extend([poses.into_dyn(), habitat.into_dyn()]);
            answer
        };
        let known = scene([0, 1, 2], 0.2, 0.7);
        assert!(agree(&scene([1, 0, 2], 0.21, 0.69), &known));
        assert!(agree(&scene([1, 0, 2], 0.35, 0.7), &known));
        assert!(!agree(&scene([1, 0, 2], 0.45, 0.7), &known));
        assert!(!agree(&scene([1, 0, 2], 0.2, 0.5), &known));
        assert!(!agree(&scene([1, 0, 2], 0.2, f32::NAN), &known));
        let nothing = rows([2, 2, 2], 0.0, 0.0);
        assert!(!agree(&nothing, &nothing), "that would prove nothing");
    }
}
