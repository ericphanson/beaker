//! A score that predicts how people rate the technical quality of a photo. The model copies PaQ-2-PiQ, a larger one.

use anyhow::{ensure, Context, Result};
use image::RgbImage;
use ndarray::ArrayD;

use crate::input::{image_input, shrunk};
use crate::session::Model;

/// Input height and width for models that accept any size, as PaQ-2-PiQ does (archive/paq2piq/run_onnx.py).
const SIZE: (usize, usize) = (224, 224);

/// The photo as the released model sees it. `score_async` gives it the same score as the photo, so a program with little
/// memory can keep this instead.
pub fn miniature(pixels: &RgbImage) -> Result<RgbImage> {
    shrunk(pixels, SIZE.1 as u32, SIZE.0 as u32)
}

pub struct Scorer {
    pub model: Model,
}

impl Scorer {
    pub fn new(model: Model) -> Result<Self> {
        ensure!(
            model.input_ranks() == [4] && model.output_ranks() == [2],
            "{} is not a quality model",
            model.run.name
        );
        Ok(Self { model })
    }

    /// The score of the whole photo, from 0 (bad) to 100 (good).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn score(&self, pixels: &RgbImage) -> Result<f32> {
        crate::ask::now(self.score_async(pixels))
    }

    /// `score` for a browser, where running a model does not block.
    pub async fn score_async(&self, pixels: &RgbImage) -> Result<f32> {
        let size = self.model.input_size().unwrap_or(SIZE);
        // The model was trained on values from 0 to 1, without normalization.
        let input = image_input(pixels, None, size, [0.0; 3], [1.0; 3])?;
        photo_score(&self.model.ask(input, None).await?)
    }
}

/// The model has one output, which starts with the score of the photo. In PaQ-2-PiQ, the scores of 20 × 20 blocks follow.
fn photo_score(outputs: &[ArrayD<f32>]) -> Result<f32> {
    let score = outputs.first().and_then(|output| output.first());
    let score = score.context("the quality model did not return a score")?;
    ensure!(
        score.is_finite(),
        "the quality model returned an invalid score: {score}"
    );
    Ok(score.clamp(0.0, 100.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{arr1, arr2};

    #[test]
    fn the_first_value_is_the_photo_s_score() {
        let output = arr2(&[[71.5, 12.0, 99.0]]).into_dyn();
        assert_eq!(photo_score(&[output]).unwrap(), 71.5);
        assert_eq!(photo_score(&[arr1(&[-3.0]).into_dyn()]).unwrap(), 0.0);
        assert_eq!(photo_score(&[arr1(&[104.0]).into_dyn()]).unwrap(), 100.0);
    }

    #[test]
    fn a_model_without_a_score_is_an_error() {
        assert!(photo_score(&[]).is_err());
        assert!(photo_score(&[arr1(&[]).into_dyn()]).is_err());
        for score in [f32::NAN, f32::INFINITY] {
            assert!(photo_score(&[arr1(&[score]).into_dyn()]).is_err());
        }
    }

    #[test]
    #[ignore = "needs the model"]
    fn agrees_with_the_python_reference() {
        use crate::models::{locate, Choice, Role};
        use crate::watch::Watch;

        let watch = Watch::default();
        let file = locate(Role::Quality, &Choice::from_env(Role::Quality), &watch).unwrap();
        let model = Model::open(&file, Default::default(), &watch).unwrap();
        let scorer = Scorer::new(model).unwrap();
        let photo = concat!(env!("CARGO_MANIFEST_DIR"), "/../example.jpg");
        let photo = image::open(photo).unwrap().to_rgb8();
        let score = scorer.score(&photo).unwrap();
        // From models/quality/training/export.py. PaQ-2-PiQ gives 74.6.
        assert!((score - 75.1).abs() < 0.5);
        assert_eq!(scorer.score(&miniature(&photo).unwrap()).unwrap(), score);
    }
}
