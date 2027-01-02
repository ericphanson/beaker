//! Finding where the sky, the water and the ground are in a photo that becomes the background of an animated scene.
//! `models/detector/training/stages/README.md` describes the model: a small head that reads the inner maps of the detector, as
//! an add-on for the detector's file (`tools/add_on.py`).

use anyhow::{ensure, Context, Result};
use beaker_animation::scene::Tones;
use image::RgbImage;

use crate::detector::{MEAN, SD};
use crate::input::{shrunk, values};
use crate::photo::Photo;
use crate::session::Model;

/// Sky, water, ground and something else, in 40 rows of 40 cells.
const SHAPE: [usize; 4] = [1, 4, 40, 40];

/// Measures lightness without running the surface model. Use the same resize as the detector.
pub fn tones(photo: &Photo) -> Result<Tones> {
    measure(photo, None)
}

fn measure(photo: &Photo, input: Option<&RgbImage>) -> Result<Tones> {
    let small;
    let picture = match input {
        Some(image) if image.dimensions() == (Tones::SIZE, Tones::SIZE) => image,
        _ => {
            small = shrunk(&photo.pixels, Tones::SIZE, Tones::SIZE)?;
            &small
        }
    };
    Ok(Tones::of(picture))
}

pub struct Finder {
    model: Model,
    size: (usize, usize),
}

impl Finder {
    pub fn new(model: Model) -> Result<Self> {
        ensure!(
            model.output_ranks() == [4, 2],
            "{} does not find water and ground",
            model.run.name
        );
        let size = model.input_size().context("the model has no size")?;
        Ok(Self { model, size })
    }

    /// Opens the detector with the head, on the processor.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(
        detector: &crate::models::Choice,
        head: &crate::models::Choice,
        threads: Option<usize>,
        watch: &crate::watch::Watch,
    ) -> Result<Self> {
        use crate::models::{locate, Role};
        let detector = locate(Role::Detect, detector, watch)?;
        let head = locate(Role::Surfaces, head, watch)?;
        Self::new(Model::open_add_on(&detector, &head, threads, watch)?)
    }

    /// The chances of sky, water, ground and something else, each for 40 rows of 40 cells from the top left corner of the photo.
    /// They are followed by the [`Tones::values`] of the photo, as [`Stage::of_photo`](beaker_animation::scene::Stage::of_photo) expects.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn find(&self, photo: &Photo) -> Result<Vec<f32>> {
        crate::ask::now(self.find_async(photo))
    }

    /// `find` for a browser, where running a model does not block.
    pub async fn find_async(&self, photo: &Photo) -> Result<Vec<f32>> {
        let (height, width) = self.size;
        let small = shrunk(&photo.pixels, width as u32, height as u32)?;
        let input = values(&small, MEAN, SD);
        let outputs = self.model.ask(input, None).await?;
        let surfaces = &outputs[0];
        ensure!(
            surfaces.shape() == SHAPE,
            "the model finds other surfaces: {:?}",
            surfaces.shape()
        );
        let tones = measure(photo, Some(&small))?;
        let tones = tones.values().map(f32::from);
        Ok(surfaces.iter().copied().chain(tones).collect())
    }
}
