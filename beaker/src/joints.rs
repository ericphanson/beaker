//! Finding the joints of birds. `models/detector/training/joints/README.md` describes the model: a small head that reads the
//! inner maps of the detector, as an add-on for the detector's file (`tools/add_on.py`).
//!
//! Nothing looks for joints unless somebody needs them. Then the detector looks at the photo once more, this time with the head.
//! So nobody has to wait for the joints, or to download the head, who only wants to know where the birds are.

use anyhow::{ensure, Context, Result};
use beaker_collage::joints::{Joints, Mark};
use beaker_collage::Point;
use ndarray::Array2;

use crate::detector::{CLOSE_UP_MARGIN, MEAN, SD};
use crate::geometry::{BBox, PixelRect};
use crate::input::image_input;
use crate::photo::Photo;
use crate::session::Model;

/// How many birds the model takes at a time.
pub const BIRDS: usize = 8;

/// Finds the joints of birds that beaker has found before.
pub struct Finder {
    pub model: Model,
    size: (usize, usize),
}

impl Finder {
    pub fn new(model: Model) -> Result<Self> {
        ensure!(
            model.output_ranks() == [4, 3],
            "{} does not find joints",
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
        let head = locate(Role::Joints, head, watch)?;
        Self::new(Model::open_add_on(&detector, &head, threads, watch)?)
    }

    /// The joints of each of these birds, in pixels of the photo. `None` if the detector does not find the bird again.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn find(&self, photo: &Photo, birds: &[BBox]) -> Result<Vec<Option<Joints>>> {
        crate::ask::now(self.find_async(photo, birds))
    }

    /// `find` for a browser, where running a model does not block.
    pub async fn find_async(&self, photo: &Photo, birds: &[BBox]) -> Result<Vec<Option<Joints>>> {
        let (width, height) = photo.pixels.dimensions();
        let whole = PixelRect {
            x: 0,
            y: 0,
            width,
            height,
        };
        let mut all = self.look(photo, whole, birds).await?;
        for (bird, joints) in birds.iter().zip(&mut all) {
            // Small birds can only be seen from near.
            let near = bird.padded(CLOSE_UP_MARGIN).square_pixels(width, height);
            if let (None, Some(near)) = (&joints, near) {
                let bird = std::slice::from_ref(bird);
                *joints = self.look(photo, near, bird).await?.pop().flatten();
            }
        }
        Ok(all)
    }

    /// Looks for birds in a region of the photo.
    async fn look(
        &self,
        photo: &Photo,
        region: PixelRect,
        birds: &[BBox],
    ) -> Result<Vec<Option<Joints>>> {
        let input = image_input(&photo.pixels, Some(region), self.size, MEAN, SD)?;
        let corner = Point::new(region.x as f32, region.y as f32);
        let (width, height) = (region.width as f32, region.height as f32);
        // The sides of a box as fractions of the region
        let sides = |bird: &BBox| {
            let (x, y) = (corner.x, corner.y);
            let (left, right) = ((bird.x1 - x) / width, (bird.x2 - x) / width);
            [left, (bird.y1 - y) / height, right, (bird.y2 - y) / height]
        };
        let mut all = Vec::new();
        for group in birds.chunks(BIRDS) {
            let boxes = group.iter().cycle().take(BIRDS).flat_map(sides);
            let boxes = Array2::from_shape_vec((1, 4 * BIRDS), boxes.collect())?;
            let outputs = self.model.ask(input.clone(), Some(boxes)).await?;
            let (joints, seen) = (&outputs[0], &outputs[1]);
            ensure!(
                joints.shape() == [1, BIRDS, Joints::COUNT, 3]
                    && seen.shape() == [1, BIRDS, Joints::COUNT],
                "the model finds other joints"
            );
            for bird in 0..group.len() {
                let marks: [Mark; Joints::COUNT] = std::array::from_fn(|k| {
                    let [x, y, sure] = [0, 1, 2].map(|what| joints[[0, bird, k, what]]);
                    let chance = seen[[0, bird, k]].clamp(1e-6, 1.0 - 1e-6);
                    Mark {
                        at: corner + Point::new(x * width, y * height),
                        seen: (chance / (1.0 - chance)).ln(),
                        sure,
                    }
                });
                // All are 0 if there is no such box.
                let is_found = marks.iter().any(|mark| mark.sure > 0.0);
                all.push(is_found.then(|| Joints::from_marks(marks)));
            }
        }
        Ok(all)
    }
}
