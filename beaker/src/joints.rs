//! Finding the joints of birds: a small head reads the inner maps of the detector. `docs/training/joints.md` describes it.
//!
//! - A detector from [`open`] finds the joints together with the birds, so the photo is not looked at twice.
//! - A [`Finder`] finds them later, for birds that are known. Then nobody has to wait for the joints, or to download the head,
//!   unless something needs them.
//!
//! The detector's file does not list its inner maps as outputs. [`with_outputs`] adds them while the file is loaded, so
//! that it stays the same on the disk. This only works in ONNX Runtime on the processor. Browsers get a file with both models,
//! which `tools/with_joints.py` makes.

use anyhow::{ensure, Context, Result};
use beaker_collage::joints::{Joints, Mark};
use beaker_collage::Point;
use ndarray::ArrayD;

use crate::detector::CLOSE_UP_MARGIN;
use crate::geometry::{BBox, PixelRect};
use crate::photo::Photo;

/// The final features of the detector's queries, and four of its maps, with 80, 80, 40 and 20 cells from side to side.
pub const INNER: [&str; 5] = ["c30", "653", "784", "7aa", "7d0"];
/// How many birds the file for browsers takes at a time.
#[cfg(target_arch = "wasm32")]
const BIRDS: usize = 8;
/// The environment variable with the path of the head.
pub const VARIABLE: &str = "BEAKER_JOINTS_MODEL_PATH";

/// The head finds each joint on a grid of so many cells from side to side, which covers this many times the bird's box.
const GRID: usize = 32;
const ROOM: f32 = 1.15;
/// Cells within this distance from the most likely one count for the place, as a fraction of the box.
const REACH: f32 = 0.09;
/// Two boxes are about the same bird if the distances between their sides add up to less than this part of its width and
/// height.
const SAME: f32 = 0.1;

/// The bytes of an ONNX file with these inner values as additional outputs.
///
/// An ONNX file is a protobuf message, and if a field with a message comes twice, readers merge the two. So it is enough to
/// append a graph that only has these outputs.
pub fn with_outputs(mut file: Vec<u8>, names: &[&str]) -> Vec<u8> {
    /// A field with a number that contains bytes.
    fn field(number: u8, content: &[u8]) -> Vec<u8> {
        let mut bytes = vec![number << 3 | 2];
        let mut length = content.len();
        while length >= 128 {
            bytes.push(length as u8 | 128);
            length >>= 7;
        }
        bytes.push(length as u8);
        bytes.extend(content);
        bytes
    }
    const NAME: u8 = 1;
    const OUTPUT: u8 = 12;
    const GRAPH: u8 = 7;
    let outputs = names
        .iter()
        .flat_map(|name| field(OUTPUT, &field(NAME, name.as_bytes())));
    file.extend(field(GRAPH, &Vec::from_iter(outputs)));
    file
}

/// Finds the joints in what the detector has computed.
pub struct Head(run::Head);

impl Head {
    /// The joints of birds in a region of a photo, in pixels of the photo. `None` if the detector has no such box there.
    /// `boxes` is the first output of the detector, and `inner` are the values of [`INNER`].
    pub(crate) fn read(
        &self,
        boxes: &ArrayD<f32>,
        inner: &[ArrayD<f32>],
        region: PixelRect,
        birds: &[BBox],
    ) -> Result<Vec<Option<Joints>>> {
        let queries = boxes.shape().get(1).copied().unwrap_or(0);
        ensure!(
            boxes.shape() == [1, queries, 4] && inner.len() == INNER.len(),
            "the detector does not have the maps for the joints"
        );
        let (width, height) = (region.width as f32, region.height as f32);
        let corner = Point::new(region.x as f32, region.y as f32);
        let box_of = |query: usize| [0, 1, 2, 3].map(|k| boxes[[0, query, k]]);
        let joints = |bird: &BBox| {
            let bird = fractions(bird, region);
            // The query from which this box comes. Boxes of birds end at the edge of the region.
            let away = |query: usize| -> f32 {
                let [x, y, w, h] = box_of(query);
                let sides = [x - w / 2.0, y - h / 2.0, x + w / 2.0, y + h / 2.0];
                let pairs = sides.into_iter().zip(bird);
                pairs.map(|(a, b)| (a.clamp(0.0, 1.0) - b).abs()).sum()
            };
            let all = (0..queries).map(|query| (query, away(query)));
            let (query, away) = all
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .context("the detector has no boxes")?;
            if away >= SAME * (bird[2] - bird[0] + bird[3] - bird[1]) {
                return Ok(None);
            }
            let its = box_of(query);
            let (places, seen) = self.0.run(inner, query, its)?;
            let mut marks = [Mark::default(); Joints::COUNT];
            let maps = places.as_chunks::<{ GRID * GRID }>().0.iter().zip(seen);
            for (mark, (map, seen)) in marks.iter_mut().zip(maps) {
                let (at, sure) = place(map);
                let [x, y, w, h] = its;
                let at = Point::new(
                    (x + (at.x - 0.5) * w) * width,
                    (y + (at.y - 0.5) * h) * height,
                );
                let at = corner + at;
                *mark = Mark { at, seen, sure };
            }
            Ok(Some(Joints::from_marks(marks)))
        };
        birds.iter().map(joints).collect()
    }
}

/// The left, top, right and bottom side of a bird as fractions of a region.
fn fractions(bird: &BBox, region: PixelRect) -> [f32; 4] {
    let (x, y) = (region.x as f32, region.y as f32);
    let (width, height) = (region.width as f32, region.height as f32);
    [
        (bird.x1 - x) / width,
        (bird.y1 - y) / height,
        (bird.x2 - x) / width,
        (bird.y2 - y) / height,
    ]
}

/// Finds the joints of birds that beaker has found before. It looks at the photo once more, which takes as long as finding the
/// birds.
pub struct Finder(run::Finder);

impl Finder {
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
        let mut all = self.0.look(photo, whole, birds).await?;
        for (bird, joints) in birds.iter().zip(&mut all) {
            // Small birds can only be seen from near.
            let near = bird.padded(CLOSE_UP_MARGIN).square_pixels(width, height);
            if let (None, Some(near)) = (&joints, near) {
                let bird = std::slice::from_ref(bird);
                *joints = self.0.look(photo, near, bird).await?.pop().flatten();
            }
        }
        Ok(all)
    }
}

/// The mean place around the most likely cell of a map of logits, as fractions of the box, and how likely it is that the
/// joint is there.
fn place(map: &[f32]) -> (Point, f32) {
    let center = |k: usize| {
        let at = |k: usize| ((k as f32 + 0.5) / GRID as f32 - 0.5) * ROOM + 0.5;
        Point::new(at(k % GRID), at(k / GRID))
    };
    let best = (0..map.len()).max_by(|a, b| map[*a].total_cmp(&map[*b]));
    let Some(best) = best else {
        return (Point::default(), 0.0);
    };
    let (top, most) = (center(best), map[best]);
    let (mut sum, mut near, mut all) = (Point::default(), 0.0, 0.0);
    for (k, logit) in map.iter().enumerate() {
        let (at, chance) = (center(k), (logit - most).exp());
        let off = at - top;
        if off.x.abs().max(off.y.abs()) < REACH {
            (sum, near) = (sum + at * chance, near + chance);
        }
        all += chance;
    }
    (sum / near, near / all)
}

#[cfg(not(target_arch = "wasm32"))]
pub use run::{from_env, open};

#[cfg(not(target_arch = "wasm32"))]
mod run {
    use std::path::Path;
    use std::sync::{Mutex, PoisonError};

    use anyhow::{ensure, Context, Result};
    use ndarray::{ArrayD, ArrayViewD};
    use ort::session::Session;
    use ort::value::TensorRef;

    use super::{Joints, GRID, INNER};
    use crate::detector::Detector;
    use crate::geometry::{BBox, PixelRect};
    use crate::models::{locate, Choice, ModelFile, Role};
    use crate::photo::Photo;
    use crate::session::{builder, Model, Options};
    use crate::watch::Watch;

    pub struct Head(Mutex<Session>);

    /// The detector with the head.
    pub struct Finder(Detector);

    impl super::Finder {
        /// Opens the detector and the head on the processor.
        pub fn open(threads: Option<usize>, watch: &Watch) -> Result<Self> {
            let [detector, head] = [Role::Detect, Role::Joints]
                .map(|role| locate(role, &Choice::from_env(role), watch));
            let detector = open(&detector?, &head?.path, threads)?;
            Ok(Self(Finder(detector)))
        }
    }

    impl Finder {
        pub async fn look(
            &self,
            photo: &Photo,
            region: PixelRect,
            birds: &[BBox],
        ) -> Result<Vec<Option<Joints>>> {
            self.0.joints_in(photo, region, birds).await
        }
    }

    /// Opens the detector, which also finds joints if [`VARIABLE`](super::VARIABLE) is set.
    pub fn from_env(detector: &ModelFile, options: Options, watch: &Watch) -> Result<Detector> {
        match std::env::var_os(super::VARIABLE).filter(|path| !path.is_empty()) {
            Some(head) => open(detector, Path::new(&head), options.threads),
            None => Detector::new(Model::open(detector, options, watch)?),
        }
    }

    /// Opens the detector together with the head for the joints. Both run on the processor.
    pub fn open(detector: &ModelFile, head: &Path, threads: Option<usize>) -> Result<Detector> {
        let model = Model::with_inner(detector, threads, &INNER)?;
        // It takes a few milliseconds on one thread.
        let session = builder(None, Some(1)).and_then(|mut builder| builder.commit_from_file(head));
        let session = session.with_context(|| format!("cannot open {}", head.display()))?;
        // It can't read the maps of another detector.
        if let Some(own) = session.metadata()?.custom("beaker.detector") {
            ensure!(
                model.metadata("beaker.name").as_ref() == Some(&own),
                "{} only works with the detector {own}",
                head.display()
            );
        }
        let mut detector = Detector::new(model)?;
        detector.joints = Some(super::Head(Head(Mutex::new(session))));
        Ok(detector)
    }

    impl Head {
        /// The logits of each cell for each joint, and how clearly each joint is seen.
        pub fn run(
            &self,
            inner: &[ArrayD<f32>],
            query: usize,
            its_box: [f32; 4],
        ) -> Result<(Vec<f32>, Vec<f32>)> {
            let [queries, maps @ ..] = inner else {
                anyhow::bail!("there are no maps");
            };
            let count = queries.shape().last().copied().unwrap_or(0);
            let all = queries.as_slice().context("the queries are not in order")?;
            let its = all
                .get(query * count..(query + 1) * count)
                .context("there is no such query")?;
            let mut inputs = Vec::new();
            for (name, map) in INNER[1..].iter().zip(maps) {
                let map = TensorRef::from_array_view(map.view())?;
                inputs.push((format!("map {name}"), map));
            }
            let its = ArrayViewD::from_shape(vec![1, count], its)?;
            inputs.push(("queries".into(), TensorRef::from_array_view(its)?));
            let its_box = ArrayViewD::from_shape(vec![1, 4], &its_box)?;
            inputs.push(("boxes".into(), TensorRef::from_array_view(its_box)?));
            let mut session = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            let outputs = session.run(inputs)?;
            let numbers = |name: &str| -> Result<Vec<f32>> {
                let output = outputs.get(name).with_context(|| format!("no {name}"))?;
                Ok(output.try_extract_tensor::<f32>()?.1.to_vec())
            };
            let (places, seen) = (numbers("places")?, numbers("seen")?);
            ensure!(
                places.len() == Joints::COUNT * GRID * GRID && seen.len() == Joints::COUNT,
                "this is not the head for the joints"
            );
            Ok((places, seen))
        }
    }
}

/// The file for browsers has both models, and does what [`Head::read`] does.
#[cfg(target_arch = "wasm32")]
mod run {
    use anyhow::{ensure, Context, Result};
    use beaker_collage::joints::Mark;
    use beaker_collage::Point;
    use ndarray::{Array2, ArrayD};

    use super::{Joints, BIRDS};
    use crate::detector::{MEAN, SD};
    use crate::geometry::{BBox, PixelRect};
    use crate::input::image_input;
    use crate::models::Role;
    use crate::photo::Photo;
    use crate::session::{Model, Options};
    use crate::watch::Watch;

    /// Only the file with both models finds joints.
    pub enum Head {}

    impl Head {
        pub fn run(
            &self,
            _: &[ArrayD<f32>],
            _: usize,
            _: [f32; 4],
        ) -> Result<(Vec<f32>, Vec<f32>)> {
            match *self {}
        }
    }

    pub struct Finder {
        model: Model,
        size: (usize, usize),
    }

    impl super::Finder {
        pub async fn open(options: &Options, watch: &Watch<'_>) -> Result<Self> {
            let model = Model::open(Role::Joints, options, watch).await?;
            let size = model.input_size().context("the model has no size")?;
            Ok(Self(Finder { model, size }))
        }
    }

    impl Finder {
        pub async fn look(
            &self,
            photo: &Photo,
            region: PixelRect,
            birds: &[BBox],
        ) -> Result<Vec<Option<Joints>>> {
            let input = image_input(&photo.pixels, Some(region), self.size, MEAN, SD)?;
            let corner = Point::new(region.x as f32, region.y as f32);
            let mut all = Vec::new();
            for group in birds.chunks(BIRDS) {
                // The model always takes so many.
                let same = group.iter().cycle().take(BIRDS);
                let boxes = same.flat_map(|bird| super::fractions(bird, region));
                let boxes = Array2::from_shape_vec((1, 4 * BIRDS), boxes.collect())?;
                let outputs = self.model.ask(input.clone(), Some(boxes)).await?;
                let [joints, seen] = &outputs[..] else {
                    anyhow::bail!("this is not the model for the joints");
                };
                ensure!(
                    joints.shape() == [1, BIRDS, Joints::COUNT, 3]
                        && seen.shape() == [1, BIRDS, Joints::COUNT],
                    "this is not the model for the joints"
                );
                for bird in 0..group.len() {
                    let marks: [Mark; Joints::COUNT] = std::array::from_fn(|k| {
                        let [x, y, sure] = [0, 1, 2].map(|what| joints[[0, bird, k, what]]);
                        let chance = seen[[0, bird, k]].clamp(1e-6, 1.0 - 1e-6);
                        let at = Point::new(x * region.width as f32, y * region.height as f32);
                        Mark {
                            at: corner + at,
                            seen: (chance / (1.0 - chance)).ln(),
                            sure,
                        }
                    });
                    let is_found = marks.iter().any(|mark| mark.sure > 0.0);
                    all.push(is_found.then(|| Joints::from_marks(marks)));
                }
            }
            Ok(all)
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::session::tests::{node, onnx, open, tensor, FLOAT};
    use crate::session::Device;

    #[test]
    fn inner_values_become_outputs_after_the_others() {
        let shape = [Some(1), Some(3), Some(2), Some(2)];
        let file = onnx(
            &[
                node("Neg", "photo", "inner", &[]),
                node("Neg", "inner", "same", &[]),
            ],
            &[tensor("photo", FLOAT, &shape)],
            &[tensor("same", FLOAT, &shape)],
            &[("beaker.classes", "bird")],
        );
        let input = ndarray::Array4::from_shape_fn((1, 3, 2, 2), |(_, c, y, x)| (c + y + x) as f32);
        let model = open(&with_outputs(file, &["inner"]), Device::Cpu).unwrap();
        assert_eq!(model.metadata("beaker.classes").unwrap(), "bird");
        let outputs = model.infer(input.clone(), None).unwrap();
        assert_eq!(outputs, [input.clone().into_dyn(), (-input).into_dyn()]);
        // The length of a long name takes two bytes.
        let long = "x".repeat(200);
        let added = with_outputs(Vec::new(), &[&long]);
        assert_eq!(added.len(), 200 + 9);
    }

    #[test]
    fn a_joint_is_between_the_likely_cells() {
        let mut map = vec![-30.0; GRID * GRID];
        // Two neighbors in the middle row, and one far away that is as likely.
        (map[16 * GRID + 8], map[16 * GRID + 9], map[3]) = (5.001, 5.0, 5.0);
        let (at, sure) = place(&map);
        assert!((sure - 2.0 / 3.0).abs() < 1e-3, "{sure}");
        let expected = Point::new((9.0 / 32.0 - 0.5) * ROOM + 0.5, 0.5 + 0.5 / 32.0 * ROOM);
        assert!((at - expected).length() < 1e-3, "{at:?}");
    }
}
