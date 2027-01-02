//! Birds without their photos. They are cut out by a model that is slow, so until then, or if this device cannot run it,
//! a bird is a round piece of its photo. Everything works with these as well.

use std::path::PathBuf;

use anyhow::{Context, Result};
use beaker::collage::joints::Joints;
use beaker::collage::{from_cutout, About, Bird, Point};
use beaker::colors::to_srgb;
use beaker::detector;
use beaker::geometry::PixelRect;
use beaker::overlay::resized;
use beaker::photo::Photo;
use beaker::scene::Habitat;
use image::imageops::thumbnail;
use image::{Rgba, RgbaImage};
use serde::{Deserialize, Serialize};

/// The longest side of a cutout. A poster of twenty birds shows no more of each.
pub const MOST: u32 = 1100;
/// The longest side of a round piece, which is soon replaced.
const ROUND: u32 = 640;
/// Room around the bird in a round piece, as a fraction of its box.
const MARGIN: f32 = 0.1;
/// The longest side of the copy that is only measured.
const SMALL: u32 = 220;

/// What to cut out. The number stands for the bird as long as the photos are open.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Cut {
    pub number: u32,
    pub path: PathBuf,
    /// The width of the photo.
    pub width: u32,
    /// Its position among the birds of the photo.
    pub index: usize,
    pub bird: detector::Bird,
    pub habitat: Option<Habitat>,
    /// Whether the round piece of it is there already.
    pub has_round: bool,
    /// Whether the cutout is there as well, so that only the joints are missing.
    pub has_cutout: bool,
    /// Whether beaker also looks for its joints. A cutout for a collage only gets those that are stored.
    pub with_joints: bool,
}

/// Why there is no cutout of a bird.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum NoCutout {
    /// It has no clear outline, or its photo can't be read. Another attempt would end in the same way.
    Bird(String),
    /// The model doesn't work, for example because it can't be downloaded. Another attempt may succeed.
    Model(String),
}

/// Notes that one of these birds has a cutout now, or only a round piece. Returns without those that are done.
pub fn note(cuts: &mut Vec<Cut>, number: u32, is_round: bool) {
    cuts.retain_mut(|cut| {
        let is_it = cut.number == number;
        cut.has_round |= is_it && is_round;
        !is_it || is_round
    });
}

/// Joints in fractions of the photo's width, as pixels of a picture of the bird that is so many pixels wide.
pub fn joints_on(about: &About, width: u32, joints: Joints) -> Option<Joints> {
    let part = about.part?;
    let scale = width as f32 / part.size().x;
    let corner = Point::new(part.left, part.top);
    Some(joints.moved(|at| (at - corner) * scale).rounded())
}

#[derive(Debug, Clone)]
pub struct Cutout {
    pub pixels: RgbaImage,
    pub about: About,
    /// A piece of the photo in place of a cutout.
    pub is_round: bool,
}

impl Cutout {
    pub fn new(bird: &Bird, is_round: bool) -> Self {
        let mut bird = bird.clone();
        let (width, height) = bird.pixels.dimensions();
        let times = width.max(height) as f32 / MOST as f32;
        // `cut_out` has shrunk it already, but a cutout can be a little larger than the box of the bird.
        if times > 1.05 {
            bird.shrink(times);
        }
        Self {
            pixels: (*bird.pixels).clone(),
            about: bird.about,
            is_round,
        }
    }

    /// A cutout of a photo of this width that was stored without what is known about the bird, as those of the examples are.
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    pub fn stored(
        file: &[u8],
        bounds: &PixelRect,
        width: u32,
        bird: &detector::Bird,
    ) -> Result<Self> {
        let pixels = image::load_from_memory(file)?.into_rgba8();
        let bird = from_cutout(pixels, bounds, width, bird).context("the cutout is empty")?;
        Ok(Self::new(&bird, false))
    }

    /// The oval of the photo around a bird.
    pub fn round(photo: &Photo, bird: &detector::Bird) -> Option<Self> {
        let (width, height) = photo.pixels.dimensions();
        let bbox = bird.body.bbox;
        let (across, down) = (MARGIN * (bbox.x2 - bbox.x1), MARGIN * (bbox.y2 - bbox.y1));
        let side = |at: f32, most: u32| (at.max(0.0) as u32).min(most);
        let [x, right] = [bbox.x1 - across, bbox.x2 + across].map(|at| side(at, width));
        let [y, bottom] = [bbox.y1 - down, bbox.y2 + down].map(|at| side(at, height));
        let part = PixelRect {
            x,
            y,
            width: right.checked_sub(x).filter(|side| *side > 3)?,
            height: bottom.checked_sub(y).filter(|side| *side > 3)?,
        };
        let scale = (ROUND as f32 / part.width.max(part.height) as f32).min(1.0);
        let [wide, high] =
            [part.width, part.height].map(|side| ((side as f32 * scale).round() as u32).max(4));
        let mut piece = resized(&photo.pixels, part, wide, high);
        to_srgb(photo, &mut piece);
        let middle = [wide, high].map(|side| side as f32 / 2.0);
        let pixels = RgbaImage::from_fn(wide, high, |x, y| {
            let [r, g, b] = piece.get_pixel(x, y).0;
            let at = [x, y].map(|at| at as f32 + 0.5);
            let [x, y] = [0, 1].map(|k| (at[k] - middle[k]) / middle[k]);
            let inside = (1.0 - x.hypot(y)) * middle[0].min(middle[1]);
            Rgba([r, g, b, (inside.clamp(0.0, 1.0) * 255.0) as u8])
        });
        Some(Self::new(&from_cutout(pixels, &part, width, bird)?, true))
    }

    /// With the pose and the habitat, which a cutout from an older cache doesn't have.
    pub fn of(mut self, cut: &Cut) -> Self {
        self.about.pose = cut.bird.body.pose.map(|pose| pose.name);
        self.about.habitat = cut.habitat;
        self
    }

    /// With the joints that were found on a photo of this width.
    pub fn with_joints(mut self, joints: Joints, width: u32) -> Self {
        let joints = joints.moved(|at| at * (1.0 / width as f32));
        let joints = joints_on(&self.about, self.pixels.width(), joints);
        self.about.joints = joints.or(self.about.joints);
        self
    }

    /// A copy with at most so many pixels from side to side.
    pub fn at_most(&self, side: u32) -> Self {
        let (width, height) = self.pixels.dimensions();
        let times = side as f32 / width.max(height) as f32;
        if times >= 1.0 {
            return self.clone();
        }
        let [wide, high] = [width, height].map(|side| ((side as f32 * times) as u32).max(1));
        let (x, y) = (wide as f32 / width as f32, high as f32 / height as f32);
        let mut about = self.about.clone();
        let parts = about.head.iter_mut().chain(&mut about.bill);
        for part in parts.chain(&mut about.eyes) {
            let area = &mut part.area;
            (area.left, area.right) = (area.left * x, area.right * x);
            (area.top, area.bottom) = (area.top * y, area.bottom * y);
        }
        let scaled = |p: Point| Point::new(p.x * x, p.y * y);
        about.joints = about.joints.map(|joints| joints.moved(scaled));
        Self {
            pixels: thumbnail(&self.pixels, wide, high),
            about,
            is_round: self.is_round,
        }
    }

    pub fn bird(self) -> Option<Bird> {
        let mut bird = Bird::new(self.pixels, self.about)?;
        if self.is_round {
            // The side of a small, flat oval looks like the straight edge at which a cutout ends where the bird does not.
            bird.is_cut = [false; 4];
        }
        Some(bird)
    }

    /// The bird with few pixels, which is measured quickly. In units, it is the same.
    pub fn small(&self) -> Option<Bird> {
        self.at_most(SMALL).bird()
    }

    /// For the cache: what is known about the bird in one line, and then the picture.
    pub fn file(&self) -> Option<Vec<u8>> {
        let mut file = serde_json::to_vec(&self.about).ok()?;
        file.push(b'\n');
        let mut png = std::io::Cursor::new(Vec::new());
        self.pixels
            .write_to(&mut png, image::ImageFormat::Png)
            .ok()?;
        file.extend(png.into_inner());
        Some(file)
    }

    pub fn read(file: &[u8]) -> Option<Self> {
        let end = file.iter().position(|byte| *byte == b'\n')?;
        Some(Self {
            about: serde_json::from_slice(&file[..end]).ok()?,
            pixels: image::load_from_memory(&file[end + 1..]).ok()?.into_rgba8(),
            is_round: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::examples;

    #[test]
    fn a_round_piece_looks_where_the_bird_does() {
        let (file, _, bird) = examples::birds().remove(0);
        let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
        let photo = beaker::photo::read(&folder.join(file)).unwrap();
        let round = Cutout::round(&photo, &bird).unwrap();
        assert!(round.is_round);
        assert_eq!(round.pixels.get_pixel(0, 0).0[3], 0);
        let bytes = std::fs::read(folder.join("cutouts").join(file)).unwrap();
        let (_, bounds, _) = examples::birds().remove(0);
        let cutout = Cutout::stored(&bytes, bounds, photo.pixels.width(), &bird).unwrap();
        let [round, cutout] = [round, cutout].map(|cutout| cutout.bird().unwrap());
        assert_eq!(round.gaze, cutout.gaze);
    }

    /// Before its cutout is there, nobody knows whether something is missing of a bird.
    #[test]
    fn nothing_is_missing_of_a_round_piece() {
        let (file, _, mut bird) = examples::birds().remove(0);
        let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
        let photo = Photo {
            pixels: image::RgbImage::new(1000, 1000),
            ..beaker::photo::read(&folder.join(file)).unwrap()
        };
        for (width, height) in [(20.0, 20.0), (90.0, 40.0), (40.0, 90.0), (900.0, 60.0)] {
            let bbox = &mut bird.body.bbox;
            (bbox.x1, bbox.x2) = (50.0, 50.0 + width);
            (bbox.y1, bbox.y2) = (50.0, 50.0 + height);
            let round = Cutout::round(&photo, &bird).unwrap();
            for bird in [round.small(), round.bird()] {
                assert_eq!(bird.unwrap().missing_part(), None, "{width} by {height}");
            }
        }
    }

    /// Otherwise a print draws the eyes next to the birds.
    #[test]
    fn examples_have_their_eyes_on_the_bird() {
        let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        for (example, birds) in examples::list().iter().zip(examples::all_birds()) {
            assert_eq!(example.cutouts.len(), birds.len(), "{}", example.file);
            for (k, bird) in birds.iter().enumerate() {
                let (file, part) = example.cutout(k).unwrap();
                let cutout = std::fs::read(folder.join(&file)).unwrap();
                let cutout = Cutout::stored(&cutout, part, 1400, bird).unwrap();
                let (width, height) = image::image_dimensions(folder.join(&file)).unwrap();
                let scale = width.max(height) as f32 / part.width.max(part.height) as f32;
                for (side, whole) in [(width, part.width), (height, part.height)] {
                    let off = side as f32 - whole as f32 * scale;
                    assert!(off.abs() < 1.0, "{file}: {off}");
                }
                for eye in &cutout.about.eyes {
                    let at = eye.area.center();
                    let alpha = cutout.pixels.get_pixel(at.x as u32, at.y as u32).0[3];
                    assert_eq!(alpha, 255, "{file}: {at:?}");
                }
            }
        }
    }

    #[test]
    fn a_small_copy_is_the_same_bird() {
        let (file, bounds, bird) = examples::birds().remove(3);
        let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/cutouts");
        let file = std::fs::read(folder.join(file)).unwrap();
        let cutout = Cutout::stored(&file, bounds, 1400, &bird).unwrap();
        let known = Cutout::read(&cutout.file().unwrap()).unwrap();
        assert_eq!(
            (&known.pixels, &known.about),
            (&cutout.pixels, &cutout.about)
        );
        let (small, large) = (cutout.small().unwrap(), cutout.bird().unwrap());
        assert_eq!(small.gaze.is_some(), large.gaze.is_some());
        let [(a, _), (b, _)] = [small.head.unwrap(), large.head.unwrap()];
        assert!((a - b).length() < 0.03, "{a:?} {b:?}");
    }
}
