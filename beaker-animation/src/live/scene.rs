//! A [`Scene`] as the source of a [live](super) file.

use std::sync::Arc;

use anyhow::{bail, Context, Result};
use beaker_collage::geometry::Point;
use beaker_collage::image::{DynamicImage, RgbImage, RgbaImage};
use beaker_collage::Bird;
use rayon::prelude::*;

use super::{still, File, Mesh, Name, Picture, Source, ALL};
use crate::scene::air::Air;
use crate::scene::paint::{backdrop, front, picture as of_bird, pictured, Layer, Look};
use crate::scene::Scene;
use crate::skin::Skin;

/// Pictures have so many times the pixels of the canvas from side to side, if their photos have that many. This is enough for a
/// phone, and for a large screen with two pixels per point.
const FINER: f32 = 1.6;

/// A scene with all its pictures.
pub struct Staged {
    scene: Arc<Scene>,
    skins: Arc<[Skin]>,
    /// Where the vertices of each bird are in its picture. `None` for those that the scene leaves out.
    birds: Vec<Option<(Vec<Point>, Picture)>>,
    /// The same for the corners of each plant.
    plants: Vec<(Vec<Point>, Picture)>,
    picture: RgbImage,
    file: Option<File>,
    own: Vec<Option<RgbaImage>>,
    air: Option<Air>,
}

impl Staged {
    /// `picture` is the whole picture of the stage, and `file` its file if there is one. If a browser can't show that, the part that
    /// is needed becomes a JPEG. `own` are the cutouts of the birds in it, in the order of
    /// [`Stage::birds`](crate::scene::Stage::birds). Without `air`, the stage stays still.
    pub fn new(
        scene: Arc<Scene>,
        birds: &[Bird],
        skins: Arc<[Skin]>,
        picture: RgbImage,
        file: Option<Vec<u8>>,
        own: Vec<Option<RgbaImage>>,
        air: Option<Air>,
    ) -> Result<Self> {
        let birds = birds.par_iter().zip(&skins[..]).enumerate();
        let birds = birds.map(|(k, (bird, skin))| {
            let Some(largest) = scene.largest(k) else {
                return Ok(None);
            };
            let (mut picture, places) = of_bird(bird, skin, FINER * largest);
            scene.light.shine(&mut picture);
            Ok(Some((places, Picture::cutout(&picture)?)))
        });
        Ok(Self {
            birds: birds.collect::<Result<_>>()?,
            plants: Vec::new(),
            file: file.and_then(File::of),
            scene,
            skins,
            picture,
            own,
            air,
        })
    }

    /// With the cutouts of [`Scene::plants`], in the same order.
    pub fn with_plants(mut self, cutouts: &[Bird]) -> Result<Self> {
        let plants = self.scene.plants.iter().zip(cutouts);
        let plants = plants.map(|(plant, cutout)| {
            let (width, height) = cutout.pixels.dimensions();
            let corners = [(0, 0), (width, 0), (width, height), (0, height)];
            let corners = corners.map(|(x, y)| cutout.to_units(Point::new(x as f32, y as f32)));
            let size = FINER * plant.planted.place(0, cutout).size;
            let (mut picture, places) = pictured(cutout, &corners, size);
            self.scene.light.shine(&mut picture);
            Ok((places, Picture::cutout(&picture)?))
        });
        self.plants = plants.collect::<Result<_>>()?;
        Ok(self)
    }

    /// The part of the stage behind the birds, in `times` the size of the canvas.
    fn stage(&self, times: f32) -> RgbaImage {
        let size = (self.scene.size).map(|side| (side as f32 * times).round() as u32);
        backdrop(&self.scene, self.picture.clone(), size)
    }
}

/// The parts of a plain layer that aren't connected, such as the rings around a bird, each as a layer of its own.
fn parts(layer: Layer) -> Vec<Layer> {
    let Look::Plain(_) = layer.look else {
        return vec![layer];
    };
    // Each part has vertices that follow each other.
    let mut starts = vec![true; layer.points.len()];
    for triangle in &layer.triangles {
        let (least, most) = (triangle.iter().min(), triangle.iter().max());
        if let (Some(&least), Some(&most)) = (least, most) {
            starts[least as usize + 1..=most as usize].fill(false);
        }
    }
    let mut starts = Vec::from_iter((0..starts.len()).filter(|&k| starts[k]));
    starts.push(layer.points.len());
    let parts = starts.windows(2).map(|ends| {
        let [from, to] = [ends[0], ends[1]];
        let own =
            (layer.triangles.iter()).filter(|corners| (from..to).contains(&(corners[0] as usize)));
        Layer {
            look: layer.look,
            points: layer.points[from..to].to_vec(),
            opacity: layer.opacity[from..to].to_vec(),
            triangles: Vec::from_iter(own.map(|corners| corners.map(|k| k - from as u32))),
        }
    });
    parts.collect()
}

impl Source for Staged {
    fn size(&self) -> [u32; 2] {
        self.scene.size
    }

    fn seconds(&self) -> f32 {
        self.scene.seconds
    }

    fn layers(&self, time: f32) -> Vec<(Name, Layer)> {
        let air = self.air.as_ref();
        let stage = match air {
            Some(air) => air.layer(&self.scene, time),
            None => still(self.scene.size),
        };
        let all = [([usize::MAX, 0], stage)].into_iter();
        let all = all.chain(self.scene.named(time, &self.skins, air));
        let parts = all.flat_map(|([who, number], layer)| {
            let kind = match layer.look {
                Look::Bird(bird) => bird,
                Look::Own(number) => number,
                _ => usize::MAX,
            };
            let parts = parts(layer).into_iter().enumerate();
            parts.map(move |(part, layer)| ([who, number, kind, part], layer))
        });
        parts.collect()
    }

    fn mesh(&self, look: Look) -> Option<Mesh> {
        Some(match look {
            Look::Bird(bird) => Mesh {
                places: self.birds[bird].as_ref()?.0.clone(),
                triangles: self.skins[bird].triangles.clone(),
            },
            Look::Stage => match &self.air {
                Some(air) => Mesh {
                    places: air.uv.clone(),
                    triangles: air.triangles.clone(),
                },
                None => Mesh::square(),
            },
            Look::Plant(plant) => Mesh {
                places: self.plants.get(plant)?.0.clone(),
                ..Mesh::square()
            },
            Look::Own(_) => Mesh::square(),
            _ => return None,
        })
    }

    fn picture(&self, look: Look) -> Result<Picture> {
        Ok(match look {
            Look::Plain(color) => Picture::Color(color),
            Look::Bird(bird) => {
                let bird = self.birds[bird].as_ref();
                bird.context("it is in the scene")?.1.clone()
            }
            Look::Plant(plant) => {
                let plant = self.plants.get(plant);
                plant.context("its picture is missing")?.1.clone()
            }
            Look::Own(number) => {
                let cutout = self.own.get(number).and_then(Option::as_ref);
                Picture::cutout(cutout.context("it was cut out")?)?
            }
            Look::Stage => match &self.file {
                Some(file) => Picture::Colors {
                    file: file.clone(),
                    part: self.scene.part,
                    mask: None,
                },
                None => {
                    let part = self.scene.part.size();
                    let has = part.x * self.picture.width() as f32 / self.scene.size[0] as f32;
                    let pixels = self.stage(has.clamp(1.0, FINER));
                    let pixels = DynamicImage::from(pixels).into_rgb8();
                    Picture::Colors {
                        file: File::jpeg(&pixels)?,
                        part: ALL,
                        mask: None,
                    }
                }
            },
            Look::Front => {
                let front = front(&self.scene, &self.stage(1.0)).context("the scene has one")?;
                Picture::Same {
                    look: Look::Stage,
                    mask: File::mask(&front)?,
                }
            }
            Look::Bones(_) | Look::Tag(_) => bail!("these are only for a GUI"),
        })
    }
}
