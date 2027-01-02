//! A [`Clip`], which is a collage whose birds move, as the source of a [live](super) file.

use anyhow::{bail, Context, Result};
use beaker_collage::image::DynamicImage;

use super::{still, File, Mesh, Name, Picture, Source, ALL};
use crate::clip::Clip;
use crate::scene::paint::{Layer, Look, Waving};

impl Clip {
    fn waving(&self, plant: usize) -> Option<&Waving> {
        self.boughs.as_ref()?.1.get(plant)
    }
}

impl Source for Clip {
    fn size(&self) -> [u32; 2] {
        self.below.dimensions().into()
    }

    fn seconds(&self) -> f32 {
        self.seconds
    }

    fn layers(&self, time: f32) -> Vec<(Name, Layer)> {
        let time = self.speed * time;
        let bent = self.bent(time);
        let plants = self.boughs.iter().flat_map(|(boughs, _)| &boughs.plants);
        let plants = plants.zip(&bent).enumerate();
        let plants = plants.map(|(k, (swaying, moved))| Layer {
            points: swaying.points(moved),
            ..Layer::new(Look::Plant(k))
        });
        let birds = self.cast.iter().enumerate().map(|(k, player)| {
            let (at, pose) = player.at(time, &bent);
            Layer {
                points: player.puppet.points(at, &pose),
                ..Layer::new(Look::Bird(k))
            }
        });
        let front = self.above.as_ref().map(|_| Layer::new(Look::Front));
        let all = [still(self.size())].into_iter().chain(plants);
        let all = all.chain(birds).chain(front);
        let named = all.enumerate().map(|(k, layer)| ([k, 0, 0, 0], layer));
        named.collect()
    }

    fn mesh(&self, look: Look) -> Option<Mesh> {
        Some(match look {
            Look::Bird(k) => self.cast.get(k)?.puppet.mesh(),
            Look::Plant(k) => self.waving(k)?.mesh(),
            Look::Stage => Mesh::square(),
            _ => return None,
        })
    }

    fn picture(&self, look: Look) -> Result<Picture> {
        Ok(match (look, &self.above) {
            (Look::Bird(k), _) => Picture::cutout(&self.cast[k].puppet.picture())?,
            (Look::Plant(k), _) => {
                let plant = self.waving(k).context("the collage has it")?;
                Picture::cutout(&plant.picture())?
            }
            (Look::Front, Some(above)) => Picture::cutout(above)?,
            (Look::Stage, _) => Picture::Colors {
                file: File::jpeg(&DynamicImage::from(self.below.clone()).into_rgb8())?,
                part: ALL,
                mask: None,
            },
            _ => bail!("a collage has nothing else"),
        })
    }
}
