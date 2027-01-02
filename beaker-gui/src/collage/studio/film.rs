//! Files of scenes and of birds that move: pictures, GIFs, and files for a website. Whether the birds are in a collage or in a scene,
//! all are made in the same way: in steps, so that other orders are heard in between.

use std::sync::Arc;

use anyhow::{Context, Result};
use beaker::collage::credit::credits;
use beaker::collage::{ground, Bird, Credit, Scenery};
use beaker_animation::live::{About, Live, Staged};
use beaker_animation::scene::air::Air;
use beaker_animation::scene::{Made, Painter, Reel};
use beaker_animation::{Rig, Scene, Skin};
use image::codecs::jpeg::JpegEncoder;
use image::{DynamicImage, RgbImage, Rgba, RgbaImage};
use serde::{Deserialize, Serialize};

use super::scene::{Collage, Set as Planned};
use super::{finish, Studio, Told, PLANTS, QUALITY};
use crate::collage::animation::{FileKind, OF_GIF};
use crate::collage::Paper;

/// The longer side of a collage in pixels. More would make a GIF too large to send. A browser draws the same few pictures again and
/// again, so those can be sharp on every screen.
const LONGEST: f32 = 800.0;
const LONGEST_LIVE: f32 = 1200.0;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Order {
    pub number: u64,
    pub kind: FileKind,
    /// The number of the scene or the collage, which the studio has planned already.
    pub of: u64,
    /// Whether bones and tags are in it.
    pub is_explained: bool,
    /// How large a picture is at most.
    pub size: [u32; 2],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Answer {
    /// How much of a file is done.
    Share { number: u64, share: f32 },
    /// The finished file comes beside it, or there is a problem.
    Done {
        number: u64,
        result: Result<(), String>,
    },
}

/// The file that is made now.
pub struct Film {
    order: Order,
    /// Does the next step, once it has begun.
    step: Option<Step>,
}

type Step = Box<dyn FnMut() -> Result<Made> + Send>;

/// Everything that can be seen in a file.
pub(super) struct Set {
    scene: Arc<Scene>,
    birds: Vec<Bird>,
    skins: Arc<[Skin]>,
    /// The picture behind the birds, and its file if that is as it came.
    picture: RgbImage,
    file: Option<Vec<u8>>,
    air: Option<Air>,
    plants: Vec<Bird>,
    credits: Vec<Credit>,
    is_explained: bool,
}

impl Film {
    pub fn new(order: Order) -> Self {
        Self { order, step: None }
    }

    /// Whether it still has to begin with what has this number.
    pub fn needs(&self, number: u64) -> bool {
        self.order.of == number && self.step.is_none()
    }
}

impl Set {
    /// The best moment.
    pub(super) fn picture(self, size: [u32; 2]) -> (RgbaImage, f32) {
        let Self { scene, birds, .. } = self;
        let moment = scene.best(&birds, &self.skins);
        let size = scene.fitted(moment, &birds, &self.skins, size);
        let painter = Painter::new(scene, &birds, self.skins, self.picture, &[], self.air, size);
        let picture = painter.with_plants(&self.plants).picture(moment);
        (picture, moment)
    }

    fn jpeg(self, size: [u32; 2]) -> Result<Vec<u8>> {
        let picture = DynamicImage::from(self.picture(size).0).into_rgb8();
        let mut file = Vec::new();
        JpegEncoder::new_with_quality(&mut file, QUALITY).encode_image(&picture)?;
        Ok(file)
    }

    fn film(self, Order { kind, size, .. }: Order) -> Result<Step> {
        if kind == FileKind::Picture {
            let mut set = Some(self);
            return Ok(Box::new(move || {
                let set = set.take().context("it is made already")?;
                Ok(Made::All(set.jpeg(size)?))
            }));
        }
        let Self { scene, birds, .. } = self;
        let (skins, picture, air) = (self.skins, self.picture, self.air);
        let Some(kind) = kind.live() else {
            let reel = Reel::new(scene, &birds, skins, picture, &[], air, OF_GIF);
            let reel = reel.with_plants(&self.plants);
            let mut reel = match self.is_explained {
                true => reel.explained(),
                false => reel,
            };
            return Ok(Box::new(move || reel.step()));
        };
        let actors = scene.actors.iter();
        let actors = actors.filter(|actor| !birds[actor.bird].is_decoration);
        let names = Vec::from_iter(actors.map(|actor| actor.name.as_deref()));
        let about = About::birds(&names, self.credits);
        let staged = Staged::new(scene, &birds, skins, picture, self.file, Vec::new(), air)?;
        let staged = staged.with_plants(&self.plants)?;
        let mut live = Live::new(Box::new(staged), about, kind);
        Ok(Box::new(move || live.step()))
    }
}

impl Studio {
    /// The next step of a file, if there is one to make.
    pub(super) fn film(&mut self) -> Option<Vec<Told>> {
        let mut film = self.film.take()?;
        let number = film.order.number;
        let made = match &mut film.step {
            Some(step) => step(),
            None => self.begin(&film.order).map(|step| {
                film.step = Some(step);
                Made::Share(0.0)
            }),
        };
        let (answer, bytes) = match made {
            Ok(Made::Share(share)) => {
                self.film = Some(film);
                (Answer::Share { number, share }, None)
            }
            Ok(Made::All(bytes)) => {
                let result = Ok(());
                (Answer::Done { number, result }, Some(bytes))
            }
            Err(error) => {
                let result = Err(format!("{error:#}"));
                (Answer::Done { number, result }, None)
            }
        };
        Some(vec![(super::Answer::Film(answer), bytes)])
    }

    fn begin(&mut self, order: &Order) -> Result<Step> {
        let set = self.scene.set(order.of);
        let set = set.context("it is not there any more")?;
        let set = match set.collage.clone() {
            Some(collage) => {
                let longest = order.kind.live().map_or(LONGEST, |_| LONGEST_LIVE);
                let birds = set.birds.clone();
                self.of_collage(&collage, birds, longest)?
            }
            None => self.of_scene(set, order.is_explained)?,
        };
        set.film(order.clone())
    }

    /// A collage of these birds as it is on the screen, although better cutouts may have come since.
    fn of_collage(&mut self, collage: &Collage, birds: Vec<Bird>, longest: f32) -> Result<Set> {
        let (found, plan) = (&collage.found, &collage.plan);
        let [width, height] = found.arrangement.size;
        let times = (longest / width.max(height) as f32).min(1.0);
        let arrangement = found.arrangement.clone().scaled(times);
        let shown = found.shown();
        let finish = finish(plan, &shown);
        let [width, height] = arrangement.size;
        let mut below = match self.canvas(plan.paper, arrangement.size, false)? {
            Some(picture) => picture,
            // A GIF has no half-transparent pixels, so it needs a background.
            None => {
                let [r, g, b] = finish.ground.unwrap_or_else(|| ground::pale(&shown));
                RgbaImage::from_pixel(width, height, Rgba([r, g, b, 255]))
            }
        };
        self.draw_below(&mut below, &arrangement, &finish);
        let mut above = RgbaImage::new(width, height);
        arrangement.setting.draw_above(&mut above, &finish);

        let paper = beaker_animation::scene::Paper {
            finish,
            typical: times * found.typical().unwrap_or(1.0),
            above: Some(above),
            ..collage.paper(arrangement.size)
        };
        let homes = collage.homes(times);
        let skins = homes.iter().zip(&birds).map(|(home, bird)| {
            let fix = collage
                .sheet
                .fixes
                .get(&home.key)
                .cloned()
                .unwrap_or_default();
            paper.skin(bird, Rig::corrected(bird, &fix), &home.place)
        });
        let skins = Arc::<[Skin]>::from_iter(skins);
        let scene = Scene::on_paper(&birds, &skins, &homes, paper);
        Ok(Set {
            scene: scene.into(),
            birds,
            skins,
            picture: DynamicImage::from(below).into_rgb8(),
            file: None,
            air: None,
            plants: Vec::new(),
            credits: match plan.paper {
                Paper::Picture(scenery) => vec![scenery.credit()],
                _ => Vec::new(),
            },
            is_explained: false,
        })
    }

    pub(super) fn of_scene(&self, set: &Planned, is_explained: bool) -> Result<Set> {
        let picture = self.whole_stage(set);
        let scene = set.scene.clone();
        let plants = scene.decorations();
        let cutouts = scene.decorations().map(|plant| {
            let plant = self.birds.get(&(PLANTS + plant as u32));
            plant.map(|plant| plant.bird.clone())
        });
        let cutouts = cutouts.collect::<Option<Vec<_>>>();
        let scenery = scene.stage.scenery.filter(|_| set.photo.is_none());
        let of_scenery = scenery.map(Scenery::credit).into_iter();
        Ok(Set {
            birds: set.birds.clone(),
            skins: set.skins.clone(),
            picture: picture.context("the picture behind the birds is missing")?,
            file: scenery.and_then(|scenery| self.sceneries.get(&scenery).cloned()),
            air: set.air.clone(),
            plants: cutouts.context("the picture of a plant is missing")?,
            credits: credits(of_scenery.chain(plants.map(|plant| plant.credit()))),
            is_explained,
            scene,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use beaker::collage::made_up;

    use super::super::scene::{self, Sheet};
    use super::super::Order as Any;
    use super::*;
    use crate::collage::animation::Motion;
    use crate::collage::{Choice, Kind};

    /// A GIF of four birds on this paper.
    fn gif(studio: &mut Studio, paper: Paper) -> Vec<u8> {
        for (number, bird) in made_up::birds(4).into_iter().enumerate() {
            studio.add(number as u32, bird);
        }
        let mut choice = Choice::default();
        choice.recipe.paper = paper;
        let seats = Vec::from_iter((0..4).map(|bird| (bird, bird)));
        let plan = choice.plan(Kind::Page, &seats, [300, 200]);
        let sheet = Sheet {
            picture: 1,
            ways: BTreeMap::new(),
            fixes: BTreeMap::new(),
            how: Motion::default().how(),
        };
        studio.take(Any::Show {
            number: 1,
            view: plan.size,
            plan: plan.into(),
            is_rough: false,
            stays: None,
        });
        studio.take(Any::Scene(scene::Order::Bend {
            number: 1,
            sheet: sheet.into(),
            shown: 0,
        }));
        studio.take(Any::Film(Some(Order {
            number: 1,
            kind: FileKind::Gif,
            of: 1,
            is_explained: false,
            size: [300, 200],
        })));
        let told = std::iter::from_fn(|| studio.step(&|| true)).flatten();
        let (_, bytes) = told.last().unwrap();
        bytes.unwrap()
    }

    #[test]
    fn a_gif_has_the_picture_behind_the_birds() {
        let mut studio = Studio::default();
        studio.hang(Scenery::Sunset, Scenery::Sunset.file().to_vec());
        let bytes = gif(&mut studio, Paper::Picture(Scenery::Sunset));
        let mut options = gif::DecodeOptions::new();
        options.set_color_output(gif::ColorOutput::RGBA);
        let mut file = options.read_info(&bytes[..]).unwrap();
        // The first frame shows everything.
        let first = file.read_next_frame().unwrap().unwrap();
        let (width, height) = (first.width.into(), first.height.into());
        let gif = RgbaImage::from_raw(width, height, first.buffer.to_vec()).unwrap();
        let picture = crate::examples::picture(Scenery::Sunset.file()).unwrap();
        let backdrop = Scenery::Sunset.backdrop(picture.into_rgb8());
        let canvas = backdrop.canvas(gif.dimensions().into());
        // The palette changes each pixel a little, and birds cover the middle.
        let mean = |picture: &RgbaImage, top: u32| {
            let all = (0..12).flat_map(|x| (top..top + 12).map(move |y| (x, y)));
            all.fold([0.0; 3], |sum: [f32; 3], (x, y)| {
                let pixel = picture.get_pixel(x, y);
                [0, 1, 2].map(|k| sum[k] + f32::from(pixel[k]) / 144.0)
            })
        };
        for top in [0, gif.height() - 12] {
            let [is, should] = [&gif, &canvas].map(|picture| mean(picture, top));
            for (is, should) in is.iter().zip(should) {
                assert!((is - should).abs() < 12.0, "{is} instead of {should}");
            }
        }
    }
}
