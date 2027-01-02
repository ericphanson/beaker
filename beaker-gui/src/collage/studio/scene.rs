//! Birds that move through a scene. The studio plans it, and works out its frames ahead of time, so that the page only has to
//! draw them. `beaker_animation::scene` has the rules.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use anyhow::{Context, Result};
use beaker::collage::credit::credits;
use beaker::collage::{bough, Bird, Decoration, Names, Point, Scenery};
use beaker_animation::clip::Made;
use beaker_animation::live::{About, Live, Staged};
use beaker_animation::scene::air::{finer, Air};
use beaker_animation::scene::explain::Tags;
use beaker_animation::scene::paint::{self, Layer, Look};
use beaker_animation::scene::{frame, Choice, Light, Plot, Reel, Stage};
use beaker_animation::{Bone, Fix, Lively, Reason, Scene, Skin};
use image::RgbImage;
use serde::{Deserialize, Serialize};

use super::{animation, premultiplied, Member, Studio, Told, PLANTS, STALE};
use crate::collage::animation::{FileKind, Motion, OF_GIF, SECONDS};
use crate::examples;

/// How many frames the page gets for each second. It draws more if the screen can show more.
pub const FRAMES: f32 = 30.0;
/// So many scenes are kept for "Undo". Before that, all birds get new places.
const BASES: usize = 50;

/// What a scene depends on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Wish {
    /// The birds that can be in it.
    pub birds: Vec<Candidate>,
    pub fixes: BTreeMap<u32, Fix>,
    /// `None` for the picture that suits them, or if there is another photo.
    pub scenery: Option<Scenery>,
    pub photo: Option<Background>,
    /// As in `animation::Motion`.
    pub plants: Option<Vec<Decoration>>,
    pub plot: Plot,
    pub lively: Lively,
    pub wind: f32,
    pub light: f32,
    /// How many birds there are at most.
    pub most: usize,
    /// How many there will be if more are on their way. Otherwise 0.
    pub expected: usize,
    /// Those that a person has put in.
    pub wanted: Vec<u32>,
    pub seed: u64,
    pub size: [u32; 2],
    /// See `collage::Choice::arranged`.
    pub arranged: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    pub bird: u32,
    /// See `beaker_animation::key`. Another photo of a bird has the key of the first one, and gets its place.
    pub key: u32,
    pub names: Option<Names>,
}

/// The person's own photo behind a scene. `Desk::put_behind` gives the studio its pixels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Background {
    pub number: u32,
    pub stage: Stage,
    /// The birds that can be seen in it, so that they aren't in front of it as well.
    pub there: Vec<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Order {
    /// It replaces a scene that is not planned yet.
    Plan {
        number: u64,
        wish: Box<Wish>,
        /// The scene from which this one goes on. Birds of which nothing has changed keep their places. `None` if all get new ones.
        base: Option<u64>,
        /// The size of the canvas in pixels of the screen, and of the letters beside the birds in pixels of the scene.
        view: [u32; 2],
        font: f32,
        /// The scene on the screen. The studio keeps it, and forgets the others.
        shown: u64,
        /// The versions of the pictures of birds that the page has. It drops those that are not in the scene on the screen.
        has: Vec<u32>,
    },
    /// So many frames from this one on. After the last one of the loop, they begin again.
    Frames {
        number: u64,
        from: u32,
        count: u32,
        is_explained: bool,
    },
    /// The answers are those to `animation::Order::Gif`, and `animation::Order::NoGif` ends it.
    Gif {
        number: u64,
        kind: FileKind,
        scene: u64,
        is_explained: bool,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Answer {
    Planned(Box<Planned>),
    /// The picture behind the birds, or the part of it that is in front of their feet. If the wind moves it, its mesh follows as for
    /// a bird.
    Stage {
        number: u64,
        is_front: bool,
        size: [u32; 2],
    },
    /// The picture of one of `Planned::plants`, by its position. Its mesh follows as for a bird.
    Plant {
        number: u64,
        plant: usize,
        size: [u32; 2],
    },
    /// The picture of a bird, and after that its mesh, whose points are fractions of the picture (see `frame::write`).
    Bird {
        bird: u32,
        version: u32,
        size: [u32; 2],
    },
    /// What people can read and see about a scene. The layers beside it are behind all birds.
    Explained(u64, Box<Explained>),
    Frame {
        number: u64,
        frame: u32,
        is_explained: bool,
    },
}

/// A scene without its pictures.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Planned {
    pub number: u64,
    /// Whether birds that are also in the scene on the screen have the same places there.
    pub keeps_places: bool,
    pub size: [u32; 2],
    /// The picture of beaker behind the birds, unless it is another photo.
    pub scenery: Option<Scenery>,
    pub has_front: bool,
    /// The plants to which the layers refer. The studio needs their files, see `Desk::plant`.
    pub plants: Vec<Decoration>,
    /// Whether beaker would choose plants for this stage. See `Stage::suits_plants`.
    pub suits_plants: bool,
    /// The pictures among which beaker chooses, from the one that suits these birds best.
    pub suiting: Vec<Scenery>,
    /// Whether the picture or a plant in front of it moves if there is wind, and whether birds look different in the light there.
    pub has_wind: bool,
    pub has_light: bool,
    /// The birds to which the layers refer, and the version of the picture of each one that can be seen.
    pub birds: Vec<(u32, Option<u32>)>,
    /// Without any, there is no picture, either.
    pub actors: Vec<Acting>,
    pub left_out: Vec<(u32, Reason)>,
    pub reasons: Vec<Reason>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Acting {
    /// What it looks like most of the time, and while it is away.
    pub birds: Vec<u32>,
    pub reasons: Vec<Reason>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Explained {
    /// See `Tags::texts`.
    pub texts: Vec<Vec<String>>,
    /// Words for the parts of the picture, and whether each is above its point.
    pub words: Vec<(String, Point, bool)>,
    /// The bones of each bird that can be seen, as they are in its photo.
    pub bones: Vec<Vec<Bone>>,
}

/// What is left to do, and what is known.
#[derive(Default)]
pub struct Work {
    plan: Option<Coming>,
    frames: VecDeque<(u64, u32, u32, bool)>,
    pictures: VecDeque<Picture>,
    /// The version of the last one.
    version: u32,
    gif: Option<Gif>,
    birds: BTreeMap<u32, Ready>,
    scenes: Vec<Set>,
    bases: VecDeque<Base>,
    /// The last photo that somebody has put behind the birds.
    photo: Option<(u32, RgbImage)>,
}

/// A scene from which another one can go on.
struct Base {
    number: u64,
    scene: Arc<Scene>,
    choice: Choice,
    /// As in `Wish`.
    plants: Option<Vec<Decoration>>,
    arranged: u32,
}

struct Coming {
    number: u64,
    wish: Wish,
    base: Option<u64>,
    view: [u32; 2],
    font: f32,
    shown: u64,
    has: Vec<u32>,
}

/// A bird that can move.
struct Ready {
    /// Of its cutout.
    version: u32,
    fix: Fix,
    bird: Bird,
    skin: Skin,
    /// The version, the size and the light of its last picture, see [`STALE`].
    picture: Option<(u32, f32, Light)>,
}

/// A planned scene.
struct Set {
    number: u64,
    scene: Arc<Scene>,
    /// The number of the photo behind it, unless that is a picture of beaker.
    photo: Option<u32>,
    numbers: Vec<u32>,
    birds: Vec<Bird>,
    skins: Arc<[Skin]>,
    tags: Option<Tags>,
    font: f32,
    view: [u32; 2],
    /// What the wind does to the picture behind them. `None` if nothing in it moves.
    air: Option<Air>,
    /// Whether the page has that picture.
    has_stage: bool,
    /// How many pictures of plants it has.
    planted: usize,
}

/// A picture of a bird that the page still has to get.
struct Picture {
    number: u32,
    version: u32,
    bird: Bird,
    skin: Skin,
    size: f32,
    light: Light,
}

struct Gif {
    number: u64,
    kind: FileKind,
    scene: u64,
    is_explained: bool,
    /// Does the next step, once it has begun.
    step: Option<Box<dyn FnMut() -> Result<Made> + Send>>,
}

impl Ready {
    fn new(member: &Member, fix: Fix) -> Self {
        let bird = member.bird.clone().without_loose_pieces();
        Self {
            version: member.version,
            skin: paint::corrected(&bird, &fix),
            fix,
            bird,
            picture: None,
        }
    }
}

impl Work {
    pub fn take(&mut self, order: Order) {
        match order {
            Order::Plan {
                number,
                wish,
                base,
                view,
                font,
                shown,
                has,
            } => {
                let wish = *wish;
                self.plan = Some(Coming {
                    number,
                    wish,
                    base,
                    view,
                    font,
                    shown,
                    has,
                });
            }
            Order::Frames {
                number,
                from,
                count,
                is_explained,
            } => self.frames.push_back((number, from, count, is_explained)),
            Order::Gif {
                number,
                kind,
                scene,
                is_explained,
            } => {
                self.gif = Some(Gif {
                    number,
                    kind,
                    scene,
                    is_explained,
                    step: None,
                });
            }
        }
    }

    pub fn put_behind(&mut self, photo: u32, pixels: RgbImage) {
        self.photo = Some((photo, pixels));
    }

    /// A bird is known better now. The scenes that are there keep it as it is.
    pub fn outdate(&mut self, bird: u32) {
        self.birds.remove(&bird);
    }

    pub fn end_gif(&mut self) {
        self.gif = None;
    }
}

fn told(answer: Answer, bytes: Option<Vec<u8>>) -> Told {
    (super::Answer::Scene(answer), bytes)
}

impl Studio {
    /// The next frames, which are more urgent than everything else.
    pub(super) fn frames(&mut self) -> Option<Vec<Told>> {
        let (number, from, count, is_explained) = self.scene.frames.pop_front()?;
        let mut scenes = self.scene.scenes.iter_mut();
        let Some(set) = scenes.find(|set| set.number == number) else {
            return Some(Vec::new());
        };
        let mut all = Vec::new();
        let (scene, skins) = (&set.scene, &set.skins);
        if is_explained && set.tags.is_none() {
            let tags = Tags::of_font(scene, skins, set.font);
            let is_shown = |bird: &usize| scene.largest(*bird).is_some();
            let bones = |bird: usize| match is_shown(&bird) {
                true => skins[bird].rig.bones(),
                false => Vec::new(),
            };
            let words = scene.words().into_iter();
            let explained = Explained {
                texts: tags.texts(),
                words: words
                    .map(|word| (word.text.into(), word.at, word.is_above))
                    .collect(),
                bones: (0..skins.len()).map(bones).collect(),
            };
            let marks = frame::write(&scene.marks(skins));
            all.push(told(
                Answer::Explained(number, explained.into()),
                Some(marks),
            ));
            set.tags = Some(tags);
        }
        let tags = set.tags.as_ref().filter(|_| is_explained);
        let loops = (SECONDS * FRAMES) as u32;
        all.extend((from..from + count).map(|frame| {
            let time = (frame % loops) as f32 / FRAMES;
            let layers = frame::write(&scene.frame(time, skins, set.air.as_ref(), tags));
            let answer = Answer::Frame {
                number,
                frame,
                is_explained,
            };
            told(answer, Some(layers))
        }));
        Some(all)
    }

    /// Does one piece of the other work, if there is any.
    pub(super) fn set_scene(&mut self) -> Option<Vec<Told>> {
        if let Some(coming) = self.scene.plan.take() {
            // One bird at a time, so that frames don't have to wait.
            let new = coming.wish.birds.iter().find_map(|one| {
                let number = &one.bird;
                let member = self.birds.get(number)?;
                let fix = coming.wish.fixes.get(number).cloned().unwrap_or_default();
                let ready = self.scene.birds.get(number);
                let is_ready = |ready: &Ready| ready.version == member.version && ready.fix == fix;
                (!ready.is_some_and(is_ready)).then(|| (*number, Ready::new(member, fix)))
            });
            if let Some((number, ready)) = new {
                self.scene.birds.insert(number, ready);
                self.scene.plan = Some(coming);
                return Some(Vec::new());
            }
            return Some(vec![told(self.plan(coming), None)]);
        }
        let of_stage = self.picture_of_stage();
        let of_stage = of_stage.or_else(|| self.picture_of_plant());
        let others = of_stage.or_else(|| self.picture_of_bird());
        others.or_else(|| self.film_scene())
    }

    fn plan(&mut self, coming: Coming) -> Answer {
        let Coming {
            number,
            wish,
            base,
            view,
            font,
            shown,
            has,
        } = coming;
        let (mut numbers, mut keys) = (Vec::new(), Vec::new());
        let (mut birds, mut skins) = (Vec::new(), Vec::new());
        for one in wish.birds {
            let Some(ready) = self.scene.birds.get(&one.bird) else {
                continue;
            };
            let mut bird = ready.bird.clone();
            bird.about.names = one.names;
            numbers.push(one.bird);
            keys.push(one.key);
            birds.push(bird);
            skins.push(ready.skin.clone());
        }
        let photo = wish.photo.as_ref().map(|photo| photo.number);
        let (stage, there) = match wish.photo {
            Some(photo) => (Some(photo.stage), photo.there),
            None => (wish.scenery.map(Stage::of), Vec::new()),
        };
        let of = |some: &[u32]| {
            let all = numbers.iter().enumerate();
            let some = all.filter(|(_, number)| some.contains(number));
            Vec::from_iter(some.map(|(k, _)| k))
        };
        let [width, height] = wish.size.map(|side| side as f32);
        let mut bases = self.scene.bases.iter();
        let base = base.and_then(|base| bases.position(|one| one.number == base));
        let base = base.and_then(|base| self.scene.bases.remove(base));
        let is_here = |base: &&Base| {
            let old = &base.choice;
            let old = (&old.stage, old.size, old.seed, &base.plants);
            old == (&stage, wish.size, wish.seed, &wish.plants)
        };
        let plants = match &wish.plants {
            None => Vec::new(),
            Some(chosen) if !chosen.is_empty() => chosen.clone(),
            // Only somebody who chooses a plant gets one in front of a photo.
            _ if stage.as_ref().is_some_and(|stage| !stage.suits_plants()) => Vec::new(),
            _ => vec![bough::suiting(&Vec::from_iter(&birds), wish.seed)],
        };
        // Other birds would be a reason for another plant.
        let plants = match base.as_ref().filter(is_here) {
            Some(base) => base.choice.plants.clone(),
            None => bough::stand(&plants, Point::new(width, height), wish.seed),
        };
        let choice = Choice {
            stage,
            size: wish.size,
            seconds: SECONDS,
            seed: wish.seed,
            lively: wish.lively,
            wind: wish.wind,
            wishes: BTreeMap::new(),
            places: BTreeMap::new(),
            journeys: BTreeMap::new(),
            deeds: BTreeMap::new(),
            part: None,
            plot: wish.plot,
            light: wish.light,
            most: wish.most,
            expected: wish.expected,
            squeeze: wish.most != Motion::default().most,
            there: of(&there),
            wanted: of(&wish.wanted),
            plants,
            // The collage has only one photo of each series, unless a person wants more.
            shots: Vec::new(),
            keys,
        };
        let scene = Arc::new(match &base {
            None => Scene::new(&birds, &skins, &choice),
            Some(base) if base.arranged == wish.arranged => {
                base.scene.fill(&birds, &skins, &choice)
            }
            Some(base) => base.scene.rearrange(&birds, &skins, &choice),
        });
        let scale = view[0] as f32 / scene.size[0] as f32;
        let work = &mut self.scene;
        let versions = numbers.iter().enumerate().map(|(k, number)| {
            let size = scene.largest(k).map(|size| size * scale);
            let ready = work.birds.get_mut(number);
            let version = size.zip(ready).map(|(size, ready)| {
                let fits = |(version, old, light): &(u32, f32, Light)| {
                    let is_sharp = size < STALE * old && *old < 3.0 * size;
                    has.contains(version) && is_sharp && *light == scene.light
                };
                if let Some((version, ..)) = ready.picture.filter(fits) {
                    return version;
                }
                work.version += 1;
                ready.picture = Some((work.version, size, scene.light));
                work.pictures.push_back(Picture {
                    number: *number,
                    version: work.version,
                    bird: birds[k].clone(),
                    skin: skins[k].clone(),
                    size,
                    light: scene.light,
                });
                work.version
            });
            (*number, version)
        });
        let versions: Vec<(u32, Option<u32>)> = versions.collect();
        // Nobody waits for the pictures of the scene before any more.
        let is_due = |one: &Picture| versions.contains(&(one.number, Some(one.version)));
        work.pictures.retain(is_due);
        let number_of = |bird: usize| numbers[bird];
        let map = scene.stage.scenery.map(|one| one.origin().wind);
        let map = map.and_then(examples::picture).map(|map| map.into_rgb8());
        // A log stays still.
        let mut boughs =
            (scene.plants.iter()).filter_map(|one| one.planted.decoration.origin().bough.as_ref());
        let has_twigs = boughs.any(|bough| !bough.limbs.is_empty());
        let planned = Planned {
            number,
            keeps_places: (work.scenes.iter())
                .any(|set| set.number == shown && scene.has_places_of(&set.scene)),
            size: scene.size,
            scenery: scene.stage.scenery,
            has_front: scene.cover.is_some(),
            plants: (scene.plants.iter())
                .map(|plant| plant.planted.decoration)
                .collect(),
            suits_plants: scene.stage.suits_plants(),
            suiting: scene.suiting.clone(),
            has_wind: has_twigs || map.as_ref().is_some_and(Air::can_move),
            has_light: scene.stage.light.is_some_and(|light| !light.is_none()),
            birds: versions,
            actors: (scene.actors.iter())
                .map(|actor| Acting {
                    birds: [Some(actor.bird), actor.in_flight().map(|(bird, _)| bird)]
                        .into_iter()
                        .flatten()
                        .map(number_of)
                        .collect(),
                    reasons: actor.reasons.clone(),
                })
                .collect(),
            left_out: (scene.left_out.iter())
                .map(|(bird, why)| (number_of(*bird), why.clone()))
                .collect(),
            reasons: scene.reasons.clone(),
        };
        // A GIF of a scene that was there before has not begun yet.
        let gif = work.gif.as_ref().filter(|gif| gif.step.is_none());
        let filmed = gif.map(|gif| gif.scene);
        work.scenes
            .retain(|set| set.number == shown || Some(set.number) == filmed);
        // Those that were used last come last.
        work.bases.extend(base);
        work.bases.push_back(Base {
            number,
            scene: scene.clone(),
            choice,
            plants: wish.plants,
            arranged: wish.arranged,
        });
        while work.bases.len() > BASES {
            work.bases.pop_front();
        }
        work.scenes.push(Set {
            number,
            air: map.and_then(|map| Air::new(&scene, &map)),
            has_stage: planned.actors.is_empty(),
            planted: 0,
            scene,
            photo,
            numbers,
            birds,
            skins: skins.into(),
            tags: None,
            font,
            view,
        });
        let scenes = &work.scenes;
        let is_used = |bird: &u32| scenes.iter().any(|set| set.numbers.contains(bird));
        work.birds.retain(|bird, _| is_used(bird));
        Answer::Planned(planned.into())
    }

    /// The whole picture of a stage, if it is there.
    fn whole_stage(&self, set: &Set) -> Option<RgbImage> {
        if let Some(photo) = set.photo {
            let own = self.scene.photo.as_ref();
            let (_, pixels) = own.filter(|(number, _)| *number == photo)?;
            return Some(pixels.clone());
        }
        let file = self.sceneries.get(&set.scene.stage.scenery?)?;
        Some(examples::picture(file)?.into_rgb8())
    }

    /// The picture behind the newest scene.
    fn picture_of_stage(&mut self) -> Option<Vec<Told>> {
        let set = self.scene.scenes.last().filter(|set| !set.has_stage)?;
        let whole = self.whole_stage(set)?;
        let number = set.number;
        let size = match &set.air {
            Some(_) => finer(&set.scene, whole.dimensions().into(), set.view),
            None => set.view,
        };
        let behind = paint::backdrop(&set.scene, whole, size);
        let front = paint::front(&set.scene, &behind);
        let mesh = set.air.as_ref().map(|air| Layer {
            look: Look::Stage,
            points: air.uv.clone(),
            opacity: Vec::new(),
            triangles: air.triangles.clone(),
        });
        let mesh = frame::write(&Vec::from_iter(mesh));
        let pictures = [(false, Some(behind)), (true, front)].into_iter();
        let told = pictures.filter_map(|(is_front, picture)| {
            let answer = Answer::Stage {
                number,
                is_front,
                size,
            };
            let mut bytes = premultiplied(picture?);
            bytes.extend(&mesh);
            Some(told(answer, Some(bytes)))
        });
        let told = told.collect();
        self.scene.scenes.last_mut()?.has_stage = true;
        Some(told)
    }

    /// The picture of the next plant in the newest scene, if its file is there.
    fn picture_of_plant(&mut self) -> Option<Vec<Told>> {
        let set = self.scene.scenes.last()?;
        let (number, k) = (set.number, set.planted);
        let plant = set.scene.plants.get(k)?.planted.decoration;
        let cutout = self.birds.get(&(PLANTS + plant as u32))?;
        let scale = set.view[0] as f32 / set.scene.size[0] as f32;
        let (mut picture, mesh) = paint::plant(&set.scene, k, &cutout.bird, scale * paint::BENDS);
        set.scene.light.shine(&mut picture);
        let answer = Answer::Plant {
            number,
            plant: k,
            size: picture.dimensions().into(),
        };
        let mut bytes = premultiplied(picture);
        bytes.extend(frame::write(&[mesh]));
        self.scene.scenes.last_mut()?.planted += 1;
        Some(vec![told(answer, Some(bytes))])
    }

    fn picture_of_bird(&mut self) -> Option<Vec<Told>> {
        let Picture {
            number,
            version,
            bird,
            skin,
            size,
            light,
        } = self.scene.pictures.pop_front()?;
        let (mut picture, uv) = paint::picture(&bird, &skin, size);
        light.shine(&mut picture);
        let mesh = Layer {
            look: Look::Bird(0),
            points: uv,
            opacity: Vec::new(),
            triangles: skin.triangles,
        };
        let answer = Answer::Bird {
            bird: number,
            version,
            size: picture.dimensions().into(),
        };
        let mut bytes = premultiplied(picture);
        bytes.extend(frame::write(&[mesh]));
        Some(vec![told(answer, Some(bytes))])
    }

    /// The next step of a GIF.
    fn film_scene(&mut self) -> Option<Vec<Told>> {
        let mut gif = self.scene.gif.take()?;
        let number = gif.number;
        let (answer, bytes) = match self.scene_step(&mut gif) {
            Ok(Made::Share(share)) => {
                self.scene.gif = Some(gif);
                (animation::Answer::Share { number, share }, None)
            }
            Ok(Made::All(bytes)) => {
                let result = Ok(());
                (animation::Answer::Gif { number, result }, Some(bytes))
            }
            Err(error) => {
                let result = Err(format!("{error:#}"));
                (animation::Answer::Gif { number, result }, None)
            }
        };
        Some(vec![(super::Answer::Animation(answer), bytes)])
    }

    fn scene_step(&self, gif: &mut Gif) -> Result<Made> {
        if let Some(step) = &mut gif.step {
            return step();
        }
        let mut scenes = self.scene.scenes.iter();
        let set = scenes.find(|set| set.number == gif.scene);
        let set = set.context("it is not there any more")?;
        let whole = self.whole_stage(set);
        let whole = whole.context("the picture behind the birds is missing")?;
        let (scene, skins, air) = (set.scene.clone(), set.skins.clone(), set.air.clone());
        let plants = scene.plants.iter().map(|plant| {
            let plant = self.birds.get(&(PLANTS + plant.planted.decoration as u32));
            plant.map(|plant| plant.bird.clone())
        });
        let plants = plants.collect::<Option<Vec<_>>>();
        let plants = plants.context("the picture of a plant is missing")?;
        let Some(kind) = gif.kind.live() else {
            let reel = Reel::new(scene, &set.birds, skins, whole, &[], air, OF_GIF);
            let reel = reel.with_plants(&plants);
            let mut reel = match gif.is_explained {
                true => reel.explained(),
                false => reel,
            };
            gif.step = Some(Box::new(move || reel.step()));
            return Ok(Made::Share(0.0));
        };
        let names = scene.actors.iter().map(|actor| actor.name.as_deref());
        let scenery = scene.stage.scenery.filter(|_| set.photo.is_none());
        let of_plants = scene.plants.iter();
        let of_plants = of_plants.map(|plant| plant.planted.decoration.credit());
        let credits = credits(scenery.map(Scenery::credit).into_iter().chain(of_plants));
        let about = About::birds(&Vec::from_iter(names), credits);
        let file = scenery.and_then(|scenery| self.sceneries.get(&scenery));
        let file = file.cloned();
        let staged = Staged::new(scene, &set.birds, skins, whole, file, Vec::new(), air)?;
        let mut live = Live::new(Box::new(staged.with_plants(&plants)?), about, kind);
        gif.step = Some(Box::new(move || live.step()));
        Ok(Made::Share(0.0))
    }
}
