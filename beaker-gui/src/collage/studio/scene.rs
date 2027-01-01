//! Birds that move through a scene. The studio plans it, and works out its frames ahead of time, so that the page only has to
//! draw them. `beaker_animation::scene` has the rules.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use anyhow::{Context, Result};
use beaker::collage::{backdrop, Bird, Names, Point, Scenery};
use beaker_animation::clip::Made;
use beaker_animation::scene::air::{finer, Air};
use beaker_animation::scene::explain::Tags;
use beaker_animation::scene::paint::{self, Layer, Look};
use beaker_animation::scene::{self, frame, Changes, Choice, Light, Plot, Reel, Stage};
use beaker_animation::{Bone, Fix, Lively, Reason, Scene, Skin, Way, Wish as OfBird};
use image::RgbImage;
use serde::{Deserialize, Serialize};

use super::{animation, premultiplied, Member, Studio, Told, STALE};
use crate::collage::animation::{OF_GIF, SECONDS};
use crate::examples;

/// How many frames the page gets for each second. It draws more if the screen can show more.
pub const FRAMES: f32 = 30.0;

/// What a scene depends on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Wish {
    /// The birds that can be in it.
    pub birds: Vec<Candidate>,
    pub fixes: BTreeMap<u32, Fix>,
    /// `None` for the picture that suits them, or if there is another photo.
    pub scenery: Option<Scenery>,
    pub photo: Option<Background>,
    pub plot: Plot,
    pub lively: Lively,
    /// How many birds there are at most.
    pub most: usize,
    /// How many more birds probably come. See `beaker_animation::scene::Choice`.
    pub to_come: usize,
    /// Those that a person has put in.
    pub wanted: Vec<u32>,
    /// What a person wants of single birds.
    pub wishes: BTreeMap<u32, OfBird>,
    pub seed: u64,
    pub size: [u32; 2],
    /// The scene to which birds have come since then, or from which some have gone. All others keep their places.
    pub base: Option<Box<Wish>>,
    /// The ways and sides that a person has chosen since then, in this order.
    pub others: Vec<Other>,
}

/// Another way or side for a bird when all birds had their places already.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Other {
    pub bird: u32,
    pub wish: OfBird,
    /// How many birds were there by then that aren't in the base.
    pub since: usize,
}

impl Other {
    pub fn is_at(&self, wish: &OfBird) -> bool {
        (self.wish.way, self.wish.side) == (wish.way, wish.side)
    }
}

impl Wish {
    /// The scene in which the birds got their places.
    pub fn base(&self) -> &Self {
        self.base.as_deref().unwrap_or(self)
    }

    /// Whether birds that are in both scenes have the same places.
    pub fn has_places_of(&self, other: &Self) -> bool {
        fn stage(wish: &Wish) -> impl PartialEq + '_ {
            let photo = wish
                .photo
                .as_ref()
                .map(|photo| (photo.number, &photo.stage));
            (wish.plot, wish.seed, wish.size, wish.scenery, photo)
        }
        fn birds(wish: &Wish) -> impl PartialEq + '_ {
            let ways = wish.wishes.iter();
            let ways = ways.map(|(bird, one)| (*bird, one.way, one.side));
            let ways = ways.filter(|(_, way, side)| way.is_some() || side.is_some());
            let ways = Vec::from_iter(ways);
            (&wish.birds, wish.most, &wish.wanted, wish.to_come, ways)
        }
        stage(self) == stage(other) && birds(self.base()) == birds(other.base())
    }

    /// Whether this bird can be in the scene.
    pub fn has(&self, bird: u32) -> bool {
        self.birds.iter().any(|one| one.bird == bird)
    }

    /// How a person wants a bird to move now, in this place.
    fn of(&self, bird: u32, place: &OfBird) -> OfBird {
        let now = self.wishes.get(&bird).copied().unwrap_or_default();
        OfBird {
            way: place.way,
            side: place.side,
            ..now
        }
    }

    /// The birds of the base, and those that have come since then.
    fn all_birds(&self) -> impl Iterator<Item = &Candidate> {
        let base = &self.base().birds;
        let is_new = |one: &&Candidate| !base.iter().any(|other| other.bird == one.bird);
        let base = base.iter().map(|one| {
            // Its name can be known by now.
            let now = self.birds.iter().find(|other| other.bird == one.bird);
            now.unwrap_or(one)
        });
        base.chain(self.birds.iter().filter(is_new))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    pub bird: u32,
    /// See `beaker_animation::key`.
    pub key: u64,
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
        scene: u64,
        is_explained: bool,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Answer {
    Planned(Box<Planned>),
    /// The picture behind the birds, or the part of it that is in front of their feet. After the first one, its mesh follows as for
    /// a bird, if the wind moves it.
    Stage {
        number: u64,
        is_front: bool,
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
    pub size: [u32; 2],
    /// The picture of beaker behind the birds, unless it is another photo.
    pub scenery: Option<Scenery>,
    pub has_front: bool,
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
    /// What it does, and everything that a person can choose for it.
    pub way: Way,
    pub ways: Vec<Way>,
    /// Where it goes during the loop, as points at even distances. Empty if it stays in its place.
    pub path: Vec<Point>,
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
    /// The last photo that somebody has put behind the birds.
    photo: Option<(u32, RgbImage)>,
}

struct Coming {
    number: u64,
    wish: Wish,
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
    scene: u64,
    is_explained: bool,
    reel: Option<Reel>,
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
                view,
                font,
                shown,
                has,
            } => {
                let wish = *wish;
                self.plan = Some(Coming {
                    number,
                    wish,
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
                scene,
                is_explained,
            } => {
                self.gif = Some(Gif {
                    number,
                    scene,
                    is_explained,
                    reel: None,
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
            let new = coming.wish.all_birds().find_map(|one| {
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
        let of_stage = self.picture_of_stage().or_else(|| self.picture_of_bird());
        of_stage.or_else(|| self.film_scene())
    }

    fn plan(&mut self, coming: Coming) -> Answer {
        let Coming {
            number,
            wish,
            view,
            font,
            shown,
            has,
        } = coming;
        let (mut numbers, mut keys) = (Vec::new(), Vec::new());
        let (mut birds, mut skins) = (Vec::new(), Vec::new());
        for one in wish.all_birds() {
            let Some(ready) = self.scene.birds.get(&one.bird) else {
                continue;
            };
            let mut bird = ready.bird.clone();
            bird.about.names.clone_from(&one.names);
            numbers.push(one.bird);
            keys.push(one.key);
            birds.push(bird);
            skins.push(ready.skin.clone());
        }
        let photo = wish.photo.as_ref().map(|photo| photo.number);
        let (stage, there) = match &wish.photo {
            Some(photo) => (Some(photo.stage.clone()), &photo.there[..]),
            None => (wish.scenery.map(Stage::of), &[][..]),
        };
        let those = |is_one: &dyn Fn(u32) -> bool| {
            let all = numbers.iter().enumerate();
            let some = all.filter(|(_, number)| is_one(**number));
            Vec::from_iter(some.map(|(k, _)| k))
        };
        let base = wish.base();
        let changes = Changes {
            out: those(&|bird| !wish.has(bird)),
            new: those(&|bird| !base.has(bird)),
            wanted: those(&|bird| wish.wanted.contains(&bird) && !base.wanted.contains(&bird)),
            most: Some(wish.most),
            others: (wish.others.iter())
                .filter_map(|other| {
                    let bird = numbers.iter().position(|number| *number == other.bird)?;
                    let (wish, since) = (wish.of(other.bird, &other.wish), other.since);
                    Some(scene::Other { bird, wish, since })
                })
                .collect(),
        };
        // Whoever was there before, or has another way since then, got a place without that.
        let wishes = numbers.iter().enumerate().map(|(k, number)| {
            let has_place =
                base.has(*number) || wish.others.iter().any(|other| other.bird == *number);
            let from = if has_place { base } else { &wish };
            let place = from.wishes.get(number).copied().unwrap_or_default();
            (k, wish.of(*number, &place))
        });
        let choice = Choice {
            stage,
            size: wish.size,
            seconds: SECONDS,
            seed: wish.seed,
            lively: wish.lively,
            wind: 1.0,
            wishes: wishes.collect(),
            plot: wish.plot,
            light: 1.0,
            most: base.most,
            there: those(&|bird| there.contains(&bird)),
            wanted: those(&|bird| base.wanted.contains(&bird)),
            // The collage has only one photo of each series, unless a person wants more.
            to_come: base.to_come,
            shots: Vec::new(),
            keys,
            changes,
        };
        let scene = Scene::new(&birds, &skins, &choice);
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
        let planned = Planned {
            number,
            size: scene.size,
            scenery: scene.stage.scenery,
            has_front: scene.cover.is_some(),
            birds: versions,
            actors: (scene.actors.iter().zip(scene.routes(&skins)))
                .map(|(actor, path)| Acting {
                    birds: [Some(actor.bird), actor.in_flight().map(|(bird, _)| bird)]
                        .into_iter()
                        .flatten()
                        .map(number_of)
                        .collect(),
                    way: actor.way,
                    ways: actor.ways.clone(),
                    path,
                    reasons: actor.reasons.clone(),
                })
                .collect(),
            left_out: (scene.left_out.iter())
                .map(|(bird, why)| (number_of(*bird), why.clone()))
                .collect(),
            reasons: scene.reasons.clone(),
        };
        // A GIF of a scene that was there before has not begun yet.
        let gif = work.gif.as_ref().filter(|gif| gif.reel.is_none());
        let filmed = gif.map(|gif| gif.scene);
        work.scenes
            .retain(|set| set.number == shown || Some(set.number) == filmed);
        let maps = examples::picture(backdrop::WIND);
        work.scenes.push(Set {
            number,
            air: maps.and_then(|maps| Air::new(&scene, &maps.into_rgb8())),
            has_stage: planned.actors.is_empty(),
            scene: scene.into(),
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
        let pictures = [(false, Some(behind), mesh), (true, front, Vec::new())].into_iter();
        let told = pictures.filter_map(|(is_front, picture, mesh)| {
            let answer = Answer::Stage {
                number,
                is_front,
                size,
            };
            let mut bytes = premultiplied(picture?);
            bytes.extend(mesh);
            Some(told(answer, Some(bytes)))
        });
        let told = told.collect();
        self.scene.scenes.last_mut()?.has_stage = true;
        Some(told)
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
        if let Some(reel) = &mut gif.reel {
            return reel.step();
        }
        let mut scenes = self.scene.scenes.iter();
        let set = scenes.find(|set| set.number == gif.scene);
        let set = set.context("it is not there any more")?;
        let whole = self.whole_stage(set);
        let whole = whole.context("the picture behind the birds is missing")?;
        let (scene, skins) = (set.scene.clone(), set.skins.clone());
        let reel = Reel::new(
            scene,
            &set.birds,
            skins,
            whole,
            &[],
            set.air.clone(),
            OF_GIF,
        );
        gif.reel = Some(match gif.is_explained {
            true => reel.explained(),
            false => reel,
        });
        Ok(Made::Share(0.0))
    }
}
