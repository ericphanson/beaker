//! Birds that move, through a scene or in their places in a collage. The studio plans how, and works out the frames ahead of time, so
//! that the page only has to draw them. `beaker_animation::scene` has the rules.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use beaker::collage::Reason;
use beaker::collage::{bough, Bird, Decoration, Names, Place, Point, Rect, Scenery, Sizes};
use beaker_animation::scene::air::{finer, Air};
use beaker_animation::scene::explain::Tags;
use beaker_animation::scene::paint::{self, Layer, Look};
use beaker_animation::scene::{
    frame, At, Choice, Game, Home, Input, Light, Paper, Plot, Stage, View, Where,
};
use beaker_animation::{Bone, End, Fix, Lively, Rig, Scene, Side, Skin, Way};
use image::RgbImage;
use serde::{Deserialize, Serialize};

use super::{premultiplied, Found, Member, Studio, Told, PLANTS, STALE};
use crate::collage::animation::{How, Motion, SECONDS};
use crate::collage::{Hand, Plan};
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
    pub sizes: Sizes,
    /// How many there will be if more are on their way. Otherwise 0.
    pub expected: usize,
    /// Those that a person has put in.
    pub wanted: Vec<u32>,
    /// What a person did to them.
    pub hands: BTreeMap<u32, Hand>,
    pub seed: u64,
    pub size: [u32; 2],
    /// See `collage::Choice::arranged`.
    pub arranged: u32,
    /// Whether somebody wants a picture and not a film.
    pub is_still: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    pub bird: u32,
    /// Whether it can be shown. Until it is cut out, it only counts for the choice of the place and for the sizes.
    pub is_cut: bool,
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

/// What a collage depends on whose birds move in their places.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sheet {
    /// The number of its picture. It has to be the last one that the studio has arranged.
    pub picture: u64,
    pub ways: BTreeMap<u32, Way>,
    pub fixes: BTreeMap<u32, Fix>,
    pub how: How,
}

/// This and the next one replace what is not planned yet.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Order {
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
    /// The birds of a collage begin to move. `shown` is as above.
    Bend {
        number: u64,
        sheet: Box<Sheet>,
        shown: u64,
    },
    /// The frame on the screen and the frame at which the input takes effect.
    Input {
        number: u64,
        now: u32,
        frame: u32,
        input: Input,
    },
    Frames(Batch),
}

/// The frames to make ahead of the one on the screen. A new round replaces outstanding answers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Batch {
    pub number: u64,
    pub round: u32,
    pub now: u32,
    pub from: u32,
    pub count: u32,
    pub is_explained: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Answer {
    /// For a collage, the mesh of each of its birds comes beside it, as it is in the photo.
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
        round: u32,
    },
}

/// A scene without its pictures.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Planned {
    pub number: u64,
    /// Whether birds that are also in the scene on the screen have the same places there.
    pub keeps_places: bool,
    /// For a picture that is still, and once all birds are there: its moment in seconds.
    pub best: Option<f32>,
    pub size: [u32; 2],
    /// The part of the background that it shows, in fractions.
    pub part: Rect,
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
    pub actors: Vec<Acting>,
    pub left_out: Vec<(u32, Reason)>,
    pub reasons: Vec<Reason>,
    /// The birds of a collage, in the same order as `birds`.
    pub jointed: Vec<Jointed>,
}

/// What the page has to know to draw a bird of a collage wherever somebody puts it, and to correct its joints.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Jointed {
    /// To which place its frames belong.
    pub place: Place,
    /// As they are in the photo.
    pub bones: Vec<Bone>,
    /// Those that a person can move.
    pub joints: Vec<End>,
    pub is_flying: bool,
    /// The same without the corrections.
    pub seems_to_fly: bool,
    pub flaps: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Acting {
    /// What it looks like most of the time, and while it is away.
    pub birds: Vec<u32>,
    pub reasons: Vec<Reason>,
    /// Whether it looks to the other side than in its photo, if it stays in its place.
    pub is_mirrored: Option<bool>,
    /// What it does in a scene.
    pub way: Way,
    pub ways: Vec<Way>,
    /// The middle of its way through the air, on the canvas.
    pub middle: Option<Point>,
    /// The point of the bird that is on the ground, in its own units.
    pub base: Point,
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
    plan: Option<Order>,
    frames: VecDeque<Batch>,
    pictures: VecDeque<Picture>,
    /// The version of the last one.
    version: u32,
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

/// A bird that can move.
struct Ready {
    /// Of its cutout.
    version: u32,
    fix: Fix,
    /// What its picture shows in a collage, where it has a border and a shadow.
    area: Option<Rect>,
    bird: Bird,
    skin: Skin,
    /// The version, the size and the light of its last picture, see [`STALE`].
    picture: Option<(u32, f32, Light)>,
}

/// A planned scene.
pub(super) struct Set {
    number: u64,
    pub scene: Arc<Scene>,
    game: Option<Game>,
    /// The number of the photo behind it, unless that is a picture of beaker.
    pub photo: Option<u32>,
    numbers: Vec<u32>,
    pub birds: Vec<Bird>,
    pub skins: Arc<[Skin]>,
    tags: Option<Tags>,
    font: f32,
    view: [u32; 2],
    /// What the wind does to the picture behind them. `None` if nothing in it moves.
    pub air: Option<Air>,
    /// Whether the page has that picture.
    has_stage: bool,
    /// How many pictures of plants it has.
    planted: usize,
    pub collage: Option<Collage>,
}

/// A collage whose birds move. The page has all pictures already, and only needs the frames.
#[derive(Clone)]
pub(super) struct Collage {
    pub found: Arc<Found>,
    pub plan: Plan,
    pub sheet: Sheet,
}

impl Collage {
    /// The places of its birds on a canvas with so many times as many pixels, from back to front.
    pub fn homes(&self, times: f32) -> Vec<Home> {
        let places = self.found.arrangement.places.iter();
        let number = |place: &Place| self.found.numbers[place.bird];
        let homes = places.map(|place| Home {
            key: number(place),
            place: Place {
                at: place.at * times,
                size: place.size * times,
                ..*place
            },
            wish: beaker_animation::Wish {
                way: self.sheet.ways.get(&number(place)).copied(),
                ..Default::default()
            },
        });
        homes.collect()
    }

    /// How they move. They do the same on the screen and in a file.
    pub fn paper(&self, size: [u32; 2]) -> Paper {
        let (moves, lively) = self.sheet.how;
        Paper {
            moves,
            lively,
            ..Paper::new(size, SECONDS, 0)
        }
    }
}

fn actors(scene: &Scene, number: impl Fn(usize) -> u32) -> Vec<Acting> {
    let acting = |actor: &beaker_animation::scene::Actor| Acting {
        birds: std::iter::once(actor.bird)
            .chain(actor.in_flight().map(|(bird, _)| bird))
            .map(&number)
            .collect(),
        reasons: actor.reasons.clone(),
        is_mirrored: actor.is_mirrored(),
        way: actor.way,
        ways: actor.ways.clone(),
        middle: scene.middle_of(actor),
        base: actor.base(),
    };
    scene.actors.iter().map(acting).collect()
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

impl Ready {
    /// A bird for a scene.
    fn new(member: &Member, fix: Fix) -> Self {
        let bird = member.bird.clone().without_loose_pieces();
        Self {
            version: member.version,
            skin: paint::corrected(&bird, &fix),
            fix,
            area: None,
            bird,
            picture: None,
        }
    }

    /// The same for a collage, where the bird may be another cutout than the newest one.
    fn on_paper(member: &Member, mut bird: Bird, fix: Fix, area: Rect) -> Self {
        bird.about.joints = member.bird.about.joints;
        Self {
            version: member.version,
            skin: Skin::new(&bird, Rig::corrected(&bird, &fix), &area),
            fix,
            area: Some(area),
            bird,
            picture: None,
        }
    }
}

impl Work {
    pub fn take(&mut self, order: Order) {
        match order {
            plan @ (Order::Plan { .. } | Order::Bend { .. }) => self.plan = Some(plan),
            Order::Input {
                number,
                now,
                frame,
                input,
            } => {
                self.frames.retain(|batch| batch.number != number);
                if let Some(set) = self.scenes.iter_mut().find(|set| set.number == number) {
                    let game = set
                        .game
                        .get_or_insert_with(|| Game::new(&set.scene, &set.skins, seconds(now)));
                    game.input(seconds(frame), input);
                }
            }
            Order::Frames(batch) => self.frames.push_back(batch),
        }
    }

    pub fn put_behind(&mut self, photo: u32, pixels: RgbImage) {
        self.photo = Some((photo, pixels));
    }

    /// A bird is known better now. The scenes that are there keep it as it is.
    pub fn outdate(&mut self, bird: u32) {
        self.birds.remove(&bird);
    }

    /// The planned scene with this number, if it is still there.
    pub(super) fn set(&self, number: u64) -> Option<&Set> {
        self.scenes.iter().find(|set| set.number == number)
    }
}

fn seconds(frame: u32) -> f32 {
    frame as f32 / FRAMES
}

fn told(answer: Answer, bytes: Option<Vec<u8>>) -> Told {
    (super::Answer::Scene(answer), bytes)
}

impl Studio {
    /// The next frames, which are more urgent than everything else.
    pub(super) fn frames(&mut self) -> Option<Vec<Told>> {
        let Batch {
            number,
            round,
            now,
            from,
            count,
            is_explained,
        } = self.scene.frames.pop_front()?;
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
        // A person can correct the joints of a collage, so its frames always have them.
        let tags = set.tags.as_ref();
        let tags = tags.filter(|_| is_explained || set.collage.is_some());
        let loops = (SECONDS * FRAMES) as u32;
        set.game.take_if(|game| game.shown(seconds(now)));
        all.extend((from..from + count).map(|frame| {
            let (scene, time) = match &mut set.game {
                Some(game) => (game.at(seconds(frame)), seconds(frame)),
                None => (scene.as_ref(), seconds(frame % loops)),
            };
            let layers = frame::write(&scene.frame(time, skins, set.air.as_ref(), tags));
            let answer = Answer::Frame {
                number,
                frame,
                round,
            };
            told(answer, Some(layers))
        }));
        Some(all)
    }

    /// Does one piece of the other work, if there is any.
    pub(super) fn set_scene(&mut self) -> Option<Vec<Told>> {
        if let Some(order) = self.scene.plan.take() {
            // One bird at a time, so that frames don't have to wait.
            if let Some((number, ready)) = self.get_ready(&order) {
                self.scene.birds.insert(number, ready);
                self.scene.plan = Some(order);
                return Some(Vec::new());
            }
            let told = match order {
                Order::Bend { .. } => self.bend(order),
                _ => self.plan(order).map(|planned| told(planned, None)),
            };
            return Some(told.into_iter().collect());
        }
        let of_stage = self.picture_of_stage();
        let of_stage = of_stage.or_else(|| self.picture_of_plant());
        of_stage.or_else(|| self.picture_of_bird())
    }

    /// The next bird of a scene or a collage that can't move yet.
    fn get_ready(&self, order: &Order) -> Option<(u32, Ready)> {
        let find = |number: u32, fixes: &BTreeMap<u32, Fix>, area: Option<Rect>| {
            let (member, known) = (self.birds.get(&number)?, self.scene.birds.get(&number));
            let fix = fixes.get(&number).cloned().unwrap_or_default();
            let is_ready = known.is_some_and(|known| {
                (known.version, &known.fix, known.area) == (member.version, &fix, area)
            });
            (!is_ready).then_some((member, fix))
        };
        match order {
            Order::Plan { wish, .. } => wish.birds.iter().find_map(|one| {
                let (member, fix) = find(one.bird, &wish.fixes, None)?;
                Some((one.bird, Ready::new(member, fix)))
            }),
            Order::Bend { sheet, .. } => {
                let found = self.found(sheet)?;
                found.arrangement.places.iter().find_map(|place| {
                    let number = found.numbers[place.bird];
                    let (_, area) = *self.made.get(&number)?;
                    let (member, fix) = find(number, &sheet.fixes, Some(area))?;
                    let bird = found.birds[place.bird].clone();
                    Some((number, Ready::on_paper(member, bird, fix, area)))
                })
            }
            Order::Frames(_) | Order::Input { .. } => None,
        }
    }

    /// The birds of a collage and their places. `None` if another one has been ordered since.
    fn found(&self, sheet: &Sheet) -> Option<&Arc<Found>> {
        let show = self.show.as_ref()?;
        show.found.as_ref().filter(|_| show.number == sheet.picture)
    }

    /// Plans how the birds of a collage move.
    fn bend(&mut self, order: Order) -> Option<Told> {
        let Order::Bend {
            number,
            sheet,
            shown,
        } = order
        else {
            return None;
        };
        let (found, show) = (self.found(&sheet)?.clone(), self.show.as_ref()?);
        let collage = Collage {
            plan: show.plan.clone(),
            sheet: *sheet,
            found,
        };
        let homes = collage.homes(1.0);
        let ready = homes.iter().map(|home| self.scene.birds.get(&home.key));
        let ready = ready.collect::<Option<Vec<_>>>()?;
        let birds = Vec::from_iter(ready.iter().map(|ready| ready.bird.clone()));
        let skins = Arc::<[Skin]>::from_iter(ready.iter().map(|ready| ready.skin.clone()));
        let size = collage.found.arrangement.size;
        let scene = Scene::on_paper(&birds, &skins, &homes, collage.paper(size));
        let jointed = homes.iter().zip(&birds).zip(&*skins);
        let jointed = jointed.map(|((home, bird), Skin { rig, .. })| Jointed {
            place: home.place,
            bones: rig.bones(),
            joints: (rig.joints().into_iter())
                .map(|(joint, at)| End {
                    joint,
                    at,
                    from: rig.source(joint),
                })
                .collect(),
            is_flying: rig.is_flying,
            seems_to_fly: Rig::seems_to_fly(bird),
            flaps: rig.flaps,
        });
        let meshes = skins.iter().enumerate().map(|(k, skin)| Layer {
            points: skin.rest.clone(),
            triangles: skin.triangles.clone(),
            ..Layer::new(Look::Bird(k))
        });
        let meshes = frame::write(&Vec::from_iter(meshes));
        let numbers = Vec::from_iter(homes.iter().map(|home| home.key));
        let work = &self.scene;
        let planned = Planned {
            number,
            keeps_places: (work.scenes.iter())
                .any(|set| set.number == shown && set.collage.is_some()),
            best: None,
            size,
            part: scene.part,
            scenery: None,
            has_front: false,
            plants: Vec::new(),
            suits_plants: false,
            suiting: Vec::new(),
            has_wind: false,
            has_light: false,
            birds: numbers.iter().map(|number| (*number, None)).collect(),
            actors: actors(&scene, |k| numbers[k]),
            left_out: Vec::new(),
            reasons: Vec::new(),
            jointed: jointed.collect(),
        };
        let set = Set {
            number,
            game: None,
            tags: Some(Tags::of_font(&scene, &skins, 1.0)),
            scene: scene.into(),
            photo: None,
            numbers,
            birds,
            skins,
            font: 1.0,
            view: [1; 2],
            air: None,
            has_stage: true,
            planted: 0,
            collage: Some(collage),
        };
        self.keep(set, shown);
        Some(told(Answer::Planned(planned.into()), Some(meshes)))
    }

    /// Keeps a set, and forgets those that nobody needs any more.
    fn keep(&mut self, set: Set, shown: u64) {
        let film = self.film.as_ref();
        let is_filmed = |number: u64| film.is_some_and(|film| film.needs(number));
        let Work { scenes, birds, .. } = &mut self.scene;
        scenes.retain(|set| set.number == shown || is_filmed(set.number));
        scenes.push(set);
        birds.retain(|bird, _| scenes.iter().any(|set| set.numbers.contains(bird)));
    }

    /// Plans a scene.
    fn plan(&mut self, order: Order) -> Option<Answer> {
        let Order::Plan {
            number,
            wish,
            base,
            view,
            font,
            shown,
            has,
        } = order
        else {
            return None;
        };
        let (mut numbers, mut keys, mut coming) = (Vec::new(), Vec::new(), Vec::new());
        let (mut birds, mut skins) = (Vec::new(), Vec::new());
        for one in wish.birds {
            let Some(ready) = self.scene.birds.get(&one.bird) else {
                continue;
            };
            let mut bird = ready.bird.clone();
            bird.about.names = one.names;
            coming.extend((!one.is_cut).then_some(numbers.len()));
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
        let hands = numbers.iter().enumerate();
        let hands = hands.filter_map(|(k, number)| Some((k, wish.hands.get(number)?)));
        let places = hands.clone().map(|(k, hand)| {
            let held = hand.held.filter(|held| held.bird == numbers[k]);
            let stance = hand.stance.map(|stance| stance.is_mirrored);
            let place = Where {
                at: hand.at.map(|at| At::Point([at.x, at.y])),
                held: held.map(|held| held.at),
                faces: (stance.or(held.map(|held| held.is_mirrored))).map(|is_mirrored| {
                    let view = View::of(&birds[k], &skins[k].rig).0;
                    let goes_left = matches!(view, View::Side { goes_right: false });
                    match is_mirrored == goes_left {
                        true => Side::Right,
                        false => Side::Left,
                    }
                }),
                scale: (hand.grown != 1.0).then_some(hand.grown),
                ..Where::default()
            };
            (k, place)
        });
        let ways = hands.clone().filter_map(|(k, hand)| {
            let way = Some(hand.way?);
            let all = beaker_animation::Wish::default();
            Some((k, beaker_animation::Wish { way, ..all }))
        });
        let choice = Choice {
            stage,
            size: wish.size,
            seconds: SECONDS,
            seed: wish.seed,
            lively: wish.lively,
            wind: wish.wind,
            wishes: ways.collect(),
            places: places
                .filter(|(_, place)| *place != Where::default())
                .collect(),
            journeys: BTreeMap::new(),
            deeds: BTreeMap::new(),
            part: None,
            plot: wish.plot,
            light: wish.light,
            most: wish.most,
            sizes: wish.sizes,
            expected: wish.expected,
            coming,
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
                .filter(|set| set.number == shown && set.collage.is_none())
                .any(|set| scene.has_places_of(&set.scene)),
            best: (wish.is_still && wish.expected == 0).then(|| scene.best(&birds, &skins)),
            size: scene.size,
            part: scene.part,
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
            actors: actors(&scene, number_of),
            left_out: (scene.left_out.iter())
                .map(|(bird, why)| (number_of(*bird), why.clone()))
                .collect(),
            reasons: scene.reasons.clone(),
            jointed: Vec::new(),
        };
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
        let set = Set {
            number,
            game: None,
            air: map.and_then(|map| Air::new(&scene, &map)),
            has_stage: false,
            planted: 0,
            scene,
            photo,
            numbers,
            birds,
            skins: skins.into(),
            tags: None,
            font,
            view,
            collage: None,
        };
        self.keep(set, shown);
        Some(Answer::Planned(planned.into()))
    }

    /// The whole picture of a stage, if it is there.
    pub(super) fn whole_stage(&self, set: &Set) -> Option<RgbImage> {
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
        let whole = match set.scene.stage.scenery {
            // Wait for the file as usual. The test window only needs the thumbnail, but exports use the original.
            #[cfg(all(test, not(target_arch = "wasm32")))]
            Some(scenery) if self.is_small && set.photo.is_none() => {
                self.sceneries.get(&scenery)?;
                examples::picture(scenery.small())?.into_rgb8()
            }
            _ => self.whole_stage(set)?,
        };
        let number = set.number;
        let size = match &set.air {
            Some(_) => finer(&set.scene, whole.dimensions().into(), set.view),
            None => set.view,
        };
        let behind = paint::backdrop(&set.scene, whole, size);
        let front = paint::front(&set.scene, &behind);
        let mesh = set.air.as_ref().map(|air| Layer {
            points: air.uv.clone(),
            triangles: air.triangles.clone(),
            ..Layer::new(Look::Stage)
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
            points: uv,
            triangles: skin.triangles,
            ..Layer::new(Look::Bird(0))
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
}
