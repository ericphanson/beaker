//! Birds that move in their places on the screen. The studio finds the joints of a bird, makes the mesh that follows them, and bends
//! it ahead of time, so that the page only has to draw it.

use std::collections::{BTreeMap, VecDeque};

use beaker::collage::{Bird, Place, Rect};
use beaker_animation::scene::paint::{Layer, Look};
use beaker_animation::scene::{frame, Home, Paper};
use beaker_animation::{Bone, End, Fix, Reason, Rig, Scene, Skin, Wish};
use serde::{Deserialize, Serialize};

use super::scene::FRAMES;
use super::{Studio, Told};
use crate::collage::animation::{How, SECONDS};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Order {
    /// The mesh over a picture of a bird that shows this area: left, top, width and height in units of the bird. It
    /// replaces another order for the same bird.
    Skin {
        bird: u32,
        area: [f32; 4],
        fix: Fix,
    },
    Frames(Frames),
}

/// So many frames from this one on. After the last one of the loop, they begin again.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Frames {
    /// Orders of earlier rounds are not wanted any more.
    pub round: u32,
    /// The birds and their places on a canvas of this size, from back to front. Those without a mesh are left out.
    pub size: [u32; 2],
    pub birds: Vec<(u32, Place)>,
    pub how: How,
    pub from: u32,
    pub count: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Answer {
    /// The mesh comes beside it, as a layer whose points are in units of the bird.
    Skin(Box<Actor>),
    /// Why the bird with this version of its mesh moves as it does in the next frames.
    Reasons(u32, Vec<Reason>),
    /// The points of the meshes in units of the birds, and those of the bones: both ends of each of `Actor::bones`, and then
    /// `Actor::joints`.
    Frame { round: u32, frame: u32 },
}

/// What the page has to know about a bird that can move.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Actor {
    pub bird: u32,
    /// Each mesh has another one. The layers of a frame refer to it.
    pub version: u32,
    /// The corrections that the mesh has.
    pub fix: Fix,
    /// As they are in the photo.
    pub bones: Vec<Bone>,
    /// Those that a person can move.
    pub joints: Vec<End>,
    pub is_flying: bool,
    /// The same without the corrections.
    pub seems_to_fly: bool,
    pub flaps: bool,
}

impl Actor {
    fn new(version: u32, number: u32, bird: &Bird, fix: Fix, rig: &Rig) -> Self {
        let joints = rig.joints().into_iter().map(|(joint, at)| End {
            joint,
            at,
            from: rig.source(joint),
        });
        Self {
            bird: number,
            version,
            fix,
            bones: rig.bones(),
            joints: joints.collect(),
            is_flying: rig.is_flying,
            seems_to_fly: Rig::seems_to_fly(bird),
            flaps: rig.flaps,
        }
    }

    /// The points of `Look::Bones`, as they are in the photo.
    pub fn ends(&self) -> impl Iterator<Item = End> + '_ {
        let ends = self.bones.iter().flat_map(|bone| bone.ends);
        ends.chain(self.joints.iter().copied())
    }
}

/// What is left to do, and the birds that can move.
#[derive(Default)]
pub struct Work {
    skins: VecDeque<(u32, [f32; 4], Fix)>,
    frames: VecDeque<Frames>,
    birds: BTreeMap<u32, Ready>,
    /// The version of the last mesh.
    version: u32,
    acting: Option<Acting>,
}

struct Ready {
    version: u32,
    bird: Bird,
    skin: Skin,
    ends: Vec<End>,
}

/// The collage in the last frames.
struct Acting {
    /// What it depends on, with the version of the mesh of each bird.
    of: (How, [u32; 2], Vec<(u32, Place)>),
    scene: Scene,
    skins: Vec<Skin>,
    ends: Vec<Vec<End>>,
}

impl Work {
    pub fn take(&mut self, order: Order) {
        match order {
            Order::Skin { bird, area, fix } => {
                self.skins.retain(|(other, ..)| *other != bird);
                self.skins.push_back((bird, area, fix));
            }
            Order::Frames(frames) => {
                self.frames.retain(|other| other.round == frames.round);
                self.frames.push_back(frames);
            }
        }
    }

    /// The collage with these birds, and why they move as they do if that is not known yet.
    fn act(&mut self, frames: &Frames) -> (&Acting, Vec<Answer>) {
        let birds = frames.birds.iter();
        let birds = birds.filter_map(|(bird, place)| Some((self.birds.get(bird)?, *bird, *place)));
        let birds = Vec::from_iter(birds);
        let versions = birds
            .iter()
            .map(|(ready, _, place)| (ready.version, *place));
        let of = (frames.how, frames.size, Vec::from_iter(versions));
        let mut reasons = Vec::new();
        let acting = match self.acting.take().filter(|acting| acting.of == of) {
            Some(acting) => acting,
            None => {
                let cutouts = Vec::from_iter(birds.iter().map(|(ready, ..)| ready.bird.clone()));
                let skins = Vec::from_iter(birds.iter().map(|(ready, ..)| ready.skin.clone()));
                let homes = homes(birds.iter().map(|(_, bird, place)| (*bird, *place)));
                let paper = paper(frames.size, frames.how);
                let scene = Scene::on_paper(&cutouts, &skins, &homes, paper);
                let actors = scene.actors.iter().zip(&birds);
                let why = actors.map(|(actor, (ready, ..))| {
                    Answer::Reasons(ready.version, actor.reasons.clone())
                });
                reasons.extend(why);
                Acting {
                    of,
                    scene,
                    skins,
                    ends: birds.iter().map(|(ready, ..)| ready.ends.clone()).collect(),
                }
            }
        };
        (self.acting.insert(acting), reasons)
    }
}

/// A collage whose birds move like this. They do the same on the screen and in a file.
pub(super) fn paper(size: [u32; 2], (moves, lively): How) -> Paper {
    Paper {
        moves,
        lively,
        ..Paper::new(size, SECONDS, 0)
    }
}

/// The places of these birds, from back to front.
pub(super) fn homes(birds: impl Iterator<Item = (u32, Place)>) -> Vec<Home> {
    let homes = birds.map(|(key, place)| Home {
        key,
        place,
        wish: Wish::default(),
    });
    homes.collect()
}

fn told(answer: Answer, bytes: Option<Vec<u8>>) -> Told {
    (super::Answer::Animation(answer), bytes)
}

impl Acting {
    /// The meshes and the bones at a moment of the loop.
    fn at(&self, time: f32) -> Vec<Layer> {
        let shown = self.scene.at(time, &self.skins).into_iter();
        let layers = shown.flat_map(|shown| {
            let (skin, (version, _)) = (&self.skins[shown.bird], self.of.2[shown.bird]);
            let bent = skin.bent(&shown.pose);
            let end = |end: &End| skin.joint_in(&bent, end.joint).unwrap_or(end.at);
            let ends = self.ends[shown.bird].iter().map(end).collect();
            let looks = [
                (Look::Bird(version as usize), bent),
                (Look::Bones(version as usize), ends),
            ];
            looks.map(|(look, points)| Layer {
                points,
                ..Layer::new(look)
            })
        });
        layers.collect()
    }
}

impl Studio {
    /// The next frames, which are more urgent than everything else.
    pub(super) fn bend(&mut self) -> Option<Vec<Told>> {
        let frames = self.animation.frames.pop_front()?;
        let (acting, reasons) = self.animation.act(&frames);
        let mut all = Vec::from_iter(reasons.into_iter().map(|why| told(why, None)));
        let loops = (SECONDS * FRAMES) as u32;
        all.extend((frames.from..frames.from + frames.count).map(|frame| {
            let layers = acting.at((frame % loops) as f32 / FRAMES);
            let round = frames.round;
            told(Answer::Frame { round, frame }, Some(frame::write(&layers)))
        }));
        Some(all)
    }

    /// Makes the mesh of the next bird that waits for one.
    pub(super) fn mesh(&mut self) -> Option<Vec<Told>> {
        let (bird, [left, top, width, height], fix) = self.animation.skins.pop_front()?;
        // A bird that has left in the meantime is no problem.
        let Some(member) = self.birds.get(&bird) else {
            return Some(Vec::new());
        };
        let area = Rect {
            left,
            top,
            right: left + width,
            bottom: top + height,
        };
        let rig = Rig::corrected(&member.bird, &fix);
        self.animation.version += 1;
        let version = self.animation.version;
        let actor = Actor::new(version, bird, &member.bird, fix, &rig);
        let skin = Skin::new(&member.bird, rig, &area);
        let mesh = frame::write(&[Layer {
            points: skin.rest.clone(),
            triangles: skin.triangles.clone(),
            ..Layer::new(Look::Bird(version as usize))
        }]);
        let ready = Ready {
            version,
            bird: member.bird.clone(),
            skin,
            ends: actor.ends().collect(),
        };
        self.animation.birds.insert(bird, ready);
        Some(vec![told(Answer::Skin(actor.into()), Some(mesh))])
    }
}
