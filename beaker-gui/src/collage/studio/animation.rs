//! Birds that move in their places. For the screen, the studio finds the joints of a bird, makes the mesh that follows them, and
//! bends it ahead of time, so that the page only has to draw it. For a GIF, it draws everything, a frame at a time, so that other
//! orders are heard in between.

use std::collections::{BTreeMap, VecDeque};

use anyhow::Result;
use beaker::collage::bough::Planted;
use beaker::collage::{ground, Bird, Finish, Place, Point, Rect};
use beaker_animation::clip::Made;
use beaker_animation::draw::Puppet;
use beaker_animation::scene::frame;
use beaker_animation::scene::paint::{Layer, Look};
use beaker_animation::sway::{Held, Moved};
use beaker_animation::{Act, Bone, Boughs, Clip, End, Fix, Part, Reason, Rig, Skin, Source, Wish};
use image::{Rgba, RgbaImage};
use serde::{Deserialize, Serialize};

use super::scene::FRAMES;
use super::{finish, Grove, Plan, Studio, Told};
use crate::collage::animation::{acts, wind, How, Motion, Move, OF_GIF, SECONDS};

/// The longer side of a GIF in pixels. More would make the file too large to send.
const LONGEST: f32 = 800.0;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Order {
    /// The mesh over a picture of a bird that shows this area: left, top, width and height in units of the bird. It
    /// replaces another order for the same bird.
    Skin {
        bird: u32,
        area: [f32; 4],
        fix: Fix,
    },
    /// So many frames from this one on. After the last one of the loop, they begin again. Orders of earlier rounds are not
    /// wanted any more. The birds come with their places, from back to front. Those without a mesh are left out.
    Frames {
        round: u32,
        birds: Vec<(u32, Place)>,
        grove: Grove,
        how: How,
        from: u32,
        count: u32,
    },
    /// It replaces the last one.
    Gif {
        number: u64,
        plan: Box<Plan>,
        fixes: Vec<(u32, Fix)>,
        how: How,
    },
    NoGif,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Answer {
    /// The mesh comes beside it, as a layer whose points are in units of the bird.
    Skin(Box<Actor>),
    /// Why the bird with this version of its mesh moves as it does in the next frames.
    Reasons(u32, Vec<Reason>),
    /// The points of the meshes in units of the birds, and those of the bones: both ends of each of `Actor::bones`, and then
    /// `Actor::joints`. For a plant, how far each point of its mesh has moved on the stage.
    Frame { round: u32, frame: u32 },
    /// How much of a GIF is done.
    Share { number: u64, share: f32 },
    /// The finished GIF comes beside it, or there is a problem.
    Gif {
        number: u64,
        result: Result<(), String>,
    },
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
    gif: Option<Gif>,
    birds: BTreeMap<u32, Ready>,
    /// The version of the last mesh.
    version: u32,
    /// What the motions in the last frames depend on, with the version of the mesh of each bird.
    acting: Option<(How, Grove, Vec<(u32, Place)>)>,
    /// The last plants in the wind, and how strong that was.
    boughs: Option<(Grove, f32, Boughs)>,
}

struct Ready {
    version: u32,
    skin: Skin,
    ends: Vec<End>,
    /// What it did in the last frames.
    act: Option<Act>,
    /// Its place, and the plant on which it sits there, with the point at which it holds on.
    holds_on: Option<(Place, usize, Held)>,
}

struct Frames {
    round: u32,
    birds: Vec<(u32, Place)>,
    grove: Grove,
    how: How,
    from: u32,
    count: u32,
}

struct Gif {
    number: u64,
    plan: Plan,
    fixes: Vec<(u32, Fix)>,
    how: How,
    clip: Option<Clip>,
    /// The birds that are not in `clip` yet, from back to front.
    birds: VecDeque<(u32, Bird, Place)>,
    /// Those that are ready, with their numbers unless they are decorations.
    puppets: Vec<(Puppet, Option<u32>)>,
    /// The size of a typical bird, for the borders.
    typical: f32,
    finish: Finish,
    /// How many birds there are.
    count: usize,
}

impl Work {
    pub fn take(&mut self, order: Order) {
        match order {
            Order::Skin { bird, area, fix } => {
                self.skins.retain(|(other, ..)| *other != bird);
                self.skins.push_back((bird, area, fix));
            }
            Order::Frames {
                round,
                birds,
                grove,
                how,
                from,
                count,
            } => {
                self.frames.retain(|other| other.round == round);
                self.frames.push_back(Frames {
                    round,
                    birds,
                    grove,
                    how,
                    from,
                    count,
                });
            }
            Order::Gif {
                number,
                plan,
                fixes,
                how,
            } => {
                self.gif = Some(Gif {
                    number,
                    plan: *plan,
                    fixes,
                    how,
                    clip: None,
                    birds: VecDeque::new(),
                    puppets: Vec::new(),
                    typical: 1.0,
                    finish: Finish::default(),
                    count: 0,
                });
            }
            Order::NoGif => self.gif = None,
        }
    }
}

impl Work {
    /// The plants in a wind of this strength.
    pub fn in_wind(&mut self, grove: &Grove, strength: f32) -> &Boughs {
        let known = self.boughs.take();
        let known = known.filter(|(other, of, _)| (other, *of) == (grove, strength));
        let known = known.unwrap_or_else(|| (grove.clone(), strength, grove.in_wind(strength)));
        &self.boughs.insert(known).2
    }

    /// Chooses what these birds do, if that is not known yet. Returns why they do that. All of them have a mesh. `feet` are the
    /// points with which they hold on.
    fn act(
        &mut self,
        birds: &[(u32, Place)],
        feet: &[Point],
        grove: &Grove,
        how: How,
    ) -> Vec<Answer> {
        let version = |(bird, place): &(u32, Place)| (self.birds[bird].version, *place);
        let acting = Some((how, grove.clone(), birds.iter().map(version).collect()));
        if self.acting == acting {
            return Vec::new();
        }
        self.acting = acting;
        let boughs = self.in_wind(grove, wind(how));
        let holds = birds.iter().zip(feet).map(|((_, place), foot)| {
            let (plant, held) = boughs.hold(*foot, place)?;
            Some((*place, plant, held))
        });
        let holds = Vec::from_iter(holds);
        let parts = birds.iter().map(|(bird, place)| Part {
            key: u64::from(*bird),
            skin: &self.birds[bird].skin,
            place: *place,
            wish: Wish::default(),
        });
        let acts = acts(&Vec::from_iter(parts), how);
        let birds = birds.iter().zip(acts).zip(holds);
        let birds = birds.filter_map(|(((bird, _), act), holds_on)| {
            let ready = self.birds.get_mut(bird)?;
            (ready.act, ready.holds_on) = (Some(act), holds_on);
            Some(ready.reasons())
        });
        birds.collect()
    }
}

/// How much of a GIF is done. To make a bird ready counts as much as to draw a frame.
fn share(birds: usize, count: usize, frames: f32) -> f32 {
    let all = SECONDS * OF_GIF;
    (birds as f32 + frames * all) / (count as f32 + all)
}

fn told(answer: Answer, bytes: Option<Vec<u8>>) -> Told {
    (super::Answer::Animation(answer), bytes)
}

impl Ready {
    /// Why it moves as it does.
    fn reasons(&self) -> Answer {
        let act = self.act.iter().flat_map(|act| act.reasons.iter().cloned());
        let mut reasons = Vec::from_iter(self.skin.reasons().into_iter().chain(act));
        reasons.sort_by_key(|reason| reason.from == Source::Chance);
        Answer::Reasons(self.version, reasons)
    }

    /// The mesh and the bones at a moment of the loop, in which the plants are bent like this.
    fn at(&self, time: f32, plants: &[Vec<Moved>]) -> Option<[Layer; 2]> {
        let act = self.act.as_ref()?;
        let mut bent = self.skin.bent(&act.pose(time));
        let end = |end: &End| self.skin.joint_in(&bent, end.joint).unwrap_or(end.at);
        let mut ends = Vec::from_iter(self.ends.iter().map(end));
        if let Some((place, plant, held)) = &self.holds_on {
            if let Some(plant) = plants.get(*plant) {
                let by = place.frame().to_bird(place.at + held.off(plant));
                let all = bent.iter_mut().chain(&mut ends);
                all.for_each(|at| *at += by);
            }
        }
        let which = self.version as usize;
        let looks = [(Look::Bird(which), bent), (Look::Bones(which), ends)];
        Some(looks.map(|(look, points)| layer(look, points, Vec::new())))
    }
}

fn layer(look: Look, points: Vec<Point>, triangles: Vec<[u32; 3]>) -> Layer {
    Layer {
        look,
        points,
        opacity: Vec::new(),
        triangles,
    }
}

impl Studio {
    /// The next frames, which are more urgent than everything else.
    pub(super) fn bend(&mut self) -> Option<Vec<Told>> {
        let Frames {
            round,
            birds,
            grove,
            how,
            from,
            count,
        } = self.animation.frames.pop_front()?;
        let known = birds.iter();
        let known = known.filter(|(bird, _)| self.animation.birds.contains_key(bird));
        let birds = Vec::from_iter(known.copied());
        let feet = birds.iter().map(|(bird, _)| {
            let member = self.birds.get(bird);
            member.map_or(Point::default(), |member| member.sitting().1)
        });
        let feet = Vec::from_iter(feet);
        let all = self.animation.act(&birds, &feet, &grove, how);
        let mut all = Vec::from_iter(all.into_iter().map(|why| told(why, None)));
        let known = birds.iter().map(|(bird, _)| &self.animation.birds[bird]);
        let known = Vec::from_iter(known);
        let boughs = self.animation.boughs.as_ref().map(|(_, _, boughs)| boughs);
        let loops = (SECONDS * FRAMES) as u32;
        all.extend((from..from + count).map(|frame| {
            let time = (frame % loops) as f32 / FRAMES;
            let plants = boughs.map_or(Vec::new(), |boughs| boughs.at(time, &[]));
            let layers = known.iter().filter_map(|ready| ready.at(time, &plants));
            let mut layers = Vec::from_iter(layers.flatten());
            let swaying = boughs.iter().flat_map(|boughs| &boughs.plants).zip(&plants);
            layers.extend(swaying.enumerate().map(|(k, (swaying, moved))| {
                let (rest, now) = (swaying.rest(), swaying.points(moved));
                let off = now.iter().zip(rest).map(|(now, rest)| *now - rest);
                layer(Look::Plant(k), off.collect(), Vec::new())
            }));
            let layers = frame::write(&layers);
            told(Answer::Frame { round, frame }, Some(layers))
        }));
        Some(all)
    }

    /// Does one piece of the other work, if there is any.
    pub(super) fn animate(&mut self, is_wanted: &(dyn Fn() -> bool + Sync)) -> Option<Vec<Told>> {
        if let Some((bird, [left, top, width, height], fix)) = self.animation.skins.pop_front() {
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
            let look = Look::Bird(version as usize);
            let mesh = layer(look, skin.rest.clone(), skin.triangles.clone());
            let mesh = frame::write(&[mesh]);
            let ready = Ready {
                version,
                skin,
                ends: actor.ends().collect(),
                act: None,
                holds_on: None,
            };
            self.animation.birds.insert(bird, ready);
            return Some(vec![told(Answer::Skin(actor.into()), Some(mesh))]);
        }
        let mut gif = self.animation.gif.take()?;
        let number = gif.number;
        Some(vec![match self.film(&mut gif, is_wanted) {
            Ok(Made::Share(share)) => {
                self.animation.gif = Some(gif);
                told(Answer::Share { number, share }, None)
            }
            Ok(Made::All(bytes)) => {
                let result = Ok(());
                told(Answer::Gif { number, result }, Some(bytes))
            }
            Err(error) => {
                let result = Err(format!("{error:#}"));
                told(Answer::Gif { number, result }, None)
            }
        }])
    }

    /// The next step of a GIF.
    fn film(&mut self, gif: &mut Gif, is_wanted: &(dyn Fn() -> bool + Sync)) -> Result<Made> {
        let Some(clip) = &mut gif.clip else {
            // As on the screen, although better cutouts may have come since.
            let stays = self.pictures.back().map(|(number, _)| (*number, false));
            let found = self.arranged(&gif.plan, 0, stays, is_wanted)?;
            let [width, height] = found.arrangement.size;
            let times = (LONGEST / width.max(height) as f32).min(1.0);
            let scene = found.arrangement.clone().scaled(times);
            let shown = found.shown();
            let finish = finish(&gif.plan, &shown);
            let [width, height] = scene.size;
            let mut below = match self.canvas(gif.plan.paper, scene.size, false)? {
                Some(picture) => picture,
                // A GIF has no half-transparent pixels, so it needs a background.
                None => {
                    let [r, g, b] = finish.ground.unwrap_or_else(|| ground::pale(&shown));
                    RgbaImage::from_pixel(width, height, Rgba([r, g, b, 255]))
                }
            };
            scene.setting.draw_below(&mut below, &finish);
            let mut above = RgbaImage::new(width, height);
            scene.setting.draw_above(&mut above, &finish);
            let places = scene.places.iter();
            let of_birds = places.filter(|place| !found.birds[place.bird].is_decoration);
            let mut sizes = Vec::from_iter(of_birds.map(|place| place.size));
            sizes.sort_by(f32::total_cmp);
            gif.typical = sizes.get(sizes.len() / 2).copied().unwrap_or(1.0);
            let bird = |place: &Place| {
                let bird = found.birds[place.bird].clone();
                (found.numbers[place.bird], bird, *place)
            };
            gif.birds = scene.places.iter().map(bird).collect();
            (gif.count, gif.finish) = (gif.birds.len(), finish);
            let mut clip = Clip::new(below, Some(above), SECONDS, OF_GIF);
            let mut grove = Grove::new(&scene, 1.0);
            let cutout = |plant: &Planted| Some((*plant, self.cutout_of(plant.decoration)?));
            let plants = grove.plants.iter().filter_map(cutout);
            let (plants, cutouts): (Vec<_>, Vec<_>) = plants.unzip();
            if !plants.is_empty() {
                grove.plants = plants;
                let boughs = grove.in_wind(wind(gif.how));
                clip = clip.with_boughs(boughs, &grove.plants, &cutouts);
            }
            gif.clip = Some(clip);
            return Ok(Made::Share(0.0));
        };
        if let Some((number, bird, place)) = gif.birds.pop_front() {
            let fix = gif.fixes.iter().find(|(known, _)| *known == number);
            let fix = fix.map_or_else(Fix::default, |(_, fix)| fix.clone());
            let rig = Rig::corrected(&bird, &fix);
            let puppet = Puppet::new(&bird, rig, place, gif.typical, &gif.finish);
            let number = (!bird.is_decoration).then_some(number);
            gif.puppets.push((puppet, number));
            if gif.birds.is_empty() {
                let parts = gif.puppets.iter().filter_map(|(puppet, bird)| {
                    Some(Part {
                        key: u64::from((*bird)?),
                        skin: &puppet.skin,
                        place: puppet.place,
                        wish: Wish::default(),
                    })
                });
                let mut acts = acts(&Vec::from_iter(parts), gif.how).into_iter();
                // Plants and the moon stand still.
                let still = Motion {
                    off: Move::ALL.into(),
                    ..Motion::default()
                };
                let (still, _) = still.how();
                for (puppet, bird) in std::mem::take(&mut gif.puppets) {
                    let act = match bird {
                        None => Some(Act::new(&puppet.skin.rig, still, SECONDS, 0)),
                        Some(_) => acts.next(),
                    };
                    clip.add(puppet, act.expect("each bird has one"));
                }
            }
            let done = gif.count - gif.birds.len();
            return Ok(Made::Share(share(done, gif.count, 0.0)));
        }
        Ok(match clip.step()? {
            Made::Share(frames) => Made::Share(share(gif.count, gif.count, frames)),
            all => all,
        })
    }
}

#[cfg(test)]
mod tests {
    use beaker::collage::{made_up, Scenery};

    use super::*;
    use crate::collage::{Choice, Kind, Paper};

    /// A GIF of four birds on this paper.
    fn gif(studio: &mut Studio, paper: Paper) -> Vec<u8> {
        for (number, bird) in made_up::birds(4).into_iter().enumerate() {
            studio.add(number as u32, bird);
        }
        let mut choice = Choice::default();
        choice.recipe.paper = paper;
        let seats = Vec::from_iter((0..4).map(|bird| (bird, bird)));
        let plan = choice.plan(Kind::Page, &seats, [300, 200]);
        studio.take(super::super::Order::Animation(Order::Gif {
            number: 1,
            plan: plan.into(),
            fixes: Vec::new(),
            how: Motion::default().how(),
        }));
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
