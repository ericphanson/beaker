//! Makes the pictures of collages, away from the thread that draws. `Studio` takes `Order`s and does one piece of work at
//! a time, the most urgent first. `native` runs it on a thread, and in a browser `web` runs it in a web worker.
//!
//! A picture of birds that move comes in parts: where the birds are, a texture for each of them, and what lies below and
//! above them. Patterns and prints come as a whole.

#[cfg(not(target_arch = "wasm32"))]
mod native;
#[cfg(target_arch = "wasm32")]
pub mod web;

#[cfg(not(target_arch = "wasm32"))]
pub use native::Desk;
#[cfg(target_arch = "wasm32")]
pub use web::Desk;

use std::collections::{BTreeMap, VecDeque};
use std::io::Cursor;
use std::rc::Rc;

use anyhow::{ensure, Context, Result};
use beaker::collage::draw::Sticker;
use beaker::collage::pattern::{Ground, Pattern};
use beaker::collage::print::{self, Scene};
use beaker::collage::{
    arrange_with, ground, Arrangement, Bird, Design, Finish, Flaw, Look, Place, Point, Rect, Style,
};
use image::codecs::jpeg::JpegEncoder;
use image::{DynamicImage, ImageFormat, RgbaImage};
use serde::{Deserialize, Serialize};

use super::{Paper, Plan};

/// Pixels of a preview from side to side.
pub const PREVIEW: u32 = 256;
/// A texture of a bird is made again if its place is larger or smaller by this factor.
const STALE: f32 = 1.2;
const QUALITY: u8 = 93;
/// How many arrangements are remembered.
const LATELY: usize = 8;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Order {
    /// The large picture, for a canvas of `view` pixels. It replaces the last one.
    Show {
        number: u64,
        plan: Box<Plan>,
        view: [u32; 2],
        /// While a knob is turned, half of the pixels are enough.
        is_rough: bool,
        /// The birds stay where they are if only their cutouts have become better, or if one has come for another.
        stays: bool,
    },
    /// Small square pictures, the most urgent first. They replace those that are not made yet.
    Previews(Vec<(u32, Plan)>),
    Save(Box<Plan>, Kind),
}

/// The kind of file.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Kind {
    #[default]
    Jpeg,
    Png,
    Svg,
}

impl Kind {
    pub fn extension(self) -> &'static str {
        match self {
            Self::Jpeg => "jpg",
            Self::Png => "png",
            Self::Svg => "svg",
        }
    }

    pub fn mime(self) -> &'static str {
        match self {
            Self::Jpeg => "image/jpeg",
            Self::Png => "image/png",
            Self::Svg => "image/svg+xml",
        }
    }
}

/// Where the birds are.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Arranged {
    pub number: u64,
    /// The size of the canvas in the pixels of the picture that would be saved.
    pub size: [u32; 2],
    /// `Place::bird` is the number of the bird.
    pub places: Vec<Place>,
    pub left_out: Vec<(u32, Flaw)>,
    /// The point around which they are arranged.
    pub center: Point,
    pub ground: Option<[u8; 3]>,
    /// More colors that suit the birds.
    pub colors: Vec<[u8; 3]>,
}

/// Pictures come beside it, in RGBA. The opacity is multiplied in, as egui expects it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Answer {
    Arranged(Box<Arranged>),
    /// What lies below the birds, or above them. Without a picture there is nothing.
    Layer {
        number: u64,
        is_above: bool,
        size: [u32; 2],
    },
    /// A bird with its border and its shadow, as it was photographed. `area` is where it is: left, top, width and height
    /// in units of the bird.
    Sticker {
        bird: u32,
        area: [f32; 4],
        size: [u32; 2],
    },
    /// A pattern or a print.
    Whole {
        number: u64,
        size: [u32; 2],
        /// The size of the picture that would be saved.
        full: [u32; 2],
    },
    /// `None` if there can be none, for example without an eye in the middle of a flower.
    Preview(u32, Option<[u32; 2]>),
    /// A finished file comes beside it.
    Saved([u32; 2]),
    Failed {
        /// The number of the picture, or `None` for a file.
        number: Option<u64>,
        problem: String,
    },
    /// The studio has to be opened again. This only happens in browsers.
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    Broken,
}

/// An answer, and its picture or file.
pub type Told = (Answer, Option<Vec<u8>>);

struct Member {
    bird: Bird,
    /// Goes up when another cutout takes its place.
    version: u32,
}

/// The picture that is shown.
struct Show {
    number: u64,
    plan: Plan,
    view: [u32; 2],
    is_rough: bool,
    stays: bool,
    /// What is left to do.
    steps: VecDeque<Step>,
    found: Option<Rc<Found>>,
}

/// The birds of a plan with their numbers, and where they are.
struct Found {
    numbers: Vec<u32>,
    birds: Vec<Bird>,
    arrangement: Arrangement,
}

#[derive(Clone, Copy)]
enum Step {
    Arrange,
    Below,
    Above,
    Whole,
}

/// How the texture of a bird was made.
#[derive(Clone, Copy, PartialEq)]
struct Made {
    version: u32,
    size: f32,
    edges: [f32; 2],
}

#[derive(Default)]
pub struct Studio {
    birds: BTreeMap<u32, Member>,
    show: Option<Show>,
    previews: VecDeque<(u32, Plan)>,
    saves: VecDeque<(Plan, Kind)>,
    /// The last arrangements, because moving a bird by hand does not change them, and "Undo" goes back to one of them.
    lately: VecDeque<Rc<Known>>,
    made: BTreeMap<u32, Made>,
}

/// An arrangement, and what it was made for.
struct Known {
    task: Task,
    arrangement: Arrangement,
    /// The one that this was made from, if only cutouts or a few birds are other ones.
    first: Option<Rc<Known>>,
}

/// What an arrangement depends on.
#[derive(Clone, PartialEq)]
struct Task {
    birds: Vec<u32>,
    /// Which cutout there is of each bird.
    versions: Vec<u32>,
    wanted: Vec<u32>,
    style: Style,
    size: [u32; 2],
}

impl Studio {
    /// A bird, or a better cutout of it.
    pub fn add(&mut self, number: u32, bird: Bird) {
        let version = self.birds.get(&number).map_or(0, |known| known.version + 1);
        self.birds.insert(number, Member { bird, version });
    }

    pub fn take(&mut self, order: Order) {
        match order {
            Order::Show {
                number,
                plan,
                view,
                is_rough,
                stays,
            } => {
                let steps = match plan.design {
                    Design::Pattern(_) => vec![Step::Whole],
                    Design::Layout(_) if plan.print.is_some() => vec![Step::Arrange, Step::Whole],
                    Design::Layout(_) => vec![Step::Arrange, Step::Below, Step::Above],
                };
                self.show = Some(Show {
                    number,
                    plan: *plan,
                    view,
                    is_rough,
                    stays,
                    steps: steps.into(),
                    found: None,
                });
            }
            Order::Previews(plans) => self.previews = plans.into(),
            Order::Save(plan, kind) => self.saves.push_back((*plan, kind)),
        }
    }

    /// Does the next piece of work. Returns `None` if nothing is left. `is_wanted` stops it at once.
    pub fn step(&mut self, is_wanted: &(dyn Fn() -> bool + Sync)) -> Option<Vec<Told>> {
        if let Some(mut show) = self.show.take() {
            let told = match show.steps.pop_front() {
                Some(step) => Some(self.show_step(&mut show, step, is_wanted)),
                None => self.sticker(&show).map(Ok),
            };
            let Some(told) = told else {
                self.show = Some(show);
                return self.rest(is_wanted);
            };
            let number = show.number;
            match told {
                Ok(told) => {
                    self.show = Some(show);
                    return Some(told);
                }
                Err(error) => {
                    let problem = format!("{error:#}");
                    let number = Some(number);
                    return Some(vec![(Answer::Failed { number, problem }, None)]);
                }
            }
        }
        self.rest(is_wanted)
    }

    fn rest(&mut self, is_wanted: &(dyn Fn() -> bool + Sync)) -> Option<Vec<Told>> {
        if let Some((plan, kind)) = self.saves.pop_front() {
            return Some(vec![match self.file(&plan, kind, is_wanted) {
                Ok((bytes, size)) => (Answer::Saved(size), Some(bytes)),
                Err(error) => {
                    let problem = format!("{error:#}");
                    let number = None;
                    (Answer::Failed { number, problem }, None)
                }
            }]);
        }
        let (id, plan) = self.previews.pop_front()?;
        let picture = self.picture(&plan, [PREVIEW; 2], false, is_wanted);
        Some(vec![match picture {
            Ok((picture, _)) => {
                let size = picture.dimensions().into();
                (
                    Answer::Preview(id, Some(size)),
                    Some(premultiplied(picture)),
                )
            }
            Err(_) => (Answer::Preview(id, None), None),
        }])
    }

    /// The birds of a plan that are here, and their numbers.
    fn birds_of(&self, plan: &Plan) -> (Vec<u32>, Vec<Bird>) {
        let known = plan.birds.iter();
        let known =
            known.filter_map(|number| Some((*number, self.birds.get(number)?.bird.clone())));
        known.unzip()
    }

    /// Where the birds are, with everything that a person did to them.
    fn arranged(
        &mut self,
        plan: &Plan,
        stays: bool,
        is_wanted: &(dyn Fn() -> bool + Sync),
    ) -> Result<Found> {
        let (numbers, birds) = self.birds_of(plan);
        ensure!(!birds.is_empty(), "there are no birds");
        let room = plan.room();
        let [width, height] = plan.size;
        let task = Task {
            birds: numbers.clone(),
            versions: numbers
                .iter()
                .map(|number| self.birds[number].version)
                .collect(),
            wanted: plan.wanted.clone(),
            style: plan.style.clone(),
            size: [width, height - (room as u32).min(height / 2)],
        };
        let position = |number: &u32| numbers.iter().position(|known| known == number);
        let known = match self.known(&task, &birds, stays) {
            Some(known) => known,
            None => {
                let wanted = Vec::from_iter(plan.wanted.iter().filter_map(position));
                let progress = |_: f32| is_wanted();
                Rc::new(Known {
                    arrangement: arrange_with(&birds, &wanted, task.size, &task.style, &progress)?,
                    task,
                    first: None,
                })
            }
        };
        let arrangement = known.arrangement.clone();
        self.lately.push_back(known);
        if self.lately.len() > LATELY {
            self.lately.pop_front();
        }
        let mut found = arrangement;
        if room > 0.0 {
            let times = found.size[0] as f32 / width as f32;
            found = found.titled(&plan.title, room * times);
        }
        let [width, height] = found.size.map(|side| side as f32);
        for (number, hand) in &plan.hands {
            let Some(bird) = position(number) else {
                continue;
            };
            let at = found.places.iter().position(|place| place.bird == bird);
            let Some(mut place) = at.map(|at| found.places.remove(at)) else {
                continue;
            };
            if let Some(at) = hand.at {
                place.at = Point::new(at.x * width, at.y * height);
            }
            place.size *= hand.grown;
            if hand.is_flipped {
                (place.is_mirrored, place.turn) = (!place.is_mirrored, -place.turn);
            }
            // Whoever moves a bird wants to see it.
            found.places.push(place);
        }
        if let Some(look) = plan.look {
            let at = Look::At(Point::new(look.x * width, look.y * height));
            found.look(&birds, at, &plan.style.aiming());
        }
        Ok(Found {
            numbers,
            birds,
            arrangement: found,
        })
    }

    /// An arrangement that was made before and still suits these birds.
    fn known(&mut self, task: &Task, birds: &[Bird], stays: bool) -> Option<Rc<Known>> {
        let is_it = |known: &Rc<Known>| known.task == *task && (stays || known.first.is_none());
        if let Some(k) = self.lately.iter().rposition(is_it) {
            return self.lately.remove(k);
        }
        let last = self.lately.back().filter(|_| stays)?;
        // Always the first one, because a bird would get smaller each time that somebody tries another photo of it.
        let first = last.first.as_ref().unwrap_or(last);
        let known = Known {
            task: task.clone(),
            arrangement: self.with_others(first, task, birds)?,
            first: Some(first.clone()),
        };
        Some(known.into())
    }

    /// The same arrangement after some birds have come in the place of others. `None` if the others have to move, too.
    fn with_others(&self, known: &Known, task: &Task, birds: &[Bird]) -> Option<Arrangement> {
        let old = &known.task;
        let is_similar = old.birds.len() == task.birds.len()
            && (&old.style, old.size) == (&task.style, task.size);
        let pairs = old.birds.iter().zip(&task.birds).enumerate();
        let others = pairs.filter(|(_, (old, new))| old != new);
        let others = BTreeMap::from_iter(others.map(|(k, (old, new))| (k, (*old, *new))));
        let is_new = |(before, after): &(u32, u32)| {
            !task.birds.contains(before) && !old.birds.contains(after)
        };
        let mut arrangement = known.arrangement.clone();
        if !is_similar || !others.values().all(is_new) {
            return None;
        }
        // A bird that was left out has no place that another one could take.
        let gets_place = |(k, _): &(usize, Flaw)| {
            others.contains_key(k) || task.wanted.contains(&task.birds[*k])
        };
        let loses_place = |(k, _): &(usize, Flaw)| {
            old.wanted.contains(&old.birds[*k]) && !task.wanted.contains(&task.birds[*k])
        };
        if arrangement.left_out.iter().any(gets_place) || arrangement.flawed.iter().any(loses_place)
        {
            return None;
        }
        let setting = &arrangement.setting;
        let has_captions = !setting.captions.is_empty();
        let stands = has_captions || !setting.wires.is_empty();
        for place in &mut arrangement.places {
            let Some((before, _)) = others.get(&place.bird) else {
                continue;
            };
            let (before, after) = (&self.birds.get(before)?.bird, &birds[place.bird]);
            if has_captions && before.about.names != after.about.names {
                return None;
            }
            let new = in_place_of(before, after, *place, &task.style, stands);
            let push = into_picture(place.bounds(before), new.bounds(after), arrangement.size);
            *place = Place {
                at: new.at + push,
                ..new
            };
        }
        Some(arrangement)
    }

    fn show_step(
        &mut self,
        show: &mut Show,
        step: Step,
        is_wanted: &(dyn Fn() -> bool + Sync),
    ) -> Result<Vec<Told>> {
        if matches!(step, Step::Arrange) {
            let found = self.arranged(&show.plan, show.stays, is_wanted)?;
            show.found = Some(found.into());
        }
        let Show {
            number,
            plan,
            view,
            found,
            ..
        } = show;
        let number = *number;
        match step {
            Step::Arrange => {
                let found = found.as_ref().context("there is no arrangement")?;
                let (numbers, birds, found) = (&found.numbers, &found.birds, &found.arrangement);
                let shown = found.places.iter().map(|place| &birds[place.bird]);
                let shown = Vec::from_iter(shown);
                let ground = finish(plan, &shown).ground;
                let mut colors = ground::suiting(&shown);
                colors.truncate(4);
                if let (Paper::Auto, Some(ground)) = (plan.paper, ground) {
                    colors.insert(0, ground);
                } else {
                    colors.insert(0, ground::pale(&shown));
                }
                let places = found.places.iter().map(|place| Place {
                    bird: numbers[place.bird] as usize,
                    ..*place
                });
                let left_out = found.left_out.iter();
                let arranged = Arranged {
                    number,
                    size: found.size,
                    places: places.collect(),
                    left_out: left_out
                        .map(|(bird, flaw)| (numbers[*bird], *flaw))
                        .collect(),
                    center: found.center,
                    ground,
                    colors,
                };
                Ok(vec![(Answer::Arranged(arranged.into()), None)])
            }
            Step::Below | Step::Above => {
                let is_above = matches!(step, Step::Above);
                let found = found.as_ref().context("there is no arrangement")?;
                let (birds, found) = (&found.birds, &found.arrangement);
                let setting = &found.setting;
                let is_empty = if is_above {
                    setting.mat.is_none() && setting.captions.is_empty()
                } else {
                    setting.paper.is_none() && setting.wires.is_empty()
                };
                let layer = |size| Answer::Layer {
                    number,
                    is_above,
                    size,
                };
                if is_empty {
                    return Ok(vec![(layer([0; 2]), None)]);
                }
                let shown = Vec::from_iter(found.places.iter().map(|place| &birds[place.bird]));
                let finish = finish(plan, &shown);
                let times = view[0] as f32 / found.size[0] as f32;
                let found = found.clone().scaled(times);
                let mut canvas = RgbaImage::new(view[0].max(1), view[1].max(1));
                if is_above {
                    found.setting.draw_above(&mut canvas, &finish);
                } else {
                    found.setting.draw_below(&mut canvas, &finish);
                }
                let size = canvas.dimensions().into();
                Ok(vec![(layer(size), Some(premultiplied(canvas)))])
            }
            Step::Whole => {
                let view = if show.is_rough {
                    view.map(|side| (side / 2).max(1))
                } else {
                    *view
                };
                let (picture, full) = self.picture(plan, view, show.stays, is_wanted)?;
                let size = picture.dimensions().into();
                let answer = Answer::Whole { number, size, full };
                Ok(vec![(answer, Some(premultiplied(picture)))])
            }
        }
    }

    /// The texture of the bird that has waited longest for one that fits its place.
    fn sticker(&mut self, show: &Show) -> Option<Vec<Told>> {
        let found = show.found.as_ref()?;
        let (numbers, arrangement) = (&found.numbers, &found.arrangement);
        let times = show.view[0] as f32 / arrangement.size[0] as f32;
        let sizes = arrangement.places.iter().map(|place| place.size * times);
        let mut sizes = Vec::from_iter(sizes);
        sizes.sort_by(f32::total_cmp);
        let typical = *sizes.get(sizes.len() / 2)?;
        let edges = [show.plan.finish.border, show.plan.finish.shadow];
        // Where a bird has several places, all of them show the picture for the largest.
        let mut largest = BTreeMap::new();
        for place in &arrangement.places {
            let size: &mut f32 = largest.entry(numbers[place.bird]).or_default();
            *size = size.max(place.size);
        }
        let stale = largest.into_iter().filter_map(|(number, size)| {
            let new = Made {
                version: self.birds.get(&number)?.version,
                size: size * times,
                edges,
            };
            let is_fine = self.made.get(&number).is_some_and(|old| {
                let ratio = old.size / new.size;
                old.version == new.version
                    && old.edges == new.edges
                    && (1.0 / STALE..STALE).contains(&ratio)
            });
            (!is_fine).then_some((self.made.contains_key(&number), number, new))
        });
        // Those without any come first.
        let (_, number, new) = stale.min_by_key(|(has_one, ..)| *has_one)?;
        // So the others have their turn before it is made again.
        self.made.insert(number, new);
        let bird = &self.birds.get(&number)?.bird;
        let place = Place::new(0, Point::default(), new.size.max(1.0));
        let sticker = Sticker::new(bird, &place, typical, &show.plan.finish);
        let picture = sticker.picture();
        let (width, height) = picture.dimensions();
        let area = [
            sticker.corner[0] as f32,
            sticker.corner[1] as f32,
            width as f32,
            height as f32,
        ];
        let answer = Answer::Sticker {
            bird: number,
            area: area.map(|side| side / place.size),
            size: [width, height],
        };
        Some(vec![(answer, Some(premultiplied(picture)))])
    }

    /// The whole picture, as wide as `size`, and the size that it would have as a file.
    fn picture(
        &mut self,
        plan: &Plan,
        size: [u32; 2],
        stays: bool,
        is_wanted: &(dyn Fn() -> bool + Sync),
    ) -> Result<(RgbaImage, [u32; 2])> {
        let (scene, picture, full) = self.unprinted(plan, Some(size), stays, is_wanted)?;
        let Some(how) = &plan.print else {
            return Ok((picture, full));
        };
        let scene = scene.unwrap_or_else(|| in_the_middle(picture));
        let printed = print::print(&scene, how, &|_, _| is_wanted())?;
        Ok((DynamicImage::from(printed.picture).into_rgba8(), full))
    }

    /// The picture before it is printed. For a print of an arrangement it is a scene. Without a size, it is as large as
    /// the plan and the birds allow.
    fn unprinted(
        &mut self,
        plan: &Plan,
        size: Option<[u32; 2]>,
        stays: bool,
        is_wanted: &(dyn Fn() -> bool + Sync),
    ) -> Result<(Option<Scene>, RgbaImage, [u32; 2])> {
        if let Design::Pattern(pattern) = plan.design {
            let size = size.unwrap_or(plan.size);
            return Ok((
                None,
                self.pattern(plan, pattern, size, is_wanted)?,
                plan.size,
            ));
        }
        let found = self.arranged(plan, stays, is_wanted)?;
        let (birds, found) = (found.birds, found.arrangement);
        let full = if plan.is_exact { plan.size } else { found.size };
        let wide = size.map_or(full[0], |size| size[0]);
        let mut found = found.clone().scaled(wide as f32 / found.size[0] as f32);
        found.size = size.unwrap_or(full);
        if plan.print.is_some() {
            return Ok((Some(Scene::of(&found, &birds)), RgbaImage::new(1, 1), full));
        }
        let shown = Vec::from_iter(found.places.iter().map(|place| &birds[place.bird]));
        let picture = found.picture(&birds, &finish(plan, &shown));
        Ok((None, picture, full))
    }

    fn pattern(
        &self,
        plan: &Plan,
        pattern: Pattern,
        size: [u32; 2],
        is_wanted: &(dyn Fn() -> bool + Sync),
    ) -> Result<RgbaImage> {
        let (_, birds) = self.birds_of(plan);
        let choices = match (pattern.is_from_photo(), plan.choices.ground) {
            (true, Ground::Transparent) => beaker::collage::pattern::Choices {
                ground: Ground::Suiting,
                ..plan.choices
            },
            _ => plan.choices,
        };
        let drawn = pattern.picture(&birds, size, &choices, &|_| is_wanted())?;
        Ok(drawn.picture)
    }

    /// A finished file and its size in pixels.
    fn file(
        &mut self,
        plan: &Plan,
        kind: Kind,
        is_wanted: &(dyn Fn() -> bool + Sync),
    ) -> Result<(Vec<u8>, [u32; 2])> {
        // It is the picture on the screen, also if a cutout has just arrived.
        let (scene, picture, _) = self.unprinted(plan, None, true, is_wanted)?;
        let picture = match &plan.print {
            Some(how) => {
                let scene = scene.unwrap_or_else(|| in_the_middle(picture));
                let printed = print::print(&scene, how, &|_, _| is_wanted())?;
                if kind == Kind::Svg {
                    let svg = printed.svg().context("this print has no lines")?;
                    return Ok((svg.into_bytes(), printed.picture.dimensions().into()));
                }
                DynamicImage::from(printed.picture)
            }
            None => DynamicImage::from(picture),
        };
        let size = [picture.width(), picture.height()];
        let mut file = Cursor::new(Vec::new());
        match kind {
            Kind::Png if plan.paper == Paper::Transparent => {
                picture.write_to(&mut file, ImageFormat::Png)?;
            }
            Kind::Png => {
                let picture = DynamicImage::from(picture.into_rgb8());
                picture.write_to(&mut file, ImageFormat::Png)?;
            }
            _ => {
                let picture = picture.into_rgb8();
                JpegEncoder::new_with_quality(&mut file, QUALITY).encode_image(&picture)?;
            }
        }
        Ok((file.into_inner(), size))
    }
}

/// Puts a bird where another one was. It looks where that one did, and takes up about as much room. If it `stands` on
/// something, such as a wire or its name, its feet are where the others were, and it is not larger.
fn in_place_of(before: &Bird, after: &Bird, place: Place, style: &Style, stands: bool) -> Place {
    let looks = before.gaze.map(|gaze| place.direction(gaze));
    let look = looks.map_or(Look::AsPhotographed, Look::Toward);
    let level = Place {
        turn: 0.0,
        is_mirrored: false,
        ..place
    };
    let mut new = style.aiming().aim(after, level, look, 0.0).place;
    let (old, own) = (place.bounds(before), new.bounds(after));
    let fits = (old.size().x / own.size().x).min(old.size().y / own.size().y);
    new.size *= if stands { fits } else { fits.powf(0.75) }.clamp(0.4, 1.0);
    let own = new.bounds(after);
    new.at += old.center() - own.center();
    if stands {
        new.at.y += (own.size().y - old.size().y) * -0.5;
    }
    new
}

/// How far to move a bird, so that no part of it is outside of the picture. If a part of the bird before was, so may this.
fn into_picture(old: Rect, new: Rect, size: [u32; 2]) -> Point {
    let edge = 0.02 * size[0].min(size[1]) as f32;
    let push = |old: [f32; 2], new: [f32; 2], side: u32| {
        let room = [old[0].min(edge), old[1].max(side as f32 - edge)];
        (room[0] - new[0]).max(0.0) + (room[1] - new[1]).min(0.0)
    };
    Point::new(
        push([old.left, old.right], [new.left, new.right], size[0]),
        push([old.top, old.bottom], [new.top, new.bottom], size[1]),
    )
}

/// The lines of a print of a pattern start in its middle.
fn in_the_middle(picture: RgbaImage) -> Scene {
    let (width, height) = picture.dimensions();
    Scene::new(picture, Point::new(width as f32, height as f32) / 2.0)
}

fn finish(plan: &Plan, shown: &[&Bird]) -> Finish {
    Finish {
        ground: match plan.paper {
            Paper::Auto => Some(ground::pale(shown)),
            Paper::Transparent => None,
            Paper::Color(color) => Some(color),
        },
        ..plan.finish
    }
}

fn premultiplied(mut picture: RgbaImage) -> Vec<u8> {
    for pixel in picture.pixels_mut() {
        let [r, g, b, a] = pixel.0;
        if a < 255 {
            let times = |value: u8| ((u16::from(value) * u16::from(a) + 127) / 255) as u8;
            pixel.0 = [times(r), times(g), times(b), a];
        }
    }
    picture.into_raw()
}

#[cfg(test)]
mod tests {
    use beaker::collage::made_up;

    use super::super::{Choice, Hand, Kind as Design};
    use super::*;

    /// The birds with these numbers, in seats of their own.
    fn plan(design: Design, birds: &[u32]) -> Plan {
        let seats = Vec::from_iter(birds.iter().map(|bird| (*bird, *bird)));
        Choice::default().plan(design, &seats, [600, 400])
    }

    fn studio(birds: usize) -> Studio {
        let mut studio = Studio::default();
        for (number, bird) in made_up::birds(birds).into_iter().enumerate() {
            studio.add(number as u32, bird);
        }
        studio
    }

    /// Where birds are, by their numbers.
    fn places(studio: &mut Studio, plan: &Plan, stays: bool) -> BTreeMap<u32, Place> {
        let found = studio.arranged(plan, stays, &|| true).unwrap();
        let places = found.arrangement.places.into_iter();
        let number = |place: &Place| found.numbers[place.bird];
        places.map(|place| (number(&place), place)).collect()
    }

    #[test]
    fn a_bird_that_comes_for_another_one_does_not_move_the_others() {
        for design in [Design::Page, Design::Circle, Design::Wires, Design::Group] {
            let mut studio = studio(9);
            let before = places(&mut studio, &plan(design, &[0, 1, 2, 3, 4, 5]), true);
            let mut swapped = plan(design, &[0, 1, 8, 3, 4, 5]);
            swapped.wanted = vec![8];
            let after = places(&mut studio, &swapped, true);
            let others = |places: &BTreeMap<u32, Place>| {
                let others = places
                    .iter()
                    .filter(|(bird, _)| ![2, 6, 7, 8].contains(*bird));
                Vec::from_iter(others.map(|(bird, place)| (*bird, *place)))
            };
            assert_eq!(others(&before), others(&after), "{design:?}");
            let away = (before[&2].at - after[&8].at).length();
            assert!(away < before[&2].size, "{design:?}: {away}");
            // However many are tried, they do not get smaller, and the first one comes back to where it was.
            for bird in [6, 7, 8, 7, 2] {
                let mut next = plan(design, &[0, 1, bird, 3, 4, 5]);
                next.wanted = vec![bird, 100];
                let places = places(&mut studio, &next, true);
                match bird {
                    8 => assert_eq!(places, after, "{design:?}"),
                    2 => assert_eq!(places, before, "{design:?}"),
                    _ => assert_eq!(others(&places), others(&before), "{design:?}"),
                }
            }
            // When all are arranged anew, nothing of this is left.
            let new = places(&mut studio, &swapped, false);
            assert_ne!(others(&new), others(&after), "{design:?}");
        }
    }

    #[test]
    fn a_bird_that_comes_for_another_one_is_not_cut_off_by_the_edge() {
        let mut studio = studio(9);
        let birds = [0, 1, 2, 3, 4, 5];
        for (seat, bird) in (0..6).flat_map(|seat| (6..9).map(move |bird| (seat, bird))) {
            studio
                .arranged(&plan(Design::Page, &birds), true, &|| true)
                .unwrap();
            let mut others = birds;
            others[seat] = bird;
            let found = studio
                .arranged(&plan(Design::Page, &others), true, &|| true)
                .unwrap();
            let mut places = found.arrangement.places.iter();
            let place = places.find(|place| place.bird == seat).unwrap();
            let bounds = place.bounds(&found.birds[seat]);
            let [width, height] = found.arrangement.size.map(|side| side as f32);
            let room = [
                bounds.left,
                bounds.top,
                width - bounds.right,
                height - bounds.bottom,
            ];
            assert!(
                room.iter().all(|room| *room >= 0.0),
                "{bird} for {seat}: {room:?}"
            );
        }
    }

    #[test]
    fn a_bird_keeps_its_place_when_it_is_moved_or_another_one_is_taken_out() {
        let mut studio = studio(6);
        let mut plan = plan(Design::Page, &[0, 1, 2, 3, 4, 5]);
        let before = places(&mut studio, &plan, true);
        let at = Point::new(0.25, 0.5);
        let hand = Hand {
            at: Some(at),
            ..Hand::default()
        };
        plan.hands = vec![(3, hand)];
        let after = places(&mut studio, &plan, true);
        assert!((after[&3].at.x / after[&3].at.y - 0.75).abs() < 0.01);
        assert_eq!(before[&1], after[&1]);
        plan.birds.pop();
        assert_eq!(places(&mut studio, &plan, true).len(), 5);
    }

    /// In a word, a few birds have several places of different sizes.
    #[test]
    fn everything_is_done_at_some_point() {
        for design in [Design::Word, Design::Ribbons, Design::Circle] {
            let mut studio = studio(6);
            let plan = plan(design, &[0, 1, 2, 3, 4, 5]);
            studio.take(Order::Show {
                number: 1,
                plan: plan.clone().into(),
                view: [300, 200],
                is_rough: false,
                stays: false,
            });
            studio.take(Order::Save(plan.into(), Kind::Png));
            let told = std::iter::from_fn(|| studio.step(&|| true)).take(30);
            let told = Vec::from_iter(told.flatten().map(|(answer, _)| answer));
            assert!(told.len() < 30, "{design:?}: {}", told.len());
            let saved = |answer: &Answer| matches!(answer, Answer::Saved([600, 400]));
            assert!(told.iter().any(saved), "{design:?}: {}", told.len());
        }
    }
}
