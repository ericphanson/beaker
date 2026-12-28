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
    arrange_with, ground, Arrangement, Bird, Design, Finish, Flaw, Look, Place, Point, Style,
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Order {
    /// The large picture, for a canvas of `view` pixels. It replaces the last one.
    Show {
        number: u64,
        plan: Box<Plan>,
        view: [u32; 2],
        /// While a knob is turned, half of the pixels are enough.
        is_rough: bool,
        /// The birds stay where they are in the picture with this number if only their cutouts have become better.
        stays: Option<u64>,
    },
    /// Small square pictures, the most urgent first. They replace those that are not made yet.
    Previews(Vec<(u32, Plan)>),
    /// It replaces the last one if that is not made yet.
    Save {
        number: u64,
        plan: Box<Plan>,
        kind: Kind,
    },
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
    /// The rows between the names, in which birds stay when they turn.
    pub rows: Vec<[f32; 2]>,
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
    /// The size of a finished file, which comes beside it, or why there is none.
    Saved(u64, Result<[u32; 2], String>),
    /// The large picture does not work.
    Failed {
        number: u64,
        problem: String,
    },
    /// The studio has to be opened again. This only happens in browsers.
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    Broken,
}

impl Answer {
    /// The picture that begins with this answer.
    pub fn number(&self) -> Option<u64> {
        match self {
            Answer::Arranged(arranged) => Some(arranged.number),
            Answer::Whole { number, .. } | Answer::Failed { number, .. } => Some(*number),
            _ => None,
        }
    }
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
    stays: Option<u64>,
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
    save: Option<(u64, Plan, Kind)>,
    /// The last arrangements, the newest first, with the number of the picture and what they were made for. Moving a bird by
    /// hand does not change them, and a person can move one before the newest is on the screen.
    last: VecDeque<(u64, Task, Arrangement)>,
    made: BTreeMap<u32, Made>,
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
            Order::Save { number, plan, kind } => self.save = Some((number, *plan, kind)),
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
                    return Some(vec![(Answer::Failed { number, problem }, None)]);
                }
            }
        }
        self.rest(is_wanted)
    }

    fn rest(&mut self, is_wanted: &(dyn Fn() -> bool + Sync)) -> Option<Vec<Told>> {
        if let Some((number, plan, kind)) = self.save.take() {
            return Some(vec![match self.file(&plan, kind, is_wanted) {
                Ok((bytes, size)) => (Answer::Saved(number, Ok(size)), Some(bytes)),
                Err(error) => (Answer::Saved(number, Err(format!("{error:#}"))), None),
            }]);
        }
        let (id, plan) = self.previews.pop_front()?;
        let picture = self.picture(&plan, [PREVIEW; 2], None, is_wanted);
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
        number: u64,
        stays: Option<u64>,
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
        let is_same = |(number, known, _): &&(u64, Task, Arrangement)| {
            let versions = match stays == Some(*number) {
                true => &known.versions,
                false => &task.versions,
            };
            *known
                == Task {
                    versions: versions.clone(),
                    ..task.clone()
                }
        };
        // What stays comes before what was made for the same cutouts.
        let is_kept = |(number, ..): &&(u64, Task, Arrangement)| stays == Some(*number);
        let kept = self.last.iter().find(is_kept).filter(is_same);
        // Birds that stay still have to be arranged anew later, so it matters for which cutouts this was done.
        let (task, arrangement) = match kept.or_else(|| self.last.iter().find(is_same)) {
            Some((_, task, arrangement)) => (task.clone(), arrangement.clone()),
            None => {
                let wanted = Vec::from_iter(plan.wanted.iter().filter_map(position));
                let new = arrange_with(&birds, &wanted, task.size, &task.style, &|_| is_wanted())?;
                (task, new)
            }
        };
        self.last.retain(|(known, ..)| *known != number);
        self.last.push_front((number, task, arrangement.clone()));
        self.last.truncate(4);
        let mut found = arrangement;
        for place in &mut found.places {
            *place = place.in_row(&birds[place.bird], &found.setting.rows);
        }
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
            let foot = |place: &Place| {
                let bounds = place.bounds(&birds[bird]);
                Point::new(bounds.center().x, bounds.bottom)
            };
            let before = foot(&place);
            if let Some(at) = hand.at {
                place.at = Point::new(at.x * width, at.y * height);
            }
            place.size *= hand.grown;
            if hand.is_flipped {
                (place.is_mirrored, place.turn) = (!place.is_mirrored, -place.turn);
            }
            // Its name comes along.
            let by = foot(&place) - before;
            let captions = found.setting.captions.iter_mut();
            for caption in captions.filter(|caption| caption.bird == Some(bird)) {
                caption.at += by;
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

    fn show_step(
        &mut self,
        show: &mut Show,
        step: Step,
        is_wanted: &(dyn Fn() -> bool + Sync),
    ) -> Result<Vec<Told>> {
        if matches!(step, Step::Arrange) {
            let found = self.arranged(&show.plan, show.number, show.stays, is_wanted)?;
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
                    rows: found.setting.rows.clone(),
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
                let (picture, full) = self.picture(plan, view, Some(number), is_wanted)?;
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
        stays: Option<u64>,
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
        stays: Option<u64>,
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
        let found = self.arranged(plan, 0, stays, is_wanted)?;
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
        // As on the screen, although better cutouts may have come since.
        let stays = self.last.front().map(|(number, ..)| *number);
        let (scene, picture, _) = self.unprinted(plan, None, stays, is_wanted)?;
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
    use beaker::collage::{made_up, Names};

    use super::super::{Choice, Kind as Design};
    use super::*;

    #[test]
    fn a_name_goes_with_the_bird_that_is_moved() {
        let mut studio = Studio::default();
        for (number, mut bird) in made_up::birds(8).into_iter().enumerate() {
            if number == 0 {
                // It is too small and left out.
                bird.unit /= 100.0;
            }
            bird.about.names = Some(beaker::collage::Names {
                english: Some(format!("Bird {number}")),
                scientific: String::new(),
            });
            studio.add(10 + number as u32, bird);
        }
        let mut choice = Choice::default();
        let numbers = Vec::from_iter(10..18);
        let mut captions = |choice: &Choice| {
            let plan = choice.plan(Design::Guide, &numbers, [600, 400]);
            let found = studio.arranged(&plan, 0, None, &|| true).unwrap();
            let captions = found.arrangement.setting.captions.into_iter();
            std::collections::BTreeMap::from_iter(captions.map(|one| (one.text, one.at)))
        };
        choice.recipe.kind = Some(Design::Guide);
        let before = captions(&choice);
        assert_eq!(before.len(), 7);
        choice.hand(12).at = Some(Point::new(0.5, 0.5));
        let once = captions(&choice);
        choice.hand(12).at = Some(Point::new(0.6, 0.75));
        let twice = captions(&choice);
        let by = twice["Bird 2"] - once["Bird 2"];
        assert!((by - Point::new(60.0, 100.0)).length() < 0.1, "{by:?}");
        assert_ne!(once["Bird 2"], before["Bird 2"]);
        assert_eq!(twice["Bird 3"], before["Bird 3"]);
    }

    /// In a word, a few birds have several places of different sizes.
    #[test]
    fn everything_is_done_at_some_point() {
        for design in [Design::Word, Design::Ribbons, Design::Circle] {
            let mut studio = Studio::default();
            for (number, bird) in made_up::birds(6).into_iter().enumerate() {
                studio.add(number as u32, bird);
            }
            let plan = Choice::default().plan(design, &[0, 1, 2, 3, 4, 5], [600, 400]);
            studio.take(Order::Show {
                number: 1,
                plan: plan.clone().into(),
                view: [300, 200],
                is_rough: false,
                stays: None,
            });
            studio.take(Order::Save {
                number: 1,
                plan: plan.into(),
                kind: Kind::Png,
            });
            let told = std::iter::from_fn(|| studio.step(&|| true)).take(30);
            let told = Vec::from_iter(told.flatten().map(|(answer, _)| answer));
            assert!(told.len() < 30, "{design:?}: {}", told.len());
            let saved = |answer: &Answer| matches!(answer, Answer::Saved(1, Ok([600, 400])));
            assert!(told.iter().any(saved), "{design:?}: {}", told.len());
        }
    }

    /// Until a bird is cut out, it is a round piece of its photo, which has another shape.
    #[test]
    fn new_cutouts_cover_no_names_and_are_arranged_anew() {
        let mut studio = Studio::default();
        let numbers = [0, 1, 2, 3, 4];
        for number in numbers {
            let mut round = made_up::disc(100.0);
            round.about.names = Some(Names {
                english: None,
                scientific: "Gallinula galeata".into(),
            });
            studio.add(number, round);
        }
        let plan = Choice::default().plan(Design::Guide, &numbers, [600, 900]);
        let arranged = |studio: &mut Studio, stays: bool| {
            let found = studio.arranged(&plan, stays, &|| true).unwrap();
            let rows = &found.arrangement.setting.rows;
            assert!(!rows.is_empty());
            for place in &found.arrangement.places {
                let bounds = place.bounds(&found.birds[place.bird]);
                let is_in = |[top, bottom]: &[f32; 2]| {
                    bounds.top > top - 0.1 && bounds.bottom < bottom + 0.1
                };
                assert!(rows.iter().any(is_in), "{bounds:?} {rows:?}");
            }
            found.arrangement
        };
        let round = arranged(&mut studio, false);
        for (number, mut bird) in made_up::birds(5).into_iter().enumerate() {
            bird.about.names = studio.birds[&(number as u32)].bird.about.names.clone();
            studio.add(number as u32, bird);
        }
        // They stay while others are cut out, and have places of their own in the end.
        assert_eq!(arranged(&mut studio, true).size, round.size);
        let last = arranged(&mut studio, false);
        studio.last = None;
        assert_eq!(arranged(&mut studio, false), last);
    }
}
