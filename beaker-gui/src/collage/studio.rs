//! Makes the pictures of collages, away from the thread that draws. `Studio` takes `Order`s and does one piece of work at
//! a time, the most urgent first. `native` runs it on a thread, and in a browser `web` runs it in a web worker.
//!
//! A picture of birds that move comes in parts: where the birds are, a texture for each of them, and what lies below and
//! above them. Patterns and prints come as a whole.

pub mod film;
#[cfg(not(target_arch = "wasm32"))]
pub mod native;
pub mod page;
pub mod scene;
#[cfg(target_arch = "wasm32")]
pub mod web;

#[cfg(not(target_arch = "wasm32"))]
pub use native::Desk;
#[cfg(target_arch = "wasm32")]
pub use web::Desk;

use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::Cursor;
use std::sync::Arc;

use anyhow::{ensure, Context, Result};
use beaker::collage::decor::{self, Site, Spot};
use beaker::collage::dial::Dial;
use beaker::collage::draw::{draw, Sticker};
use beaker::collage::faces::{hidden, uncover};
use beaker::collage::geometry::median;
use beaker::collage::joints::Joints;
use beaker::collage::pattern::fit::Search;
use beaker::collage::pattern::kaleidoscope::{Head, Kaleidoscope, Layer, Source};
use beaker::collage::pattern::{Choices, Ground, Pattern};
use beaker::collage::print::{self, Scene};
use beaker::collage::{
    arrange_near, arrange_with, foot, ground, left_out, made_up, Arrangement, Backdrop, Bird,
    Decoration, Design, Dials, Finish, Flaw, Layout, Look, Names, Place, Point, Rect, Scenery,
    Shape, Style,
};
use beaker::sort::Sort;
use image::codecs::jpeg::JpegEncoder;
use image::{imageops, DynamicImage, ImageFormat, RgbImage, RgbaImage};
use serde::{Deserialize, Serialize};

use film::Film;

use super::cutouts::joints_on;
use super::{Closeness, Decorated, Hand, Paper, Plan};
use crate::examples;

/// Pixels of a preview from side to side.
pub const PREVIEW: u32 = 256;
/// Small pictures have this part of the pixels from side to side.
const SMALL: u32 = 8;
/// A texture of a bird is made again if its place is larger or smaller by this factor.
const STALE: f32 = 1.2;
const QUALITY: u8 = 93;
/// How many pictures are remembered, and how many arrangements.
const PICTURES: usize = 100;
const ARRANGEMENTS: usize = 16;
const SEARCHES: usize = 4;
/// How many colors that suit the birds are offered.
const COLORS: usize = 4;
/// If more of a face is hidden by another bird, the birds are arranged anew once all are there.
const HIDDEN: f32 = 0.25;
/// Numbers from here on belong to birds that stand in for those that are still to come.
const STAND_INS: u32 = 1 << 31;
/// Numbers from here on belong to plants on which birds sit. A plant can also be beside the birds, with another number.
const PLANTS: u32 = 1 << 30;
/// On a branch, there is only room for some birds. While the others are still to come, so many of those that are there are
/// among them.
const FIRST: usize = 3;
/// How many different stand-ins there are.
const SHAPES: u32 = 7;
/// A bird takes the free place that costs least. If it is smaller there by some fraction, the square of that costs so many
/// square degrees by which it looks in another direction.
const SHRUNKEN: f32 = 4000.0;
/// How dark the free places are, compared with letters on the same background.
const FAINT: f32 = 0.08;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Order {
    /// The large picture, for a canvas of `view` pixels. It replaces the last one.
    Show {
        number: u64,
        plan: Box<Plan>,
        view: [u32; 2],
        /// While a knob is turned, half of the pixels are enough.
        is_rough: bool,
        /// The birds stay where they are in the picture with this number if only their cutouts have become better, or if
        /// one has come for another. With `true`, they also stay if some are not there any more.
        stays: Option<(u64, bool)>,
    },
    /// Small square pictures, the most urgent first. They replace those that are not made yet.
    Previews(Vec<(u32, Plan)>),
    /// It replaces the last one if that is not made yet.
    Save {
        number: u64,
        plan: Box<Plan>,
        kind: Kind,
    },
    /// The page with the credits.
    Page(u64, Box<page::Order>),
    /// The joints of a bird, in fractions of the photo's width.
    Joints(u32, Box<Joints>),
    Scene(scene::Order),
    /// It replaces the last one. `None` stops it.
    Film(Option<film::Order>),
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
    /// `Place::bird` is the number of the bird or the decoration.
    pub places: Vec<Place>,
    /// For tests, the center of each bird's bounding box in fractions of the picture.
    #[cfg(any(test, target_arch = "wasm32"))]
    pub centers: BTreeMap<u32, [f32; 2]>,
    /// The numbers of the decorations, and whether they are in front of the birds.
    pub decorations: Vec<(u32, bool)>,
    /// The plants on which the birds sit.
    pub plants: Vec<Decoration>,
    /// The birds in the order of the list from which they were arranged. It is another one than in the plan if birds have
    /// taken free places.
    pub order: Vec<u32>,
    pub left_out: Vec<(u32, Flaw)>,
    /// The rows between the names, in which birds stay when they turn.
    pub rows: Vec<[f32; 2]>,
    /// What the layout has decided about its dials, and which values look good with these birds.
    pub dials: Dials,
    pub limits: Vec<(Dial, [f32; 2])>,
    /// The point around which they are arranged.
    pub center: Point,
    pub ground: Option<[u8; 3]>,
    /// Whether the last `Answer::Backdrop` covers the ground.
    pub is_on_picture: bool,
}

/// Pictures come beside it, in RGBA. The opacity is multiplied in, as egui expects it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Answer {
    Arranged(Box<Arranged>),
    /// The picture behind birds that move, before the first arrangement that needs it.
    Backdrop([u32; 2]),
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
        is_rough: bool,
        /// The piece of the photo that it repeats.
        piece: Option<Kaleidoscope>,
        /// The colors that suit the birds in a pattern, best first.
        colors: Vec<[u8; 3]>,
        /// The birds that a pattern doesn't need.
        unused: Vec<u32>,
        /// What a rosette has decided: see `Drawn::ring`.
        ring: Option<(usize, f32)>,
    },
    /// The size of the picture, or `None` if there can be none, and the piece of the photo that it repeats.
    Preview(u32, Option<[u32; 2]>, Option<Kaleidoscope>),
    /// The bird from which the pattern was cut, without the photo, and which part of the photo it is.
    Cutout {
        bird: u32,
        area: Rect,
        size: [u32; 2],
    },
    Scene(scene::Answer),
    Film(film::Answer),
    /// The size of a finished file, which comes beside it, or why there is none.
    Saved(u64, Result<[u32; 2], String>),
    Page(u64, Result<page::Ready, String>),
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
    /// The bird without [loose pieces](Bird::without_loose_pieces), and with what it holds on.
    sitting: OnceCell<(Bird, Point)>,
    /// Goes up when another cutout takes its place.
    version: u32,
}

impl Member {
    fn new(bird: Bird, version: u32) -> Self {
        let sitting = OnceCell::new();
        Self {
            bird,
            sitting,
            version,
        }
    }

    fn sitting(&self) -> &(Bird, Point) {
        self.sitting.get_or_init(|| {
            let bird = self.bird.clone().without_loose_pieces();
            let foot = foot(&bird);
            (bird, foot)
        })
    }

    /// The bird in this layout. On a branch, a piece of its old perch beside it would hang in the air.
    fn on(&self, layout: &Layout) -> &Bird {
        match layout {
            Layout::Branch => &self.sitting().0,
            _ => &self.bird,
        }
    }
}

/// The picture that is shown.
struct Show {
    number: u64,
    plan: Plan,
    view: [u32; 2],
    is_rough: bool,
    stays: Option<(u64, bool)>,
    /// What is left to do.
    steps: VecDeque<Step>,
    found: Option<Arc<Found>>,
}

/// The birds of a plan with their numbers, and where they are.
struct Found {
    numbers: Vec<u32>,
    birds: Vec<Bird>,
    arrangement: Arrangement,
    /// The places that no bird has yet.
    free: Vec<Place>,
}

impl Found {
    /// The birds that can be seen, without decorations.
    fn shown(&self) -> Vec<&Bird> {
        let places = self.arrangement.places.iter();
        let shown = places.map(|place| &self.birds[place.bird]);
        shown.filter(|bird| !bird.is_decoration).collect()
    }

    /// A cutout replaces an oval by aligning their bounding boxes. Their centers of mass can be far apart.
    /// Measure the boxes here because the page may already have newer cutouts.
    #[cfg(any(test, target_arch = "wasm32"))]
    fn centers(&self) -> BTreeMap<u32, [f32; 2]> {
        let [width, height] = self.arrangement.size.map(|side| side as f32);
        let center = |place: &Place| {
            let bird = &self.birds[place.bird];
            if bird.is_decoration {
                return None;
            }
            let at = place.bounds(bird).center();
            Some((self.numbers[place.bird], [at.x / width, at.y / height]))
        };
        self.arrangement.places.iter().filter_map(center).collect()
    }

    /// The size of a typical bird, for the borders.
    fn typical(&self) -> Option<f32> {
        let places = self.arrangement.places.iter();
        let of_birds = places.filter(|place| !self.birds[place.bird].is_decoration);
        median(of_birds.map(|place| place.size))
    }
}

#[derive(Clone, Copy)]
enum Step {
    Backdrop,
    Arrange,
    Below,
    Above,
    Whole,
    Cutout,
}

/// How the texture of a bird was made.
#[derive(Clone, Copy, PartialEq)]
struct Made {
    version: u32,
    size: f32,
    edges: [f32; 2],
    /// Whether it lacks some loose pieces.
    is_tidy: bool,
}

#[derive(Default)]
pub struct Studio {
    /// Whether nobody looks at the pictures on the screen, as in tests. Everything else stays as it is, also the files.
    pub is_small: bool,
    birds: BTreeMap<u32, Member>,
    show: Option<Show>,
    previews: VecDeque<(u32, Plan)>,
    save: Option<(u64, Plan, Kind)>,
    page: page::Work,
    scene: scene::Work,
    film: Option<Film>,
    /// The arrangements of the last pictures, with their numbers. Moving a bird by hand does not change them, "Undo" goes
    /// back to one of them, and a person can move a bird before the newest is on the screen.
    pictures: VecDeque<(u64, Arc<Known>)>,
    /// The numbers of the last rough ones. Each has another arrangement, and nobody goes back to it.
    rough: VecDeque<u64>,
    /// Where beaker has put the decorations of these pictures.
    spots: BTreeMap<u64, Spots>,
    /// With what each texture shows, in units of the bird.
    made: BTreeMap<u32, (Made, Rect)>,
    /// The photo from which pieces are cut. One at a time, because photos take much memory.
    photo: Option<Photo>,
    /// The last bird from which pieces were cut on a color, so that a piece can be dragged without delay.
    on_plain: Option<(OnColor, Source)>,
    /// The piece in the last picture.
    piece: Option<Kaleidoscope>,
    /// The colors that suit the birds in it.
    colors: Vec<[u8; 3]>,
    /// The birds that the last pattern doesn't need.
    unused: Vec<u32>,
    ring: Option<(usize, f32)>,
    /// The last searches for how birds interlock, with what each depends on. Some may not have come to an end.
    searches: VecDeque<(Puzzle, Search)>,
    /// The last bird that was sent as an `Answer::Cutout`, and its version.
    told: Option<(u32, u32)>,
    /// Small versions of all decorations.
    small: Option<RgbaImage>,
    /// The files of the pictures behind birds. One of them is decoded, in as many pixels as this size needs.
    sceneries: BTreeMap<Scenery, Vec<u8>>,
    backdrop: Option<(Paper, [u32; 2], Backdrop)>,
    /// The person's own photo that was behind the birds last, with its number.
    own: Option<(u32, Backdrop)>,
    /// What was sent last as an `Answer::Backdrop`.
    told_backdrop: Option<(Paper, [u32; 2])>,
}

/// The colors that suit some birds, best first.
fn colors_for<'a>(birds: impl IntoIterator<Item = &'a Bird>) -> Vec<[u8; 3]> {
    let mut colors = ground::suiting(&Vec::from_iter(birds));
    colors.truncate(COLORS);
    colors
}

/// The number of a bird, its version, and a color.
type OnColor = (u32, u32, [u8; 3]);

/// A pattern of birds that interlock, its birds with their versions, and the choices that matter for the search.
type Puzzle = (Pattern, Vec<(u32, u32)>, Choices);

/// The photo of a bird.
struct Photo {
    bird: u32,
    head: Head,
    layers: BTreeMap<Closeness, Arc<Layer>>,
}

/// An arrangement, and what it was made for.
#[derive(Clone)]
struct Known {
    task: Task,
    arrangement: Arrangement,
    /// The one that this was made from, if only cutouts or a few birds are other ones.
    first: Option<Arc<Known>>,
}

impl Known {
    /// Whether the others look good without some birds, although the gaps stay open. On a branch there are gaps anyway.
    fn is_fine_without(&self, gone: &[usize]) -> bool {
        let mut places = self.arrangement.places.iter();
        self.task.style.layout == Layout::Branch && places.any(|place| !gone.contains(&place.bird))
    }

    /// Without some birds, by their places in the list. The others stay where they are.
    fn without(&self, gone: &[usize]) -> Self {
        let Self {
            mut task,
            mut arrangement,
            ..
        } = self.clone();
        let left = Vec::from_iter((0..task.birds.len()).filter(|k| !gone.contains(k)));
        task.birds = left.iter().map(|&k| task.birds[k]).collect();
        task.versions = left.iter().map(|&k| task.versions[k]).collect();
        task.names = left.iter().map(|&k| task.names[k].clone()).collect();
        if !task.feet.is_empty() {
            task.feet = left.iter().map(|&k| task.feet[k]).collect();
        }
        task.wanted.retain(|bird| task.birds.contains(bird));
        let has = |bird: &mut usize| {
            let now = left.iter().position(|k| k == bird);
            *bird = now.unwrap_or_default();
            now.is_some()
        };
        arrangement.places.retain_mut(|place| has(&mut place.bird));
        arrangement.left_out.retain_mut(|(bird, _)| has(bird));
        arrangement.spare.retain_mut(has);
        arrangement.flawed.retain_mut(|(bird, _)| has(bird));
        let reasons = &arrangement.reasons;
        arrangement.reasons = left.iter().map(|&k| reasons[k].clone()).collect();
        let captions = &mut arrangement.setting.captions;
        captions.retain_mut(|caption| caption.bird.as_mut().is_none_or(has));
        if let Some(star) = task.style.layout.star() {
            has(star);
        }
        Self {
            task,
            arrangement,
            first: None,
        }
    }
}

/// The places of decorations by their numbers, before a person moved them, and the birds beside which they were found.
struct Spots {
    beside: Arc<Known>,
    /// Where the sky ended in the picture behind them.
    horizon: Option<f32>,
    /// Birds with a title below them are higher than those with one above them.
    is_title_below: bool,
    all: BTreeMap<u32, Spot>,
}

/// Whether all birds that are in both arrangements have the same places.
fn has_same_places(a: &Known, b: &Known) -> bool {
    let places = |known: &Known| {
        let places = known.arrangement.places.iter();
        let places = places.map(|place| (known.task.birds[place.bird], place.at));
        places.collect::<BTreeMap<_, _>>()
    };
    let (own, others) = (places(a), places(b));
    let mut both = own
        .iter()
        .filter_map(|(bird, at)| Some((at, others.get(bird)?)));
    let has_any = own.keys().any(|bird| others.contains_key(bird));
    has_any && a.arrangement.size == b.arrangement.size && both.all(|(a, b)| a == b)
}

/// Where birds of the old list have neither stayed nor got another one in their place. `None` if a new one finds no place.
fn gaps(old: &[u32], new: &[u32]) -> Option<Vec<usize>> {
    let mut next = new.iter().peekable();
    let mut gaps = Vec::new();
    for (k, bird) in old.iter().enumerate() {
        if new.contains(bird) {
            next.next_if_eq(&bird)?;
        } else if next.next_if(|one| !old.contains(one)).is_none() {
            gaps.push(k);
        }
    }
    next.next().is_none().then_some(gaps)
}

/// Which new bird has come in the place of which old one: the old one is gone, and the new one is between the same others.
fn successors(old: &[u32], new: &[u32]) -> BTreeMap<u32, u32> {
    let mut next = new.iter().peekable();
    let mut successors = BTreeMap::new();
    for bird in old.iter().filter(|bird| **bird < STAND_INS) {
        if new.contains(bird) {
            while next.next_if(|one| *one != bird).is_some() {}
            next.next();
        } else if let Some(one) = next.next_if(|one| !old.contains(one)) {
            successors.insert(*bird, *one);
        }
    }
    successors
}

/// What an arrangement depends on.
#[derive(Clone, PartialEq)]
struct Task {
    birds: Vec<u32>,
    /// Which cutout there is of each bird.
    versions: Vec<u32>,
    names: Vec<Option<Names>>,
    /// With what the birds hold on, if they do. Beaker finds their joints later than the birds.
    feet: Vec<Point>,
    wanted: Vec<u32>,
    style: Style,
    size: [u32; 2],
    /// Whether birds are still to come, for which places are free.
    is_open: bool,
}

impl Studio {
    /// A bird, or a better cutout of it.
    pub fn add(&mut self, number: u32, bird: Bird) {
        let version = self.birds.get(&number).map_or(0, |known| known.version + 1);
        self.birds.insert(number, Member::new(bird, version));
    }

    /// The pixels of a person's own photo, which is behind a scene or behind a collage.
    pub fn put_behind(&mut self, photo: u32, pixels: RgbImage, is_scene: bool) {
        if is_scene {
            return self.scene.put_behind(photo, pixels);
        }
        self.own = Some((photo, Backdrop::new(pixels, Point::new(0.5, 0.5))));
    }

    /// The file of a decoration that has this number.
    pub fn lend(&mut self, number: u32, decoration: Decoration, file: &[u8]) {
        if let Some(picture) = examples::picture(file) {
            self.add(number, decoration.cutout(picture.into_rgba8()));
        }
    }

    /// The file of a plant on which birds sit, or that with small versions of all decorations.
    pub fn plant(&mut self, plant: Option<Decoration>, file: &[u8]) {
        match plant {
            Some(plant) => self.lend(PLANTS + plant as u32, plant, file),
            None => self.small = examples::picture(file).map(DynamicImage::into_rgba8),
        }
    }

    /// The cutout of a plant, which is a small one until its file is there.
    fn cutout_of(&self, plant: Decoration) -> Option<Bird> {
        match self.birds.get(&(PLANTS + plant as u32)) {
            Some(large) => Some(large.bird.clone()),
            None => Some(plant.preview(self.small.as_ref()?)),
        }
    }

    /// Draws what is behind the birds: wires, paper or plants.
    fn draw_below(&self, canvas: &mut RgbaImage, found: &Arrangement, finish: &Finish) {
        found.setting.draw_below(canvas, finish);
        let (mut plants, mut cutouts) = (found.clone(), Vec::new());
        plants.places.clear();
        plants.plant(&mut cutouts, |plant| self.cutout_of(plant));
        draw(canvas, &cutouts, &plants.places, finish);
    }

    /// Pixels of the photo of a bird. They replace those of another bird.
    pub fn see(&mut self, bird: u32, head: Head, closeness: Closeness, layer: Layer) {
        let same = self.photo.take().filter(|photo| photo.bird == bird);
        let mut layers = same.map_or(BTreeMap::new(), |photo| photo.layers);
        layers.insert(closeness, layer.into());
        self.photo = Some(Photo { bird, head, layers });
    }

    /// The file of a picture that is behind the birds.
    pub fn hang(&mut self, scenery: Scenery, file: Vec<u8>) {
        self.sceneries.insert(scenery, file);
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
                let view = self.size(view);
                if is_rough {
                    self.rough.push_back(number);
                }
                // The last two can still be on the screen.
                if self.rough.len() > 2 {
                    let old = self.rough.pop_front();
                    self.pictures.retain(|(number, _)| Some(*number) != old);
                }
                // The page knows that this frees the memory.
                if !plan.is_from_photo {
                    self.photo = None;
                }
                let steps = match plan.design {
                    Design::Pattern(pattern) if pattern.is_from_photo() && !plan.is_from_photo => {
                        vec![Step::Whole, Step::Cutout]
                    }
                    Design::Pattern(_) => vec![Step::Whole],
                    Design::Layout(_) if plan.print.is_some() => vec![Step::Arrange, Step::Whole],
                    Design::Layout(_) => {
                        vec![Step::Backdrop, Step::Arrange, Step::Below, Step::Above]
                    }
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
            Order::Page(number, order) => self.page.order = Some((number, *order)),
            Order::Joints(number, joints) => {
                if let Some(Member { bird, sitting, .. }) = self.birds.get_mut(&number) {
                    bird.about.joints = joints_on(&bird.about, bird.pixels.width(), *joints);
                    sitting.take();
                    self.scene.outdate(number);
                }
            }
            Order::Scene(mut order) => {
                if let scene::Order::Plan { view, .. } = &mut order {
                    *view = self.size(*view);
                }
                self.scene.take(order);
            }
            Order::Film(order) => self.film = order.map(Film::new),
        }
    }

    fn size(&self, view: [u32; 2]) -> [u32; 2] {
        match self.is_small {
            true => view.map(|side| side.div_ceil(SMALL)),
            false => view,
        }
    }

    /// Does the next piece of work. Returns `None` if nothing is left. `is_wanted` stops it at once.
    pub fn step(&mut self, is_wanted: &(dyn Fn() -> bool + Sync)) -> Option<Vec<Told>> {
        if let Some(frames) = self.frames() {
            return Some(frames);
        }
        if let Some(mut show) = self.show.take() {
            if matches!(show.steps.front(), Some(Step::Whole)) && self.searches(&show.plan) {
                self.show = Some(show);
                return Some(Vec::new());
            }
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
            if self.searches(&plan) {
                self.save = Some((number, plan, kind));
                return Some(Vec::new());
            }
            return Some(vec![match self.file(&plan, kind, is_wanted) {
                Ok((bytes, size)) => (Answer::Saved(number, Ok(size)), Some(bytes)),
                Err(error) => (Answer::Saved(number, Err(format!("{error:#}"))), None),
            }]);
        }
        if let Some(page) = self.make_page(is_wanted) {
            return Some(vec![page]);
        }
        let Some((id, plan)) = self.previews.pop_front() else {
            return self.set_scene().or_else(|| self.film());
        };
        if self.searches(&plan) {
            self.previews.push_front((id, plan));
            return Some(Vec::new());
        }
        let size = self.size([PREVIEW; 2]);
        let picture = self.picture(&plan, size, None, is_wanted);
        let piece = self.piece.take();
        Some(vec![match picture {
            Ok((picture, _)) => {
                let size = picture.dimensions().into();
                let answer = Answer::Preview(id, Some(size), piece);
                (answer, Some(premultiplied(picture)))
            }
            Err(_) => (Answer::Preview(id, None, None), None),
        }])
    }

    /// What the search for how the birds of a plan interlock depends on. `None` if they don't.
    fn puzzle(&self, plan: &Plan) -> Option<Puzzle> {
        let Design::Pattern(pattern @ (Pattern::Fit | Pattern::Escher)) = plan.design else {
            return None;
        };
        let birds = plan.birds.iter();
        let birds = birds.filter_map(|number| Some((*number, self.birds.get(number)?.version)));
        let mut dials = plan.choices.dials.clone();
        dials.set(Dial::Tones, None);
        let choices = Choices {
            dials,
            ground: Ground::default(),
            copies: None,
            border: 0.0,
            shadow: 0.0,
            ..plan.choices.clone()
        };
        Some((pattern, birds.collect(), choices))
    }

    /// Does a part of the search for how the birds of a plan interlock. Returns whether something is left, so that newer orders
    /// don't have to wait.
    fn searches(&mut self, plan: &Plan) -> bool {
        let Some(puzzle) = self.puzzle(plan) else {
            return false;
        };
        let mut searches = self.searches.iter_mut();
        if let Some((_, search)) = searches.find(|(known, _)| *known == puzzle) {
            return search.step();
        }
        let (_, birds) = self.birds_of(plan);
        // Whoever draws the pattern reports why there is none.
        let Ok(Some(search)) = puzzle.0.search(&birds, &puzzle.2) else {
            return false;
        };
        self.searches.truncate(SEARCHES - 1);
        self.searches.push_front((puzzle, search));
        true
    }

    /// The birds of a plan that are here, and their numbers.
    fn birds_of(&self, plan: &Plan) -> (Vec<u32>, Vec<Bird>) {
        let known = plan.birds.iter().enumerate();
        let known = known.filter_map(|(k, number)| {
            let mut bird = self.birds.get(number)?.on(&plan.style.layout).clone();
            if let Some(name) = plan.names.get(k) {
                bird.about.names = name.as_ref().map(Names::from);
            }
            Some((*number, bird))
        });
        known.unzip()
    }

    /// Where the birds are, with everything that a person did to them.
    fn arranged(
        &mut self,
        plan: &Plan,
        number: u64,
        stays: Option<(u64, bool)>,
        is_wanted: &(dyn Fn() -> bool + Sync),
    ) -> Result<Found> {
        let (mut numbers, mut birds) = self.birds_of(plan);
        ensure!(!birds.is_empty(), "there are no birds");
        let [width, height] = plan.size;
        let size = [width, height - plan.title.room(plan.size) as u32];
        let mut style = plan.style.clone();
        if plan.places > 0 {
            let mut pictures = self.pictures.iter();
            let shown = pictures.find(|(number, _)| Some(*number) == stays.map(|(shown, _)| shown));
            let shown = shown.map(|(_, known)| known.clone());
            numbers = self.seated(numbers, plan.places, &mut style, size, shown.as_deref());
            let bird = |number| self.birds[number].on(&plan.style.layout).clone();
            birds = numbers.iter().map(bird).collect();
        }
        let task = Task {
            birds: numbers.clone(),
            versions: numbers
                .iter()
                .map(|number| self.birds[number].version)
                .collect(),
            names: birds.iter().map(|bird| bird.about.names.clone()).collect(),
            feet: match style.layout {
                Layout::Branch | Layout::Wires => numbers
                    .iter()
                    .map(|number| self.birds[number].sitting().1)
                    .collect(),
                _ => Vec::new(),
            },
            wanted: plan.wanted.clone(),
            style,
            size,
            is_open: plan.places > 0,
        };
        let position = |number: &u32| numbers.iter().position(|known| known == number);
        let known = match self.known(&task, &birds, stays) {
            Some(known) => known,
            None => {
                let mut wanted = Vec::from_iter(plan.wanted.iter().filter_map(position));
                if wanted.is_empty() && task.is_open && task.style.layout == Layout::Branch {
                    let known = numbers.iter().filter(|number| **number < STAND_INS);
                    wanted = known.take(FIRST).filter_map(position).collect();
                }
                let progress = |_: f32| is_wanted();
                let (size, style) = (task.size, &task.style);
                // At the end of the analysis, the birds move as little as possible.
                let before = stays.and_then(|(shown, _)| self.before(&task, &birds, shown));
                let near = match before {
                    Some(before) => arrange_near(&before, &birds, &wanted, size, style, &progress)?,
                    None => None,
                };
                let arrangement = match near {
                    Some(near) => near,
                    None => arrange_with(&birds, &wanted, size, style, &progress)?,
                };
                Arc::new(Known {
                    arrangement,
                    task,
                    first: None,
                })
            }
        };
        let arrangement = known.arrangement.clone();
        self.remember(number, known.clone());
        let mut found = arrangement;
        for place in &mut found.places {
            *place = place.in_row(&birds[place.bird], &found.setting.rows);
        }
        let mut found = found.titled(&plan.title, plan.size);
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
            place = by_hand(place, hand, found.size);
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
            let before = found.places.clone();
            found.look(&birds, at, &plan.style.aiming());
            // What a person has turned stays so.
            let turned = plan.hands.iter().filter(|(_, hand)| hand.stance.is_some());
            for bird in turned.filter_map(|(number, _)| position(number)) {
                let its = |place: &&mut Place| place.bird == bird;
                let old = before.iter().find(|place| place.bird == bird);
                if let Some((place, old)) = found.places.iter_mut().find(its).zip(old) {
                    *place = *old;
                }
            }
        }
        let mut found = Found {
            numbers,
            birds,
            arrangement: found,
            free: Vec::new(),
        };
        self.decorate(
            plan,
            number,
            stays.map(|(shown, _)| shown),
            known,
            &mut found,
        );
        let Found {
            numbers,
            arrangement,
            free,
            ..
        } = &mut found;
        let places = std::mem::take(&mut arrangement.places).into_iter();
        let is_free = |place: &Place| numbers[place.bird] >= STAND_INS;
        (*free, arrangement.places) = places.partition(is_free);
        let left_out = &mut arrangement.left_out;
        left_out.retain(|(bird, _)| numbers[*bird] < STAND_INS);
        Ok(found)
    }

    /// Adds the decorations of a plan to the picture `number`. While the birds stay where they are in the one that is shown,
    /// so do the decorations, and new ones find places beside them.
    fn decorate(
        &mut self,
        plan: &Plan,
        number: u64,
        shown: Option<u64>,
        known: Arc<Known>,
        found: &mut Found,
    ) {
        let pictures = &self.pictures;
        let is_known = |number: &u64| pictures.iter().any(|(known, _)| known == number);
        self.spots.retain(|number, _| is_known(number));
        if plan.decorations.is_empty() {
            return;
        }
        let before = shown.and_then(|shown| self.spots.get(&shown));
        // While a knob is turned, they wait for the last picture.
        let is_rough = self.rough.contains(&number);
        let is_title_below = plan.title.spot.is_below();
        let has_stayed = |before: &&Spots| {
            before.is_title_below == is_title_below && has_same_places(&before.beside, &known)
        };
        let stay = before.filter(|before| is_rough || has_stayed(before));
        let beside = stay.filter(|_| is_rough);
        let beside = beside.map_or(known, |before| before.beside.clone());
        let size = found.arrangement.size;
        let horizon = plan.sky.map(|scenery| scenery.end_of_sky(size));
        let is_in_sky = |(one, _): &&(Decorated, Hand)| one.what.origin().site == Site::Sky;
        // Beaker shows at least one of those that it has chosen.
        let chosen = plan.decorations.iter().filter(|(one, _)| one.is_optional);
        let needed = chosen
            .filter(|one| !is_in_sky(one))
            .map(|(one, _)| one.number);
        let needed = needed.take(1).next();
        let has_same_sky = stay.is_some_and(|before| before.horizon == horizon);
        let mut all = stay.map_or(BTreeMap::new(), |before| before.all.clone());
        if !has_same_sky {
            for (one, _) in plan.decorations.iter().filter(is_in_sky) {
                all.remove(&one.number);
            }
        }

        let mut decorations = Vec::from_iter(&plan.decorations);
        decorations.order_by_key(|(one, _)| !all.contains_key(&one.number));
        let of_birds = found.arrangement.places.clone();
        let mut layers = [Vec::new(), Vec::new()];
        for (one, hand) in decorations {
            let Some(Member { bird, .. }) = self.birds.get(&one.number) else {
                continue;
            };
            let index = found.birds.len();
            found.numbers.push(one.number);
            found.birds.push(bird.clone());
            let (birds, arrangement) = (&found.birds, &mut found.arrangement);
            let spot = all.entry(one.number);
            let spot =
                *spot.or_insert_with(|| decor::spot(one.what, index, birds, arrangement, horizon));
            let may_stay_away = one.is_optional && needed != Some(one.number);
            if may_stay_away && !spot.has_room && !hand.is_changed() {
                continue;
            }
            let place = Place {
                bird: index,
                ..spot.place
            };
            let place = by_hand(place, hand, arrangement.size);
            let is_in_front = one.is_in_front.unwrap_or_else(|| {
                let may_be = hand.is_changed() || spot.is_in_front;
                may_be && decor::may_be_in_front(one.what, &place, birds, arrangement)
            });
            arrangement.places.push(place);
            layers[usize::from(is_in_front)].push((hand.raised, place));
        }
        // As for birds, the one that was touched last is in front of the others.
        let [behind, in_front] = layers.map(|mut layer| {
            layer.order_by_key(|(raised, _)| *raised);
            layer.into_iter().map(|(_, place)| place)
        });
        found.arrangement.places = behind.chain(of_birds).chain(in_front).collect();
        self.spots.insert(
            number,
            Spots {
                beside,
                horizon,
                is_title_below,
                all,
            },
        );
    }

    /// The birds in the order of their places, with stand-ins in those that are still free. Whoever has a place in the
    /// picture that is `shown` keeps it, and new ones get the free places that suit them best.
    fn seated(
        &mut self,
        birds: Vec<u32>,
        places: usize,
        style: &mut Style,
        size: [u32; 2],
        shown: Option<&Known>,
    ) -> Vec<u32> {
        let chosen = style.layout.star().map(|star| birds[*star]);
        let shown = shown.filter(|Known { task, .. }| {
            let is_same = (task.size, task.birds.len()) == (size, places);
            task.is_open && is_same && without_star(&task.style) == without_star(style)
        });
        let mut seats = shown.map_or(Vec::new(), |shown| shown.task.birds.clone());
        if let Some(shown) = shown {
            let first = shown.first.as_deref().unwrap_or(shown);
            let has_place = |k: usize| {
                let mut all = first.arrangement.places.iter();
                all.any(|place| place.bird == k)
            };
            let successors = successors(&seats, &birds);
            for (k, seat) in seats.iter_mut().enumerate() {
                if *seat < STAND_INS && !birds.contains(seat) {
                    *seat = match (successors.get(seat), first.task.birds[k]) {
                        (Some(bird), _) if has_place(k) => *bird,
                        (_, before) if before >= STAND_INS => before,
                        _ => STAND_INS + (places + k) as u32,
                    };
                }
            }
            for number in &birds {
                if seats.contains(number) {
                    continue;
                }
                let bird = &self.birds[number].bird;
                let cost = |k: usize| {
                    let mut all = first.arrangement.places.iter();
                    let place = all.find(|place| place.bird == k)?;
                    let before = &self.birds.get(&first.task.birds[k])?.bird;
                    let new = in_place_of(before, bird, *place, style, false);
                    let smaller = 1.0 - new.size / place.size;
                    let looks = before.gaze.map(|gaze| place.direction(gaze));
                    let misfit = looks.map_or(0.0, |looks| style.aiming().misfit(bird, looks));
                    Some((misfit + SHRUNKEN * smaller * smaller, k))
                };
                let mut free = (0..seats.len()).filter(|&k| seats[k] >= STAND_INS);
                let best = free.clone().filter_map(cost);
                let best = best.min_by(|a, b| a.0.total_cmp(&b.0));
                // The seat of a bird that was left out has no place, so all are arranged once more.
                match best.map(|(_, k)| k).or(free.next()) {
                    Some(k) => seats[k] = *number,
                    None => seats.push(*number),
                }
            }
        } else {
            seats = birds;
        }
        let taken = seats.len() as u32;
        seats.extend((taken..places as u32).map(|k| STAND_INS + k));
        for seat in seats.iter().filter(|seat| **seat >= STAND_INS) {
            let stand_in = || made_up::stand_in((seat - STAND_INS) % SHAPES);
            let entry = self.birds.entry(*seat);
            entry.or_insert_with(|| Member::new(stand_in(), 0));
        }
        if let Some(star) = star_of(&mut style.layout) {
            let chosen = chosen.and_then(|bird| seats.iter().position(|seat| *seat == bird));
            // No stand-in is the bird in the middle.
            let first = || seats.iter().position(|seat| *seat < STAND_INS);
            *star = chosen.or_else(first);
        }
        seats
    }

    /// An arrangement for this task that is known, or can be made from the one of picture `stays`.
    fn known(&self, task: &Task, birds: &[Bird], stays: Option<(u64, bool)>) -> Option<Arc<Known>> {
        // What is on the screen comes before what was made for the same cutouts.
        let mut pictures = self.pictures.iter();
        let (stays, may_have_gaps) = stays.unzip();
        let shown = pictures.find(|(number, _)| Some(*number) == stays);
        let shown = shown.map(|(_, known)| known);
        if let Some(shown) = shown.filter(|shown| shown.task == *task) {
            return Some(shown.clone());
        }
        let from_shown = || {
            let shown = shown?;
            let gaps = gaps(&shown.task.birds, &task.birds)?;
            // Once all birds are there, they stay if every place has a bird that beaker would not leave out, and nobody hides
            // the face of another.
            let is_complete = shown.task.is_open && !task.is_open;
            let has_flaws = || {
                let wanted = task.wanted.iter();
                let place = |bird: &u32| task.birds.iter().position(|one| one == bird);
                let wanted = Vec::from_iter(wanted.filter_map(place));
                !left_out(birds, &wanted, task.size, &task.style).is_empty()
            };
            let may_move = may_have_gaps != Some(true);
            let has_gaps = !gaps.is_empty() && !shown.is_fine_without(&gaps);
            if may_move && (has_gaps || is_complete && has_flaws()) {
                return None;
            }
            let (first, mut arrangement) = self.changed(shown, &gaps, task, birds)?;
            if is_complete && may_move {
                uncover(birds, &mut arrangement.places);
                let hidden = hidden(birds, &arrangement.places).into_iter();
                if hidden.fold(0.0, f32::max) > HIDDEN {
                    return None;
                }
            }
            if first.task.is_open && !task.is_open {
                // The first bird decided about the size.
                arrangement = arrangement.fitted(birds, task.size);
            }
            let known = Known {
                task: task.clone(),
                arrangement,
                first: Some(first),
            };
            Some(known.into())
        };
        from_shown().or_else(|| {
            let mut all = self.pictures.iter().rev().map(|(_, known)| known);
            let is_it = |known: &&Arc<Known>| {
                known.task == *task && (stays.is_some() || known.first.is_none())
            };
            all.find(is_it).cloned()
        })
    }

    /// The arrangement in the shown picture, with the birds of a task and without those that have gone, whose places are `gaps`.
    /// Also returns the one from which it was made.
    fn changed(
        &self,
        shown: &Arc<Known>,
        gaps: &[usize],
        task: &Task,
        birds: &[Bird],
    ) -> Option<(Arc<Known>, Arrangement)> {
        // Always from the first one, because a bird would get smaller each time that somebody tries another photo of it.
        let first = shown.first.as_ref().unwrap_or(shown);
        let first = match gaps.is_empty() {
            true => first.clone(),
            false => first.without(gaps).into(),
        };
        let arrangement = self.with_others(&first, task, birds)?;
        Some((first, arrangement))
    }

    /// Where the birds were in picture `shown` while others were still to come, if all are there now.
    fn before(&self, task: &Task, birds: &[Bird], shown: u64) -> Option<Arrangement> {
        let mut pictures = self.pictures.iter();
        let (_, shown) = pictures.find(|(number, _)| *number == shown)?;
        if !shown.task.is_open || task.is_open {
            return None;
        }
        let gaps = gaps(&shown.task.birds, &task.birds)?;
        let (_, arrangement) = self.changed(shown, &gaps, task, birds)?;
        Some(arrangement)
    }

    fn remember(&mut self, number: u64, known: Arc<Known>) {
        self.pictures.retain(|(other, _)| *other != number);
        self.pictures.push_back((number, known));
        let is_too_much = |pictures: &VecDeque<(u64, Arc<Known>)>| {
            let all = pictures.iter().map(|(_, known)| Arc::as_ptr(known));
            pictures.len() > PICTURES || BTreeSet::from_iter(all).len() > ARRANGEMENTS
        };
        while is_too_much(&self.pictures) {
            self.pictures.pop_front();
        }
    }

    /// The same arrangement after some birds have come in the place of others. `None` if the others have to move, too.
    fn with_others(&self, known: &Known, task: &Task, birds: &[Bird]) -> Option<Arrangement> {
        let old = &known.task;
        // While birds are still to come, one of them gets the place in the middle even if nobody has chosen it.
        let has_same_style =
            old.style == task.style || old.is_open && without_star(&old.style) == task.style;
        let is_similar =
            old.birds.len() == task.birds.len() && has_same_style && old.size == task.size;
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
        let is_wanted = |k: &usize| task.wanted.contains(&task.birds[*k]);
        if arrangement.spare.iter().any(is_wanted) {
            return None;
        }
        // A bird that was left out has no place that another one could take. A stand-in needs none.
        let gets_place = |(k, _): &(usize, Flaw)| {
            let other = others.get(k).filter(|(_, new)| *new < STAND_INS);
            other.is_some() || is_wanted(k)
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
        if has_captions && old.names != task.names {
            return None;
        }
        let layout = &task.style.layout;
        let holds_on = !task.feet.is_empty();
        for place in &mut arrangement.places {
            let (k, old_place) = (place.bird, *place);
            if let Some((before, _)) = others.get(&k) {
                let (before, after) = (self.birds.get(before)?.on(layout), &birds[k]);
                let stands = has_captions || holds_on;
                // They were about the old bird.
                arrangement.reasons[k].clear();
                *place = in_place_of(before, after, *place, &task.style, stands);
                if !holds_on {
                    let (old, new) = (old_place.bounds(before), place.bounds(after));
                    place.at += into_picture(old, new, arrangement.size);
                }
            }
            if holds_on {
                let foot = |place: &Place, feet: &[Point]| place.frame().to_canvas(feet[k]);
                place.at += foot(&old_place, &old.feet) - foot(place, &task.feet);
            }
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
            Step::Backdrop => {
                if self.told_backdrop == Some((plan.paper, *view)) {
                    return Ok(Vec::new());
                }
                let Some(canvas) = self.canvas(plan.paper, *view, true)? else {
                    return Ok(Vec::new());
                };
                self.told_backdrop = Some((plan.paper, *view));
                Ok(vec![(Answer::Backdrop(*view), Some(canvas.into_raw()))])
            }
            Step::Arrange => {
                let found = found.as_ref().context("there is no arrangement")?;
                let shown = found.shown();
                #[cfg(any(test, target_arch = "wasm32"))]
                let centers = found.centers();
                let (numbers, birds, found) = (&found.numbers, &found.birds, &found.arrangement);
                let is_bird = |place: &Place| !birds[place.bird].is_decoration;
                let first = found.places.iter().position(is_bird);
                let decorations = found.places.iter().enumerate();
                let decorations = decorations.filter(|(_, place)| !is_bird(place));
                let decorations =
                    decorations.map(|(k, place)| (numbers[place.bird], Some(k) > first));
                let ground = finish(plan, &shown).ground;
                let places = found.places.iter().map(|place| Place {
                    bird: numbers[place.bird] as usize,
                    ..*place
                });
                let left_out = found.left_out.iter();
                let known = numbers.iter().zip(birds);
                let known =
                    known.filter(|(number, bird)| **number < STAND_INS && !bird.is_decoration);
                let plants = found.setting.boughs.iter();
                let arranged = Arranged {
                    number,
                    plants: plants.map(|plant| plant.decoration).collect(),
                    size: found.size,
                    places: places.collect(),
                    #[cfg(any(test, target_arch = "wasm32"))]
                    centers,
                    decorations: decorations.collect(),
                    order: known.map(|(number, _)| *number).collect(),
                    left_out: left_out
                        .map(|(bird, flaw)| (numbers[*bird], *flaw))
                        .collect(),
                    rows: found.setting.rows.clone(),
                    dials: found.setting.dials.clone(),
                    limits: found.setting.limits.clone(),
                    center: found.center,
                    ground,
                    is_on_picture: plan.paper.is_picture(),
                };
                Ok(vec![(Answer::Arranged(arranged.into()), None)])
            }
            Step::Below | Step::Above => {
                let is_above = matches!(step, Step::Above);
                let found = found.as_ref().context("there is no arrangement")?;
                let shown = found.shown();
                let (birds, free, found) = (&found.birds, &found.free, &found.arrangement);
                let setting = &found.setting;
                let is_empty = if is_above {
                    setting.mat.is_none() && setting.captions.is_empty()
                } else {
                    let has_any = setting.paper.is_some()
                        || !setting.wires.is_empty()
                        || !setting.boughs.is_empty();
                    !has_any && free.is_empty()
                };
                let layer = |size| Answer::Layer {
                    number,
                    is_above,
                    size,
                };
                if is_empty {
                    return Ok(vec![(layer([0; 2]), None)]);
                }
                let finish = finish(plan, &shown);
                let times = view[0] as f32 / found.size[0] as f32;
                let found = found.clone().scaled(times);
                let mut canvas = RgbaImage::new(view[0].max(1), view[1].max(1));
                if is_above {
                    found.setting.draw_above(&mut canvas, &finish);
                } else {
                    self.draw_below(&mut canvas, &found, &finish);
                    if !free.is_empty() {
                        let behind = self.canvas(plan.paper, canvas.dimensions().into(), true)?;
                        draw_free(
                            &mut canvas,
                            birds,
                            free,
                            times,
                            &found,
                            &finish,
                            behind.as_ref(),
                        );
                    }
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
                let (picture, full) = self.picture(plan, view, Some((number, false)), is_wanted)?;
                let answer = Answer::Whole {
                    number,
                    size: picture.dimensions().into(),
                    full,
                    is_rough: show.is_rough,
                    piece: self.piece.take(),
                    // A print has a paper of its own.
                    colors: match plan.print {
                        Some(_) => Vec::new(),
                        None => std::mem::take(&mut self.colors),
                    },
                    unused: std::mem::take(&mut self.unused),
                    ring: self.ring.take(),
                };
                Ok(vec![(answer, Some(premultiplied(picture)))])
            }
            Step::Cutout => {
                let bird = plan
                    .birds
                    .first()
                    .and_then(|bird| self.birds.get_key_value(bird));
                let (&number, Member { bird, version, .. }) = bird.context("there is no bird")?;
                if self.told.replace((number, *version)) == Some((number, *version)) {
                    return Ok(Vec::new());
                }
                let answer = Answer::Cutout {
                    bird: number,
                    area: bird.part(),
                    size: bird.pixels.dimensions().into(),
                };
                let pixels = RgbaImage::clone(&bird.pixels);
                Ok(vec![(answer, Some(premultiplied(pixels)))])
            }
        }
    }

    /// A canvas with the picture that is behind the birds, if there is one. What is decoded for it can be kept for others.
    fn canvas(&mut self, paper: Paper, size: [u32; 2], is_kept: bool) -> Result<Option<RgbaImage>> {
        if !paper.is_picture() {
            return Ok(None);
        }
        let suffices = |(known, most, _): &&(Paper, [u32; 2], Backdrop)| {
            *known == paper && most[0] >= size[0] && most[1] >= size[1]
        };
        if let Some((.., backdrop)) = self.backdrop.as_ref().filter(suffices) {
            return Ok(Some(backdrop.canvas(size)));
        }
        let backdrop = match paper {
            Paper::Picture(scenery) => {
                let file = self.sceneries.get(&scenery);
                let picture = file.and_then(|file| examples::picture(file));
                picture.map(|picture| scenery.backdrop(picture.into_rgb8()))
            }
            _ => {
                let own = self.own.as_ref();
                own.and_then(|(photo, own)| (paper == Paper::Photo(*photo)).then(|| own.clone()))
            }
        };
        let backdrop = backdrop.context("the background cannot be read")?;
        let canvas = backdrop.canvas(size);
        if is_kept {
            self.backdrop = Some((paper, size, backdrop.reduced(size)));
        }
        Ok(Some(canvas))
    }

    /// The texture of the bird that has waited longest for one that fits its place.
    fn sticker(&mut self, show: &Show) -> Option<Vec<Told>> {
        let found = show.found.as_ref()?;
        let (numbers, arrangement) = (&found.numbers, &found.arrangement);
        let times = show.view[0] as f32 / arrangement.size[0] as f32;
        let typical = found.typical()? * times;
        let edges = [show.plan.finish.border, show.plan.finish.shadow];
        let layout = &show.plan.style.layout;
        // Where a bird has several places, all of them show the picture for the largest.
        let mut largest = BTreeMap::new();
        for place in &arrangement.places {
            let size: &mut f32 = largest.entry(numbers[place.bird]).or_default();
            *size = size.max(place.size);
        }
        let stale = largest.into_iter().filter_map(|(number, size)| {
            let member = self.birds.get(&number)?;
            let new = Made {
                version: member.version,
                size: size * times,
                edges,
                is_tidy: !Arc::ptr_eq(&member.bird.pixels, &member.on(layout).pixels),
            };
            let is_fine = self.made.get(&number).is_some_and(|(old, _)| {
                let ratio = old.size / new.size;
                (old.version, old.edges, old.is_tidy) == (new.version, new.edges, new.is_tidy)
                    && (1.0 / STALE..STALE).contains(&ratio)
            });
            (!is_fine).then_some((self.made.contains_key(&number), number, new))
        });
        // Those without any come first.
        let (_, number, new) = stale.min_by_key(|(has_one, ..)| *has_one)?;
        let bird = self.birds.get(&number)?.on(layout);
        let place = Place::new(0, Point::default(), new.size.max(1.0));
        let sticker = Sticker::new(bird, &place, typical, &show.plan.finish);
        let picture = sticker.picture();
        let (width, height) = picture.dimensions();
        let [left, top] = sticker.corner.map(|side| side as f32);
        let area = [left, top, width as f32, height as f32].map(|side| side / place.size);
        let [left, top, across, down] = area;
        let area_of = Rect {
            left,
            top,
            right: left + across,
            bottom: top + down,
        };
        // So the others have their turn before it is made again.
        self.made.insert(number, (new, area_of));
        let answer = Answer::Sticker {
            bird: number,
            area,
            size: [width, height],
        };
        Some(vec![(answer, Some(premultiplied(picture)))])
    }

    /// The whole picture, as wide as `size`, and the size that it would have as a file.
    fn picture(
        &mut self,
        plan: &Plan,
        size: [u32; 2],
        stays: Option<(u64, bool)>,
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
        stays: Option<(u64, bool)>,
        is_wanted: &(dyn Fn() -> bool + Sync),
    ) -> Result<(Option<Scene>, RgbaImage, [u32; 2])> {
        if let Design::Pattern(pattern) = plan.design {
            let its = size.unwrap_or(plan.size);
            let mut picture = self.pattern(plan, pattern, its, is_wanted)?;
            if let Some(mut canvas) = self.canvas(plan.paper, its, size.is_some())? {
                imageops::overlay(&mut canvas, &picture, 0, 0);
                picture = canvas;
            }
            return Ok((None, picture, plan.size));
        }
        let found = self.arranged(plan, 0, stays, is_wanted)?;
        let finish = finish(plan, &found.shown());
        let (mut birds, free, found) = (found.birds, found.free, found.arrangement);
        let full = if plan.is_exact { plan.size } else { found.size };
        let wide = size.map_or(full[0], |size| size[0]);
        let times = wide as f32 / found.size[0] as f32;
        let mut found = found.scaled(times);
        found.size = size.unwrap_or(full);
        found.plant(&mut birds, |plant| self.cutout_of(plant));
        if plan.print.is_some() {
            return Ok((Some(Scene::of(&found, &birds)), RgbaImage::new(1, 1), full));
        }
        let on_picture = self.canvas(plan.paper, found.size, size.is_some())?;
        // In a file, nothing shows where birds are missing.
        let free = Some(free).filter(|free| size.is_some() && !free.is_empty());
        let behind = on_picture.clone().filter(|_| free.is_some());
        let canvas = on_picture.unwrap_or_else(|| found.canvas(&finish));
        let picture = found.picture_on(canvas, &birds, &finish, |canvas| {
            if let Some(free) = &free {
                draw_free(
                    canvas,
                    &birds,
                    free,
                    times,
                    &found,
                    &finish,
                    behind.as_ref(),
                );
            }
        });
        Ok((None, picture, full))
    }

    fn pattern(
        &mut self,
        plan: &Plan,
        pattern: Pattern,
        size: [u32; 2],
        is_wanted: &(dyn Fn() -> bool + Sync),
    ) -> Result<RgbaImage> {
        if pattern.is_from_photo() {
            let source = self.source(plan)?;
            self.unused = plan.birds[1..].to_vec();
            let is_wallpaper = pattern == Pattern::Tiles;
            // The piece stays the same if somebody chooses another symmetry.
            let choices = Choices {
                dials: Default::default(),
                ..plan.choices.clone()
            };
            let piece = source.piece(is_wallpaper, &choices);
            self.piece = Some(piece);
            let bird = plan.birds.first().and_then(|bird| self.birds.get(bird));
            self.colors = colors_for(bird.map(|member| &member.bird));
            let piece = piece.repeated(is_wallpaper, &plan.choices);
            return Ok(source.picture(&piece, size));
        }
        let (numbers, birds) = self.birds_of(plan);
        let puzzle = self.puzzle(plan);
        let mut searches = self.searches.iter();
        let search = searches.find(|(known, _)| Some(known) == puzzle.as_ref());
        let choices = Choices {
            repeat: search.map(|(_, search)| search.best()),
            ..plan.choices.clone()
        };
        let drawn = pattern.picture(&birds, size, &choices, &|_| is_wanted())?;
        // The paper suits the birds that are special, such as the large one of Bird of birds.
        let special = match &plan.choices.stars[..] {
            [] => &drawn.birds,
            stars => stars,
        };
        self.colors = colors_for(special.iter().map(|bird| &birds[*bird]));
        let unused = (0..numbers.len()).filter(|bird| !drawn.birds.contains(bird));
        self.unused = unused.map(|bird| numbers[bird]).collect();
        self.ring = drawn.ring;
        self.page.large = drawn.large;
        Ok(drawn.picture)
    }

    /// The photo of the bird from which a piece is cut, or the bird on a color.
    fn source(&mut self, plan: &Plan) -> Result<Source> {
        let bird = plan.birds.first().context("there are no birds")?;
        if plan.is_from_photo {
            let photo = self.photo.as_ref().filter(|photo| photo.bird == *bird);
            let photo = photo.context("the photo is not there")?;
            return Ok(Source::new(
                photo.layers.values().cloned().collect(),
                photo.head,
            ));
        }
        let member = self.birds.get(bird).context("there are no birds")?;
        let suiting = || ground::suiting(&[&member.bird]).first().copied();
        let color = match plan.choices.ground {
            Ground::Plain(color) => color,
            _ => suiting().unwrap_or(ground::PAPER),
        };
        let key = (*bird, member.version, color);
        let known = self.on_plain.take().filter(|(known, _)| *known == key);
        let source = known.map_or_else(
            || Source::on_plain(&member.bird, color),
            |(_, source)| source,
        );
        self.on_plain = Some((key, source.clone()));
        Ok(source)
    }

    /// A finished file and its size in pixels.
    fn file(
        &mut self,
        plan: &Plan,
        kind: Kind,
        is_wanted: &(dyn Fn() -> bool + Sync),
    ) -> Result<(Vec<u8>, [u32; 2])> {
        let (picture, printed) = self.finished(plan, is_wanted)?;
        let size = [picture.width(), picture.height()];
        if let (Kind::Svg, Some(printed)) = (kind, printed) {
            let svg = printed.svg().context("this print has no lines")?;
            return Ok((svg.into_bytes(), size));
        }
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

/// The place of a bird or a decoration after a person has changed it.
fn by_hand(place: Place, hand: &Hand, size: [u32; 2]) -> Place {
    let mut place = place;
    if let Some(at) = hand.at {
        place.at = Point::new(at.x * size[0] as f32, at.y * size[1] as f32);
    }
    place.size *= hand.grown;
    hand.stance.map_or(place, |stance| place.with(stance))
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

/// The bird in the middle, or the one that lends its shape, in a layout that has one.
fn star_of(layout: &mut Layout) -> Option<&mut Option<usize>> {
    match layout {
        Layout::Stare(star) | Layout::Shape(Shape::Bird(star)) => Some(star),
        _ => None,
    }
}

fn without_star(style: &Style) -> Style {
    let mut style = style.clone();
    star_of(&mut style.layout).map(Option::take);
    style
}

/// Shows the places that no bird has yet as pale birds. `free` is for an arrangement that was scaled `times` since then, and
/// `behind` is the picture behind the birds, if there is one.
fn draw_free(
    canvas: &mut RgbaImage,
    birds: &[Bird],
    free: &[Place],
    times: f32,
    found: &Arrangement,
    finish: &Finish,
    behind: Option<&RgbaImage>,
) {
    let on = match found.setting.paper {
        Some(_) => finish.paper.unwrap_or(ground::HEART),
        None => finish.ground.unwrap_or(ground::MAT),
    };
    let behind = behind.filter(|_| found.setting.paper.is_none());
    let ink = ground::ink(on);
    // It is not transparent, because one picture fades into the next.
    let faint = |on: [u8; 3]| {
        [0, 1, 2].map(|k| {
            let [on, ink] = [on, ink].map(|color| f32::from(color[k]));
            (on + FAINT * (ink - on)).round() as u8
        })
    };
    let color = faint(on);
    for place in free {
        let place = Place {
            at: place.at * times,
            size: place.size * times,
            ..*place
        };
        let mut sticker = Sticker::new(&birds[place.bird], &place, place.size, &Finish::PLAIN);
        let corner = sticker.corner;
        for (x, y, pixel) in sticker.pixels.enumerate_pixels_mut() {
            let [x, y] =
                [x as i32 + corner[0], y as i32 + corner[1]].map(|side| side.max(0) as u32);
            let on = behind.and_then(|behind| behind.get_pixel_checked(x, y));
            let [r, g, b] = on.map_or(color, |on| faint([on[0], on[1], on[2]]));
            pixel.0 = [r, g, b, pixel.0[3]];
        }
        sticker.put_on(canvas);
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
            Paper::Auto => plan.finish.ground.or_else(|| Some(ground::pale(shown))),
            Paper::Transparent => None,
            Paper::Color(color) => Some(color),
            Paper::Picture(scenery) => Some(scenery.origin().color),
            // The page knows its color.
            Paper::Photo(_) => plan.finish.ground,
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
    use beaker::collage::joints::Mark;
    use beaker::collage::print::Technique;
    use beaker::collage::{made_up, title};
    use beaker::species::Name;

    use super::super::{Choice, Hand, Kind as Design};
    use super::*;

    #[test]
    fn a_name_goes_with_the_bird_that_is_moved() {
        let mut studio = Studio::default();
        for (number, mut bird) in made_up::birds(8).into_iter().enumerate() {
            if number == 0 {
                // It is too small and left out.
                bird.unit /= 100.0;
            }
            bird.about.names = Some(Names {
                english: Some(format!("Bird {number}")),
                scientific: String::new(),
                ..Names::default()
            });
            studio.add(10 + number as u32, bird);
        }
        let mut choice = Choice::default();
        let seats = Vec::from_iter((10..18).map(|bird| (bird, bird)));
        let mut captions = |choice: &Choice| {
            let plan = choice.plan(Design::Guide, &seats, [600, 400]);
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

    #[test]
    fn a_newer_order_stops_the_search_for_how_birds_interlock() -> Result<()> {
        let birds = made_up::birds(4);
        let mut studio = Studio::default();
        for (number, bird) in (0..).zip(&birds) {
            studio.add(number, bird.clone());
        }
        let size = [150, 100];
        let show = |number: u64, count: u32| Order::Show {
            number,
            plan: Choice::default()
                .plan(
                    Design::Puzzle,
                    &[(0, 0), (1, 1), (2, 2)][..count as usize],
                    size,
                )
                .into(),
            view: size,
            is_rough: false,
            stays: None,
        };
        studio.take(show(1, 3));
        assert_eq!(studio.step(&|| true).map(|told| told.len()), Some(0));
        studio.take(show(2, 2));
        let told = std::iter::from_fn(|| studio.step(&|| true)).flatten();
        let told = Vec::from_iter(told.map(|(answer, picture)| (answer.number(), picture)));
        let [(Some(2), Some(picture))] = &told[..] else {
            panic!("{} answers", told.len());
        };
        // It is the same as without steps.
        let Order::Show { plan, .. } = show(2, 2) else {
            unreachable!();
        };
        let drawn = Pattern::Fit.picture(&birds[..2], size, &plan.choices, &|_| true)?;
        assert!(*picture == premultiplied(drawn.picture));
        // The file needs no search of its own.
        studio.take(Order::Save {
            number: 3,
            plan,
            kind: Kind::Png,
        });
        let told = studio.step(&|| true).unwrap();
        assert!(matches!(told[..], [(Answer::Saved(3, Ok(_)), _)]));
        Ok(())
    }

    #[test]
    fn a_pattern_says_which_color_suits_its_birds() {
        let mut studio = Studio::default();
        for (number, bird) in (0..).zip(made_up::birds(3)) {
            studio.add(number, bird);
        }
        let mut colors = |kind, print| {
            let mut choice = Choice::default();
            choice.recipe.print = print;
            choice.decided.stars.insert(Design::Mosaic, vec![1]);
            let plan = choice.plan(kind, &[(0, 0), (1, 1), (2, 2)], [300, 200]);
            studio.take(Order::Show {
                number: 1,
                plan: plan.into(),
                view: [150, 100],
                is_rough: false,
                stays: None,
            });
            let mut told = std::iter::from_fn(|| studio.step(&|| true)).flatten();
            let Some((Answer::Whole { colors, .. }, Some(picture))) = told.next() else {
                panic!("there is no picture");
            };
            (colors, [picture[0], picture[1], picture[2]])
        };
        let (suiting, corner) = colors(Design::Rosette, None);
        assert_eq!((suiting.len(), suiting[0]), (COLORS, corner));
        // The paper suits the large bird, whatever the small ones are.
        let large = colors_for([&made_up::birds(3)[1]]);
        assert_eq!(colors(Design::Mosaic, None).0, large);
        let print = Some(Technique::Cyanotype);
        assert!(colors(Design::Rosette, print).0.is_empty());
    }

    #[test]
    fn a_picture_is_behind_the_birds() {
        let mut studio = Studio::default();
        for (number, bird) in made_up::birds(4).into_iter().enumerate() {
            studio.add(number as u32, bird);
        }
        let mut choice = Choice::default();
        choice.recipe.paper = Paper::Picture(Scenery::Night);
        let seats = Vec::from_iter((0..4).map(|bird| (bird, bird)));
        let plan = |kind| choice.plan(kind, &seats, [600, 400]);
        // Without its file there is no collage, and no other background in its place.
        assert!(studio
            .file(&plan(Design::Page), Kind::Jpeg, &|| true)
            .is_err());
        studio.hang(Scenery::Night, Scenery::Night.file().to_vec());
        let mut show = |number| {
            studio.take(Order::Show {
                number,
                plan: plan(Design::Page).into(),
                view: [300, 200],
                is_rough: false,
                stays: None,
            });
            let told = std::iter::from_fn(|| studio.step(&|| true));
            let told = told.flatten().map(|(answer, _)| match answer {
                Answer::Backdrop(size) => {
                    assert_eq!(size, [300, 200]);
                    "backdrop"
                }
                Answer::Arranged(arranged) => {
                    assert!(arranged.is_on_picture);
                    assert_eq!(arranged.ground, Some(Scenery::Night.origin().color));
                    "birds"
                }
                _ => "",
            });
            Vec::from_iter(told.filter(|told| !told.is_empty()))
        };
        assert_eq!(show(1), ["backdrop", "birds"]);
        assert_eq!(show(2), ["birds"]);
        // The corners of the file are those of the picture, in a layout and in a pattern.
        let night = examples::picture(Scenery::Night.file()).unwrap();
        let night = Scenery::Night.backdrop(night.into_rgb8());
        for kind in [Design::Page, Design::Rosette] {
            let (file, size) = studio.file(&plan(kind), Kind::Png, &|| true).unwrap();
            let file = image::load_from_memory(&file).unwrap().into_rgb8();
            let canvas = night.canvas(size);
            for (x, y) in [(0, 0), (size[0] - 1, 0), (0, size[1] - 1)] {
                let [is, should] = [&file.get_pixel(x, y).0[..], &canvas.get_pixel(x, y).0[..3]];
                assert_eq!(is, should, "{kind:?}");
            }
        }
    }

    #[test]
    fn a_free_place_is_faint_everywhere_on_a_picture() {
        let picture = examples::picture(Scenery::Sunset.file()).unwrap();
        let picture = Scenery::Sunset
            .backdrop(picture.into_rgb8())
            .canvas([600, 400]);
        let birds = Vec::from_iter((0..6).map(made_up::stand_in));
        let style = Style::of(Layout::Packed);
        let found = beaker::collage::arrange(&birds, [600, 400], &style, &|_| true).unwrap();
        let finish = Finish {
            ground: Some(Scenery::Sunset.origin().color),
            ..Finish::on_picture()
        };
        let mut canvas = picture.clone();
        let behind = Some(&picture);
        draw_free(
            &mut canvas,
            &birds,
            &found.places,
            1.0,
            &found,
            &finish,
            behind,
        );
        let pairs = canvas.pixels().zip(picture.pixels());
        let by = pairs.map(|(now, before)| (0..3).map(|k| now[k].abs_diff(before[k])).max());
        let by = Vec::from_iter(by.flatten());
        assert!(by.iter().all(|by| *by <= 22), "{:?}", by.iter().max());
        let changed = by.iter().filter(|by| **by > 3).count();
        assert!(10 * changed > by.len(), "{changed} of {}", by.len());
    }

    #[test]
    fn a_name_that_changes_does_not_move_the_birds() {
        let mut studio = Studio::default();
        let named = |text: &str| {
            Some(Name {
                english: Some(text.into()),
                scientific: String::new(),
                probability: 1.0,
            })
        };
        for (number, mut bird) in made_up::birds(4).into_iter().enumerate() {
            bird.about.names = named("Goose").as_ref().map(Names::from);
            studio.add(number as u32, bird);
        }
        let mut plan = plan(Design::Guide, &[0, 1, 2, 3]);
        let mut found = |plan: &Plan, number, stays| {
            let found = studio.arranged(plan, number, stays, &|| true);
            let found = found.unwrap().arrangement;
            let captions = found.setting.captions.into_iter();
            (found.places, Vec::from_iter(captions.map(|one| one.text)))
        };
        let (places, before) = found(&plan, 1, None);
        assert_eq!(before, ["Goose"; 4]);
        plan.names = ["Goose", "Heron", "Goose", "Goose"].map(named).to_vec();
        let (now, mut captions) = found(&plan, 2, Some((1, true)));
        captions.sort();
        assert_eq!(captions, ["Goose", "Goose", "Goose", "Heron"]);
        assert_eq!(now, places);
        // Without a name, there is nothing below it.
        plan.names[1] = None;
        assert_eq!(found(&plan, 3, Some((2, true))).1, ["Goose"; 3]);
    }

    /// One design for each knob, then one knob for each design. The scene and the piece cut
    /// from a photo have their own controls on the page, so the GUI tests exercise them there.
    #[test]
    fn knobs_change_the_picture_already_on_the_page() {
        use crate::collage::{Knob, Looks, Recipe};
        use crate::view::collages::knobs;

        let mut studio = studio(6);
        let seats = Vec::from_iter((0..6).map(|k| (k, k)));
        let names = seats.iter().map(|(k, _)| {
            let species = if k % 2 == 0 {
                "Troglodytes troglodytes"
            } else {
                "Haliaeetus albicilla"
            };
            Some(Name {
                english: None,
                scientific: species.into(),
                probability: 1.0,
            })
        });
        let names = Vec::from_iter(names);
        let mut inert = Vec::new();
        let mut checked = BTreeSet::new();
        let mut check = |kind, knob| {
            if !checked.insert((kind, knob)) {
                return;
            }
            let mut choice = Choice::default();
            let recipe = &mut choice.recipe;
            recipe.kind = Some(kind);
            recipe.is_cut_out = true;
            recipe.paper = Paper::Color([230, 230, 230]);
            recipe.tune(kind).looks = Some(Looks::Middle);
            if matches!(knob, Knob::Coarse | Knob::Inks) {
                recipe.print = Some(Technique::Inks);
            }
            assert!(recipe.turns(knob, kind));
            let size = [300, 200];
            let [least, most, _] = knob.range(kind);
            let mut show = |value, stays| {
                choice.recipe.turn(knob, kind, Some(value));
                let mut plan = choice.plan(kind, &seats, size);
                plan.names.clone_from(&names);
                studio.picture(&plan, size, stays, &|| true).unwrap().0
            };
            let first = show(least, None);
            if first == show(most, Some((0, false))) {
                inert.push((kind, knob));
            }
        };
        let mut recipe = Recipe::default();
        for knob in knobs() {
            if recipe.turns(knob, Design::Scene) || matches!(knob, Knob::Piece | Knob::Angle) {
                continue;
            }
            recipe.print = matches!(knob, Knob::Coarse | Knob::Inks).then_some(Technique::Inks);
            let kind = Design::ALL
                .into_iter()
                .find(|kind| recipe.turns(knob, *kind))
                .unwrap();
            check(kind, knob);
        }
        let recipe = Recipe::default();
        for kind in Design::ALL.into_iter().filter(|kind| !kind.has_ground()) {
            let preferred = [Knob::Own(Dial::Sizes), Knob::Copies, Knob::Space];
            let knob = preferred
                .into_iter()
                .chain(knobs())
                .find(|knob| recipe.turns(*knob, kind))
                .unwrap();
            check(kind, knob);
        }
        assert!(inert.is_empty(), "These knobs change nothing: {inert:?}");
    }

    /// The page of the website may have no tables of the species, and then its birds don't bring their sizes.
    #[test]
    fn birds_are_as_large_as_the_species_in_the_plan() {
        let mut studio = Studio::default();
        let bird = made_up::birds(1).remove(0);
        (0..4).for_each(|number| studio.add(number, bird.clone()));
        let mut plan = plan(Design::Circle, &[0, 1, 2, 3]);
        plan.style.dials = [(Dial::Sizes, 1.0)].into_iter().collect();
        let [wren, eagle] = ["Troglodytes troglodytes", "Haliaeetus albicilla"];
        for species in [[wren, eagle, wren, eagle], [eagle, wren, wren, eagle]] {
            let named = |scientific: &str| {
                Some(Name {
                    english: None,
                    scientific: scientific.into(),
                    probability: 1.0,
                })
            };
            plan.names = species.map(named).to_vec();
            let places = places(&mut studio, &plan, false);
            let of_species = |wanted: &str| {
                let its = places
                    .iter()
                    .filter(|(bird, _)| species[**bird as usize] == wanted);
                Vec::from_iter(its.map(|(_, place)| place.size))
            };
            let largest = of_species(wren).into_iter().fold(0.0, f32::max);
            let least = of_species(eagle).into_iter().fold(f32::MAX, f32::min);
            assert_eq!(places.len(), 4);
            assert!(largest < least, "{species:?}: {largest} {least}");
        }
    }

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

    /// The next picture. The birds stay where they are in the last one, or not.
    fn arranged(studio: &mut Studio, plan: &Plan, stays: bool) -> Found {
        let last = studio.pictures.back().map_or(0, |(number, _)| *number);
        let stays = stays.then_some((last, !plan.hands.is_empty()));
        studio.arranged(plan, last + 1, stays, &|| true).unwrap()
    }

    /// Where birds are, by their numbers.
    fn places(studio: &mut Studio, plan: &Plan, stays: bool) -> BTreeMap<u32, Place> {
        by_number(arranged(studio, plan, stays))
    }

    fn by_number(found: Found) -> BTreeMap<u32, Place> {
        let places = found.arrangement.places.into_iter();
        let number = |place: &Place| found.numbers[place.bird];
        places.map(|place| (number(&place), place)).collect()
    }

    /// Every design in which birds can come without moving the others.
    fn open_designs() -> impl Iterator<Item = Design> {
        let recipe = super::super::Recipe::default();
        Design::ALL
            .into_iter()
            .filter(move |design| recipe.places(*design, 12) > 0)
            // It shows only some of its birds.
            .filter(|design| *design != Design::Branch)
    }

    #[test]
    fn a_cutout_centered_on_an_oval_does_not_count_as_a_move() {
        let mut studio = Studio::default();
        studio.add(0, made_up::disc(100.0));
        let plan = plan(Design::Page, &[0]);
        let mut found = arranged(&mut studio, &plan, false);
        let before = found.centers()[&0];
        let bird = made_up::birds(1).pop().unwrap();
        let place = &mut found.arrangement.places[0];
        *place = in_place_of(&found.birds[0], &bird, *place, &plan.style, false);
        found.birds[0] = bird;
        let after = found.centers()[&0];
        for (now, old) in after.into_iter().zip(before) {
            assert!((now - old).abs() < 0.0001, "{after:?} after {before:?}");
        }
    }

    #[test]
    fn birds_take_free_places_and_nothing_else_moves() {
        assert!(open_designs().count() > 8);
        let mut settled = 0;
        for design in open_designs() {
            let mut studio = studio(12);
            let mut before = BTreeMap::new();
            // Some come together, and the list can have any order.
            for there in [&[4][..], &[4, 0], &[4, 7, 2, 0], &[0, 2, 4, 7, 9, 1, 3]] {
                let plan = Plan {
                    places: 12,
                    ..plan(design, there)
                };
                let last = studio.pictures.back().map_or(0, |(number, _)| *number);
                let stays = Some((last, false));
                let found = studio.arranged(&plan, last + 1, stays, &|| true).unwrap();
                assert!(found.free.len() >= 12 - there.len(), "{design:?}");
                let now = by_number(found);
                assert_eq!(now.len(), there.len(), "{design:?}");
                assert_stay(&before, &now, design);
                before = now;
            }
            let open = Some((studio.pictures.back().unwrap().0, false));
            // Who moves a bird before all are there keeps the others where they are.
            let order = studio.pictures.back().unwrap().1.task.birds.iter();
            let order = Vec::from_iter(order.copied().filter(|number| *number < STAND_INS));
            let mut own = plan(design, &order);
            own.hands = vec![(
                4,
                Hand {
                    grown: 1.1,
                    ..Hand::default()
                },
            )];
            let kept = places(&mut studio, &own, true);
            assert_eq!(kept.len(), before.len());
            before.remove(&4);
            assert_stay(&before, &kept, design);
            // Once all are there, they fill the picture, and move no farther than they have to, except in rows.
            let all = plan(design, &order);
            let shown = studio.pictures.iter();
            let mut shown = shown.filter(|(number, _)| Some(*number) == open.map(|(open, _)| open));
            let before = on_canvas(&shown.next().unwrap().1);
            let end = studio.arranged(&all, 100, open, &|| true).unwrap();
            let now = on_canvas(&studio.pictures.back().unwrap().1);
            let away = now.iter().map(|(bird, now)| {
                let before = before[bird];
                (now.at - before.at).length() / before.size
            });
            let away = median(away).unwrap();
            if away < 2.0 {
                settled += 1;
            } else {
                let anew = places(&mut self::studio(12), &all, false);
                assert_eq!(by_number(end), anew, "{design:?}");
            }
        }
        assert!(settled > 5, "{settled}");
    }

    /// Where the birds of an arrangement are on a canvas that is 1 wide, by their numbers.
    fn on_canvas(known: &Known) -> BTreeMap<u32, Place> {
        let Known {
            task, arrangement, ..
        } = known;
        let times = 1.0 / arrangement.size[0] as f32;
        let place = |place: &Place| {
            let (at, size) = (place.at * times, place.size * times);
            (task.birds[place.bird], Place { at, size, ..*place })
        };
        arrangement.places.iter().map(place).collect()
    }

    #[test]
    fn birds_that_fill_all_places_stay_unless_one_hides_the_face_of_another() {
        let mut stays = [0; 2];
        for design in open_designs() {
            let mut studio = studio(9);
            let birds = Vec::from_iter(0..9);
            let mut before = None;
            for count in 1..=9 {
                let plan = Plan {
                    places: 9,
                    ..plan(design, &birds[..count])
                };
                before = Some(arranged(&mut studio, &plan, true));
            }
            let before = before.unwrap();
            let now = arranged(&mut studio, &plan(design, &birds), true);
            let is_free = |found: &Found| {
                let its = found
                    .numbers
                    .iter()
                    .map(|number| &studio.birds[number].bird);
                let its = Vec::from_iter(its.cloned());
                let mut places = found.arrangement.places.clone();
                uncover(&its, &mut places);
                let mut hidden = hidden(&its, &places).into_iter();
                hidden.all(|hidden| hidden <= HIDDEN)
            };
            assert!(is_free(&now), "{design:?}");
            let at = |found: Found| {
                let width = found.arrangement.size[0] as f32;
                let places = by_number(found).into_iter();
                let at = places.map(|(bird, place)| (bird, place.at * (1.0 / width)));
                Vec::from_iter(at)
            };
            let was_free = is_free(&before);
            let [before, now] = [before, now].map(at);
            let mut pairs = before.iter().zip(&now);
            let has_moved = pairs.any(|(before, now)| (before.1 - now.1).length() > 0.01);
            assert_eq!(has_moved, !was_free, "{design:?}");
            stays[usize::from(was_free)] += 1;
        }
        assert!(stays[1] > 0, "{stays:?}");
    }

    /// The birds have the same places, but these can be others in the list.
    fn assert_stay(before: &BTreeMap<u32, Place>, now: &BTreeMap<u32, Place>, design: Design) {
        let place = |place: &Place| Place { bird: 0, ..*place };
        for (bird, before) in before {
            assert_eq!(now.get(bird).map(place), Some(place(before)), "{design:?}");
        }
    }

    #[test]
    fn a_bird_that_comes_for_another_one_does_not_move_the_others() {
        for design in [
            Design::Page,
            Design::Circle,
            Design::Wires,
            Design::Branch,
            Design::Group,
        ] {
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
            // On a branch, the other one can get the same place as the one before it.
            let is_new = others(&new) != others(&after);
            assert!(is_new || design == Design::Branch, "{design:?}");
        }
    }

    #[test]
    fn a_bird_that_comes_for_another_one_is_not_cut_off_by_the_edge() {
        let mut studio = studio(9);
        let birds = [0, 1, 2, 3, 4, 5];
        for (seat, bird) in (0..6).flat_map(|seat| (6..9).map(move |bird| (seat, bird))) {
            arranged(&mut studio, &plan(Design::Page, &birds), true);
            let mut others = birds;
            others[seat] = bird;
            let found = arranged(&mut studio, &plan(Design::Page, &others), true);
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
        let mut studio = studio(8);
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
        let mut fewer = plan.clone();
        fewer.birds = vec![0, 2, 3, 4, 7];
        // What was arranged by hand stays, also around a gap and with another bird.
        let left = places(&mut studio, &fewer, true);
        assert!(left.keys().eq(&fewer.birds));
        for number in [0, 2, 3, 4] {
            let bird = left[&number].bird;
            assert_eq!(
                left[&number],
                Place {
                    bird,
                    ..after[&number]
                }
            );
        }
        // Otherwise there are no gaps.
        plan.hands.clear();
        places(&mut studio, &plan, true);
        fewer.birds = vec![0, 2, 3, 4];
        fewer.hands.clear();
        let others = places(&mut studio, &fewer, true);
        assert!([0, 2, 4]
            .iter()
            .any(|bird| others[bird].at != before[bird].at));
    }

    #[test]
    fn birds_hold_on_to_their_branch() {
        let mut studio = studio(9);
        let held = |studio: &mut Studio, birds: &[u32]| {
            let found = arranged(studio, &plan(Design::Branch, birds), true);
            let places = found.arrangement.places.iter();
            let held = places.map(|place| {
                let number = found.numbers[place.bird];
                let (_, foot) = studio.birds[&number].sitting();
                (number, place.frame().to_canvas(*foot))
            });
            BTreeMap::from_iter(held)
        };
        let is_same = |a: Point, b: Point| (a - b).length() < 0.1;
        let before = held(&mut studio, &[0, 1, 2, 3]);
        // Another photo.
        let after = held(&mut studio, &[0, 1, 8, 3]);
        assert!(is_same(before[&2], after[&8]), "{before:?} {after:?}");
        assert!(is_same(before[&0], after[&0]));
        // Its feet are somewhere else than beaker thought.
        let member = studio.birds.get_mut(&0).unwrap();
        let foot = Mark {
            at: member.bird.middle,
            seen: 1.0,
            sure: 1.0,
        };
        member.bird.about.joints = Some(Joints {
            legs: [[foot; 3]; 2],
            ..Joints::default()
        });
        let old = member.sitting.take().unwrap().1;
        assert!(!is_same(old, member.sitting().1));
        let after = held(&mut studio, &[0, 1, 2, 3]);
        assert!(is_same(before[&0], after[&0]), "{before:?} {after:?}");
        // The others stay when one is taken out.
        let after = held(&mut studio, &[0, 1, 3]);
        assert!(after.iter().all(|(bird, at)| is_same(before[bird], *at)));
        assert_eq!(after.len(), 3);
    }

    #[test]
    fn birds_that_join_on_a_branch_take_the_free_places() {
        let mut studio = studio(12);
        let (mut before, mut room) = (BTreeMap::new(), 0);
        for there in [&[4][..], &[4, 0], &[4, 7, 2, 0], &[0, 2, 4, 7, 9, 1, 3]] {
            let plan = Plan {
                places: 12,
                ..plan(Design::Branch, there)
            };
            let last = studio.pictures.back().map_or(0, |(number, _)| *number);
            let stays = Some((last, false));
            let found = studio.arranged(&plan, last + 1, stays, &|| true).unwrap();
            let free = found.free.len();
            let now = by_number(found);
            assert!((2..=4).contains(&(now.len() + free)));
            assert!(before.is_empty() || now.len() + free == room);
            assert!(now.len() == there.len() || free == 0);
            assert_stay(&before, &now, Design::Branch);
            (before, room) = (now.clone(), now.len() + free);
        }
    }

    #[test]
    fn plants_are_below_the_birds_at_first_as_small_pictures() {
        // Without the painting, for which this studio has no file.
        let on_plain = |birds: &[u32]| Plan {
            paper: Paper::Auto,
            ..plan(Design::Branch, birds)
        };
        let mut studio = studio(3);
        let mut number = 0;
        let mut below = |studio: &mut Studio| {
            number += 1;
            studio.take(Order::Show {
                number,
                plan: on_plain(&[0, 1, 2]).into(),
                view: [300, 200],
                is_rough: false,
                stays: None,
            });
            let told = std::iter::from_fn(|| studio.step(&|| true)).flatten();
            let (mut plants, mut below) = (Vec::new(), None);
            for (answer, picture) in told {
                match answer {
                    Answer::Arranged(arranged) => plants = arranged.plants,
                    Answer::Layer {
                        is_above: false, ..
                    } => below = picture,
                    _ => {}
                }
            }
            (plants, below.expect("plants are below the birds"))
        };
        let has_any = |picture: &[u8]| picture.iter().any(|byte| *byte > 0);
        let (plants, nothing) = below(&mut studio);
        assert!(!plants.is_empty() && !has_any(&nothing));
        studio.plant(None, decor::PREVIEWS);
        let (_, small) = below(&mut studio);
        assert!(has_any(&small));
        for plant in &plants {
            studio.plant(Some(*plant), plant.file());
        }
        let (again, large) = below(&mut studio);
        assert_eq!(again, plants);
        assert!(has_any(&large) && large != small);
        // A file has them, too.
        let plan = on_plain(&[0, 1, 2]);
        let file = |studio: &mut Studio| {
            let (_, picture, _) = studio.unprinted(&plan, None, None, &|| true).unwrap();
            picture
        };
        assert!(file(&mut studio) != file(&mut self::studio(3)));
    }

    #[test]
    fn decorations_stay_as_long_as_the_birds_and_have_layers() {
        let mut studio = studio(6);
        let mut plan = plan(Design::Page, &[0, 1, 2, 3, 4, 5]);
        let where_all_are = |studio: &mut Studio, plan: &Plan| {
            let places = places(studio, plan, true).into_iter();
            BTreeMap::from_iter(places.map(|(number, place)| (number, place.at)))
        };
        let mut all = where_all_are(&mut studio, &plan);
        for (number, what) in [(20, Decoration::Moon), (21, Decoration::Reeds)] {
            studio.lend(number, what, what.file());
            let is_in_front = None;
            let one = Decorated {
                what,
                number,
                is_optional: false,
                is_in_front,
            };
            plan.decorations.push((one, Hand::default()));
            let now = where_all_are(&mut studio, &plan);
            all.insert(number, now[&number]);
            assert_eq!(now, all, "{what:?}");
        }
        // A bird is moved.
        let hand = Hand {
            at: Some(Point::new(0.25, 0.5)),
            ..Hand::default()
        };
        plan.hands = vec![(3, hand)];
        let now = where_all_are(&mut studio, &plan);
        assert!(now[&3] != all[&3]);
        all.insert(3, now[&3]);
        assert_eq!(now, all);
        // Only the moon depends on where the sky ends.
        plan.sky = Some(Scenery::Night);
        let now = where_all_are(&mut studio, &plan);
        let horizon = Scenery::Night.end_of_sky(plan.size);
        assert!(now[&20].y < horizon, "{now:?}");
        all.insert(20, now[&20]);
        assert_eq!(now, all);
        // The reeds go behind all birds and in front of them.
        for is_in_front in [false, true] {
            plan.decorations[1].0.is_in_front = Some(is_in_front);
            let found = arranged(&mut studio, &plan, true);
            let mut order = found.arrangement.places.iter();
            let place = order.position(|place| found.numbers[place.bird] == 21);
            assert_eq!(place, Some(if is_in_front { 7 } else { 1 }));
        }
        // A title needs the room in which they stood.
        plan.title.text = "Herons".into();
        let above = where_all_are(&mut studio, &plan);
        plan.title.spot = title::Spot::Bottom;
        let below = where_all_are(&mut studio, &plan);
        assert_ne!(above[&21], below[&21]);
    }

    #[test]
    fn the_bird_in_the_middle_stays_there_when_another_one_is_taken_out() {
        let mut studio = studio(7);
        let mut choice = Choice {
            stars: vec![5],
            ..Choice::default()
        };
        choice.hand(4).at = Some(Point::new(0.2, 0.2));
        let mut plan = |birds: &[u32]| {
            let seats = Vec::from_iter(birds.iter().map(|bird| (*bird, *bird)));
            choice.recipe.kind = Some(Design::Star);
            choice.plan(Design::Star, &seats, [600, 400])
        };
        let all = plan(&[0, 1, 2, 3, 4, 5, 6]);
        let fewer = plan(&[0, 2, 3, 4, 5, 6]);
        assert!(all.is_like(&fewer));
        let before = places(&mut studio, &all, true);
        let after = places(&mut studio, &fewer, true);
        assert_eq!(after.len(), before.len() - 1);
        assert!(after
            .iter()
            .all(|(bird, place)| before[bird].at == place.at));
    }

    /// While the next picture is made, a person can move a bird in the one that is shown.
    #[test]
    fn birds_stay_where_they_are_on_the_screen() {
        let mut studio = studio(6);
        let plan = plan(Design::Page, &[0, 1, 2, 3, 4, 5]);
        let at = |found: Found| found.arrangement.places;
        let shown = at(studio.arranged(&plan, 1, None, &|| true).unwrap());
        for (number, bird) in (0..).zip(made_up::birds(7).into_iter().skip(1)) {
            studio.add(number, bird);
        }
        let next = at(studio.arranged(&plan, 2, None, &|| true).unwrap());
        assert_ne!(shown, next);
        let mut places = |number: u64, stays: Option<u64>| {
            let stays = stays.map(|number| (number, false));
            at(studio.arranged(&plan, number, stays, &|| true).unwrap())
        };
        assert_eq!(places(3, Some(1)), shown);
        assert_eq!(places(4, Some(3)), shown);
        assert_eq!(places(5, None), next);
    }

    #[test]
    fn a_knob_that_turns_does_not_push_out_what_undo_needs() {
        let mut studio = studio(6);
        let all = plan(Design::Page, &[0, 1, 2, 3, 4, 5]);
        let mut fewer = plan(Design::Page, &[0, 1, 2, 3, 5]);
        fewer.hands = vec![(3, Hand::default())];
        arranged(&mut studio, &all, false);
        let before = places(&mut studio, &fewer, true);
        for number in 3..40 {
            let mut plan = fewer.clone();
            plan.style.spacing = 0.002 * number as f32;
            studio.take(Order::Show {
                number,
                plan: plan.into(),
                view: [30, 20],
                is_rough: true,
                stays: Some((number - 1, true)),
            });
            while studio.step(&|| true).is_some() {}
        }
        let found = studio.arranged(&fewer, 40, Some((2, true)), &|| true);
        for place in found.unwrap().arrangement.places {
            assert_eq!(before[&fewer.birds[place.bird]], place);
        }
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
                ..Names::default()
            });
            studio.add(number, round);
        }
        let mut plan = plan(Design::Guide, &numbers);
        plan.size = [600, 900];
        let places = |studio: &mut Studio, stays: bool| {
            let found = arranged(studio, &plan, stays);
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
        let round = places(&mut studio, false);
        for (number, mut bird) in made_up::birds(5).into_iter().enumerate() {
            bird.about.names = studio.birds[&(number as u32)].bird.about.names.clone();
            studio.add(number as u32, bird);
        }
        // They stay while others are cut out, and have places of their own in the end.
        assert_eq!(places(&mut studio, true).size, round.size);
        let last = places(&mut studio, false);
        studio.pictures.clear();
        assert_eq!(places(&mut studio, false), last);
    }
}
