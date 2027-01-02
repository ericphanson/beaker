//! Everything slow, away from the thread that draws. `native` leaves it to `hands`, which are threads, and `web` to workers of the
//! browser, behind the same few functions. Results come back as `News` through one channel, and work that takes long stops when its
//! `Handle` is dropped.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;

use anyhow::{ensure, Result};
use beaker::animation::scene::Stage;
use beaker::collage::joints::Joints;
use beaker::collage::Rect;
use beaker::colors::to_srgb;
use beaker::geometry::{BBox, PixelRect};
use beaker::models::Role;
use beaker::overlay::{resized, shrunk};
use beaker::photo::{Found, Glance, Photo, Source};
use beaker::record::Record;
use beaker::session::Device;
use beaker::species;
use beaker::watch::Event;
use egui::ColorImage;
use image::codecs::jpeg::JpegEncoder;
use image::RgbImage;
use serde::{Deserialize, Serialize};

use crate::collage::cutouts::{Cut, Cutout, NoCutout};
use crate::collage::{Closeness, Detail};
use crate::kept::Line;
use crate::outline::Traced;
use crate::save::{Plan, Shot};

pub mod cuts;
#[cfg(not(target_arch = "wasm32"))]
pub mod hands;
#[cfg(not(target_arch = "wasm32"))]
mod native;
#[cfg(target_arch = "wasm32")]
pub mod web;

use cuts::{Survey, Told};
#[cfg(not(target_arch = "wasm32"))]
use native::model_name;
#[cfg(target_arch = "wasm32")]
use web::model_name;

#[cfg(not(target_arch = "wasm32"))]
pub use native::*;
#[cfg(target_arch = "wasm32")]
pub use web::{
    analyze, ask, can_pick_folders, excerpt, fetch, give, is_costly, is_fast, keep, look_ahead,
    make_tiles, missing, open, own, program, read, remove_own, save, start_anew, stop_fetching,
    Cutting, Full, Handle, Queue, ADDS, ASKS, HAS_EXAMPLES,
};

pub enum News {
    /// What beaker is doing before and while it analyzes photos.
    Doing(Event),
    /// This model was downloaded ahead, or was here.
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    Here(Role),
    /// No more models are downloaded ahead, for this reason if there is one.
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    Fetched(Result<(), String>),
    /// The photos in what was opened. The next news is `Known`.
    Found(Arc<Found>),
    Known(Known),
    /// What the beginning of some files says about their photos.
    Glanced(Vec<(usize, Glance)>),
    /// A photo was decoded and is analyzed next. Its record has no birds yet.
    Read(usize, Record),
    Analyzed(usize, Result<Record, String>),
    /// Why birds get no names. They are still found.
    Nameless(String),
    /// All photos are analyzed or the work was stopped, or this is why it cannot go on.
    Ended(Result<(), String>),
    Tile(Want, Result<ColorImage, String>),
    Full(usize, Result<Arc<Full>, String>),
    /// A part of a photo at 100%, for `Full::close`.
    #[cfg(target_arch = "wasm32")]
    Block(usize, [u32; 2], ColorImage),
    /// How many files are saved.
    Saving(Event),
    Saved(Result<Saved, String>),
    /// The files went through the share sheet of a phone.
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    Shared,
    /// The changes could not be written, or no dialog could be shown.
    Trouble(String),
    /// A bird for a collage, by its number. First it can be a round piece of its photo.
    Cut(u32, Result<Box<Cutout>, NoCutout>),
    /// The outline and the bones of a bird on the page of its photo, by its number.
    Traced(u32, Result<Traced, String>),
    /// The joints of a bird that is cut out, in fractions of the photo's width, if beaker finds them.
    Joints(u32, Option<Box<Joints>>),
    /// Where the sky, the water and the ground are in a photo.
    Surveyed(Survey, Result<Stage, String>),
    /// The model that cuts out birds is being downloaded or opened.
    Cutting(Event),
    /// A part of the photo of a bird, by its number, or why it cannot be read.
    Excerpt(u32, Closeness, Result<Detail, String>),
    /// The name of a file that `give` has written, or why it has not.
    Given(Result<String, String>),
}

/// Parts of the photo of a bird, by its number. Each comes with its area in widths of the photo, and how many pixels per
/// width of the photo it needs at most.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Excerpt {
    pub bird: u32,
    pub path: PathBuf,
    pub parts: Vec<(Closeness, Rect, f32)>,
}

impl News {
    /// An answer about the bird with this number.
    pub fn told(number: u32, told: Told) -> Self {
        match told {
            Told::Cutout(cutout) => Self::Cut(number, cutout),
            Told::Traced(traced) => Self::Traced(number, traced),
            Told::Joints(joints) => Self::Joints(number, joints),
        }
    }
}

/// What earlier sessions left behind about the photos.
#[derive(Default)]
pub struct Known {
    pub records: Vec<(usize, Record)>,
    /// The photos among them whose birds get other names, because these were made with other options.
    pub outdated: HashSet<usize>,
    /// The owner's stars in XMP files.
    pub stars: Vec<(usize, Option<u8>)>,
    pub diary: HashMap<PathBuf, crate::kept::Entry>,
}

/// How much of the web workers' program the website has downloaded. Nothing is analyzed before it is there.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Program {
    /// In bytes. Both are 0 if that is not known.
    pub done: u64,
    pub total: u64,
    /// Whether no data has arrived for some seconds.
    pub is_stuck: bool,
    /// Why the last download failed. The page tries again automatically.
    pub problem: Option<String>,
}

impl Program {
    /// `Beaker 0.7 of 1.5 MB`, for a button
    pub fn text(&self) -> String {
        match self {
            Program {
                problem: Some(_), ..
            } => "Loading failed".into(),
            Program { is_stuck: true, .. } => "Waiting for data".into(),
            Program { total: 0, .. } => "Loading beaker".into(),
            _ => format!("Beaker {}", self.numbers()),
        }
    }

    /// `0.7 of 1.5 MB`, or nothing if that is not known
    pub fn numbers(&self) -> String {
        let [done, all] = [self.done, self.total].map(|bytes| bytes as f64 / 1e6);
        match self.total {
            0 => String::new(),
            _ => format!("{done:.1} of {all:.1} MB"),
        }
    }

    pub fn share(&self) -> f32 {
        self.done as f32 / self.total.max(1) as f32
    }
}

impl Options {
    /// The models that this needs.
    pub fn roles(&self) -> Vec<Role> {
        let mut roles = vec![Role::Detect];
        roles.extend(self.names.then_some(Role::Identify));
        roles.extend(self.quality.then_some(Role::Quality));
        roles
    }
}

/// The files of a model. The detector has two more, for bones and for water and ground. They are never shown as models of their
/// own.
pub fn files(role: Role) -> impl Iterator<Item = Role> {
    let more = [Role::Joints, Role::Surfaces].into_iter();
    std::iter::once(role).chain(more.filter(move |file| file.base() == Some(role)))
}

/// How many bytes of a model have to be downloaded, with all its files.
pub fn missing_of(role: Role, options: &Options) -> Option<u64> {
    let missing = files(role).filter_map(|file| missing(file, options));
    missing.reduce(|a, b| a + b)
}

/// How photos are analyzed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Options {
    /// The least confidence for a bird, or `None` for the model's own.
    pub confidence: Option<f32>,
    /// Also search each photo in tiles.
    pub small_birds: bool,
    /// Look again at this many of the largest birds from close up.
    pub close_ups: usize,
    pub names: bool,
    /// How many of 100 names should be right.
    pub sure: String,
    /// Latitude and longitude for photos without a place.
    pub near: Option<[f64; 2]>,
    /// Ignore where photos were taken.
    pub anywhere: bool,
    /// Score the technical quality of whole photos.
    pub quality: bool,
    pub device: Device,
    pub threads: Option<usize>,
    /// Analyze the website's example photos as well, instead of showing the results that come with it.
    pub fresh_examples: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            confidence: None,
            small_birds: false,
            close_ups: 0,
            names: true,
            sure: species::SURE.into(),
            near: None,
            anywhere: false,
            // Browsers download the models one after the other, and this one is small and comes after the others.
            quality: cfg!(target_arch = "wasm32"),
            device: Device::Auto,
            threads: None,
            fresh_examples: false,
        }
    }
}

/// What became of the files that were to be saved.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Saved {
    /// What was saved, as a sentence.
    pub text: String,
    pub errors: Vec<String>,
    /// The photos whose XMP files were written, and the owner's stars in them.
    pub written: Vec<(usize, Option<u8>)>,
}

/// What to save, and of which photos.
pub struct Job {
    pub plan: Plan,
    pub shots: Vec<Shot>,
    /// How the photos were analyzed.
    pub options: Options,
    /// All that are open, because the name of a file can depend on its neighbors.
    pub photos: Vec<Source>,
}

/// Sends news to the GUI and wakes it up. It also knows who does the work from which news come.
#[derive(Clone)]
pub struct Post {
    pub news: Sender<News>,
    pub ctx: egui::Context,
    #[cfg(not(target_arch = "wasm32"))]
    pub hands: Arc<dyn hands::Hands>,
}

impl Post {
    pub fn new(ctx: &egui::Context) -> (Self, Receiver<News>) {
        let (news, heard) = channel();
        let post = Self {
            news,
            ctx: ctx.clone(),
            #[cfg(not(target_arch = "wasm32"))]
            hands: Arc::new(hands::Threads),
        };
        (post, heard)
    }

    /// The time of the GUI, in seconds. In the tests, it only goes on with the frames.
    pub fn now(&self) -> f64 {
        self.ctx.input(|input| input.time)
    }

    pub fn send(&self, news: News) {
        // Nobody listens any more once other photos are open.
        let _ = self.news.send(news);
        self.ctx.request_repaint();
    }
}

fn color_image(pixels: &RgbImage) -> ColorImage {
    let size = [pixels.width() as usize, pixels.height() as usize];
    ColorImage::from_rgb(size, pixels.as_raw())
}

/// A photo in the colors of the screen, at most this long.
fn on_screen(photo: &Photo, longest_side: u32) -> ColorImage {
    let mut small = shrunk(&photo.pixels, longest_side);
    to_srgb(photo, &mut small);
    color_image(&small)
}

/// A part of a photo in the colors of the screen, with all its pixels.
fn crop(photo: &Photo, [x, y, width, height]: [usize; 4]) -> ColorImage {
    let row = photo.pixels.width() as usize * 3;
    let rows = photo.pixels.chunks_exact(row).skip(y).take(height);
    let mut pixels = Vec::with_capacity(width * height * 3);
    rows.for_each(|row| pixels.extend_from_slice(&row[x * 3..][..width * 3]));
    let part = RgbImage::from_raw(width as u32, height as u32, pixels);
    let mut part = part.expect("the part is inside the photo");
    to_srgb(photo, &mut part);
    color_image(&part)
}

/// A picture for a tile: a part of a photo, or all of it, in pixels of the screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Want {
    pub photo: usize,
    pub part: Option<PixelRect>,
    pub width: u32,
    pub height: u32,
}

/// Longest sides of the copies that are kept of photos and their parts. A tile is made from the smallest that has
/// enough pixels.
const LEVELS: [u32; 4] = [512, 1024, 2048, 4096];

/// The `s` says that the colors are sRGB. Older copies had those of the photo without its profile.
fn copy_name(id: &str, part: Option<PixelRect>, level: u32) -> String {
    match part {
        None => format!("{id}-{level}s"),
        Some(PixelRect {
            x,
            y,
            width,
            height,
        }) => format!("{id}-{x}-{y}-{width}-{height}-{level}s"),
    }
}

/// Why there is no cutout of a bird that does not stand out from what is behind it. Its round piece stays.
pub const NO_OUTLINE: &str = "it has no clear outline";

/// The name under which a cutout is kept. Another model makes another one. The number goes up when `About` has more to
/// tell, or when beaker makes other cutouts with the same model.
pub fn cutout_name(cut: &Cut) -> String {
    let model = model_name(Role::Cutout);
    let model = &model[..model.len().min(8)];
    format!("{}-{}-6-{model}", crate::kept::id(&cut.path), cut.index)
}

/// The name under which the joints of a bird are kept.
pub fn joints_name(cut: &Cut) -> String {
    let (id, bird, model) = (
        crate::kept::id(&cut.path),
        cut.index,
        model_name(Role::Joints),
    );
    format!("{id}-{bird}-joints-{}", &model[..model.len().min(8)])
}

/// The joints of a bird for the cache. The next analysis of a photo can find another bird in its place.
pub fn joints_file(cut: &Cut, joints: Option<Joints>) -> Option<Vec<u8>> {
    serde_json::to_vec(&(cut.bird.body.bbox, joints)).ok()
}

fn read_joints(cut: &Cut, file: &[u8]) -> Option<Option<Joints>> {
    let (area, joints): (BBox, _) = serde_json::from_slice(file).ok()?;
    (area == cut.bird.body.bbox).then_some(joints)
}

/// The name under which the stage in a photo is kept. The number goes up when beaker reads the cells of the model in another way.
pub fn stage_name(survey: &Survey) -> String {
    let (id, model) = (crate::kept::id(&survey.path), model_name(Role::Surfaces));
    format!("{id}-stage-1-{}", &model[..model.len().min(8)])
}

/// The next analysis of a photo can find other birds, which hide other parts of it.
fn read_stage(survey: &Survey, file: &[u8]) -> Option<Stage> {
    let stage: Stage = serde_json::from_slice(file).ok()?;
    (stage.birds == survey.birds).then_some(stage)
}

/// Makes a picture from a copy that was kept as JPEG.
fn tile_from_copy(want: Want, copy: &[u8]) -> Option<ColorImage> {
    let copy = image::load_from_memory(copy).ok()?.into_rgb8();
    Some(tile(&copy, None, want))
}

fn whole(photo: &RgbImage) -> PixelRect {
    PixelRect {
        x: 0,
        y: 0,
        width: photo.width(),
        height: photo.height(),
    }
}

/// A tile from a small picture that is already sRGB.
fn tile(picture: &RgbImage, part: Option<PixelRect>, want: Want) -> ColorImage {
    let part = part.unwrap_or(whole(picture));
    color_image(&resized(
        picture,
        part,
        want.width.max(1),
        want.height.max(1),
    ))
}

fn tile_of(photo: &Photo, want: Want) -> ColorImage {
    let part = want.part.unwrap_or(whole(&photo.pixels));
    let mut tile = resized(&photo.pixels, part, want.width.max(1), want.height.max(1));
    to_srgb(photo, &mut tile);
    color_image(&tile)
}

fn check_part(photo: &RgbImage, part: Option<PixelRect>) -> Result<()> {
    if let Some(part) = part {
        let fits = part.x + part.width <= photo.width() && part.y + part.height <= photo.height();
        ensure!(fits, "the photo has changed");
    }
    Ok(())
}

/// A copy of a photo or a part of it as JPEG, whose longest side is at most `level`.
fn copy(photo: &Photo, part: Option<PixelRect>, level: u32) -> Option<Vec<u8>> {
    let part = part.unwrap_or(whole(&photo.pixels));
    let scale = (f64::from(level) / f64::from(part.width.max(part.height))).min(1.0);
    let side = |side: u32| ((f64::from(side) * scale).round() as u32).max(1);
    let mut small = resized(&photo.pixels, part, side(part.width), side(part.height));
    to_srgb(photo, &mut small);
    let mut jpeg = Vec::new();
    let encoder = JpegEncoder::new_with_quality(&mut jpeg, 88);
    small.write_with_encoder(encoder).ok()?;
    Some(jpeg)
}

/// `found_by`, `named_by` and `scored_by` for the present options. The number in front changes when beaker itself
/// computes something else from the same model.
pub fn made_by(options: &Options) -> [String; 3] {
    let Options {
        confidence,
        small_birds,
        close_ups,
        sure,
        near,
        anywhere,
        ..
    } = options;
    let [detect, identify, quality] = [Role::Detect, Role::Identify, Role::Quality].map(model_name);
    [
        format!("2 {detect} {confidence:?} {small_birds} {close_ups}"),
        format!("1 {identify} {sure} {near:?} {anywhere}"),
        format!("1 {quality}"),
    ]
}

impl Line {
    /// What the cache has about a photo, without the parts that would be made in another way now.
    fn from_cache(
        id: String,
        photo: &Source,
        made_by: &[String; 3],
        cache: &mut HashMap<String, Line>,
    ) -> Self {
        let [found_by, named_by, scored_by] = made_by;
        let new = Record::new(photo);
        let mut line = cache.remove(&id).unwrap_or(Line {
            id,
            record: new.clone(),
            ..Line::default()
        });
        (line.record.photo, line.record.relative) = (new.photo, new.relative);
        if line.found_by != *found_by {
            line.record.forget_birds();
            line.found_by = found_by.clone();
            line.named_by.clear();
        }
        if line.named_by != *named_by {
            line.named_by.clear();
        }
        if line.scored_by != *scored_by {
            line.record.quality = None;
            line.scored_by = scored_by.clone();
        }
        line
    }

    fn needs_names(&self, options: &Options) -> bool {
        options.names && self.named_by.is_empty() && self.record.may_have_birds()
    }

    fn needs_score(&self, options: &Options) -> bool {
        options.quality && self.record.quality.is_none()
    }

    fn is_complete(&self, options: &Options) -> bool {
        self.record.birds.is_some() && !self.needs_names(options) && !self.needs_score(options)
    }
}
