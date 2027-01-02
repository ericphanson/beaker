//! An animation as a file with JavaScript for a website, which draws it on a canvas while somebody looks at it. There is no film in
//! it, but what it is made of: each picture once, a mesh over each picture, and how the vertices move. So it is as smooth as the
//! screen, sharp on a phone, and a longer animation is hardly larger.
//!
//! [`Live`] makes the file from a [`Source`], in small steps. `player.js` is the other half, which draws it.
//! `docs/development/scenes.md` explains the format, and `docs/guide/website.md` how to use the file.

mod collage;
mod curves;
mod numbers;
mod pictures;
mod scene;
mod shapes;

use std::collections::BTreeMap;

use anyhow::Result;
use beaker_collage::geometry::{Point, Rect};
use beaker_collage::Credit;
use rayon::prelude::*;
use serde_json::{json, Value};

use crate::clip::Made;
use crate::scene::paint::{Layer, Look};
use curves::{fewer, PER_SECOND, STRIDES};
use numbers::{Sort, Writer};
pub use pictures::{File, Picture, ALL};
pub use scene::Staged;
use shapes::{largest, Row, Search, Shapes};

/// The longer side of the canvas is this long in the unit of all points and limits, no matter how many pixels it has.
pub const LONG: f32 = 840.0;
/// Vertices are at most about this far from where they should be: what the shapes leave out, and what the curves do.
const CLOSE: f32 = 0.25;
const CURVE_CLOSE: f32 = 0.08;
/// Being opaque counts as much as being so far away.
const OPAQUE: f32 = 32.0;
/// Where something is less opaque than this, nobody sees whether it is in the right place.
const FAINT: f32 = 0.02;
/// The shapes are made from so many moments, and if they don't fit to some others, those are added, at most so many at once.
const MOMENTS: usize = 300;
const MORE: usize = 40;
const TRIES: usize = 3;
/// A frame doesn't fit if a vertex is so far away. Some of that is because the shapes have whole numbers, which more moments don't change.
const FAR: f32 = 0.6;
/// So many frames are made at once. It is the same number on every computer, because it decides about their order.
const MANY: usize = 16;

const PLAYER: &str = include_str!("player.js");
const PAGE: &str = include_str!("page.html");

/// Says which thing a layer shows, and is the same as long as it does.
pub type Name = [usize; 4];

/// Places in a picture, in fractions of it, and the triangles between them.
#[derive(Debug, Clone, Default)]
pub struct Mesh {
    pub places: Vec<Point>,
    pub triangles: Vec<[u32; 3]>,
}

fn corners(area: Rect) -> Vec<Point> {
    vec![
        Point::new(area.left, area.top),
        Point::new(area.right, area.top),
        Point::new(area.right, area.bottom),
        Point::new(area.left, area.bottom),
    ]
}

impl Mesh {
    /// For a picture that doesn't bend.
    fn square() -> Self {
        Self {
            places: corners(ALL),
            triangles: vec![[0, 1, 2], [0, 2, 3]],
        }
    }
}

/// A stage that covers the canvas and never moves.
fn still(size: [u32; 2]) -> Layer {
    let [width, height] = size.map(|side| side as f32);
    Layer {
        points: corners(Rect::around([Point::default(), Point::new(width, height)])),
        ..Layer::new(Look::Stage)
    }
}

/// An animation that begins again after a while.
pub trait Source: Send + Sync {
    /// The size of the canvas.
    fn size(&self) -> [u32; 2];
    fn seconds(&self) -> f32;
    /// Everything that is there at a moment, from back to front. The first one is the stage, and [`Look::Front`] has no points,
    /// because it moves like the stage.
    fn layers(&self, time: f32) -> Vec<(Name, Layer)>;
    /// The mesh that a layer moves. `None` if the layer has its own triangles.
    fn mesh(&self, look: Look) -> Option<Mesh>;
    fn picture(&self, look: Look) -> Result<Picture>;
}

/// What people read.
#[derive(Debug, Clone, Default)]
pub struct About {
    pub title: String,
    /// What one sees, for those who can't.
    pub text: String,
    pub credits: Vec<Credit>,
}

impl About {
    /// For birds with these names.
    pub fn birds(names: &[Option<&str>], credits: Vec<Credit>) -> Self {
        let mut counts: Vec<(&str, usize)> = Vec::new();
        for name in names {
            let name = name.unwrap_or("unidentified bird");
            match counts.iter_mut().find(|(other, _)| *other == name) {
                Some((_, count)) => *count += 1,
                None => counts.push((name, 1)),
            }
        }
        let counts = counts.into_iter().map(|(name, count)| match count {
            1 => name.to_string(),
            count => format!("{name} ({count})"),
        });
        let counts = Vec::from_iter(counts).join(", ");
        let title = match names.len() {
            1 => "Animation of 1 bird".to_string(),
            count => format!("Animation of {count} birds"),
        };
        Self {
            text: format!("{title}: {counts}"),
            title,
            credits,
        }
    }
}

/// The kinds of files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// For a website: `<script src="birds.js"></script>`.
    Script,
    /// A whole page.
    Page,
}

struct Moving {
    mesh: Mesh,
    /// `None` if it has a plain color. Others with the same triangles use it, too.
    look: Option<Look>,
    rows: Vec<Row>,
    shapes: Option<Shapes>,
}

/// How much of each shape there is in the coordinates and the opacities of a layer.
struct Shares {
    look: Look,
    /// Which mesh it is, or `None` if it isn't one of those that the samples have.
    mesh: Option<usize>,
    shares: [Vec<f32>; 3],
    /// How far the farthest vertex is from its place.
    off: f32,
    is_seen: bool,
}

/// Everything in a frame, from back to front.
type Shown = Vec<(Name, Shares)>;

/// Something that is drawn now and then, and how it moves.
struct Thing {
    look: Look,
    mesh: usize,
    /// For each frame, if it is there.
    frames: Vec<Option<Shares>>,
}

enum Step {
    Samples(Vec<usize>),
    /// Of this mesh.
    Shapes(usize, Option<Search>),
    Frames(Vec<Shown>),
}

pub struct Live {
    source: Box<dyn Source>,
    about: About,
    kind: Kind,
    frames: usize,
    meshes: Vec<Moving>,
    step: Step,
    tries: usize,
    share: f32,
}

fn rows_of(layer: &Layer) -> [Row; 3] {
    [
        layer.points.iter().map(|p| p.x).collect(),
        layer.points.iter().map(|p| p.y).collect(),
        layer.opacity.iter().map(|share| share * OPAQUE).collect(),
    ]
}

/// The places of a mesh without a picture: those of a layer in its own box.
fn places_of(points: &[Point]) -> Vec<Point> {
    let area = Rect::around(points.iter().copied());
    let size = area.size();
    let places = points.iter().map(|p| {
        let (x, y) = (p.x - area.left, p.y - area.top);
        Point::new(x / size.x.max(1e-6), y / size.y.max(1e-6))
    });
    places.collect()
}

impl Live {
    pub fn new(source: Box<dyn Source>, about: About, kind: Kind) -> Self {
        let stride = STRIDES[0];
        let strides = (source.seconds() * PER_SECOND / stride as f32).ceil() as usize;
        let frames = strides.max(1) * stride;
        // Not at the same distances, or a bird that beats its wings could look the same each time.
        let uneven = |k: usize| (k as f32 * 0.618_034).fract() - 0.5;
        let samples = (0..MOMENTS).map(|k| {
            let at = (k as f32 + 0.5 + 0.9 * uneven(k)) / MOMENTS as f32;
            (at * frames as f32) as usize % frames
        });
        let mut samples = Vec::from_iter(samples);
        samples.sort_unstable();
        samples.dedup();
        Self {
            about,
            kind,
            frames,
            meshes: Vec::new(),
            step: Step::Samples(samples),
            tries: 0,
            share: 0.0,
            source,
        }
    }

    fn layers(&self, frame: usize) -> Vec<(Name, Layer)> {
        let time = self.source.seconds() * frame as f32 / self.frames as f32;
        let [width, height] = self.source.size();
        let scale = LONG / width.max(height) as f32;
        let mut layers = self.source.layers(time);
        for point in layers.iter_mut().flat_map(|(_, layer)| &mut layer.points) {
            *point = *point * scale;
        }
        layers
    }

    fn mesh_of(&self, layer: &Layer) -> Option<usize> {
        let plain = matches!(layer.look, Look::Plain(_));
        self.meshes.iter().position(|moving| match moving.look {
            Some(look) => look == layer.look,
            None => {
                let (mesh, count) = (&moving.mesh, layer.points.len());
                plain && mesh.places.len() == count && mesh.triangles == layer.triangles
            }
        })
    }

    /// How far it is, from 0 to 1, or the file. Not to be called again after that. A step is short, so that a program can do
    /// something else in between.
    pub fn step(&mut self) -> Result<Made> {
        Ok(match self.next()? {
            // It doesn't go back if more samples are needed.
            Made::Share(share) => {
                self.share = self.share.max(share);
                Made::Share(self.share)
            }
            all => all,
        })
    }

    fn next(&mut self) -> Result<Made> {
        match std::mem::replace(&mut self.step, Step::Shapes(0, None)) {
            Step::Samples(mut samples) => {
                let some = samples.split_off(samples.len().saturating_sub(MANY));
                let layers = some.into_par_iter().map(|frame| self.layers(frame));
                for (_, layer) in Vec::from_par_iter(layers).into_iter().flatten() {
                    if !layer.points.is_empty() {
                        self.sample(&layer);
                    }
                }
                let left = samples.len() as f32 / MOMENTS as f32;
                if !samples.is_empty() {
                    self.step = Step::Samples(samples);
                }
                Ok(Made::Share(0.1 * (1.0 - left).max(0.0)))
            }
            Step::Shapes(mesh, search) => {
                let all = self.meshes.len() as f32;
                let share = |meshes: f32| Ok(Made::Share(0.1 + 0.4 * meshes / all));
                let Some(moving) = self.meshes.get_mut(mesh) else {
                    self.step = Step::Frames(Vec::new());
                    return Ok(Made::Share(0.5));
                };
                // The rows are needed again if the shapes don't fit to all frames.
                let new = || Search::new(&moving.mesh.places, moving.rows.clone());
                let mut search = search.unwrap_or_else(new);
                if search.go_on(CLOSE) {
                    let done = mesh as f32 + search.share();
                    self.step = Step::Shapes(mesh, Some(search));
                    return share(done);
                }
                moving.shapes = Some(search.shapes());
                self.step = Step::Shapes(mesh + 1, None);
                share(mesh as f32 + 1.0)
            }
            Step::Frames(mut done) => {
                let end = (done.len() + MANY).min(self.frames);
                let frames = (done.len()..end).into_par_iter().map(|frame| {
                    let layers = self.layers(frame).into_iter();
                    Shown::from_iter(layers.map(|(name, layer)| (name, self.share(&layer))))
                });
                done.par_extend(frames);
                if end < self.frames {
                    let share = end as f32 / self.frames as f32;
                    self.step = Step::Frames(done);
                    return Ok(Made::Share(0.5 + 0.45 * share));
                }
                if let Some(samples) = self.bad(&done) {
                    self.tries += 1;
                    self.step = Step::Samples(samples);
                    return Ok(Made::Share(0.1));
                }
                Ok(Made::All(self.file(done)?))
            }
        }
    }

    /// Frames to which the shapes don't fit well enough yet.
    fn bad(&self, done: &[Shown]) -> Option<Vec<usize>> {
        let off = |shown: &Shown| (shown.iter().map(|(_, shares)| shares.off)).fold(0.0, f32::max);
        let off = done.iter().map(off).enumerate();
        let mut bad = Vec::from_iter(off.filter(|(_, off)| *off > FAR));
        bad.sort_by(|(_, a), (_, b)| b.total_cmp(a));
        let bad = Vec::from_iter(bad.into_iter().take(MORE).map(|(frame, _)| frame));
        (!bad.is_empty() && self.tries < TRIES).then_some(bad)
    }

    fn sample(&mut self, layer: &Layer) {
        let mesh = self.mesh_of(layer).unwrap_or_else(|| {
            let (mesh, look) = match self.source.mesh(layer.look) {
                Some(mesh) => (mesh, Some(layer.look)),
                None => {
                    let (places, triangles) = (places_of(&layer.points), layer.triangles.clone());
                    (Mesh { places, triangles }, None)
                }
            };
            self.meshes.push(Moving {
                mesh,
                look,
                rows: Vec::new(),
                shapes: None,
            });
            self.meshes.len() - 1
        });
        let rows = rows_of(layer).into_iter().filter(|row| !row.is_empty());
        self.meshes[mesh].rows.extend(rows);
    }

    fn share(&self, layer: &Layer) -> Shares {
        let mesh = self.mesh_of(layer);
        let shapes = mesh.and_then(|mesh| self.meshes[mesh].shapes.as_ref());
        let rows = rows_of(layer);
        let is_seen = layer.opacity.is_empty() || largest(&rows[2]) > FAINT * OPAQUE;
        let mut off = 0.0_f32;
        let shares = rows.map(|row| match shapes {
            None => Vec::new(),
            // Opaque everywhere.
            Some(shapes) if row.is_empty() => {
                let mut shares = vec![0.0; shapes.numbers.len()];
                shares[0] = OPAQUE;
                shares
            }
            Some(shapes) => {
                let (shares, its) = shapes.shares(&row);
                off = off.max(its);
                shares
            }
        });
        // Nothing like it was there in the samples.
        let is_new = mesh.is_none() && !layer.points.is_empty();
        Shares {
            look: layer.look,
            mesh,
            shares,
            off: match is_new {
                true => f32::INFINITY,
                false if is_seen => off,
                false => 0.0,
            },
            is_seen,
        }
    }

    fn file(&self, done: Vec<Shown>) -> Result<Vec<u8>> {
        let mut numbers: BTreeMap<(Name, usize), usize> = BTreeMap::new();
        let mut things: Vec<Thing> = Vec::new();
        let mut orders: Vec<(usize, Vec<usize>)> = Vec::new();
        for (frame, shown) in done.into_iter().enumerate() {
            let mut order = Vec::new();
            for (name, shares) in shown {
                // What has no points moves like the stage, which is the first mesh.
                let mesh = shares.mesh.unwrap_or(0);
                let number = *numbers.entry((name, mesh)).or_insert_with(|| {
                    things.push(Thing {
                        look: shares.look,
                        mesh,
                        frames: (0..self.frames).map(|_| None).collect(),
                    });
                    things.len() - 1
                });
                order.push(number);
                things[number].frames[frame] = Some(shares);
            }
            if orders.last().is_none_or(|(_, last)| *last != order) {
                orders.push((frame, order));
            }
        }

        let mut writer = Writer::new();
        writer.count(self.meshes.len());
        for moving in &self.meshes {
            write_mesh(&mut writer, moving);
        }
        let mut looks: Vec<Look> = Vec::new();
        writer.count(self.frames);
        writer.count(things.len());
        for thing in &things {
            let picture = looks.iter().position(|look| *look == thing.look);
            writer.count(picture.unwrap_or(looks.len()));
            if picture.is_none() {
                looks.push(thing.look);
            }
            writer.count(thing.mesh);
            let moves = thing.look != Look::Front;
            writer.count(usize::from(moves));
            if !moves {
                continue;
            }
            self.write_thing(&mut writer, thing);
        }
        writer.count(orders.len());
        let mut last = 0;
        for (frame, order) in &orders {
            writer.count(frame - last);
            writer.count(order.len());
            last = *frame;
            let mut next = 0;
            for number in order {
                writer.number(Sort::Counts, *number as i32 - next);
                next = *number as i32 + 1;
            }
        }
        self.written(&looks, &writer.finish())
    }

    fn write_thing(&self, writer: &mut Writer, thing: &Thing) {
        let shapes = self.meshes[thing.mesh].shapes.as_ref();
        let count = shapes.map_or(0, |shapes| shapes.numbers.len());
        let frames = thing.frames.iter().map(Option::as_ref);
        let there = Vec::from_iter(frames.clone().map(|shares| shares.is_some()));
        let seen = frames
            .clone()
            .map(|shares| shares.is_some_and(|its| its.is_seen));
        let seen = Vec::from_iter(seen);
        for (side, matters, close) in [
            (0, &seen, CURVE_CLOSE),
            (1, &seen, CURVE_CLOSE),
            (2, &there, 2.0 * CURVE_CLOSE),
        ] {
            let curves = (0..count).into_par_iter().map(|shape| {
                let numbers = frames.clone();
                let numbers = numbers.map(|its| its.map_or(0.0, |its| its.shares[side][shape]));
                fewer(numbers.collect(), matters, close)
            });
            for curve in Vec::from_par_iter(curves) {
                let stride = self.frames / curve.len();
                let sort = STRIDES.iter().position(|one| *one == stride);
                let sort = sort.filter(|_| curve.len() > 1);
                writer.count(sort.map_or(0, |sort| sort + 1));
                writer.row(Sort::Curves, &curve);
            }
        }
    }

    /// The text of the file.
    fn written(&self, looks: &[Look], numbers: &[u8]) -> Result<Vec<u8>> {
        let written = |file: &File| format!("data:{};base64,{}", file.kind, base64(&file.bytes));
        let pictures = looks.iter().map(|look| {
            Ok(match self.source.picture(*look)? {
                Picture::Color(color) => json!({ "color": color }),
                Picture::Colors { file, part, mask } => {
                    let size = part.size();
                    json!({
                        "colors": written(&file),
                        "part": [part.left, part.top, size.x, size.y],
                        "mask": mask.as_ref().map(written),
                    })
                }
                Picture::Same { look, mask } => json!({
                    "like": looks.iter().position(|other| *other == look),
                    "mask": written(&mask),
                }),
            })
        });
        let pictures = pictures.collect::<Result<Vec<Value>>>()?;
        let About {
            title,
            text,
            credits,
        } = &self.about;
        // The name of a file says nothing to others.
        let is_known = |credit: &&Credit| credit.title.is_some() || !credit.by().is_empty();
        let credits = Vec::from_iter(credits.iter().filter(is_known));
        let lines = Vec::from_iter(credits.iter().map(ToString::to_string));
        let scene = json!({
            "size": self.source.size(),
            "seconds": self.source.seconds(),
            "text": text,
            "credits": lines,
            "pictures": pictures,
            "numbers": base64(numbers),
        });
        // Nothing in it can end the script of a page, or the comment.
        let scene = scene.to_string().replace('<', "\\u003c");
        let comment = |text: &str| text.replace("*/", "* /").replace('<', "");
        let credits = credits.iter().map(|credit| {
            let source = credit.source.as_deref().unwrap_or_default();
            format!(" *   {} {}", comment(&credit.to_string()), comment(source))
        });
        let credits = String::from_iter(credits.map(|line| format!("{}\n", line.trim_end())));
        let script = format!(
            "/* {}. Made with beaker, https://github.com/ericphanson/beaker\n * Pictures:\n{credits} */\n(() => {{\n{PLAYER}\n\
             play({scene});\n}})();\n",
            comment(title)
        );
        let file = match self.kind {
            Kind::Script => script,
            Kind::Page => {
                let plain = |text: &str| {
                    let text = text.replace('&', "&amp;").replace('<', "&lt;");
                    text.replace('"', "&quot;")
                };
                let [width, height] = self.source.size().map(|side| side.to_string());
                PAGE.replace("WIDTH", &width)
                    .replace("HEIGHT", &height)
                    .replace("TITLE", &plain(title))
                    .replace("TEXT", &plain(text))
                    .replace("SCRIPT", &script)
            }
        };
        Ok(file.into_bytes())
    }
}

fn write_mesh(writer: &mut Writer, moving: &Moving) {
    let shapes = moving.shapes.as_ref().expect("they come before the frames");
    let triangles = &moving.mesh.triangles;
    writer.count(moving.mesh.places.len());
    writer.count(triangles.len());
    writer.count(shapes.numbers.len() - 3);
    for side in &shapes.numbers[1..3] {
        writer.row(Sort::Places, side);
    }
    let corners = |k: usize| Vec::from_iter(triangles.iter().map(|corners| corners[k] as i32));
    let first = corners(0);
    writer.row(Sort::Corners, &first);
    for k in [1, 2] {
        let others = corners(k).into_iter().zip(&first);
        let others = Vec::from_iter(others.map(|(corner, first)| corner - first));
        writer.row(Sort::Corners, &others);
    }
    for (shape, bits) in shapes.numbers.iter().zip(&shapes.bits).skip(3) {
        writer.count(*bits as usize);
        writer.row(Sort::Shapes, shape);
    }
}

fn base64(bytes: &[u8]) -> String {
    const LETTERS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut text = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for three in bytes.chunks(3) {
        let at = |k: usize| u32::from(three.get(k).copied().unwrap_or(0));
        let all = at(0) << 16 | at(1) << 8 | at(2);
        for k in 0..4 {
            text.push(match k <= three.len() {
                true => LETTERS[(all >> (18 - 6 * k)) as usize & 63].into(),
                false => '=',
            });
        }
    }
    text
}

#[cfg(test)]
mod tests;
