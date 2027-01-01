//! Birds that move through a scene, on the page of the animation. The studio works out every frame ahead of time
//! (`crate::collage::studio::scene`), and this module draws them. Between two frames, everything moves evenly, so that it is as
//! smooth as the screen. `docs/scenes.md` explains the scenes.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::Duration;

use beaker::collage::backdrop::PREVIEWS_ACROSS;
use beaker::collage::{Names, Point, Scenery};
use beaker::count;
use beaker::geometry::PixelRect;
use beaker::sort::Sort;
use beaker_animation::scene::frame::read;
use beaker_animation::scene::paint::{Layer, Look};
use beaker_animation::scene::{Stage, MARKED};
use beaker_animation::{Bone, Reason, Wish as OfBird};
use egui::epaint::{Mesh, RectShape, Vertex, WHITE_UV};
use egui::{
    pos2, vec2, Align2, Color32, ColorImage, Context, Painter, Pos2, Rect, Role, Sense, Stroke,
    TextureHandle, TextureId, Ui, WidgetInfo,
};

use super::backdrops::{is_missing, part};
use super::cast::Seat;
use super::decide::{enough, Patience, ENOUGH};
use super::frames::Frames;
use super::panels::{chip, plain as colored, swatch, title, RADIO};
use super::stage::SMOOTH;
use super::{busy, pill, Collages, PATIENCE};
use crate::collage::animation::Way;
use crate::collage::studio::scene::{
    Acting, Answer, Background, Candidate, Explained, Order, Planned, Wish,
};
use crate::collage::studio::{Desk, Order as Any};
use crate::collage::{Base, Detail};
use crate::collection::{Collection, Item};
use crate::nav::Step;
use crate::style::{blue, field, hair, paper, pencil, sans, BODY, SMALL};
use crate::tiles::Picture;
use crate::view::{Action, Cx};
use crate::widgets::{self, row, Button, Icon};
use crate::{bones, why};

/// How long a scene needs to cover the last one, and how long the first one needs to appear, in seconds.
const FADE: f32 = 1.6;
const APPEAR: f32 = 0.8;
/// The longer side of a scene in pixels. A GIF is as large.
const LONGEST: f32 = 800.0;
/// Screens show 60 pictures a second. Some can show more, which would only use up the battery.
const SOON: Duration = Duration::from_millis(14);

#[derive(Default)]
pub struct Scenes {
    asked: Option<Asked>,
    /// It is planned, and its pictures are on their way.
    coming: Option<Set>,
    shown: Option<Set>,
    /// What `shown` covers, and how much it does.
    before: Option<Set>,
    share: f32,
    /// Whether birds that are in both have the same places.
    keeps_places: bool,
    /// How much of the first picture behind the birds can be seen. It is there before them.
    place: f32,
    photo: Option<Photo>,
    /// The newest picture of each bird.
    stickers: HashMap<u32, Arc<Sticker>>,
    last: f64,
    rate: Rate,
    /// How long beaker has waited for the birds of the first scene.
    patience: Patience,
    #[cfg(test)]
    canvas: Option<Rect>,
}

/// The person's own photo behind the scene.
struct Photo {
    number: u32,
    state: State,
}

enum State {
    Asked,
    Here(image::RgbImage),
    /// The studio has it.
    Given,
    /// It could not be read.
    Missing,
}

/// What was ordered last, and everything that it depends on.
struct Asked {
    number: u64,
    since: f64,
    wish: Wish,
    view: [u32; 2],
    /// How many birds were cut out. Without the model, they are round pieces of photos.
    cut: usize,
}

/// The picture of a bird or of a stage, and the mesh over it.
struct Sticker {
    version: u32,
    texture: TextureHandle,
    uv: Vec<Point>,
    triangles: Vec<u32>,
}

/// A scene with its pictures.
struct Set {
    plan: Planned,
    wish: Wish,
    /// Without a mesh if nothing in it moves.
    behind: Option<Sticker>,
    front: Option<TextureHandle>,
    /// In the order of `Planned::birds`, as soon as all are there.
    stickers: Vec<Option<Arc<Sticker>>>,
    explained: Option<(Explained, Vec<Layer>)>,
    frames: Frames,
    /// Whether bones and tags are in the frames that were ordered last.
    is_explained: bool,
}

/// A scene of which there can be a GIF.
pub struct Film {
    pub number: u64,
    wish: Wish,
    pub is_explained: bool,
}

impl PartialEq for Film {
    /// The number is another one whenever the canvas gets another size, and the size is another one if a phone is turned.
    fn eq(&self, other: &Self) -> bool {
        let size = self.wish.size;
        let wish = Wish {
            size,
            ..other.wish.clone()
        };
        self.is_explained == other.is_explained && self.wish == wish
    }
}

impl Set {
    fn new(plan: Planned, wish: Wish) -> Self {
        Self {
            plan,
            wish,
            behind: None,
            front: None,
            stickers: Vec::new(),
            explained: None,
            frames: Frames::default(),
            is_explained: false,
        }
    }

    /// Whether everything is there that it needs to be shown.
    fn is_complete(&mut self, stickers: &HashMap<u32, Arc<Sticker>>) -> bool {
        if self.plan.actors.is_empty() {
            return true;
        }
        let has_pictures = self.behind.is_some()
            && (self.front.is_some() || !self.plan.has_front)
            && self.frames.is_ready();
        let sticker = |(bird, version): &(u32, Option<u32>)| {
            let Some(version) = version else {
                return Some(None);
            };
            let sticker = stickers.get(bird).filter(|one| one.version == *version);
            sticker.map(|sticker| Some(sticker.clone()))
        };
        let all = has_pictures.then(|| self.plan.birds.iter().map(sticker).collect());
        self.stickers = all.flatten().unwrap_or_default();
        !self.stickers.is_empty()
    }

    /// Orders the frames that are needed next.
    fn order(&mut self, live: &Desk, is_explained: bool) {
        if self.plan.actors.is_empty() {
            return;
        }
        if self.is_explained != is_explained {
            self.is_explained = is_explained;
            self.frames.renew();
        }
        let number = self.plan.number;
        self.frames.order(|from, count| {
            live.order(Any::Scene(Order::Frames {
                number,
                from,
                count,
                is_explained,
            }));
        });
    }

    fn to_screen(&self, canvas: Rect) -> impl Fn(Point) -> Pos2 {
        let times = canvas.width() / self.plan.size[0] as f32;
        move |at| canvas.min + vec2(at.x, at.y) * times
    }

    /// Draws the picture behind the birds, as the wind moves it at this moment.
    fn paint_stage(&self, painter: &Painter, canvas: Rect, opacity: f32) {
        let Some(behind) = &self.behind else {
            return;
        };
        let layers = self.frames.layers();
        match layers.first().filter(|layer| layer.look == Look::Stage) {
            Some(stage) => {
                let to_screen = self.to_screen(canvas);
                painter.extend(picture(stage, behind, |_| opacity, &to_screen));
            }
            None => whole(painter, canvas, &behind.texture, opacity),
        }
    }

    /// Draws dots where a bird goes.
    fn paint_path(&self, painter: &Painter, canvas: Rect, bird: u32, opacity: f32) {
        let to_screen = self.to_screen(canvas);
        let path = self.acting(bird).map(|k| &self.plan.actors[k].path);
        // White on dark is legible on any picture.
        for (radius, color) in [
            (2.4_f32, Color32::from_black_alpha(90)),
            (1.5, Color32::WHITE),
        ] {
            for at in path.into_iter().flatten() {
                let color = color.gamma_multiply(opacity);
                painter.circle_filled(to_screen(*at), radius, color);
            }
        }
    }

    /// Draws its part of the birds, and of what is in front of them. `other` is the scene with which it blends. Returns the
    /// layers.
    fn paint(
        &self,
        painter: &Painter,
        canvas: Rect,
        part: Part,
        other: Option<&Self>,
    ) -> Vec<Layer> {
        let to_screen = self.to_screen(canvas);
        let explained = self.explained.as_ref().filter(|_| self.is_explained);
        for mark in explained.iter().flat_map(|(_, marks)| marks) {
            if let Look::Plain(color, _) = mark.look {
                painter.add(plain(mark, color, part, &to_screen));
            }
        }
        // A bird that comes or leaves does so evenly.
        let part_of = |bird: usize| {
            let (number, _) = self.plan.birds[bird];
            match other {
                Some(other) if other.acting(number).is_none() => part.alone(),
                _ => part,
            }
        };
        let layers = self.frames.layers();
        for layer in &layers {
            match layer.look {
                Look::Bird(bird) => {
                    let sticker = self.stickers.get(bird).and_then(Option::as_ref);
                    if let Some(sticker) = sticker {
                        let part = part_of(bird);
                        let opacity = |opacity| part.of(opacity);
                        painter.extend(picture(layer, sticker, opacity, &to_screen));
                    }
                }
                Look::Plain(color, bird) => {
                    let part = bird.map_or(part, part_of);
                    painter.add(plain(layer, color, part, &to_screen));
                }
                Look::Front => {
                    if let Some(front) = &self.front {
                        whole(painter, canvas, front, part.of(1.0));
                    }
                }
                // Beaker's pictures have no birds of their own, and the stage is there already.
                Look::Own(_) | Look::Stage | Look::Bones(_) | Look::Tag(_) => {}
            }
        }
        if let Some((explained, _)) = explained.filter(|_| part.has_marks()) {
            self.explain(painter, explained, &layers, &to_screen);
        }
        layers
    }

    fn explain(
        &self,
        painter: &Painter,
        explained: &Explained,
        layers: &[Layer],
        to_screen: &dyn Fn(Point) -> Pos2,
    ) {
        for (word, at, is_above) in &explained.words {
            let corner = if *is_above {
                Align2::LEFT_BOTTOM
            } else {
                Align2::LEFT_TOP
            };
            let at = to_screen(*at) + vec2(3.0, if *is_above { -1.0 } else { 1.0 });
            let write = |off, color| {
                painter.text(at + off, corner, word, sans(SMALL), color);
            };
            let dark = Color32::from_black_alpha(110);
            for off in [
                vec2(1.0, 0.0),
                vec2(-1.0, 0.0),
                vec2(0.0, 1.0),
                vec2(0.0, -1.0),
            ] {
                write(off, dark);
            }
            write(vec2(0.0, 0.0), Color32::WHITE);
        }
        for layer in layers {
            match layer.look {
                Look::Bones(bird) => {
                    let known = explained.bones.get(bird).into_iter().flatten();
                    let pairs = layer.points.as_chunks::<2>().0;
                    let own = Vec::from_iter(known.zip(pairs).map(|(bone, [from, to])| {
                        let mut ends = bone.ends;
                        (ends[0].at, ends[1].at) = (*from, *to);
                        Bone { ends, ..*bone }
                    }));
                    let ends = Vec::from_iter(layer.points.iter().map(|at| to_screen(*at)));
                    let size = Rect::from_points(&ends).size().length();
                    bones::draw_rig(painter, &own, size, to_screen);
                }
                Look::Tag(text) => {
                    let (Some(text), [from, to]) = (explained.texts.get(text), &layer.points[..])
                    else {
                        continue;
                    };
                    let place = Rect::from_min_max(to_screen(*from), to_screen(*to));
                    let opacity = layer.opacity.first().copied().unwrap_or(1.0);
                    why::tag(painter, place, &text.join("\n"), opacity);
                }
                _ => {}
            }
        }
    }

    /// The bird in front at a point of the screen.
    fn bird_at(&self, layers: &[Layer], canvas: Rect, at: Pos2) -> Option<u32> {
        let to_screen = self.to_screen(canvas);
        layers.iter().rev().find_map(|layer| {
            let (bird, sticker) = self.its(layer)?;
            let corner = |k: u32| layer.points.get(k as usize).map(|at| to_screen(*at));
            let mut all = sticker.triangles.as_chunks::<3>().0.iter();
            let is_in = all.any(|[a, b, c]| {
                let corners = [corner(*a), corner(*b), corner(*c)];
                let [Some(a), Some(b), Some(c)] = corners else {
                    return false;
                };
                let side = |a: Pos2, b: Pos2| (b - a).rot90().dot(at - a);
                let sides = [side(a, b), side(b, c), side(c, a)];
                sides.iter().all(|side| *side >= 0.0) || sides.iter().all(|side| *side <= 0.0)
            });
            is_in.then_some(bird)
        })
    }

    /// The bird of a layer, unless it is only its reflection.
    fn its(&self, layer: &Layer) -> Option<(u32, &Sticker)> {
        let Look::Bird(bird) = layer.look else {
            return None;
        };
        let most = layer.opacity.iter().copied().reduce(f32::max);
        let is_bird = most.is_none_or(|most| most > 0.5);
        let sticker = self.stickers.get(bird)?.as_ref()?;
        is_bird.then_some((self.plan.birds[bird].0, sticker))
    }

    /// Where a bird is on the screen, or the other photo of it while it is away.
    fn area_of(&self, layers: &[Layer], canvas: Rect, bird: u32) -> Option<Rect> {
        let actor = self.acting(bird)?;
        let to_screen = self.to_screen(canvas);
        let own = layers.iter().find(|layer| {
            let its = self.its(layer);
            its.is_some_and(|(bird, _)| self.plan.actors[actor].birds.contains(&bird))
        })?;
        let points = Vec::from_iter(own.points.iter().map(|at| to_screen(*at)));
        let area = Rect::from_points(&points);
        area.intersects(canvas).then_some(area)
    }

    fn acting(&self, bird: u32) -> Option<usize> {
        let mut actors = self.plan.actors.iter();
        actors.position(|actor| actor.birds.contains(&bird))
    }
}

/// How much of a scene is drawn, from 0 to 1.
#[derive(Clone, Copy)]
enum Part {
    /// It covers what is there.
    Over(f32),
    /// Two scenes blend on the same stage: a bird that has the same place in both looks as if nothing had changed.
    Goes(f32),
    Comes(f32),
}

impl Part {
    /// The opacity of what has this one in the whole scene.
    fn of(self, opacity: f32) -> f32 {
        /// What is opaque would cover everything at once.
        const MOST: f32 = 0.98;
        match self {
            Self::Over(share) => opacity * share,
            // One over the other has the opacity of the whole if their shares add up to 1.
            Self::Goes(share) | Self::Comes(share) => 1.0 - (1.0 - opacity.min(MOST)).powf(share),
        }
    }

    /// For what is only in one of the scenes.
    fn alone(self) -> Self {
        match self {
            Self::Over(share) | Self::Goes(share) | Self::Comes(share) => Self::Over(share),
        }
    }

    /// Bones and tags are only drawn for one of the two.
    fn has_marks(self) -> bool {
        matches!(self, Self::Over(1.0) | Self::Comes(_))
    }
}

/// A picture that fills the canvas.
fn whole(painter: &Painter, canvas: Rect, texture: &TextureHandle, opacity: f32) {
    let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
    let color = Color32::WHITE.gamma_multiply(opacity);
    painter.image(texture.id(), canvas, uv, color);
}

/// Soft shapes in one color.
fn plain(layer: &Layer, [r, g, b]: [u8; 3], part: Part, to_screen: &dyn Fn(Point) -> Pos2) -> Mesh {
    let color = Color32::from_rgb(r, g, b);
    let vertices = layer.points.iter().zip(&layer.opacity);
    Mesh {
        vertices: vertices
            .map(|(at, opacity)| Vertex {
                pos: to_screen(*at),
                uv: WHITE_UV,
                color: color.gamma_multiply(part.of(*opacity)),
            })
            .collect(),
        indices: layer.triangles.as_flattened().to_vec(),
        texture_id: TextureId::default(),
    }
}

/// A bird or a stage, if its mesh and its picture belong together.
fn picture(
    layer: &Layer,
    sticker: &Sticker,
    shown: impl Fn(f32) -> f32,
    to_screen: &dyn Fn(Point) -> Pos2,
) -> Option<egui::Shape> {
    if layer.points.len() != sticker.uv.len() {
        return None;
    }
    let opacity = layer.opacity.iter().copied().chain(std::iter::repeat(1.0));
    let vertices = layer.points.iter().zip(&sticker.uv).zip(opacity);
    let mesh = Mesh {
        vertices: vertices
            .map(|((at, uv), opacity)| Vertex {
                pos: to_screen(*at),
                uv: pos2(uv.x, uv.y),
                color: Color32::WHITE.gamma_multiply(shown(opacity)),
            })
            .collect(),
        indices: sticker.triangles.clone(),
        texture_id: sticker.texture.id(),
    };
    Some(mesh.into())
}

impl Scenes {
    /// Whether the scene that was ordered last is on the screen and covers the one before.
    fn has_come(&self) -> bool {
        self.since().is_none() && self.share == 1.0
    }

    /// Takes an answer of the studio.
    pub fn take(&mut self, ctx: &Context, answer: Answer, bytes: Option<Vec<u8>>) {
        let bytes = bytes.unwrap_or_default();
        let texture = |name: &str, [width, height]: [u32; 2], pixels: &[u8]| {
            let size = [width as usize, height as usize];
            let image = ColorImage::from_rgba_premultiplied(size, pixels);
            ctx.load_texture(name, image, SMOOTH)
        };
        // The pixels of a picture, and after them its mesh.
        let sticker = |name: &str, version: u32, size: [u32; 2]| {
            let pixels = 4 * (size[0] * size[1]) as usize;
            let (pixels, mesh) = bytes.split_at_checked(pixels)?;
            let mesh = read(mesh)?.pop();
            let (uv, triangles) = mesh
                .map(|mesh| (mesh.points, mesh.triangles))
                .unwrap_or_default();
            Some(Sticker {
                version,
                texture: texture(name, size, pixels),
                uv,
                triangles: triangles.into_flattened(),
            })
        };
        match answer {
            Answer::Planned(plan) => {
                let asked = self.asked.as_ref();
                if let Some(asked) = asked.filter(|asked| asked.number == plan.number) {
                    self.coming = Some(Set::new(*plan, asked.wish.clone()));
                }
            }
            Answer::Stage {
                number,
                is_front,
                size,
            } => {
                if let Some(set) = self.set(number) {
                    match is_front {
                        true => set.front = Some(texture("scene", size, &bytes)),
                        false => set.behind = sticker("scene", 0, size),
                    }
                }
            }
            Answer::Bird {
                bird,
                version,
                size,
            } => {
                if let Some(sticker) = sticker("bird", version, size) {
                    self.stickers.insert(bird, sticker.into());
                }
            }
            Answer::Explained(number, explained) => {
                if let Some((set, marks)) = self.set(number).zip(read(&bytes)) {
                    set.explained = Some((*explained, marks));
                }
            }
            Answer::Frame {
                number,
                frame,
                is_explained,
            } => {
                let set = self.set(number);
                let set = set.filter(|set| set.is_explained == is_explained);
                if let Some((set, layers)) = set.zip(read(&bytes)) {
                    set.frames.put(frame, layers);
                }
            }
        }
    }

    /// Whether this is the photo behind the scene.
    pub fn has_asked(&self, photo: u32) -> bool {
        let own = self.photo.as_ref();
        own.is_some_and(|own| own.number == photo)
    }

    /// Takes the photo that is behind the scene.
    pub fn see(&mut self, detail: Result<Detail, String>) {
        if let Some(photo) = &mut self.photo {
            photo.state = match detail {
                Ok(detail) => State::Here(detail.pixels),
                Err(_) => State::Missing,
            };
        }
    }

    /// Nobody answers any more what was asked before other photos were opened.
    pub fn ask_again(&mut self) {
        let is_open = |photo: &mut Photo| matches!(photo.state, State::Asked | State::Missing);
        self.photo.take_if(is_open);
    }

    fn set(&mut self, number: u64) -> Option<&mut Set> {
        let sets = self.coming.iter_mut().chain(&mut self.shown);
        let mut sets = sets.chain(&mut self.before);
        sets.find(|set| set.plan.number == number)
    }

    /// The studio has to be opened again, and does not know anything any more.
    pub fn forget(&mut self) {
        (self.asked, self.coming, self.photo) = (None, None, None);
        self.stickers.clear();
    }

    /// Since when somebody waits for a scene.
    pub fn since(&self) -> Option<f64> {
        let asked = self.asked.as_ref()?;
        let is_there = |set: &Set| set.plan.number == asked.number;
        (!self.shown.as_ref().is_some_and(is_there)).then_some(asked.since)
    }

    /// The scene on the screen, if birds are in it and no other one is coming.
    pub fn finished(&self) -> Option<Film> {
        let shown = self.shown.as_ref().filter(|_| self.since().is_none())?;
        let has_birds = !shown.plan.actors.is_empty();
        has_birds.then(|| Film {
            number: shown.plan.number,
            wish: shown.wish.clone(),
            is_explained: shown.is_explained,
        })
    }

    /// How many birds are in the scene.
    pub fn count(&self) -> usize {
        self.shown.as_ref().map_or(0, |set| set.plan.actors.len())
    }

    /// The reasons why birds are not in the scene, with how many there are for each. The most common one is the first.
    pub fn left_out(&self) -> Vec<(&Reason, usize)> {
        let all = self.shown.iter().flat_map(|set| &set.plan.left_out);
        let mut reasons: Vec<(&Reason, usize)> = Vec::new();
        for (_, why) in all {
            // How sure the model is differs from bird to bird.
            let is_same = |other: &Reason| (&other.known, &other.so) == (&why.known, &why.so);
            match reasons.iter_mut().find(|(other, _)| is_same(other)) {
                Some((_, count)) => *count += 1,
                None => reasons.push((why, 1)),
            }
        }
        reasons.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
        reasons
    }

    /// The birds that are not in the scene, and why.
    pub fn without_place(&self) -> Vec<(u32, String)> {
        let all = self.shown.iter().flat_map(|set| &set.plan.left_out);
        all.map(|(bird, why)| (*bird, why.known.clone())).collect()
    }

    /// Why a bird does what it does or is left out, and why it is this picture.
    pub fn reasons(&self, bird: Option<u32>) -> &[Reason] {
        let Some(set) = &self.shown else {
            return &[];
        };
        match bird {
            Some(bird) => match set.acting(bird) {
                Some(k) => &set.plan.actors[k].reasons,
                None => {
                    let mut all = set.plan.left_out.iter();
                    let why = all.find(|(other, _)| *other == bird);
                    why.map_or(&[], |(_, why)| std::slice::from_ref(why))
                }
            },
            None => &set.plan.reasons,
        }
    }

    /// Goes on, and shows the next scene once it is complete. Returns whether anything moves.
    fn tick(&mut self, ui: &Ui, live: Option<&Desk>, is_paused: bool, is_explained: bool) -> bool {
        let now = ui.input(|input| input.time);
        let seconds = (now - self.last).clamp(0.0, 0.1) as f32;
        self.last = now;
        let (mut is_same, mut keeps_places) = (false, false);
        let mut is_new = self.share < 1.0;
        if let Some((coming, shown)) = self.coming.as_mut().zip(self.shown.as_ref()) {
            // Only its pictures are others.
            is_same = coming.wish == shown.wish;
            keeps_places = coming.wish.has_places_of(&shown.wish);
            if keeps_places {
                // It goes on where it is.
                coming.frames.follow(&shown.frames);
            }
        }
        let coming = self.coming.as_mut();
        if coming.is_some_and(|coming| coming.is_complete(&self.stickers)) {
            is_new = true;
            let before = std::mem::replace(&mut self.shown, self.coming.take());
            let is_sudden = is_same || crate::is_calm();
            self.before = before.filter(|_| !is_sudden);
            self.keeps_places = keeps_places;
            self.share = if is_sudden { 1.0 } else { 0.0 };
            let birds = self.shown.iter().flat_map(|set| &set.plan.birds);
            let birds = Vec::from_iter(birds.map(|(bird, _)| *bird));
            self.stickers.retain(|bird, _| birds.contains(bird));
        }
        let fade = self.before.as_ref().map_or(APPEAR, |_| FADE);
        self.share = (self.share + seconds / fade).min(1.0);
        if self.share == 1.0 {
            self.before = None;
        }
        let stage = self.shown.as_ref().or(self.coming.as_ref());
        let has_stage = stage.is_some_and(|set| set.behind.is_some());
        let is_appearing = has_stage && self.place < 1.0;
        self.place = match has_stage {
            true if crate::is_calm() => 1.0,
            true => (self.place + seconds / APPEAR).min(1.0),
            false => 0.0,
        };
        if !is_paused {
            let missed = self
                .shown
                .as_mut()
                .is_some_and(|set| set.frames.go_on(seconds));
            self.rate.missed += u32::from(missed);
            self.before.as_mut().map(|set| set.frames.go_on(seconds));
        }
        if let Some(live) = live {
            // The one before also goes on until it is covered.
            let sets = self.shown.iter_mut().chain(&mut self.coming);
            for set in sets.chain(&mut self.before) {
                set.order(live, is_explained);
            }
        }
        let has_birds = self
            .shown
            .as_ref()
            .is_some_and(|set| !set.plan.actors.is_empty());
        // When it has come, the next one can be ordered.
        has_birds && !is_paused || self.shown.is_some() && is_new || is_appearing
    }
}

/// A background that was touched.
enum Chosen {
    Scenery(Option<Scenery>),
    /// One of the person's photos, by its number.
    Photo(u32),
    /// Another one of these.
    Other,
}

/// The photo behind a scene, and where birds have a place in it.
fn place_of(photo: &Option<Background>) -> Option<(u32, &Stage)> {
    photo.as_ref().map(|photo| (photo.number, &photo.stage))
}

/// What a bird does depends on its photo, and not on when beaker found it.
fn key_of(collection: &Collection, Item { photo, bird }: Item) -> u64 {
    // The photo may be closed.
    let photo = collection.photos.get(photo);
    let name = photo.map(|photo| photo.file_name()).unwrap_or_default();
    beaker_animation::key(&name, bird.unwrap_or_default())
}

/// How large the previews of backgrounds are.
fn side_of(ui: &Ui, is_desk: bool) -> f32 {
    widgets::touch_height(ui).max(if is_desk { 56.0 } else { 38.0 })
}

/// How many pictures a second the screen shows while the scene plays, for people who test beaker on their phones: `?fps` in the
/// address.
#[derive(Default)]
struct Rate {
    times: VecDeque<f64>,
    /// How often a frame was not there when it was needed.
    missed: u32,
}

impl Rate {
    fn paint(&mut self, painter: &Painter, canvas: Rect, now: f64, ahead: u32, is_paused: bool) {
        let text = if is_paused {
            self.times.clear();
            "paused".into()
        } else {
            self.times.push_back(now);
            while self.times.len() > 2 && now - self.times[0] > 1.0 {
                self.times.pop_front();
            }
            let rate = (self.times.len() - 1) as f64 / (now - self.times[0]).max(0.001);
            format!("{rate:.0} fps · {ahead} ahead · {} late", self.missed)
        };
        let size = why::size(painter, &text);
        let place = Rect::from_min_size(canvas.min + vec2(8.0, 8.0), size);
        why::tag(painter, place, &text, 1.0);
    }
}

impl Collages {
    /// Whether the birds move through a scene, and not in their places in the collage.
    pub(super) fn is_scene(&self) -> bool {
        self.choice.recipe.motion.way != Way::Places
    }

    /// Shows birds that move through a scene.
    pub(super) fn show_scene(&mut self, ui: &mut Ui, cx: &mut Cx, canvas: Rect) {
        self.let_go_of_collage();
        let response = ui.interact(canvas, ui.scope_id().with("canvas"), Sense::click());
        let name = format!("Scene: {}", count(self.scenes.count(), "bird"));
        response.widget_info(|| WidgetInfo::labeled(Role::Image, true, &name));
        self.order_scene(ui, cx, canvas);
        let (is_paused, is_explained) = (self.animation.is_paused(), cx.settings.shows_bones);
        let live = self.live.as_ref();
        let is_moving = self.scenes.tick(ui, live, is_paused, is_explained);
        if is_moving {
            ui.ctx().request_repaint_after(SOON);
        }
        let painter = ui
            .painter()
            .with_clip_rect(canvas.intersect(ui.clip_rect()));
        let Scenes {
            coming,
            shown,
            before,
            share,
            keeps_places,
            place,
            ..
        } = &self.scenes;
        if *share < 1.0 || shown.as_ref().is_none_or(|set| set.behind.is_none()) {
            painter.rect_filled(canvas, 0.0, paper());
        }
        let smooth = |share: f32| share * share * (3.0 - 2.0 * share);
        let (share, place) = (smooth(*share), smooth(*place));
        let blends = before.is_some() && *keeps_places;
        let (goes, comes) = match blends {
            true => (Part::Goes(1.0 - share), Part::Comes(share)),
            false => (Part::Over(1.0), Part::Over(share)),
        };
        let paint_stage = || {
            let share = if before.is_some() {
                share
            } else {
                share.max(place)
            };
            if let Some(set) = shown.as_ref().or(coming.as_ref()) {
                set.paint_stage(&painter, canvas, share);
            }
        };
        if let Some(before) = before {
            before.paint_stage(&painter, canvas, 1.0);
            // It is the same picture, but maybe in another wind.
            if blends {
                paint_stage();
            }
            before.paint(&painter, canvas, goes, shown.as_ref().filter(|_| blends));
        }
        if !blends {
            paint_stage();
        }
        // With the explanation, all paths can be seen.
        let held = self.held_bird().filter(|_| !is_explained);
        if let Some((set, bird)) = shown.as_ref().zip(held) {
            set.paint_path(&painter, canvas, bird, share);
        }
        let other = before.as_ref().filter(|_| blends);
        let layers = shown
            .as_ref()
            .map(|set| set.paint(&painter, canvas, comes, other));
        let mut birds = Vec::new();
        if let Some((set, layers)) = shown.as_ref().zip(layers) {
            let at = |at: Option<Pos2>| set.bird_at(&layers, canvas, at?);
            let touched = response
                .clicked()
                .then(|| at(response.interact_pointer_pos()));
            let area_of = |bird: u32| set.area_of(&layers, canvas, bird);
            let marked = self.held_bird().and_then(area_of);
            if is_paused {
                let all = set.plan.birds.iter();
                birds = all.filter_map(|(bird, _)| area_of(*bird)).collect();
            }
            if let Some(area) = marked {
                for (width, color) in [(4.5_f32, paper()), (2.0, blue())] {
                    let stroke = Stroke::new(width, color);
                    let kind = egui::StrokeKind::Middle;
                    painter.rect_stroke(area.expand(5.0), 8.0, stroke, kind);
                }
            }
            if is_explained {
                let pointer = ui.input(|input| input.pointer.hover_pos());
                let hovered = self.animation.rests_on(ui, &response, at(pointer));
                let hovered = hovered.filter(|bird| Some(*bird) != self.held_bird());
                let its = hovered.and_then(|bird| Some((bird, area_of(bird)?)));
                if let Some((bird, area)) = its {
                    let title = cx.collection.title_of(self.cast.item(bird));
                    let room = ui.ctx().content_rect().shrink(8.0);
                    why::beside(ui, area, room, &title, self.scenes.reasons(Some(bird)));
                }
            }
            if let Some(bird) = touched {
                let mut seats = self.seats().into_iter();
                let seat = seats.find(|seat| bird.is_some() && self.cast.mover(seat) == bird);
                let seat = seat.map(|seat| seat.id);
                self.held = if seat == self.held { None } else { seat };
            }
        }
        // Paper that is as light as the page needs an edge.
        let edge = Stroke::new(1.0_f32, hair());
        let kind = egui::StrokeKind::Outside;
        ui.painter().rect_stroke(canvas, 0.0, edge, kind);
        self.say_about_scene(ui, cx, canvas);
        self.drop_old_gif();
        #[cfg(test)]
        {
            self.scenes.canvas = Some(canvas);
        }
        if crate::shows_rate() {
            let now = ui.input(|input| input.time);
            let shown = self.scenes.shown.as_ref();
            let ahead = shown.map_or(0, |set| set.frames.ahead());
            let rate = &mut self.scenes.rate;
            rate.paint(&painter, canvas, now, ahead, is_paused);
        }
        if self.scenes.count() > 0 {
            self.offer_to_play(ui, cx, canvas, &birds);
        }
    }

    /// What can be chosen about a scene: the picture behind the birds. Below that, which birds are not in it, and why.
    pub(super) fn show_sceneries(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let is_desk = cx.frame.is_desk();
        let photo = self.choice.background;
        let now = self.choice.recipe.motion.scenery;
        let now = now.filter(|_| photo.is_none());
        let own = self.own_backgrounds(ui, cx, side_of(ui, is_desk));
        let previews = self.backdrops.previews(ui.ctx());
        let side = side_of(ui, is_desk);
        let mut chosen = None;
        row(ui, "sceneries", 4.0, is_desk, |row| {
            // In the middle beside the pictures.
            let above = (side - widgets::touch_height(row.ui).min(40.0)) / 2.0;
            let is_auto = photo.is_none() && now.is_none();
            let auto = |ui: &mut Ui| {
                ui.add_space(above);
                chip(ui, "Auto", is_auto)
            };
            if row.item(is_auto, |ui| ui.vertical(auto).inner) {
                chosen = Some(Chosen::Scenery(None));
            }
            for (number, name, picture) in &own {
                let is_now = photo == Some(*number);
                let paint = |painter: &Painter, place: Rect| {
                    painter.rect_filled(place, 6.0, field());
                    if let Some(Picture { texture, uv }) = *picture {
                        let picture = RectShape::filled(place, 6.0, Color32::WHITE);
                        painter.add(picture.with_texture(texture, uv));
                    }
                };
                if row.item(is_now, |ui| swatch(ui, name, side, RADIO, is_now, paint)) {
                    chosen = Some(Chosen::Photo(*number));
                }
            }
            let text = if own.is_empty() { "Your photo" } else { "" };
            let other = Button::new(text).icon(Some(Icon::Photos));
            let other = other.name("Your photo").font(sans(BODY));
            let other = other.height(widgets::touch_height(row.ui).min(40.0));
            let other = |ui: &mut Ui| {
                ui.add_space(above);
                other.show(ui).clicked()
            };
            if row.item(false, |ui| ui.vertical(other).inner) {
                chosen = Some(Chosen::Other);
            }
            if is_desk {
                row.ui.end_row();
            }
            for (k, &scenery) in Scenery::ALL.iter().enumerate() {
                let is_now = now == Some(scenery);
                let paint = |painter: &Painter, place: Rect| {
                    colored(Some(scenery.origin().color))(painter, place);
                    if let Some(previews) = previews {
                        let part = part(k, Scenery::ALL.len(), PREVIEWS_ACROSS);
                        let picture = RectShape::filled(place, 6.0, Color32::WHITE);
                        painter.add(picture.with_texture(previews.id(), part));
                    }
                };
                let name = title(scenery.name());
                if row.item(is_now, |ui| swatch(ui, &name, side, RADIO, is_now, paint)) {
                    chosen = Some(Chosen::Scenery(Some(scenery)));
                }
            }
        });
        match chosen {
            Some(Chosen::Scenery(scenery)) => self.commit(|choice| {
                choice.background = None;
                choice.recipe.motion.scenery = scenery;
            }),
            Some(Chosen::Photo(photo)) => self.commit(|choice| choice.background = Some(photo)),
            Some(Chosen::Other) => cx.act(Action::Enter(Step::Background)),
            None => {}
        }
        ui.add_space(if is_desk { 12.0 } else { 6.0 });
        // Nobody knows who has no place before all have come.
        let left_out = match cx.status.wait.is_on() {
            true => Vec::new(),
            false => self.scenes.left_out(),
        };
        let count = left_out.iter().map(|(_, count)| count).sum::<usize>();
        let say = |ui: &mut Ui| {
            if !is_desk && left_out.len() > 1 {
                // A phone has room for one line.
                super::quiet(ui, &format!("{count} left out. \"Birds\" shows why."));
                return false;
            }
            let mut is_touched = false;
            for (why, count) in &left_out {
                let text = format!("{count} left out: {}", why.known.to_lowercase());
                if photo.is_some() && why.known.ends_with(MARKED) {
                    is_touched |= why::link(ui, &text);
                    continue;
                }
                super::quiet(ui, &text);
            }
            is_touched
        };
        let places = |ui: &mut Ui| {
            let height = widgets::touch_height(ui).min(36.0);
            let button = Button::new("Places for birds").font(sans(BODY));
            button.height(height).show(ui).clicked()
        };
        let is_touched = if photo.is_none() {
            say(ui)
        } else if is_desk {
            let is_touched = places(ui);
            ui.add_space(8.0);
            is_touched | say(ui)
        } else {
            let row = ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 10.0;
                places(ui) | say(ui)
            });
            row.inner
        };
        if is_touched {
            cx.act(Action::Enter(Step::Places));
        }
        if cx.settings.shows_bones && is_desk {
            ui.add_space(12.0);
            why::list(ui, self.scenes.reasons(None));
        }
    }

    /// The photos that were chosen for the background before, with their names and their pictures in a row of this height.
    fn own_backgrounds(
        &self,
        ui: &Ui,
        cx: &mut Cx,
        side: f32,
    ) -> Vec<(u32, String, Option<Picture>)> {
        let all = self.choice.bands.keys().map(|&number| {
            let photo = self.cast.item(number).photo;
            let own = &cx.collection.photos[photo];
            let name = own.file_name();
            let middle = own.size().map(|[width, height]| {
                let side = width.min(height);
                PixelRect {
                    x: (width - side) / 2,
                    y: (height - side) / 2,
                    width: side,
                    height: side,
                }
            });
            (
                number,
                name,
                cx.picture(ui, vec2(side, side), photo, middle),
            )
        });
        all.collect()
    }

    fn say_about_scene(&mut self, ui: &mut Ui, cx: &mut Cx, canvas: Rect) {
        let time = ui.input(|input| input.time);
        if self.gives_up() {
            let problem = format!("This does not work: {}", super::STOPPED);
            pill(ui, canvas, &problem, None);
            return;
        }
        let waiting = self.scenes.since().map(|since| time - since);
        if let Some(since) = waiting {
            let photo = self.choice.background;
            let photo = photo.and(self.scenes.photo.as_ref());
            if photo.is_some_and(|photo| matches!(photo.state, State::Missing)) {
                let text = "This photo cannot be read";
                if pill(ui, canvas, text, Some("Another background")) {
                    cx.act(Action::Enter(Step::Background));
                }
                return;
            }
            // The line below the page is enough.
            if !cx.status.wait.is_on() {
                busy(ui, canvas, since);
            }
            let missing = self
                .scenes
                .coming
                .as_ref()
                .filter(|set| set.behind.is_none());
            let missing = missing.and_then(|set| set.plan.scenery);
            if missing.is_some_and(|scenery| is_missing(scenery.name())) {
                let text = "The background did not load. Trying again…";
                pill(ui, canvas, text, None);
                return;
            }
        }
        let is_there = self.scenes.shown.is_some() && waiting.is_none();
        if is_there && self.offer_birds(ui, cx, canvas) {
            return;
        }
        let Some(shown) = &self.scenes.shown else {
            if self.scenes.place == 0.0 && waiting.is_none_or(|since| since > PATIENCE) {
                let text = match (&cx.status.program, self.is_waiting()) {
                    (Some(program), _) => program.text(),
                    (_, true) => "Reading your photos…".into(),
                    _ if self.present() == 0 => "These birds cannot be shown".into(),
                    _ => "Setting the scene…".into(),
                };
                let middle = Align2::CENTER_CENTER;
                let painter = ui.painter();
                painter.text(canvas.center(), middle, text, sans(BODY), pencil());
            }
            ui.ctx().request_repaint_after(Duration::from_millis(300));
            return;
        };
        if shown.plan.actors.is_empty() && waiting.is_none() {
            let text = "No bird has a place here";
            let button = match shown.wish {
                Wish { photo: Some(_), .. } => Some("Places for birds"),
                Wish { scenery, .. } => scenery.map(|_| "Another background"),
            };
            let is_photo = shown.wish.photo.is_some();
            if pill(ui, canvas, text, button) {
                match is_photo {
                    true => cx.act(Action::Enter(Step::Places)),
                    false => self.commit(|choice| choice.recipe.motion.scenery = None),
                }
            }
        } else if waiting.is_none() {
            self.hint(ui, cx, canvas);
        }
    }

    /// The birds that can be in a scene, with their seats. Each one comes when it is cut out and its joints are known, because a
    /// bird that is there shouldn't change any more.
    pub(super) fn movers(&self) -> Vec<(u32, u32)> {
        let seats = self.seats().into_iter();
        let movers = seats.filter_map(|seat| Some((seat.id, self.cast.mover(&seat)?)));
        movers.collect()
    }

    /// The scene in which the first birds got their places. Nobody may have looked at it since most of these birds were replaced
    /// by others: then it is `None`, and all of them get new places.
    fn last_base(&self, movers: &[(u32, u32)]) -> Option<&Wish> {
        let base = self.scenes.asked.as_ref()?.wish.base();
        let is_there = |one: &&Candidate| movers.iter().any(|(_, bird)| *bird == one.bird);
        let stay = base.birds.iter().filter(is_there).count();
        (2 * stay >= base.birds.len()).then_some(base)
    }

    /// Whether birds that can move still have to come into the scene.
    pub(super) fn scene_lacks_birds(&self) -> bool {
        let Some(asked) = &self.scenes.asked else {
            return true;
        };
        let known = &asked.wish.birds;
        let is_new = |(_, bird): &(u32, u32)| !known.iter().any(|one| one.bird == *bird);
        self.movers().iter().any(is_new)
    }

    /// The scene to which birds come now, or from which some go.
    pub(super) fn base_of_scene(&self) -> Option<Base> {
        let last = &self.scenes.asked.as_ref()?.wish;
        let mut base = match &self.choice.base {
            Some(base) => base.clone(),
            None => {
                let wish = Box::new(self.last_base(&self.movers())?.clone());
                let (most, others) = (wish.most, Vec::new());
                Base { wish, most, others }
            }
        };
        // There may be no place for so many.
        let is_shown = self.scenes.since().is_none() && !self.is_open() && last.most == base.most;
        if is_shown {
            base.most = self.scenes.count();
        }
        Some(base)
    }

    /// What a bird of the scene on the screen does, and everything that it can do there.
    pub fn acting(&self, bird: u32) -> Option<&Acting> {
        let set = self.scenes.shown.as_ref()?;
        set.acting(bird).map(|k| &set.plan.actors[k])
    }

    /// Changes what a person wants of a bird. The others keep their places.
    pub(super) fn ask_of(&mut self, bird: u32, change: impl FnOnce(&mut OfBird)) {
        let base = self.base_of_scene();
        let all = self.scenes.asked.iter().flat_map(|asked| {
            let is_new = |one: &&Candidate| !asked.wish.base().has(one.bird);
            asked.wish.birds.iter().filter(is_new)
        });
        let since = all.count();
        self.commit(|choice| {
            let wish = choice.ask_of(bird, change);
            if let Some(mut base) = base {
                base.change(bird, wish, since);
                choice.base = Some(base);
            }
        });
    }

    /// The seats of the birds that are in the scene on the screen.
    pub(super) fn seats_in_scene(&self) -> Vec<u32> {
        let actors = self.scenes.shown.iter().flat_map(|set| &set.plan.actors);
        let there = Vec::from_iter(actors.filter_map(|actor| actor.birds.first()));
        let seats = self.seats().into_iter();
        let is_there = |bird: u32| there.contains(&&bird);
        let seats = seats.filter(|seat| self.cast.mover(seat).is_some_and(is_there));
        seats.map(|seat| seat.id).collect()
    }

    /// How many birds beaker can still find, as long as it looks for more.
    fn coming_to_scene(&self, cx: &Cx) -> usize {
        match self.is_growing {
            true => self.cast.to_come(cx),
            false => 0,
        }
    }

    /// Orders another scene if what it depends on has changed.
    fn order_scene(&mut self, ui: &Ui, cx: &mut Cx, canvas: Rect) {
        let Some(live) = self.live.as_ref().filter(|_| !self.gives_up()) else {
            return;
        };
        if let Some(number) = self.choice.background {
            let known = self.scenes.photo.as_mut();
            if let Some(photo) = known.filter(|photo| photo.number == number) {
                photo.state = match std::mem::replace(&mut photo.state, State::Given) {
                    State::Here(pixels) => {
                        live.put_behind(number, pixels);
                        State::Given
                    }
                    state => state,
                };
            } else if let Some(excerpt) = self.excerpt_of_background(cx, number) {
                let state = State::Asked;
                self.scenes.photo = Some(Photo { number, state });
                cx.act(excerpt);
            }
        } else {
            // It may be there again when somebody chooses it again.
            let is_missing = |photo: &mut Photo| matches!(photo.state, State::Missing);
            self.scenes.photo.take_if(is_missing);
        }
        let coming = self.scenes.coming.as_ref();
        let chosen = coming.and_then(|set| set.plan.scenery);
        if let Some(scenery) = chosen {
            self.backdrops.fetch(scenery, live);
        }
        let time = ui.input(|input| input.time);
        let mut ready = self.movers();
        // Those that will be in the collage, as far as anybody knows now.
        let sure = self.present() + self.coming_to_scene(cx);
        let to_come = sure.saturating_sub(ready.len());
        if ready.is_empty() {
            return;
        }
        if self.scenes.asked.is_none() {
            let (waited, is_quick) = self.scenes.patience.wait(to_come, time);
            let is_enough = ready.len() >= enough(ENOUGH.min(sure), waited);
            if !is_enough || is_quick && !self.is_growing {
                return;
            }
        }
        let motion = self.motion();
        let [width, height] = self.format(cx.frame).size(self.screen);
        let times = LONGEST / width.max(height) as f32;
        let settled = self.settled();
        let base = settled.base.as_ref().map(|base| &*base.wish);
        let base = base.or_else(|| self.last_base(&ready));
        let birds = ready.iter().map(|(_, bird)| *bird);
        let of_base = base.iter().flat_map(|base| &base.birds);
        let birds = birds.chain(of_base.map(|one| one.bird));
        let photo = self.background_of_scene(cx.collection, birds);
        let scenery = motion.scenery.filter(|_| photo.is_none());
        let plot = motion.way.plot();
        let base = base.filter(|base| {
            let is_same = (base.plot, base.seed, base.scenery) == (plot, motion.seed, scenery);
            settled.base.is_some() || is_same && place_of(&base.photo) == place_of(&photo)
        });
        if let Some(old) = base.and(self.scenes.asked.as_ref()) {
            // They come one after the other, and nobody makes room for one that comes later.
            let place = |bird: u32| old.wish.birds.iter().position(|one| one.bird == bird);
            ready.order_by_key(|(_, bird)| place(*bird).unwrap_or(usize::MAX));
        }
        let its = |(_, bird): &(u32, u32)| {
            let item = self.cast.item(*bird);
            Candidate {
                bird: *bird,
                key: key_of(cx.collection, item),
                names: cx.collection.name(item).1.map(Names::from),
            }
        };
        let is_ready = |bird: &u32| ready.iter().any(|(_, ready)| ready == bird);
        let fixes = self.choice.fixes.iter();
        let wanted = &self.choice.wanted;
        // Until a bird that somebody has put in can move, nobody else comes in its place.
        let waits = |seat: &Seat| {
            base.is_some() && wanted.contains(&seat.id) && self.cast.mover(seat).is_none()
        };
        let waiting = self.seats().into_iter().filter(waits).count();
        let mut wish = Wish {
            birds: ready.iter().map(its).collect(),
            fixes: fixes
                .filter(|(bird, _)| is_ready(bird))
                .map(|(bird, fix)| (*bird, fix.clone()))
                .collect(),
            scenery,
            photo,
            plot,
            lively: motion.lively,
            most: settled.most().saturating_sub(waiting).max(1),
            to_come: base.map_or(to_come, |base| base.to_come),
            wanted: (ready.iter())
                .filter(|(seat, _)| wanted.contains(seat))
                .map(|(_, bird)| *bird)
                .collect(),
            seed: motion.seed,
            size: [width, height].map(|side| (side as f32 * times).round() as u32),
            wishes: (settled.wishes.iter())
                .filter(|(bird, _)| is_ready(bird))
                .map(|(bird, wish)| (*bird, *wish))
                .collect(),
            base: base.cloned().map(Box::new),
            others: (settled.base.iter())
                .flat_map(|base| base.others.iter().copied())
                .collect(),
        };
        let birds = |wish: &Wish| (wish.birds.clone(), wish.most, wish.wanted.clone());
        if wish.others.is_empty() && base.is_some_and(|base| birds(base) == birds(&wish)) {
            // Nobody has come or gone.
            wish.base = None;
        }
        let pixels = ui.pixels_per_point();
        let view = [canvas.width(), canvas.height()];
        let view = view.map(|side| ((side * pixels).round() as u32).max(16));
        let cut = ready.iter().filter(|(_, bird)| self.cast.is_cut(*bird));
        let cut = cut.count();
        let is_due = self.scenes.asked.as_ref().is_none_or(|asked| {
            let old = &asked.wish;
            let chosen = |wish: &Wish| {
                let Wish { plot, seed, .. } = *wish;
                (plot, seed, wish.scenery, wish.size, wish.lively, wish.most)
            };
            let is_chosen = chosen(old) != chosen(&wish)
                || place_of(&old.photo) != place_of(&wish.photo)
                || (&old.wanted, &old.wishes, &old.others)
                    != (&wish.wanted, &wish.wishes, &wish.others);
            let is_other = |one: &Candidate| {
                !is_ready(&one.bird) || old.fixes.get(&one.bird) != wish.fixes.get(&one.bird)
            };
            // Nobody has to wait for what a person has decided. All others come as soon as the last ones are there, and if there
            // is no room for more, all that are left come at the end.
            let is_time = !self.is_open() || self.scenes.count() < wish.most;
            is_chosen
                || old.birds.iter().any(is_other)
                || self.scenes.has_come()
                    && is_time
                    && (&old.birds, asked.cut, asked.view) != (&wish.birds, cut, view)
        });
        if !is_due {
            return;
        }
        let number = self.scenes.asked.as_ref().map_or(0, |asked| asked.number);
        let shown = self.scenes.shown.as_ref().map_or(0, |set| set.plan.number);
        let number = number.max(shown) + 1;
        live.order(Any::Scene(Order::Plan {
            number,
            wish: wish.clone().into(),
            view,
            font: (SMALL - 1.0) * wish.size[0] as f32 / canvas.width(),
            shown,
            has: (self.scenes.stickers.values())
                .map(|sticker| sticker.version)
                .collect(),
        }));
        self.scenes.patience.end();
        self.scenes.coming = None;
        self.scenes.asked = Some(Asked {
            number,
            since: time,
            wish,
            view,
            cut,
        });
    }
}

#[cfg(test)]
impl Collages {
    pub fn way(&self) -> Way {
        self.choice.recipe.motion.way
    }

    pub fn set_way(&mut self, way: Way) {
        self.choice.recipe.motion.way = way;
    }

    /// Whether the first scene or the next one doesn't cover everything yet.
    pub fn is_scene_appearing(&self) -> bool {
        self.scenes.shown.is_some() && self.scenes.share < 1.0
    }

    /// Whether the scene that was ordered last is on the screen and has all frames that were ordered.
    pub fn is_scene_done(&self) -> bool {
        let shown = self.scenes.shown.as_ref();
        let has_all = shown.is_some_and(|set| set.frames.is_full());
        let is_last = self.scenes.since().is_none() && self.cast.joined().is_none();
        is_last && self.scenes.share == 1.0 && has_all
    }

    /// Whether the studio still works on the scene that was ordered last.
    pub fn is_scene_coming(&self) -> bool {
        self.scenes.since().is_some()
    }

    /// Whether a scene is on the screen, and no other one comes.
    pub fn is_scene_covering(&self) -> bool {
        self.scenes.shown.is_some() && self.scenes.has_come()
    }

    /// What the scene on the screen depends on.
    pub fn wish_of_scene(&self) -> Wish {
        self.scenes.shown.as_ref().unwrap().wish.clone()
    }

    pub fn left_out_of_scene(&self) -> Vec<(u32, String)> {
        self.scenes.without_place()
    }

    /// How the birds are bent and where they are now, by their numbers.
    pub fn shapes_in_scene(&self) -> std::collections::BTreeMap<u32, Vec<Point>> {
        let set = self.scenes.shown.as_ref().unwrap();
        let layers = set.frames.layers().into_iter();
        let birds = layers.filter_map(|layer| Some((set.its(&layer)?.0, layer.points)));
        birds.collect()
    }

    pub fn count_in_scene(&self) -> usize {
        self.scenes.count()
    }

    pub fn seed(&self) -> u64 {
        self.choice.recipe.motion.seed
    }

    /// Takes a photo for the background, without saying where birds have a place in it.
    pub fn put_photo_behind(&mut self, photo: usize) {
        let item = crate::collection::Item { photo, bird: None };
        let number = self.cast.number(item);
        self.commit(|choice| {
            choice.background = Some(number);
            choice.bands.entry(number).or_default();
        });
    }

    /// Whether the birds are in front of a person's own photo.
    pub fn is_before_photo(&self) -> bool {
        let shown = self.scenes.shown.as_ref();
        shown.is_some_and(|set| set.wish.photo.is_some())
    }

    /// Whether the photo behind the scene was asked for and has not come.
    pub fn waits_for_photo(&self) -> bool {
        let photo = self.scenes.photo.as_ref();
        photo.is_some_and(|photo| matches!(photo.state, State::Asked))
    }

    pub fn photo_of(&self, bird: u32) -> usize {
        self.cast.item(bird).photo
    }

    pub fn scene_now(&self) -> Vec<Layer> {
        self.scenes.shown.as_ref().unwrap().frames.layers()
    }

    /// The first frame.
    pub fn scene_begins(&self) -> Vec<(Look, Vec<Point>)> {
        let first = self.scenes.shown.as_ref().unwrap().frames.first().iter();
        first
            .map(|layer| (layer.look, layer.points.clone()))
            .collect()
    }

    /// The birds that can be seen, and a point of each one on the screen.
    pub fn birds_in_scene(&self) -> Vec<(u32, [f32; 2])> {
        let (set, canvas) = (
            self.scenes.shown.as_ref().unwrap(),
            self.scenes.canvas.unwrap(),
        );
        let (layers, to_screen) = (set.frames.layers(), set.to_screen(canvas));
        let birds = layers.iter().filter_map(|layer| {
            let (bird, sticker) = set.its(layer)?;
            let corners = sticker.triangles.as_chunks::<3>().0.iter();
            let middles = corners.map(|corners| {
                let sum = corners.map(|k| to_screen(layer.points[k as usize]).to_vec2());
                ((sum[0] + sum[1] + sum[2]) / 3.0).to_pos2()
            });
            let mut middles = middles.filter(|at| canvas.contains(*at));
            let at = middles.find(|at| set.bird_at(&layers, canvas, *at) == Some(bird))?;
            Some((bird, at.into()))
        });
        birds.collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn birds_that_keep_their_places_stay_as_opaque_as_they_are() {
        for share in [0.0, 0.1, 0.5, 0.8, 1.0] {
            for opacity in [0.0, 0.3, 0.9, 1.0] {
                let (goes, comes) = (Part::Goes(1.0 - share), Part::Comes(share));
                let both = 1.0 - (1.0 - goes.of(opacity)) * (1.0 - comes.of(opacity));
                assert!((both - opacity).abs() < 0.021, "{share} {opacity} {both}");
            }
        }
    }
}
