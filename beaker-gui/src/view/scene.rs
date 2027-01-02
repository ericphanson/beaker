//! Birds that move, through a scene or in their places in a collage. The studio works out every frame ahead of time
//! (`crate::collage::studio::scene`), and this module has the clock and draws them. Between two frames, everything moves evenly, so
//! that it is as smooth as the screen. `docs/development/scenes.md` explains the scenes.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;
use std::time::Duration;

use beaker::collage::{Names, Point, Scenery};
use beaker::count;
use beaker::geometry::PixelRect;
use beaker_animation::scene::frame::read;
use beaker_animation::scene::paint::{Layer, Look};
use beaker_animation::scene::{Plot, Stage};
use beaker_animation::{Bone, Fix, Joint, Reason, Source};
use egui::epaint::{Mesh, Vertex, WHITE_UV};
use egui::{
    pos2, vec2, Align, Align2, Color32, ColorImage, Context, Id, Layout, Painter, Pos2, Rect, Role,
    Sense, Stroke, TextureHandle, TextureId, Ui, UiBuilder, WidgetInfo,
};

use super::backdrops::is_missing;
use super::frames::Frames;
use super::library::Shelf;
use super::stage::SMOOTH;
use super::{busy, is_choosing, pill, Collages, PATIENCE};
use crate::collage::animation::Pace;
use crate::collage::studio::scene::{
    Answer, Candidate, Explained, Jointed, Order, Planned, Sheet, Wish,
};
use crate::collage::studio::{Desk, Order as Any};
use crate::collage::Detail;
use crate::collection::{Collection, Item};
use crate::nav::Step;
use crate::stir::{self, Stir};
use crate::style::{blue, hair, paper, pencil, sans, BODY, SMALL};
use crate::tiles::Picture;
use crate::view::{Action, Cx};
use crate::widgets::{self, Button, Slider, Turned};
use crate::{bones, why};

/// How long a scene needs to cover the last one, and how long the first one needs to appear, in seconds.
const FADE: f32 = 1.6;
const APPEAR: f32 = 0.8;
/// How long the birds of a collage need to begin to move, or to move in another way, in seconds.
const BEGIN: f32 = 0.6;
/// If a point of such a bird would go so far at once, in units, it goes there slowly.
const JUMP: f32 = 0.02;
/// The longer side of a scene in pixels. A GIF is as large.
const LONGEST: f32 = 800.0;
const NOBODY: &str = "These birds cannot be shown";
/// Screens show 60 pictures a second. Some can show more, which would only use up the battery.
pub const SOON: Duration = Duration::from_millis(14);
/// The side of a background in the panel on a computer. Five fit beside each other.
const SIDE: f32 = 52.0;

#[derive(Default)]
pub struct Scenes {
    /// The last one that was ordered, whether or not anybody still wants it.
    number: u64,
    asked: Option<Asked>,
    /// The last one that was planned, or that "Undo" goes back to. The next one always goes on from it, so that the place and the
    /// birds stay.
    base: Option<u64>,
    /// Since when it waits for the birds for which it chooses the place.
    waits: Option<f64>,
    /// Since when it waits for the places for birds in the person's photo.
    looks: Option<f64>,
    /// It is planned, and its pictures are on their way.
    coming: Option<Set>,
    shown: Option<Set>,
    /// What `shown` covers, and how much it does.
    before: Option<Set>,
    share: f32,
    /// Whether birds that are in both have the same places.
    keeps_places: bool,
    bent: Bent,
    photo: Option<Photo>,
    /// The newest picture of each bird.
    stickers: HashMap<u32, Arc<Sticker>>,
    /// The pictures in the order in which they suit the birds, and at which visit of the page that was so.
    suiting: (u64, Vec<Scenery>),
    last: f64,
    rate: Rate,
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
    of: Piece,
    view: [u32; 2],
    /// Whether a person waits for it, because they have changed something.
    is_wanted: bool,
    /// How many birds were cut out.
    cut: usize,
    /// As in `super::Asked`.
    fits: u32,
    joints: u32,
}

/// What a set shows: birds in a place, or those of a collage.
#[derive(Clone, PartialEq)]
enum Piece {
    Scene(Box<Wish>),
    Collage(Sheet),
}

impl Piece {
    fn scene(&self) -> Option<&Wish> {
        match self {
            Self::Scene(wish) => Some(wish),
            Self::Collage(_) => None,
        }
    }

    fn collage(&self) -> Option<&Sheet> {
        match self {
            Self::Collage(sheet) => Some(sheet),
            Self::Scene(_) => None,
        }
    }
}

/// The birds of a collage as they are bent now.
#[derive(Default)]
struct Bent {
    now: HashMap<u32, Shape>,
    /// Those that would have jumped when other frames came, as they were then.
    from: HashMap<u32, Shape>,
    /// Whether they go back to what they are in their photos.
    rests: bool,
    /// The furthest that any point went at once when other frames came.
    #[cfg(test)]
    jump: f32,
}

/// The corners of the mesh of a bird, and the ends of its bones, in units of the bird.
type Shape = [Vec<Point>; 2];

/// How far a point goes at most from one shape to the other. 0 if they don't belong to the same mesh.
fn furthest(from: &Shape, to: &Shape) -> f32 {
    let pairs = from.iter().zip(to).filter(|(a, b)| a.len() == b.len());
    let ways = pairs.flat_map(|(a, b)| a.iter().zip(b).map(|(a, b)| (*b - *a).length()));
    ways.fold(0.0, f32::max)
}

/// The picture of a bird, of a plant or of a stage, and the mesh over it.
struct Sticker {
    version: u32,
    texture: TextureHandle,
    uv: Vec<Point>,
    triangles: Vec<u32>,
}

/// A scene with its pictures.
struct Set {
    plan: Planned,
    of: Piece,
    /// The birds of a collage as they are in their photos, in the order of `Planned::birds`.
    meshes: Vec<Layer>,
    /// The picture behind the birds, and the part of it that is in front of them. Without a mesh if nothing in it moves.
    behind: Option<Sticker>,
    front: Option<Sticker>,
    /// In the order of `Planned::plants`.
    plants: Vec<Option<Sticker>>,
    /// In the order of `Planned::birds`, as soon as all are there.
    stickers: Vec<Option<Arc<Sticker>>>,
    explained: Option<(Explained, Vec<Layer>)>,
    frames: Frames,
    /// As in `Asked`. Otherwise it can wait until the last birds have appeared.
    is_wanted: bool,
    /// Whether bones and tags are in the frames that were ordered last.
    is_explained: bool,
}

impl Set {
    fn new(plan: Planned, meshes: Vec<Layer>, asked: &Asked) -> Self {
        let plants = plan.plants.iter().map(|_| None).collect();
        let frames = Frames::from(plan.best.unwrap_or_default());
        Self {
            plan,
            of: asked.of.clone(),
            meshes,
            behind: None,
            front: None,
            plants,
            stickers: Vec::new(),
            explained: None,
            frames,
            is_wanted: asked.is_wanted,
            is_explained: false,
        }
    }

    /// Whether it is a scene in front of this photo, or no photo is chosen.
    fn is_before(&self, photo: Option<u32>) -> bool {
        let wish = self.of.scene();
        wish.is_some_and(|wish| {
            let own = wish.photo.as_ref().map(|photo| photo.number);
            photo.is_none() || own == photo
        })
    }

    /// The shape of a bird of a collage in its photo.
    fn rest(&self, bird: usize) -> Shape {
        let ends = self.plan.jointed[bird].bones.iter();
        let ends = ends.flat_map(|bone| bone.ends).map(|end| end.at);
        [self.meshes[bird].points.clone(), ends.collect()]
    }

    /// The same in a frame, if the bird is in there.
    fn shape(&self, bird: usize, layers: &[Layer]) -> Option<Shape> {
        let frame = self.plan.jointed[bird].place.frame();
        let points = |look| {
            let layer = layers.iter().find(|layer| layer.look == look)?;
            Some(layer.points.iter().map(|at| frame.to_bird(*at)).collect())
        };
        Some([points(Look::Bird(bird))?, points(Look::Bones(bird))?])
    }

    /// Whether everything is there that it needs to be shown.
    fn is_complete(&mut self, stickers: &HashMap<u32, Arc<Sticker>>) -> bool {
        if self.of.collage().is_some() {
            return self.frames.is_ready();
        }
        let has_pictures = self.behind.is_some()
            && (self.front.is_some() || !self.plan.has_front)
            && self.plants.iter().all(Option::is_some)
            && self.frames.is_ready();
        let sticker = |(bird, version): &(u32, Option<u32>)| {
            let Some(version) = version else {
                return Some(None);
            };
            let sticker = stickers.get(bird).filter(|one| one.version == *version);
            sticker.map(|sticker| Some(sticker.clone()))
        };
        let all = has_pictures.then(|| self.plan.birds.iter().map(sticker).collect());
        let all: Option<Vec<_>> = all.flatten();
        let is_complete = all.is_some();
        self.stickers = all.unwrap_or_default();
        is_complete
    }

    /// Orders the frames that are needed next.
    fn order(&mut self, live: &Desk, is_explained: bool) {
        let is_explained = is_explained && self.of.scene().is_some();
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

    /// Draws the picture behind the birds, or the part of it in front of them, as the wind moves it in these layers.
    fn paint_stage(
        &self,
        painter: &Painter,
        canvas: Rect,
        part: &Option<Sticker>,
        layers: &[Layer],
        opacity: f32,
    ) {
        let Some(part) = part else {
            return;
        };
        let stage = layers.first().filter(|layer| layer.look == Look::Stage);
        let to_screen = self.to_screen(canvas);
        match stage.and_then(|stage| picture(stage, part, Color32::WHITE, |_| opacity, &to_screen))
        {
            Some(moved) => {
                painter.add(moved);
            }
            None => whole(painter, canvas, &part.texture, opacity),
        }
    }

    /// Draws its part of the birds, and of what is in front of them.
    fn paint(&self, painter: &Painter, canvas: Rect, layers: &[Layer], part: Part) {
        let to_screen = self.to_screen(canvas);
        let explained = self.explained.as_ref().filter(|_| self.is_explained);
        for mark in explained.iter().flat_map(|(_, marks)| marks) {
            if let Look::Plain(color) = mark.look {
                painter.add(plain(mark, color, part, &to_screen));
            }
        }
        for layer in layers {
            match layer.look {
                Look::Bird(bird) => {
                    let sticker = self.stickers.get(bird).and_then(Option::as_ref);
                    if let Some(sticker) = sticker {
                        let opacity = |opacity| part.of(opacity);
                        let answer = self.answer(painter.ctx(), layer, sticker, bird, &to_screen);
                        let on_screen = |at: Point| {
                            let at = to_screen(at);
                            answer.map_or(at, |(stir, pivot, height)| stir.at(at, pivot, height))
                        };
                        let tint = answer.map_or(Color32::WHITE, |(stir, ..)| stir.tint());
                        painter.extend(picture(layer, sticker, tint, opacity, &on_screen));
                    }
                }
                Look::Plain(color) => {
                    painter.add(plain(layer, color, part, &to_screen));
                }
                Look::Front => {
                    self.paint_stage(painter, canvas, &self.front, layers, part.of(1.0));
                }
                Look::Plant(plant) => {
                    if let Some(Some(sticker)) = self.plants.get(plant) {
                        let opacity = |opacity| part.of(opacity);
                        let mesh = picture(layer, sticker, Color32::WHITE, opacity, &to_screen);
                        painter.extend(mesh);
                    }
                }
                // Beaker's pictures have no birds of their own, and the stage is there already.
                Look::Own(_) | Look::Stage | Look::Bones(_) | Look::Tag(_) => {}
            }
        }
        if let Some((explained, _)) = explained.filter(|_| part.has_marks()) {
            self.explain(painter, explained, layers, &to_screen);
        }
    }

    /// What answers if a bird is tapped.
    fn id(bird: u32) -> Id {
        Id::unique("scene").with(bird)
    }

    /// How a bird answers to a tap in this frame, with its pivot and its height on the screen.
    fn answer(
        &self,
        ctx: &Context,
        layer: &Layer,
        sticker: &Sticker,
        bird: usize,
        to_screen: &dyn Fn(Point) -> Pos2,
    ) -> Option<(Stir, Pos2, f32)> {
        let stir = stir::now(ctx, Self::id(self.plan.birds[bird].0))?;
        // It is also bent, so the pivot is a point of its mesh.
        let [x, y] = stir.pivot;
        let away = |(own, _): &(&Point, &Point)| (own.x - x).hypot(own.y - y);
        let points = sticker.uv.iter().zip(&layer.points);
        let (_, pivot) = points.min_by(|a, b| away(a).total_cmp(&away(b)))?;
        let all = layer.points.iter().map(|at| to_screen(*at).y);
        let (top, bottom) = all.fold((f32::MAX, f32::MIN), |(top, bottom), y| {
            (top.min(y), bottom.max(y))
        });
        let stir = match self.its(layer) {
            Some(_) => stir,
            None => stir.mirrored(),
        };
        Some((stir, to_screen(*pivot), bottom - top))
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

/// A bird, a plant or a stage, if its mesh and its picture belong together.
fn picture(
    layer: &Layer,
    sticker: &Sticker,
    tint: Color32,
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
                color: tint.gamma_multiply(shown(opacity)),
            })
            .collect(),
        indices: sticker.triangles.clone(),
        texture_id: sticker.texture.id(),
    };
    Some(mesh.into())
}

impl Scenes {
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
                    if asked.of.scene().is_some() {
                        self.base = Some(plan.number);
                    }
                    let meshes = read(&bytes).unwrap_or_default();
                    self.coming = Some(Set::new(*plan, meshes, asked));
                }
            }
            Answer::Stage {
                number,
                is_front,
                size,
            } => {
                if let Some(set) = self.set(number) {
                    let sticker = sticker("scene", 0, size);
                    match is_front {
                        true => set.front = sticker,
                        false => set.behind = sticker,
                    }
                }
            }
            Answer::Plant {
                number,
                plant,
                size,
            } => {
                let picture = sticker("plant", 0, size);
                let set = self.set(number);
                if let Some(own) = set.and_then(|set| set.plants.get_mut(plant)) {
                    *own = picture;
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
        self.go_back(None);
        (self.photo, self.bent) = Default::default();
        self.stickers.clear();
    }

    /// The scene that is ordered next goes on from this one, and nobody needs the one that is being made.
    pub fn go_back(&mut self, base: Option<u64>) {
        (self.base, self.asked, self.coming) = (base, None, None);
    }

    /// The last scene, or the one from which it goes on if it isn't planned yet.
    pub fn last(&self) -> Option<u64> {
        self.base
    }

    /// Since when somebody waits for a scene.
    pub fn since(&self) -> Option<f64> {
        let asked = self.asked.as_ref();
        let is_there = |number| self.shows(|plan| plan.number == number);
        let asked = asked.filter(|asked| !is_there(asked.number));
        self.looks.or(asked.map(|asked| asked.since))
    }

    /// Whether a person waits for a scene, because there is none or they have changed something.
    fn is_wanted(&self) -> bool {
        let asked = self.asked.as_ref();
        self.scene().is_none() || asked.is_some_and(|asked| asked.is_wanted)
    }

    /// The scene on the screen, if it is no collage.
    fn scene(&self) -> Option<&Set> {
        self.shown.as_ref().filter(|set| set.of.scene().is_some())
    }

    /// The collage whose birds move, and the place of a bird in its lists.
    fn of_collage(&self, bird: u32) -> Option<(&Set, usize)> {
        let set = self.shown.as_ref().filter(|set| set.of.scene().is_none())?;
        let mut birds = set.plan.birds.iter();
        Some((set, birds.position(|(own, _)| *own == bird)?))
    }

    /// What is known about the joints of a bird of a collage.
    pub fn jointed(&self, bird: u32) -> Option<&Jointed> {
        let (set, k) = self.of_collage(bird)?;
        Some(&set.plan.jointed[k])
    }

    /// The bones of a bird of a collage as they are now, in its units.
    pub fn bones(&self, bird: u32) -> Vec<Bone> {
        let now = self.bent.now.get(&bird);
        let known = self.jointed(bird).zip(now);
        let Some((mut bones, [_, now])) = known.map(|(known, now)| (known.bones.clone(), now))
        else {
            return Vec::new();
        };
        let ends = bones.iter_mut().flat_map(|bone| &mut bone.ends);
        for (end, at) in ends.zip(now) {
            end.at = *at;
        }
        bones
    }

    /// The joints of a bird of a collage that a person can move, and where they are now, in its units.
    pub fn joints(&self, bird: u32) -> Vec<(Joint, Point)> {
        let ends = self.bones(bird);
        let ends = Vec::from_iter(ends.into_iter().flat_map(|bone| bone.ends));
        let joints = self.jointed(bird).into_iter().flat_map(|own| &own.joints);
        let joints = joints.map(|end| {
            let now = ends.iter().find(|now| now.joint == end.joint);
            (end.joint, now.unwrap_or(end).at)
        });
        joints.collect()
    }

    /// The picture of a bird of a collage, bent as the bird is now. `area` is what the picture shows, in units of the bird.
    pub fn bend(
        &self,
        bird: u32,
        texture: TextureId,
        [left, top, width, height]: [f32; 4],
        on_screen: &dyn Fn(Point) -> Pos2,
    ) -> Option<Mesh> {
        let (set, k) = self.of_collage(bird)?;
        let ([now, _], rest) = (self.bent.now.get(&bird)?, &set.meshes[k]);
        let mut mesh = Mesh::with_texture(texture);
        let vertices = now.iter().zip(&rest.points);
        mesh.vertices = Vec::from_iter(vertices.map(|(at, rest)| Vertex {
            pos: on_screen(*at),
            uv: pos2((rest.x - left) / width, (rest.y - top) / height),
            color: Color32::WHITE,
        }));
        mesh.indices = rest.triangles.as_flattened().to_vec();
        Some(mesh)
    }

    /// Bends the birds of a collage as in the frames of this moment. One whose joints are others now stays as in its photo until there
    /// are frames with them.
    fn follow(&mut self, is_new: bool, fixes: &BTreeMap<u32, Fix>) {
        let set = self.shown.as_ref().filter(|set| set.of.scene().is_none());
        let sheet = set.and_then(|set| Some((set, set.of.collage()?)));
        let Some((set, sheet)) = sheet else {
            self.bent = Bent::default();
            return;
        };
        let layers = set.frames.layers();
        let share = self.share * self.share * (3.0 - 2.0 * self.share);
        let Bent {
            now,
            from,
            rests,
            #[cfg(test)]
            jump,
        } = &mut self.bent;
        let mut before = std::mem::take(now);
        for (k, (bird, _)) in set.plan.birds.iter().enumerate() {
            let is_fixed = sheet.fixes.get(bird) == fixes.get(bird);
            let rest = set.rest(k);
            let goal = set.shape(k, &layers).filter(|_| is_fixed && !*rests);
            let mut goal = goal.unwrap_or_else(|| rest.clone());
            let was = before.remove(bird);
            if is_new {
                let was = was.clone().unwrap_or(rest);
                match furthest(&was, &goal) > JUMP {
                    true => _ = from.insert(*bird, was),
                    false => _ = from.remove(bird),
                }
            }
            if let Some(from) = from.get(bird).filter(|_| is_fixed && share < 1.0) {
                for (goal, from) in goal.iter_mut().zip(from) {
                    for (to, from) in goal.iter_mut().zip(from) {
                        *to = *from + (*to - *from) * share;
                    }
                }
            }
            #[cfg(test)]
            if let Some(was) = was.filter(|_| is_new) {
                *jump = jump.max(furthest(&was, &goal));
            }
            now.insert(*bird, goal);
        }
    }

    /// The scene on the screen, unless another photo is behind it than the one that is chosen.
    fn before(&self, photo: Option<u32>) -> Option<&Set> {
        self.shown.as_ref().filter(|set| set.is_before(photo))
    }

    /// Whether the last scene in front of this photo has no place for some birds. Those that are in the photo already need none.
    fn lacks_places(&self, photo: Option<u32>) -> bool {
        let sets = self.coming.iter().chain(&self.shown);
        let mut sets = sets.filter(|set| Some(set.plan.number) == self.last());
        let last = sets.next().filter(|set| set.is_before(photo));
        last.is_some_and(|set| {
            let wish = set.of.scene();
            let there = wish.and_then(|wish| wish.photo.as_ref());
            let there = there.map(|photo| &photo.there);
            let is_there = |bird| there.is_some_and(|there| there.contains(bird));
            let mut left_out = set.plan.left_out.iter();
            left_out.any(|(bird, why)| why.from == Source::Stage && !is_there(bird))
        })
    }

    /// The number of what is on the screen, if birds are in it and nothing else is coming, and whether it is explained.
    pub fn finished(&self, is_scene: bool) -> Option<(u64, bool)> {
        let shown = self.shown.as_ref().filter(|_| self.since().is_none())?;
        let is_it = shown.of.scene().is_some() == is_scene && !shown.plan.actors.is_empty();
        is_it.then_some((shown.plan.number, shown.is_explained))
    }

    /// Whether something is true of the scene on the screen.
    pub fn shows(&self, is_so: impl Fn(&Planned) -> bool) -> bool {
        self.shown.as_ref().is_some_and(|set| is_so(&set.plan))
    }

    /// The picture of beaker behind the birds.
    pub fn scenery(&self) -> Option<Scenery> {
        self.shown.as_ref()?.plan.scenery
    }

    /// Whether no bird has a place in the last scene, and no more are to come.
    pub fn is_empty(&self) -> bool {
        let shown = self.shown.as_ref().filter(|_| self.since().is_none());
        let waits = |wish: &Wish| wish.expected > 0;
        shown.is_some_and(|set| set.plan.actors.is_empty() && !set.of.scene().is_some_and(waits))
    }

    /// Whether the last download of the picture that should be there has failed. It is tried again a few seconds later.
    pub fn is_stage_missing(&self) -> bool {
        let coming = self.coming.as_ref().filter(|set| set.behind.is_none());
        let scenery = coming.and_then(|set| set.plan.scenery);
        scenery.is_some_and(|scenery| is_missing(scenery.name()))
    }

    /// All pictures in which birds can move, from the one that suits these birds best, and empty until the first scene is there.
    /// The order stays during a visit of the page, also if more birds come.
    pub fn suiting(&mut self, visit: u64) -> &[Scenery] {
        let (last, all) = &mut self.suiting;
        // If a person has chosen the picture, birds that have no place in it don't count.
        let is_beakers = |wish: &Wish| wish.scenery.is_none() && wish.photo.is_none();
        let shown = (self.shown.as_ref()).and_then(|set| Some((set, set.of.scene()?)));
        let shown = shown.filter(|(_, wish)| all.is_empty() || *last != visit && is_beakers(wish));
        if let Some((set, _)) = shown {
            // Beaker doesn't choose the others by itself.
            let best = &set.plan.suiting;
            let others = Stage::sceneries().filter(|one| !best.contains(one));
            (*last, *all) = (visit, best.iter().copied().chain(others).collect());
        }
        all
    }

    /// How many birds are in the scene.
    pub fn count(&self) -> usize {
        self.scene().map_or(0, |set| set.plan.actors.len())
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

    /// Goes on, and shows the next set once it is complete. `fixes` are the corrected joints of the birds of a collage. Without them,
    /// these birds go back to what they are in their photos. Returns whether anything moves.
    pub fn tick(
        &mut self,
        ui: &Ui,
        live: Option<&Desk>,
        is_paused: bool,
        is_explained: bool,
        fixes: Option<&BTreeMap<u32, Fix>>,
    ) -> bool {
        let now = ui.input(|input| input.time);
        let seconds = (now - self.last).clamp(0.0, 0.1) as f32;
        self.last = now;
        let was_changing = self.share < 1.0;
        let (mut is_same, mut keeps_places, mut can_wait) = (false, false, false);
        if let Some((coming, shown)) = self.coming.as_mut().zip(self.shown.as_ref()) {
            // Only its pictures are others.
            is_same = coming.of == shown.of;
            keeps_places = coming.plan.keeps_places;
            if keeps_places && (coming.plan.best.is_none() || shown.plan.best.is_some()) {
                // It goes on where it is.
                coming.frames.follow(&shown.frames);
            }
            // Nothing stands still when other birds come by themselves.
            let is_early = was_changing || !coming.frames.can_go_on();
            can_wait = keeps_places && is_early && !coming.is_wanted;
        }
        let coming = self.coming.as_mut().filter(|_| !can_wait);
        let has_new = coming.is_some_and(|coming| coming.is_complete(&self.stickers));
        if has_new {
            let before = std::mem::replace(&mut self.shown, self.coming.take());
            let is_sudden = self.scene().is_some() && (is_same || crate::is_calm());
            // The birds of a collage are on the screen already.
            let covers = !is_sudden && self.scene().is_some();
            self.before = before.filter(|set| covers && set.of.scene().is_some());
            self.keeps_places = keeps_places;
            self.share = if is_sudden { 1.0 } else { 0.0 };
            let birds = self.shown.iter().flat_map(|set| &set.plan.birds);
            let birds = Vec::from_iter(birds.map(|(bird, _)| *bird));
            self.stickers.retain(|bird, _| birds.contains(bird));
        }
        let rests = fixes.is_none();
        let is_collage = self.shown.is_some() && self.scene().is_none();
        let was_resting = std::mem::replace(&mut self.bent.rests, rests);
        let is_other = is_collage && was_resting != rests;
        if is_other {
            self.share = 0.0;
        }
        let fade = match &self.before {
            _ if is_collage => BEGIN,
            Some(_) => FADE,
            None => APPEAR,
        };
        self.share = (self.share + seconds / fade).min(1.0);
        if self.share == 1.0 {
            self.before = None;
        }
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
        self.follow(has_new || is_other, fixes.unwrap_or(&BTreeMap::new()));
        if is_collage && rests && self.share == 1.0 {
            self.shown = None;
            // A scene can be on its way already.
            let is_of_collage = |asked: &mut Asked| asked.of.collage().is_some();
            if self.asked.take_if(is_of_collage).is_some() {
                self.coming = None;
            }
        }
        self.shown.is_some() && (!is_paused || was_changing || has_new || is_other)
    }

    /// Orders how the birds of the collage on the screen move, if that is not as it was ordered last. `joints` is how often joints have
    /// come.
    pub fn order_collage(&mut self, live: &Desk, time: f64, sheet: Sheet, joints: u32) {
        let asked = self.asked.as_ref();
        let old = asked.and_then(|asked| Some((asked.of.collage()?, asked.joints)));
        let is_settled = self.since().is_none();
        let is_wanted = old
            .as_ref()
            .is_none_or(|(old, _)| (&old.fixes, old.how) != (&sheet.fixes, sheet.how));
        let is_later = old.is_some_and(|(old, known)| {
            old.picture != sheet.picture || is_settled && known != joints
        });
        if !is_wanted && !is_later {
            return;
        }
        self.number += 1;
        live.order(Any::Scene(Order::Bend {
            number: self.number,
            sheet: sheet.clone().into(),
            shown: self.shown.as_ref().map_or(0, |set| set.plan.number),
        }));
        self.coming = None;
        self.asked = Some(Asked {
            number: self.number,
            since: time,
            of: Piece::Collage(sheet),
            view: [0; 2],
            is_wanted,
            cut: 0,
            fits: 0,
            joints,
        });
    }
}

#[cfg(test)]
impl Scenes {
    /// Whether these birds move on the screen as they were ordered to do last.
    pub fn has_come(&self, sheet: &Sheet, joints: u32) -> bool {
        let shown = self.shown.as_ref().filter(|_| self.since().is_none());
        let asked = self.asked.as_ref().filter(|asked| asked.joints == joints);
        let is_it = asked.is_some_and(|asked| asked.of.collage() == Some(sheet));
        is_it && shown.is_some_and(|set| set.frames.is_new())
    }

    pub fn jump(&mut self) -> f32 {
        std::mem::take(&mut self.bent.jump)
    }

    pub fn shape_of(&self, bird: u32) -> Option<Vec<Point>> {
        Some(self.bent.now.get(&bird)?[0].clone())
    }
}

/// What a bird does depends on its photo, and not on when beaker found it.
fn key_of(collection: &Collection, Item { photo, bird }: Item) -> u32 {
    // The photo may be closed.
    let photo = collection.photos.get(photo);
    let name = photo.map(|photo| photo.file_name()).unwrap_or_default();
    beaker_animation::key(&name, bird.unwrap_or_default())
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
    /// Shows birds that move through a scene.
    pub(super) fn show_scene(&mut self, ui: &mut Ui, cx: &mut Cx, canvas: Rect) {
        (self.touch, self.is_pressed, self.turning) = (None, false, None);
        let response = ui.interact(canvas, ui.scope_id().with("canvas"), Sense::click());
        let name = format!("Scene: {}", count(self.scenes.count(), "bird"));
        response.widget_info(|| WidgetInfo::labeled(Role::Image, true, &name));
        let (is_paused, is_explained) = (self.is_at_rest(), cx.settings.shows_bones);
        let live = self.live.as_ref();
        let is_moving = (self.scenes).tick(ui, live, is_paused, is_explained, None);
        // After that, or the scene would seem finished for one frame although the next one follows.
        self.order_scene(ui, cx, canvas);
        if is_moving {
            ui.ctx().request_repaint_after(SOON);
        }
        let painter = ui
            .painter()
            .with_clip_rect(canvas.intersect(ui.clip_rect()));
        let Scenes {
            before,
            share,
            keeps_places,
            ..
        } = &self.scenes;
        let photo = self.choice.background;
        let shown = self.scenes.before(photo);
        let before = before.as_ref().filter(|set| set.is_before(photo));
        if *share < 1.0 || shown.is_none_or(|set| set.behind.is_none()) {
            painter.rect_filled(canvas, 0.0, paper());
            self.paint_background(ui, cx, canvas);
        }
        let share = share * share * (3.0 - 2.0 * share);
        let blends = before.is_some() && *keeps_places;
        let (goes, comes) = match blends {
            true => (Part::Goes(1.0 - share), Part::Comes(share)),
            false => (Part::Over(1.0), Part::Over(share)),
        };
        let shown = shown.map(|set| (set, set.frames.layers()));
        let paint_stage = || {
            if let Some((set, layers)) = &shown {
                set.paint_stage(&painter, canvas, &set.behind, layers, share);
            }
        };
        if let Some(before) = before {
            let layers = before.frames.layers();
            before.paint_stage(&painter, canvas, &before.behind, &layers, 1.0);
            // It is the same picture, but maybe in another wind.
            if blends {
                paint_stage();
            }
            before.paint(&painter, canvas, &layers, goes);
        }
        if !blends {
            paint_stage();
        }
        if let Some((set, layers)) = shown {
            set.paint(&painter, canvas, &layers, comes);
            let at = |at: Option<Pos2>| set.bird_at(&layers, canvas, at?);
            // Beside all backgrounds, it only shows what the scene will look like.
            let is_touched = response.clicked() && !self.library.is_open();
            let touched = is_touched.then(|| at(response.interact_pointer_pos()));
            let area_of = |bird: u32| set.area_of(&layers, canvas, bird);
            let marked = self.held_bird().and_then(area_of);
            if !set.plan.actors.is_empty() {
                self.offer_to_play(ui, cx, canvas, area_of);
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
            if let Some(bird) = touched.flatten() {
                let way = stir::Way::of_bird(bird, self.cast.birds[bird as usize].about.pose);
                stir::tap(ui.ctx(), Set::id(bird), way);
            }
            if let (true, Some(bird)) = (is_choosing(cx), touched) {
                self.chooser.goal = bird.map(|bird| self.cast.item(bird));
            } else if let Some(bird) = touched {
                let mut seats = self.seats().into_iter();
                let seat = seats.find(|seat| seat.shown.is_some() && seat.shown == bird);
                let seat = seat.map(|seat| seat.id);
                self.held = if seat == self.held { None } else { seat };
            }
        }
        // Paper that is as light as the page needs an edge.
        let edge = Stroke::new(1.0_f32, hair());
        let kind = egui::StrokeKind::Outside;
        ui.painter().rect_stroke(canvas, 0.0, edge, kind);
        self.say_about_scene(ui, cx, canvas);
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
        if cx.nav.steps().is_empty() && cx.nav.over.is_none() {
            self.offer_places(cx, self.scenes.lacks_places(photo));
        }
    }

    /// What can be chosen about a scene: the picture behind the birds, and something about the place there.
    pub(super) fn show_sceneries(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let is_desk = cx.frame.is_desk();
        let side = widgets::touch_height(ui).max(if is_desk { SIDE } else { 0.0 });
        self.few(ui, cx, Shelf::Scenes, side, is_desk);
        ui.add_space(3.0);
        self.show_place(ui, cx);
        if cx.settings.shows_bones && is_desk {
            ui.add_space(12.0);
            why::list(ui, self.scenes.reasons(None));
        }
    }

    /// One line, which is there in every scene, so that nothing below it moves: what can be changed about the place where the birds
    /// are, and how many of them are left out.
    fn show_place(&mut self, ui: &mut Ui, cx: &mut Cx) {
        /// The room for a short text beside the light.
        const TEXT: f32 = 84.0;
        let height = if widgets::is_phone(ui) { 36.0 } else { 28.0 };
        let (_, place) = ui.allocate_space(vec2(ui.available_width(), height));
        let has_photo = self.choice.background.is_some();
        let (mut light, mut is_touched) = (None, false);
        let layout = Layout::left_to_right(Align::Center);
        let builder = UiBuilder::new().max_rect(place).layout(layout);
        ui.scope_builder(builder, |ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            if has_photo {
                let button = Button::new("Places for birds").font(sans(BODY));
                is_touched = button.height(height).show(ui).clicked();
            } else if self.scenes.shows(|plan| plan.has_light) {
                let size = vec2(place.width() - TEXT, height);
                light = ui.allocate_ui(size, |ui| self.light(ui, height)).inner;
            }
            if let Some(text) = self.say_left_out(ui, ui.available_width()) {
                super::quiet(ui, &text);
            }
        });
        self.turn_motion(light, |motion, value| motion.light = value.unwrap_or(1.0));
        if is_touched {
            cx.act(Action::Enter(Step::Places));
        }
    }

    /// How much of the light of the place the birds get.
    fn light(&self, ui: &mut Ui, height: f32) -> Option<Turned> {
        let value = self.choice.recipe.motion.light;
        let slider = Slider {
            name: "Light",
            value,
            text: &format!("Light {:.0}%", 100.0 * value),
            is_own: value != 1.0,
            step: 0.1,
            ends: [""; 2],
        };
        let (value, is_held) = slider.show_in(ui, height)?;
        let value = (20.0 * value).round() / 20.0;
        Some(match is_held {
            true => Turned::To(value),
            false => Turned::Done(value),
        })
    }

    /// How many birds are not in the scene, and why, if there is room for that.
    fn say_left_out(&self, ui: &Ui, room: f32) -> Option<String> {
        let left_out = self.scenes.left_out();
        let count = left_out.iter().map(|(_, count)| count).sum::<usize>();
        let short = format!("{count} left out");
        let why = match &left_out[..] {
            [] => return None,
            [(why, _)] => Some(format!("{short}: {}", why.known.to_lowercase())),
            _ => None,
        };
        let longer = why
            .into_iter()
            .chain([format!("{short}. \"Birds\" shows why.")]);
        let fits = |text: &String| {
            let text = ui
                .painter()
                .layout_no_wrap(text.clone(), sans(SMALL), pencil());
            text.size().x <= room
        };
        Some(longer.into_iter().find(fits).unwrap_or(short))
    }

    /// The plants on which the birds of a scene can sit.
    pub(super) fn show_plants(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let now = self.choice.recipe.motion.plants.clone();
        if let Some(plants) = self.plant_row(ui, cx, now.as_deref(), true) {
            self.commit(|choice| choice.recipe.motion.plants = plants);
        }
        let shown = self.scenes.scene().map(|set| &set.plan);
        let is_empty =
            self.scenes.since().is_none() && shown.is_some_and(|plan| plan.plants.is_empty());
        if is_empty && now.is_some() {
            // On a computer, there is some room below the pictures.
            ui.add_space(if cx.frame.is_desk() { 0.0 } else { 4.0 });
            let suits = shown.is_some_and(|plan| plan.suits_plants);
            super::quiet(
                ui,
                match suits || now.is_some_and(|plants| !plants.is_empty()) {
                    true => "No bird can sit on them.",
                    false => "Choose a plant to put it in front of a photo.",
                },
            );
        }
    }

    /// Photos that were chosen for the background before, with their names and their pictures in a row of this height.
    pub(super) fn own_backgrounds(
        &self,
        ui: &Ui,
        cx: &mut Cx,
        side: f32,
        photos: impl Iterator<Item = u32>,
    ) -> Vec<(u32, String, Option<Picture>)> {
        let all = photos.map(|number| {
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
            if self.scenes.is_wanted() {
                busy(ui, canvas, since);
            }
            if self.library.is_open() {
                // The line about what is chosen says it.
                return;
            }
            if self.scenes.is_stage_missing() {
                let text = "The background did not load. Trying again…";
                pill(ui, canvas, text, None);
                return;
            }
            let plants = self.scenes.coming.iter().flat_map(|set| &set.plan.plants);
            if self.decor.is_missing(&Vec::from_iter(plants.copied())) {
                let text = "The plants did not load. Trying again…";
                pill(ui, canvas, text, None);
                return;
            }
        }
        if !cx.nav.steps().is_empty() && self.scenes.scene().is_some() {
            return;
        }
        let photo = self.choice.background;
        if photo.is_some() && self.scenes.before(photo).is_none() {
            // The photo is there already, and the birds follow.
            if waiting.is_some_and(|since| since > PATIENCE) {
                pill(ui, canvas, "Setting the scene…", None);
            }
            return;
        }
        let is_there = self.scenes.scene().is_some() && waiting.is_none();
        if is_there && self.offer_birds(ui, cx, canvas) {
            return;
        }
        let wish = self.scenes.scene().and_then(|set| set.of.scene());
        let Some(wish) = wish else {
            let is_open = self.is_open();
            if is_open || waiting.is_none_or(|since| since > PATIENCE) {
                let text = match &cx.status.program {
                    Some(program) => program.text(),
                    None if is_open && waiting.is_none() => "Reading your photos…".into(),
                    None if !is_open && self.cut_birds().is_empty() => NOBODY.into(),
                    None => "Setting the scene…".into(),
                };
                let middle = Align2::CENTER_CENTER;
                let painter = ui.painter();
                painter.text(canvas.center(), middle, text, sans(BODY), pencil());
            }
            ui.ctx().request_repaint_after(Duration::from_millis(300));
            return;
        };
        if !self.is_open() && self.cut_birds().is_empty() {
            pill(ui, canvas, NOBODY, None);
        } else if self.scenes.is_empty() {
            let text = "No bird has a place here";
            let button = match wish {
                Wish { photo: Some(_), .. } => Some("Places for birds"),
                Wish { scenery, .. } => scenery.map(|_| "Another background"),
            };
            let is_photo = wish.photo.is_some();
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

    /// The seats of the birds that can be in a scene, and these birds. In a collage, a round piece of the photo can take the place of
    /// one that isn't cut out yet.
    fn cut_birds(&self) -> Vec<(u32, u32)> {
        let mut birds = self.ready();
        birds.retain(|(_, bird)| self.cast.is_cut(*bird));
        birds
    }

    /// Orders another scene if what it depends on has changed. While birds are still to come, it begins with the place, which stays, and
    /// then birds come as soon as they are cut out.
    fn order_scene(&mut self, ui: &Ui, cx: &mut Cx, canvas: Rect) {
        let Some(live) = self.live.as_ref().filter(|_| !self.gives_up()) else {
            return;
        };
        if let Some(number) = self.choice.background {
            let known = self.scenes.photo.as_mut();
            if let Some(photo) = known.filter(|photo| photo.number == number) {
                photo.state = match std::mem::replace(&mut photo.state, State::Given) {
                    State::Here(pixels) => {
                        live.put_behind(number, pixels, true);
                        State::Given
                    }
                    state => state,
                };
            } else if let Some(excerpt) = self.excerpt_of_background(cx, number, true) {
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
        if let Some(set) = &self.scenes.coming {
            self.decor
                .look(&set.plan.plants, ui.input(|input| input.time));
            self.decor.plant(live, &set.plan.plants);
        }
        let (is_open, time) = (self.is_open(), ui.input(|input| input.time));
        if self.choice.background.is_some() && self.stage_behind(cx.collection).is_none() {
            self.scenes.looks.get_or_insert(time);
            return;
        }
        let looked = self.scenes.looks.take();
        let mut ready = self.cut_birds();
        let has_birds = !ready.is_empty();
        let asked = self.scenes.asked.as_ref();
        let has_asked = asked.is_some_and(|asked| asked.of.scene().is_some());
        if is_open && !has_asked && self.scenes.base.is_none() {
            let waited = time - *self.scenes.waits.get_or_insert(time);
            let quick = self.come_quickly(time, waited);
            match self.first_birds(cx, waited, false).filter(|_| !quick) {
                Some(found) => ready = found,
                None => return,
            }
        } else if is_open && !has_birds {
            // A person can choose another place before the first bird comes.
            ready = self.ready();
        }
        let motion = self.motion();
        let [width, height] = self.format(cx.frame).size(self.screen);
        let times = LONGEST / width.max(height) as f32;
        let its = |(seat, bird): &(u32, u32)| {
            let first = self.cast.item(self.choice.first(*seat));
            Candidate {
                bird: *bird,
                is_cut: self.cast.is_cut(*bird),
                key: key_of(cx.collection, first),
                names: (cx.collection.name(self.cast.item(*bird)).1).map(Names::from),
            }
        };
        let fixes = self.choice.fixes.iter();
        let is_ready = |bird: &u32| ready.iter().any(|(_, ready)| ready == bird);
        let photo = self.background_of_scene(cx.collection, ready.iter().map(|(_, bird)| *bird));
        let wish = Wish {
            birds: ready.iter().map(its).collect(),
            fixes: fixes
                .filter(|(bird, _)| is_ready(bird))
                .map(|(bird, fix)| (*bird, fix.clone()))
                .collect(),
            scenery: motion.scenery.filter(|_| photo.is_none()),
            photo,
            plants: motion.plants.clone(),
            plot: match self.pace() {
                Pace::Quiet => Plot::Rest,
                _ => Plot::Natural,
            },
            lively: motion.lively,
            wind: motion.wind,
            light: motion.light,
            most: motion.most,
            expected: if is_open { self.count() } else { 0 },
            wanted: (ready.iter())
                .filter(|(seat, _)| self.choice.wanted.contains(seat))
                .map(|(_, bird)| *bird)
                .collect(),
            seed: motion.seed,
            size: [width, height].map(|side| (side as f32 * times).round() as u32),
            arranged: self.choice.arranged,
            is_still: !self.moves(),
        };
        let pixels = ui.pixels_per_point();
        let view = [canvas.width(), canvas.height()];
        let view = view.map(|side| ((side * pixels).round() as u32).max(16));
        // A small canvas beside a list gets the large pictures, which are needed again after that.
        let large = (self.scenes.asked.as_ref()).map(|asked| asked.view);
        let large = large.filter(|large| !cx.nav.steps().is_empty() && large[0] > view[0]);
        let view = large.unwrap_or(view);
        let cut = ready.iter().filter(|(_, bird)| self.cast.is_cut(*bird));
        let (cut, fits) = (cut.count(), self.cast.fits);
        let joints = self.cast.joints;
        let is_settled = self.scenes.since().is_none();
        let asked = self.scenes.asked.as_ref();
        let asked = asked.and_then(|asked| Some((asked, asked.of.scene()?)));
        let (is_due, is_wanted) = match asked {
            None => (true, true),
            Some((asked, old)) => {
                let chosen = |wish: &Wish| {
                    let air = (wish.lively, wish.wind, wish.light);
                    (
                        wish.plot,
                        wish.seed,
                        wish.scenery,
                        wish.size,
                        air,
                        wish.most,
                        wish.arranged,
                        wish.is_still,
                    )
                };
                let has_others = old.plants != wish.plants;
                let stage = |wish: &Wish| {
                    let photo = wish.photo.as_ref();
                    photo.map(|photo| (photo.number, photo.stage.clone()))
                };
                let is_chosen =
                    has_others || chosen(old) != chosen(&wish) || stage(old) != stage(&wish);
                let is_other =
                    (cut, fits, joints, view) != (asked.cut, asked.fits, asked.joints, asked.view);
                let is_there = |one: &&Candidate| one.is_cut;
                let mut there = old.birds.iter().filter(is_there).map(|one| one.bird);
                let has_changed =
                    |bird: u32| !is_ready(&bird) || old.fixes.get(&bird) != wish.fixes.get(&bird);
                let is_wanted = is_chosen || old.wanted != wish.wanted || there.any(has_changed);
                let has_come = old.birds != wish.birds || old.expected > 0 && !is_open;
                let is_later = has_birds && has_come || is_other;
                (is_wanted || is_settled && is_later, is_wanted)
            }
        };
        if !is_due || ready.is_empty() {
            return;
        }
        let Some(live) = &self.live else {
            return;
        };
        let shown = self.scenes.shown.as_ref().map_or(0, |set| set.plan.number);
        self.scenes.number += 1;
        let number = self.scenes.number;
        live.order(Any::Scene(Order::Plan {
            number,
            wish: wish.clone().into(),
            base: self.scenes.base,
            view,
            font: (SMALL - 1.0) * wish.size[0] as f32 / (view[0] as f32 / pixels),
            shown,
            has: (self.scenes.stickers.values())
                .map(|sticker| sticker.version)
                .collect(),
        }));
        (self.scenes.coming, self.scenes.waits) = (None, None);
        self.scenes.asked = Some(Asked {
            number,
            since: looked.unwrap_or(time),
            of: Piece::Scene(Box::new(wish)),
            is_wanted,
            view,
            cut,
            fits,
            joints,
        });
    }
}

/// A scene at one moment.
#[cfg(test)]
pub struct Seen {
    pub moment: f64,
    pub scenery: Option<Scenery>,
    /// The background as far as the wind moves it, and the plants.
    pub still: Vec<Vec<Point>>,
    /// The boxes around the birds.
    pub birds: std::collections::BTreeMap<u32, Rect>,
    /// How many birds aren't cut out.
    pub ovals: usize,
}

#[cfg(test)]
impl Collages {
    /// Whether the scene that was ordered last is on the screen.
    pub fn is_scene_done(&self) -> bool {
        let is_new = (self.scenes.scene()).is_some_and(|set| set.frames.is_new());
        let is_last = self.scenes.since().is_none() && self.cut().is_none();
        let is_last = is_last && self.has_joints();
        is_last && self.scenes.share == 1.0 && is_new
    }

    pub fn birds_cut_out(&self) -> usize {
        self.cut_birds().len()
    }

    /// What the scene on the screen depends on.
    pub fn wish_of_scene(&self) -> Wish {
        let set = self.scenes.scene().unwrap();
        set.of.scene().unwrap().clone()
    }

    pub fn scenery_of_scene(&self) -> Scenery {
        self.scenes.scenery().unwrap()
    }

    pub fn left_out_of_scene(&self) -> Vec<(u32, String)> {
        self.scenes.without_place()
    }

    pub fn count_in_scene(&self) -> usize {
        self.scenes.count()
    }

    /// How the birds are bent and where they are now, by their numbers.
    pub fn shapes_in_scene(&self) -> std::collections::BTreeMap<u32, Vec<Point>> {
        let set = self.scenes.shown.as_ref().unwrap();
        let layers = set.frames.layers().into_iter();
        let birds = layers.filter_map(|layer| Some((set.its(&layer)?.0, layer.points)));
        birds.collect()
    }

    pub fn seed(&self) -> u64 {
        self.choice.recipe.motion.seed
    }

    /// Takes a photo for the background.
    pub fn put_photo_behind(&mut self, photo: usize) {
        let item = crate::collection::Item { photo, bird: None };
        let number = self.cast.number(item);
        self.commit(|choice| choice.background = Some(number));
        self.library.know(number);
    }

    /// Whether the birds are in front of a person's own photo.
    pub fn is_before_photo(&self) -> bool {
        let wish = self.scenes.scene().and_then(|set| set.of.scene());
        wish.is_some_and(|wish| wish.photo.is_some())
    }

    /// Whether the photo behind the scene was asked for and has not come.
    pub fn waits_for_photo(&self) -> bool {
        let photo = self.scenes.photo.as_ref();
        photo.is_some_and(|photo| matches!(photo.state, State::Asked))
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

    /// What can be seen of the scene on the screen, and before it of the one that it covers.
    pub fn scenes_now(&self) -> Vec<Seen> {
        let sets = self.scenes.before.iter().chain(&self.scenes.shown);
        let seen = sets.map(|set| {
            let layers = set.frames.layers();
            let own = |layer: &Layer| {
                let corners = layer.points.iter().map(|at| pos2(at.x, at.y));
                Some((
                    set.its(layer)?.0,
                    Rect::from_points(&Vec::from_iter(corners)),
                ))
            };
            Seen {
                moment: set.frames.moment(),
                scenery: set.plan.scenery,
                still: (layers.iter())
                    .filter(|layer| matches!(layer.look, Look::Stage | Look::Plant(_)))
                    .map(|layer| layer.points.clone())
                    .collect(),
                birds: layers.iter().filter_map(own).collect(),
                ovals: (set.plan.birds.iter())
                    .filter(|(bird, picture)| picture.is_some() && !self.cast.is_cut(*bird))
                    .count(),
            }
        });
        seen.collect()
    }

    /// The birds that can be seen, and a point of each one on the screen. It is far from the edge, because a bird that moves would be
    /// gone from there before a finger comes.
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
            let mut middles = Vec::from_iter(middles.filter(|at| canvas.contains(*at)));
            let middle = Rect::from_points(&middles).center();
            middles.sort_by(|a, b| a.distance(middle).total_cmp(&b.distance(middle)));
            let mut middles = middles.into_iter();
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
