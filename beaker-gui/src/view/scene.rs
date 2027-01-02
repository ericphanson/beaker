//! Birds that move, through a scene or in their places in a collage. The studio works out every frame ahead of time
//! (`crate::collage::studio::scene`), and this module has the clock and draws them. Between two frames, everything moves evenly, so
//! that it is as smooth as the screen. `docs/development/scenes.md` explains the scenes.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

use beaker::collage::{Names, Point, Scenery};
use beaker::count;
use beaker::geometry::PixelRect;
use beaker_animation::scene::frame::read;
use beaker_animation::scene::paint::{Layer, Look};
use beaker_animation::scene::{Plot, Stage};
use beaker_animation::{Bone, Fix, Joint, Reason, Source, Way};
use egui::epaint::{Mesh, Vertex, WHITE_UV};
use egui::{
    pos2, vec2, Align2, Color32, ColorImage, Context, Id, Painter, Pos2, Rect, Role, Sense, Stroke,
    TextureHandle, TextureId, Ui, WidgetInfo,
};

use super::backdrops::is_missing;
use super::frames::Frames;
use super::stage::{REACH, SMOOTH};
use super::{fraction, inside, is_choosing, pill, Collages};
use crate::collage::animation::Pace;
use crate::collage::studio::scene::{
    Acting, Answer, Candidate, Explained, Jointed, Order, Planned, Sheet, Wish,
};
use crate::collage::studio::{Desk, Order as Any};
use crate::collage::{Detail, Hand, Held, Kind};
use crate::collection::{Collection, Item};
use crate::nav::Step;
use crate::stir::{self, Stir};
use crate::style::{blue, hair, paper, sans, SMALL};
use crate::tiles::Picture;
use crate::view::{Action, Cx};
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
    /// Whether it waits for the places for birds in the person's photo.
    looks: bool,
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
    /// Where it is on the screen.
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
pub struct Set {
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
    /// What is on the screen: the layers of this moment, with the birds where a person has put them.
    layers: Vec<Layer>,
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
            layers: Vec::new(),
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

    /// Whether the pictures of the place are there. The birds of a collage have none.
    fn has_place(&self) -> bool {
        self.of.collage().is_some()
            || self.behind.is_some()
                && (self.front.is_some() || !self.plan.has_front)
                && self.plants.iter().all(Option::is_some)
    }

    /// Whether everything is there that it needs to be shown.
    fn is_complete(&mut self, stickers: &HashMap<u32, Arc<Sticker>>) -> bool {
        let has_pictures = self.has_place() && self.frames.is_ready();
        if self.of.collage().is_some() {
            return has_pictures;
        }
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

    /// Draws the picture behind the birds, or the part of it in front of them, as the wind moves it.
    fn paint_stage(&self, painter: &Painter, canvas: Rect, part: &Option<Sticker>, opacity: f32) {
        let Some(part) = part else {
            return;
        };
        let stage = self
            .layers
            .first()
            .filter(|layer| layer.look == Look::Stage);
        let to_screen = self.to_screen(canvas);
        match stage.and_then(|stage| picture(stage, part, Color32::WHITE, |_| opacity, &to_screen))
        {
            Some(moved) => {
                painter.add(moved);
            }
            None => whole(painter, canvas, &part.texture, opacity),
        }
    }

    /// Draws the birds of scenes in the same place, and what is in front of them, each with its part.
    fn paint(sets: &[(&Self, Part)], painter: &Painter, canvas: Rect) {
        for (set, part) in sets {
            for mark in set.explained().iter().flat_map(|(_, marks)| marks) {
                if let Look::Plain(color) = mark.look {
                    painter.add(plain(mark, color, *part, &set.to_screen(canvas)));
                }
            }
        }
        let layers = Vec::from_iter(sets.iter().map(|(set, _)| &set.layers[..]));
        for (k, its) in together(&layers) {
            let (set, part) = sets[k];
            set.paint_layers(painter, canvas, part, &set.layers[its]);
        }
        for (set, _) in sets.iter().filter(|(_, part)| part.has_marks()) {
            if let Some((explained, _)) = set.explained() {
                set.explain(painter, explained, &set.to_screen(canvas));
            }
        }
    }

    /// The bones and tags, if a person wants to see them, and what is behind them.
    fn explained(&self) -> Option<&(Explained, Vec<Layer>)> {
        self.explained.as_ref().filter(|_| self.is_explained)
    }

    /// Draws some of its layers.
    fn paint_layers(&self, painter: &Painter, canvas: Rect, part: Part, layers: &[Layer]) {
        let to_screen = self.to_screen(canvas);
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
                    self.paint_stage(painter, canvas, &self.front, part.of(1.0));
                }
                Look::Plant(plant) => {
                    if let Some(Some(sticker)) = self.plants.get(plant) {
                        let opacity = |opacity| part.of(opacity);
                        let mesh = picture(layer, sticker, Color32::WHITE, opacity, &to_screen);
                        painter.extend(mesh);
                    }
                }
                // Beaker's pictures have no birds of their own, and the stage is there already.
                Look::Own(_) | Look::Stage | Look::Bones(_) | Look::Tag(_) | Look::Foot(_) => {}
            }
        }
    }

    /// What answers if a bird is tapped.
    pub fn id(bird: u32) -> Id {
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

    fn explain(&self, painter: &Painter, explained: &Explained, to_screen: &dyn Fn(Point) -> Pos2) {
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
        for layer in &self.layers {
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

    /// The bird at a point of the screen: the one in front, or the nearest if the point is a little beside them.
    fn bird_at(&self, canvas: Rect, at: Pos2) -> Option<u32> {
        let to_screen = self.to_screen(canvas);
        let away = |layer: &Layer| {
            let (bird, sticker) = self.its(layer)?;
            let points = Vec::from_iter(layer.points.iter().map(|at| to_screen(*at)));
            if !Rect::from_points(&points).expand(REACH).contains(at) {
                return None;
            }
            let all = sticker.triangles.as_chunks::<3>().0.iter();
            let all = all.filter_map(|[a, b, c]| {
                let corner = |k: &u32| points.get(*k as usize).copied();
                Some(distance(at, [corner(a)?, corner(b)?, corner(c)?]))
            });
            Some((all.fold(REACH, f32::min), bird))
        };
        let near = self.layers.iter().rev().filter_map(away);
        let near = near.filter(|(away, _)| *away < REACH);
        let (_, bird) = near.min_by(|a, b| a.0.total_cmp(&b.0))?;
        Some(bird)
    }

    /// Takes the layers of this moment, and lets birds be as a person has changed them since this was planned. The next scene
    /// has them there, so they stay where they are when it comes.
    fn place_birds(&mut self, hands: &BTreeMap<u32, Hand>) {
        let mut layers = self.frames.layers();
        let feet = layers.iter().enumerate().filter_map(|(k, layer)| {
            let Look::Foot(bird) = layer.look else {
                return None;
            };
            let change = self.change(bird, *layer.points.first()?, hands)?;
            Some((k..=k + layer.points.len(), bird, change))
        });
        for (own, bird, change) in Vec::from_iter(feet) {
            for (k, layer) in layers.iter_mut().enumerate() {
                if own.contains(&k) || layer.look == Look::Bones(bird) {
                    layer.points.iter_mut().for_each(|at| *at = change(*at));
                }
            }
        }
        self.layers = layers;
    }

    /// Where the points of a bird, which has its foot here, are now. `None` if nothing has changed.
    fn change(
        &self,
        bird: usize,
        foot: Point,
        hands: &BTreeMap<u32, Hand>,
    ) -> Option<impl Fn(Point) -> Point> {
        let (number, _) = self.plan.birds.get(bird)?;
        let of = |hands: &BTreeMap<u32, Hand>| hands.get(number).copied().unwrap_or_default();
        let (was, now) = (of(&self.of.scene()?.hands), of(hands));
        if was == now {
            return None;
        }
        let actor = &self.plan.actors[self.acting(*number)?];
        let at = now.at.filter(|_| now.at != was.at);
        let by = at.map(|at| self.to_canvas(at) - middle_of(actor).unwrap_or(foot));
        let to = foot + by.unwrap_or_default();
        let is_turned = (now.stance.zip(actor.is_mirrored))
            .is_some_and(|(stance, is_mirrored)| stance.is_mirrored != is_mirrored);
        let times = now.grown / was.grown;
        let across = if is_turned { -times } else { times };
        Some(move |at: Point| {
            let off = at - foot;
            to + Point::new(across * off.x, times * off.y)
        })
    }

    /// A point of the background on the canvas.
    fn to_canvas(&self, at: Point) -> Point {
        let (part, size) = (&self.plan.part, self.plan.part.size());
        let [width, height] = self.plan.size.map(|side| side as f32);
        Point::new(
            (at.x - part.left) / size.x * width,
            (at.y - part.top) / size.y * height,
        )
    }

    /// The opposite, for a point in fractions of the canvas.
    fn to_background(&self, at: Point) -> Point {
        let (part, size) = (&self.plan.part, self.plan.part.size());
        Point::new(part.left + at.x * size.x, part.top + at.y * size.y)
    }

    /// Where a bird is on the canvas.
    fn foot(&self, bird: u32) -> Option<Point> {
        let mut layers = self.layers.iter();
        let foot = layers.find(|layer| match layer.look {
            Look::Foot(own) => self.plan.birds[own].0 == bird,
            _ => false,
        });
        foot?.points.first().copied()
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
    fn area_of(&self, canvas: Rect, bird: u32) -> Option<Rect> {
        let actor = self.acting(bird)?;
        let to_screen = self.to_screen(canvas);
        let own = self.layers.iter().find(|layer| {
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

/// The middle of the way of a bird that goes on along it in another place. One that passes by would rarely be there, so it circles
/// around the point where somebody lets go of it.
fn middle_of(actor: &Acting) -> Option<Point> {
    actor.middle.filter(|_| actor.way != Way::Pass)
}

/// How far a point is from a triangle.
fn distance(at: Pos2, [a, b, c]: [Pos2; 3]) -> f32 {
    let sides = [(a, b), (b, c), (c, a)];
    let side = sides.map(|(a, b)| (b - a).rot90().dot(at - a));
    if side.iter().all(|side| *side >= 0.0) || side.iter().all(|side| *side <= 0.0) {
        return 0.0;
    }
    let away = sides.map(|(a, b)| {
        let along = (at - a).dot(b - a) / (b - a).length_sq().max(f32::MIN_POSITIVE);
        at.distance(a + along.clamp(0.0, 1.0) * (b - a))
    });
    away.into_iter().fold(f32::MAX, f32::min)
}

/// In which order the layers of scenes in the same place are drawn together: positions in this list, and some of the layers there.
/// Plants and the front of the place come after the birds that are behind them, and before those in front of them, of all scenes.
/// Otherwise, those of the last scene would cover the other birds.
fn together(scenes: &[&[Layer]]) -> Vec<(usize, Range<usize>)> {
    let covers = |layer: &Layer| matches!(layer.look, Look::Front | Look::Plant(_));
    let of = |layers: &[Layer]| {
        let all = layers.iter().enumerate().filter(|(_, layer)| covers(layer));
        let (at, looks): (Vec<_>, Vec<_>) = all.map(|(at, layer)| (at, layer.look)).unzip();
        (at, looks)
    };
    let (places, looks): (Vec<_>, Vec<_>) = scenes.iter().map(|layers| of(layers)).unzip();
    let all = || scenes.iter().map(|layers| layers.len()).enumerate();
    if looks.iter().any(|one| *one != looks[0]) {
        return all().map(|(k, count)| (k, 0..count)).collect();
    }
    let mut order = Vec::new();
    for n in 0..=looks.first().map_or(0, Vec::len) {
        let begin = |k: usize| n.checked_sub(1).map_or(0, |last| places[k][last] + 1);
        let end = |k: usize, count| places[k].get(n).copied().unwrap_or(count);
        order.extend(all().map(|(k, count)| (k, begin(k)..end(k, count))));
        let cover = places.iter().enumerate();
        order.extend(cover.filter_map(|(k, at)| Some((k, *at.get(n)?..*at.get(n)? + 1))));
    }
    order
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

    /// What was ordered last, once it is planned and the pictures of its place are there. A file needs nothing else.
    fn planned(&self) -> Option<&Set> {
        let asked = self.asked.as_ref().filter(|_| !self.looks)?;
        let mut sets = self.coming.iter().chain(&self.shown);
        let set = sets.find(|set| set.plan.number == asked.number);
        set.filter(|set| set.has_place())
    }

    /// Whether the last plan is about these birds of a collage. `joints` is how often joints have come.
    pub fn has_planned(&self, sheet: &Sheet, joints: u32) -> bool {
        let asked = self.asked.as_ref().filter(|asked| asked.joints == joints);
        let is_it = |set: &Set| set.of.collage() == Some(sheet);
        asked.is_some() && self.planned().is_some_and(is_it)
    }

    /// The number of the last plan, if birds are in it, and whether it is explained.
    pub fn film(&self) -> Option<(u64, bool)> {
        let set = self.planned();
        let set = set.filter(|set| !set.plan.actors.is_empty())?;
        Some((set.plan.number, set.is_explained))
    }

    /// Whether what was ordered last is on the screen, at least a part of it.
    fn has_come(&self) -> bool {
        let asked = self.asked.as_ref().filter(|_| !self.looks);
        asked.is_some_and(|asked| self.shows(|plan| plan.number == asked.number))
    }

    /// Whether the last plan is not on the screen yet as it is going to stay.
    pub fn lacks_frames(&self) -> bool {
        let shown = self.shown.as_ref().filter(|_| self.has_come());
        let is_there = shown.is_some_and(|set| self.share == 1.0 && set.frames.is_new());
        self.planned().is_some() && !is_there
    }

    /// The scene on the screen, if it is no collage.
    fn scene(&self) -> Option<&Set> {
        self.shown.as_ref().filter(|set| set.of.scene().is_some())
    }

    /// The bird of a scene at a point of the screen, or the nearest one if the point is a little beside it.
    pub fn bird_at(&self, at: Pos2) -> Option<u32> {
        self.scene()?.bird_at(self.canvas?, at)
    }

    /// Where a bird stands on the screen.
    pub fn foot(&self, bird: u32) -> Option<Pos2> {
        let set = self.scene()?;
        Some(set.to_screen(self.canvas?)(set.foot(bird)?))
    }

    /// Whether a bird looks to the other side than in its photo, if it stays in its place.
    pub fn is_mirrored(&self, bird: u32) -> Option<bool> {
        let set = self.scene()?;
        set.plan.actors[set.acting(bird)?].is_mirrored
    }

    /// How a bird of the scene is now, for somebody who carries it. `None` if it flies, because it goes on then.
    pub fn held(&self, bird: u32) -> Option<Held> {
        let set = self.scene()?;
        let actor = &set.plan.actors[set.acting(bird)?];
        let mut all = set.layers.iter();
        let (layer, sticker) = all.find_map(|layer| {
            let its = set.its(layer).filter(|(own, sticker)| {
                // Its picture can be about another mesh for a moment.
                *own == bird && sticker.uv.len() == layer.points.len()
            });
            Some((layer, its?.1))
        })?;
        // Clockwise or not
        let turn = |points: &[Point]| {
            let corners = sticker.triangles.as_chunks::<3>().0.iter();
            let areas = corners.map(|corners| {
                let [a, b, c] = corners.map(|k| points[k as usize]);
                (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
            });
            areas.sum::<f32>()
        };
        let is_mirrored = turn(&layer.points) * turn(&sticker.uv) < 0.0;
        let at = actor.base;
        (actor.middle.is_none()).then_some(Held {
            bird,
            at,
            is_mirrored,
        })
    }

    /// The `Hand::at` with which a bird stands at a point of the canvas, in fractions, or is there now if it flies. `now` is the one
    /// that it has. The middle of the bird stays in the picture, so that nobody loses it.
    pub fn hand_at(&self, bird: u32, to: Point, now: Option<Point>) -> Option<Point> {
        let set = self.scene()?;
        let canvas = self.canvas?;
        let foot = fraction(canvas, set.to_screen(canvas)(set.foot(bird)?));
        let above = set.area_of(canvas, bird).map(|area| area.center());
        let above = above.map_or(Point::default(), |middle| fraction(canvas, middle) - foot);
        let to = inside(to + above) - above;
        let Some(middle) = middle_of(&set.plan.actors[set.acting(bird)?]) else {
            return Some(set.to_background(to));
        };
        let [width, height] = set.plan.size.map(|side| side as f32);
        let middle = Point::new(middle.x / width, middle.y / height);
        let middle = now.unwrap_or_else(|| set.to_background(middle));
        Some(middle + set.to_background(to) - set.to_background(foot))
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
        let shown = self.shown.as_ref().filter(|_| self.has_come());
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
    pub fn order_collage(&mut self, live: &Desk, sheet: Sheet, joints: u32) {
        let asked = self.asked.as_ref();
        let old = asked.and_then(|asked| Some((asked.of.collage()?, asked.joints)));
        let is_wanted = old
            .as_ref()
            .is_none_or(|(old, _)| (&old.fixes, old.how) != (&sheet.fixes, sheet.how));
        let is_later =
            old.is_some_and(|(old, known)| old.picture != sheet.picture || known != joints);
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
        let sense = Sense::click_and_drag();
        let response = ui.interact(canvas, ui.scope_id().with("canvas"), sense);
        let name = format!("Scene: {}", count(self.scenes.count(), "bird"));
        response.widget_info(|| WidgetInfo::labeled(Role::Image, true, &name));
        // Before anything changes on the screen, because a finger touches what a person has seen.
        if self.library.is_open() {
            // It only shows what the scene will look like.
            (self.touch, self.pressed) = (None, None);
        } else if !is_choosing(cx) {
            self.touch(ui, &response, canvas);
        } else if response.clicked() {
            let at = response.interact_pointer_pos();
            let bird = at.and_then(|at| self.scenes.bird_at(at));
            self.chooser.goal = bird.map(|bird| self.cast.item(bird));
            self.answer(ui, at);
        }
        let (is_paused, is_explained) = (self.is_at_rest(), cx.settings.shows_bones);
        let live = self.live.as_ref();
        let is_moving = (self.scenes).tick(ui, live, is_paused, is_explained, None);
        // After that, or the scene would seem finished for one frame although the next one follows.
        self.order_scene(ui, cx, canvas);
        if is_moving {
            ui.ctx().request_repaint_after(SOON);
        }
        let hands = self.hands_in_scene();
        self.scenes.canvas = Some(canvas);
        for set in self.scenes.before.iter_mut().chain(&mut self.scenes.shown) {
            match set.is_before(self.choice.background) {
                true => set.place_birds(&hands),
                false => set.layers.clear(),
            }
        }
        // The same mesh can grow around the feet instead of fading into a second copy.
        let share = self.scenes.share;
        let share = share * share * (3.0 - 2.0 * share);
        let mut grows = false;
        if let Some((before, shown)) = self.scenes.before.as_ref().zip(self.scenes.shown.as_mut()) {
            if let Some((old, new)) = before.of.scene().zip(shown.of.scene()) {
                grows = self.scenes.keeps_places
                    && old.sizes != new.sizes
                    && old.birds == new.birds
                    && old.fixes == new.fixes
                    && before.layers.len() == shown.layers.len()
                    && before
                        .layers
                        .iter()
                        .zip(&shown.layers)
                        .all(|(a, b)| a.look == b.look);
                if grows {
                    shown.layers = beaker_animation::scene::frame::between(
                        &before.layers,
                        &shown.layers,
                        share,
                    );
                }
            }
        }
        let painter = ui
            .painter()
            .with_clip_rect(canvas.intersect(ui.clip_rect()));
        let Scenes {
            before,
            keeps_places,
            ..
        } = &self.scenes;
        let photo = self.choice.background;
        let shown = self.scenes.before(photo);
        let before = before.as_ref().filter(|set| !grows && set.is_before(photo));
        if self.keeps_collage() {
            let scenes = &self.scenes;
            let bend = |bird, texture, area: [f32; 4], on_screen: &dyn Fn(Point) -> Pos2| {
                scenes.bend(bird, texture, area, on_screen)
            };
            let birds = &self.cast.birds;
            self.stage.paint_last(ui, canvas, birds, &bend);
        } else if share < 1.0 || shown.is_none_or(|set| set.behind.is_none()) {
            painter.rect_filled(canvas, 0.0, paper());
            self.paint_background(ui, cx, canvas);
        }
        let share = if grows { 1.0 } else { share };
        let blends = before.is_some() && *keeps_places;
        let (goes, comes) = match blends {
            true => (Part::Goes(1.0 - share), Part::Comes(share)),
            false => (Part::Over(1.0), Part::Over(share)),
        };
        let paint_stage =
            |set: &Set, share: f32| set.paint_stage(&painter, canvas, &set.behind, share);
        let mut sets = Vec::new();
        if let Some(before) = before {
            paint_stage(before, 1.0);
            sets.push((before, goes));
        }
        if !blends {
            // The next place covers it.
            Set::paint(&std::mem::take(&mut sets), &painter, canvas);
        }
        if let Some(set) = shown {
            // If they blend, it is the same picture, but maybe in another wind.
            paint_stage(set, share);
            sets.push((set, comes));
        }
        Set::paint(&sets, &painter, canvas);
        if let Some(set) = shown {
            let area_of = |bird: u32| set.area_of(canvas, bird);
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
                let pointed = pointer.and_then(|at| set.bird_at(canvas, at));
                let hovered = self.animation.rests_on(ui, &response, pointed);
                let hovered = hovered.filter(|bird| Some(*bird) != self.held_bird());
                let its = hovered.and_then(|bird| Some((bird, area_of(bird)?)));
                if let Some((bird, area)) = its {
                    let title = cx.collection.title_of(self.cast.item(bird));
                    let room = ui.ctx().content_rect().shrink(8.0);
                    why::beside(ui, area, room, &title, self.scenes.reasons(Some(bird)));
                }
            }
        }
        // Paper that is as light as the page needs an edge.
        let edge = Stroke::new(1.0_f32, hair());
        let kind = egui::StrokeKind::Outside;
        ui.painter().rect_stroke(canvas, 0.0, edge, kind);
        self.say_about_scene(ui, cx, canvas);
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

    /// Why there are no plants although somebody wants some.
    pub(super) fn problem_of_plants(&self) -> Option<&'static str> {
        let now = self.choice.recipe.motion.plants.as_ref()?;
        let shown = self.scenes.scene().map(|set| &set.plan);
        let is_done = self.scenes.has_come();
        let plan = shown.filter(|plan| is_done && plan.plants.is_empty())?;
        Some(match plan.suits_plants || !now.is_empty() {
            true => "No bird can sit on them",
            false => "Choose one for a photo",
        })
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

    fn cannot_read_photo(&self) -> bool {
        let own = self.scenes.photo.as_ref();
        let own = own.filter(|own| self.choice.background == Some(own.number));
        own.is_some_and(|own| matches!(own.state, State::Missing))
    }

    /// Whether the scene with the birds that are there is still to be planned, or the picture of its place is on its way.
    pub(super) fn plans_scene(&self) -> bool {
        let is_scene = |set: &Set| set.of.scene().is_some();
        let is_planned = self.scenes.planned().is_some_and(is_scene);
        !self.cut_birds().is_empty() && !self.cannot_read_photo() && !is_planned
    }

    /// Whether the last collage is still there, until the first picture of the scene covers it.
    fn keeps_collage(&self) -> bool {
        let is_covered = self.scenes.scene().is_some()
            && (self.scenes.share == 1.0 || self.scenes.before.is_some());
        !is_covered && self.stage.arranged.is_some()
    }

    fn say_about_scene(&mut self, ui: &mut Ui, cx: &mut Cx, canvas: Rect) {
        if self.gives_up() {
            let problem = format!("This does not work: {}", super::STOPPED);
            pill(ui, canvas, &problem, None);
            return;
        }
        if self.cannot_read_photo() {
            let text = "This photo cannot be read";
            if pill(ui, canvas, text, Some("Another background")) {
                cx.act(Action::Enter(Step::Background));
            }
            return;
        }
        let waits = !self.needs().is_empty();
        if waits && self.library.is_open() {
            // The line about what is chosen says it.
            return;
        }
        let plants = self.scenes.coming.iter().flat_map(|set| &set.plan.plants);
        let failed = [
            (self.scenes.is_stage_missing(), "background"),
            (
                self.decor.is_missing(&Vec::from_iter(plants.copied())),
                "plants",
            ),
        ];
        if let Some((_, what)) = failed.iter().find(|(has_failed, _)| *has_failed) {
            let text = format!("The {what} did not load. Trying again…");
            pill(ui, canvas, &text, None);
            return;
        }
        if !cx.nav.steps().is_empty() && self.scenes.scene().is_some() {
            return;
        }
        let photo = self.choice.background;
        if photo.is_some() && self.scenes.before(photo).is_none() {
            // The photo is there already, and the birds follow.
            // With the line, and not for what is there in a moment.
            if waits && cx.wait.share().is_some() {
                pill(ui, canvas, "Setting the scene…", None);
            }
            return;
        }
        let wish = self.scenes.scene().and_then(|set| set.of.scene());
        let Some((is_photo, scenery)) = wish.map(|wish| (wish.photo.is_some(), wish.scenery))
        else {
            let words = ["Setting the scene…", NOBODY];
            if !self.keeps_collage() {
                self.say_what_comes(ui, cx, canvas, words);
            } else if let Some(text) = self.what_comes(cx, words) {
                pill(ui, canvas, &text, None);
            }
            return;
        };
        if waits || self.offer_birds(ui, cx, canvas) {
            return;
        }
        if self.cut_birds().is_empty() {
            pill(ui, canvas, NOBODY, None);
        } else if self.scenes.is_empty() {
            let text = "No bird has a place here";
            let button = match is_photo {
                true => Some("Places for birds"),
                false => scenery.map(|_| "Another background"),
            };
            if pill(ui, canvas, text, button) {
                match is_photo {
                    true => cx.act(Action::Enter(Step::Places)),
                    false => self.commit(|choice| choice.recipe.motion.scenery = None),
                }
            }
        } else {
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

    /// What a person did to the birds of a scene, by their numbers.
    fn hands_in_scene(&self) -> BTreeMap<u32, Hand> {
        let changed = self
            .choice
            .hands
            .iter()
            .filter(|(_, hand)| hand.is_changed());
        let hands = changed.filter_map(|(seat, hand)| {
            // Nobody is in front of the others because somebody has touched it.
            Some((self.shown_in(*seat)?, Hand { raised: 0, ..*hand }))
        });
        hands.collect()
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
            self.decor.look(&set.plan.plants);
            self.decor.plant(live, &set.plan.plants);
        }
        let (is_open, time) = (self.is_open(), ui.input(|input| input.time));
        if self.choice.background.is_some() && self.stage_behind(cx.collection).is_none() {
            self.scenes.looks = true;
            return;
        }
        self.scenes.looks = false;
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
            sizes: self.choice.recipe.sizes(Kind::Scene),
            expected: if is_open { self.count() } else { 0 },
            wanted: (ready.iter())
                .filter(|(seat, _)| self.choice.wanted.contains(seat))
                .map(|(_, bird)| *bird)
                .collect(),
            hands: self.hands_in_scene(),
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
        // The last birds and their joints don't wait until the scene before is on the screen, or it would seem to be the last one.
        let needs = self.needs();
        let has_all = !self.is_growing && needs.birds.left() + needs.bones.left() == 0;
        let is_next = self.scenes.has_come() || has_all;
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
                        wish.sizes,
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
                let has_hands = (&old.wanted, &old.hands) != (&wish.wanted, &wish.hands);
                let is_wanted = is_chosen || has_hands || there.any(has_changed);
                let has_come = old.birds != wish.birds || old.expected > 0 && !is_open;
                let is_later = has_birds && has_come || is_other;
                (is_wanted || is_next && is_later, is_wanted)
            }
        };
        // While a bird is in somebody's hand, it isn't clear where it will be.
        if !is_due || ready.is_empty() || self.touch.is_some() {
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
        let birds =
            (set.layers.iter()).filter_map(|layer| Some((set.its(layer)?.0, layer.points.clone())));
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
        self.scenes.shown.as_ref().unwrap().layers.clone()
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
            let layers = &set.layers;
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

    /// Asks a bird to do something, if it can.
    pub fn ask_to(&mut self, bird: u32, way: Way) {
        let seat = self
            .seats()
            .into_iter()
            .find(|seat| seat.shown == Some(bird));
        self.held = seat.map(|seat| seat.id);
        self.handle(|hand| hand.way = Some(way));
    }

    /// Whether birds that keep their places stay opaque while the last scene takes the place of the one before.
    pub fn blends(&self) -> bool {
        self.scenes.keeps_places
    }

    /// Whether a bird only passes by now and then.
    pub fn passes_by(&self, bird: u32) -> bool {
        let set = self.scenes.shown.as_ref().unwrap();
        let actor = set.acting(bird).map(|k| &set.plan.actors[k]);
        actor.is_some_and(|actor| actor.way == Way::Pass)
    }

    /// Where the birds stand on the screen, or are if they fly.
    pub fn feet_in_scene(&self) -> std::collections::BTreeMap<u32, [f32; 2]> {
        let birds = self.scenes.shown.iter().flat_map(|set| &set.plan.birds);
        let feet = birds.filter_map(|(bird, _)| Some((*bird, self.scenes.foot(*bird)?.into())));
        feet.collect()
    }

    /// Which point of the box around a bird is on the ground, in fractions of its width and height.
    pub fn held_at(&self, bird: u32) -> [f32; 2] {
        let (set, canvas) = (self.scenes.shown.as_ref(), self.scenes.canvas);
        let area = set.unwrap().area_of(canvas.unwrap(), bird).unwrap();
        ((self.scenes.foot(bird).unwrap() - area.min) / area.size()).into()
    }

    /// The birds that can be seen, and a point of each one on the screen. It is far from the edge, because a bird that moves would be
    /// gone from there before a finger comes.
    pub fn birds_in_scene(&self) -> Vec<(u32, [f32; 2])> {
        let (set, canvas) = (
            self.scenes.shown.as_ref().unwrap(),
            self.scenes.canvas.unwrap(),
        );
        let to_screen = set.to_screen(canvas);
        let birds = set.layers.iter().filter_map(|layer| {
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
            let at = middles.find(|at| set.bird_at(canvas, *at) == Some(bird))?;
            Some((bird, at.into()))
        });
        birds.collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The front of a place hides what is behind it in both scenes, and never what is in front of it.
    #[test]
    fn nothing_covers_a_bird_that_is_in_front_of_it() {
        let covers = [Look::Plant(0), Look::Front];
        // How many birds are behind the plant, between both, and in front of them.
        let scene = |counts: [usize; 3]| {
            let mut looks = Vec::new();
            for (k, count) in counts.into_iter().enumerate() {
                looks.extend((0..count).map(|bird| Look::Bird(10 * k + bird)));
                looks.extend(covers.get(k));
            }
            Vec::from_iter(looks.into_iter().map(Layer::new))
        };
        for (before, now) in [
            ([1, 2, 3], [1, 2, 3]),
            ([0, 0, 4], [2, 1, 0]),
            ([3, 0, 0], [0, 0, 2]),
            ([0; 3], [1; 3]),
        ] {
            let scenes = [scene(before), scene(now)];
            let order = together(&[&scenes[0], &scenes[1]]);
            let order = order
                .into_iter()
                .flat_map(|(k, its)| its.map(move |at| (k, at)));
            let order = Vec::from_iter(order);
            assert_eq!(order.len(), scenes[0].len() + scenes[1].len());
            let depth = |(k, at): (usize, usize)| match scenes[k][at].look {
                Look::Bird(bird) => 2 * (bird / 10),
                cover => 2 * covers.iter().position(|one| *one == cover).unwrap() + 1,
            };
            assert!(order.iter().copied().map(depth).is_sorted(), "{order:?}");
            for k in [0, 1] {
                let own = order.iter().filter(|(scene, _)| *scene == k);
                assert!(own.map(|(_, at)| at).is_sorted());
            }
        }
        // Without the same plants, one is drawn after the other.
        let (with, without) = (scene([1; 3]), [Layer::new(Look::Bird(0))]);
        assert_eq!(together(&[&with, &without]), [(0, 0..5), (1, 0..1)]);
        assert!(together(&[]).is_empty());
    }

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
