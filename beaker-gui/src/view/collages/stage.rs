//! The canvas. Birds are textured meshes, so they can turn to a finger sixty times a second. What lies below and above
//! them, patterns and prints are whole pictures from the studio, which fade in.

use std::collections::{BTreeMap, HashMap};

use beaker::collage::motion::{Motion, Pose};
use beaker::collage::{Aiming, Bird, Flaw, Look, Place, Point};
use beaker::sort::{gather, Sort};
use egui::epaint::{Mesh, Vertex};
use egui::{
    pos2, vec2, Color32, ColorImage, Context, Id, Painter, Pos2, Rect, Shape, Stroke,
    TextureHandle, TextureOptions, Ui, Vec2,
};

use super::animation::Bend;
use crate::collage::studio::{Answer, Arranged, Told};
use crate::collage::Hand;
use crate::stir::{self, Bulge, Stir, Way};
use crate::style::{blue, hair, paper, rail};

/// Birds that are so close to a finger or a pointer are touched, in points.
const REACH: f32 = 8.0;
/// How long a picture takes to fade in, in seconds, and how long if nobody has asked for it.
const FADE: f64 = 0.22;
const SLOW_FADE: f64 = 1.2;
/// Birds move on a canvas whose sides have this product, so that a picture with more pixels changes nothing.
const AREA: f32 = 1000.0 * 1000.0;
/// The handle that turns a bird: how far it is from the bird, and its radius, in points.
const STEM: f32 = 26.0;
pub const HANDLE: f32 = 15.0;

struct Sticker {
    texture: TextureHandle,
    /// Left, top, width and height in units of the bird.
    area: [f32; 4],
}

/// A picture that covers the canvas, and when it came.
#[derive(Default)]
struct Layer {
    now: Option<TextureHandle>,
    before: Option<TextureHandle>,
    since: f64,
    is_slow: bool,
}

impl Layer {
    fn put(&mut self, texture: Option<TextureHandle>, time: f64) {
        self.before = std::mem::replace(&mut self.now, texture);
        self.since = time;
    }

    fn paint(&self, painter: &Painter, canvas: Rect, share: f32) {
        let time = painter.ctx().input(|input| input.time);
        let fade = if self.is_slow { SLOW_FADE } else { FADE };
        let there = ((time - self.since) / fade).clamp(0.0, 1.0) as f32;
        let there = if crate::is_calm() { 1.0 } else { there };
        if there < 1.0 {
            painter.ctx().request_repaint();
        }
        let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
        let paint = |texture: &Option<TextureHandle>, share: f32| {
            if let Some(texture) = texture.as_ref().filter(|_| share > 0.0) {
                let color = Color32::WHITE.gamma_multiply(share);
                painter.image(texture.id(), canvas, uv, color);
            }
        };
        // The new picture covers the old one, unless there is none.
        let old = if self.now.is_some() { 1.0 } else { 1.0 - there };
        if there < 1.0 {
            paint(&self.before, old * share);
        }
        paint(&self.now, there * share);
    }
}

/// What a person sees on the canvas.
#[derive(Default)]
pub struct Stage {
    pub arranged: Option<Arranged>,
    /// The colors that suit the birds in a pattern, best first.
    pub colors: Vec<[u8; 3]>,
    stickers: HashMap<u32, Sticker>,
    motion: Motion,
    /// Whether each decoration that is or was there is in front of the birds.
    in_front: HashMap<u32, bool>,
    /// Where the birds were drawn last, from back to front.
    poses: Vec<Place>,
    /// The picture behind everything. It stays when the birds go.
    backdrop: Layer,
    below: Layer,
    above: Layer,
    /// A pattern or a print.
    whole: Layer,
    is_whole: bool,
    /// The birds that it doesn't need.
    unused: Vec<u32>,
    /// What a rosette has decided: the birds in a ring, and the gap between them.
    pub ring: Option<(usize, f32)>,
    /// Whether a print stays until the next one is drawn, instead of the birds without it.
    pub keeps_print: bool,
    /// Whether the next picture comes slowly, because nobody has asked for it.
    pub is_slow: bool,
    /// How much of `whole` is there. A print goes away while something in it is moved.
    cover: f32,
    /// The size of the picture that would be saved.
    pub full: Option<[u32; 2]>,
    /// The number of the last picture that is there, and why there is none.
    pub shown: u64,
    /// The same for patterns and prints, which take longer than the places of the birds.
    pub drawn: u64,
    pub problem: Option<String>,
    time: f64,
    /// As in the last `Wish`.
    hands: BTreeMap<u32, Hand>,
    /// Where the canvas was.
    pub canvas: Option<Rect>,
    /// What answers to a tap in a pattern or a print, where it is no picture of its own, in fractions of the canvas.
    tapped: Option<(Id, Rect)>,
}

/// What the birds are to do in a frame.
pub struct Wish<'a> {
    /// What they look at if it is not as they were arranged, and how far they may turn.
    pub look: Option<Look>,
    pub aiming: Aiming,
    /// Whether a bird is moved, or the point that they look at. A print would hide it.
    pub is_moving: bool,
    /// Places that a person has chosen.
    pub hands: &'a BTreeMap<u32, Hand>,
    /// Compared with the size that they have.
    pub grown: f32,
    pub held: Option<u32>,
    /// The side of the held bird on which the handle is, in degrees from where the bird points when it is upright.
    pub handle: Option<f32>,
    /// A bird that fingers turn and enlarge, and the size that it would have if nobody had changed it.
    pub turning: Option<(u32, f32)>,
    /// A bird that is not painted, because another one is about to take its place.
    pub hidden: Option<u32>,
    /// A point that they look at, in fractions of the canvas.
    pub pin: Option<Point>,
    pub is_transparent: bool,
    /// Bends the picture of a bird that moves.
    pub bend: Option<Bend<'a>>,
}

/// For pictures that are shown smaller than they are.
pub const SMOOTH: TextureOptions = TextureOptions {
    mipmap_mode: Some(egui::TextureFilter::Linear),
    ..TextureOptions::LINEAR
};

impl Stage {
    /// Takes an answer of the studio.
    pub fn take(&mut self, ctx: &Context, birds: usize, (answer, bytes): Told) {
        let time = ctx.input(|input| input.time);
        let texture = |name: &str, [width, height]: [u32; 2], bytes: Option<Vec<u8>>| {
            let size = [width as usize, height as usize];
            let bytes = bytes.filter(|bytes| !bytes.is_empty())?;
            let image = ColorImage::from_rgba_premultiplied(size, &bytes);
            Some(ctx.load_texture(name, image, SMOOTH))
        };
        match answer {
            Answer::Arranged(mut arranged) => {
                self.shown = arranged.number;
                self.problem = None;
                self.full = Some(arranged.size);
                let scale = scale(arranged.size);
                // A bird without a number would be a mistake of the studio.
                arranged.places.retain(|place| place.bird < birds);
                for place in &mut arranged.places {
                    place.at = place.at * scale;
                    place.size *= scale;
                }
                for side in arranged.rows.iter_mut().flatten() {
                    *side *= scale;
                }
                arranged.center = arranged.center * scale;
                self.in_front.extend(arranged.decorations.iter().copied());
                self.motion.is_slow = self.is_slow;
                self.motion.go(&arranged.places);
                self.arranged = Some(*arranged);
                if self.is_whole && !self.keeps_print {
                    self.is_whole = false;
                    match self.cover > 0.0 {
                        true => self.whole.put(None, time),
                        false => self.whole = Layer::default(),
                    }
                }
            }
            Answer::Backdrop(size) => {
                let texture = texture("background", size, bytes);
                self.backdrop.put(texture, time);
            }
            Answer::Layer {
                number,
                is_above,
                size,
            } if number == self.shown => {
                let texture = texture("layer", size, bytes);
                let layer = if is_above {
                    &mut self.above
                } else {
                    &mut self.below
                };
                layer.put(texture, time);
            }
            Answer::Sticker { bird, area, size } => {
                if let Some(texture) = texture("bird", size, bytes) {
                    self.stickers.insert(bird, Sticker { texture, area });
                }
            }
            Answer::Whole {
                number,
                size,
                full,
                is_rough,
                colors,
                unused,
                ring,
                ..
            } => {
                self.colors = colors;
                (self.shown, self.drawn) = (number, number);
                self.problem = None;
                (self.unused, self.ring) = (unused, ring);
                self.full = Some(full);
                // One rough picture follows the other without a pause.
                let since = if is_rough { f64::NEG_INFINITY } else { time };
                self.whole.is_slow = self.is_slow;
                self.whole.put(texture("collage", size, bytes), since);
                (self.is_whole, self.cover) = (true, 1.0);
            }
            Answer::Failed { number, problem } => {
                (self.shown, self.drawn) = (number, number);
                self.problem = Some(problem);
            }
            _ => {}
        }
    }

    /// Patterns have no birds that could move.
    pub fn leave_birds(&mut self) {
        self.arranged = None;
        self.motion = Motion::default();
        self.poses.clear();
        (self.below, self.above) = (Layer::default(), Layer::default());
    }

    /// Without birds there is only paper.
    pub fn clear(&mut self) {
        self.leave_birds();
        (self.whole, self.is_whole) = (Layer::default(), false);
    }

    pub fn is_empty(&self) -> bool {
        self.arranged.is_none() && !self.is_whole
    }

    pub fn is_whole(&self) -> bool {
        self.is_whole
    }

    /// Whether all birds have their places and can be seen. Their pictures come one after the other.
    #[cfg(test)]
    pub fn has_all_birds(&self) -> bool {
        let has_picture = |place: &Place| self.stickers.contains_key(&(place.bird as u32));
        !self.poses.is_empty() && self.poses.iter().all(has_picture)
    }

    /// The bird at a point of the screen: the one in front, or the nearest if the point is a little beside them.
    pub fn bird_at(&self, birds: &[Bird], at: Pos2) -> Option<u32> {
        let canvas = self.canvas.filter(|canvas| canvas.contains(at))?;
        let away = |place: &Place| self.distance(birds, place, 0.0, canvas, at).max(0.0);
        let all = self.poses.iter().rev().map(|place| (away(place), place));
        let near = all.filter(|(away, _)| *away < REACH);
        let (_, hit) = near.min_by(|a, b| a.0.total_cmp(&b.0))?;
        Some(hit.bird as u32)
    }

    /// The part of the canvas that the birds cover, from 0 to 1.
    pub fn covered(&self, birds: &[Bird]) -> f32 {
        const ACROSS: usize = 24;
        let Some(canvas) = self.canvas.filter(|_| !self.is_whole) else {
            return 1.0;
        };
        let size = self.size(canvas);
        let side = |k: usize, size: f32| (k as f32 + 0.5) / ACROSS as f32 * size;
        let is_covered = |k: &usize| {
            let at = Point::new(side(k % ACROSS, size.x), side(k / ACROSS, size.y));
            let is_on = |place: &Place| {
                let own = place.frame().to_bird(at);
                birds[place.bird].outline.distance(own) <= 0.0
            };
            self.poses.iter().any(is_on)
        };
        let all = ACROSS * ACROSS;
        (0..all).filter(is_covered).count() as f32 / all as f32
    }

    fn id(number: Option<u32>) -> Id {
        Id::unique("canvas").with(number)
    }

    /// What was tapped answers: a bird or a decoration, or only the place in a pattern.
    pub fn tap(&mut self, ctx: &Context, birds: &[Bird], number: Option<u32>, at: Pos2, way: Way) {
        let id = Self::id(number);
        stir::tap(ctx, id, way);
        self.tapped = self.canvas.filter(|_| self.is_whole).map(|canvas| {
            let area = number.and_then(|number| self.area_of(birds, number));
            let side = 0.25 * canvas.width().min(canvas.height());
            let area = area.unwrap_or(Rect::from_center_size(at, Vec2::splat(side)));
            let part = |at: Pos2| ((at - canvas.min) / canvas.size()).to_pos2();
            (id, Rect::from_min_max(part(area.min), part(area.max)))
        });
    }

    /// How a bird answers to a tap in this frame, with its pivot and its height on the screen.
    pub fn answer(&self, ctx: &Context, number: u32, place: &Place) -> Option<(Stir, Pos2, f32)> {
        let stir = stir::now(ctx, Self::id(Some(number)))?;
        let (canvas, [left, top, width, height]) = (self.canvas?, self.stickers.get(&number)?.area);
        let [x, y] = stir.pivot;
        let pivot = Point::new(left + x * width, top + y * height);
        let pivot = self.to_screen(canvas, place.frame().to_canvas(pivot));
        let scale = canvas.width() / self.size(canvas).x;
        Some((stir, pivot, height * place.size * scale))
    }

    /// How far a point of the screen is from a bird with this much room around it, in units. It is negative inside.
    pub fn distance(
        &self,
        birds: &[Bird],
        place: &Place,
        room: f32,
        canvas: Rect,
        at: Pos2,
    ) -> f32 {
        let scale = canvas.width() / self.size(canvas).x;
        let own = place.frame().to_bird(self.to_canvas(canvas, at));
        (birds[place.bird].outline.distance(own) - room) * place.size * scale
    }

    /// The box around a bird, on the screen.
    pub fn area_of(&self, birds: &[Bird], number: u32) -> Option<Rect> {
        let (canvas, place) = (self.canvas?, self.place(number)?);
        let bounds = place.bounds(&birds[place.bird]).corners();
        let points = Vec::from_iter(bounds.map(|at| self.to_screen(canvas, at)));
        Some(Rect::from_points(&points))
    }

    /// Where the stem of a bird's handle begins on the screen, where the handle is, and whether there is room for it beside
    /// the bird. It turns with the bird.
    pub fn handle(&self, birds: &[Bird], number: u32, side: f32) -> Option<(Pos2, Pos2, bool)> {
        let (canvas, place) = (self.canvas?, self.place(number)?);
        let scale = canvas.width() / self.size(canvas).x;
        let out = Point::toward(place.turn + side);
        let rim = birds[place.bird].outline.rim(0.0).into_iter();
        let far = rim.map(|own| (place.frame().to_canvas(own) - place.at).dot(out));
        let far = far.fold(0.0, f32::max) * scale;
        let middle = self.to_screen(canvas, place.at);
        let at = |away: f32| middle + vec2(out.x, out.y) * away;
        // For a bird that is as large as the picture, it lies on the bird.
        let room = canvas.shrink(HANDLE + 2.0);
        let until = |out: f32, middle: f32, [least, most]: [f32; 2]| match out {
            out if out > 0.01 => (most - middle) / out,
            out if out < -0.01 => (least - middle) / out,
            _ => f32::INFINITY,
        };
        let most = f32::min(
            until(out.x, middle.x, [room.min.x, room.max.x]),
            until(out.y, middle.y, [room.min.y, room.max.y]),
        );
        let away = (far + STEM).min(most.max(2.0 * HANDLE));
        let handle = at(away).clamp(room.min, room.max);
        let from = at((far + 4.0).min(away - HANDLE));
        Some((from, handle, handle == at(far + STEM)))
    }

    /// Whether a bird has come into the picture and is about as large as it will be.
    pub fn has_come(&self, number: u32) -> bool {
        let places = self.arranged.iter().flat_map(|arranged| &arranged.places);
        let mut own = places.filter(|place| place.bird == number as usize);
        let now = self.place(number).map_or(0.0, |place| place.size);
        self.stickers.contains_key(&number) && own.any(|goal| now > 0.8 * goal.size)
    }

    pub fn place(&self, number: u32) -> Option<Place> {
        let is_it = |place: &&Place| place.bird == number as usize;
        self.poses.iter().find(is_it).copied()
    }

    /// Where a bird belongs in the arrangement.
    pub fn home(&self, number: u32) -> Option<Place> {
        let mut places = self.homes().iter();
        places.find(|place| place.bird == number as usize).copied()
    }

    /// The places of the arrangement, from back to front.
    pub fn homes(&self) -> &[Place] {
        let arranged = self.arranged.as_ref();
        arranged.map_or(&[], |arranged| &arranged.places)
    }

    /// Where the birds are now.
    pub fn places(&self) -> &[Place] {
        &self.poses
    }

    #[cfg(test)]
    pub fn poses(&self) -> &[Place] {
        &self.poses
    }

    /// The size of the canvas on which the birds move.
    fn size(&self, canvas: Rect) -> Vec2 {
        let shape = canvas.width() / canvas.height();
        vec2((AREA * shape).sqrt(), (AREA / shape).sqrt())
    }

    /// A point in fractions of the canvas on the one on which the birds move.
    pub fn point(&self, at: Point) -> Option<Point> {
        let size = self.size(self.canvas?);
        Some(Point::new(at.x * size.x, at.y * size.y))
    }

    pub fn to_canvas(&self, canvas: Rect, at: Pos2) -> Point {
        let at = (at - canvas.min) / canvas.size() * self.size(canvas);
        Point::new(at.x, at.y)
    }

    pub fn to_screen(&self, canvas: Rect, at: Point) -> Pos2 {
        canvas.min + vec2(at.x, at.y) / self.size(canvas) * canvas.size()
    }

    /// Paints the collage, and moves the birds.
    pub fn paint(&mut self, ui: &Ui, canvas: Rect, birds: &[Bird], wish: &Wish) {
        self.canvas = Some(canvas);
        self.hands.clone_from(wish.hands);
        let time = ui.input(|input| input.time);
        let seconds = (time - self.time).clamp(0.0, 0.1) as f32;
        self.time = time;
        let painter = ui
            .painter()
            .with_clip_rect(canvas.intersect(ui.clip_rect()));
        let ground = self.arranged.as_ref().and_then(|arranged| arranged.ground);
        match ground {
            Some([r, g, b]) => {
                painter.rect_filled(canvas, 0.0, Color32::from_rgb(r, g, b));
            }
            None if wish.is_transparent => checkers(&painter, canvas),
            None => {
                painter.rect_filled(canvas, 0.0, paper());
            }
        }
        if let Some(arranged) = &self.arranged {
            if arranged.is_on_picture {
                self.backdrop.paint(&painter, canvas, 1.0);
            }
            self.below.paint(&painter, canvas, 1.0);
            self.paint_birds(ui, &painter, canvas, birds, wish, seconds);
            self.above.paint(&painter, canvas, 1.0);
        }
        let covers = !(wish.is_moving && self.arranged.is_some());
        let step = if crate::is_calm() {
            1.0
        } else {
            seconds / 0.15
        };
        let goal = if covers { 1.0 } else { 0.0 };
        self.cover += (goal - self.cover).clamp(-step, step);
        if self.cover != goal {
            ui.ctx().request_repaint();
        }
        self.whole.paint(&painter, canvas, self.cover);
        if let Some((id, area)) = self.tapped {
            let whole = self.whole.now.as_ref().filter(|_| self.is_whole);
            let stir = stir::now(ui.ctx(), id).zip(whole);
            match stir {
                Some((stir, whole)) => {
                    let all = Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0));
                    let at = |part: Pos2| canvas.lerp_inside(part.to_vec2());
                    let area = Rect::from_min_max(at(area.min), at(area.max));
                    Bulge { area, stir }.paint(&painter, whole.id(), all, canvas);
                }
                None => self.tapped = None,
            }
        }
        if let Some((held, side)) = wish.held.zip(wish.handle) {
            if let Some((from, to, _)) = self.handle(birds, held, side) {
                paint_handle(&painter, from, to);
            }
        }
        if let Some(place) = wish.held.and_then(|held| self.place(held)) {
            let rim = birds[place.bird].outline.rim(-0.08);
            let rim = rim.into_iter().map(|own| place.frame().to_canvas(own));
            let answer = self.answer(ui.ctx(), place.bird as u32, &place);
            let answer = answer.filter(|_| !self.is_whole);
            let on_screen = |at: Point| {
                let at = self.to_screen(canvas, at);
                answer.map_or(at, |(stir, pivot, height)| stir.at(at, pivot, height))
            };
            let points = Vec::from_iter(rim.map(on_screen));
            for (radius, color) in [(2.6, paper()), (1.5, blue())] {
                let dot = |at: &Pos2| Shape::circle_filled(*at, radius, color);
                painter.extend(points.iter().map(dot));
            }
        }
        if let Some(pin) = wish.pin {
            let at = canvas.min + vec2(pin.x, pin.y) * canvas.size();
            for (width, color) in [(5.0, paper()), (2.5, blue())] {
                painter.circle_stroke(at, 14.0, Stroke::new(width, color));
                painter.circle_filled(at, 1.5 + 0.5 * width, color);
            }
        }
        // Paper that is as light as the page needs an edge.
        let edge = Stroke::new(1.0_f32, hair());
        ui.painter()
            .rect_stroke(canvas, 0.0, edge, egui::StrokeKind::Outside);
    }

    /// Paints the picture as it was, while another piece is made that will take its place.
    pub fn paint_last(&mut self, ui: &Ui, canvas: Rect, birds: &[Bird], bend: Bend) {
        let hands = std::mem::take(&mut self.hands);
        let wish = Wish {
            look: None,
            aiming: Aiming {
                max_turn: 0.0,
                may_mirror: false,
                slack: 0.0,
            },
            is_moving: false,
            hands: &hands,
            grown: 1.0,
            held: None,
            handle: None,
            turning: None,
            hidden: None,
            pin: None,
            is_transparent: false,
            bend: Some(bend),
        };
        self.paint(ui, canvas, birds, &wish);
    }

    fn paint_birds(
        &mut self,
        ui: &Ui,
        painter: &Painter,
        canvas: Rect,
        birds: &[Bird],
        wish: &Wish,
        seconds: f32,
    ) {
        let target = wish.look.map(|look| (look, wish.aiming));
        let turned = wish.hands.iter();
        let turned = turned.filter_map(|(bird, hand)| Some((*bird as usize, hand.stance?)));
        self.motion.turned = gather(turned);
        if let Some((bird, size)) = wish.turning {
            if let Some(hand) = wish.hands.get(&bird) {
                let bird = bird as usize;
                if let Some(stance) = hand.stance {
                    self.motion.follow(bird, stance, size * hand.grown);
                }
            }
        }
        if crate::is_calm() {
            for _ in 0..4 {
                self.motion.step(birds, target, 1.0);
            }
        }
        let mut poses = self.motion.step(birds, target, seconds);
        let layer = |pose: &Pose| {
            let number = pose.place.bird as u32;
            let raised = wish.hands.get(&number).map(|hand| hand.raised);
            let layer = self.in_front.get(&number);
            (
                layer.map_or(1, |is_in_front| 2 * i32::from(*is_in_front)),
                raised,
            )
        };
        poses.order_by_key(layer);
        let (size, scale) = (self.size(canvas), canvas.width() / self.size(canvas).x);
        self.poses.clear();
        for mut pose in poses {
            let number = pose.place.bird as u32;
            if let Some(at) = wish.hands.get(&number).and_then(|hand| hand.at) {
                pose.place.at = Point::new(at.x * size.x, at.y * size.y);
            }
            pose.place.size *= wish.grown;
            let hand = wish.hands.get(&number);
            let is_as_arranged =
                |hand: &Hand| hand.at.is_none() && hand.grown == 1.0 && hand.stance.is_none();
            if hand.is_none_or(is_as_arranged) && !self.in_front.contains_key(&number) {
                pose.place = self.fitted(&birds[pose.place.bird], pose.place);
            }
            self.poses.push(pose.place);
            let sticker = self.stickers.get(&number);
            let sticker = sticker.filter(|_| wish.hidden != Some(number));
            let Some(Sticker { texture, area }) = sticker else {
                continue;
            };
            let frame = pose.place.frame();
            let answer = self.answer(ui.ctx(), number, &pose.place);
            let on_screen = |own: Point| {
                let at = frame.to_canvas(Point::new(own.x * pose.width, own.y));
                let at = canvas.min + vec2(at.x, at.y) * scale;
                answer.map_or(at, |(stir, pivot, height)| stir.at(at, pivot, height))
            };
            let paint = |mut mesh: Mesh| {
                if let Some((stir, ..)) = answer {
                    for vertex in &mut mesh.vertices {
                        vertex.color = vertex.color * stir.tint();
                    }
                }
                painter.add(mesh);
            };
            let bent = wish
                .bend
                .and_then(|bend| bend(number, texture.id(), *area, &on_screen));
            if let Some(mesh) = bent {
                paint(mesh);
                continue;
            }
            let mut mesh = Mesh::with_texture(texture.id());
            let [left, top, width, height] = *area;
            let corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)].map(|(x, y)| {
                let own = Point::new(left + x * width, top + y * height);
                (on_screen(own), pos2(x, y))
            });
            for (pos, uv) in corners {
                let color = Color32::WHITE;
                mesh.vertices.push(Vertex { pos, uv, color });
            }
            mesh.indices.extend([0, 1, 2, 0, 2, 3]);
            paint(mesh);
        }
        if !self.motion.is_still() {
            ui.ctx().request_repaint();
        }
    }

    /// The birds as they are on the canvas, without what is behind them, in the middle of a place of any shape.
    pub fn paint_small(&self, painter: &Painter, place: Rect) {
        let Some(canvas) = self.canvas.filter(|_| !self.is_whole) else {
            return;
        };
        let size = self.size(canvas);
        let scale = (place.size() / size).min_elem();
        let min = place.center() - 0.5 * scale * size;
        for pose in &self.poses {
            let Some(Sticker { texture, area }) = self.stickers.get(&(pose.bird as u32)) else {
                continue;
            };
            let (frame, [left, top, width, height]) = (pose.frame(), *area);
            let mut mesh = Mesh::with_texture(texture.id());
            for (x, y) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
                let at = frame.to_canvas(Point::new(left + x * width, top + y * height));
                mesh.vertices.push(Vertex {
                    pos: min + vec2(at.x, at.y) * scale,
                    uv: pos2(x, y),
                    color: Color32::WHITE,
                });
            }
            mesh.indices.extend([0, 1, 2, 0, 2, 3]);
            painter.add(mesh);
        }
    }

    /// The place of a bird that covers no name and isn't cut off by an edge, although it turns, glides, or was cut out anew.
    fn fitted(&self, bird: &Bird, place: Place) -> Place {
        let Some(arranged) = &self.arranged else {
            return place;
        };
        let home = arranged.places.iter().find(|home| home.bird == place.bird);
        let Some(home) = home else {
            return place;
        };
        let at_home = Place {
            at: home.at,
            ..place
        };
        let fitted = at_home.in_row(bird, &arranged.rows);
        // As in `Arrangement::look`, so that nothing moves when the picture is drawn with the same turns
        let push = self.canvas.map_or(Point::default(), |canvas| {
            let size = self.size(canvas);
            let bounds = fitted.bounds(bird);
            bounds.back_into(Point::new(size.x, size.y), &home.bounds(bird))
        });
        Place {
            at: place.at + fitted.at - home.at + push,
            ..fitted
        }
    }

    /// Where a bird is on the screen.
    pub fn on_screen(&self, number: u32) -> Option<Pos2> {
        Some(self.to_screen(self.canvas?, self.place(number)?.at))
    }

    /// How many birds would look past a point although they turn as far as they may.
    pub fn astray(&self, birds: &[Bird], at: Point, aiming: &Aiming) -> usize {
        let Some(at) = self.point(at).map(Look::At) else {
            return 0;
        };
        let places = self.arranged.iter().flat_map(|arranged| &arranged.places);
        let others = places.filter(|place| !self.motion.turned.contains_key(&place.bird));
        let misses = others.filter(|place| {
            let aimed = aiming.aim(&birds[place.bird], **place, at, 0.0);
            aimed.miss.abs() > 25.0
        });
        misses.count()
    }

    pub fn has_decorations(&self) -> bool {
        let arranged = self.arranged.as_ref();
        arranged.is_some_and(|arranged| !arranged.decorations.is_empty())
    }

    /// How many birds there are.
    pub fn count(&self) -> Option<usize> {
        let arranged = self.arranged.as_ref()?;
        Some(arranged.places.len() - arranged.decorations.len())
    }

    /// Whether a decoration is in the picture, and in front of the birds.
    pub fn is_in_front(&self, number: u32) -> Option<bool> {
        let mut decorations = self
            .arranged
            .iter()
            .flat_map(|arranged| &arranged.decorations);
        let its = decorations.find(|(known, _)| *known == number);
        its.map(|(_, is_in_front)| *is_in_front)
    }

    /// The birds that the pattern on the stage doesn't need.
    pub fn unused(&self) -> &[u32] {
        if self.is_whole {
            &self.unused
        } else {
            &[]
        }
    }

    pub fn left_out(&self) -> &[(u32, Flaw)] {
        self.arranged
            .as_ref()
            .map_or(&[], |arranged| &arranged.left_out)
    }
}

/// From the pixels of a picture to the canvas on which birds move.
fn scale([width, height]: [u32; 2]) -> f32 {
    (AREA / (width as f32 * height as f32).max(1.0)).sqrt()
}

/// What is behind a picture without a background.
pub fn checkers(painter: &Painter, rect: Rect) {
    painter.rect_filled(rect, 0.0, paper());
    let side = 9.0;
    let mut mesh = Mesh::default();
    for row in 0..(rect.height() / side).ceil() as usize {
        for column in (row % 2..(rect.width() / side).ceil() as usize).step_by(2) {
            let min = rect.min + vec2(column as f32, row as f32) * side;
            let square = Rect::from_min_size(min, Vec2::splat(side)).intersect(rect);
            mesh.add_colored_rect(square, rail().gamma_multiply(0.45));
        }
    }
    painter.add(mesh);
}

/// A knob on a stem, with an arrow along the circle on which it goes around the bird.
fn paint_handle(painter: &Painter, from: Pos2, to: Pos2) {
    let out = (to - from).normalized();
    let edge = to - out * HANDLE;
    for (width, color) in [(4.0, paper()), (2.0, blue())] {
        painter.line_segment([from, edge], Stroke::new(width, color));
    }
    painter.circle_filled(to, HANDLE + 1.5, paper());
    painter.circle_filled(to, HANDLE, blue());
    // The middle of the arrow's circle is on the side of the bird.
    let radius = 13.0;
    let middle = to - out * (radius - 2.0);
    let at = |degrees: f32| middle + Vec2::angled(out.angle() + degrees.to_radians()) * radius;
    let stroke = Stroke::new(2.0_f32, paper());
    let arc = Vec::from_iter((-4..=4).map(|k| at(9.0 * k as f32)));
    painter.line(arc, stroke);
    for side in [-1.0, 1.0] {
        let tip = at(side * 42.0);
        let back = (at(side * 24.0) - tip).normalized();
        for turn in [-0.7, 0.7] {
            let barb = Vec2::angled(back.angle() + turn) * 5.0;
            painter.line_segment([tip, tip + barb], stroke);
        }
    }
}

#[cfg(test)]
mod tests {
    use beaker::collage::{arrange, made_up, Layout, Names, Style};

    use super::*;

    #[test]
    fn birds_that_look_at_a_point_cover_no_names() {
        let mut birds = made_up::birds(7);
        for bird in &mut birds {
            bird.about.names = Some(Names {
                english: None,
                scientific: "Gallinula galeata".into(),
                ..Names::default()
            });
        }
        let style = Style::of(Layout::Plate);
        let found = arrange(&birds, [800, 1000], &style, &|_| true).unwrap();
        let rows = found.setting.rows.clone();
        let mut stage = Stage {
            arranged: Some(Arranged {
                places: found.places.clone(),
                rows: rows.clone(),
                ..Arranged::default()
            }),
            ..Stage::default()
        };
        stage.motion.go(&found.places);
        let aiming = Aiming {
            slack: 0.0,
            ..style.aiming()
        };
        let mut has_moved = false;
        for corner in [[0.0, 0.0], [800.0, 0.0], [800.0, 1000.0], [0.0, 1000.0]] {
            let look = Look::At(Point::new(corner[0], corner[1]));
            for _ in 0..90 {
                stage.motion.step(&birds, Some((look, aiming)), 1.0 / 60.0);
            }
            for pose in stage.motion.step(&birds, Some((look, aiming)), 0.0) {
                let bird = &birds[pose.place.bird];
                let place = stage.fitted(bird, pose.place);
                has_moved |= place != pose.place;
                let bounds = place.bounds(bird);
                let is_in = |[top, bottom]: &[f32; 2]| {
                    bounds.top > top - 0.1 && bounds.bottom < bottom + 0.1
                };
                assert!(rows.iter().any(is_in), "{bounds:?} {rows:?}");
            }
        }
        assert!(has_moved);
    }
}
