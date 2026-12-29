//! The canvas. Birds are textured meshes, so they can look at a finger sixty times a second. What lies below and above
//! them, patterns and prints are whole pictures from the studio, which fade in.

use std::collections::{BTreeMap, HashMap};

use beaker::collage::motion::{Motion, Pose};
use beaker::collage::{Aiming, Bird, Flaw, Look, Place, Point};
use egui::epaint::{Mesh, Vertex};
use egui::{
    pos2, vec2, Color32, ColorImage, Context, Painter, Pos2, Rect, Shape, Stroke, TextureHandle,
    TextureOptions, Ui, Vec2,
};

use crate::collage::studio::{Answer, Arranged, Told};
use crate::collage::Hand;
use crate::style::{blue, hair, paper, rail};

/// How long birds go on looking at a pointer that rests, and at the place that a finger has left, in seconds.
const RESTS: f64 = 2.5;
const LEFT: f64 = 0.9;
/// Birds that are so close to a finger or a pointer are touched, in points.
const REACH: f32 = 8.0;
/// How long a picture takes to fade in, in seconds.
const FADE: f64 = 0.22;
/// Birds move on a canvas whose sides have this product, so that a picture with more pixels changes nothing.
const AREA: f32 = 1000.0 * 1000.0;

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
}

impl Layer {
    fn put(&mut self, texture: Option<TextureHandle>, time: f64) {
        self.before = std::mem::replace(&mut self.now, texture);
        self.since = time;
    }

    fn paint(&self, painter: &Painter, canvas: Rect, share: f32) {
        let time = painter.ctx().input(|input| input.time);
        let there = ((time - self.since) / FADE).clamp(0.0, 1.0) as f32;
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
    stickers: HashMap<u32, Sticker>,
    motion: Motion,
    /// Where the birds were drawn last, from back to front.
    poses: Vec<Place>,
    below: Layer,
    above: Layer,
    /// A pattern or a print.
    whole: Layer,
    is_whole: bool,
    /// How much of `whole` is there. A finger that the birds of a print look at makes it go away.
    cover: f32,
    /// The size of the picture that would be saved.
    pub full: Option<[u32; 2]>,
    /// The number of the last picture that is there, and why there is none.
    pub shown: u64,
    pub problem: Option<String>,
    /// What the pointer or the finger did last, and when.
    seen: Option<(Pos2, f64)>,
    time: f64,
    /// Where the canvas was.
    pub canvas: Option<Rect>,
}

/// What the birds are to do in a frame.
pub struct Wish<'a> {
    /// What they look at unless there is a pointer, and how far they may turn.
    pub look: Option<Look>,
    pub aiming: Aiming,
    /// Whether they follow a pointer over the canvas.
    pub follows: bool,
    /// Whether a bird is moved. A print would hide it.
    pub is_moving: bool,
    /// Places that a person has chosen.
    pub hands: &'a BTreeMap<u32, Hand>,
    /// Compared with the size that they have.
    pub grown: f32,
    pub held: Option<u32>,
    /// A bird that is not painted, because another one is about to take its place.
    pub hidden: Option<u32>,
    /// A point that they look at all the time.
    pub pin: Option<Point>,
    pub is_transparent: bool,
}

impl Stage {
    /// Takes an answer of the studio.
    pub fn take(&mut self, ctx: &Context, birds: usize, (answer, bytes): Told) {
        let time = ctx.input(|input| input.time);
        let texture = |name: &str, [width, height]: [u32; 2], bytes: Option<Vec<u8>>| {
            let size = [width as usize, height as usize];
            let bytes = bytes.filter(|bytes| !bytes.is_empty())?;
            let image = ColorImage::from_rgba_premultiplied(size, &bytes);
            let options = TextureOptions {
                mipmap_mode: Some(egui::TextureFilter::Linear),
                ..TextureOptions::LINEAR
            };
            Some(ctx.load_texture(name, image, options))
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
                self.motion.go(&arranged.places);
                self.arranged = Some(*arranged);
                if self.is_whole {
                    self.is_whole = false;
                    match self.cover > 0.0 {
                        true => self.whole.put(None, time),
                        false => self.whole = Layer::default(),
                    }
                }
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
            Answer::Whole { number, size, full } => {
                self.shown = number;
                self.problem = None;
                self.full = Some(full);
                self.whole.put(texture("collage", size, bytes), time);
                (self.is_whole, self.cover) = (true, 1.0);
            }
            Answer::Failed { number, problem } => {
                self.shown = number;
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

    /// The bird at a point of the screen: the one in front, or the nearest if the point is a little beside them.
    pub fn bird_at(&self, birds: &[Bird], at: Pos2) -> Option<u32> {
        let canvas = self.canvas.filter(|canvas| canvas.contains(at))?;
        let scale = canvas.width() / self.size(canvas).x;
        let at = self.to_canvas(canvas, at);
        let away = |place: &Place| {
            let own = place.frame().to_bird(at);
            (birds[place.bird].outline.distance(own) * place.size * scale).max(0.0)
        };
        let all = self.poses.iter().rev().map(|place| (away(place), place));
        let near = all.filter(|(away, _)| *away < REACH);
        let (_, hit) = near.min_by(|a, b| a.0.total_cmp(&b.0))?;
        Some(hit.bird as u32)
    }

    /// The box around a bird, on the screen.
    pub fn area_of(&self, birds: &[Bird], number: u32) -> Option<Rect> {
        let (canvas, place) = (self.canvas?, self.place(number)?);
        let bounds = place.bounds(&birds[place.bird]).corners();
        let points = Vec::from_iter(bounds.map(|at| self.to_screen(canvas, at)));
        Some(Rect::from_points(&points))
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

    #[cfg(test)]
    pub fn poses(&self) -> &[Place] {
        &self.poses
    }

    /// The size of the canvas on which the birds move.
    fn size(&self, canvas: Rect) -> Vec2 {
        let shape = canvas.width() / canvas.height();
        vec2((AREA * shape).sqrt(), (AREA / shape).sqrt())
    }

    pub fn to_canvas(&self, canvas: Rect, at: Pos2) -> Point {
        let at = (at - canvas.min) / canvas.size() * self.size(canvas);
        Point::new(at.x, at.y)
    }

    fn to_screen(&self, canvas: Rect, at: Point) -> Pos2 {
        canvas.min + vec2(at.x, at.y) / self.size(canvas) * canvas.size()
    }

    /// Paints the collage, and moves the birds. `pointer` is over the canvas.
    pub fn paint(
        &mut self,
        ui: &Ui,
        canvas: Rect,
        birds: &[Bird],
        wish: &Wish,
        pointer: Option<Pos2>,
    ) {
        self.canvas = Some(canvas);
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
        let is_looking = self.looks(ui, wish, pointer, time);
        if self.arranged.is_some() {
            self.below.paint(&painter, canvas, 1.0);
            self.paint_birds(ui, &painter, canvas, birds, wish, is_looking, seconds);
            self.above.paint(&painter, canvas, 1.0);
        }
        let covers = !((is_looking || wish.is_moving) && self.arranged.is_some());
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
        if let Some(place) = wish.held.and_then(|held| self.place(held)) {
            let rim = birds[place.bird].outline.rim(-0.08);
            let rim = rim.into_iter().map(|own| place.frame().to_canvas(own));
            let points = Vec::from_iter(rim.map(|at| self.to_screen(canvas, at)));
            for (radius, color) in [(2.6, paper()), (1.5, blue())] {
                let dot = |at: &Pos2| Shape::circle_filled(*at, radius, color);
                painter.extend(points.iter().map(dot));
            }
        }
        if let Some(pin) = wish.pin {
            let at = canvas.min + vec2(pin.x, pin.y) * canvas.size();
            painter.circle_stroke(at, 9.0, Stroke::new(4.0_f32, paper().gamma_multiply(0.8)));
            painter.circle_stroke(at, 9.0, Stroke::new(2.0_f32, blue()));
        }
        // Paper that is as light as the page needs an edge.
        let edge = Stroke::new(1.0_f32, hair());
        ui.painter()
            .rect_stroke(canvas, 0.0, edge, egui::StrokeKind::Outside);
    }

    /// Whether the birds look at a pointer or a finger.
    fn looks(&mut self, ui: &Ui, wish: &Wish, pointer: Option<Pos2>, time: f64) -> bool {
        if !wish.follows {
            self.seen = None;
            return false;
        }
        let is_active = ui.input(|input| input.pointer.is_moving() || input.pointer.any_down());
        if let Some(pointer) = pointer.filter(|_| is_active) {
            self.seen = Some((pointer, time));
        }
        let rests = if pointer.is_some() { RESTS } else { LEFT };
        let Some((_, when)) = self.seen.filter(|(_, when)| time - when < rests) else {
            self.seen = None;
            return false;
        };
        let left = std::time::Duration::from_secs_f64(when + rests - time + 0.01);
        ui.ctx().request_repaint_after(left);
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn paint_birds(
        &mut self,
        ui: &Ui,
        painter: &Painter,
        canvas: Rect,
        birds: &[Bird],
        wish: &Wish,
        is_looking: bool,
        seconds: f32,
    ) {
        let at = self.seen.map(|(at, _)| self.to_canvas(canvas, at));
        let look = at.filter(|_| is_looking).map(Look::At).or(wish.look);
        let target = look.map(|look| (look, wish.aiming));
        if crate::is_calm() {
            for _ in 0..4 {
                self.motion.step(birds, target, 1.0);
            }
        }
        let mut poses = self.motion.step(birds, target, seconds);
        let raised = |pose: &Pose| {
            wish.hands
                .get(&(pose.place.bird as u32))
                .map(|hand| hand.raised)
        };
        poses.sort_by_key(raised);
        let (size, scale) = (self.size(canvas), canvas.width() / self.size(canvas).x);
        self.poses.clear();
        for mut pose in poses {
            let number = pose.place.bird as u32;
            if let Some(at) = wish.hands.get(&number).and_then(|hand| hand.at) {
                pose.place.at = Point::new(at.x * size.x, at.y * size.y);
            }
            pose.place.size *= wish.grown;
            let hand = wish.hands.get(&number);
            if hand.is_none_or(|hand| hand.at.is_none() && hand.grown == 1.0) {
                pose.place = self.in_row(&birds[pose.place.bird], pose.place);
            }
            self.poses.push(pose.place);
            let sticker = self.stickers.get(&number);
            let sticker = sticker.filter(|_| wish.hidden != Some(number));
            let Some(Sticker { texture, area }) = sticker else {
                continue;
            };
            let frame = pose.place.frame();
            let mut mesh = Mesh::with_texture(texture.id());
            let [left, top, width, height] = *area;
            let corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)].map(|(x, y)| {
                let own = Point::new((left + x * width) * pose.width, top + y * height);
                let at = frame.to_canvas(own);
                (canvas.min + vec2(at.x, at.y) * scale, pos2(x, y))
            });
            for (pos, uv) in corners {
                let color = Color32::WHITE;
                mesh.vertices.push(Vertex { pos, uv, color });
            }
            mesh.indices.extend([0, 1, 2, 0, 2, 3]);
            painter.add(mesh);
        }
        if !self.motion.is_still() || is_looking && wish.follows {
            ui.ctx().request_repaint();
        }
    }

    /// The place of a bird that covers no name, although it turns, glides, or was cut out anew.
    fn in_row(&self, bird: &Bird, place: Place) -> Place {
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
        Place {
            at: place.at + fitted.at - home.at,
            ..fitted
        }
    }

    /// Where a bird is on the screen.
    pub fn on_screen(&self, number: u32) -> Option<Pos2> {
        Some(self.to_screen(self.canvas?, self.place(number)?.at))
    }

    /// How many birds would look past a point although they turn as far as they may.
    pub fn astray(&self, birds: &[Bird], at: Point, aiming: &Aiming) -> usize {
        let Some(canvas) = self.canvas else {
            return 0;
        };
        let size = self.size(canvas);
        let at = Look::At(Point::new(at.x * size.x, at.y * size.y));
        let places = self.arranged.iter().flat_map(|arranged| &arranged.places);
        let misses = places.filter(|place| {
            let aimed = aiming.aim(&birds[place.bird], **place, at, 0.0);
            aimed.miss.abs() > 25.0
        });
        misses.count()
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

#[cfg(test)]
mod tests {
    use beaker::collage::{arrange, made_up, Layout, Names, Style};

    use super::*;

    #[test]
    fn birds_that_look_at_a_finger_cover_no_names() {
        let mut birds = made_up::birds(7);
        for bird in &mut birds {
            bird.about.names = Some(Names {
                english: None,
                scientific: "Gallinula galeata".into(),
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
                let place = stage.in_row(bird, pose.place);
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
