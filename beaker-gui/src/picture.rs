//! One photo, as large as there is room: all of it, a bird, its head, or the eye with every pixel of the photo.
//!
//! The camera is the place of the whole photo on the screen. Each step has a place of its own, and what somebody adds
//! with two fingers or the wheel is on top of that. For the steps, exactly the pixels of the screen are made in the
//! background, also for the photos that may come next, so that nothing has to be waited for. Everything else is cut
//! out of the photo itself.

use beaker::geometry::{BBox, PixelRect};
use egui::{pos2, vec2, Color32, Context, Id, Pos2, Rect, Role, Sense, TextureHandle};
use egui::{TextureId, Ui, Vec2, WidgetInfo};

use crate::collection::Sight;
use crate::stir::{self, Bulge, Way};
use crate::view::Cx;
use crate::work::Full;

/// All of a texture.
pub const EVERYTHING: Rect = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
/// How long it takes to go closer, in seconds.
const TIME: f64 = 0.26;
/// How long the neighbor of a photo takes for the rest of its way.
const SLIDE: f64 = 0.2;
/// How long nothing has to move until the photo is drawn with all of its detail.
const REST: f64 = 0.12;
/// The space between neighbors.
const GAP: f32 = 16.0;
/// The room for the buttons at the bottom of the view, which do not cover a bird.
const BUTTONS: f32 = 60.0;
/// How far a finger slides to the next photo.
const FAR: f32 = 56.0;
/// How far down in the view the eye is, and which part of its width the head takes.
const EYE: f32 = 0.45;
const HEAD: f32 = 1.0 / 2.3;

/// How close one looks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Near {
    #[default]
    Photo,
    Bird,
    Head,
    /// The pixels of the photo one to one with those of the screen, or larger.
    Eye,
}

impl Near {
    #[cfg(test)]
    const ALL: [Near; 4] = [Near::Photo, Near::Bird, Near::Head, Near::Eye];

    /// Where a touch leads: straight to the head, then to the eye, and back.
    pub fn closer(self) -> Self {
        match self {
            Near::Photo | Near::Bird => Near::Head,
            Near::Head => Near::Eye,
            Near::Eye => Near::Photo,
        }
    }
}

/// What to show, and how it behaves.
#[derive(Clone, Copy)]
pub struct Scene<'a> {
    pub photo: usize,
    /// The bird to look at.
    pub sight: Option<Sight>,
    /// Whether the eye stays where it is from photo to photo, also if there is nothing beside the photo then. Sliding
    /// leads to the next shot at once.
    pub is_series: bool,
    /// The photos before and after this one.
    pub beside: [Option<usize>; 2],
    /// What a screen reader says.
    pub name: &'a str,
}

/// What happened in a frame.
#[derive(Debug, Clone, Copy)]
pub struct Seen {
    /// The place of the whole photo on the screen.
    pub place: Rect,
    /// Where it was touched, in pixels of the photo.
    pub touched: Option<Pos2>,
    /// Where the pointer is on the screen, if nothing is above the photo there.
    pub pointer: Option<Pos2>,
    /// To the neighbor before (-1) or after (1).
    pub beside: Option<i32>,
    /// Whether it is at a step or flying to one, so that what lies on it can be drawn.
    pub is_at_rest: bool,
}

/// What was drawn last.
#[derive(Clone, Copy)]
struct Last {
    photo: usize,
    near: Near,
    view: Rect,
    place: Rect,
}

pub struct Picture {
    pub near: Near,
    zoom: f32,
    moved: Vec2,
    last: Option<Last>,
    /// Where it comes from, and since when.
    flight: Option<(Rect, f64)>,
    /// How far it is slid to the side, and since when it goes back from there.
    slid: f32,
    back: Option<(f32, f64)>,
    /// The time of the last movement.
    moves: f64,
    /// A bird that answers to a tap, with its photo and its box in pixels of the photo.
    tapped: Option<(usize, Rect)>,
}

/// The pictures of a photo that were painted in a frame, one above the other, and how far they were slid.
#[derive(Default)]
struct Painted {
    slid: Vec2,
    all: Vec<(TextureId, Rect, Rect)>,
}

impl Default for Picture {
    fn default() -> Self {
        Self {
            near: Near::Photo,
            zoom: 1.0,
            moved: Vec2::ZERO,
            last: None,
            flight: None,
            slid: 0.0,
            back: None,
            moves: 0.0,
            tapped: None,
        }
    }
}

/// The scale of a step, in points per pixel of the photo.
fn scale(view: Vec2, sight: Option<Sight>, size: Vec2, near: Near, dots: f32) -> f32 {
    let fit = (view / size).min_elem().min(1.0);
    let Some(sight) = sight.filter(|_| near != Near::Photo) else {
        return match near {
            Near::Eye => fit.max(1.0 / dots),
            _ => fit,
        };
    };
    let body = vec2(sight.body.width(), sight.body.height()).max(vec2(1.0, 1.0));
    // A small bird stays small, because enlarging it shows nothing more.
    let room = view - vec2(0.0, BUTTONS.min(0.2 * view.y));
    let bird = (room / (1.12 * body)).min_elem().clamp(fit, fit.max(1.0));
    let side = view.x.min(1.15 * view.y);
    let head = (side * HEAD / sight.head.max(1.0)).clamp(bird, bird.max(1.6));
    match near {
        Near::Photo | Near::Bird => bird,
        Near::Head => head,
        // Whole pixels of the screen for each pixel of the photo, and closer than the head.
        Near::Eye => {
            let times = (1.4 * head * dots).ceil().max(1.0);
            let most = (2.5 * dots).round().max(1.0);
            (times.min(most) / dots).max(head)
        }
    }
}

/// The corner of the whole photo in a view if nobody has moved it.
fn corner(view: Rect, scene: &Scene, size: Vec2, near: Near, scale: f32) -> Pos2 {
    let (focus, anchor) = match (near, scene.sight) {
        (Near::Photo, _) | (_, None) => (size / 2.0, view.center()),
        (Near::Bird, Some(sight)) => {
            let up = BUTTONS.min(0.2 * view.height()) / 2.0;
            (
                Vec2::from(sight.body.center()),
                view.center() - vec2(0.0, up),
            )
        }
        (_, Some(sight)) => (
            Vec2::from(sight.eye),
            pos2(view.center().x, view.top() + EYE * view.height()),
        ),
    };
    anchor - focus * scale
}

/// The place of the whole photo in a view. `zoom` and `moved` are what somebody added.
fn place(
    view: Rect,
    scene: &Scene,
    size: Vec2,
    near: Near,
    [zoom, dots]: [f32; 2],
    moved: Vec2,
) -> Rect {
    let scale = zoom * scale(view.size(), scene.sight, size, near, dots);
    let mut corner = corner(view, scene, size, near, scale) + moved;
    let all = size * scale;
    if !scene.is_series || near <= Near::Bird {
        // No ground beside a photo that is larger than the view, and a smaller one is in the middle.
        for k in 0..2 {
            let least = view.max[k] - all[k];
            corner[k] = if all[k] >= view.size()[k] {
                corner[k].clamp(least, view.min[k])
            } else {
                view.center()[k] - all[k] / 2.0
            };
        }
    }
    if scale * dots >= 0.999 {
        // Whole pixels, or they would be mixed.
        corner = ((corner.to_vec2() * dots).round() / dots).to_pos2();
    }
    Rect::from_min_size(corner, all)
}

/// The part of a photo in view, how many pixels of the screen it takes, and its place.
fn part(view: Rect, place: Rect, size: Vec2, dots: f32) -> Option<(PixelRect, [u32; 2], Rect)> {
    let seen = view.intersect(place);
    if !seen.is_positive() {
        return None;
    }
    let scale = place.width() / size.x;
    let (min, max) = if scale * dots >= 0.999 {
        // All of each pixel.
        let min = ((seen.min - place.min) / scale + Vec2::splat(0.01)).floor();
        let max = ((seen.max - place.min) / scale - Vec2::splat(0.01)).ceil();
        (min, max.min(size))
    } else {
        let snap = |at: Pos2| (at.to_vec2() * dots).round() / dots;
        let (min, max) = (snap(seen.min), snap(seen.max));
        let own = |at: Vec2| ((at - place.min.to_vec2()) / scale).round();
        (own(min).max(Vec2::ZERO), own(max).min(size))
    };
    let own = max - min;
    if own.min_elem() < 1.0 {
        return None;
    }
    let part = PixelRect {
        x: min.x as u32,
        y: min.y as u32,
        width: own.x as u32,
        height: own.y as u32,
    };
    let at = Rect::from_min_size(place.min + min * scale, own * scale);
    let at = Rect::from_min_max(
        ((at.min.to_vec2() * dots).round() / dots).to_pos2(),
        ((at.max.to_vec2() * dots).round() / dots).to_pos2(),
    );
    let pixels = (at.size() * dots).round().max(vec2(1.0, 1.0));
    Some((part, [pixels.x as u32, pixels.y as u32], at))
}

impl Picture {
    /// Goes to a step and forgets what somebody has added.
    pub fn go(&mut self, near: Near) {
        (self.near, self.zoom, self.moved) = (near, 1.0, Vec2::ZERO);
    }

    /// Shows the same part as another picture.
    pub fn follow(&mut self, other: &Self) {
        (self.near, self.zoom, self.moved) = (other.near, other.zoom, other.moved);
    }

    pub fn is_like(&self, other: &Self) -> bool {
        (self.near, self.zoom, self.moved) == (other.near, other.zoom, other.moved)
    }

    /// Whether somebody has chosen a view between the steps.
    pub fn is_free(&self) -> bool {
        self.zoom != 1.0 || self.moved != Vec2::ZERO
    }

    /// Shows a photo in `view`.
    pub fn show(&mut self, ui: &mut Ui, cx: &mut Cx, view: Rect, scene: &Scene) -> Seen {
        let id = ui.scope_id().with("picture");
        let response = ui.interact(view, id, Sense::click_and_drag());
        response.widget_info(|| WidgetInfo::labeled(Role::Image, true, scene.name));
        let one = &cx.collection.photos[scene.photo];
        let full = cx.full.get(scene.photo).and_then(|full| full.as_ref().ok());
        let size = one.size().or(full.map(|full| full.size));
        let size = size.unwrap_or([3000, 2000]);
        let size = vec2(size[0] as f32, size[1] as f32);
        let (time, dots) = (ui.input(|input| input.time), ui.pixels_per_point());
        let is_calm = crate::is_calm();

        let is_other = self.last.is_some_and(|last| last.photo != scene.photo);
        if is_other {
            self.flight = None;
            if !scene.is_series {
                (self.zoom, self.moved) = (1.0, Vec2::ZERO);
            }
            if self.slid != 0.0 && !scene.is_series {
                // The neighbor comes from where it was when the finger let go.
                let way = view.width() + GAP;
                self.slid += if self.slid < 0.0 { way } else { -way };
                self.back = Some((self.slid, time));
            }
        }
        let before = place(view, scene, size, self.near, [self.zoom, dots], self.moved);
        let beside = self.touch(ui, view, scene, &response, before, size);
        let goal = place(view, scene, size, self.near, [self.zoom, dots], self.moved);
        if self.is_free() {
            self.settle(view, scene, size, dots);
        }

        // From one step to the next, and to the room that is left when the drawer opens.
        if let Some(last) = self.last.filter(|_| !is_other) {
            let has_moved = last.view.size() != view.size() && self.flight.is_none();
            let is_drawer = has_moved && last.view.width() == view.width();
            if (last.near != self.near || is_drawer) && !is_calm {
                self.flight = Some((last.place, time));
            }
        }
        let mut now = goal;
        if let Some((from, start)) = self.flight {
            let share = ((time - start) / TIME) as f32;
            if share < 1.0 {
                now = between(from, goal, 1.0 - (1.0 - share).powi(3));
                ui.ctx().request_repaint();
            } else {
                self.flight = None;
            }
        }
        if let Some((from, start)) = self.back {
            let share = ((time - start) / SLIDE) as f32;
            if share < 1.0 && !is_calm {
                self.slid = from * (1.0 - share).powi(3);
                ui.ctx().request_repaint();
            } else {
                (self.slid, self.back) = (0.0, None);
            }
        }
        let (slid, way) = (vec2(self.slid, 0.0), view.width() + GAP);
        let is_at_rest = self.flight.is_none() && self.slid == 0.0;
        let mut painted = Painted {
            slid,
            ..Painted::default()
        };
        if self.paint(ui, cx, view, scene, size, [goal, now], &mut painted) {
            let line = view.with_min_y(view.bottom() - 3.0);
            crate::widgets::alive(ui, line);
        }
        self.answer(ui, view, scene.photo, now, size, &painted);
        if self.slid != 0.0 {
            let side = usize::from(self.slid < 0.0);
            if let Some(photo) = scene.beside[side] {
                let off = slid + vec2(if side == 0 { -way } else { way }, 0.0);
                neighbor(ui, cx, view, photo, off, dots);
            }
        }
        self.last = Some(Last {
            photo: scene.photo,
            near: self.near,
            view,
            place: now,
        });
        let scale = now.width() / size.x;
        let touched = response.clicked().then(|| response.interact_pointer_pos());
        let touched = touched
            .flatten()
            .map(|at| ((at - now.min) / scale).to_pos2());
        Seen {
            place: now,
            touched,
            pointer: response.hover_pos(),
            beside,
            is_at_rest,
        }
    }

    /// A bird that was tapped gets a little larger. `bbox` is in pixels of the photo.
    pub fn tap(&mut self, ctx: &Context, photo: usize, bbox: BBox) {
        let area = Rect::from_min_max(pos2(bbox.x1, bbox.y1), pos2(bbox.x2, bbox.y2));
        self.tapped = Some((photo, area));
        stir::tap(ctx, Self::id(photo, area), Way::SWELL);
    }

    fn id(photo: usize, area: Rect) -> Id {
        Id::unique("bird in a photo").with((photo, area.min.x as i32, area.min.y as i32))
    }

    /// Paints the bird that answers above the photo at rest, which it covers.
    fn answer(
        &mut self,
        ui: &Ui,
        view: Rect,
        photo: usize,
        place: Rect,
        size: Vec2,
        painted: &Painted,
    ) {
        let Some((_, area)) = self.tapped.filter(|(tapped, _)| *tapped == photo) else {
            return;
        };
        let Some(stir) = stir::now(ui.ctx(), Self::id(photo, area)) else {
            self.tapped = None;
            return;
        };
        let scale = place.width() / size.x;
        let at = |at: Pos2| place.min + painted.slid + at.to_vec2() * scale;
        let area = Rect::from_min_max(at(area.min), at(area.max));
        let painter = ui.painter().with_clip_rect(view);
        for &(texture, uv, at) in &painted.all {
            Bulge { area, stir }.paint(&painter, texture, uv, at);
        }
    }

    /// Fingers, the mouse and the wheel. Returns whether they lead to a neighbor.
    fn touch(
        &mut self,
        ui: &Ui,
        view: Rect,
        scene: &Scene,
        response: &egui::Response,
        place: Rect,
        size: Vec2,
    ) -> Option<i32> {
        let (zoom, scrolled, fingers, is_touch, time) = ui.input(|input| {
            let scrolled = input.smooth_scroll_delta();
            let touch = input.multi_touch();
            let is_touch = input.any_touches();
            (input.zoom_delta(), scrolled, touch, is_touch, input.time)
        });
        let pointer = fingers
            .map(|touch| touch.center_pos)
            .or(response.hover_pos());
        let pointer = pointer.filter(|at| view.contains(*at) && response.contains_pointer());
        let is_whole = self.near == Near::Photo && self.zoom <= 1.0;
        if let Some(pointer) = pointer {
            let mut by = fingers.map_or(Vec2::ZERO, |touch| touch.translation_delta);
            if fingers.is_none() && !is_whole && zoom == 1.0 {
                by += scrolled;
            }
            if zoom != 1.0 || by != Vec2::ZERO {
                self.enlarge(
                    ui,
                    view,
                    scene,
                    [place, Rect::from_pos(pointer)],
                    size,
                    zoom,
                    by,
                );
                self.moves = time;
            }
        }
        if fingers.is_some() {
            self.slid = 0.0;
            return None;
        }
        let by = response.drag_delta();
        let is_pulled = !is_whole && (!scene.is_series || self.zoom != 1.0 || !is_touch);
        if is_pulled {
            if by != Vec2::ZERO {
                self.moved += by;
                self.moves = time;
            }
            return None;
        }
        if response.dragged() {
            self.back = None;
            self.slid += by.x;
            if scene.is_series {
                // Each stretch of the way is a shot, back and forth.
                if by.y.abs() > by.x.abs() && !is_whole {
                    self.moved.y += by.y;
                    self.moves = time;
                }
                if self.slid.abs() >= FAR {
                    let to = if self.slid < 0.0 { 1 } else { -1 };
                    self.slid = 0.0;
                    return Some(to);
                }
            } else if self.slid != 0.0 && scene.beside[usize::from(self.slid < 0.0)].is_none() {
                // There is nothing there, so it follows only a little.
                self.slid -= 0.7 * by.x;
            }
            return None;
        }
        if response.drag_stopped() {
            let speed = ui.input(|input| input.pointer.velocity().x);
            let side = usize::from(self.slid < 0.0);
            let is_fast = speed.abs() > 400.0 && (speed < 0.0) == (self.slid < 0.0);
            let is_far = self.slid.abs() > 0.3 * view.width() || is_fast && self.slid.abs() > 12.0;
            if scene.is_series {
                self.slid = 0.0;
            } else if is_far && scene.beside[side].is_some() {
                return Some(if side == 0 { -1 } else { 1 });
            } else {
                self.back = Some((self.slid, time));
            }
        }
        None
    }

    /// Enlarges the photo around the pointer.
    #[allow(clippy::too_many_arguments)]
    fn enlarge(
        &mut self,
        ui: &Ui,
        view: Rect,
        scene: &Scene,
        [now, pointer]: [Rect; 2],
        size: Vec2,
        zoom: f32,
        by: Vec2,
    ) {
        let dots = ui.pixels_per_point();
        let own = scale(view.size(), scene.sight, size, self.near, dots);
        let fit = scale(view.size(), scene.sight, size, Near::Photo, dots);
        let most = (8.0 / dots).max(fit);
        let scale = (self.zoom * own * zoom).clamp(fit, most);
        if scale <= 1.001 * fit && zoom < 1.0 {
            self.near = Near::Photo;
            (self.zoom, self.moved) = (1.0, Vec2::ZERO);
            return;
        }
        let at = pointer.min;
        let corner = at + (now.min - at) * (scale / (now.width() / size.x)) + by;
        self.zoom = scale / own;
        let home = self::corner(view, scene, size, self.near, scale);
        self.moved = corner - home;
        self.settle(view, scene, size, dots);
    }

    /// Forgets the part of a movement that led beyond the edge of the photo.
    fn settle(&mut self, view: Rect, scene: &Scene, size: Vec2, dots: f32) {
        if scene.is_series && self.near > Near::Bird {
            // The eye stays in the view.
            let most = 0.45 * self.zoom.max(1.0) * view.size();
            self.moved = self.moved.clamp(-most, most);
            return;
        }
        let real = place(view, scene, size, self.near, [self.zoom, dots], self.moved);
        let home = corner(view, scene, size, self.near, real.width() / size.x);
        self.moved = real.min - home;
    }

    /// Returns whether the right picture takes long.
    #[allow(clippy::too_many_arguments)]
    fn paint(
        &mut self,
        ui: &mut Ui,
        cx: &mut Cx,
        view: Rect,
        scene: &Scene,
        size: Vec2,
        [goal, now]: [Rect; 2],
        painted: &mut Painted,
    ) -> bool {
        let (photo, dots, slid) = (scene.photo, ui.pixels_per_point(), painted.slid);
        let painter = ui.painter().with_clip_rect(view);
        let mut draw = |texture: TextureId, uv: Rect, at: Rect| {
            let at = at.translate(slid);
            painter.image(texture, at, uv, Color32::WHITE);
            painted.all.push((texture, uv, at));
        };
        let fit = scale(view.size(), None, size, Near::Photo, dots);
        let whole = place(view, scene, size, Near::Photo, [1.0, dots], Vec2::ZERO);
        let snapped = part(view, whole, size, dots).map_or(whole, |(_, _, at)| at);
        let base = cx.picture(ui, snapped.size(), photo, None);
        let full = cx
            .full
            .get(photo)
            .and_then(|full| full.as_ref().ok())
            .cloned();
        let is_whole = goal.width() / size.x <= 1.001 * fit;
        if is_whole && now == goal {
            if let Some(base) = base {
                draw(base.texture, base.uv, snapped);
                if self.near == Near::Photo && slid == Vec2::ZERO {
                    cx.note(photo, snapped, None, Some(base));
                }
            }
        } else if let Some(full) = full.as_ref().filter(|_| !is_whole) {
            draw(full.screen.id(), EVERYTHING, now);
        } else if let Some(base) = base {
            draw(base.texture, base.uv, now);
        }

        // What the finger will ask for next is made as well.
        let steps = [(self.near, true), (self.near.closer(), false)];
        let mut is_there = is_whole;
        for (near, is_now) in steps {
            if near == Near::Photo || scene.sight.is_none() || is_now && self.is_free() {
                continue;
            }
            let own = place(view, scene, size, near, [1.0, dots], Vec2::ZERO);
            let Some((part, pixels, at)) = part(view, own, size, dots) else {
                continue;
            };
            let texture = cx.exact(photo, part, pixels);
            if let Some(texture) = texture.filter(|_| is_now) {
                draw(texture, EVERYTHING, moved(at, own, now));
                is_there = true;
            }
        }
        let time = ui.input(|input| input.time);
        if is_there || now != goal {
            return is_whole && cx.tiles.is_slow(photo, None);
        }
        let scale = goal.width() / size.x * dots;
        if scale > 0.999 {
            if let Some(full) = full {
                let all = close(ui, &painter, &full, view, goal, size);
                painted.all.extend(all);
                return false;
            }
            return cx.full.is_slow(photo);
        }
        let is_down = ui.input(|input| input.pointer.any_down());
        let since = time - self.moves;
        if self.is_free() && (since < REST || is_down) {
            // Making this takes a moment, so it waits until nothing moves.
            let left = std::time::Duration::from_secs_f64((REST - since).max(0.02));
            ui.ctx().request_repaint_after(left);
            return false;
        }
        if let Some((part, pixels, at)) = part(view, goal, size, dots) {
            match cx.exact(photo, part, pixels) {
                Some(texture) => draw(texture, EVERYTHING, at),
                None => return cx.tiles.is_slow(photo, Some(part)),
            }
        }
        false
    }
}

/// Asks for the picture of a photo that may come next, at the same step.
pub fn prepare(ui: &Ui, cx: &mut Cx, view: Rect, scene: &Scene, near: Near) {
    let Some([width, height]) = cx.collection.photos[scene.photo].size() else {
        return;
    };
    let (size, dots) = (vec2(width as f32, height as f32), ui.pixels_per_point());
    let own = place(view, scene, size, near, [1.0, dots], Vec2::ZERO);
    let Some((part, pixels, at)) = part(view, own, size, dots) else {
        return;
    };
    if near == Near::Photo || scene.sight.is_none() {
        cx.picture(ui, at.size(), scene.photo, None);
    } else {
        cx.exact(scene.photo, part, pixels);
    }
}

/// A picture at one step that nobody can move, such as the eye in a note.
pub fn still(ui: &Ui, cx: &mut Cx, view: Rect, scene: &Scene, near: Near) {
    let Some([width, height]) = cx.collection.photos[scene.photo].size() else {
        return;
    };
    let (size, dots) = (vec2(width as f32, height as f32), ui.pixels_per_point());
    let own = place(view, scene, size, near, [1.0, dots], Vec2::ZERO);
    let Some((part, pixels, at)) = part(view, own, size, dots) else {
        return;
    };
    let painter = ui.painter().with_clip_rect(view.intersect(ui.clip_rect()));
    if let Some(texture) = cx.exact(scene.photo, part, pixels) {
        painter.image(texture, at, EVERYTHING, Color32::WHITE);
    } else if let Some(small) = cx.picture(ui, at.size(), scene.photo, Some(part)) {
        painter.image(small.texture, at, small.uv, Color32::WHITE);
    }
}

/// The photo beside the one that is slid away.
fn neighbor(ui: &Ui, cx: &mut Cx, view: Rect, photo: usize, slid: Vec2, dots: f32) {
    let size = cx.collection.photos[photo].size().unwrap_or([3000, 2000]);
    let size = vec2(size[0] as f32, size[1] as f32);
    let scale = scale(view.size(), None, size, Near::Photo, dots);
    let at = Rect::from_center_size(view.center() + slid, size * scale);
    if let Some(picture) = cx.picture(ui, at.size(), photo, None) {
        let painter = ui.painter().with_clip_rect(view);
        painter.image(picture.texture, at, picture.uv, Color32::WHITE);
    }
}

/// Paints the pixels of a photo that are in `view`, as many of them as are there already, and returns the pictures.
fn close(
    ui: &Ui,
    painter: &egui::Painter,
    full: &Full,
    view: Rect,
    place: Rect,
    size: Vec2,
) -> Vec<(TextureId, Rect, Rect)> {
    let scale = place.width() / size.x;
    let all = Rect::from_min_size(Pos2::ZERO, size);
    let part = Rect::from_min_max(
        ((view.min - place.min) / scale).floor().to_pos2(),
        ((view.max - place.min) / scale).ceil().to_pos2(),
    );
    let part = part.intersect(all);
    if !part.is_positive() {
        return Vec::new();
    }
    let paint = |(texture, own): (TextureHandle, Rect)| {
        let at = Rect::from_min_size(place.min + own.min.to_vec2() * scale, own.size() * scale);
        painter.image(texture.id(), at, EVERYTHING, Color32::WHITE);
        (texture.id(), EVERYTHING, at)
    };
    full.close(ui.ctx(), part).into_iter().map(paint).collect()
}

/// Where a part of a photo is after the whole photo has gone from one place to another.
fn moved(part: Rect, from: Rect, to: Rect) -> Rect {
    if from == to {
        return part;
    }
    let scale = to.width() / from.width();
    let min = to.min + (part.min - from.min) * scale;
    Rect::from_min_size(min, part.size() * scale)
}

fn between(from: Rect, to: Rect, share: f32) -> Rect {
    let mix = |from: Pos2, to: Pos2| from + (to - from) * share;
    Rect::from_min_max(mix(from.min, to.min), mix(from.max, to.max))
}

/// The pixels around the pointer, one to one with those of the screen.
pub struct Magnifier;

/// Its width and height.
const GLASS: f32 = 300.0;

impl Magnifier {
    /// `at` is the place under the pointer in pixels of the photo, and `points` how large one of them is without the
    /// magnifier. Until the photo has been read, its tile is enlarged.
    pub fn show(ui: &Ui, cx: &mut Cx, photo: usize, at: Pos2, pointer: Pos2) {
        cx.full.want(vec![photo]);
        let Some([width, height]) = cx.collection.photos[photo].size() else {
            return;
        };
        let (size, dots) = (vec2(width as f32, height as f32), ui.pixels_per_point());
        let screen = ui.ctx().content_rect();
        // Beside the pointer, on the side with more room.
        let middle = Rect::from_center_size(pointer, vec2(GLASS, GLASS));
        let rect = middle.translate(
            screen.min.to_vec2()
                - middle.min.to_vec2().min(screen.min.to_vec2())
                - (middle.max.to_vec2().max(screen.max.to_vec2()) - screen.max.to_vec2()),
        );
        let place = Rect::from_min_size(pointer - at.to_vec2() / dots, size / dots);
        let layer = egui::LayerId::new(egui::Order::Foreground, Id::unique("magnifier"));
        let painter = ui.ctx().layer_painter(layer);
        painter.rect_filled(rect.expand(3.0), 0.0, Color32::WHITE);
        painter.rect_filled(rect, 0.0, Color32::from_gray(0x77));
        let place = Rect::from_min_size(
            ((place.min.to_vec2() * dots).round() / dots).to_pos2(),
            place.size(),
        );
        let full = cx
            .full
            .get(photo)
            .and_then(|full| full.as_ref().ok())
            .cloned();
        let painter = painter.with_clip_rect(rect);
        if let Some(full) = full {
            painter.image(full.screen.id(), place, EVERYTHING, Color32::WHITE);
            close(ui, &painter, &full, rect, place, size);
        } else if let Some(tile) = cx.picture(ui, vec2(GLASS, GLASS * size.y / size.x), photo, None)
        {
            painter.image(tile.texture, place, tile.uv, Color32::WHITE);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VIEW: Rect = Rect::from_min_max(pos2(0.0, 50.0), pos2(1000.0, 850.0));

    fn sight(x: f32, y: f32, head: f32) -> Option<Sight> {
        Some(Sight {
            size: [6000, 4000],
            body: BBox {
                x1: x - 2.0 * head,
                y1: y - head,
                x2: x + 2.0 * head,
                y2: y + 4.0 * head,
            },
            eye: (x, y),
            head,
            has_head: true,
        })
    }

    fn scene(sight: Option<Sight>, is_series: bool) -> Scene<'static> {
        Scene {
            photo: 0,
            sight,
            is_series,
            beside: [None; 2],
            name: "",
        }
    }

    #[test]
    fn the_whole_photo_fits_the_view_and_is_never_enlarged() {
        let place = |size| {
            place(
                VIEW,
                &scene(None, false),
                size,
                Near::Photo,
                [1.0, 1.0],
                Vec2::ZERO,
            )
        };
        let whole = Rect::from_center_size(VIEW.center(), vec2(1000.0, 500.0));
        assert_eq!(place(vec2(4000.0, 2000.0)), whole);
        assert_eq!(place(vec2(100.0, 100.0)).size(), vec2(100.0, 100.0));
    }

    #[test]
    fn the_eye_stays_where_it_is_from_shot_to_shot() {
        let size = vec2(6000.0, 4000.0);
        for near in [Near::Head, Near::Eye] {
            for (x, y) in [(2000.3, 900.0), (1800.0, 1100.7), (10.0, 10.0)] {
                let scene = scene(sight(x, y, 300.0), true);
                let photo = place(VIEW, &scene, size, near, [1.0, 2.0], vec2(12.0, -30.0));
                let eye = photo.min + vec2(x, y) * (photo.width() / size.x);
                let off = eye - (VIEW.min + vec2(0.5, EYE) * VIEW.size() + vec2(12.0, -30.0));
                assert!(off.length() < 0.5, "{near:?} {off:?}");
            }
        }
    }

    #[test]
    fn each_step_is_closer_and_the_eye_has_whole_pixels() {
        for (head, dots) in [(40.0, 1.0), (40.0, 3.0), (300.0, 2.0), (1500.0, 2.0)] {
            let sight = sight(3000.0, 2000.0, head);
            let size = vec2(6000.0, 4000.0);
            let scales = Near::ALL.map(|near| scale(VIEW.size(), sight, size, near, dots));
            assert!(scales.is_sorted(), "{head} {scales:?}");
            assert_eq!((scales[3] * dots).fract(), 0.0);
        }
        // The head of a photo with many pixels is larger than the view at 100%.
        let large = scale(
            vec2(390.0, 600.0),
            sight(3000.0, 2000.0, 900.0),
            vec2(8000.0, 6000.0),
            Near::Eye,
            2.0,
        );
        assert_eq!(large, 0.5);
    }

    #[test]
    fn a_part_lies_on_the_pixels_of_the_screen() {
        let size = vec2(601.0, 401.0);
        for near in [Near::Bird, Near::Head, Near::Eye] {
            let scene = scene(sight(300.4, 200.7, 60.0), true);
            let place = place(VIEW, &scene, size, near, [1.0, 2.0], Vec2::ZERO);
            let (part, pixels, at) = part(VIEW, place, size, 2.0).unwrap();
            assert_eq!(at.min * 2.0, (at.min * 2.0).round());
            assert_eq!(at.size() * 2.0, vec2(pixels[0] as f32, pixels[1] as f32));
            assert!(part.x + part.width <= 601 && part.y + part.height <= 401);
        }
    }
}
