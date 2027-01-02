//! A scene as a picture that doesn't move: on which canvas it is planned, which moment it shows, and how large it can be.

use beaker_collage::geometry::{Point, Rect};
use beaker_collage::{enlarged, Bird, Place};

use super::explain::shared;
use super::plan::Hides;
use super::{Role, Scene, Shown};
use crate::skin::Skin;

/// How many pixels the canvas has on which a picture is planned: as many as a film of the usual size.
const PLANNED: f32 = 840.0 * 560.0;
/// The seconds between the moments from which the best one is chosen.
const STEP: f32 = 0.1;

/// The canvas on which the scene for a picture of this size is planned. Birds from small photos are smaller on a large canvas, so
/// that they don't look blurred. But a picture and a film of the same birds should show the same scene, so both are planned on a
/// canvas with as many pixels, and [`Painter`](super::Painter) makes the picture larger.
pub fn canvas([width, height]: [u32; 2]) -> [u32; 2] {
    let [width, height] = [width, height].map(|side| side as f32);
    let times = (PLANNED / (width * height)).sqrt();
    [width, height].map(|side| ((side * times).round() as u32).max(1))
}

/// What one needs of a bird to see where it is, and whether it is behind another one.
struct Shape<'a> {
    bird: &'a Bird,
    area: Rect,
    /// Points that are evenly distributed over it, in units.
    points: Vec<Point>,
}

impl<'a> Shape<'a> {
    fn of(bird: &'a Bird) -> Self {
        /// So many points are beside each other on the longer side of a bird, which is enough for the tips of its wings.
        const ACROSS: f32 = 32.0;
        let area = Place::new(0, Point::default(), 1.0).bounds(bird);
        let step = area.size().x.max(area.size().y) / ACROSS;
        let counts = area.size() / step;
        let rows = (0..counts.y.ceil() as u32).map(|k| area.top + (k as f32 + 0.5) * step);
        let points = rows.flat_map(|y| {
            let across = 0..counts.x.ceil() as u32;
            across.map(move |k| Point::new(area.left + (k as f32 + 0.5) * step, y))
        });
        Self {
            bird,
            area,
            points: points.filter(|p| bird.outline.distance(*p) < 0.0).collect(),
        }
    }

    fn on_canvas(&self, shown: &Shown) -> Rect {
        shown.bounds(self.area.size() / 2.0, self.area.center())
    }

    /// How far a point of the canvas is from the bird, in its units. Negative inside of it.
    fn distance(&self, shown: &Shown, at: Point) -> f32 {
        let (off, right, down) = (at - shown.at, shown.right, shown.down);
        let whole = right.x * down.y - right.y * down.x;
        let x = (off.x * down.y - off.y * down.x) / whole;
        let y = (right.x * off.y - right.y * off.x) / whole;
        self.bird.outline.distance(Point::new(x, y))
    }
}

impl Scene {
    /// The birds in a picture of this moment, leaving out those outside the frame.
    pub fn places_at(
        &self,
        time: f32,
        birds: &[Bird],
        skins: &[Skin],
        size: [u32; 2],
    ) -> Vec<Place> {
        let times = self.times(size);
        let places = self.at(time, skins).into_iter().map(|shown| {
            let seat = shown.seat();
            Place {
                at: Point::new(seat.at.x * times.x, seat.at.y * times.y),
                size: seat.size * times.x,
                ..seat
            }
        });
        let [width, height] = size.map(|side| side as f32);
        let is_seen = |place: &Place| {
            let bounds = place.bounds(&birds[place.bird]);
            bounds.right > 0.0 && bounds.left < width && bounds.bottom > 0.0 && bounds.top < height
        };
        places.filter(is_seen).collect()
    }

    /// The cutouts used throughout the film. A bird can have a second pose for flight.
    pub fn cast(&self) -> impl Iterator<Item = usize> + '_ {
        self.actors.iter().flat_map(super::Actor::cutouts)
    }

    /// The decorations in front of the background, in drawing order.
    pub fn decorations(&self) -> impl Iterator<Item = beaker_collage::Decoration> + '_ {
        self.plants.iter().map(|plant| plant.planted.decoration)
    }

    /// The moment that makes the best picture, in seconds: as many birds as possible are on the canvas as a whole, few are behind
    /// others or behind grass, and those in flight hold their wings as in their photos.
    pub fn best(&self, birds: &[Bird], skins: &[Skin]) -> f32 {
        /// A later moment has to be better by this much.
        const BETTER: f32 = 0.01;
        let shapes = Vec::from_iter(birds.iter().map(Shape::of));
        let count = (self.seconds / STEP).round().max(1.0) as usize;
        let mut best = (0.0, f32::MIN);
        for k in 0..count {
            let time = self.seconds * k as f32 / count as f32;
            let worth = self.worth(time, &shapes, skins);
            if worth > best.1 + BETTER {
                best = (time, worth);
            }
        }
        best.0
    }

    /// How good the picture of a moment is. Each bird counts as 1 if nothing is wrong with it.
    fn worth(&self, time: f32, shapes: &[Shape], skins: &[Skin]) -> f32 {
        /// A bird that is cut off by the edge or mostly hidden is worse than one that isn't there.
        const CUT: f32 = -1.0;
        /// How much worse it is if a bird is behind others or behind the grass, and if its head is.
        const HIDDEN: f32 = 2.0;
        const NO_HEAD: f32 = 0.5;
        /// How much worse it is if a bird in front of it touches it or nearly does, and how near that is, in units.
        const TOUCHES: f32 = 0.3;
        const NEAR: f32 = 0.25;
        /// The same for wings that are as high or as low as possible, closed eyes, feet above the ground, and a bird that is
        /// turning around.
        const WINGS: f32 = 0.4;
        const BLINKS: f32 = 0.3;
        const HOPS: f32 = 0.3;
        const TURNS: f32 = 0.8;
        let [width, height] = self.size.map(|side| side as f32);
        let canvas = Rect::around([Point::default(), Point::new(width, height)]);
        let shown = self.at(time, skins);
        let grass = self.stage.cover.as_ref();
        let grass = grass.map(|cover| Hides::new(cover, &self.part, [width, height]));
        let areas = shown.iter().map(|one| shapes[one.bird].on_canvas(one));
        let areas = Vec::from_iter(areas);
        let worth = shown.iter().enumerate().map(|(k, one)| {
            let inside = shared(&areas[k], &canvas);
            if inside < 0.995 {
                return if inside > 0.0 { CUT } else { 0.0 };
            }
            let others = (k + 1..shown.len()).filter(|&k_| shared(&areas[k], &areas[k_]) > 0.0);
            let others = Vec::from_iter(others.map(|k| &shown[k]));
            let grass = grass.as_ref().filter(|_| self.covers(one));
            let in_grass = |at: Point| grass.is_some_and(|grass| at.y > grass.top(at.x, at.x));
            let others = |at: Point| {
                let others = others.iter();
                let others = others.map(|other| shapes[other.bird].distance(other, at));
                others.fold(f32::MAX, f32::min)
            };
            let is_behind = |at: Point| {
                let at = one.to_canvas(at);
                in_grass(at) || others(at) < 0.0
            };
            let points = &shapes[one.bird].points;
            let hidden = points.iter().filter(|at| is_behind(**at)).count();
            let hidden = hidden as f32 / points.len().max(1) as f32;
            let touches = (points.iter()).any(|at| others(one.to_canvas(*at)) < NEAR);
            let head = skins[one.bird].rig.head;
            let has_head = head.is_none_or(|head| !is_behind(head.middle));
            let pose = &one.pose;
            let wings = pose.wings.map(f32::abs);
            let beats = (pose.beat * wings[0].max(wings[1])).min(1.0);
            let narrow = (1.0 - one.right.length() / one.size).max(0.0);
            let above = one.ground.map_or(0.0, |(_, above)| above);
            let worth = 1.0
                - HIDDEN * hidden
                - if has_head { 0.0 } else { NO_HEAD }
                - if touches { TOUCHES } else { 0.0 }
                - WINGS * beats
                - BLINKS * pose.blink
                - if above > 0.02 { HOPS } else { 0.0 }
                - TURNS * narrow;
            // One that comes closer from far away is a speck at first.
            let actor = &self.actors[one.actor];
            let near = match actor.role {
                Role::Fly => (one.size / self.usual(actor)).min(1.0),
                _ => 1.0,
            };
            near * worth.max(CUT)
        });
        worth.sum()
    }

    /// How large the picture of a moment can be, at most `size`, without enlarging the birds much.
    pub fn fitted(&self, time: f32, birds: &[Bird], skins: &[Skin], size: [u32; 2]) -> [u32; 2] {
        let times = self.times(size).x;
        let scales = self.at(time, skins).into_iter();
        let scales = scales.map(|shown| birds[shown.bird].unit / (shown.size * times));
        let scale = enlarged(scales.fold(1.0, f32::min), size);
        size.map(|side| ((side as f32 * scale).round() as u32).max(1))
    }
}
