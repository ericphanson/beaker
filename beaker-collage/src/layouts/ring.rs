//! Birds around an oval, at which they look or from which they look away.
//!
//! The birds are placed one after the other: each stands on the oval as near to the one before as the
//! spacing allows. Whether the last one still fits before the first tells how large the birds can be.

use anyhow::Result;

use super::Task;
use crate::aim::{Aimed, Aiming, Look};
use crate::geometry::{Dice, Point, Rect};
use crate::place::{Place, Posed};
use crate::seats::seat;

/// The free space in the middle, from its center to its edge, and the space at the edges of the
/// canvas, as fractions of the shorter side of the canvas.
const HOLE: f32 = 0.14;
const MARGIN: f32 = 0.03;
/// How much larger than the canvas a ring may be when the search for the size stops. It is scaled to fit
/// at the end.
const SPILL: f32 = 0.05;
/// How often birds are given new places, once after each search for the size or the gaps.
const SEATINGS: usize = 3;
/// What a bird costs at a position is changed at random between these factors, so that each seed gives
/// another ring.
const CHANCE: [f32; 2] = [0.7, 1.3];
const LAST_SEATINGS: usize = 3;
/// Rounds in which gaps and the size of the oval are matched to each other, and how much smaller birds
/// get in each until they have room.
const ADJUSTMENTS: usize = 25;
const SHRINKAGE: f32 = 0.96;
/// Birds may come closer than the spacing by this fraction of their size when the oval changes.
const CLOSER: f32 = 0.02;

/// The oval, and which bird stands where on it.
#[derive(Clone)]
struct Ring<'a> {
    task: &'a Task<'a>,
    aiming: Aiming,
    birds: Vec<Posed<'a>>,
    /// The bird at each position, clockwise, starting near the top.
    order: Vec<usize>,
    /// The angle of each position on the oval, in degrees.
    angles: Vec<f32>,
    center: Point,
    radii: Point,
    /// The size of a bird with weight 1.
    size: f32,
}

/// Places the birds, and returns them with the center of the ring.
pub(crate) fn arrange(task: &Task) -> Result<(Vec<Place>, Point)> {
    let count = task.birds.len();
    let middle = task.canvas / 2.0;
    if count < 2 {
        let room = task.canvas * (1.0 - 2.0 * MARGIN);
        let alone = |(k, bird): (usize, &&crate::Bird)| {
            let size = Rect::around(bird.outline.extremes.iter().copied()).size();
            let size = (room.x / size.x).min(room.y / size.y);
            let place = Place::new(k, middle, size);
            let bounds = place.bounds(bird);
            Place {
                at: middle + (middle - bounds.center()),
                ..place
            }
        };
        let places = task.birds.iter().enumerate().map(alone);
        return Ok((places.collect(), middle));
    }

    let short = task.canvas.x.min(task.canvas.y);
    let inset = (-task.style.spacing / 2.0).max(0.0);
    let posed = |k: usize| Posed::new(task.birds[k], Place::new(k, middle, 1.0), inset);
    let step = 360.0 / count as f32;
    let mut dice = Dice::new(task.style.seed);
    let first = step / 2.0 - 90.0;
    let mut ring = Ring {
        task,
        aiming: task.style.aiming(),
        birds: (0..count).map(posed).collect(),
        order: (0..count).collect(),
        angles: (0..count).map(|k| first + step * k as f32).collect(),
        center: middle,
        radii: task.canvas * 0.28,
        size: short / 4.0,
    };
    ring.stand_all();

    let mut best: Option<Ring> = None;
    for seating in 0..SEATINGS {
        ring.take_seats(&mut dice);
        let (mut low, mut high) = (0.02 * short, 0.8 * short);
        for halving in 0..10 {
            let done = (seating as f32 + halving as f32 / 10.0) / SEATINGS as f32;
            (task.progress)(0.7 * done)?;
            ring.size = (low + high) / 2.0;
            if ring.fits() {
                low = ring.size;
                if best.as_ref().is_none_or(|best| ring.size > best.size) {
                    best = Some(ring.clone());
                }
            } else {
                high = ring.size;
            }
        }
        // Even the smallest birds may not fit on a very narrow canvas. Then they overlap.
        if let Some(best) = &best {
            ring = best.clone();
        }
    }
    // Once the gaps are equal, some birds are elsewhere than when they got their places. So they get new
    // ones, and the gaps are made equal again.
    let mut best: Option<(f32, Ring)> = None;
    for seating in 0..=LAST_SEATINGS {
        (task.progress)(0.7 + 0.3 * seating as f32 / LAST_SEATINGS as f32)?;
        if seating > 0 {
            ring.take_seats(&mut dice);
        }
        ring.equal_gaps();
        let misfit = ring.misfit();
        if best.as_ref().is_none_or(|(least, _)| misfit < *least) {
            best = Some((misfit, ring.clone()));
        }
        if misfit < 1.0 {
            break;
        }
    }
    let (_, ring) = best.expect("there was a last seating");
    Ok(ring.fitted())
}

impl Ring<'_> {
    /// Where a bird at this angle of the oval looks.
    fn look(&self, angle: f32) -> Look {
        let Point { x: cos, y: sin } = Point::toward(angle);
        let along = Point::new(-self.radii.x * sin, self.radii.y * cos);
        self.task.look(self.center, along.angle())
    }

    /// Puts a bird outside the oval, touching it, and lets it look where it should.
    fn stand(&mut self, bird: usize, angle: f32) {
        let Point { x: cos, y: sin } = Point::toward(angle);
        let edge = Point::new(self.radii.x * cos, self.radii.y * sin);
        let out = edge.unit();
        let look = self.look(angle);
        let size = self.size * self.task.weights[bird];
        // Each side is tried with the head where it would be on that side. Judging one side from the
        // head of the other never settles near the top and the bottom.
        let mut best: Option<(f32, Place)> = None;
        for is_mirrored in [false, true] {
            let mut place = Place {
                is_mirrored,
                ..Place::new(bird, self.center + edge + out * (size / 2.0), size)
            };
            let mut cost = 0.0;
            for _ in 0..5 {
                let posed = &mut self.birds[bird];
                match self.aiming.on_side(posed.bird, place, look) {
                    Some(aimed) => {
                        let Aimed {
                            place: turned,
                            miss,
                        } = aimed;
                        cost = miss * miss + 0.05 * turned.turn * turned.turn;
                        place.turn = turned.turn;
                    }
                    // Its gaze is unknown, so it stays as it was photographed.
                    None if !is_mirrored => {}
                    None => {
                        cost = f32::INFINITY;
                        break;
                    }
                }
                posed.put(place);
                let at = self.center + out * outside(posed, out, self.radii);
                let moved = (at - place.at).length();
                place.at = at;
                if moved < 0.004 * size {
                    break;
                }
            }
            if best.is_none_or(|(least, _)| cost < least) {
                best = Some((cost, place));
            }
        }
        if let Some((_, place)) = best {
            self.birds[bird].put(place);
        }
    }

    fn stand_all(&mut self) {
        for k in 0..self.order.len() {
            self.stand(self.order[k], self.angles[k]);
        }
    }

    /// Gives each position to the bird that looks from there where it should with the least turning.
    fn take_seats(&mut self, dice: &mut Dice) {
        let count = self.order.len();
        let cost = Vec::from_iter((0..count).map(|k| {
            let direction = self.wanted(k);
            let mut cost = |bird: &&crate::Bird| {
                let misfit = direction.map_or(0.0, |d| self.aiming.misfit(bird, d));
                misfit * dice.between(CHANCE[0], CHANCE[1])
            };
            self.task.birds.iter().map(&mut cost).collect()
        }));
        let neighbors = |k: usize| vec![(k + count - 1) % count, (k + 1) % count];
        let neighbors = Vec::from_iter((0..count).map(neighbors));
        self.order = seat(&cost, &self.task.birds, &neighbors, dice);
        self.stand_all();
    }

    /// The direction in which the bird at this position should look.
    fn wanted(&self, position: usize) -> Option<f32> {
        let posed = &self.birds[self.order[position]];
        let head = posed
            .bird
            .head
            .map_or(Point::default(), |(center, _)| center);
        let look = self.look(self.angles[position]);
        look.from(posed.place.frame().to_canvas(head))
    }

    /// How badly the birds suit their positions, on average, in square degrees.
    fn misfit(&self) -> f32 {
        let misfit = |(k, &bird): (usize, &usize)| {
            let direction = self.wanted(k)?;
            Some(self.aiming.misfit(self.task.birds[bird], direction))
        };
        let sum: f32 = self.order.iter().enumerate().filter_map(misfit).sum();
        sum / self.order.len() as f32
    }

    /// Whether the bird at a position has this gap to the one before it, and at least the spacing to all
    /// others so far. After the last position comes the first one again.
    fn has_room(&self, position: usize, gap: f32) -> bool {
        let count = self.order.len();
        let bird = &self.birds[self.order[position % count]];
        (position / count..position).rev().all(|k| {
            let gap = if k + 1 == position {
                gap
            } else {
                self.spacing()
            };
            let other = &self.birds[self.order[k]];
            other.gap(bird, gap).distance >= gap
        })
    }

    /// The least gap in pixels.
    fn spacing(&self) -> f32 {
        (self.task.style.spacing * self.size).max(0.0)
    }

    /// Places each bird at the smallest angle that leaves this gap to those before it, and finally the
    /// first one again behind the last. Returns by how many degrees that is beyond a full turn. If the
    /// ring closes, the birds are spread over what is left.
    fn walk(&mut self, gap: f32) -> f32 {
        let count = self.order.len();
        let step = (20.0 / count as f32 + 0.6).min(3.4);
        let start = self.angles[0];
        self.stand(self.order[0], start);
        let mut angle = start;
        for position in 1..=count {
            let bird = self.order[position % count];
            let (mut low, mut high) = (angle, angle);
            loop {
                high += step;
                self.stand(bird, high);
                if self.has_room(position, gap) {
                    break;
                }
                low = high;
                if high > start + 720.0 {
                    return 360.0;
                }
            }
            for _ in 0..6 {
                let middle = (low + high) / 2.0;
                self.stand(bird, middle);
                if self.has_room(position, gap) {
                    high = middle;
                } else {
                    low = middle;
                }
            }
            angle = high;
            if position < count {
                self.stand(bird, angle);
                self.angles[position] = angle;
            }
        }
        let beyond = angle - start - 360.0;
        for angle in &mut self.angles {
            *angle = start + (*angle - start) * 360.0 / (360.0 + beyond);
        }
        self.stand_all();
        beyond
    }

    /// By how much the ring is larger than the canvas on each side.
    fn overflow(&mut self) -> Point {
        let corners = self
            .birds
            .iter()
            .flat_map(|posed| posed.place.bounds(posed.bird).corners());
        let bounds = Rect::around(corners);
        let canvas = self.task.canvas;
        let margin = MARGIN * canvas.x.min(canvas.y);
        self.center += (canvas / 2.0 - bounds.center()) * 0.8;
        (bounds.size() - canvas) / 2.0 + Point::new(margin, margin)
    }

    /// Makes the oval larger or smaller so that the birds fill the canvas. Returns how far it was off.
    fn adapt(&mut self) -> f32 {
        let over = self.overflow();
        let hole = HOLE * self.task.canvas.x.min(self.task.canvas.y);
        let old = self.radii;
        self.radii = old - over * 0.8;
        self.radii = Point::new(self.radii.x.max(hole), self.radii.y.max(hole));
        let moved = self.radii - old;
        moved.x.abs().max(moved.y.abs())
    }

    /// Whether there is room for all birds at the present size. If so, they stand there.
    fn fits(&mut self) -> bool {
        let canvas = self.task.canvas;
        let short = canvas.x.min(canvas.y);
        let half = canvas / 2.0 - Point::new(1.0, 1.0) * (MARGIN * short + 0.55 * self.size);
        self.radii = Point::new(half.x.max(HOLE * short), half.y.max(HOLE * short));
        self.center = canvas / 2.0;
        let mut beyond = 0.0;
        for _ in 0..8 {
            beyond = self.walk(self.spacing());
            if self.adapt() < 0.003 * short {
                break;
            }
        }
        self.stand_all();
        let over = self.overflow();
        beyond <= 0.0 && over.x.max(over.y) < SPILL * short
    }

    /// Spreads what is left between the last and the first bird over all gaps. The birds get smaller if
    /// they do not have room for the least gap in their present order.
    fn equal_gaps(&mut self) {
        let short = self.task.canvas.x.min(self.task.canvas.y);
        for _ in 0..ADJUSTMENTS {
            let least = self.spacing();
            if self.walk(least) > 0.0 {
                self.size *= SHRINKAGE;
                self.adapt();
                continue;
            }
            let (mut low, mut high) = (least, least + 3.0 * self.size);
            for _ in 0..10 {
                let gap = (low + high) / 2.0;
                if self.walk(gap) <= 0.0 {
                    low = gap;
                } else {
                    high = gap;
                }
            }
            self.walk(low);
            let moved = self.adapt();
            self.stand_all();
            if self.least_gap() < least - CLOSER * self.size {
                self.size *= SHRINKAGE;
            } else if moved < 0.003 * short {
                break;
            }
        }
        self.stand_all();
    }

    fn least_gap(&self) -> f32 {
        let enough = self.spacing();
        let gaps = self.birds.iter().enumerate().flat_map(|(k, one)| {
            let others = self.birds[..k].iter();
            others.map(move |other| one.gap(other, enough).distance)
        });
        gaps.fold(f32::INFINITY, f32::min)
    }

    /// The places, scaled so that they fill the canvas exactly, and the center.
    fn fitted(self) -> (Vec<Place>, Point) {
        let corners = self
            .birds
            .iter()
            .flat_map(|posed| posed.place.bounds(posed.bird).corners());
        let bounds = Rect::around(corners);
        let canvas = self.task.canvas;
        let room = canvas - Point::new(1.0, 1.0) * (2.0 * MARGIN * canvas.x.min(canvas.y));
        let zoom = (room.x / bounds.size().x).min(room.y / bounds.size().y);
        let moved = |p: Point| (p - bounds.center()) * zoom + canvas / 2.0;
        let fit = |posed: &Posed| Place {
            at: moved(posed.place.at),
            size: posed.place.size * zoom,
            ..posed.place
        };
        (self.birds.iter().map(fit).collect(), moved(self.center))
    }
}

/// How far from the center, in the direction `out`, a bird has to be so that its whole rim is outside the
/// oval.
fn outside(posed: &Posed, out: Point, radii: Point) -> f32 {
    let scaled = |p: Point| Point::new(p.x / radii.x, p.y / radii.y);
    let step = scaled(out);
    let square = step.dot(step);
    let farthest = |far: f32, p: &Point| {
        // Where the point leaves the oval, which is a circle of radius 1 after scaling.
        let from = scaled(*p - posed.place.at);
        let along = from.dot(step);
        let root = along * along - square * (from.dot(from) - 1.0);
        if root < 0.0 {
            far
        } else {
            far.max((root.sqrt() - along) / square)
        }
    };
    posed.outline.iter().fold(0.0, farthest)
}
