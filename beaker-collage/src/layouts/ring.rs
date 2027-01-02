//! Birds around an oval, at which they look or from which they look away.
//!
//! The birds are placed one after the other: each stands on the oval as near to the one before as the
//! spacing allows. Whether the last one still fits before the first tells how large the birds can be.
//! If they can be larger that way, there are several ovals, one inside the other.

use anyhow::Result;

use super::{Arranged, Task};
use crate::aim::{Aimed, Aiming, Look};
use crate::bird::Bird;
use crate::geometry::{Dice, Point, Rect};
use crate::place::{Place, Posed};
use crate::seats::{assign, seat};
use crate::{Dial, Gaze};

/// The free space in the middle, from its center to its edge, and the space at the edges of the
/// canvas, as fractions of the shorter side of the canvas.
const HOLE: f32 = 0.16;
/// The hole may get this much smaller when the gaps between the birds of each oval are made equal.
const LAST_HOLE: f32 = 0.7;
const MARGIN: f32 = 0.03;
/// The most ovals, and how much larger the birds must be to make one more worthwhile.
const MOST_OVALS: usize = 5;
const WORTH: f32 = 1.06;
/// How much of its width and height a bird needs next to others, for estimating how many have room.
const INTERLOCKED: f32 = 0.85;
/// How much larger than the canvas a ring may be when the search for the size stops. It is scaled to fit
/// at the end.
const SPILL: f32 = 0.05;
/// How often birds are given new places, once after each search for the size or the gaps.
const SEATINGS: usize = 3;
const LAST_SEATINGS: usize = 3;
/// What it costs, in square degrees per bird, if the birds get that much smaller when they change places,
/// as a fraction of their size.
const SHRUNKEN: f32 = 200.0;
/// What a bird costs at a position is changed at random between these factors, so that each seed gives
/// another ring.
const CHANCE: [f32; 2] = [0.7, 1.3];
/// Few photographed birds look up, so those at the bottom would have to be turned most to look at the
/// center. Everybody can also look at a point that is lower by these fractions of the oval's height (or
/// higher, if they look away from it), and each step costs so many square degrees per bird.
const LOWER: [f32; 4] = [0.0, 0.15, 0.3, 0.45];
const STEP: f32 = 12.0;
/// Rounds in which gaps and the size of the oval are matched to each other, and how much smaller birds
/// get in each until they have room.
const ADJUSTMENTS: usize = 25;
const SHRINKAGE: f32 = 0.96;
/// Birds may come closer than the spacing by this fraction of their size when the oval changes.
const CLOSER: f32 = 0.02;

/// One of the ovals, and which positions are on it.
#[derive(Debug, Clone, Copy)]
struct Oval {
    radii: Point,
    first: usize,
    end: usize,
}

/// The ovals, and which bird stands where on them.
#[derive(Clone)]
struct Ring<'a> {
    task: &'a Task<'a>,
    aiming: Aiming,
    birds: Vec<Posed<'a>>,
    /// From the outside inward.
    ovals: Vec<Oval>,
    /// The bird at each position, clockwise, starting near the top of each oval.
    order: Vec<usize>,
    /// The angle of each position on its oval, in degrees.
    angles: Vec<f32>,
    center: Point,
    /// How far below the center the birds look, as a fraction of the height of the first oval.
    lower: f32,
    /// The size of a bird with weight 1.
    size: f32,
    /// The least radius of an oval.
    hole: f32,
}

/// Places the birds, and returns them with the center of the ring.
pub(crate) fn arrange(task: &Task) -> Result<Arranged> {
    let count = task.birds.len();
    let middle = task.canvas / 2.0;
    if count < 2 {
        let alone = task
            .birds
            .iter()
            .enumerate()
            .map(|(k, bird)| alone(task, k, bird));
        return Ok(Arranged {
            places: alone.collect(),
            center: middle,
            ..Arranged::default()
        });
    }
    let short = task.canvas.x.min(task.canvas.y);
    let inset = (-task.style.spacing / 2.0).max(0.0);
    let posed = |k: usize| Posed::new(task.birds[k], Place::new(k, middle, 1.0), inset);
    let mut dice = Dice::new(task.style.seed);
    let mut ring = Ring {
        task,
        aiming: task.style.aiming(),
        birds: (0..count).map(posed).collect(),
        ovals: Vec::new(),
        order: (0..count).collect(),
        angles: Vec::new(),
        center: middle,
        lower: 0.0,
        size: short / 4.0,
        hole: hole(task) * short,
    };
    ring.divide(&counts(task));

    // Even the smallest birds may not fit on a very narrow canvas. Then they overlap.
    let mut best = ring.clone();
    best.size = 0.0;
    let mut counts = Vec::from_iter(ring.ovals.iter().map(|oval| oval.end - oval.first));
    for seating in 0..SEATINGS {
        ring.take_seats(&mut dice);
        let (mut low, mut high) = (0.02 * short, 0.8 * short);
        for halving in 0..10 {
            let done = (seating as f32 + halving as f32 / 10.0) / SEATINGS as f32;
            (task.progress)(0.7 * done)?;
            ring.size = (low + high) / 2.0;
            if ring.fits() {
                low = ring.size;
                if ring.size > best.size {
                    best = ring.clone();
                }
            } else {
                high = ring.size;
            }
        }
        if best.size > 0.0 {
            ring = best.clone();
        }
        // The numbers of birds on the ovals were estimated. As long as that lets the birds be larger, one
        // bird moves from the fullest oval to the one with the largest gaps.
        while seating == 0 && counts.len() > 1 {
            let gaps = Vec::from_iter((0..counts.len()).map(|oval| ring.spread(oval)));
            let compare = |a: &usize, b: &usize| gaps[*a].total_cmp(&gaps[*b]);
            let fullest = (0..counts.len()).min_by(compare).unwrap_or(0);
            let emptiest = (0..counts.len()).max_by(compare).unwrap_or(0);
            if gaps[emptiest] - gaps[fullest] < 0.05 * ring.size || counts[fullest] < 2 {
                break;
            }
            counts[fullest] -= 1;
            counts[emptiest] += 1;
            let before = ring.size;
            ring.divide(&counts);
            ring.take_seats(&mut dice);
            let (mut low, mut high) = (before, 1.25 * before);
            for _ in 0..5 {
                (task.progress)(0.7 / SEATINGS as f32)?;
                ring.size = (low + high) / 2.0;
                if ring.fits() {
                    low = ring.size;
                    best = ring.clone();
                } else {
                    high = ring.size;
                }
            }
            ring = best.clone();
            if low == before {
                break;
            }
        }
    }

    // Once the gaps are equal, some birds are elsewhere than when they got their places. So they get new
    // ones, and the gaps are made equal again.
    ring.hole *= LAST_HOLE;
    let largest = ring.size;
    let mut best: Option<(f32, Ring)> = None;
    for seating in 0..=LAST_SEATINGS {
        (task.progress)(0.7 + 0.3 * seating as f32 / LAST_SEATINGS as f32)?;
        if seating > 0 {
            ring.take_seats(&mut dice);
        }
        ring.size = largest;
        ring.equal_gaps();
        let cost = ring.misfit() + SHRUNKEN * (1.0 - ring.size / largest);
        if best.as_ref().is_none_or(|(least, _)| cost < *least) {
            best = Some((cost, ring.clone()));
        }
        if cost < 1.0 {
            break;
        }
    }
    let (_, ring) = best.expect("there was a last seating");
    Ok(ring.fitted())
}

/// A single bird, as large as the canvas allows.
fn alone(task: &Task, k: usize, bird: &Bird) -> Place {
    let middle = task.canvas / 2.0;
    let room = task.canvas * (1.0 - 2.0 * MARGIN);
    let size = Rect::around(bird.outline.extremes.iter().copied()).size();
    let place = Place::new(k, middle, (room.x / size.x).min(room.y / size.y));
    let at = middle + (middle - place.bounds(bird).center());
    Place { at, ..place }
}

/// The free space that a person has chosen, or the usual one, as in [`HOLE`].
fn hole(task: &Task) -> f32 {
    let across = task.style.dials.get(Dial::Hole);
    across.map_or(HOLE, |across| across / 2.0)
}

/// How many birds stand on each oval, from the outside inward.
fn counts(task: &Task) -> Vec<usize> {
    let short = task.canvas.x.min(task.canvas.y);
    let count = task.birds.len();
    let hole = hole(task) * short;
    let need = |(bird, weight): (&&Bird, &f32)| {
        let size = Rect::around(bird.outline.extremes.iter().copied()).size();
        (size.x + size.y) / 2.0 * weight * INTERLOCKED
    };
    let needs = task.birds.iter().zip(&task.weights).map(need);
    let need = needs.sum::<f32>() / count as f32 + task.style.spacing.max(-0.5);
    // About the lengths of the lines through the middles of the birds. 0 if there is no room for them.
    let lengths = |ovals: usize, size: f32| {
        let half = task.canvas / 2.0 - Point::new(1.0, 1.0) * (MARGIN * short);
        let length = move |k: usize| {
            let inward = (k as f32 + 0.5) * need * size;
            let radii = half - Point::new(inward, inward);
            let has_hole = radii.x.min(radii.y) > hole + 0.5 * need * size;
            if has_hole {
                std::f32::consts::PI * (radii.x + radii.y)
            } else {
                0.0
            }
        };
        Vec::from_iter((0..ovals).map(length))
    };
    let largest = |ovals: usize| {
        let (mut low, mut high) = (0.0, short);
        for _ in 0..12 {
            let size = (low + high) / 2.0;
            let lengths = lengths(ovals, size);
            let has_room = lengths.iter().sum::<f32>() >= count as f32 * need * size;
            if has_room && lengths.iter().all(|length| *length > 0.0) {
                low = size;
            } else {
                high = size;
            }
        }
        low
    };
    let mut best = (largest(1), 1);
    for ovals in 2..=MOST_OVALS.min(count / 4) {
        let size = largest(ovals);
        if size > best.0 * WORTH {
            best = (size, ovals);
        }
    }
    let (size, ovals) = best;
    let lengths = lengths(ovals, size);
    let all = lengths.iter().sum::<f32>().max(1.0);
    let share = |length: &f32| (count as f32 * length / all).round() as usize;
    let mut counts = Vec::from_iter(lengths[1..].iter().map(share));
    counts.insert(0, count - counts.iter().sum::<usize>());
    counts
}

impl Ring<'_> {
    /// Puts so many birds on each oval, from the outside inward.
    fn divide(&mut self, counts: &[usize]) {
        (self.ovals, self.angles) = (Vec::new(), Vec::new());
        for count in counts {
            let step = 360.0 / *count as f32;
            let first = self.angles.len();
            self.angles
                .extend((0..*count).map(|k| step * (k as f32 + 0.5) - 90.0));
            self.ovals.push(Oval {
                radii: self.task.canvas * (0.28 / (1.0 + self.ovals.len() as f32)),
                first,
                end: first + count,
            });
        }
        self.stand_all();
    }

    /// Where a bird at this angle of an oval looks.
    fn look(&self, radii: Point, angle: f32) -> Look {
        self.task.look(self.focus(), self.along(radii, angle))
    }

    /// The direction of an oval at this angle.
    fn along(&self, radii: Point, angle: f32) -> f32 {
        let Point { x: cos, y: sin } = Point::toward(angle);
        Point::new(-radii.x * sin, radii.y * cos).angle()
    }

    /// The point at which the birds look.
    fn focus(&self) -> Point {
        self.center + Point::new(0.0, self.lower * self.ovals[0].radii.y)
    }

    fn oval_of(&self, position: usize) -> Oval {
        let is_on = |oval: &&Oval| (oval.first..oval.end).contains(&position);
        *self.ovals.iter().find(is_on).unwrap_or(&self.ovals[0])
    }

    /// Puts a bird outside an oval, touching it, and lets it look where it should.
    fn stand(&mut self, bird: usize, radii: Point, angle: f32) {
        let Point { x: cos, y: sin } = Point::toward(angle);
        let edge = Point::new(radii.x * cos, radii.y * sin);
        let out = edge.unit();
        let look = self.look(radii, angle);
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
                let at = self.center + out * outside(posed, out, radii);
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

    fn stand_on(&mut self, oval: usize) {
        let Oval { radii, first, end } = self.ovals[oval];
        for k in first..end {
            self.stand(self.order[k], radii, self.angles[k]);
        }
    }

    fn stand_all(&mut self) {
        (0..self.ovals.len()).for_each(|oval| self.stand_on(oval));
    }

    /// Gives each position to the bird that looks from there where it should with the least turning, and
    /// chooses the height of the point at which all look.
    fn take_seats(&mut self, dice: &mut Dice) {
        let count = self.order.len();
        let steps = match self.task.style.gaze {
            Gaze::In | Gaze::Out => &LOWER[..],
            _ => &LOWER[..1],
        };
        let mut best: Option<(f32, f32, Vec<Vec<f32>>)> = None;
        for (k, step) in steps.iter().enumerate() {
            let is_out = self.task.style.gaze == Gaze::Out;
            self.lower = if is_out { -step } else { *step };
            let costs = Vec::from_iter((0..count).map(|k| {
                let direction = self.wanted(k);
                let Oval { radii, .. } = self.oval_of(k);
                let edge = Point::toward(self.angles[k]);
                let at = self.center + Point::new(radii.x * edge.x, radii.y * edge.y);
                let misfit = |(k, bird): (usize, &&Bird)| {
                    let misfit = |direction| self.aiming.misfit(bird, direction);
                    direction.map_or(0.0, misfit) + self.task.away(k, at)
                };
                Vec::from_iter(self.task.birds.iter().enumerate().map(misfit))
            }));
            let seats = assign(&costs);
            let sum = seats.iter().zip(&costs).map(|(seat, costs)| costs[*seat]);
            let cost = sum.sum::<f32>() / count as f32 + STEP * k as f32;
            if best.as_ref().is_none_or(|(least, ..)| cost < *least) {
                best = Some((cost, self.lower, costs));
            }
        }
        let Some((_, lower, mut costs)) = best else {
            return;
        };
        self.lower = lower;
        for cost in costs.iter_mut().flatten() {
            *cost *= dice.between(CHANCE[0], CHANCE[1]);
        }
        let neighbors = |k: usize| {
            let Oval { first, end, .. } = self.oval_of(k);
            let count = end - first;
            let next = |step: usize| first + (k - first + step) % count;
            vec![next(count - 1), next(1)]
        };
        let neighbors = Vec::from_iter((0..count).map(neighbors));
        self.order = seat(&costs, &self.task.birds, &neighbors, dice);
        self.stand_all();
    }

    /// The direction in which the bird at this position should look.
    fn wanted(&self, position: usize) -> Option<f32> {
        let posed = &self.birds[self.order[position]];
        let head = posed.bird.head;
        let head = head.map_or(Point::default(), |(center, _)| center);
        let look = self.look(self.oval_of(position).radii, self.angles[position]);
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

    /// Whether the bird at a position of an oval has this gap to the one before it, and at least the
    /// spacing to all others so far. After the last position comes the first one again.
    fn has_room(&self, order: &[usize], position: usize, gap: f32) -> bool {
        let count = order.len();
        let bird = &self.birds[order[position % count]];
        (position / count..position).rev().all(|k| {
            let gap = if k + 1 == position {
                gap
            } else {
                self.spacing()
            };
            self.birds[order[k]].gap(bird, gap).distance >= gap
        })
    }

    /// The least gap in pixels.
    fn spacing(&self) -> f32 {
        (self.task.style.spacing * self.size).max(0.0)
    }

    /// Places each bird of an oval at the smallest angle that leaves this gap to those before it, and
    /// finally the first one again behind the last. Returns by how many degrees that is beyond a full
    /// turn. If the ring closes, the birds are spread over what is left.
    fn walk(&mut self, oval: usize, gap: f32) -> f32 {
        let Oval { radii, first, end } = self.ovals[oval];
        let order = self.order[first..end].to_vec();
        let count = order.len();
        let step = (20.0 / count as f32 + 0.6).min(3.4);
        let start = self.angles[first];
        self.stand(order[0], radii, start);
        if count == 1 {
            return 0.0;
        }
        let mut angle = start;
        for position in 1..=count {
            let bird = order[position % count];
            let (mut low, mut high) = (angle, angle);
            loop {
                high += step;
                self.stand(bird, radii, high);
                if self.has_room(&order, position, gap) {
                    break;
                }
                low = high;
                if high > start + 720.0 {
                    return 360.0;
                }
            }
            for _ in 0..6 {
                let middle = (low + high) / 2.0;
                self.stand(bird, radii, middle);
                if self.has_room(&order, position, gap) {
                    high = middle;
                } else {
                    low = middle;
                }
            }
            angle = high;
            if position < count {
                self.stand(bird, radii, angle);
                self.angles[first + position] = angle;
            }
        }
        let beyond = angle - start - 360.0;
        for angle in &mut self.angles[first..end] {
            *angle = start + (*angle - start) * 360.0 / (360.0 + beyond);
        }
        self.stand_on(oval);
        beyond
    }

    /// By how much the first oval with its birds is larger than the canvas on each side.
    fn overflow(&mut self) -> Point {
        let outer = self.order[..self.ovals[0].end].iter();
        let corners = outer.flat_map(|&bird| {
            let posed = &self.birds[bird];
            posed.place.bounds(posed.bird).corners()
        });
        let bounds = Rect::around(corners);
        let canvas = self.task.canvas;
        let margin = MARGIN * canvas.x.min(canvas.y);
        self.center += (canvas / 2.0 - bounds.center()) * 0.8;
        (bounds.size() - canvas) / 2.0 + Point::new(margin, margin)
    }

    /// Makes the first oval larger or smaller so that its birds fill the canvas. Returns how far it was off.
    fn adapt(&mut self) -> f32 {
        let over = self.overflow();
        let old = self.ovals[0].radii;
        let new = self.around_hole(old - over * 0.8);
        self.ovals[0].radii = new;
        (new.x - old.x).abs().max((new.y - old.y).abs())
    }

    /// Makes the radii larger if there would be no hole.
    fn around_hole(&self, radii: Point) -> Point {
        Point::new(radii.x.max(self.hole), radii.y.max(self.hole))
    }

    /// Makes an inner oval as large as the birds on the one around it allow. Returns whether its birds
    /// have room there.
    fn nest(&mut self, oval: usize) -> bool {
        let outer = self.ovals[oval - 1].radii;
        let (mut near, mut far) = (0.2 * self.size, 3.0 * self.size);
        for _ in 0..8 {
            let step = (near + far) / 2.0;
            let radii = outer - Point::new(step, step);
            if self.around_hole(radii) != radii {
                far = step;
                continue;
            }
            self.ovals[oval].radii = radii;
            self.walk(oval, self.spacing());
            if self.is_apart(oval) {
                far = step;
            } else {
                near = step;
            }
        }
        self.ovals[oval].radii = self.around_hole(outer - Point::new(far, far));
        self.walk(oval, self.spacing()) <= 0.0 && self.is_apart(oval)
    }

    /// Makes an inner oval smaller until its birds have the spacing to those around them, without moving
    /// them along it. Returns whether that is possible.
    fn part(&mut self, oval: usize) -> bool {
        while !self.is_apart(oval) {
            let step = 0.05 * self.size;
            let radii = self.ovals[oval].radii - Point::new(step, step);
            if self.around_hole(radii) != radii {
                return false;
            }
            self.ovals[oval].radii = radii;
            self.stand_on(oval);
        }
        true
    }

    /// Whether all birds on an oval have the spacing to those on the one around it.
    fn is_apart(&self, oval: usize) -> bool {
        let on = |oval: Oval| self.order[oval.first..oval.end].iter();
        let spacing = self.spacing() - 0.5 * CLOSER * self.size;
        on(self.ovals[oval]).all(|&one| {
            let mut others = on(self.ovals[oval - 1]);
            others.all(|&two| self.birds[one].gap(&self.birds[two], spacing).distance >= spacing)
        })
    }

    /// Whether there is room for all birds at the present size. If so, they stand there.
    fn fits(&mut self) -> bool {
        let canvas = self.task.canvas;
        let short = canvas.x.min(canvas.y);
        let edge = MARGIN * short + 0.55 * self.size;
        self.ovals[0].radii = self.around_hole(canvas / 2.0 - Point::new(edge, edge));
        self.center = canvas / 2.0;
        let mut beyond = 0.0;
        for _ in 0..8 {
            beyond = self.walk(0, self.spacing());
            if self.adapt() < 0.003 * short {
                break;
            }
        }
        self.stand_on(0);
        let over = self.overflow();
        beyond <= 0.0
            && over.x.max(over.y) < SPILL * short
            && (1..self.ovals.len()).all(|oval| self.nest(oval))
    }

    /// Spreads what is left between the last and the first bird over all gaps. The birds get smaller if
    /// they do not have room for the least gap in their present order.
    fn equal_gaps(&mut self) {
        let short = self.task.canvas.x.min(self.task.canvas.y);
        for _ in 0..ADJUSTMENTS {
            let least = self.spacing();
            if self.walk(0, least) > 0.0 {
                self.size *= SHRINKAGE;
                self.adapt();
                continue;
            }
            self.spread(0);
            let moved = self.adapt();
            self.stand_on(0);
            let has_room = (1..self.ovals.len()).all(|oval| {
                let has_room = self.nest(oval);
                self.spread(oval);
                has_room && self.part(oval)
            });
            if !has_room || self.least_gap() < least - CLOSER * self.size {
                self.size *= SHRINKAGE;
            } else if moved < 0.003 * short {
                break;
            }
        }
        self.stand_all();
    }

    /// Makes the gaps on an oval as large as they can be, and returns their size.
    fn spread(&mut self, oval: usize) -> f32 {
        let least = self.spacing();
        let (mut low, mut high) = (least, least + 3.0 * self.size);
        for _ in 0..10 {
            let gap = (low + high) / 2.0;
            if self.walk(oval, gap) <= 0.0 {
                low = gap;
            } else {
                high = gap;
            }
        }
        self.walk(oval, low);
        low
    }

    fn least_gap(&self) -> f32 {
        let enough = self.spacing();
        let gaps = self.birds.iter().enumerate().flat_map(|(k, one)| {
            let others = self.birds[..k].iter();
            others.map(move |other| one.gap(other, enough).distance)
        });
        gaps.fold(f32::INFINITY, f32::min)
    }

    /// The places, scaled so that they fill the canvas exactly.
    fn fitted(self) -> Arranged {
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
        let center = moved(self.focus());
        let mut looks = vec![None; self.order.len()];
        for (position, (&bird, &angle)) in self.order.iter().zip(&self.angles).enumerate() {
            let along = self.along(self.oval_of(position).radii, angle);
            looks[bird] = Some(self.task.look(center, along));
        }
        Arranged {
            places: self.birds.iter().map(fit).collect(),
            center,
            looks,
            ..Arranged::default()
        }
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
