//! Rings of birds. Each bird lies on the next, all the way round, so that no bird is the first or the
//! last. Several rings, one inside the other, make a mandala.

use image::{Rgba, RgbaImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::{best, canvas, points, sprawl, Layer};
use crate::bird::Bird;
use crate::draw::{Finish, Sticker};
use crate::geometry::{wrap, Point};
use crate::place::Place;

/// The most different birds.
pub const BIRDS: usize = 3;
/// The most birds in a ring.
const MOST: usize = 48;
/// Birds in the only ring, and in each of several.
const COUNTS: [usize; 2] = [9, 14];
/// Birds that sprawl more than this look best if they just touch each other. Others look scattered then.
const SPRAWLING: f32 = 2.1;
/// The radius of a rosette, as a fraction of the shorter side of the canvas.
const RADIUS: f32 = 0.48;
/// By how much of their size birds overlap if they are as close as leaves the faces free. See [`Ring::distance`].
pub(super) const OVERLAP: f32 = 0.4;
/// The fraction of a bird that may be hidden if it "just touches" its neighbors.
const TOUCHING: f32 = 0.004;
/// The fraction of each bird that the rings inside may hide, and the same if a person has chosen the birds of all rings and
/// wants to recognize them.
const HIDDEN: [f32; 2] = [0.3, 0.6];
/// How far the rings inside of a ring may reach then, as a fraction of its radius. With less, one can't recognize the birds
/// inside, and with more, those of the ring itself.
const INSIDE: [f32; 2] = [0.33, 0.75];
/// The fraction of each face that has to be free.
const FREE: f32 = 0.92;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Rosette {
    /// From the outermost to the innermost. Their sizes follow from each other, so that no ring hides the
    /// faces of the one around it.
    pub rings: Vec<Ring>,
    /// By how many degrees the rosette is turned.
    pub turn: f32,
    /// Whether one should recognize the birds of every ring. Otherwise, some can be very narrow.
    pub shows_all: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Ring {
    /// Position in the list of birds.
    pub bird: usize,
    /// How many times the bird is there, up to 48.
    pub count: usize,
    /// Whether every second one is mirrored, so that they sit bill to bill. This needs an even count.
    pub is_paired: bool,
    /// How far the birds are apart: 0 is as close as leaves every face free, and at 1 they just touch each
    /// other. The range is from -0.5 to 3. By default, it depends on how far they spread wings and legs.
    pub distance: Option<f32>,
    /// By how many degrees each bird is turned around its own middle.
    pub lean: f32,
}

impl Ring {
    pub fn new(bird: usize, count: usize) -> Self {
        Self {
            bird,
            count,
            is_paired: false,
            distance: None,
            lean: 0.0,
        }
    }
}

impl Rosette {
    /// One ring of the only bird, or a ring for each of the best three, or so many rings. If a person has chosen birds, their
    /// positions are the `stars`, from the outermost ring to the innermost, and each of them has a ring.
    pub fn of(birds: &[Bird], stars: &[usize], count: Option<usize>) -> Self {
        let chosen = match stars {
            [] => best(birds, count.unwrap_or(BIRDS)),
            stars => stars.to_vec(),
        };
        let count = count.unwrap_or(chosen.len()).max(stars.len());
        let mut chosen = Vec::from_iter(chosen.into_iter().cycle().take(count));
        if stars.is_empty() {
            // Spread wings and long legs look like rays, if there is nothing around them.
            chosen.sort_by(|a, b| sprawl(&birds[*b]).total_cmp(&sprawl(&birds[*a])));
        }
        // Rings with unrelated counts would look accidental.
        let count = COUNTS[usize::from(chosen.len() > 1)];
        let mut rings = Vec::from_iter(chosen.into_iter().map(|bird| Ring::new(bird, count)));
        if let [_, .., last] = &mut rings[..] {
            // Nothing is inside of it, so it must fill the middle.
            last.distance = Some(0.0);
        }
        Self {
            rings,
            turn: 0.0,
            shows_all: stars.len() > 1,
        }
    }

    /// Other rosettes of the same birds: with other counts, and with mirrored pairs in the outermost ring. 0 is the
    /// best guess.
    pub fn variant(birds: &[Bird], stars: &[usize], number: u64, rings: Option<usize>) -> Self {
        const COUNTS: [[usize; 2]; 4] = [[9, 14], [12, 12], [7, 10], [16, 18]];
        let mut rosette = Self::of(birds, stars, rings);
        let count = COUNTS[(number / 2 % 4) as usize][usize::from(rosette.rings.len() > 1)];
        for (k, ring) in rosette.rings.iter_mut().enumerate() {
            ring.count = count;
            if k == 0 && number % 2 == 1 {
                ring.is_paired = true;
                ring.count = count.next_multiple_of(2);
            }
        }
        rosette
    }

    /// Rings of birds that do not exist, or without birds, are left out.
    pub fn picture(&self, birds: &[Bird], size: [u32; 2], finish: &Finish) -> RgbaImage {
        drawn(&self.layers(birds, size).0, birds, size, finish)
    }

    /// The rings from the outermost to the innermost, and how far the birds of the outermost one are apart.
    pub(super) fn layers(&self, birds: &[Bird], size: [u32; 2]) -> (Vec<Layer>, Option<f32>) {
        let [width, height] = size.map(|side| side as f32);
        let center = Point::new(width, height) * 0.5;
        let mut room = RADIUS * width.min(height);
        let mut distance = None;
        let rings = Vec::from_iter(self.rings.iter().filter(|ring| ring.count > 0));
        let mut layers = Vec::new();
        for (k, ring) in rings.iter().enumerate() {
            let Some(bird) = birds.get(ring.bird) else {
                continue;
            };
            let plan = Plan::new(bird, ring, self.shows_all && k + 1 < rings.len());
            distance = distance.or(plan.ring.distance);
            let size = room / plan.far;
            let places = plan.places(center, size, self.turn);
            room = plan.hole * size;
            if let Some(first) = places.first() {
                let around = Around {
                    center,
                    start: (first.at - center).angle(),
                    count: places.len(),
                    is_under: plan.is_under,
                };
                layers.push(Layer {
                    ground: None,
                    places,
                    ring: Some(around),
                });
            }
        }
        (layers, distance)
    }
}

pub(super) fn drawn(
    layers: &[Layer],
    birds: &[Bird],
    size: [u32; 2],
    finish: &Finish,
) -> RgbaImage {
    let mut picture = canvas(size, finish);
    for Layer { places, ring, .. } in layers {
        if let Some(ring) = ring {
            put_in_ring(&mut picture, birds, places, ring, finish);
        }
    }
    picture
}

/// A ring in which each bird lies on the one before it clockwise, or under it. No order from back to front can do that. But
/// around each bird, only its neighbors matter, and what is on the other side of the ring does not reach that far. So each
/// point has its own order, which starts on the other side.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Around {
    pub center: Point,
    /// The direction of the first bird.
    start: f32,
    count: usize,
    /// Whether each bird lies under the one before it.
    pub is_under: bool,
}

impl Around {
    /// The birds from back to front, as they are at this point.
    pub fn order(&self, p: Point) -> impl Iterator<Item = usize> + use<> {
        let count = self.count as i32;
        let around = wrap((p - self.center).angle() - self.start) / 360.0;
        let nearest = (around * count as f32).round() as i32;
        let to = nearest + count / 2;
        let from = to - count + 1;
        let is_under = self.is_under;
        let number = move |k: i32| if is_under { to - k } else { from + k };
        (0..count).map(move |k| number(k).rem_euclid(count) as usize)
    }
}

/// A ring in units of its bird.
struct Plan<'a> {
    bird: &'a Bird,
    ring: Ring,
    /// The distance from the center of the ring to the middle of each bird.
    radius: f32,
    /// Whether each bird lies on the next one clockwise or under it.
    is_under: bool,
    /// The distance from the center to the farthest point of a bird.
    far: f32,
    /// How large the next ring can be.
    hole: f32,
}

impl<'a> Plan<'a> {
    /// `has_room` tells whether there are rings inside, and one should recognize their birds and those of this one.
    fn new(bird: &'a Bird, ring: &Ring, has_room: bool) -> Self {
        let count = ring.count.min(MOST);
        let ring = Ring {
            count: if ring.is_paired {
                count.next_multiple_of(2)
            } else {
                count
            },
            ..*ring
        };
        let mut plan = Self {
            bird,
            ring,
            radius: 0.0,
            is_under: false,
            far: 0.0,
            hole: 0.0,
        };
        let points = points(bird);
        if ring.count < 2 {
            plan.spread(&points, 0.0, 0.0);
            return plan;
        }
        let touching = plan.touching(&points);
        let (close, is_under) = plan.close(touching);
        plan.is_under = is_under;
        let apart = (touching - close).max(0.1 * touching);
        let hidden = HIDDEN[usize::from(has_room)];
        let mut spread = |distance: f32| {
            plan.spread(&points, (close + distance * apart).max(0.0), hidden);
            plan.hole / plan.far
        };
        // In steps of a fifth
        let mut distance = 5 * i32::from(sprawl(bird) > SPRAWLING);
        let mut inside = spread(match ring.distance {
            Some(distance) => distance.clamp(-0.5, 3.0),
            None => distance as f32 / 5.0,
        });
        if has_room && ring.distance.is_none() {
            let by = if inside > INSIDE[1] { -1 } else { 1 };
            while !(INSIDE[0]..=INSIDE[1]).contains(&inside) && (0..=5).contains(&(distance + by)) {
                distance += by;
                inside = spread(distance as f32 / 5.0);
            }
        }
        let decided = ring.distance.unwrap_or(distance as f32 / 5.0);
        plan.ring.distance = Some(decided);
        plan
    }

    /// Puts the birds at this distance from the center of the ring.
    fn spread(&mut self, points: &[Point], radius: f32, hidden: f32) {
        self.radius = radius;
        let frame = self.place(0, radius).frame();
        let from_center = |points: &[Point]| {
            let mut far = Vec::from_iter(points.iter().map(|p| frame.to_canvas(*p).length()));
            far.sort_by(f32::total_cmp);
            far
        };
        let extremes = from_center(&self.bird.outline.extremes);
        self.far = extremes.last().map_or(1.0, |far| far.max(0.1));
        // The next ring lies on this one, and must leave the faces free.
        let part = |sorted: Vec<f32>, part: f32| {
            let at = (part * sorted.len() as f32) as usize;
            sorted.get(at).copied()
        };
        let bodies = part(from_center(points), hidden).unwrap_or(0.0);
        let faces = part(from_center(&self.bird.face), 0.08);
        let faces = faces.map_or(f32::INFINITY, |far| 1.03 * far);
        self.hole = if self.ring.count > 1 {
            bodies.min(faces)
        } else {
            0.0
        };
    }

    /// A bird of the ring, with one pixel per unit and the center of the ring at the origin.
    fn place(&self, number: i32, radius: f32) -> Place {
        let Ring { count, lean, .. } = self.ring;
        // The first bird, or the first pair, is at the top.
        let half = if self.ring.is_paired { 0.5 } else { 0.0 };
        let around = (number as f32 - half) * 360.0 / count as f32;
        let is_mirrored = self.ring.is_paired && number.rem_euclid(2) == 0;
        Place {
            bird: self.ring.bird,
            at: Point::toward(around - 90.0) * radius,
            size: 1.0,
            turn: wrap(around + if is_mirrored { -lean } else { lean }),
            is_mirrored,
        }
    }

    fn places(&self, center: Point, size: f32, turn: f32) -> Vec<Place> {
        let place = |number: usize| {
            let place = self.place(number as i32, self.radius);
            let (at, angle) = (place.at.length(), place.at.angle());
            Place {
                at: center + Point::toward(angle + turn) * (at * size),
                size,
                turn: wrap(place.turn + turn),
                ..place
            }
        };
        (0..self.ring.count).map(place).collect()
    }

    /// The fraction of some points on one bird that another covers.
    fn covered(&self, points: &[Point], radius: f32, one: i32, other: i32) -> f32 {
        let [from, to] = [one, other].map(|number| self.place(number, radius).frame());
        let is_covered = |point: &&Point| {
            let at = to.to_bird(from.to_canvas(**point));
            self.bird.outline.distance(at) < 0.0
        };
        points.iter().filter(is_covered).count() as f32 / points.len().max(1) as f32
    }

    /// The numbers of the birds that stand for all.
    fn motif(&self) -> std::ops::Range<i32> {
        0..if self.ring.is_paired { 2 } else { 1 }
    }

    /// The least radius at which neighbors do not overlap.
    fn touching(&self, points: &[Point]) -> f32 {
        let is_clear = |radius: f32| {
            self.motif().all(|one| {
                let near = (1..=2).filter(|by| *by < self.ring.count as i32);
                let mut covered = near.map(|by| self.covered(points, radius, one, one + by));
                covered.all(|covered| covered < TOUCHING)
            })
        };
        let mut high = 0.3;
        while !is_clear(high) && high < 40.0 {
            high *= 1.25;
        }
        let mut low = if high > 0.3 { high / 1.25 } else { 0.0 };
        for _ in 0..9 {
            let middle = (low + high) / 2.0;
            if is_clear(middle) {
                high = middle;
            } else {
                low = middle;
            }
        }
        high
    }

    /// The least radius at which every face is free, and which way round the birds have to lie for that.
    fn close(&self, touching: f32) -> (f32, bool) {
        const STEP: f32 = 0.032;
        const STEPS: i32 = 26;
        let half = ((self.ring.count as i32 - 1) / 2).max(1);
        let is_free = |radius: f32, way: i32| {
            self.motif().all(|one| {
                let on_top = (1..=half).map(|by| one + way * by);
                let covered = on_top.map(|other| self.covered(&self.bird.face, radius, one, other));
                covered.sum::<f32>() <= 1.0 - FREE
            })
        };
        let least = |way: i32| {
            let radii = (1..=STEPS).map(|k| touching * (1.0 - STEP * k as f32));
            let free = radii.take_while(|radius| is_free(*radius, way));
            free.last().unwrap_or(touching)
        };
        let (over, under) = (least(1), least(-1));
        if under < over - 1e-6 {
            (under, true)
        } else {
            (over, false)
        }
    }
}

fn put_in_ring(
    canvas: &mut RgbaImage,
    birds: &[Bird],
    places: &[Place],
    ring: &Around,
    finish: &Finish,
) {
    let sticker = |place: &Place| Sticker::new(&birds[place.bird], place, place.size, finish);
    let stickers = Vec::from_par_iter(places.par_iter().map(sticker));
    let width = canvas.width() as usize;
    let on_pixel = |x: i32, y: i32, below: Rgba<u8>| {
        let mut color = below;
        for number in ring.order(Point::new(x as f32 + 0.5, y as f32 + 0.5)) {
            let sticker = &stickers[number];
            let (x, y) = (x - sticker.corner[0], y - sticker.corner[1]);
            let (columns, rows) = sticker.pixels.dimensions();
            if x >= 0 && y >= 0 && x < columns as i32 && y < rows as i32 {
                color = sticker.on(color, x as u32, y as u32);
            }
        }
        color
    };
    let bytes: &mut [u8] = canvas;
    let rows = bytes.par_chunks_exact_mut(4 * width).enumerate();
    rows.for_each(|(y, row)| {
        for (x, pixel) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let below = Rgba([pixel[0], pixel[1], pixel[2], pixel[3]]);
            pixel.copy_from_slice(&on_pixel(x as i32, y as i32, below).0);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::made_up;

    const SIZE: [u32; 2] = [300, 300];

    #[test]
    fn a_ring_looks_the_same_after_each_step() {
        let birds = made_up::birds(1);
        let mut rosette = Rosette::of(&birds, &[], None);
        rosette.rings[0].count = 8;
        let still = rosette.picture(&birds, SIZE, &Finish::PLAIN);
        rosette.turn = 90.0;
        let turned = rosette.picture(&birds, SIZE, &Finish::PLAIN);
        let pairs = still.pixels().zip(turned.pixels());
        let differ = pairs.filter(|(a, b)| a.0[3].abs_diff(b.0[3]) > 60).count();
        assert!(differ < 150, "{differ} pixels differ");
        let covered = still.pixels().filter(|p| p.0[3] > 128).count();
        assert!(covered > 15_000, "{covered}");
    }

    #[test]
    fn every_face_is_free_in_all_rings() {
        let birds = made_up::birds(3);
        let rosette = Rosette::of(&birds, &[], None);
        assert_eq!(rosette.rings.len(), 3);
        for ring in &rosette.rings {
            let plan = Plan::new(&birds[ring.bird], ring, false);
            let face = plan.place(0, plan.radius).frame();
            for point in &birds[ring.bird].face {
                assert!(face.to_canvas(*point).length() > 0.85 * plan.hole);
            }
            let next = if plan.is_under { -1 } else { 1 };
            let face = &birds[ring.bird].face;
            assert!(plan.covered(face, plan.radius, 0, next) < 0.09);
        }
    }

    #[test]
    fn no_ring_of_chosen_birds_is_too_narrow() {
        let birds = made_up::birds(8);
        assert!(!Rosette::of(&birds, &[], None).shows_all);
        assert!(!Rosette::of(&birds, &[1], Some(3)).shows_all);
        let rosette = Rosette::of(&birds, &[0, 1, 2], None);
        assert!(rosette.shows_all);
        let inside = |ring: &Ring, has_room| {
            let plan = Plan::new(&birds[ring.bird], ring, has_room);
            plan.hole / plan.far
        };
        for ring in (0..8).map(|bird| Ring::new(bird, 14)) {
            let at = |distance| {
                let distance = Some(distance);
                inside(&Ring { distance, ..ring }, true)
            };
            // Birds only move as far as leaves them between just free and just touching.
            let [least, most] = [at(0.0).min(INSIDE[0]), at(1.0).max(INSIDE[1])];
            let inside = inside(&ring, true);
            assert!((least..=most).contains(&inside), "{inside} of {ring:?}");
            assert!(inside <= INSIDE[1].max(at(0.0)), "{inside} of {ring:?}");
        }
    }

    #[test]
    fn any_number_of_birds_is_a_ring() {
        let birds = made_up::birds(1);
        for (count, is_paired) in [(0, false), (1, false), (2, false), (3, true), (500, false)] {
            let ring = Ring {
                is_paired,
                ..Ring::new(0, count)
            };
            let rosette = Rosette {
                rings: vec![ring, Ring::new(9, 5)],
                turn: 10.0,
                shows_all: true,
            };
            rosette.picture(&birds, [90, 60], &Finish::default());
        }
    }
}
