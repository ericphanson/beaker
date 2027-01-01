//! Borders: rows of one bird. There are exactly seven ways to repeat something along a line, and each is
//! named after the footprints that make it (J. H. Conway).

use image::RgbaImage;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::{best, canvas, points, Layer};
use crate::bird::Bird;
use crate::draw::{draw, Finish};
use crate::geometry::{Point, Rect};
use crate::ground;
use crate::place::Place;

/// The width of a band that looks like a border, as a multiple of its height.
const LONG: f32 = 10.0;
/// The most borders in a picture.
const MOST: usize = 50;
/// The height of the birds, as a fraction of that of their band.
const HIGH: f32 = 0.86;
/// The height of the rows on which it is measured how close two birds can be, in units.
const ROW: f32 = 0.05;
/// The gap between the feet of the birds and those of their reflections, in units.
const SHORE: f32 = 0.06;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Frieze {
    /// The same bird again and again.
    Hop,
    /// Every second bird is upside down, like a reflection in water.
    Step,
    /// Bill to bill and tail to tail.
    Sidle,
    /// Every second bird is turned by half a turn.
    SpinningHop,
    /// Mirrored pairs, of which every second is upside down.
    SpinningSidle,
    /// A row of birds above its reflection.
    Jump,
    /// Mirrored pairs above their reflections.
    SpinningJump,
}

/// How a copy differs from the bird, and its number along the border.
struct Copy {
    is_mirrored: bool,
    is_upside_down: bool,
    column: usize,
}

impl Copy {
    /// Upside down is half a turn and mirrored.
    fn is_mirrored(&self) -> bool {
        self.is_mirrored != self.is_upside_down
    }
}

impl Frieze {
    pub const ALL: [Self; 7] = [
        Self::Sidle,
        Self::Hop,
        Self::SpinningSidle,
        Self::SpinningHop,
        Self::Step,
        Self::SpinningJump,
        Self::Jump,
    ];

    fn copies(self) -> Vec<Copy> {
        let copies: &[(bool, bool, usize)] = match self {
            Self::Hop => &[(false, false, 0)],
            Self::Step => &[(false, false, 0), (false, true, 1)],
            Self::Sidle => &[(false, false, 0), (true, false, 1)],
            Self::SpinningHop => &[(false, false, 0), (true, true, 1)],
            Self::SpinningSidle => &[
                (false, false, 0),
                (true, false, 1),
                (true, true, 2),
                (false, true, 3),
            ],
            Self::Jump => &[(false, false, 0), (false, true, 0)],
            Self::SpinningJump => &[
                (false, false, 0),
                (true, false, 1),
                (false, true, 0),
                (true, true, 1),
            ],
        };
        let copy = |&(is_mirrored, is_upside_down, column)| Copy {
            is_mirrored,
            is_upside_down,
            column,
        };
        copies.iter().map(copy).collect()
    }

    /// Whether left and right are swapped in some of its birds.
    pub fn has_mirrored(self) -> bool {
        let copies = self.copies();
        copies.iter().any(|copy| copy.is_mirrored())
    }

    fn has_reflections(self) -> bool {
        matches!(self, Self::Jump | Self::SpinningJump)
    }
}

/// One border.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Band {
    /// Position in the list of birds.
    pub bird: usize,
    pub frieze: Frieze,
    /// The distance between neighbors. At 1, they just touch each other. The range is from 0.3 to 2.
    pub distance: f32,
    /// The background. By default, it is that of the [`Finish`].
    pub ground: Option<[u8; 3]>,
}

/// Borders, one above the other.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Borders(pub Vec<Band>);

impl Borders {
    /// The usual [distance](Band::distance): birds overlap a little.
    pub const DISTANCE: f32 = 0.72;

    /// How many borders fill a canvas of this size. A long and low one has only one.
    pub fn filling([width, height]: [u32; 2]) -> usize {
        let count = LONG * height as f32 / width.max(1) as f32;
        (count.round() as usize).clamp(1, MOST)
    }

    /// The number of borders: this one, or as many as fill the canvas.
    pub fn count(size: [u32; 2], count: Option<usize>) -> usize {
        count.unwrap_or(Self::filling(size)).clamp(1, MOST)
    }

    /// Borders in different ways and on different backgrounds. Usually there are as many as fill the canvas. If a person has
    /// chosen birds, their positions are the `stars`. They take turns, from the top to the bottom.
    pub fn of(birds: &[Bird], stars: &[usize], size: [u32; 2], count: Option<usize>) -> Self {
        Self::with(birds, stars, size, count, &Frieze::ALL)
    }

    /// The same with only some ways to stand.
    pub(super) fn with(
        birds: &[Bird],
        stars: &[usize],
        size: [u32; 2],
        count: Option<usize>,
        friezes: &[Frieze],
    ) -> Self {
        let count = Self::count(size, count);
        let mut chosen = best(birds, count);
        // Tall birds suit single rows, and wide ones those with reflections, where each has half the height.
        let wide = |bird: &usize| {
            let size = Rect::around(birds[*bird].outline.extremes.iter().copied()).size();
            size.x / size.y.max(1e-3)
        };
        chosen.sort_by(|a, b| wide(a).total_cmp(&wide(b)));
        let mut used: Vec<[u8; 3]> = Vec::new();
        let mut had: Vec<(usize, Frieze)> = Vec::new();
        let mut band = |k: usize| {
            let bird = match stars {
                [] => chosen[k * chosen.len() / count],
                stars => stars[k % stars.len()],
            };
            // A bird that comes again stands in another way.
            let at = |k: usize| friezes[k % friezes.len()];
            let mut all = (k..k + friezes.len()).map(at);
            let new = all.find(|frieze| !had.contains(&(bird, *frieze)));
            let frieze = new.unwrap_or(at(k));
            had.push((bird, frieze));
            let suiting = ground::suiting(&[&birds[bird]]);
            let new = suiting.iter().find(|color| !used.contains(color));
            let ground = new.or(suiting.first()).copied();
            used.extend(ground);
            Band {
                bird,
                frieze,
                distance: Self::DISTANCE,
                ground,
            }
        };
        let count = if chosen.is_empty() { 0 } else { count };
        Self((0..count).map(&mut band).collect())
    }

    pub fn picture(&self, birds: &[Bird], size: [u32; 2], finish: &Finish) -> RgbaImage {
        let mut picture = canvas(size, finish);
        let bands = self.bands(birds.len(), size);
        let drawn = bands.par_iter().map(|(band, top, high)| {
            let size = [size[0], *high];
            let finish = Finish {
                ground: band.ground.or(finish.ground),
                ..*finish
            };
            let mut strip = canvas(size, &finish);
            draw(&mut strip, birds, &band.places(birds, size), &finish);
            (strip, *top)
        });
        for (strip, top) in Vec::from_par_iter(drawn) {
            image::imageops::replace(&mut picture, &strip, 0, top.into());
        }
        picture
    }

    /// The bands on a canvas of this size, each with its upper end and its height.
    fn bands(&self, birds: usize, [_, height]: [u32; 2]) -> Vec<(&Band, u32, u32)> {
        let bands = self.0.iter().filter(|band| band.bird < birds);
        let bands = Vec::from_iter(bands);
        let edge = |k: usize| (height as usize * k / bands.len()) as u32;
        let numbered = bands.iter().enumerate();
        numbered
            .map(|(k, band)| (*band, edge(k), edge(k + 1) - edge(k)))
            .collect()
    }

    pub(super) fn layers(&self, birds: &[Bird], size: [u32; 2]) -> Vec<Layer> {
        let layer = |(band, top, high): (&Band, u32, u32)| {
            let mut places = band.places(birds, [size[0], high]);
            places.iter_mut().for_each(|place| place.at.y += top as f32);
            let area = Rect {
                left: 0.0,
                top: top as f32,
                right: size[0] as f32,
                bottom: (top + high) as f32,
            };
            Layer {
                ground: band.ground.map(|color| (area, color)),
                places,
                ring: None,
            }
        };
        let bands = self.bands(birds.len(), size);
        bands.into_iter().map(layer).collect()
    }
}

impl Band {
    /// The birds on a canvas of this size, as large as they can be, and so many of them that the border
    /// goes on seamlessly from the right edge to the left.
    fn places(&self, birds: &[Bird], size: [u32; 2]) -> Vec<Place> {
        let bird = &birds[self.bird];
        let [width, height] = size.map(|side| side as f32);
        let bounds = Rect::around(bird.outline.extremes.iter().copied());
        // How far the middle of each bird is above that of the band.
        let above = if self.frieze.has_reflections() {
            bounds.bottom + SHORE
        } else {
            (bounds.top + bounds.bottom) / 2.0
        };
        let copies = self.frieze.copies();
        let place = |copy: &Copy| {
            let up = if copy.is_upside_down { 1.0 } else { -1.0 };
            Place {
                bird: self.bird,
                at: Point::new(0.0, up * above),
                size: 1.0,
                turn: if copy.is_upside_down { 180.0 } else { 0.0 },
                is_mirrored: copy.is_mirrored(),
            }
        };
        let mut places = Vec::from_iter(copies.iter().map(place));
        // Where each column starts, and how long the repeat is.
        let rows = Vec::from_iter(places.iter().map(|place| rows(bird, place)));
        let columns = copies.iter().map(|copy| copy.column).max().unwrap_or(0) + 1;
        let first = |column: usize| {
            let first = copies.iter().position(|copy| copy.column == column);
            &rows[first.unwrap_or(0)]
        };
        let mut starts = vec![0.0];
        for column in 0..columns {
            let step = touching(first(column), first((column + 1) % columns));
            let step = (step * self.distance.clamp(0.3, 2.0)).max(0.12);
            starts.push(starts[column] + step);
        }
        let long = starts[columns];
        for (place, copy) in places.iter_mut().zip(&copies) {
            place.at.x = starts[copy.column];
        }

        let high = if self.frieze.has_reflections() {
            above - bounds.top
        } else {
            (bounds.bottom - bounds.top) / 2.0
        };
        let unit = HIGH * height / 2.0 / high;
        let repeats = (width / (long * unit)).round().max(1.0);
        let squeezed = width / (repeats * long);
        let mut all = Vec::new();
        // One more on each side, or two if birds are wider than the repeat.
        let more = (bounds.size().x / long).ceil() as i32 + 1;
        for repeat in -more..repeats as i32 + more {
            for place in &places {
                let x = (repeat as f32 * long + place.at.x) * squeezed;
                all.push(Place {
                    at: Point::new(x, height / 2.0 + place.at.y * unit),
                    size: unit,
                    ..*place
                });
            }
        }
        // Reflections are behind the birds.
        all.sort_by(|a, b| b.turn.total_cmp(&a.turn).then(b.at.x.total_cmp(&a.at.x)));
        all
    }
}

/// The left and right end of a bird on each row, by the number of the row.
fn rows(bird: &Bird, place: &Place) -> std::collections::BTreeMap<i32, [f32; 2]> {
    let frame = place.frame();
    let mut rows = std::collections::BTreeMap::new();
    for point in points(bird) {
        let Point { x, y } = frame.to_canvas(point);
        let ends = rows.entry((y / ROW).round() as i32).or_insert([x, x]);
        *ends = [ends[0].min(x), ends[1].max(x)];
    }
    rows
}

/// The distance at which two birds next to each other touch.
fn touching(
    left: &std::collections::BTreeMap<i32, [f32; 2]>,
    right: &std::collections::BTreeMap<i32, [f32; 2]>,
) -> f32 {
    let near = |(row, ends): (&i32, &[f32; 2])| {
        let others = (row - 1..=row + 1).filter_map(|row| right.get(&row));
        others.map(|others| ends[1] - others[0]).reduce(f32::max)
    };
    // If no rows meet, they can be as close as they like.
    left.iter().filter_map(near).reduce(f32::max).unwrap_or(0.3) + ROW
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::made_up;

    #[test]
    fn borders_go_on_at_the_edges() {
        let birds = made_up::birds(2);
        for frieze in Frieze::ALL {
            let band = Band {
                bird: 0,
                frieze,
                distance: 1.0,
                ground: None,
            };
            let size = [900, 90];
            let places = band.places(&birds, size);
            let is_there = |at: Point, upside_down: f32| {
                let near = |place: &&Place| (place.at - at).length() < 0.5;
                places
                    .iter()
                    .filter(near)
                    .any(|place| place.turn == upside_down)
            };
            for place in places
                .iter()
                .filter(|place| (0.0..90.0).contains(&place.at.x))
            {
                assert!(
                    is_there(place.at + Point::new(900.0, 0.0), place.turn),
                    "{frieze:?}"
                );
                let bounds = place.bounds(&birds[0]);
                assert!(
                    bounds.top > 0.0 && bounds.bottom < 90.0,
                    "{frieze:?} {bounds:?}"
                );
            }
        }
    }

    #[test]
    fn chosen_birds_take_turns_and_stand_in_another_way_each_time() {
        let birds = made_up::birds(8);
        let stars = [5, 0, 3, 6, 1, 2, 4];
        for count in 1..=7 {
            let Borders(bands) = Borders::of(&birds, &stars[..count], [300, 450], Some(13));
            let order = Vec::from_iter(bands.iter().map(|band| band.bird));
            let turns = stars[..count].iter().copied().cycle().take(13);
            assert_eq!(order, Vec::from_iter(turns));
            for (k, band) in bands.iter().enumerate() {
                let others = bands[..k].iter();
                assert!(others.clone().all(|other| other.ground != band.ground));
                let mut same = others.rev().filter(|other| other.bird == band.bird);
                assert!(same
                    .by_ref()
                    .take(6)
                    .all(|other| other.frieze != band.frieze));
            }
        }
    }

    #[test]
    fn a_canvas_is_full_of_borders() {
        let birds = made_up::birds(3);
        let borders = Borders::of(&birds, &[], [600, 400], None);
        assert_eq!(borders.0.len(), 7);
        assert_eq!(Borders::of(&birds, &[], [600, 60], None).0.len(), 1);
        assert_eq!(Borders::of(&[], &[], [600, 60], None).0.len(), 0);
        let picture = borders.picture(&birds, [600, 400], &Finish::PLAIN);
        assert!(picture.pixels().all(|pixel| pixel.0[3] == 255));
    }
}
