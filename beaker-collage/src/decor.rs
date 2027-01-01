//! Plants, a kite and other things around the birds.
//!
//! [`Decoration`] is a small selection from old paintings and prints, cut out like the birds. As for the pictures in
//! [`backdrop`](crate::backdrop), the program that uses them decodes the files. The cutout of a decoration is a
//! [`Bird`] without a head, so everything that places, turns and draws birds also works for decorations: a program adds
//! the cutouts after its birds, and their places to those of an [`Arrangement`].

use std::fmt;

use image::{imageops, RgbaImage};
use serde::{Deserialize, Serialize};

use crate::backdrop::{pictures, Scenery};
use crate::bird::{About, Bird, Names};
use crate::bough::{Bough, Stand, Twig};
use crate::credit::{Credit, Kind, Role};
use crate::geometry::{median, Dice, Point, Rect};
use crate::place::Place;
use crate::pose::{Habitat, Pose};
use crate::setting::Setting;
use crate::Arrangement;

pictures![
    /// Something to put around the birds that comes with beaker.
    Decoration in "decorations" as Decoration:
    Lilies "lilies",
    Reeds "reeds",
    Marigold "marigold",
    Iris "iris",
    Grass "grass",
    Phlox "phlox",
    Mushrooms "mushrooms",
    Campion "campion",
    Poppies "poppies",
    Thistle "thistle",
    Cactus "cactus",
    Fern "fern",
    Pine "pine",
    Shells "shells",
    Log "log",
    Stump "stump",
    Rock "rock",
    Larch "larch",
    Jessamine "jessamine",
    Winterberry "winterberry",
    Willow "willow",
    Alder "alder",
    Ardisia "ardisia",
    Nutmeg "nutmeg",
    Apple "apple",
    Maple "maple",
    Kite "kite",
    Balloon "balloon",
    Moon "moon",
];

/// All decorations in one small file in WebP: squares in rows of [`PREVIEWS_ACROSS`], in the order of [`Decoration::ALL`].
#[cfg(not(target_arch = "wasm32"))]
pub const PREVIEWS: &[u8] = include_bytes!("../decorations/previews.webp");
pub const PREVIEWS_ACROSS: usize = 5;

/// Where a decoration belongs in a picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Site {
    /// On the surface of the water.
    InWater,
    /// Where water and ground meet, and in shallow water.
    WaterEdge,
    Ground,
    /// A branch that comes from the side or from below.
    Side,
    /// A branch that hangs from above.
    Above,
    Sky,
    Anywhere,
}

impl Site {
    /// Whether the edge of the picture may not cut it off.
    fn is_whole(self) -> bool {
        matches!(self, Self::InWater | Self::Sky | Self::Anywhere)
    }

    /// Whether it is on the ground or in the water.
    fn is_low(self) -> bool {
        matches!(self, Self::InWater | Self::WaterEdge | Self::Ground)
    }
}

/// What a decoration is, for a list of all of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Group {
    Waterside,
    Flowers,
    Ground,
    Boughs,
    Sky,
}

impl Group {
    pub const ALL: [Self; 5] = [
        Self::Waterside,
        Self::Flowers,
        Self::Ground,
        Self::Boughs,
        Self::Sky,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Waterside => "waterside",
            Self::Flowers => "flowers",
            Self::Ground => "ground",
            Self::Boughs => "boughs",
            Self::Sky => "sky",
        }
    }
}

/// How a decoration moves in a scene, around its [pivot](Origin::pivot).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Motion {
    Still,
    /// Its base stays where it is.
    Sways,
    /// Its upper end stays where it is.
    Swings,
    /// It moves as a whole.
    Drifts,
}

/// Where a decoration comes from, and where it suits.
#[derive(Debug)]
pub struct Origin {
    pub name: Decoration,
    /// The painting or print from which it was cut out.
    pub title: &'static str,
    pub author: &'static str,
    pub year: Option<&'static str>,
    pub license: &'static str,
    /// The page of the museum.
    pub source: Option<&'static str>,
    /// `None` if it is not from a museum.
    pub museum: Option<&'static str>,
    /// How it was made, if the museum says more than the [kind](Self::kind).
    pub technique: Option<&'static str>,
    pub kind: Kind,
    /// What one sees. The title is often that of a picture of a bird, from which a plant was cut out.
    pub short: Option<&'static str>,
    pub group: Group,
    /// Birds of these habitats have it around them.
    pub habitats: &'static [Habitat],
    pub site: Site,
    /// The real height of what the picture shows, in meters. `None` if it can be of any size.
    pub height: Option<f32>,
    pub motion: Motion,
    /// The point where it is attached or held, as fractions of the width and the height of the picture.
    pub pivot: [f32; 2],
    /// Where birds can sit on it.
    pub bough: Option<Bough>,
}

impl Decoration {
    fn is_in_sky(&self) -> bool {
        self.origin().site == Site::Sky
    }

    /// A small version from the picture with [all of them](PREVIEWS).
    pub fn preview(self, previews: &RgbaImage) -> Bird {
        let side = previews.width() / PREVIEWS_ACROSS as u32;
        let (number, across) = (self as u32, PREVIEWS_ACROSS as u32);
        let [x, y] = [number % across, number / across].map(|k| k * side);
        self.cutout(imageops::crop_imm(previews, x, y, side, side).to_image())
    }

    /// The decoded picture as something to place and draw like a bird.
    pub fn cutout(self, picture: RgbaImage) -> Bird {
        let names = Names {
            english: Some(self.name().into()),
            ..Names::default()
        };
        let about = About {
            names: Some(names),
            ..About::default()
        };
        let cutout = Bird::new(picture, about);
        let mut cutout = cutout.expect("a decoration can be seen");
        cutout.is_decoration = true;
        cutout
    }
}

/// Completes a phrase such as `2 birds and a kite`.
impl fmt::Display for Decoration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Thistle
            | Self::Cactus
            | Self::Fern
            | Self::Pine
            | Self::Log
            | Self::Stump
            | Self::Rock
            | Self::Kite
            | Self::Balloon => "a ",
            Self::Moon => "the ",
            _ => "",
        })?;
        f.write_str(self.name())
    }
}

/// How well each decoration suits these birds and the picture behind them. Those with 0 do not belong there.
pub fn suiting(birds: &[&Bird], behind: Option<Scenery>) -> Vec<(Decoration, f32)> {
    let habitats = birds.iter().filter_map(|bird| Habitat::of(&bird.about));
    let habitats = Vec::from_iter(habitats);
    let has_pose = |pose: Pose| move |bird: &&&Bird| bird.about.pose == Some(pose);
    let share = |pose: Pose| {
        let count = birds.iter().filter(has_pose(pose)).count();
        count as f32 / birds.len().max(1) as f32
    };
    let [flying, in_water] = [Pose::Flying, Pose::InWater].map(share);
    // The others show some ground where a plant could stand, and not only sky or the open sea.
    let has_ground = !matches!(behind, Some(Scenery::Sky | Scenery::Sunset));
    let is_night = behind == Some(Scenery::Night);
    let behind = behind.map(Scenery::origin);
    let has_sky = behind.is_none_or(|origin| origin.horizon != Some(0.0));
    let score = |decoration: &Decoration| {
        let Origin { site, .. } = decoration.origin();
        let suits = |habitat: &Habitat| decoration.origin().habitats.contains(habitat);
        let score = match habitats.len() {
            // Nobody knows where the birds were. Above those that fly, nothing grows.
            0 if matches!(site, Site::Sky | Site::Anywhere) => 0.5,
            0 => 0.5 * (1.0 - flying),
            count => habitats.iter().filter(|one| suits(one)).count() as f32 / count as f32,
        };
        let score = score
            + match site {
                Site::Sky => 0.3 * flying,
                Site::InWater | Site::WaterEdge => 0.3 * in_water,
                _ => 0.0,
            };
        let shown = behind.map_or(&[][..], |origin| origin.habitats);
        match (decoration, site) {
            // The habitats don't tell deserts from meadows.
            (Decoration::Cactus, _) => 0.0,
            // Most of the other pictures show the light of the sun, and one has a moon.
            (Decoration::Moon, _) if behind.is_some() && !is_night => 0.0,
            (Decoration::Kite | Decoration::Balloon, _) if is_night || !has_sky => 0.0,
            _ if site.is_low() && !has_ground => 0.0,
            // What the picture shows counts more than the birds.
            _ if shown.iter().any(suits) => score + 1.5,
            (_, Site::Sky) => score,
            _ if shown.is_empty() => score,
            _ => 0.0,
        }
    };
    let all = Decoration::ALL.iter();
    let mut all = Vec::from_iter(all.map(|decoration| (*decoration, score(decoration))));
    // What suits only a few of the birds does not belong there.
    let best = all.iter().map(|(_, score)| *score).fold(0.0, f32::max);
    for (_, score) in &mut all {
        if *score <= 0.5 * best {
            *score = 0.0;
        }
    }
    all
}

/// Whether one is from the sea and the other one from fresh water.
fn are_of_two_waters(one: Decoration, other: Decoration) -> bool {
    let is_from_lake = |decoration: Decoration| {
        matches!(decoration.origin().site, Site::InWater | Site::WaterEdge)
    };
    let is_pair = |a, b| a == Decoration::Shells && is_from_lake(b);
    is_pair(one, other) || is_pair(other, one)
}

/// Decorations that suit these birds, the picture behind them and the decorations that are `there`: up to four with those,
/// but at least one. Some stay away later if there is no [room](Spot::has_room) for them. Another seed gives other ones.
pub fn some(
    birds: &[&Bird],
    behind: Option<Scenery>,
    there: &[Decoration],
    seed: u64,
) -> Vec<Decoration> {
    let mut dice = Dice::new(seed.wrapping_mul(31) + birds.len() as u64);
    let mut left = suiting(birds, behind);
    for (_, score) in &mut left {
        *score *= dice.between(0.5, 1.0);
    }
    left.retain(|(one, _)| !there.contains(one));
    let count = match birds.len() {
        0 | 1 => 4,
        2..=8 => 3,
        _ => 2_usize,
    };
    let count = count.saturating_sub(there.len()).max(1);
    let mut found = there.to_vec();
    for k in 0..count {
        let may_join = |one: &Decoration| {
            found.iter().all(|other: &Decoration| {
                // In the sky, there is only one thing, and lilies don't grow where shells are.
                !(one.is_in_sky() && other.is_in_sky()) && !are_of_two_waters(*one, *other)
            })
        };
        // Something low, something high, and so on, as far as there is any.
        let best = left
            .iter_mut()
            .filter(|(one, score)| *score > 0.0 && may_join(one))
            .map(|(one, score)| {
                let is_its_turn = one.origin().site.is_low() == (k % 2 == 0);
                (is_its_turn, *one, score)
            })
            .max_by(|a, b| a.0.cmp(&b.0).then(a.2.total_cmp(b.2)));
        if let Some((_, best, score)) = best {
            found.push(best);
            *score = 0.0;
        }
    }
    found.split_off(there.len())
}

/// Where a decoration is, and whether it is in front of the birds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spot {
    pub place: Place,
    pub is_in_front: bool,
    /// Whether enough of it can be seen, and not only because it is tiny. Otherwise, the collage is too full for it.
    pub has_room: bool,
}

/// Cells along the longer side of the canvas.
const CELLS: f32 = 90.0;
/// How far from a face a decoration in front of a bird stays, in units of the bird.
const AWAY: f32 = 0.12;
/// The room around a bird that a decoration leaves free if it can, in the same units.
const NEAR: f32 = 0.1;
/// The lowest part of a bird, in front of which a decoration may be.
const FEET: f32 = 0.2;
/// The sizes to try, from the one that suits best. Smaller ones find more room.
const SIZES: [f32; 5] = [1.0, 0.85, 0.7, 0.55, 0.42];
/// At this size or a smaller one, a decoration has no room.
const TINY: f32 = 0.5;
/// The space between the edge and what flies, floats or lies in a picture, as a fraction of its shorter side.
const MARGIN: f32 = 0.025;
/// How far something that is cut off reaches over the edge, as a fraction of its height.
const OVER: f32 = 0.06;
/// What a place is worth where something that belongs in the sky is not in the sky.
const TOO_LOW: f32 = 0.001;
/// How much of a decoration may be in front of a body, because cells are coarse.
const TOUCHED: f32 = 0.02;
/// What a place is worth that hides too much of the decoration, compared with others.
const HIDDEN: f32 = 0.05;

/// What there is in a part of the canvas.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Cell {
    Free,
    /// Next to a bird.
    Near,
    Feet,
    /// A bird, another decoration or a sheet of paper.
    Taken,
    Caption,
    Outside,
}

struct Room {
    /// The canvas or what a mat leaves of it.
    view: Rect,
    /// The side of a cell in pixels.
    each: f32,
    columns: usize,
    cells: Vec<Cell>,
    /// Where other decorations are.
    others: Vec<Point>,
}

impl Room {
    fn new(arrangement: &Arrangement, birds: &[Bird]) -> Self {
        let size = arrangement.size.map(|side| side as f32);
        let each = size[0].max(size[1]) / CELLS;
        let [columns, rows] = size.map(|side| (side / each).ceil() as usize);
        let Setting {
            paper,
            mat,
            captions,
            ..
        } = &arrangement.setting;
        let view = mat.unwrap_or(Rect::of_size(Point::new(size[0], size[1])));
        // Letters that touch something cannot be read well.
        let captions = captions
            .iter()
            .map(|one| one.bounds().grown(0.5 * one.size));
        let captions = Vec::from_iter(captions);
        let places = Vec::from_iter(arrangement.places.iter().map(|place| {
            let bird = &birds[place.bird];
            let bounds = place.bounds(bird);
            (bird, place.frame(), bounds.bottom - FEET * bounds.size().y)
        }));
        let cell = |k: usize| {
            let at = Point::new((k % columns) as f32 + 0.5, (k / columns) as f32 + 0.5) * each;
            if !view.contains(at) {
                return Cell::Outside;
            }
            if captions.iter().any(|bounds| bounds.contains(at)) {
                return Cell::Caption;
            }
            if paper.as_ref().is_some_and(|paper| paper.distance(at) < 0.0) {
                return Cell::Taken;
            }
            let mut found = Cell::Free;
            for (bird, frame, feet) in &places {
                let p = frame.to_bird(at);
                let distance = bird.outline.distance(p);
                let has_feet =
                    !bird.is_decoration && (bird.head.is_some() || !bird.face.is_empty());
                if bird.is_near_face(p, AWAY) || distance < 0.0 && !(has_feet && at.y > *feet) {
                    return Cell::Taken;
                }
                if distance < 0.0 {
                    found = Cell::Feet;
                } else if distance < NEAR && found == Cell::Free {
                    found = Cell::Near;
                }
            }
            found
        };
        let others = arrangement.places.iter();
        let others = others.filter(|place| birds[place.bird].is_decoration);
        Self {
            view,
            each,
            columns,
            cells: (0..columns * rows).map(cell).collect(),
            others: others.map(|place| place.at).collect(),
        }
    }

    /// Points that are spread over a cutout, relative to its middle. Each stands for a cell.
    fn points(&self, cutout: &Bird, place: &Place) -> Vec<Point> {
        let frame = place.frame();
        let bounds = place.bounds(cutout);
        let steps =
            |from: f32, to: f32| (from / self.each).floor() as i32..=(to / self.each).ceil() as i32;
        let rows = steps(bounds.top, bounds.bottom);
        let across = steps(bounds.left, bounds.right);
        let all = rows.flat_map(|y| across.clone().map(move |x| Point::new(x as f32, y as f32)));
        all.map(|p| p * self.each)
            .filter(|p| cutout.outline.distance(frame.to_bird(*p)) < 0.0)
            .collect()
    }

    fn at(&self, p: Point) -> Cell {
        if !self.view.contains(p) {
            return Cell::Outside;
        }
        let [column, row] = [p.x, p.y].map(|side| (side / self.each) as usize);
        let cell = self.cells.get(row * self.columns + column);
        cell.copied().unwrap_or(Cell::Outside)
    }

    /// Whether something with these bounds is inside, with a margin.
    fn holds(&self, bounds: Rect, at: Point) -> bool {
        let size = self.view.size();
        let inside = self.view.grown(-MARGIN * size.x.min(size.y));
        let corner = |x: f32, y: f32| inside.contains(Point::new(x, y) + at);
        corner(bounds.left, bounds.top) && corner(bounds.right, bounds.bottom)
    }

    /// How well a decoration that covers these points suits a place, and whether enough of it can be seen. `None` if it may
    /// not be there, because it would hide more than the feet of birds.
    fn score(
        &self,
        site: Site,
        points: &[Point],
        at: Point,
        is_in_front: bool,
    ) -> Option<(f32, bool)> {
        if is_in_front && matches!(site, Site::Sky | Site::Side | Site::Above | Site::Anywhere) {
            return None;
        }
        let cells = Vec::from_iter(points.iter().map(|p| self.at(*p + at)));
        let share = |cell: Cell| {
            let count = cells.iter().filter(|other| **other == cell).count();
            count as f32 / cells.len().max(1) as f32
        };
        let [taken, feet] = [Cell::Taken, Cell::Feet].map(share);
        let mut seen = share(Cell::Free) + 0.75 * share(Cell::Near);
        if is_in_front {
            if taken > TOUCHED || feet == 0.0 {
                return None;
            }
            // Birds that stood in grass or water have no feet, and something in front of them hides that.
            seen += 1.3 * feet;
        }
        let [least, most_outside] = match site.is_whole() {
            true => [0.8, 0.0],
            false => [0.5, 0.28],
        };
        let is_over_text = share(Cell::Caption) > 0.0;
        let has_room = seen >= least && share(Cell::Outside) <= most_outside && !is_over_text;
        // Rather at the sides, so that the birds stay in the middle, and away from other decorations.
        let size = self.view.size();
        let aside = 2.0 * (at.x - self.view.center().x).abs() / size.x;
        let near = self.others.iter().map(|other| (*other - at).length());
        let near = near.fold(f32::INFINITY, f32::min) / (0.6 * size.x.max(size.y));
        let score = seen * seen * (0.8 + 0.2 * aside.min(1.0)) * near.min(1.0).sqrt();
        let worth = if has_room { 1.0 } else { HIDDEN };
        // A name that cannot be read is worse than a decoration that cannot be seen.
        let worth = worth * if is_over_text { HIDDEN } else { 1.0 };
        Some((worth * score, has_room))
    }
}

/// Finds a place for a decoration where it belongs and where there is room. It hides at most the feet of birds. `cutout` is
/// its position in `birds`, which also has the birds and other decorations of the arrangement. What belongs in the sky is
/// in the upper half, and above the [`horizon`](crate::Scenery::horizon) of the picture behind them.
pub fn spot(
    decoration: Decoration,
    cutout: usize,
    birds: &[Bird],
    arrangement: &Arrangement,
    horizon: Option<f32>,
) -> Spot {
    let Origin {
        site,
        height,
        pivot,
        ..
    } = *decoration.origin();
    let bird = &birds[cutout];
    let room = Room::new(arrangement, birds);
    let size = room.view.size();
    let short = size.x.min(size.y);
    let of_birds = arrangement.places.iter();
    let of_birds = of_birds.filter(|place| !birds[place.bird].is_decoration);
    let typical = median(of_birds.map(|place| place.size)).unwrap_or(0.3 * short);
    // What is larger in reality is larger in the picture, but far less so.
    let high = match (site, height) {
        (Site::Sky, _) => 0.3,
        (Site::Side | Site::Above, _) => 0.5,
        (_, Some(height)) => 0.24 + 0.13 * libm::log10f(height / 0.05),
        _ => 0.26,
    };
    let with_birds = (typical / (0.3 * short)).clamp(0.5, 1.6).sqrt();
    let [across, down] = [bird.pixels.width(), bird.pixels.height()].map(|side| side as f32);
    let largest = (high * short * with_birds / down).min(0.45 * size.x / across);
    let pivot = bird.to_units(Point::new(pivot[0] * across, pivot[1] * down));
    // How far a branch leans to the right in its own picture.
    let lean = match libm::atan2f(-pivot.x, pivot.y).to_degrees() {
        lean if site == Site::Side && lean.abs() > 10.0 => lean,
        _ => 0.0,
    };

    let mut best: Option<(f32, Spot)> = None;
    for smaller in SIZES {
        let scale = largest * smaller;
        for (turn, at) in anchors(site, room.view, OVER * scale * down) {
            let turn = turn - lean.abs();
            for is_right in [false, true] {
                let is_mirrored = is_right != (lean < 0.0);
                let place = Place {
                    turn: if is_right { -turn } else { turn },
                    is_mirrored,
                    ..Place::new(cutout, Point::default(), scale * bird.unit)
                };
                let held = place.frame().to_canvas(pivot);
                let points = room.points(bird, &place);
                let bounds = place.bounds(bird);
                for at in &at {
                    let x = match is_right {
                        true => room.view.left + room.view.right - at.x,
                        false => at.x,
                    };
                    let at = Point::new(x, at.y) - held;
                    if site.is_whole() && !room.holds(bounds, at) {
                        continue;
                    }
                    let is_in_place = site != Site::Sky
                        || bounds.center().y + at.y <= room.view.center().y
                            && horizon.is_none_or(|end| bounds.bottom + at.y <= end);
                    for is_in_front in [false, true] {
                        let found = room.score(site, &points, at, is_in_front);
                        let Some((score, has_room)) = found else {
                            continue;
                        };
                        let mut score = score * libm::powf(smaller, 0.7);
                        if !is_in_place {
                            // As high as possible
                            score *= TOO_LOW * (room.view.bottom - at.y) / size.y;
                        }
                        if best.is_none_or(|(best, _)| score > best) {
                            let spot = Spot {
                                place: Place { at, ..place },
                                is_in_front,
                                has_room: has_room && is_in_place && smaller > TINY,
                            };
                            best = Some((score, spot));
                        }
                    }
                }
            }
        }
    }
    let anywhere = Spot {
        place: Place::new(cutout, room.view.center(), 0.5 * largest * bird.unit),
        is_in_front: false,
        has_room: false,
    };
    best.map_or(anywhere, |(_, spot)| spot)
}

/// Whether a decoration hides at most the feet of birds if it is in front of them at a place that a person has chosen. The
/// arrangement does not have it yet.
pub fn may_be_in_front(
    decoration: Decoration,
    place: &Place,
    birds: &[Bird],
    arrangement: &Arrangement,
) -> bool {
    let room = Room::new(arrangement, birds);
    let at_origin = Place {
        at: Point::default(),
        ..*place
    };
    let points = room.points(&birds[place.bird], &at_origin);
    let site = decoration.origin().site;
    room.score(site, &points, place.at, true).is_some()
}

/// Where the pivot of a decoration can be, for each turn. The mirror images are also possible.
fn anchors(site: Site, view: Rect, over: f32) -> Vec<(f32, Vec<Point>)> {
    let some = |count: i32, from: f32, to: f32| {
        (0..=count).map(move |k| from + (to - from) * k as f32 / count as f32)
    };
    let size = view.size();
    let across = |part: f32| some(16, view.left, view.left + part * size.x);
    let below = |x: f32| Point::new(x, view.bottom + over);
    match site {
        Site::Ground | Site::WaterEdge => vec![(0.0, across(1.0).map(below).collect())],
        Site::InWater | Site::Sky | Site::Anywhere => {
            let [from, to] = match site {
                Site::InWater => [0.84, 0.96],
                Site::Sky => [0.0, 0.75],
                _ => [0.0, 1.0],
            };
            let down = some(24, view.top + from * size.y, view.top + to * size.y);
            let all = down.flat_map(|y| across(1.0).map(move |x| Point::new(x, y)));
            vec![(0.0, all.collect())]
        }
        Site::Above => {
            let down = some(4, view.top - over, view.top + 0.2 * size.y);
            vec![(
                0.0,
                down.map(|y| Point::new(view.right + over, y)).collect(),
            )]
        }
        Site::Side => {
            let up = some(10, view.top + 0.3 * size.y, view.bottom);
            let up = up.map(|y| Point::new(view.left - over, y));
            vec![
                (50.0, up.collect()),
                (10.0, across(0.3).map(below).collect()),
            ]
        }
    }
}

/// Adds the cutouts of decorations to the birds, finds a [`spot`] for each, and returns those that are there. If they are
/// [`some`], they stay away if there is no room, except for one that is not in the sky.
pub fn decorate(
    decorations: impl IntoIterator<Item = (Decoration, Bird)>,
    are_some: bool,
    birds: &mut Vec<Bird>,
    arrangement: &mut Arrangement,
    horizon: Option<f32>,
) -> Vec<Decoration> {
    let mut found = Vec::new();
    for (decoration, cutout) in decorations {
        birds.push(cutout);
        let spot = spot(decoration, birds.len() - 1, birds, arrangement, horizon);
        let is_needed = found.is_empty() && !decoration.is_in_sky();
        if spot.has_room || is_needed || !are_some {
            arrangement.add(spot);
            found.push(decoration);
        }
    }
    found
}

impl Arrangement {
    /// Adds the [boughs](Setting::boughs) of the layout behind the birds, if `cutout` has the cutouts of these decorations.
    pub fn plant(&mut self, birds: &mut Vec<Bird>, cutout: impl Fn(Decoration) -> Option<Bird>) {
        for planted in self.setting.boughs.iter().rev() {
            let Some(cutout) = cutout(planted.decoration) else {
                continue;
            };
            birds.push(cutout);
            let last = birds.len() - 1;
            self.places.insert(0, planted.place(last, &birds[last]));
        }
    }

    /// Adds a decoration behind or in front of the birds.
    pub fn add(&mut self, spot: Spot) {
        let at = match spot.is_in_front {
            true => self.places.len(),
            false => 0,
        };
        self.places.insert(at, spot.place);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::credit::FREE;
    use crate::print::Scene;
    use crate::{arrange, made_up, Finish, Layout, Style};
    use image::codecs::webp::WebPDecoder;
    use image::DynamicImage;
    use std::io::Cursor;

    fn cutout(decoration: Decoration) -> Bird {
        let decoder = WebPDecoder::new(Cursor::new(decoration.file())).unwrap();
        decoration.cutout(DynamicImage::from_decoder(decoder).unwrap().into_rgba8())
    }

    #[test]
    fn every_decoration_has_an_origin() {
        for decoration in Decoration::ALL {
            let origin = decoration.origin();
            assert_eq!(origin.name, *decoration);
            assert!(FREE.contains(&origin.license), "{decoration:?}");
            assert!(origin.source.unwrap().starts_with("https://"));
            for text in [origin.title, origin.author] {
                assert!(!text.is_empty(), "{decoration:?}");
            }
            assert!(!origin.habitats.is_empty(), "{decoration:?}");
            // It stands below a small picture.
            let short = origin.short.map_or(0, |short| short.chars().count());
            assert!((1..=24).contains(&short), "{decoration:?}");
            assert!(origin.museum.is_some(), "{decoration:?}");
            let is_near = |side: f32| (-0.2..=1.2).contains(&side);
            assert!(origin.pivot.into_iter().all(is_near), "{decoration:?}");
        }
    }

    #[test]
    fn decorations_suit_the_birds_and_the_picture_behind_them() {
        let with = |habitat, pose| {
            let mut birds = made_up::birds(3);
            for bird in &mut birds {
                (bird.about.habitat, bird.about.pose) = (habitat, pose);
            }
            birds
        };
        let found = |birds: &[Bird], behind, seed| {
            let found = some(&Vec::from_iter(birds), behind, &[], seed);
            assert!((1..=4).contains(&found.len()), "{behind:?}: {found:?}");
            let in_sky = found.iter().filter(|one| one.is_in_sky()).count();
            assert!(in_sky < 2, "{found:?}");
            found
        };
        let forest = with(Some(Habitat::Forest), None);
        let swimming = with(None, Some(Pose::InWater));
        let unknown = with(None, None);
        for seed in 0..20 {
            let suits =
                |habitat: Habitat| move |one: &Decoration| one.origin().habitats.contains(&habitat);
            let in_forest = found(&forest, None, seed);
            assert_eq!(in_forest, found(&forest, None, seed));
            assert!(
                in_forest.iter().all(suits(Habitat::Forest)),
                "{in_forest:?}"
            );
            assert!(found(&swimming, None, seed)
                .iter()
                .all(suits(Habitat::OpenWater)));
            let at_night = found(&swimming, Some(Scenery::Night), seed);
            assert!(at_night.contains(&Decoration::Moon), "{at_night:?}");
            // With a kite, nothing else is in the sky. Something is added even if there are enough already.
            let kite = [Decoration::Kite];
            let beside = some(&Vec::from_iter(&forest), None, &kite, seed);
            assert_eq!(beside.len(), 2);
            assert!(!beside.iter().any(Decoration::is_in_sky), "{beside:?}");
            let many = &Decoration::ALL[..4];
            let one = some(&Vec::from_iter(&forest), None, many, seed);
            assert!(one.len() == 1 && !many.contains(&one[0]), "{one:?}");
            for no_ground in [Scenery::Sky, Scenery::Sunset] {
                let found = found(&forest, Some(no_ground), seed);
                assert!(!found.iter().any(|one| one.origin().site.is_low()));
            }
            let in_woods = found(&swimming, Some(Scenery::Woods), seed);
            assert!(!in_woods.iter().any(Decoration::is_in_sky), "{in_woods:?}");
            // One of four birds is no reason.
            let mut mixed = with(Some(Habitat::Shore), None);
            mixed.extend(forest.iter().take(1).cloned());
            let at_shore = found(&mixed, None, seed);
            assert!(at_shore.iter().all(suits(Habitat::Shore)), "{at_shore:?}");
            for scenery in Scenery::ALL {
                found(&unknown, Some(*scenery), seed);
                found(&forest, Some(*scenery), seed);
            }
        }
        let others = (0..20).map(|seed| found(&unknown, None, seed));
        let others = Vec::from_iter(others);
        assert!(others.iter().any(|other| *other != others[0]));
    }

    #[test]
    fn every_decoration_is_small() {
        let mut all = PREVIEWS.len();
        assert!(all < 110_000, "{all}");
        for decoration in Decoration::ALL {
            let file = decoration.file();
            all += file.len();
            let (width, height) = cutout(*decoration).pixels.dimensions();
            let long = width.max(height);
            assert!((600..=1700).contains(&long), "{decoration:?}: {long}");
            // Birds sit on the large ones, which fill a collage.
            let most = if long > 1200 { 400_000 } else { 270_000 };
            assert!(file.len() <= most, "{decoration:?}: {}", file.len());
        }
        assert!(all < 6_000_000, "{all}");
    }

    #[test]
    fn decorations_hide_at_most_the_feet_of_birds() {
        let count = 5;
        let mut birds = made_up::birds(count);
        let cutouts = Decoration::ALL.iter().copied().map(cutout);
        birds.extend(cutouts);
        for layout in [Layout::Packed, Layout::Class, Layout::Plate, Layout::FLOCK] {
            let style = Style::of(layout);
            let bare = arrange(&birds[..count], [900, 700], &style, &|_| true).unwrap();
            for (k, decoration) in Decoration::ALL.iter().enumerate() {
                let found = spot(*decoration, count + k, &birds, &bare, None);
                assert_eq!(found, spot(*decoration, count + k, &birds, &bare, None));
                let mut decorated = bare.clone();
                decorated.add(found);
                let at = if found.is_in_front { count } else { 0 };
                assert_eq!(decorated.places[at], found.place);
                if !found.is_in_front {
                    continue;
                }
                assert!(may_be_in_front(*decoration, &found.place, &birds, &bare));
                let (frame, outline) = (found.place.frame(), &birds[count + k].outline);
                for place in &bare.places {
                    let bird = &birds[place.bird];
                    let head = bird.head.map(|(center, _)| place.frame().to_canvas(center));
                    let distance = head.map(|head| outline.distance(frame.to_bird(head)));
                    let is_clear = distance.is_none_or(|distance| distance > 0.0);
                    assert!(
                        is_clear,
                        "{decoration:?} hides a head in {:?}",
                        style.layout
                    );
                }
            }
        }
    }

    #[test]
    fn decorations_change_nothing_about_birds_that_they_do_not_touch() {
        let finish = Finish::default();
        for count in [1, 3] {
            let mut birds = made_up::birds(count);
            let style = Style::of(Layout::FLOCK);
            let bare = arrange(&birds, [600, 400], &style, &|_| true).unwrap();
            let (plain, scene) = (bare.picture(&birds, &finish), Scene::of(&bare, &birds));
            let mut decorated = bare.clone();
            // All are larger than the birds, and stand beside the canvas.
            for (decoration, times) in [(Decoration::Pine, 4.0), (Decoration::Moon, 2.0)] {
                birds.push(cutout(decoration));
                let spot = spot(decoration, birds.len() - 1, &birds, &bare, None);
                for is_in_front in [false, true] {
                    let mut place = spot.place;
                    (place.at.x, place.size) = (-5000.0, times * bare.places[0].size);
                    decorated.add(Spot {
                        place,
                        is_in_front,
                        ..spot
                    });
                }
            }
            assert!(decorated.picture(&birds, &finish) == plain);
            let other = Scene::of(&decorated, &birds);
            assert_eq!((other.length, other.center), (scene.length, scene.center));
            assert_eq!((other.gaze, other.axis), (scene.gaze, scene.axis));
            assert!(other.pixels == scene.pixels);
        }
    }

    #[test]
    fn decorations_belong_somewhere() {
        let count = 3;
        let mut birds = made_up::birds(count);
        birds.extend(Decoration::ALL.iter().copied().map(cutout));
        let bare = arrange(
            &birds[..count],
            [900, 700],
            &Style::of(Layout::FLOCK),
            &|_| true,
        );
        let bare = bare.unwrap();
        for (k, decoration) in Decoration::ALL.iter().enumerate() {
            let bounds = spot(*decoration, count + k, &birds, &bare, None).place;
            let bounds = bounds.bounds(&birds[count + k]);
            let [width, height] = bare.size.map(|side| side as f32);
            let is_right = match decoration.origin().site {
                Site::Ground | Site::WaterEdge => bounds.bottom > 0.95 * height,
                Site::InWater => bounds.bottom > 0.8 * height && bounds.bottom < height,
                Site::Side if bounds.bottom > height => true,
                Site::Side | Site::Above => bounds.left < 0.0 || bounds.right > width,
                Site::Sky => bounds.top > 0.0 && bounds.center().y < 0.5 * height,
                Site::Anywhere => bounds.top > 0.0 && bounds.bottom < height,
            };
            assert!(is_right, "{decoration:?}: {bounds:?}");
        }
        // Where there is no sky, somebody who wants the moon still gets it.
        let moon = count + Decoration::Moon as usize;
        for horizon in [300.0, 5.0] {
            let found = spot(Decoration::Moon, moon, &birds, &bare, Some(horizon));
            let is_in_sky = found.place.bounds(&birds[moon]).bottom <= horizon;
            assert_eq!((is_in_sky, found.has_room), (horizon > 5.0, horizon > 5.0));
        }
    }
}
