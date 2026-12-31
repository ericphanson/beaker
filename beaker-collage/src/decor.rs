//! Plants, a kite and other things around the birds.
//!
//! [`Decoration`] is a small selection from old paintings and prints, cut out like the birds. As for the pictures in
//! [`backdrop`](crate::backdrop), the program that uses them decodes the files. The cutout of a decoration is a
//! [`Bird`] without a head, so everything that places, turns and draws birds also works for decorations: a program adds
//! the cutouts after its birds, and their places to those of an [`Arrangement`].

use std::sync::LazyLock;

use image::RgbaImage;
use serde::{Deserialize, Serialize};

use crate::backdrop::pictures;
use crate::bird::{About, Bird};
use crate::geometry::{median, Point};
use crate::place::Place;
use crate::pose::Habitat;
use crate::Arrangement;

pictures![
    /// Something to put around the birds that comes with beaker.
    Decoration in "decorations":
    Lilies "lilies",
    Reeds "reeds",
    Marigold "marigold",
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
    Larch "larch",
    Jessamine "jessamine",
    Winterberry "winterberry",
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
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

/// How a decoration moves in a scene, around its [pivot](Origin::pivot).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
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
#[derive(Debug, Clone, Deserialize)]
pub struct Origin {
    pub name: Decoration,
    /// The painting or print from which it was cut out.
    pub title: String,
    pub author: String,
    pub year: String,
    pub license: String,
    /// The page of the museum.
    pub source: String,
    /// Birds of these habitats have it around them.
    pub habitats: Vec<Habitat>,
    pub site: Site,
    /// The real height of what the picture shows, in meters. `None` if it can be of any size.
    pub height: Option<f32>,
    pub motion: Motion,
    /// The point where it is attached or held, as fractions of the width and the height of the picture.
    pub pivot: [f32; 2],
}

impl Decoration {
    pub fn origin(self) -> &'static Origin {
        static ORIGINS: LazyLock<Vec<Origin>> = LazyLock::new(|| {
            let text = include_str!("../decorations/decorations.json");
            serde_json::from_str(text).expect("the file is part of beaker")
        });
        &ORIGINS[self as usize]
    }

    /// The decoded picture as something to place and draw like a bird.
    pub fn cutout(self, picture: RgbaImage) -> Bird {
        let cutout = Bird::new(picture, About::default());
        let mut cutout = cutout.expect("a decoration can be seen");
        cutout.is_decoration = true;
        cutout
    }
}

/// Where a decoration is, and whether it is in front of the birds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spot {
    pub place: Place,
    pub is_in_front: bool,
}

/// Cells along the longer side of the canvas.
const CELLS: f32 = 90.0;
/// How far from a face a decoration in front stays, in units of the bird.
const AWAY: f32 = 0.12;
/// The lowest part of a bird, in front of which a decoration may be.
const FEET: f32 = 0.2;
/// The sizes to try, from the one that suits best. Smaller ones find more room.
const SIZES: [f32; 5] = [1.0, 0.85, 0.7, 0.55, 0.42];
/// How much of what can be seen of a decoration may be in front of a body, because of rounding.
const TOUCHED: f32 = 0.02;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Cell {
    Free,
    Feet,
    Taken,
}

/// Which parts of the canvas are free.
struct Room {
    size: Point,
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
        let places = Vec::from_iter(arrangement.places.iter().map(|place| {
            let bird = &birds[place.bird];
            let bounds = place.bounds(bird);
            let feet = bounds.bottom - FEET * bounds.size().y;
            (bird, place.frame(), feet)
        }));
        let cell = |k: usize| {
            let at = Point::new((k % columns) as f32 + 0.5, (k / columns) as f32 + 0.5) * each;
            let mut found = Cell::Free;
            for (bird, frame, feet) in &places {
                let p = frame.to_bird(at);
                let is_on = bird.outline.distance(p) < 0.0;
                if bird.is_near_face(p, AWAY) || is_on && (bird.is_decoration || at.y < *feet) {
                    return Cell::Taken;
                }
                if is_on {
                    found = Cell::Feet;
                }
            }
            found
        };
        let others = arrangement.places.iter();
        let others = others.filter(|place| birds[place.bird].is_decoration);
        Self {
            size: Point::new(size[0], size[1]),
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
        let steps = |from: f32, to: f32| {
            (from / self.each).floor() as i32..=(to / self.each).ceil() as i32
        };
        let rows = steps(bounds.top, bounds.bottom);
        let across = steps(bounds.left, bounds.right);
        let all = rows.flat_map(|y| across.clone().map(move |x| Point::new(x as f32, y as f32)));
        all.map(|p| p * self.each)
            .filter(|p| cutout.outline.distance(frame.to_bird(*p)) < 0.0)
            .collect()
    }

    /// How much of the points is outside of the canvas, on a free part, on feet, and on the rest of birds.
    fn shares(&self, points: &[Point], at: Point) -> [f32; 4] {
        let mut counts = [0.0; 4];
        for p in points {
            let p = (*p + at) / self.each;
            let is_inside = p.x >= 0.0 && p.y >= 0.0 && p.x < self.columns as f32;
            let cell = self.cells.get(p.y as usize * self.columns + p.x as usize);
            counts[match cell.filter(|_| is_inside) {
                None => 0,
                Some(Cell::Free) => 1,
                Some(Cell::Feet) => 2,
                Some(Cell::Taken) => 3,
            }] += 1.0;
        }
        counts.map(|count| count / points.len().max(1) as f32)
    }

    /// How well a decoration suits a place. `None` if it would hide more than the feet of birds, or if too little could be seen
    /// of it.
    fn score(&self, site: Site, points: &[Point], middle: Point, is_in_front: bool) -> Option<f32> {
        let [outside, free, feet, taken] = self.shares(points, middle);
        let is_free = matches!(site, Site::Sky | Site::Anywhere | Site::InWater);
        let seen = if is_in_front {
            if matches!(site, Site::Sky | Site::Side | Site::Above) || taken > TOUCHED || feet == 0.0 {
                return None;
            }
            // Birds that stood in grass or water have no feet, and something in front of them hides that.
            free + 1.3 * feet
        } else {
            free
        };
        let [least, most_outside] = if is_free { [0.9, 0.05] } else { [0.5, 0.17] };
        if seen < least || outside > most_outside {
            return None;
        }
        // Rather at the sides, so that the birds stay in the middle, and away from other decorations.
        let aside = (2.0 * middle.x / self.size.x - 1.0).abs().min(1.0);
        let near = self.others.iter().map(|other| (*other - middle).length());
        let near = near.fold(f32::INFINITY, f32::min) / (0.6 * self.size.x.max(self.size.y));
        Some(seen * seen * (0.8 + 0.2 * aside) * near.min(1.0).sqrt())
    }
}

/// Finds a place for a decoration where it belongs and where there is room. It hides at most the feet of birds. `cutout` is
/// its position in `birds`, which also has the birds and other decorations of the arrangement.
pub fn spot(decoration: Decoration, cutout: usize, birds: &[Bird], arrangement: &Arrangement) -> Spot {
    let Origin {
        site,
        height,
        pivot,
        ..
    } = *decoration.origin();
    let bird = &birds[cutout];
    let room = Room::new(arrangement, birds);
    let short = room.size.x.min(room.size.y);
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
    let largest = (high * short * with_birds / down).min(0.45 * room.size.x / across);
    let pivot = bird.to_units(Point::new(pivot[0] * across, pivot[1] * down));

    let mut best: Option<(f32, Spot)> = None;
    for smaller in SIZES {
        let scale = largest * smaller;
        for (turn, at) in anchors(site, room.size, OVER * scale * down) {
            for is_mirrored in [false, true] {
                let place = Place {
                    turn: if is_mirrored { -turn } else { turn },
                    is_mirrored,
                    ..Place::new(cutout, Point::default(), scale * bird.unit)
                };
                let held = place.frame().to_canvas(pivot);
                let points = room.points(bird, &place);
                for at in &at {
                    let x = if is_mirrored { room.size.x - at.x } else { at.x };
                    let at = Point::new(x, at.y) - held;
                    for is_in_front in [false, true] {
                        let score = room.score(site, &points, at, is_in_front);
                        let score = score.map(|score| score * libm::powf(smaller, 0.7));
                        if score > best.map(|(score, _)| score) {
                            let place = Place { at, ..place };
                            best = score.map(|score| (score, Spot { place, is_in_front }));
                        }
                    }
                }
            }
        }
    }
    // Without room, a person has to find a place.
    let anywhere = Spot {
        place: Place::new(cutout, room.size / 2.0, 0.5 * largest * bird.unit),
        is_in_front: false,
    };
    best.map_or(anywhere, |(_, spot)| spot)
}

/// How far a plant or a branch that is cut off reaches over the edge of the canvas, as a fraction of its height.
const OVER: f32 = 0.06;

/// Where the pivot of a decoration can be, for each turn. The mirror images are also possible.
fn anchors(site: Site, size: Point, over: f32) -> Vec<(f32, Vec<Point>)> {
    let some = |count: i32, from: f32, to: f32| {
        (0..=count).map(move |k| from + (to - from) * k as f32 / count as f32)
    };
    let across = |part: f32| some(16, 0.0, part * size.x);
    let below = |x: f32| Point::new(x, size.y + over);
    match site {
        Site::Ground | Site::WaterEdge => vec![(0.0, across(1.0).map(below).collect())],
        Site::InWater | Site::Sky | Site::Anywhere => {
            let [from, to] = match site {
                Site::InWater => [0.84, 0.96],
                Site::Sky => [0.0, 0.75],
                _ => [0.0, 1.0],
            };
            let down = some(12, from * size.y, to * size.y);
            let all = down.flat_map(|y| across(1.0).map(move |x| Point::new(x, y)));
            vec![(0.0, all.collect())]
        }
        Site::Above => {
            let down = some(4, -over, 0.2 * size.y);
            vec![(0.0, down.map(|y| Point::new(size.x + over, y)).collect())]
        }
        Site::Side => {
            let up = some(10, 0.3 * size.y, size.y).map(|y| Point::new(-over, y));
            vec![(50.0, up.collect()), (10.0, across(0.3).map(below).collect())]
        }
    }
}

impl Arrangement {
    /// Adds a decoration behind or in front of the birds.
    pub fn add(&mut self, spot: Spot) {
        let at = if spot.is_in_front { self.places.len() } else { 0 };
        self.places.insert(at, spot.place);
    }
}
