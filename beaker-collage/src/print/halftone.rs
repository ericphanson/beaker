//! Dots of a few inks.
//!
//! The dots of each ink stand on a grid of its own. It is bent around the center of the scene, so that the
//! dots grow with the distance from there: a point of a square grid at a distance r and an angle t goes to
//! the distance r² and the angle 2t. Since a square grid looks the same after half a turn, the bent grid
//! closes without a seam.

use std::f32::consts::{PI, TAU};

use rayon::prelude::*;

use super::color::{lab, Palette};
use super::field::Levels;
use super::press::Table;
use super::{covered, overprinted, Print, Printed, Scene, WARM_WHITE};
use crate::geometry::{Dice, Point};

/// The distance between dots at the usual coarseness, halfway to the farthest corner, as a fraction of the
/// [fineness](Scene::fineness).
const CELL: f32 = 0.0095;
/// Closer than this, dots cannot be told apart, so the grid is straight around the center.
const LEAST: f32 = 0.0009;
/// The angles of the grids, from the darkest ink to the lightest. The eye notices a grid least at 45
/// degrees.
const SCREENS: [f32; 4] = [45.0, 75.0, 15.0, 0.0];
/// How far the plates are out of register.
const OFF: f32 = 0.0015;
/// Birds with more than this fraction of nearly white outline need a background in a solid ink.
const PALE: f32 = 0.25;
/// The lightness of the ink that makes the best background for them.
const GROUND: f32 = 0.75;
/// Dots that cover less than this are left out.
const FAINTEST: f32 = 0.035;
const STRENGTH: f32 = 0.5;

pub(super) fn print(scene: &Scene, print: &Print) -> Printed {
    let paper = print.paper.unwrap_or(WARM_WHITE);
    let pixels = scene.prepared([0; 3], 0.5);
    let palette = Palette::of(&pixels);
    let inks = print.inks(&palette, paper, 3);
    let table = Table::of_inks(&inks, paper, &palette, STRENGTH);
    let distance = |ink: &[u8; 3]| (lab(*ink)[0] - GROUND).abs();
    // A person who chose the paper wants to see it.
    let needs_ground = print.paper.is_none() && scene.pale_rim() > PALE;
    let ground = (0..inks.len()).min_by(|a, b| distance(&inks[*a]).total_cmp(&distance(&inks[*b])));
    let ground = ground.filter(|_| needs_ground);

    let levels = Levels::new(&pixels);
    let breadth = scene.breadth();
    let size = [pixels.width(), pixels.height()];
    let grid = Grid::new(scene, CELL * scene.fineness() * print.coarseness);
    let mut dice = Dice::new(print.seed);
    let plates = Vec::from_iter(inks.iter().enumerate().map(|(k, ink)| {
        // The darkest ink, which shows the outlines, is almost where it should be.
        let off = if k == 0 { 0.25 } else { 1.0 } * OFF * breadth;
        let shift = Point::toward(dice.between(0.0, 360.0)) * off;
        (k, *ink, shift)
    }));
    let plate = |(k, ink, shift): (usize, [u8; 3], Point)| {
        let mut spots = Vec::new();
        for (at, side) in grid.cells(SCREENS[k]) {
            let sample = levels.sample(at, 0.8 * side);
            let alpha = sample[3];
            let around = if ground == Some(k) { 1.0 - alpha } else { 0.0 };
            let amount = table.amounts(sample)[k] * alpha + around;
            if amount > FAINTEST {
                spots.push((at + shift, radius(amount) * side));
            }
        }
        (covered(&spots, size, false), ink)
    };
    let plates = Vec::from_par_iter(plates.into_par_iter().map(plate));
    Printed {
        picture: overprinted(&plates, paper, size, 0.5, print.seed),
        technique: print.technique,
        paper: ground.map_or(paper, |ground| inks[ground]),
        inks,
        lines: Vec::new(),
    }
}

/// The radius of a round dot that covers this fraction of its cell, in sides of the cell.
fn radius(amount: f32) -> f32 {
    /// Dots with a larger radius touch their neighbors.
    const HALF: f32 = 0.5;
    if amount <= PI * HALF * HALF {
        return (amount / PI).sqrt();
    }
    let area = |r: f32| {
        let beyond = r * r * libm::acosf(HALF / r) - HALF * (r * r - HALF * HALF).sqrt();
        PI * r * r - 4.0 * beyond
    };
    let (mut low, mut high) = (HALF, std::f32::consts::FRAC_1_SQRT_2);
    for _ in 0..12 {
        let middle = (low + high) / 2.0;
        if area(middle) < amount {
            low = middle;
        } else {
            high = middle;
        }
    }
    high
}

/// The bent grid.
struct Grid {
    center: Point,
    size: Point,
    /// The distance between points of the square grid before it is bent.
    step: f32,
    least: f32,
}

impl Grid {
    fn new(scene: &Scene, cell: f32) -> Self {
        let size = Point::new(scene.pixels.width() as f32, scene.pixels.height() as f32);
        // The distance from the center at which dots have the usual size.
        let far = 0.5 * farthest(scene.center, size);
        Self {
            center: scene.center,
            size,
            step: 0.5 * cell / far.sqrt(),
            least: (LEAST * scene.breadth()).max(1.5),
        }
    }

    /// Centers and sides of all cells on the picture, for a grid that is turned by some degrees.
    fn cells(&self, angle: f32) -> Vec<(Point, f32)> {
        let Self {
            center,
            size,
            step,
            least,
        } = *self;
        let (across, down) = (Point::toward(angle), Point::toward(angle + 90.0));
        let mut cells = Vec::new();
        // The side of a cell is 2 * step * the root of its distance from the center.
        let hole = (least / (2.0 * step)) * (least / (2.0 * step));
        let count = (hole / least) as i32;
        for y in -count..=count {
            for x in -count..=count {
                let at = across * (x as f32 * least) + down * (y as f32 * least);
                if at.length() < hole {
                    cells.push((center + at, least));
                }
            }
        }
        let reach = farthest(center, size).sqrt() / step + 1.0;
        let count = reach.ceil() as i32;
        let is_near = |at: Point, side: f32| {
            let is_in = |at: f32, end: f32| at > -side && at < end + side;
            is_in(at.x, size.x) && is_in(at.y, size.y)
        };
        for y in -count..=count {
            for x in -count..=count {
                let at = across * (x as f32 + 0.5) + down * (y as f32 + 0.5);
                let radius = at.length();
                // Half of the grid is enough. An odd angle keeps points off the seam.
                let turned = (libm::atan2f(at.y, at.x) + TAU + 0.7391) % TAU;
                if radius > reach || turned >= PI {
                    continue;
                }
                let far = (radius * step) * (radius * step);
                let side = 2.0 * step * far.sqrt();
                let at = center + Point::toward(2.0 * turned.to_degrees()) * far;
                if side >= least && is_near(at, side) {
                    cells.push((at, side));
                }
            }
        }
        cells
    }
}

/// The distance to the farthest corner.
pub(super) fn farthest(center: Point, size: Point) -> f32 {
    let corners = [(0.0, 0.0), (size.x, 0.0), (0.0, size.y), (size.x, size.y)];
    let distance = |(x, y)| (Point::new(x, y) - center).length();
    corners.map(distance).into_iter().fold(0.0, f32::max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::RgbaImage;

    #[test]
    fn a_dot_covers_what_it_should() {
        for amount in [0.1, 0.5, 0.78, 0.9, 1.0] {
            let radius = radius(amount);
            let side = 400;
            let is_in = |k: i32| {
                let at = Point::new((k % side) as f32, (k / side) as f32) / side as f32;
                (at - Point::new(0.5, 0.5)).length() < radius
            };
            let covered = (0..side * side).filter(|k| is_in(*k)).count();
            let covered = covered as f32 / (side * side) as f32;
            assert!((covered - amount).abs() < 0.01, "{amount}: {covered}");
        }
    }

    #[test]
    fn cells_cover_the_picture_once() {
        let scene = Scene::new(RgbaImage::new(900, 600), Point::new(300.0, 200.0));
        let grid = Grid::new(&scene, 9.0);
        for angle in SCREENS {
            let cells = grid.cells(angle);
            let on_picture = cells
                .iter()
                .filter(|(at, _)| (0.0..900.0).contains(&at.x) && (0.0..600.0).contains(&at.y));
            let area: f32 = on_picture.map(|(_, side)| side * side).sum();
            assert!((area / 540_000.0 - 1.0).abs() < 0.02, "{angle}: {area}");
        }
    }
}
