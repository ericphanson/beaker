//! One line for each ink that starts at the center and winds around it until the picture is full.

use std::f32::consts::TAU;

use rayon::prelude::*;

use super::color::Palette;
use super::field::Levels;
use super::halftone::farthest;
use super::press::Table;
use super::{covered, overprinted, Line, Print, Printed, Scene, WARM_WHITE};
use crate::geometry::{median, Point};

/// The distance from one turn to the next, as a fraction of the breadth, for one ink and for several.
const PITCH: [f32; 2] = [0.0067, 0.0083];
/// The fraction of the pitch that the line covers on a bird, at least and at most.
const COVER: [f32; 2] = [0.05, 0.9];
/// The same around the birds: light or heavy, whichever sets off the birds better.
const AROUND: [f32; 2] = [0.11, 0.30];
/// The inks of a spiral with several do not all fill the background, only the lightest.
const FAINT: f32 = 0.02;
const STRENGTH: f32 = 0.6;

pub(super) fn print(scene: &Scene, print: &Print) -> Printed {
    let paper = print.paper.unwrap_or(WARM_WHITE);
    let pixels = scene.prepared([0; 3], 0.8);
    let palette = Palette::of(&pixels);
    // One line shows one bird, but birds of many colors need more. Only a single bird has a gaze here.
    let usual = if scene.gaze.is_some() { 1 } else { 3 };
    let inks = print.inks(&palette, paper, usual);
    let table = Table::of_inks(&inks, paper, &palette, STRENGTH);
    let levels = Levels::new(&pixels);
    let size = [pixels.width(), pixels.height()];
    let pitch = PITCH[usize::from(inks.len() > 1)] * scene.fineness() * print.coarseness;
    let around = around(scene, &levels, &table, inks.len());
    let line = |k: usize| {
        let ground = if k + 1 == inks.len() { around } else { FAINT };
        let start = TAU * k as f32 / inks.len() as f32;
        let cover = |at: Point| {
            let sample = levels.sample(at, 0.8 * pitch);
            let alpha = sample[3];
            let [least, most] = COVER;
            let own = (table.amounts(sample)[k] * alpha).clamp(least * alpha, most);
            own + ground * (1.0 - alpha)
        };
        Line {
            color: inks[k],
            points: wound(scene, pitch, start, cover),
        }
    };
    let lines = Vec::from_par_iter((0..inks.len()).into_par_iter().map(line));
    let plates = lines.par_iter();
    let plates = plates.map(|line| (covered(&line.points, size, true), line.color));
    let picture = overprinted(&Vec::from_par_iter(plates), paper, size, 0.3, print.seed);
    Printed {
        picture,
        technique: print.technique,
        paper,
        inks,
        lines,
    }
}

/// A spiral around the center of the scene, in steps of a pixel. At the corners it goes on outside. `cover` is the fraction of the pitch that
/// the line should cover at a point.
fn wound(scene: &Scene, pitch: f32, start: f32, cover: impl Fn(Point) -> f32) -> Vec<(Point, f32)> {
    let size = Point::new(scene.pixels.width() as f32, scene.pixels.height() as f32);
    let end = farthest(scene.center, size) + pitch;
    let each = pitch / TAU;
    // A quarter of a turn from the center, where the line is not too narrow.
    let mut angle = TAU / 4.0;
    let mut points = Vec::new();
    while each * angle < end {
        let radius = each * angle;
        let (sin, cos) = libm::sincosf((angle + start) % TAU);
        let at = scene.center + Point::new(cos, sin) * radius;
        points.push((at, 0.5 * pitch * cover(at)));
        angle += 1.0 / (radius * radius + each * each).sqrt();
    }
    points
}

/// How much the line covers around the birds.
fn around(scene: &Scene, levels: &Levels, table: &Table, inks: usize) -> f32 {
    let step = (scene.breadth() / 300.0).max(1.0) as u32;
    let darkest = |(_, at): (_, Point)| {
        let amounts = table.amounts(levels.sample(at, 4.0));
        amounts[..inks].iter().copied().fold(0.0, f32::max)
    };
    let rim = Vec::from_iter(scene.rim(step).map(darkest));
    // What counts is the part of the outline that stands out least, but not a few odd pixels.
    let apart = |around: f32| {
        let mut apart = Vec::from_iter(rim.iter().map(|cover| (cover - around).abs()));
        apart.sort_by(f32::total_cmp);
        apart.truncate((0.6 * apart.len() as f32) as usize + 1);
        median(apart).unwrap_or(0.0)
    };
    let [light, heavy] = AROUND;
    if apart(heavy) > apart(light) {
        heavy
    } else {
        light
    }
}
