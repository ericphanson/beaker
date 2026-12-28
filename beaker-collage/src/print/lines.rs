//! One unbroken line for each color, none of which crosses itself.
//!
//! The lines are opaque, so one sees them and the paper between them, mixed by the area that each covers.
//! From this follows how much of each line every part of the birds needs. Dots are spread in that density
//! ([`dots`]), and the line is the shortest path through them that can be found ([`path`]).

mod dots;
mod path;

use anyhow::{ensure, Result};
use rayon::prelude::*;

use self::dots::Dots;
use self::path::{crossings, Mask, Path};
use super::color::{best, chroma, grounds, lab, lab_of_light, light, rgb, squared_distance};
use super::color::{Lab, Palette};
use super::field::{field, strengthen, Field};
use super::press::{Amounts, Grid, Mixer, Table, MOST};
use super::scene::Pupil;
use super::{covered, filled, is_dark, Inks, Line, Print, Printed, Progress, Scene};
use crate::geometry::Point;

/// The breadth of the picture in units for finding the lines. If the birds are shorter than [`LONG`] in these
/// units, it is larger, up to [`BROAD`].
const BREADTH: f32 = 900.0;
const LONG: f32 = 360.0;
const BROAD: f32 = 2000.0;
/// The width of a line, in units.
const PEN: f32 = 2.6;
/// The smallest radius of a pupil into which a line can wind, in widths of the line. A head whose pupil
/// would be smaller than half a line has no room for one.
const LEAST_PUPIL: f32 = 1.3;
/// With fewer turns, a spiral looks like a hook, so smaller pupils are enlarged to this radius if the eye has room for it.
const CLEAR_PUPIL: f32 = 2.2;
/// The most of the paper that lines may cover, so that they stay lines.
const COVER: f32 = 0.56;
/// How much of each side of a corner is replaced by a curve.
const ROUND: f32 = 0.45;

/// Lines on paper.
struct Threads {
    lines: Vec<[f32; 3]>,
    paper: [f32; 3],
}

impl Threads {
    fn new(lines: &[[u8; 3]], paper: [u8; 3]) -> Self {
        Self {
            lines: Vec::from_iter(lines.iter().map(|line| light(*line))),
            paper: light(paper),
        }
    }
}

impl Mixer for Threads {
    fn count(&self) -> usize {
        self.lines.len()
    }

    fn mixed(&self, amounts: &Amounts) -> Lab {
        let bare = 1.0 - amounts.iter().sum::<f32>();
        let mut sum = self.paper.map(|light| bare * light);
        for (line, amount) in self.lines.iter().zip(amounts) {
            for (sum, light) in sum.iter_mut().zip(line) {
                *sum += amount * light;
            }
        }
        lab_of_light(sum)
    }

    fn error(&self, printed: Lab, wanted: Lab) -> f32 {
        let [l, a, b] = [0, 1, 2].map(|k| (printed[k] - wanted[k]) * (printed[k] - wanted[k]));
        0.7 * l + 2.4 * (a + b)
    }

    fn price(&self) -> f32 {
        0.004
    }

    fn most(&self) -> f32 {
        COVER
    }
}

/// The tones of the birds, spread so that their darkest part needs all of the dark line and their lightest
/// all of the light one, in stronger colors.
fn spread(palette: &Palette) -> impl Fn(Lab) -> Lab + Sync {
    const TONES: [f32; 2] = [0.27, 0.92];
    let (low, range) = (palette.low, f32::max(palette.high - palette.low, 0.2));
    move |color: Lab| {
        let [lightness, a, b] = color;
        let tone = ((lightness - low) / range).clamp(0.0, 1.0);
        let [dark, light] = TONES;
        let wide = dark + (light - dark) * tone;
        let vivid = 0.5 * f32::max(chroma(color) - 0.04, 0.0);
        [0.35 * lightness + 0.65 * wide + vivid, 1.45 * a, 1.45 * b]
    }
}

/// Colors for the lines, from light to dark, and how far the drawing stays from the birds.
fn chosen(palette: &Palette, paper: [u8; 3], count: Option<usize>) -> (Vec<[u8; 3]>, f32) {
    /// Colors of the birds that are looked at.
    const COLORS: usize = 48;
    /// Without a given number there are three lines, and a fourth if the error is less than this part of that
    /// with three.
    const WORTH: f32 = 0.8;
    /// Lines whose colors are closer than this are hard to tell apart.
    const ALIKE: f32 = 0.13;
    let groups = palette.groups(8).into_iter();
    let groups = Vec::from_iter(
        groups
            .filter(|(_, share)| *share > 0.003)
            .map(|(color, _)| color),
    );
    let by_lightness = |a: &&Lab, b: &&Lab| a[0].total_cmp(&b[0]);
    let darkest = groups
        .iter()
        .min_by(by_lightness)
        .copied()
        .unwrap_or([0.0; 3]);
    let lightest = groups
        .iter()
        .max_by(by_lightness)
        .copied()
        .unwrap_or([1.0; 3]);
    let dark = rgb([0.17, 0.5 * darkest[1], 0.5 * darkest[2]]);
    let white = rgb([0.975, 0.25 * lightest[1], 0.25 * lightest[2]]);
    let colorful = groups.iter().filter(|color| chroma(**color) > 0.018);
    let vivid = colorful.flat_map(|color| {
        let times = (1.8 * chroma(*color)).clamp(0.07, 0.2) / chroma(*color);
        [0.0, 0.12].map(|more| {
            let lightness = (color[0] + more).clamp(0.42, 0.82);
            rgb([lightness, times * color[1], times * color[2]])
        })
    });
    let vivid = Vec::from_iter(vivid);

    let tone = spread(palette);
    let shades = &palette.shades[..palette.shades.len().min(COLORS)];
    let weight = f32::max(shades.iter().map(|shade| shade.weight).sum(), 1e-6);
    let error = |lines: &[[u8; 3]]| {
        let threads = Threads::new(lines, paper);
        let grid = Grid::new(&threads, if lines.len() > 3 { 4 } else { 6 }, COVER);
        let of_shade = |shade: &super::color::Shade| {
            shade.weight * grid.nearest(&threads, tone(shade.color)).1
        };
        let mut sum: f32 = shades.iter().map(of_shade).sum();
        for (k, one) in lines.iter().enumerate() {
            for two in &lines[..k] {
                let apart = squared_distance(lab(*one), lab(*two)).sqrt();
                sum += 0.3 * f32::max(ALIKE - apart, 0.0);
            }
        }
        sum
    };
    let best = |sets: Vec<Vec<[u8; 3]>>| {
        let errors = sets.into_iter().map(|lines| (error(&lines), lines));
        errors.min_by(|a, b| a.0.total_cmp(&b.0))
    };
    let mut found = match count {
        Some(1) => vec![if palette.mean < lab(paper)[0] {
            dark
        } else {
            white
        }],
        Some(2) => {
            let with = vivid
                .iter()
                .flat_map(|color| [vec![*color, dark], vec![*color, white]]);
            let sets = std::iter::once(vec![white, dark]).chain(with).collect();
            best(sets).map(|(_, lines)| lines).unwrap_or_default()
        }
        _ => vec![white, dark],
    };
    let mut least = f32::INFINITY;
    while found.len() < count.unwrap_or(MOST).min(MOST) {
        let with = |color: &[u8; 3]| [&found[..], &[*color]].concat();
        let Some((error, lines)) = best(vivid.iter().map(with).collect()) else {
            break;
        };
        if count.is_none() && found.len() > 2 && error > WORTH * least {
            break;
        }
        (least, found) = (error, lines);
    }
    let error = error(&found) / weight;
    found.sort_by(|a, b| lab(*b)[0].total_cmp(&lab(*a)[0]));
    (found, error)
}

/// About half of the paper shows between the lines. So it must not only set off the birds, but also mix with
/// the lines to the colors of the birds.
fn paper(palette: &Palette, scene: &Scene) -> [u8; 3] {
    /// If the drawing stays farther than this from the birds, a night sky is better.
    const FAR: f32 = 0.035;
    let grounds = grounds(palette, scene.surroundings);
    let best = best(&grounds);
    let [.., night] = grounds;
    let (_, error) = chosen(palette, best.color, Some(3));
    if error > FAR && night.stands > 0.4 {
        night.color
    } else {
        best.color
    }
}

pub(super) fn print(scene: &Scene, print: &Print, progress: Progress) -> Result<Printed> {
    let size: [u32; 2] = scene.pixels.dimensions().into();
    let breadth = LONG * scene.breadth() / scene.length.max(1.0);
    let scale = breadth.clamp(BREADTH, BROAD) / scene.breadth();
    // The wires come after the paper, on which their color depends.
    let mut small = scene.scaled(scale);
    let palette = {
        let mut pixels = small.pixels.clone();
        strengthen(&mut pixels, 0.8, 0.03 * small.length);
        Palette::of(&pixels)
    };
    let paper = print.paper.unwrap_or_else(|| paper(&palette, scene));
    let mut inks = match &print.inks {
        Inks::Auto => chosen(&palette, paper, None).0,
        Inks::Count(count) => chosen(&palette, paper, Some((*count).clamp(1, MOST))).0,
        Inks::These(inks) => inks.clone(),
    };
    inks.sort_by(|a, b| lab(*b)[0].total_cmp(&lab(*a)[0]));
    let wires = if is_dark(paper) { [255; 3] } else { [0; 3] };
    let pen = PEN * print.coarseness;
    let pupils = small.pupils();
    let pupils = pupils.filter(|pupil| pupil.radius > 0.5 * pen);
    let pupils = Vec::from_iter(pupils.map(|pupil| Wound::new(&pupil, pen)));
    small.pixels = small.prepared(wires, 0.8);

    let threads = Threads::new(&inks, paper);
    let steps = if inks.len() > 3 { 6 } else { 9 };
    let grid = Grid::new(&threads, steps, COVER);
    let table = Table::new(&threads, &grid, &[0.06, 0.03, 0.015], spread(&palette));
    let mask = Mask::new(&small.pixels);

    let drawing = |color: [u8; 3], path: &[[f64; 2]]| {
        let point =
            |[x, y]: &[f64; 2]| (Point::new(*x as f32, *y as f32) / scale, 0.5 * pen / scale);
        Line {
            color,
            points: path.iter().map(point).collect(),
        }
    };
    let line = |(k, color): (usize, &[u8; 3])| -> Result<Line> {
        let amount = field(&small.pixels, |[r, g, b, alpha]| {
            // Soft edges and shadows are not worth a line.
            if alpha < 102 {
                return 0.0;
            }
            let [r, g, b] = light([r, g, b]);
            table.amounts([r, g, b, 1.0])[k] * f32::from(alpha) / 255.0
        });
        // The darkest line also draws the pupils.
        let is_last = k + 1 == inks.len();
        let tell = |done: f32, path: &[[f64; 2]]| {
            let line = drawing(*color, path);
            ensure!(progress(0.9 * done, Some((k, &line))), "stopped");
            Ok(())
        };
        let seed = print.seed.wrapping_mul(MOST as u64) + k as u64;
        let path = solved(&small, amount, &mask, pen, &pupils, is_last, seed, &tell)?;
        Ok(drawing(*color, &path))
    };
    let lines = inks.par_iter().enumerate().map(line);
    let lines = lines.collect::<Result<Vec<_>>>()?;

    let mut picture = filled(paper, size);
    let plates = lines
        .par_iter()
        .map(|line| covered(&rounded(&line.points), size, true));
    for (plate, color) in Vec::from_par_iter(plates).iter().zip(&inks) {
        let bytes: &mut [u8] = &mut picture;
        let pixels = bytes.par_chunks_exact_mut(3).zip(plate);
        pixels
            .filter(|(_, cover)| **cover > 0.0)
            .for_each(|(pixel, cover)| {
                for (value, color) in pixel.iter_mut().zip(color) {
                    let old = f32::from(*value);
                    *value = (old + (f32::from(*color) - old) * cover).round() as u8;
                }
            });
    }
    Ok(Printed {
        picture,
        technique: print.technique,
        paper,
        inks,
        lines,
    })
}

/// The points between which corners are replaced by curves: for each point of a line, where the curve starts
/// and ends.
pub(super) fn corners(points: &[(Point, f32)]) -> impl Iterator<Item = [Point; 3]> + '_ {
    points.windows(3).map(|corner| {
        let [before, at, after] = [0, 1, 2].map(|k| corner[k].0);
        [at + (before - at) * ROUND, at, at + (after - at) * ROUND]
    })
}

/// Steps of about a pixel along a line with rounded corners.
fn rounded(points: &[(Point, f32)]) -> Vec<(Point, f32)> {
    let (Some((first, radius)), Some((last, _))) = (points.first(), points.last()) else {
        return Vec::new();
    };
    let mut spots = Vec::new();
    let mut now = *first;
    let mut straight = |from: Point, to: Point| {
        let steps = (to - from).length().ceil().max(1.0);
        spots.extend((0..steps as i32).map(|k| (from + (to - from) * (k as f32 / steps), *radius)));
    };
    for [start, corner, end] in corners(points) {
        straight(now, start);
        let steps = ((corner - start).length() + (end - corner).length())
            .ceil()
            .max(1.0);
        let on_curve = |k: i32| {
            let part = k as f32 / steps;
            let (one, two) = (
                start + (corner - start) * part,
                corner + (end - corner) * part,
            );
            one + (two - one) * part
        };
        let mut from = start;
        for k in 1..=steps as i32 {
            let to = on_curve(k);
            straight(from, to);
            from = to;
        }
        now = end;
    }
    straight(now, *last);
    spots
}

/// A pupil that the dark line draws: it winds into it and out again beside itself.
struct Wound {
    at: [f64; 2],
    radius: f64,
    /// The radius of the empty space.
    clear: f64,
}

impl Wound {
    fn new(pupil: &Pupil, pen: f32) -> Self {
        let clear = pupil.radius.max(pupil.most.min(CLEAR_PUPIL * pen));
        let radius = clear.max(LEAST_PUPIL * pen);
        Self {
            at: [pupil.at.x.into(), pupil.at.y.into()],
            radius: radius.into(),
            clear: (radius + 1.6 * pen).into(),
        }
    }

    /// Calls a function for all pixels closer than some radius to the center.
    fn each_pixel(&self, [width, height]: [usize; 2], radius: f64, mut act: impl FnMut(usize)) {
        let range = |at: f64, end: usize| {
            let first = (at - radius).floor().max(0.0) as usize;
            first..((at + radius).ceil().max(0.0) as usize).min(end)
        };
        let [x, y] = self.at;
        for row in range(y, height) {
            for column in range(x, width) {
                let (dx, dy) = (column as f64 + 0.5 - x, row as f64 + 0.5 - y);
                if dx * dx + dy * dy < radius * radius {
                    act(row * width + column);
                }
            }
        }
    }
}

/// A line that covers this fraction of each pixel. It starts where the bird looks and ends at its tail.
#[allow(clippy::too_many_arguments)]
fn solved(
    scene: &Scene,
    mut amount: Field,
    mask: &Mask,
    pen: f32,
    pupils: &[Wound],
    draws_pupils: bool,
    seed: u64,
    tell: &(dyn Fn(f32, &path::Points) -> Result<()> + Sync),
) -> Result<Vec<[f64; 2]>> {
    /// Patches with fewer dots are too little for the line to go there.
    const LEAST: usize = 6;
    /// Longer steps, in widths of the line, look like scratches. They are replaced by a detour through the bird.
    const LONGEST: f64 = 8.4;
    const DETOURS: usize = 5;
    let size = [amount.width() as usize, amount.height() as usize];
    let mut mask = mask.clone();
    let values: &mut [f32] = &mut amount;
    for pupil in pupils {
        pupil.each_pixel(size, pupil.clear, |k| values[k] = 0.0);
        if draws_pupils {
            // The way through the eye is as bad as one outside the bird.
            pupil.each_pixel(size, 0.92 * pupil.clear, |k| mask.block(k));
        }
    }
    let pen = f64::from(pen);
    let Some(mut dots) = Dots::spread(&amount, pen, seed) else {
        return Ok(Vec::new());
    };
    dots.drop_patches(size, 7.0 * pen, LEAST);
    let pupils = if draws_pupils { pupils } else { &[] };
    for pupil in pupils {
        dots.add_beside(pupil.at, pupil.clear, 2.4 * pen);
    }
    let (first, last) = ends(&dots.0, scene);
    let mut path = Path::new(dots.0, first, last, &mask);
    path.shorten(&mut |done, path| tell(0.5 * done, path))?;
    for round in 0..DETOURS {
        if !path.mend(LONGEST * pen, 3.5 * pen, seed) {
            break;
        }
        let done = 0.5 + 0.08 * round as f32;
        path.shorten(&mut |part, path| tell(done + 0.08 * part, path))?;
    }
    path.uncross();
    let mut points = path.points();
    for pupil in pupils {
        wind(&mut points, pupil, pen);
    }
    Ok(points)
}

/// The dots at which a line starts and ends: the tip of the bill and the tail, or left and right.
fn ends(dots: &[[f64; 2]], scene: &Scene) -> (usize, usize) {
    let direction = |angle: f32| {
        let Point { x, y } = Point::toward(angle);
        [f64::from(x), f64::from(y)]
    };
    let (start, gaze) = match scene.gaze {
        Some((head, angle)) => ([head.x.into(), head.y.into()], direction(angle)),
        None => ([0.0; 2], [-1.0, 0.0]),
    };
    let axis = scene.axis.map_or([-1.0, 0.0], direction);
    let along = |[x, y]: [f64; 2], [u, v]: [f64; 2]| (x - start[0]) * u + (y - start[1]) * v;
    let ahead = |dot: [f64; 2]| {
        let aside = along(dot, [-gaze[1], gaze[0]]).abs();
        along(dot, gaze)
            - if scene.gaze.is_some() {
                1.5 * aside
            } else {
                0.0
            }
    };
    let most = |value: &dyn Fn([f64; 2]) -> f64| {
        let all = dots.iter().enumerate();
        let most = all.max_by(|a, b| value(*a.1).total_cmp(&value(*b.1)));
        most.map_or(0, |(k, _)| k)
    };
    let first = most(&ahead);
    let last = most(&|dot| -along(dot, axis));
    if first == last {
        (first, usize::from(first == 0))
    } else {
        (first, last)
    }
}

/// Lets a line wind into a pupil and out again, at the closest step where it does not touch itself, or where it does so
/// least often.
fn wind(points: &mut Vec<[f64; 2]>, pupil: &Wound, pen: f64) {
    use std::f64::consts::PI;
    /// The distance between turns in radii, in widths of the line.
    const APART: f64 = 1.08;
    const STEP: f64 = 0.55;
    let [x, y] = pupil.at;
    let far = |[u, v]: [f64; 2]| libm::hypot(u - x, v - y);
    const LONGEST: f64 = 9.0;
    let reach = pupil.clear + LONGEST * pen;
    let step = |k: usize| (k, far(points[k - 1]).max(far(points[k])));
    let mut steps = Vec::from_iter((1..points.len()).map(step).filter(|(_, far)| *far < reach));
    steps.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut best = (usize::MAX, None);
    for (k, _) in steps {
        let (before, after) = (points[k - 1], points[k]);
        if libm::hypot(after[0] - before[0], after[1] - before[1]) >= LONGEST * pen {
            continue;
        }
        let angle = |[u, v]: [f64; 2]| libm::atan2(v - y, u - x);
        let near = libm::sin(angle(after) - angle(before));
        let way = if near > 0.0 { -1.0 } else { 1.0 };
        let half = APART * pen;
        // Two arms, half a turn apart. The first comes in, and the second goes out and on to the next dot.
        let turns = (pupil.radius - 0.5 * pen) / half * PI;
        let start = angle(before);
        let on_arm = |turn: f64, more: f64| {
            let (radius, angle) = (half * turn / PI, start - way * (turns - turn) + more);
            [x + radius * libm::cos(angle), y + radius * libm::sin(angle)]
        };
        let next = |turn: f64| STEP * (2.2 / (half * turn / PI).max(0.6)).min(1.0);
        let mut arms = Vec::new();
        let mut turn = turns;
        while turn > 0.3 {
            arms.push(on_arm(turn, 0.0));
            turn -= next(turn);
        }
        turn = 0.3;
        while turn < turns + PI - libm::asin(near.abs().min(1.0)) {
            arms.push(on_arm(turn, PI));
            turn += next(turn);
        }
        let mut wound = points.clone();
        wound.splice(k..k, arms);
        // Only what is close can touch it.
        let is_close = |step: &[[f64; 2]]| step.iter().any(|point| far(*point) < 2.0 * pupil.clear);
        let close = wound.windows(2).filter(|step| is_close(step));
        let close = Vec::from_iter(close.map(|step| [step[0], step[1]]));
        let count = crossings(&close).len();
        if count < best.0 {
            best = (count, Some(wound));
        }
        if count == 0 {
            break;
        }
    }
    if let (_, Some(wound)) = best {
        *points = wound;
    }
}
