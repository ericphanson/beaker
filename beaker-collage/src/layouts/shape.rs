//! Birds that fill a heart, a word, or the silhouette of one of them, on paper in this shape.

use ab_glyph_rasterizer::{point, Rasterizer};
use anyhow::Result;

use super::spread::spread;
use super::{Arranged, Task};
use crate::bird::{Bird, Outline};
use crate::geometry::{Point, Rect};
use crate::packing::{grow, Room};
use crate::pattern::sprawl;
use crate::place::Place;
use crate::reason::{Reason, Source};
use crate::setting::Setting;
use crate::text::Line;
use crate::typeface::Typeface;
use crate::{Dial, Dials, Shape, Style};

/// How much of the canvas a shape takes up at most.
const FILLED: f32 = 0.93;
/// The middle and the radius of the right lobe of a heart, and those of its tip. The tip is blunt,
/// because no bird fits into a sharp one.
const LOBE: Point = Point::new(0.50, 0.0);
const LOBE_RADIUS: f32 = 0.55;
const TIP: Point = Point::new(0.0, 1.22);
const TIP_RADIUS: f32 = 0.09;
/// The height of the point in a heart at which birds look, as a fraction of its height.
const MIDDLE: f32 = 0.43;
/// How much bolder than in the font letters are, the space between two letters and that of a blank, in
/// ems, and the space between two lines, as a fraction of the height of the canvas.
const BOLDER: f32 = 0.035;
const TRACK: f32 = 0.10;
const BLANK: f32 = 0.3;
const LEADING: f32 = 0.06;
/// Words beyond these stay on the last line.
const MOST_WORDS: usize = 10;
/// With fewer birds per letter, birds appear several times.
const PER_LETTER: usize = 6;
/// The most birds in all if each appears several times, because more take too long.
const MOST: usize = 240;
/// The sizes of birds in narrow parts, compared with those in wide ones, in the order in which they are
/// tried. No bird is where even the smallest are too large.
const NARROW: [f32; 5] = [1.0, 0.85, 0.7, 0.55, 0.42];
/// The width that a bird needs, in sizes.
const NEEDED: f32 = 0.8;
/// The part of the shape that birds cover, for estimating their size.
const COVERED: f32 = 0.7;

impl Shape {
    /// Closed lines around the shape, including holes in letters. For a silhouette, supply the birds to choose from.
    pub fn outlines(&self, canvas: Point, birds: &[&Bird]) -> Result<Vec<Vec<Point>>> {
        match self {
            Self::Heart => Ok(heart(canvas).0.edges()),
            Self::Text(text) => {
                Ok(text_shape(canvas, text, Typeface::WIDE[0], TRACK * 2.5)?.edges())
            }
            Self::Bird(which) => {
                let index = which.unwrap_or_else(|| clearest(birds));
                let bird = birds
                    .get(index)
                    .ok_or_else(|| anyhow::anyhow!("no bird for the silhouette"))?;
                // A vertical pair of wings leaves little room for the tail in a wide sky.
                // Turn the bird to face up if that lets the outline fill more of the canvas.
                let mut lines = bird.outline.edges();
                let mut bounds = Rect::around(lines.iter().flatten().copied());
                if let Some(angle) = bird.about.body_angle {
                    let head = Point::toward(angle);
                    let turn =
                        |p: Point| Point::new(p.dot(Point::new(-head.y, head.x)), -p.dot(head));
                    let turned = Rect::around(lines.iter().flatten().copied().map(turn));
                    if fitting(canvas, turned) > fitting(canvas, bounds) {
                        for p in lines.iter_mut().flatten() {
                            *p = turn(*p);
                        }
                        bounds = turned;
                    }
                }
                let size = fitting(canvas, bounds);
                for p in lines.iter_mut().flatten() {
                    *p = canvas / 2.0 + (*p - bounds.center()) * size;
                }
                Ok(lines)
            }
        }
    }
}

pub(crate) fn arrange(task: &Task, shape: &Shape) -> Result<Arranged> {
    let canvas = task.canvas;
    let mut center = canvas / 2.0;
    let mut without_legs = None;
    let count = task.birds.len().max(1);
    let mut enough = count;
    let paper = match shape {
        Shape::Heart => {
            let (paper, bounds) = heart(canvas);
            center.y = bounds.top + MIDDLE * bounds.size().y;
            paper
        }
        Shape::Text(text) => {
            let paper = text_shape(canvas, text, letters(&task.style), TRACK)?;
            let letters = text.split_whitespace().map(|word| word.chars().count());
            enough = enough.max(PER_LETTER * letters.sum::<usize>());
            paper
        }
        Shape::Bird(bird) => {
            let outline = &task.birds[bird.unwrap_or(0)].outline;
            let bounds = Rect::around(outline.extremes.iter().copied());
            let size = fitting(canvas, bounds);
            let place = Place::new(0, center - bounds.center() * size, size);
            let frame = place.frame();
            let around = |p: Point, radius: f32| {
                let around = (0..6).map(|k| p + Point::toward(60.0 * k as f32) * radius);
                around.map(|p| outline.distance(p)).sum::<f32>() / 6.0
            };
            // The outline is coarse, so its steps could be seen in a large silhouette. Thin legs stay as they
            // are, because they would vanish.
            let edge = |p: Point| around(p, SMOOTH).min(outline.distance(p) + STEP);
            let body = |p: Point| edge(p).max(around(p, LEG));
            without_legs = Some(Outline::on_canvas(canvas, |p| {
                size * body(frame.to_bird(p))
            }));
            Outline::on_canvas(canvas, |p| size * edge(frame.to_bird(p)))
        }
    };
    let [_, highest, _] = Dial::Times.facts().range;
    let most = (MOST / count).clamp(1, highest as usize);
    if let Some(times) = task.style.dials.count(Dial::Times) {
        enough = count * times.min(most);
    }
    let all = || (0..enough).map(|k| k % count);
    let repeated = Task {
        birds: all().map(|k| task.birds[k]).collect(),
        weights: all().map(|k| task.weights[k]).collect(),
        largest: all().map(|k| task.largest[k]).collect(),
        sides: vec![None; enough],
        near: task.near.clone().filter(|_| enough == count),
        ..task.clone()
    };
    let look = |at: Point| task.look(center, (at - center).angle() + 90.0);
    let room = without_legs.as_ref().unwrap_or(&paper);
    let weight = weights(canvas, room, enough as f32);
    let first = spread(&repeated, room, &weight, &look);
    let mut places = grow(&repeated, Room::Within(room), &look, &first)?;
    for place in &mut places {
        place.bird %= count;
    }
    let setting = Setting {
        paper: Some(paper),
        dials: Dials::from_iter([(Dial::Times, enough.div_ceil(count) as f32)]),
        limits: vec![(Dial::Times, [1.0, most as f32])],
        ..Setting::default()
    };
    let looks = places.iter().map(|place| Some(look(place.at))).collect();
    Ok(Arranged {
        places,
        center,
        setting,
        looks,
        ..Arranged::default()
    })
}

/// The size at which something with these bounds fills the canvas.
fn fitting(canvas: Point, bounds: Rect) -> f32 {
    let size = bounds.size();
    let fits = (canvas.x / size.x).min(canvas.y / size.y);
    FILLED * fits
}

/// How large birds should be at each point: smaller where the shape is narrow.
fn weights(canvas: Point, shape: &Outline, count: f32) -> impl Fn(Point) -> f32 {
    let mut area = 0.0;
    let each = (canvas.x * canvas.y / 10_000.0).sqrt();
    let (columns, rows) = ((canvas.x / each) as usize, (canvas.y / each) as usize);
    for k in 0..columns * rows {
        let p = Point::new((k % columns) as f32 + 0.5, (k / columns) as f32 + 0.5) * each;
        area += if shape.distance(p) < 0.0 {
            each * each
        } else {
            0.0
        };
    }
    let usual = NEEDED * (COVERED * area / count).sqrt();
    // Around each point that is far enough from the edge there is room for a bird.
    let levels = NARROW.map(|size| {
        let half = size * usual / 2.0;
        let inner = Outline::on_canvas(canvas, |p| shape.distance(p) + half);
        (size, half, inner)
    });
    move |p| {
        let has_room = |(_, half, inner): &&(f32, f32, Outline)| inner.distance(p) < *half;
        levels.iter().find(has_room).map_or(0.0, |(size, ..)| *size)
    }
}

/// The shape that these edges enclose.
fn enclosed(canvas: Point, edges: &[[Point; 2]]) -> Outline {
    let cell = (canvas.x * canvas.y).sqrt() / 400.0;
    let [columns, rows] = [canvas.x, canvas.y].map(|side| (side / cell).ceil() as usize + 2);
    let mut inside = Rasterizer::new(columns, rows);
    for [a, b] in edges {
        let [a, b] = [a, b].map(|p| point(p.x / cell, p.y / cell));
        inside.draw_line(a, b);
    }
    let mut cover = vec![0.0; columns * rows];
    inside.for_each_pixel(|k, part| cover[k] = part);
    Outline::on_canvas(canvas, |p| {
        let (x, y) = ((p.x / cell) as usize, (p.y / cell) as usize);
        let part = cover[y.min(rows - 1) * columns + x.min(columns - 1)];
        // Only cells on the edge know how far it is.
        match part {
            ..0.001 => cell,
            0.999.. => -cell,
            _ => (0.5 - part) * cell,
        }
    })
}

/// Two round lobes that taper toward a common tip.
fn heart(canvas: Point) -> (Outline, Rect) {
    let bounds = Rect {
        left: -LOBE.x - LOBE_RADIUS,
        top: -LOBE_RADIUS,
        right: LOBE.x + LOBE_RADIUS,
        bottom: TIP.y + TIP_RADIUS,
    };
    let size = fitting(canvas, bounds);
    let distance = |p: Point| {
        let p = (p - canvas / 2.0) / size + bounds.center();
        // Both halves are alike. The disc with the largest lead over the point decides, somewhere on the way
        // from the lobe to the tip.
        let line = TIP - LOBE;
        let from = Point::new(p.x.abs(), p.y) - LOBE;
        let along = (from.dot(line) / line.dot(line)).clamp(0.0, 1.0);
        let discs = (0..=20).map(|k| {
            let along = (along + 0.05 * (k as f32 - 10.0)).clamp(0.0, 1.0);
            let radius = LOBE_RADIUS + (TIP_RADIUS - LOBE_RADIUS) * along;
            (from - line * along).length() - radius
        });
        discs.fold(f32::INFINITY, f32::min) * size
    };
    let moved = |p: Point| canvas / 2.0 + (p - bounds.center()) * size;
    (Outline::on_canvas(canvas, distance), bounds.map(moved))
}

/// The radius within which the outline of a silhouette is smoothed, in sizes of the bird.
const SMOOTH: f32 = 0.045;
/// The height of the steps in the outline.
const STEP: f32 = 0.008;
/// Nothing is put on legs, which are thinner than this.
const LEG: f32 = 0.12;

/// The bird that is easiest to recognize by its silhouette: whole, seen from the side, and with a tail or legs, but
/// not with open wings, which are too thin for other birds.
pub(crate) fn clearest(birds: &[&Bird]) -> usize {
    /// The [`sprawl`] of a songbird on a branch.
    const TYPICAL: f32 = 1.75;
    let unclear = |bird: &Bird| {
        let flaws = [
            bird.is_cut.contains(&true),
            bird.is_in_pieces(),
            bird.about.others > 0,
            bird.about.bill.is_none(),
            bird.gaze.is_none() || bird.hides_face(),
        ];
        let flaws = flaws.into_iter().filter(|has| *has).count();
        flaws as f32 + (sprawl(bird) - TYPICAL).abs()
    };
    let unclear = birds.iter().map(|bird| unclear(bird)).enumerate();
    let best = unclear.reduce(|a, b| if b.1 < a.1 { b } else { a });
    best.map_or(0, |(bird, _)| bird)
}

/// Why the collage has the shape of a bird.
pub(crate) fn why(is_chosen: bool) -> Reason {
    let so = "Gives the collage its shape";
    if is_chosen {
        return Reason::new("Your choice", Source::Person, so).because("you chose it");
    }
    let reason = Reason::new("Clear outline", Source::Outline, so);
    reason.because("it is the easiest one to recognize by its outline")
}

/// The font that a person has chosen for a word, or the usual one.
fn letters(style: &Style) -> Typeface {
    let chosen = style.dials.count(Dial::Letters).unwrap_or(0);
    Typeface::WIDE[chosen]
}

/// Words, on as many lines as let the letters be largest.
fn text_shape(canvas: Point, text: &str, font: Typeface, track: f32) -> Result<Outline> {
    let words = Vec::from_iter(text.split_whitespace());
    let mut options = Vec::new();
    // Each bit says whether there is a line break after a word.
    for breaks in 0..1_u32 << words.len().saturating_sub(1).min(MOST_WORDS) {
        let mut lines = vec![String::new()];
        for (k, word) in words.iter().enumerate() {
            let line = lines.last_mut().expect("there is a line");
            if !line.is_empty() {
                line.push(' ');
            }
            line.push_str(word);
            if k + 1 < words.len() && k < MOST_WORDS && breaks >> k & 1 == 1 {
                lines.push(String::new());
            }
        }
        options.push(lines);
    }
    if let [number] = words[..] {
        if number.len() >= 4 && number.bytes().all(|digit| digit.is_ascii_digit()) {
            let half = number.len().div_ceil(2);
            options.push(vec![number[..half].to_string(), number[half..].to_string()]);
        }
    }
    let set = options.iter().map(|lines| set(canvas, lines, font, track));
    let best = set.max_by(|(a, ..), (b, ..)| a.total_cmp(b));
    let edges = best.filter(|(area, ..)| *area > 0.0);
    let Some((_, edges, bolder)) = edges else {
        anyhow::bail!("there are no letters in the text for the shape that beaker can draw");
    };
    let mut shape = enclosed(canvas, &edges);
    shape.grow(bolder);
    Ok(shape)
}

/// Lines of text that fill the canvas: the area of the letters, about, their edges, and by how much they
/// should be bolder.
fn set(canvas: Point, lines: &[String], font: Typeface, track: f32) -> (f32, Vec<[Point; 2]>, f32) {
    let room = canvas * FILLED;
    let gap = LEADING * canvas.y;
    let high = (room.y - gap * (lines.len() - 1) as f32) / lines.len() as f32;
    let (mut area, mut edges, mut boldest) = (0.0, Vec::new(), f32::INFINITY);
    let mut top = 0.0;
    for line in lines {
        let mut letters: Vec<[Point; 2]> = Vec::new();
        let mut x = 0.0;
        for letter in line.chars() {
            if letter == ' ' {
                x += BLANK;
                continue;
            }
            let glyph = Line::new(&letter.to_string(), font);
            if glyph.edges.is_empty() {
                continue;
            }
            let bounds = glyph.bounds();
            let moved = |p: Point| Point::new(p.x - bounds.left + x, p.y);
            letters.extend(glyph.edges.iter().map(|edge| edge.map(moved)));
            x += bounds.size().x + track;
        }
        if letters.is_empty() {
            return (0.0, Vec::new(), 0.0);
        }
        let bounds = Rect::around(letters.iter().flatten().copied());
        let around = Point::new(1.0, 1.0) * (2.0 * BOLDER);
        let size = bounds.size() + around;
        let scale = (high / size.y).min(room.x / size.x);
        let high = size.y * scale;
        let middle = Point::new(canvas.x / 2.0, top + high / 2.0);
        let moved = |p: Point| middle + (p - bounds.center()) * scale;
        edges.extend(letters.iter().map(|edge| edge.map(moved)));
        area += size.x * size.y * scale * scale;
        boldest = boldest.min(BOLDER * scale);
        top += high + gap;
    }
    // Lines that are as wide as the canvas may need less of its height.
    let down = Point::new(0.0, (canvas.y - (top - gap)) / 2.0);
    for p in edges.iter_mut().flatten() {
        *p += down;
    }
    (area, edges, boldest)
}
