//! What a scene knows about its birds and its stage, for people who want to see how it is made: small tags beside the birds, faint
//! lines at the edges of the water and of the ground, and dots along the routes. A program draws the texts in a font of its own.

use beaker_collage::geometry::{Point, Rect};

use super::paint::Layer;
use super::{Actor, Scene, Shown};
use crate::reason::Source;
use crate::rig::Joint;
use crate::skin::{smooth, Skin};

/// Moments of the loop in a second at which the places of the tags are worked out. In between, they move evenly.
const PER_SECOND: f32 = 12.0;
/// The box around a bird is averaged over this many moments before and after, so that a tag doesn't follow each step and each
/// beat of the wings.
const CALM: usize = 7;
/// Between a bird and its tag, in heights of the tag.
const GAP: f32 = 0.3;
const DARK: [u8; 3] = [16, 24, 32];
const LIGHT: [u8; 3] = [255; 3];

impl Actor {
    /// What the bird does, and what is known about it that decided this, for example `Swims · In water 94%`.
    pub fn tag(&self) -> String {
        let Some(why) = self.reasons.first() else {
            return self.verb.into();
        };
        // Nothing is certain.
        let sure = why
            .sure
            .map(|sure| format!(" {:.0}%", (100.0 * sure).round().min(99.0)));
        format!("{} · {}{}", self.verb, why.known, sure.unwrap_or_default())
    }
}

/// A small text beside a bird.
#[derive(Debug, Clone, PartialEq)]
pub struct Tag {
    /// Position in [`Scene::actors`].
    pub actor: usize,
    pub text: String,
    /// The box around the text, on the canvas.
    pub area: Rect,
    /// Tags of birds that leave the canvas fade.
    pub opacity: f32,
}

/// The tags of all birds of a scene. Each stays on the same side of its bird, where it rarely covers a head or another tag.
#[derive(Debug, Clone)]
pub struct Tags {
    canvas: Point,
    seconds: f32,
    birds: Vec<Tagged>,
}

#[derive(Debug, Clone)]
struct Tagged {
    text: String,
    /// The size of the box around the text.
    size: Point,
    side: Side,
    /// The box around the bird and the opacity of the tag at some moments. `None` while the bird can't be seen.
    boxes: Vec<Option<(Rect, f32)>>,
}

/// Where a tag is: above or below its bird, and how far to the right of the middle, in widths of the tag.
#[derive(Debug, Clone, Copy)]
struct Side {
    is_above: bool,
    aside: f32,
}

impl Tagged {
    /// The box around the text, and how far it had to be moved to be inside of the canvas.
    fn area(&self, side: Side, bird: &Rect, canvas: Point) -> (Rect, f32) {
        let (half, gap) = (self.size / 2.0, GAP * self.size.y);
        let y = match side.is_above {
            true => bird.top - gap - half.y,
            false => bird.bottom + gap + half.y,
        };
        let wanted = Point::new(bird.center().x + side.aside * self.size.x, y);
        let inside = |at: f32, half: f32, side: f32, calm: f32| {
            let (first, last) = (half + gap, side - half - gap);
            if first > last {
                return side / 2.0;
            }
            // It slows down before it stops at the edge.
            let soft = |over: f32| {
                let over = over / calm;
                calm * if over < 20.0 {
                    libm::log1pf(libm::expf(over))
                } else {
                    over
                }
            };
            last - soft(last - first - soft(at - first))
        };
        let at = Point::new(
            inside(wanted.x, half.x, canvas.x, 2.5 * gap),
            inside(wanted.y, half.y, canvas.y, gap),
        );
        let area = Rect::around([at - half, at + half]);
        (area, (at - wanted).length())
    }
}

/// How much of the smaller one of two boxes is in the other one.
fn shared(a: &Rect, b: &Rect) -> f32 {
    let wide = (a.right.min(b.right) - a.left.max(b.left)).max(0.0);
    let high = (a.bottom.min(b.bottom) - a.top.max(b.top)).max(0.0);
    let area = |r: &Rect| r.size().x * r.size().y;
    wide * high / area(a).min(area(b)).max(1.0)
}

impl Tags {
    /// `size` measures the box around a text, in pixels of the canvas.
    pub fn new(scene: &Scene, skins: &[Skin], size: impl Fn(&str) -> Point) -> Self {
        let canvas = Point::new(scene.size[0] as f32, scene.size[1] as f32);
        let count = (scene.seconds * PER_SECOND).round().max(1.0) as usize;
        let bounds = Vec::from_iter(
            skins
                .iter()
                .map(|skin| Rect::around(skin.rest.iter().copied())),
        );
        let mut boxes = vec![vec![None; count]; scene.actors.len()];
        let mut heads = vec![Vec::new(); count];
        for k in 0..count {
            for shown in scene.at(k as f32 * scene.seconds / count as f32, skins) {
                let bounds = &bounds[shown.bird];
                let mut area = shown.bounds(bounds.size() / 2.0, bounds.center());
                if let Some(line) = shown.water {
                    area.bottom = area.bottom.min(line);
                }
                let usual = scene.actors[shown.actor].body.size;
                // Far away, a tag would be larger than its bird.
                let is_near = smooth((shown.size / usual - 0.25) / 0.2);
                boxes[shown.actor][k] = Some((area, is_near));
                if let Some(head) = skins[shown.bird].rig.head {
                    let reach = Point::new(1.0, 1.0) * head.radius * shown.size;
                    let at = shown.to_canvas(head.middle);
                    heads[k].push(Rect::around([at - reach, at + reach]));
                }
            }
        }
        let tagged = scene.actors.iter().zip(boxes).map(|(actor, boxes)| {
            let text = actor.tag();
            let side = Side {
                is_above: false,
                aside: 0.0,
            };
            Tagged {
                size: size(&text),
                text,
                side,
                boxes: calm(&boxes, canvas),
            }
        });
        let mut tags = Self {
            canvas,
            seconds: scene.seconds,
            birds: tagged.collect(),
        };
        tags.choose_sides(&heads, &scene.own);
        tags.make_way();
        tags
    }

    /// Where two tags meet, for example because a bird flies past another one, the later one fades for a while.
    fn make_way(&mut self) {
        for number in 1..self.birds.len() {
            let (before, rest) = self.birds.split_at_mut(number);
            let Tagged { boxes, .. } = &rest[0];
            let covered = |k: usize| {
                let (bird, _) = boxes[k].as_ref()?;
                let (own, _) = rest[0].area(rest[0].side, bird, self.canvas);
                let near = own.grown(GAP * rest[0].size.y);
                let most = before.iter().filter_map(|other| {
                    let (bird, opacity) = other.boxes[k].as_ref()?;
                    let theirs = other.area(other.side, bird, self.canvas).0;
                    Some(opacity * shared(&near, &theirs))
                });
                Some(most.fold(0.0, f32::max))
            };
            let covered = Vec::from_iter((0..boxes.len()).map(covered));
            for (now, covered) in rest[0].boxes.iter_mut().zip(covered) {
                if let (Some((_, opacity)), Some(covered)) = (now, covered) {
                    *opacity *= 1.0 - smooth(covered / 0.25);
                }
            }
        }
    }

    /// Each tag in turn goes to the side on which it covers least, given the sides of the others.
    fn choose_sides(&mut self, heads: &[Vec<Rect>], own: &[Rect]) {
        const ROUNDS: usize = 3;
        /// Only some of the moments are compared.
        const EACH: usize = 4;
        for _ in 0..ROUNDS {
            for number in 0..self.birds.len() {
                let mut best: Option<(f32, Side)> = None;
                for (is_above, aside) in [false, true]
                    .into_iter()
                    .flat_map(|is_above| [0.0, -0.4, 0.4].map(|aside| (is_above, aside)))
                {
                    let side = Side { is_above, aside };
                    let mut cost = 0.0;
                    for (k, heads) in heads.iter().enumerate().step_by(EACH) {
                        cost += self.cost(number, side, k, heads, own);
                    }
                    // If nothing is in the way, it is below the middle.
                    let usual = if is_above { 0.05 } else { 0.0 } + 0.05 * aside.abs();
                    cost += usual * (heads.len() / EACH) as f32;
                    if best.is_none_or(|(least, _)| cost < least) {
                        best = Some((cost, side));
                    }
                }
                if let Some((_, side)) = best {
                    self.birds[number].side = side;
                }
            }
        }
    }

    /// What a tag would cover at a moment.
    fn cost(&self, number: usize, side: Side, k: usize, heads: &[Rect], own: &[Rect]) -> f32 {
        let tag = &self.birds[number];
        let Some((bird, opacity)) = &tag.boxes[k] else {
            return 0.0;
        };
        let (area, moved) = tag.area(side, bird, self.canvas);
        let mut cost = moved / tag.size.y + 0.5 * shared(&area, bird);
        cost += heads
            .iter()
            .map(|head| 4.0 * shared(&area, head))
            .sum::<f32>();
        cost += own.iter().map(|own| 1.5 * shared(&area, own)).sum::<f32>();
        for (_, other) in (self.birds.iter().enumerate()).filter(|(k, _)| *k != number) {
            if let Some((bird, _)) = &other.boxes[k] {
                let theirs = other.area(other.side, bird, self.canvas).0;
                cost += 5.0 * shared(&area, &theirs) + 1.0 * shared(&area, bird);
            }
        }
        cost * opacity
    }

    /// The tags that can be seen at a moment.
    pub fn at(&self, time: f32) -> Vec<Tag> {
        let tag = |(actor, tag): (usize, &Tagged)| {
            let count = tag.boxes.len();
            let at = time.rem_euclid(self.seconds) / self.seconds * count as f32;
            let (first, part) = (at.floor(), at - at.floor());
            let [a, b] = [0, 1].map(|next| tag.boxes[(first as usize + next) % count]);
            let ((a, from), (b, to)) = (a?, b?);
            let mix = |a: f32, b: f32| a + (b - a) * part;
            let bird = Rect {
                left: mix(a.left, b.left),
                top: mix(a.top, b.top),
                right: mix(a.right, b.right),
                bottom: mix(a.bottom, b.bottom),
            };
            let opacity = mix(from, to);
            (opacity > 0.01).then(|| Tag {
                actor,
                text: tag.text.clone(),
                area: tag.area(tag.side, &bird, self.canvas).0,
                opacity,
            })
        };
        self.birds.iter().enumerate().filter_map(tag).collect()
    }
}

/// Averages boxes over a while, and lowers the opacity of tags whose birds are mostly outside of the canvas.
fn calm(boxes: &[Option<(Rect, f32)>], canvas: Point) -> Vec<Option<(Rect, f32)>> {
    let count = boxes.len();
    let at = |k: usize| {
        let (now, is_near) = boxes[k]?;
        let mut sum = [0.0; 4];
        let mut all = 0.0;
        for off in 0..=2 * CALM {
            let weight = (CALM + 1 - off.abs_diff(CALM)) as f32;
            if let Some((area, _)) = boxes[(k + count * CALM + off - CALM) % count] {
                let sides = [area.left, area.top, area.right, area.bottom];
                sum = std::array::from_fn(|side| sum[side] + weight * sides[side]);
                all += weight;
            }
        }
        let [left, top, right, bottom] = sum.map(|sum| sum / all);
        let whole = Rect::around([Point::default(), canvas]);
        let is_in = smooth(1.6 * shared(&now, &whole) - 0.3);
        let calm = Rect {
            left,
            top,
            right,
            bottom,
        };
        Some((calm, is_in * is_near))
    };
    (0..count).map(at).collect()
}

/// A word for a part of the stage.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Word {
    pub text: &'static str,
    /// Its upper left corner on the canvas, or the lower left one if it is above a line.
    pub at: Point,
    pub is_above: bool,
}

impl Scene {
    /// The heights at which there are lines, each with the word that belongs to it.
    fn lines(&self) -> Vec<(f32, Option<(&'static str, bool)>)> {
        let height = self.size[1] as f32;
        let mut lines: Vec<(f32, Option<(&str, bool)>)> = Vec::new();
        for (word, zone) in [("Water", self.zones.water), ("Ground", self.zones.ground)] {
            let Some([far, near]) = zone else {
                continue;
            };
            // The water often ends where the ground begins.
            let is_there = |line: &&mut (f32, _)| (line.0 - far).abs() < 0.02 * height;
            match lines.iter_mut().find(is_there) {
                Some(line) => line.1 = Some((word, false)),
                None => lines.push((far, Some((word, false)))),
            }
            if near < 0.98 * height {
                lines.push((near, None));
            }
        }
        if let Some(horizon) = self.zones.horizon {
            let wires = self.wires.iter().map(|wire| wire.0[1].y);
            let mut others = lines.iter().map(|line| line.0).chain(wires);
            let is_clear = others.all(|y| (y - horizon).abs() > 0.05 * height);
            if horizon > 0.06 * height && horizon < height && is_clear {
                lines.push((horizon, Some(("Horizon", true))));
            }
        }
        lines
    }

    /// Words for the parts of the stage.
    pub fn words(&self) -> Vec<Word> {
        let left = self.zones.across[0] + 0.012 * self.size[0] as f32;
        let lines = self.lines().into_iter();
        let words = lines.filter_map(|(y, word)| {
            let (text, is_above) = word?;
            let at = Point::new(left, y);
            Some(Word { text, at, is_above })
        });
        words.collect()
    }

    /// Where each bird moves during the loop, as points at even distances. Birds that stay in their places have none.
    pub fn routes(&self, skins: &[Skin]) -> Vec<Vec<Point>> {
        let [width, height] = self.size.map(|side| side as f32);
        let apart = 0.022 * width.min(height);
        let route = |actor: &Actor| {
            let skin = &skins[actor.bird];
            let mut points: Vec<Point> = Vec::new();
            let count = (self.seconds * 25.0) as usize;
            for k in 0..count {
                let time = k as f32 / 25.0;
                let spot = actor.route.spot(time, self.seconds, skin, &actor.body);
                let at = match (spot, actor.at(time, self.seconds, skin)) {
                    (_, Some(shown)) if shown.bird != actor.bird => shown.at,
                    // Steps and hops don't belong to the route.
                    (Some(spot), Some(_)) => {
                        spot.at + Point::new(0.0, spot.air * actor.body.size * spot.near)
                    }
                    _ => continue,
                };
                if points.iter().all(|p| (*p - at).length() >= apart) {
                    points.push(at);
                }
            }
            // It only sways a little.
            let is_still = points.len() < 4;
            if is_still {
                Vec::new()
            } else {
                points
            }
        };
        self.actors.iter().map(route).collect()
    }

    /// The bones of a bird, which move with its picture. Joints that the detector has found, or that somebody has put there, are
    /// solid, and those that were guessed from the outline are hollow.
    pub fn bones(shown: &Shown, skins: &[Skin]) -> Vec<Layer> {
        let bones = skins[shown.bird].bones(&shown.pose);
        // Thin on small birds.
        let scale = (shown.size / 60.0).clamp(0.7, 1.5);
        let mut halo = Layer::plain(DARK);
        let mut lines = Layer::plain(LIGHT);
        let mut holes = Layer::plain(DARK);
        let mut joints: Vec<(Joint, Point, Source)> = Vec::new();
        for bone in &bones {
            let ends = bone.ends.map(|end| shown.to_canvas(end.at));
            halo.stroke(ends, 2.6 * scale, 0.55);
            lines.stroke(ends, 1.1 * scale, 0.9);
            for (end, at) in bone.ends.iter().zip(ends) {
                if joints.iter().all(|(known, ..)| *known != end.joint) {
                    joints.push((end.joint, at, end.from));
                }
            }
        }
        for (_, at, from) in joints {
            halo.dot(at, 4.6 * scale, 0.6);
            lines.dot(at, 3.3 * scale, 1.0);
            if from == Source::Outline {
                holes.dot(at, 1.9 * scale, 1.0);
            }
        }
        vec![halo, lines, holes]
    }

    /// Faint lines at the edges of the water and of the ground, and dots along the routes. They are behind all birds and never
    /// move.
    pub fn marks(&self, skins: &[Skin]) -> Vec<Layer> {
        const DASH: f32 = 7.0;
        // White on dark is legible on any picture.
        let mut marks = [
            (Layer::plain(DARK), 0.40, 2.0, 1.4),
            (Layer::plain(LIGHT), 0.85, 1.0, 0.0),
        ];
        let scale = self.size[1] as f32 / 600.0;
        for (mark, opacity, width, lower) in &mut marks {
            let [left, right] = self.zones.across;
            let count = ((right - left) / (2.0 * DASH * scale)).round().max(1.0);
            for (y, _) in self.lines() {
                for k in 0..count as usize {
                    let begin = left + (right - left) * k as f32 / count;
                    let ends = [begin, begin + DASH * scale];
                    let dash = ends.map(|x| (Point::new(x, y + *lower * scale), *opacity));
                    mark.line(&dash, 1.3 * scale);
                }
            }
            for p in self.routes(skins).into_iter().flatten() {
                mark.dot(p, *width * 1.9 * scale, *opacity);
            }
        }
        marks.into_iter().map(|(mark, ..)| mark).collect()
    }
}
