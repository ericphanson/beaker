//! What a scene knows about its birds and its stage, for people who want to see how it is made: small tags beside the birds, faint
//! lines at the edges of the water and of the ground and where birds sit, and dots along the routes. A program draws the texts in a
//! font of its own.

use beaker_collage::geometry::{Point, Rect};
use beaker_collage::image::RgbaImage;
use beaker_collage::reason::{percent, Reason, Source};
use beaker_collage::setting::Caption;
use beaker_collage::{Arrangement, Bird, Place};

use super::paint::Layer;
use super::text::{plate, Writer};
use super::{Actor, Scene};
use crate::skin::{smooth, Skin};

/// Moments of the loop in a second at which the places of the tags are worked out. In between, they move evenly.
const PER_SECOND: f32 = 12.0;
/// The box around a bird is averaged over this many moments before and after, so that a tag doesn't follow each step and each
/// beat of the wings.
const CALM: usize = 7;
/// Between a bird and its tag, in heights of the tag.
const GAP: f32 = 0.3;
/// A tag has to be nearer to its own bird than to all others, by so many of its heights, or people take it for the tag of another
/// bird. A tag that isn't for most of the time is left out.
const NEARER: f32 = 0.5;
const OFTEN: f32 = 0.5;
/// The same for birds that stay in their places: the largest gap, and the smallest one to other birds.
const FAR: f32 = 1.0;
const CLEAR: f32 = 0.7;
/// Between two places that are tried.
const STEP: f32 = 0.5;
const DARK: [u8; 3] = [16, 24, 32];
const LIGHT: [u8; 3] = [255; 3];

impl Actor {
    /// What the bird does, and what is known about it that decided this, for example `In the water, 94% sure → swims`.
    pub fn tag(&self) -> String {
        tag(self.verb, self.reasons.first())
    }

    /// The same below the name of the bird, if its name is known and `has_room`. If it flies away, then also what its tag says in
    /// the meantime.
    fn lines(&self, has_room: bool) -> [Option<Vec<String>>; 2] {
        let away = self
            .in_flight()
            .map(|(_, reasons)| tag("Flies away", reasons.first()));
        [Some(self.tag()), away].map(|tag| {
            let name = self.name.iter().filter(|_| has_room).cloned();
            Some(name.chain([tag?]).collect())
        })
    }
}

fn tag(verb: &str, why: Option<&Reason>) -> String {
    let Some(why) = why else {
        return verb.into();
    };
    let sure = why.sure.map(|sure| format!(", {} sure", percent(sure)));
    let sure = sure.unwrap_or_default();
    format!("{}{sure} → {}", why.known, verb.to_lowercase())
}

/// A small text beside a bird.
#[derive(Debug, Clone, PartialEq)]
pub struct Tag {
    /// Position in [`Scene::actors`].
    pub actor: usize,
    /// What the bird does, and above that its name if there are few birds.
    pub lines: Vec<String>,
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
    /// Here, and while it is away.
    lines: [Option<Vec<String>>; 2],
    /// The size of the box around the text.
    size: Point,
    side: Side,
    /// The box around the bird and the opacity of the tag at some moments. `None` while the bird can't be seen.
    boxes: Vec<Option<(Rect, f32)>>,
    is_away: Vec<bool>,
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
pub(super) fn shared(a: &Rect, b: &Rect) -> f32 {
    let wide = (a.right.min(b.right) - a.left.max(b.left)).max(0.0);
    let high = (a.bottom.min(b.bottom) - a.top.max(b.top)).max(0.0);
    let area = |r: &Rect| r.size().x * r.size().y;
    wide * high / area(a).min(area(b)).max(f32::MIN_POSITIVE)
}

/// How far two boxes are from each other.
fn apart(a: &Rect, b: &Rect) -> f32 {
    let aside = (a.left - b.right).max(b.left - a.right).max(0.0);
    let above = (a.top - b.bottom).max(b.top - a.bottom).max(0.0);
    Point::new(aside, above).length()
}

/// The box around a bird without its edges, because there is nothing of the bird in the corners.
fn body(bird: &Rect) -> Rect {
    bird.grown(-0.15 * bird.size().x.min(bird.size().y))
}

impl Tags {
    /// For a program that writes them itself. `font` is the size of its letters, in pixels of the canvas.
    pub fn of_font(scene: &Scene, skins: &[Skin], font: f32) -> Self {
        Self::new(scene, skins, |lines| plate(lines, font))
    }

    /// `size` measures the box around some lines of text, in pixels of the canvas.
    pub fn new(scene: &Scene, skins: &[Skin], size: impl Fn(&[String]) -> Point) -> Self {
        /// With more birds, their names would cover too much.
        const FEW: usize = 6;
        let canvas = Point::new(scene.size[0] as f32, scene.size[1] as f32);
        if scene.paper.is_some() {
            // `Scene::label` writes those of a collage.
            return Self {
                canvas,
                seconds: scene.seconds,
                birds: Vec::new(),
            };
        }
        let count = (scene.seconds * PER_SECOND).round().max(1.0) as usize;
        let bounds = Vec::from_iter(
            skins
                .iter()
                .map(|skin| Rect::around(skin.rest.iter().copied())),
        );
        let mut boxes = vec![vec![None; count]; scene.actors.len()];
        let mut is_away = vec![vec![false; count]; scene.actors.len()];
        let mut heads = vec![Vec::new(); count];
        for k in 0..count {
            for shown in scene.at(k as f32 * scene.seconds / count as f32, skins) {
                let bounds = &bounds[shown.bird];
                let mut area = shown.bounds(bounds.size() / 2.0, bounds.center());
                if let Some(line) = shown.water {
                    area.bottom = area.bottom.min(line);
                }
                let usual = scene.usual(&scene.actors[shown.actor]);
                // Far away, a tag would be larger than its bird.
                let is_near = smooth((shown.size / usual - 0.25) / 0.2);
                boxes[shown.actor][k] = Some((area, is_near));
                is_away[shown.actor][k] = shown.bird != scene.actors[shown.actor].bird;
                if let Some(head) = skins[shown.bird].rig.head {
                    let reach = Point::new(1.0, 1.0) * head.radius * shown.size;
                    let at = shown.to_canvas(head.middle);
                    heads[k].push(Rect::around([at - reach, at + reach]));
                }
            }
        }
        let boxes = boxes.into_iter().zip(is_away);
        let tagged = (scene.actors.iter().zip(boxes)).map(|(actor, (boxes, is_away))| {
            let lines = actor.lines(scene.actors.len() <= FEW);
            let side = Side {
                is_above: false,
                aside: 0.0,
            };
            let sizes = lines.iter().flatten().map(|lines| size(lines));
            let larger = |a: Point, b: Point| Point::new(a.x.max(b.x), a.y.max(b.y));
            Tagged {
                size: sizes.fold(Point::default(), larger),
                lines,
                side,
                boxes: calm(&boxes, canvas),
                is_away,
            }
        });
        let mut tags = Self {
            canvas,
            seconds: scene.seconds,
            birds: tagged.collect(),
        };
        // The note stays where it is, as the birds of the picture do.
        let note = scene.note(size).map(|(_, area)| area);
        let taken = Vec::from_iter(scene.own.iter().copied().chain(note));
        tags.choose_sides(&heads, &taken);
        tags.make_way(&taken);
        tags
    }

    /// From 0 to 1, how clear it is at a moment that the tag with this number belongs to its bird.
    fn is_clear(&self, number: usize, area: &Rect, k: usize) -> f32 {
        let tag = &self.birds[number];
        let Some((bird, _)) = &tag.boxes[k] else {
            return 0.0;
        };
        let others = self.birds.iter().enumerate();
        let others = others.filter(|(other, _)| *other != number);
        let others = others.filter_map(|(_, other)| other.boxes[k].as_ref());
        let others = others.map(|(other, _)| apart(area, &body(other)));
        let lead = others.fold(f32::MAX, f32::min) - apart(area, bird);
        smooth(lead / (NEARER * tag.size.y))
    }

    /// Where two tags meet, for example because a bird flies past another one, the later one fades for a while. So does a tag that
    /// gets in front of another bird, or of something in the picture that is `taken`, or that could belong to another bird.
    fn make_way(&mut self, taken: &[Rect]) {
        for number in 0..self.birds.len() {
            let (before, rest) = self.birds.split_at(number);
            let (tag, after) = (&rest[0], &rest[1..]);
            let Tagged { boxes, .. } = tag;
            let clear = |k: usize| {
                let (bird, _) = boxes[k].as_ref()?;
                let (area, _) = tag.area(tag.side, bird, self.canvas);
                let near = area.grown(GAP * tag.size.y);
                let tags = before.iter().filter_map(|other| {
                    let (bird, opacity) = other.boxes[k].as_ref()?;
                    let theirs = other.area(other.side, bird, self.canvas).0;
                    Some(opacity * shared(&near, &theirs))
                });
                let birds = before.iter().chain(after);
                let birds = birds.filter_map(|other| Some(&other.boxes[k].as_ref()?.0));
                let birds = birds.chain(taken).map(|bird| shared(&near, &body(bird)));
                let covered = tags.chain(birds).fold(0.0, f32::max);
                Some((1.0 - smooth(covered / 0.25)) * self.is_clear(number, &area, k))
            };
            let clear = Vec::from_iter((0..boxes.len()).map(clear));
            let sum = |all: &mut dyn Iterator<Item = f32>| all.sum::<f32>();
            let seen = sum(&mut boxes.iter().flatten().map(|(_, opacity)| *opacity));
            let boxes = &mut self.birds[number].boxes;
            for (now, clear) in boxes.iter_mut().zip(&clear) {
                if let (Some((_, opacity)), Some(clear)) = (now, clear) {
                    *opacity *= clear;
                }
            }
            let left = sum(&mut boxes.iter().flatten().map(|(_, opacity)| *opacity));
            if left < OFTEN * seen {
                for (_, opacity) in boxes.iter_mut().flatten() {
                    *opacity = 0.0;
                }
            }
        }
    }

    /// Each tag in turn goes to the side on which it covers least, given the sides of the others.
    fn choose_sides(&mut self, heads: &[Vec<Rect>], taken: &[Rect]) {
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
                        cost += self.cost(number, side, k, heads, taken);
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
    fn cost(&self, number: usize, side: Side, k: usize, heads: &[Rect], taken: &[Rect]) -> f32 {
        let tag = &self.birds[number];
        let Some((bird, opacity)) = &tag.boxes[k] else {
            return 0.0;
        };
        let (area, moved) = tag.area(side, bird, self.canvas);
        let mut cost = moved / tag.size.y + 0.5 * shared(&area, bird);
        cost += 2.0 * (1.0 - self.is_clear(number, &area, k));
        cost += heads
            .iter()
            .map(|head| 4.0 * shared(&area, head))
            .sum::<f32>();
        let taken = taken.iter().map(|taken| 4.0 * shared(&area, &body(taken)));
        cost += taken.sum::<f32>();
        for (_, other) in (self.birds.iter().enumerate()).filter(|(k, _)| *k != number) {
            if let Some((bird, _)) = &other.boxes[k] {
                let theirs = other.area(other.side, bird, self.canvas).0;
                cost += 5.0 * shared(&area, &theirs) + 4.0 * shared(&area, &body(bird));
            }
        }
        cost * opacity
    }

    /// What tags can say: for each actor, what it does, and what it does while it is away.
    pub fn texts(&self) -> Vec<Vec<String>> {
        let texts = self.birds.iter().flat_map(|tag| tag.lines.clone());
        texts.map(Option::unwrap_or_default).collect()
    }

    /// The tags that can be seen at a moment.
    pub fn at(&self, time: f32) -> Vec<Tag> {
        let tag = |(text, area, opacity): (usize, Rect, f32)| {
            let actor = text / 2;
            Tag {
                actor,
                lines: self.birds[actor].lines[text % 2]
                    .clone()
                    .unwrap_or_default(),
                area,
                opacity,
            }
        };
        self.places(time).map(tag).collect()
    }

    /// Where they are, and how opaque, each with the position of its text in [`Tags::texts`].
    pub(super) fn places(&self, time: f32) -> impl Iterator<Item = (usize, Rect, f32)> + '_ {
        let place = move |(actor, tag): (usize, &Tagged)| {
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
            let is_away = tag.is_away[first as usize % count];
            tag.lines[usize::from(is_away)].as_ref()?;
            let area = tag.area(tag.side, &bird, self.canvas).0;
            (opacity > 0.01).then_some((2 * actor + usize::from(is_away), area, opacity))
        };
        self.birds.iter().enumerate().filter_map(place)
    }
}

/// A bird that stays in its place, as in a collage.
#[derive(Debug, Clone)]
pub struct Still {
    /// What its tag can say, the longest text first. All but the last one are only used if the bird is about as wide.
    pub texts: Vec<String>,
    /// The box around the bird as it is in its photo, on the canvas.
    pub area: Rect,
}

/// The tags of birds that stay in their places, in collages where they are close together. Each is nearer to its own bird than
/// to all others, and covers no bird, no other tag and none of the places that are `taken`, so some birds may have none.
/// `size` measures the box around a text, and `distance` how far a point of the canvas is from a bird, or from the room in
/// which it moves.
pub fn beside(
    canvas: Point,
    birds: &[Still],
    taken: &[Rect],
    size: impl Fn(&str) -> Point,
    distance: impl Fn(usize, Point) -> f32,
) -> Vec<Tag> {
    let is_clear = |actor: usize, away: f32, place: &Rect| {
        let clear = (CLEAR * place.size().y).max(1.5 * away);
        let mut others = (0..birds.len()).filter(|other| *other != actor);
        others.all(|other| edge(place).iter().all(|at| distance(other, *at) > clear))
    };
    let mut all = Vec::new();
    for (actor, Still { texts, area }) in birds.iter().enumerate() {
        let mut places = Vec::new();
        for (k, text) in texts.iter().enumerate() {
            let size = size(text);
            if k + 1 < texts.len() && size.x > 1.1 * area.size().x {
                continue;
            }
            let mut around = around(area, size, canvas, |at| distance(actor, at));
            around.retain(|(away, place)| is_clear(actor, *away, place));
            places.extend(around.into_iter().map(|(_, place)| (text, place)));
        }
        all.push((actor, places));
    }
    // Birds with little room around them come first.
    all.sort_by_key(|(_, places)| places.len());
    let mut tags: Vec<Tag> = Vec::new();
    for (actor, places) in all {
        let is_free = |(_, place): &(&String, Rect)| {
            let near = place.grown(0.5 * GAP * place.size().y);
            let mut full = taken.iter().chain(tags.iter().map(|tag| &tag.area));
            full.all(|other| shared(&near, other) == 0.0)
        };
        let found = places.into_iter().find(is_free);
        tags.extend(found.map(|(text, area)| Tag {
            actor,
            lines: vec![text.clone()],
            area,
            opacity: 1.0,
        }));
    }
    tags.sort_by_key(|tag| tag.actor);
    tags
}

/// Like [`beside`], but either all birds have a tag, with the last of their texts if that takes less room, or none has. If some
/// had none, people would wonder what is different about them.
pub fn beside_all(
    canvas: Point,
    birds: &[Still],
    size: impl Fn(&str) -> Point,
    distance: impl Fn(usize, Point) -> f32,
) -> Vec<Tag> {
    let short = Vec::from_iter(birds.iter().map(|bird| Still {
        texts: bird.texts.last().cloned().into_iter().collect(),
        area: bird.area,
    }));
    let tags = [birds, &short].into_iter().find_map(|birds| {
        let tags = beside(canvas, birds, &[], &size, &distance);
        (tags.len() == birds.len()).then_some(tags)
    });
    tags.unwrap_or_default()
}

/// What the tag of a bird in a collage can say, the longest text first: the two most important facts that decide how it moves.
pub fn texts(reasons: &[Reason]) -> Vec<String> {
    let known = reasons.iter().filter(|why| why.text.is_some());
    let known = Vec::from_iter(known.take(2).map(|why| why.known.as_str()));
    (1..=known.len())
        .rev()
        .map(|count| known[..count].join(" · "))
        .collect()
}

impl Scene {
    /// Writes the tags of a moment on a picture of it, which can have any size.
    pub fn explain(&self, picture: &mut RgbaImage, skins: &[Skin], time: f32) {
        let times = picture.width() as f32 / self.size[0] as f32;
        let writer = Writer::new(picture.height() as f32);
        let tags = Tags::new(self, skins, |lines| writer.size(lines) / times);
        for tag in tags.at(time) {
            writer.plate(
                picture,
                &tag.lines,
                &tag.area.map(|p| p * times),
                tag.opacity,
            );
        }
    }

    /// Writes why they move beside the birds of a collage, on what is above them.
    pub fn label(&mut self, birds: &[Bird], skins: &[Skin]) {
        /// The room that beating wings need, in units.
        const BEAT: f32 = 0.15;
        let size = self.canvas();
        let writer = Writer::new(size.y);
        let places = self.at(0.0, skins).into_iter();
        let places = Vec::from_iter(places.map(|shown| shown.seat()));
        let still = places.iter().map(|place| Still {
            texts: texts(&self.actors[place.bird].reasons),
            area: place.bounds(&birds[place.bird]),
        });
        let distance = |bird: usize, at: Point| {
            let place = &places[bird];
            let outline = &birds[place.bird].outline;
            let flaps = skins[place.bird].rig.flaps;
            let room = if flaps { BEAT } else { 0.0 };
            (outline.distance(place.frame().to_bird(at)) - room) * place.size
        };
        let still = Vec::from_iter(still);
        let tags = beside_all(size, &still, |text| writer.size(&[text]), distance);
        let above = self
            .paper
            .iter_mut()
            .filter_map(|paper| paper.above.as_mut());
        for above in above {
            for tag in &tags {
                writer.plate(above, &tag.lines, &tag.area, tag.opacity);
            }
        }
    }
}

/// Writes on the picture of a collage why its birds are there, so large and turned like that: the two most important reasons.
/// Most birds have no room for a tag beside them, so it can lie on its own bird, but not on a face. Some birds may have none.
pub fn on_birds(picture: &mut RgbaImage, birds: &[Bird], arrangement: &Arrangement) {
    /// The letters, compared with those of a scene, in which birds are smaller.
    const LETTERS: f32 = 0.7;
    /// So many places are tried from side to side of a bird, and from top to bottom.
    const TRIES: i32 = 12;
    /// So many points of a tag are compared with the birds.
    const ACROSS: usize = 6;
    const DOWN: usize = 4;
    /// What it costs to cover heads and texts, other birds and its own bird, compared with being as far from the middle of its bird
    /// as that is large.
    const KEPT: f32 = 20.0;
    const OTHER: f32 = 4.0;
    const OWN: f32 = 0.5;
    /// A tag that costs more would hide too much, or nobody would know which bird it belongs to.
    const MOST: f32 = 2.5;
    let Arrangement {
        places,
        reasons,
        setting,
        ..
    } = arrangement;
    let canvas = Point::new(picture.width() as f32, picture.height() as f32);
    let writer = Writer::new(LETTERS * canvas.y);
    let heads = places.iter().filter_map(|place| {
        let (middle, size) = birds[place.bird].head?;
        let (at, reach) = (place.frame().to_canvas(middle), 0.5 * size * place.size);
        Some(Rect::around([at]).grown(reach))
    });
    let texts = setting.captions.iter().map(Caption::bounds);
    let kept = Vec::from_iter(heads.chain(texts));
    let mut tags: Vec<Rect> = Vec::new();
    for (k, place) in places.iter().enumerate() {
        let is_first = places[..k].iter().all(|other| other.bird != place.bird);
        let bounds = place.bounds(&birds[place.bird]);
        // A tag that is larger than its bird could belong to any bird.
        let area = |size: Point| size.x * size.y;
        let lines = Some(facts(&reasons[place.bird], 2));
        let lines = lines.filter(|lines| area(writer.size(lines)) < area(bounds.size()));
        let lines = lines.unwrap_or_else(|| facts(&reasons[place.bird], 1));
        if !is_first || lines.is_empty() {
            continue;
        }
        let size = writer.size(&lines);
        // At the ends, the tag is beside its bird.
        let room = (bounds.size() + size) / TRIES as f32;
        // How much of this area a bird fills.
        let filled = |other: &Place, area: &Rect| {
            let outline = &birds[other.bird].outline;
            let points = (0..ACROSS * DOWN).map(|k| {
                let [x, y] = [k % ACROSS, k / ACROSS].map(|k| k as f32);
                let at = Point::new(x / (ACROSS - 1) as f32, y / (DOWN - 1) as f32);
                Point::new(area.left + at.x * size.x, area.top + at.y * size.y)
            });
            let filled = points.filter(|at| outline.distance(other.frame().to_bird(*at)) < 0.0);
            filled.count() as f32 / (ACROSS * DOWN) as f32
        };
        let cost = |area: &Rect| {
            let hidden = kept.iter().map(|one| shared(area, one)).sum::<f32>();
            let birds = places.iter().map(|other| match other.bird == place.bird {
                true => OWN * filled(other, area),
                false => OTHER * filled(other, area),
            });
            let far = (area.center() - place.at).length() / place.size;
            KEPT * hidden + birds.sum::<f32>() + far
        };
        let areas = (-TRIES..=TRIES).flat_map(|y| (-TRIES..=TRIES).map(move |x| (x, y)));
        let areas = areas.map(|(x, y)| {
            let at = place.at + Point::new(x as f32 * room.x, y as f32 * room.y) / 2.0;
            Rect::around([at - size / 2.0, at + size / 2.0])
        });
        let is_free = |area: &Rect| {
            let is_in = area.left >= 0.0 && area.top >= 0.0;
            let is_in = is_in && area.right <= canvas.x && area.bottom <= canvas.y;
            is_in && tags.iter().all(|other| shared(area, other) == 0.0)
        };
        let areas = areas.filter(is_free).map(|area| (cost(&area), area));
        let best = areas.min_by(|a, b| a.0.total_cmp(&b.0));
        if let Some((_, area)) = best.filter(|(cost, _)| *cost < MOST) {
            writer.plate(picture, &lines, &area, 1.0);
            tags.push(area);
        }
    }
}

/// The most important reasons of a bird in a collage in few words, in short lines.
fn facts(reasons: &[Reason], most: usize) -> Vec<String> {
    const LONG: usize = 24;
    let told = reasons.iter().filter(|why| why.text.is_some()).take(most);
    let wrapped = told.flat_map(|why| {
        let fact = format!("{} → {}", why.known, why.so.to_lowercase());
        let mut lines = vec![String::new()];
        for word in fact.split(' ') {
            let line = lines.last_mut().expect("there is a line");
            match line.chars().count() + word.chars().count() {
                0..LONG if line.is_empty() => *line += word,
                0..LONG => *line += &format!(" {word}"),
                _ => lines.push(word.into()),
            }
        }
        lines
    });
    wrapped.collect()
}

/// Places for a tag of this size at a bird, the best one first, and how far each is from the bird. That is below its middle if
/// possible, and otherwise at another side.
fn around(
    bird: &Rect,
    size: Point,
    canvas: Point,
    away: impl Fn(Point) -> f32,
) -> Vec<(f32, Rect)> {
    let (gap, step) = (GAP * size.y, STEP * size.y);
    let first = Point::new(bird.center().x - size.x / 2.0, bird.bottom + gap);
    let aside = (((bird.size().x + size.x) / 2.0 + gap) / step).ceil() as i32;
    let up = ((bird.size().y + size.y + 2.0 * gap) / step).ceil() as i32;
    let corners = (0..=up)
        .flat_map(|up| (-aside..=aside).map(move |aside| Point::new(aside as f32, -up as f32)));
    let mut places = Vec::new();
    for corner in corners.map(|by| first + by * step) {
        let place = Rect::around([corner, corner + size]);
        let is_in = place.left >= gap
            && place.top >= gap
            && place.right <= canvas.x - gap
            && place.bottom <= canvas.y - gap;
        if !is_in {
            continue;
        }
        let away = edge(&place).map(&away).into_iter().fold(f32::MAX, f32::min);
        let high = away / size.y;
        let off = (place.center() - bird.center()) * (1.0 / size.y);
        if (GAP..FAR).contains(&high) {
            let above = if off.y < 0.0 { 1.0 } else { 0.0 };
            places.push((high + 0.1 * off.x.abs() + above, away, place));
        }
    }
    places.sort_by(|a, b| a.0.total_cmp(&b.0));
    Vec::from_iter(places.into_iter().map(|(_, away, place)| (away, place)))
}

/// Points at the upper and lower edge of a tag.
fn edge(tag: &Rect) -> [Point; 12] {
    let size = tag.size();
    std::array::from_fn(|k| {
        let (column, row) = ((k % 6) as f32, (k / 6) as f32);
        Point::new(tag.left + column / 5.0 * size.x, tag.top + row * size.y)
    })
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
    /// Why it is this picture, unless somebody has chosen it, and the box around this text, in the lower left corner. `size` is
    /// that of [`Tags::new`].
    pub fn note(&self, size: impl Fn(&[String]) -> Point) -> Option<(&str, Rect)> {
        let why = self.reasons.iter().find(|why| why.from == Source::Photo)?;
        let size = size(std::slice::from_ref(&why.known));
        let corner = Point::new(0.5 * size.y, self.size[1] as f32 - 1.5 * size.y);
        Some((&why.known, Rect::around([corner, corner + size])))
    }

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
            let wires = self
                .perches
                .iter()
                .map(|wire| wire.at(wire.length() / 2.0).y);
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
        let (camera, canvas) = (self.camera(), self.canvas());
        let apart = 0.022 * canvas.x.min(canvas.y);
        let route = |actor: &Actor| {
            let skin = &skins[actor.bird];
            let mut points: Vec<Point> = Vec::new();
            let count = (self.long() * 25.0) as usize;
            for k in 0..count {
                let time = k as f32 / 25.0;
                let shown = actor.at(time, &camera, skin);
                let Some(shown) = shown.filter(|shown| !shown.is_outside(canvas)) else {
                    continue;
                };
                let way = actor.script.route.state(time, self.long(), actor.body.size);
                let at = match way {
                    // Steps and hops don't belong to the route.
                    Some(state) if shown.bird == actor.bird => camera.to_canvas(state.at),
                    _ => shown.at,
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

    /// Faint lines at the edges of the water and of the ground and where birds sit, and dots along the routes. They are behind all birds and never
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
            // Wires can be seen anyway.
            for perch in self.perches.iter().filter(|perch| !perch.is_drawn) {
                let count = (perch.length() / (2.0 * DASH * scale)) as usize;
                for begin in (0..=count).map(|k| 2.0 * k as f32 * DASH * scale) {
                    let ends = [begin, begin + DASH * scale].map(|along| perch.at(along));
                    let dash = ends.map(|at| (at + Point::new(0.0, *lower * scale), *opacity));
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The tags of birds like coins with this radius.
    fn tags(canvas: Point, middles: &[Point], radius: f32) -> Vec<Tag> {
        let still = middles.iter().map(|middle| Still {
            texts: vec!["Sitting · Tail visible".into(), "Sitting".into()],
            area: Rect::around([*middle]).grown(radius),
        });
        let still = Vec::from_iter(still);
        let size = |text: &str| Point::new(6.0 * text.chars().count() as f32, 16.0);
        let distance = |bird: usize, at: Point| (at - middles[bird]).length() - radius;
        let tags = beside(canvas, &still, &[], size, distance);
        for (k, tag) in tags.iter().enumerate() {
            let away = |bird: usize| {
                let away = edge(&tag.area).map(|at| distance(bird, at));
                away.into_iter().fold(f32::MAX, f32::min)
            };
            assert!(away(tag.actor) > 0.0);
            let mut others = (0..middles.len()).filter(|bird| *bird != tag.actor);
            assert!(others.all(|bird| away(bird) > away(tag.actor)));
            let mut before = tags[..k].iter();
            assert!(before.all(|other| shared(&other.area, &tag.area) == 0.0));
            let whole = Rect::around([Point::default(), canvas]);
            assert!(shared(&tag.area, &whole) > 0.999);
        }
        tags
    }

    #[test]
    fn tags_are_nearest_to_their_own_birds() {
        let canvas = Point::new(600.0, 400.0);
        let at = Point::new;
        let one = tags(canvas, &[at(300.0, 200.0)], 80.0);
        assert!(one[0].lines[0].len() > 10 && one[0].area.top > 280.0);
        // At the lower edge there is no room below it.
        let low = tags(canvas, &[at(300.0, 318.0)], 80.0);
        assert_eq!(low.len(), 1);
        let pair = tags(canvas, &[at(200.0, 120.0), at(200.0, 284.0)], 80.0);
        assert_eq!(pair.len(), 2);
        // Small birds have shorter texts.
        let small = tags(canvas, &[at(300.0, 200.0)], 30.0);
        assert_eq!(small[0].lines, ["Sitting"]);
        // Nothing is beside a bird that fills the canvas.
        assert!(tags(canvas, &[at(300.0, 200.0)], 390.0).is_empty());
    }
}
