//! Patterns: a bird, or a few, repeated until they look like something else.
//!
//! Each pattern has a small struct with what a person can choose. Its function `of` finds good values for
//! some birds, and `picture` draws it. Drawing a small picture is fast enough to follow a slider.
//!
//! * [`rosette`] has rings of birds, each of which lies on the next all the way round.
//! * [`kaleidoscope`] has flowers of heads and wallpaper, both cut from a photo.
//! * [`fit`] has birds that interlock like pieces of a puzzle.
//! * [`mosaic`] is a bird made of birds.
//! * [`border`] has friezes.
//!
//! They can also be [printed](crate::print), with [`Scene::new`](crate::print::Scene::new).

pub mod border;
pub mod fit;
pub mod kaleidoscope;
pub mod mosaic;
pub mod rosette;

use std::cell::Cell;
use std::collections::BTreeSet;

use anyhow::{ensure, Context, Result};
use image::{Rgba, RgbaImage};
use serde::{Deserialize, Serialize};

use self::border::{Borders, Frieze};
use self::fit::{Fit, Look, Repeat, Search};
use self::kaleidoscope::{Head, Kaleidoscope, Source, Way};
use self::mosaic::Mosaic;
use self::rosette::Rosette;
use crate::bird::Bird;
use crate::dial::{Dial, Dials};
use crate::draw::Finish;
use crate::flaw::LEFT_OUT;
use crate::geometry::{Point, Rect};
use crate::ground::{liveliness, suiting};
use crate::place::Place;
use crate::reason::{self, number, Reason};
pub use rosette::Around;

/// The patterns, for programs that offer them by name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Pattern {
    /// A ring of one bird, or a mandala of up to three.
    Rosette,
    /// A flower whose petals are heads.
    Flower,
    /// Wallpaper from a piece of a photo.
    Tiles,
    /// One to three birds that interlock.
    Fit,
    /// One bird that interlocks with itself, on light and dark.
    Escher,
    /// A bird made of birds.
    Mosaic,
    /// Friezes, one above the other.
    Border,
}

/// What is behind the birds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Ground {
    /// A strong color that suits the birds.
    #[default]
    Suiting,
    Transparent,
    Plain([u8; 3]),
}

/// What a person can choose. Whatever is `None` depends on the pattern and the birds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Choices {
    pub ground: Ground,
    /// Birds in each ring, petals of the flower, flowers from side to side, rows of borders, or about how many
    /// birds there are with the others.
    pub copies: Option<usize>,
    /// The gap between birds, as a fraction of their size. Negative if they overlap. A rosette with -0.4 is as
    /// close as leaves the faces free. The flower, tiles and the mosaic do not use it.
    pub spacing: Option<f32>,
    /// By how many degrees birds that interlock may be turned.
    pub max_turn: Option<f32>,
    /// Whether left and right may be swapped in a bird. Not every pattern can do without: see [`Pattern::needs_mirrors`].
    pub may_mirror: bool,
    /// See [`Finish::border`] and [`Finish::shadow`].
    pub border: f32,
    pub shadow: f32,
    /// Positions of the birds that a person has chosen, in their order: the large one that is made of the others, or the only
    /// ones that another pattern repeats. Those after [`Pattern::most_stars`] don't count. Without any, the pattern chooses.
    pub stars: Vec<usize>,
    /// The piece of the photo that the flower or the tiles repeat. The number of `copies` is not taken from here.
    pub piece: Option<Kaleidoscope>,
    /// How birds interlock, if it is known from a [search](Pattern::search).
    pub repeat: Option<Repeat>,
    /// Another number gives another picture, but the first is the best guess.
    pub seed: u64,
    /// What else this pattern has to adjust.
    pub dials: Dials,
}

impl Default for Choices {
    fn default() -> Self {
        Self {
            ground: Ground::default(),
            copies: None,
            spacing: None,
            stars: Vec::new(),
            piece: None,
            repeat: None,
            max_turn: None,
            may_mirror: true,
            border: 0.0,
            shadow: 0.0,
            seed: 0,
            dials: Dials::default(),
        }
    }
}

/// A drawn pattern.
#[derive(Debug, Clone, PartialEq)]
pub struct Drawn {
    pub picture: RgbaImage,
    /// Positions of the birds that it shows.
    pub birds: Vec<usize>,
    /// The number of birds in each ring of a rosette, and the gap between those in the outermost, as in [`Choices`]. Other
    /// patterns decide nothing that depends on the birds.
    pub ring: Option<(usize, f32)>,
    /// The bird that is made of the others.
    pub large: Option<usize>,
    /// Where its birds are, from back to front, if it has few enough of them to draw each as an object. Other patterns have
    /// none: they are made of hundreds of birds, or of pieces of a picture.
    pub layers: Vec<Layer>,
    /// How these birds look.
    pub finish: Finish,
    /// For each bird, why it isn't there, or why the others are made of it. Empty for others that the pattern has chosen.
    pub reasons: Vec<Vec<Reason>>,
}

/// Some birds of a pattern.
#[derive(Debug, Clone, PartialEq)]
pub struct Layer {
    /// An area in another color than the rest of the canvas.
    pub ground: Option<(Rect, [u8; 3])>,
    pub places: Vec<Place>,
    /// If they are in a ring, no order from back to front is right everywhere.
    pub ring: Option<Around>,
}

impl Pattern {
    pub const ALL: [Self; 7] = [
        Self::Rosette,
        Self::Flower,
        Self::Tiles,
        Self::Fit,
        Self::Escher,
        Self::Mosaic,
        Self::Border,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Rosette => "rosette",
            Self::Flower => "flower",
            Self::Tiles => "tiles",
            Self::Fit => "fit",
            Self::Escher => "escher",
            Self::Mosaic => "mosaic",
            Self::Border => "border",
        }
    }

    /// Whether [`Source`] can cut the pattern from a photo. This is usually more beautiful than from a cutout.
    pub fn is_from_photo(self) -> bool {
        matches!(self, Self::Flower | Self::Tiles)
    }

    /// Whether the pattern leaves nothing of its background to be seen.
    pub fn fills_canvas(self) -> bool {
        self.is_from_photo() || self == Self::Escher
    }

    /// Whether left and right have to be swapped in some birds, because of the pattern itself or of how somebody has adjusted it.
    pub fn needs_mirrors(self, dials: &Dials) -> bool {
        match self {
            Self::Flower => true,
            Self::Tiles => {
                let way = dials.choice(Dial::Symmetry).map(|k| Way::WALLPAPER[k]);
                way.is_none_or(Way::is_mirrored)
            }
            Self::Rosette => dials.is_on(Dial::Facing) == Some(true),
            Self::Border => {
                let frieze = dials.choice(Dial::Frieze).map(|k| Frieze::ALL[k]);
                frieze.is_some_and(Frieze::has_mirrored)
            }
            Self::Fit | Self::Escher | Self::Mosaic => false,
        }
    }

    /// How many birds a person can choose for a picture of this size. Borders have one for each of their rows, of which there
    /// are `copies`, or as many as fill the picture.
    pub fn most_stars(self, size: [u32; 2], copies: Option<usize>) -> usize {
        match self {
            Self::Rosette => rosette::BIRDS,
            Self::Fit => fit::MOST,
            Self::Border => Borders::count(size, copies),
            Self::Flower | Self::Tiles | Self::Escher | Self::Mosaic => 1,
        }
    }

    /// The birds that a person has chosen, each of them once.
    fn stars(self, birds: &[Bird], size: [u32; 2], choices: &Choices) -> Vec<usize> {
        let mut stars = Vec::new();
        for &star in &choices.stars {
            if star < birds.len() && !stars.contains(&star) {
                stars.push(star);
            }
        }
        stars.truncate(self.most_stars(size, choices.copies));
        stars
    }

    /// Draws a pattern of the birds that suit it best, or of the chosen ones. `progress` gets the fraction of the work that is done,
    /// and stops it by returning `false`, which is reported as an error.
    pub fn picture(
        self,
        birds: &[Bird],
        size: [u32; 2],
        choices: &Choices,
        progress: &dyn Fn(f32) -> bool,
    ) -> Result<Drawn> {
        ensure!(!birds.is_empty(), "there are no birds");
        ensure!(
            choices.may_mirror || !self.needs_mirrors(&choices.dials),
            "{} needs mirrored birds",
            self.name()
        );
        let stars = self.stars(birds, size, choices);
        let mut decided = None;
        let finish = |chosen: &[usize]| Finish {
            border: choices.border,
            shadow: choices.shadow,
            ground: match choices.ground {
                Ground::Suiting => {
                    let chosen = Vec::from_iter(chosen.iter().map(|bird| &birds[*bird]));
                    suiting(&chosen).first().copied()
                }
                Ground::Transparent => None,
                Ground::Plain(color) => Some(color),
            },
            ..Finish::PLAIN
        };
        let (seed, dials) = (choices.seed, &choices.dials);
        let (mut large, mut layers, mut look) = (None, Vec::new(), Finish::PLAIN);
        let (picture, chosen) = match self {
            Self::Rosette => {
                let mut rosette = Rosette::variant(birds, &stars, seed, dials.count(Dial::Rings));
                for ring in &mut rosette.rings {
                    ring.is_paired &= choices.may_mirror;
                    ring.count = choices.copies.unwrap_or(ring.count);
                    ring.lean = dials.get(Dial::Lean).unwrap_or(ring.lean);
                    if let Some(is_facing) = dials.is_on(Dial::Facing) {
                        ring.is_paired = is_facing;
                        ring.count += usize::from(is_facing) * (ring.count % 2);
                    }
                    let distance = choices
                        .spacing
                        .map(|spacing| 1.0 + spacing / rosette::OVERLAP);
                    ring.distance = distance.or(ring.distance);
                }
                let chosen = Vec::from_iter(rosette.rings.iter().map(|ring| ring.bird));
                look = finish(&chosen);
                let (rings, distance) = rosette.layers(birds, size);
                let outermost = rosette.rings.first().zip(distance);
                let gap = |distance| (distance - 1.0) * rosette::OVERLAP;
                decided = outermost.map(|(ring, distance)| (ring.count, gap(distance)));
                let picture = rosette::drawn(&rings, birds, size, &look);
                layers = rings;
                (picture, chosen)
            }
            Self::Flower | Self::Tiles => {
                let bird = match (stars.first(), choices.piece) {
                    (Some(star), _) => *star,
                    (None, Some(piece)) => nearest(birds, piece.at),
                    (None, None) => best_head(birds),
                };
                let ground = finish(&[bird]).ground;
                let ground = ground.context("flowers and tiles cannot be transparent")?;
                let source = Source::on_plain(&birds[bird], ground);
                let piece = source.piece(self == Self::Tiles, choices);
                (source.picture(&piece, size), vec![bird])
            }
            Self::Fit | Self::Escher => {
                let (fit, tones) = self.fit(birds, choices);
                let is_known = |place: &Place| place.bird < birds.len();
                let found = match &choices.repeat {
                    Some(known) if known.places.iter().all(is_known) => known.clone(),
                    _ => {
                        let is_stopped = Cell::new(false);
                        let found = fit.search(birds, seed, &mut |done, _| {
                            is_stopped.set(!progress(done));
                            !is_stopped.get()
                        })?;
                        ensure!(!is_stopped.get(), "stopped");
                        found
                    }
                };
                look = finish(&fit.birds);
                let (picture, layer) = found.drawn(birds, size, &tones, &look);
                layers.extend(layer);
                (picture, fit.birds)
            }
            Self::Mosaic => {
                let usual = Mosaic::of(birds, stars.first().copied());
                let mosaic = Mosaic {
                    seed,
                    count: choices.copies.unwrap_or(usual.count),
                    close: dials.get(Dial::Close).unwrap_or(usual.close),
                    face: dials.get(Dial::Face).unwrap_or(usual.face),
                    may_mirror: choices.may_mirror,
                    ..usual
                };
                large = Some(mosaic.bird);
                mosaic.picture(birds, size, &finish(&[mosaic.bird]))
            }
            Self::Border => {
                let all = Frieze::ALL.into_iter();
                let all = all.filter(|frieze| choices.may_mirror || !frieze.has_mirrored());
                let all = Vec::from_iter(all);
                let mut borders = Borders::with(birds, &stars, size, choices.copies, &all);
                let frieze = dials.choice(Dial::Frieze).map(|k| Frieze::ALL[k]);
                for band in &mut borders.0 {
                    band.frieze = frieze.unwrap_or(band.frieze);
                    band.distance = choices
                        .spacing
                        .map_or(band.distance, |spacing| 1.0 + spacing);
                    if choices.ground != Ground::Suiting {
                        band.ground = None;
                    }
                }
                let chosen = Vec::from_iter(borders.0.iter().map(|band| band.bird));
                look = finish(&chosen);
                layers = borders.layers(birds, size);
                (borders.picture(birds, size, &look), chosen)
            }
        };
        ensure!(progress(1.0), "stopped");
        let reason = |k: usize| self.why(k, large, &chosen, &stars);
        let reasons = (0..birds.len()).map(|k| Vec::from_iter(reason(k)));
        Ok(Drawn {
            reasons: reasons.collect(),
            picture,
            birds: chosen,
            ring: decided,
            large,
            layers,
            finish: look,
        })
    }

    /// Why a bird is in a pattern of the `shown` ones or not. A person has chosen the `stars`.
    fn why(
        self,
        bird: usize,
        large: Option<usize>,
        shown: &[usize],
        stars: &[usize],
    ) -> Option<Reason> {
        let own = |so: &str| Reason::new("Your choice", reason::Source::Person, so);
        if large == Some(bird) {
            let so = "Is made of the others";
            return Some(match stars.contains(&bird) {
                true => own(so).because("you chose it"),
                false => {
                    let known = "Clear head and colors that others have";
                    let reason = Reason::new(known, reason::Source::Photo, so);
                    reason.because("they can show its head best")
                }
            });
        }
        if shown.contains(&bird) {
            return stars
                .contains(&bird)
                .then(|| own("In the pattern").because("you chose it"));
        }
        if self == Self::Mosaic {
            let reason = Reason::new(
                "Colors don't suit the large bird",
                reason::Source::Photo,
                LEFT_OUT,
            );
            return Some(reason.because("the large bird has no place for its colors"));
        }
        if !stars.is_empty() {
            return Some(own(LEFT_OUT).because("you chose others"));
        }
        let different = BTreeSet::from_iter(shown).len();
        let birds = if different == 1 { "bird" } else { "birds" };
        let only = format!("this pattern only repeats {} {birds}", number(different));
        let reason = Reason::new(
            "Others suit the pattern better",
            reason::Source::Photo,
            LEFT_OUT,
        );
        Some(reason.because(&format!(
            "{only}, and beaker prefers sharp and colorful ones"
        )))
    }

    /// The search for how birds interlock, for a program that does other things between its steps. The best arrangement goes
    /// to [`Choices::repeat`]. Other patterns have none.
    pub fn search(self, birds: &[Bird], choices: &Choices) -> Result<Option<Search>> {
        ensure!(!birds.is_empty(), "there are no birds");
        let interlocks = matches!(self, Self::Fit | Self::Escher);
        let search = interlocks.then(|| self.fit(birds, choices).0.start(birds, choices.seed));
        search.transpose()
    }

    /// How birds should interlock, and how they look then.
    fn fit(self, birds: &[Bird], choices: &Choices) -> (Fit, Look) {
        let Choices { dials, .. } = choices;
        // The size only matters for borders.
        let stars = self.stars(birds, [1; 2], choices);
        let (mut fit, mut look) = if self == Self::Escher {
            Fit::alternating(
                stars
                    .first()
                    .map_or_else(|| best(birds, 1)[0], |star| *star),
            )
        } else {
            let mut fit = Fit::of(birds, dials.count(Dial::Birds));
            if !stars.is_empty() {
                fit.birds = stars;
            }
            (fit, Look::default())
        };
        fit.turn = choices.max_turn.unwrap_or(fit.turn);
        fit.may_mirror = choices.may_mirror;
        fit.space = choices.spacing.unwrap_or(fit.space);
        look.count = choices.copies.unwrap_or(look.count);
        look.has_tones = dials.is_on(Dial::Tones).unwrap_or(look.has_tones);
        (fit, look)
    }
}

/// The bird that is nearest to a point of its photo.
fn nearest(birds: &[Bird], at: Point) -> usize {
    let far = |bird: &Bird| {
        let part = bird.part();
        let near = Point::new(
            at.x.clamp(part.left, part.right),
            at.y.clamp(part.top, part.bottom),
        );
        (at - near).length()
    };
    let all = birds.iter().map(far).enumerate();
    let nearest = all.min_by(|a, b| a.1.total_cmp(&b.1));
    nearest.map_or(0, |(bird, _)| bird)
}

/// The distance between points that stand for a bird, in units.
const GRAIN: f32 = 0.05;

/// Points spread evenly over a bird, in units.
fn points(bird: &Bird) -> Vec<Point> {
    let bounds = crate::Rect::around(bird.outline.extremes.iter().copied());
    let steps = |low: f32, high: f32| {
        let count = ((high - low) / GRAIN) as i32;
        (0..=count).map(move |k| low + (k as f32 + 0.5) * GRAIN)
    };
    let rows = steps(bounds.top, bounds.bottom);
    let all = rows.flat_map(|y| steps(bounds.left, bounds.right).map(move |x| Point::new(x, y)));
    all.filter(|point| bird.outline.distance(*point) < 0.0)
        .collect()
}

/// How far a bird reaches from its middle, as a multiple of what a disc with its area would. It is about
/// 1.5 for a compact bird, and 2 or more for one with spread wings or long legs.
pub(crate) fn sprawl(bird: &Bird) -> f32 {
    let area = points(bird).len() as f32 * GRAIN * GRAIN;
    let far = bird.outline.extremes.iter().map(|point| point.length());
    far.fold(0.0, f32::max) / (area / std::f32::consts::PI).sqrt()
}

/// The birds that suit a pattern best, at most this many: whole, sharp and colorful ones that differ in color. The
/// best one comes first.
pub fn best(birds: &[Bird], count: usize) -> Vec<usize> {
    /// A bird in a color that is this far from those of the others, from 0 to 255, is different enough.
    const APART: f32 = 90.0;
    let score = |bird: &Bird| {
        let flaws = [
            bird.is_cut.contains(&true),
            bird.is_torn(),
            bird.about.others > 0,
            bird.face.is_empty(),
            bird.looks_at_us(),
        ];
        let flaws = flaws.into_iter().filter(|has| *has).count();
        // Most patterns do not show a bird larger than this, so more pixels do not help.
        let sharp = (bird.crisp() / 350.0).min(1.0);
        sharp * liveliness(&bird.pixels) * libm::powf(0.4, flaws as f32)
    };
    let scores = Vec::from_iter(birds.iter().map(score));
    let mut chosen: Vec<usize> = Vec::new();
    while chosen.len() < count.min(birds.len()) {
        let new = |bird: usize| {
            let from = |other: &usize| {
                let [one, two] = [birds[bird].color, birds[*other].color];
                let square: f32 = (0..3).map(|k| (one[k] - two[k]) * (one[k] - two[k])).sum();
                square.sqrt()
            };
            let apart = chosen.iter().map(from).fold(APART, f32::min) / APART;
            scores[bird] * (0.3 + 0.7 * apart)
        };
        let left = (0..birds.len()).filter(|bird| !chosen.contains(bird));
        // Of equal ones, the first.
        let next = left.map(|bird| (new(bird), bird));
        let next = next.reduce(|a, b| if b.0 > a.0 { b } else { a });
        chosen.extend(next.map(|(_, bird)| bird));
    }
    chosen
}

/// The bird that suits [`Pattern::Flower`] and [`Pattern::Tiles`] best: one with an eye and a bill, if there is one.
/// There must be a bird.
fn best_head(birds: &[Bird]) -> usize {
    first_head(birds, &best(birds, birds.len()))
}

/// The first one in the order of `ranked` that has an eye and a bill, or else the first.
pub(crate) fn first_head(birds: &[Bird], ranked: &[usize]) -> usize {
    let has_head = |bird: &usize| Head::of(&birds[*bird].about).is_some();
    ranked.iter().copied().find(has_head).unwrap_or(ranked[0])
}

/// A canvas with the background of a finish.
fn canvas([width, height]: [u32; 2], finish: &Finish) -> RgbaImage {
    let color = finish.ground.map(|[r, g, b]| Rgba([r, g, b, 255]));
    RgbaImage::from_pixel(width, height, color.unwrap_or(Rgba([0; 4])))
}

#[cfg(test)]
mod tests {
    use super::kaleidoscope::Way;
    use super::*;
    use crate::made_up;

    const SIZE: [u32; 2] = [150, 100];

    #[test]
    fn every_pattern_is_drawn_and_stays_the_same() -> Result<()> {
        let birds = made_up::birds(5);
        for pattern in Pattern::ALL {
            let choices = Choices {
                ground: Ground::Plain([250, 240, 230]),
                ..Choices::default()
            };
            let draw = || pattern.picture(&birds, SIZE, &choices, &|_| true);
            let (first, second) = (draw()?, draw()?);
            assert!(first.picture == second.picture, "{pattern:?} differs");
            assert_eq!(first.picture.dimensions(), SIZE.into(), "{pattern:?}");
            assert!(first.picture.pixels().all(|pixel| pixel.0[3] == 255));
            let ground = first.picture.get_pixel(0, 0);
            assert!(first.picture.pixels().any(|pixel| pixel != ground));
            assert!(first.birds.iter().all(|bird| *bird < birds.len()));
            for (k, reasons) in first.reasons.iter().enumerate() {
                let is_left_out = reasons.iter().any(|why| why.so == LEFT_OUT);
                assert_eq!(is_left_out, !first.birds.contains(&k), "{pattern:?}");
                assert!(reasons.iter().all(|why| why.from != reason::Source::Person));
            }
        }
        Ok(())
    }

    #[test]
    fn colorful_birds_come_first() {
        let mut birds = made_up::birds(8);
        let gray = |bird: &mut Bird| {
            let mut pixels = RgbaImage::clone(&bird.pixels);
            pixels.pixels_mut().for_each(|pixel| {
                let [.., opacity] = pixel.0;
                pixel.0 = [40, 40, 40, opacity];
            });
            bird.pixels = pixels.into();
        };
        birds[..5].iter_mut().for_each(gray);
        let mut chosen = best(&birds, 3);
        chosen.sort_unstable();
        assert_eq!(chosen, [5, 6, 7]);
    }

    #[test]
    fn a_ground_can_be_transparent_except_in_a_photo() {
        let birds = made_up::birds(2);
        for pattern in Pattern::ALL {
            let choices = Choices {
                ground: Ground::Transparent,
                ..Choices::default()
            };
            let drawn = pattern.picture(&birds, SIZE, &choices, &|_| true);
            assert_eq!(drawn.is_err(), pattern.is_from_photo(), "{pattern:?}");
        }
    }

    #[test]
    fn every_pattern_needs_a_bird_but_no_head() {
        let choices = Choices::default();
        for pattern in Pattern::ALL {
            assert!(pattern.picture(&[], SIZE, &choices, &|_| true).is_err());
            let drawn = pattern.picture(&[made_up::disc(20.0)], SIZE, &choices, &|_| true);
            assert!(drawn.is_ok(), "{pattern:?}");
        }
    }

    #[test]
    fn a_person_chooses_a_few_birds_or_one() -> Result<()> {
        let birds = made_up::birds(8);
        // One of them does not exist, and one is there twice.
        let stars = [6, 2, 9, 6, 4, 1, 0, 3];
        for pattern in Pattern::ALL {
            let choices = Choices {
                stars: stars.to_vec(),
                copies: Some(5),
                ground: Ground::Plain([250, 240, 230]),
                ..Choices::default()
            };
            let drawn = pattern.picture(&birds, SIZE, &choices, &|_| true)?;
            if pattern == Pattern::Mosaic {
                // The first is the large one, and others are there if they help to make it.
                assert!(drawn.birds.len() > 1 && drawn.birds.contains(&6));
                continue;
            }
            let chosen = match pattern {
                Pattern::Rosette => &[6, 2, 4][..],
                Pattern::Fit => &[6, 2, 4, 1],
                Pattern::Border => &[6, 2, 4, 1, 0],
                _ => &[6],
            };
            assert_eq!(drawn.birds, chosen, "{pattern:?}");
        }
        // Each of them has a ring, and the first is the outermost again if there are more.
        let rings = |count| Rosette::of(&birds, &[6, 2, 4], Some(count)).rings;
        let [few, many] = [1, 5].map(|count| rings(count).iter().map(|ring| ring.bird).collect());
        let (few, many): (Vec<_>, Vec<_>) = (few, many);
        assert_eq!((few, many), (vec![6, 2, 4], vec![6, 2, 4, 6, 2]));
        Ok(())
    }

    #[test]
    fn a_piece_can_be_chosen_by_hand() -> Result<()> {
        let birds = made_up::birds(3);
        for (pattern, way) in [(Pattern::Flower, Way::Flower(5)), (Pattern::Tiles, Way::P4)] {
            let draw = |piece| {
                let choices = Choices {
                    ground: Ground::Plain([250, 240, 230]),
                    stars: vec![1],
                    piece,
                    ..Choices::default()
                };
                pattern.picture(&birds, SIZE, &choices, &|_| true)
            };
            let piece = Kaleidoscope {
                way,
                at: Head::in_photo(&birds[1]).eye,
                side: 0.4,
                angle: 90.0,
                scale: 1.0,
            };
            let moved = Kaleidoscope {
                at: piece.at + Point::new(0.1, 0.0),
                ..piece
            };
            let pictures = [None, Some(piece), Some(moved)].map(draw);
            let [first, own, other] = pictures;
            let (first, own, other) = (first?.picture, own?.picture, other?.picture);
            assert!(first != own && own != other, "{pattern:?}");
        }
        Ok(())
    }

    #[test]
    fn birds_are_not_mirrored_if_nobody_wants_it() -> Result<()> {
        let birds = made_up::birds(3);
        let draw = |pattern: Pattern, adjusted: &[(Dial, f32)], seed, may_mirror| {
            let choices = Choices {
                ground: Ground::Plain([250, 240, 230]),
                dials: adjusted.iter().copied().collect(),
                seed,
                may_mirror,
                ..Choices::default()
            };
            pattern.picture(&birds, SIZE, &choices, &|_| true)
        };
        for pattern in Pattern::ALL {
            let is_fine = draw(pattern, &[], 0, false).is_ok();
            assert_eq!(is_fine, !pattern.is_from_photo(), "{pattern:?}");
        }
        for (pattern, adjusted, is_fine) in [
            (Pattern::Tiles, (Dial::Symmetry, 7.0), true),
            (Pattern::Tiles, (Dial::Symmetry, 1.0), false),
            (Pattern::Rosette, (Dial::Facing, 0.0), true),
            (Pattern::Rosette, (Dial::Facing, 1.0), false),
            (Pattern::Border, (Dial::Frieze, 1.0), false),
            (Pattern::Border, (Dial::Frieze, 4.0), true),
        ] {
            let found = draw(pattern, &[adjusted], 0, false).is_ok();
            assert_eq!(found, is_fine, "{pattern:?} {adjusted:?}");
        }
        // This one usually has pairs.
        let alone = draw(Pattern::Rosette, &[(Dial::Facing, 0.0)], 1, true)?;
        assert!(draw(Pattern::Rosette, &[], 1, true)? != alone);
        assert!(draw(Pattern::Rosette, &[], 1, false)?.ring.is_some());
        let without = Vec::from_iter(Frieze::ALL.into_iter().filter(|one| !one.has_mirrored()));
        assert_eq!(without, [Frieze::Hop, Frieze::SpinningHop]);
        Ok(())
    }

    #[test]
    fn a_rosette_says_what_it_has_decided() -> Result<()> {
        let birds = made_up::birds(3);
        let draw = |bird: usize, copies, spacing| {
            let choices = Choices {
                stars: vec![bird],
                copies,
                spacing,
                ..Choices::default()
            };
            Pattern::Rosette.picture(&birds, SIZE, &choices, &|_| true)
        };
        for bird in 0..birds.len() {
            let drawn = draw(bird, None, None)?;
            let (count, gap) = drawn.ring.context("it says nothing")?;
            assert!(draw(bird, Some(count), Some(gap))? == drawn, "{bird}");
            assert_eq!(draw(bird, Some(7), Some(0.0))?.ring, Some((7, 0.0)));
        }
        Ok(())
    }
}
