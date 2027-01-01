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

use anyhow::{ensure, Context, Result};
use image::{Rgba, RgbaImage};
use serde::{Deserialize, Serialize};

use self::border::{Borders, Frieze};
use self::fit::{Fit, Look, Repeat, Search};
use self::kaleidoscope::{Head, Kaleidoscope, Source};
use self::mosaic::Mosaic;
use self::rosette::Rosette;
use crate::bird::Bird;
use crate::dial::{Dial, Dials};
use crate::draw::Finish;
use crate::geometry::Point;
use crate::ground::{liveliness, suiting};
use crate::place::Place;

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
    /// Whether birds that interlock may be mirrored.
    pub may_mirror: bool,
    /// See [`Finish::border`] and [`Finish::shadow`].
    pub border: f32,
    pub shadow: f32,
    /// Position of the large bird that is made of the others, or of the only one that another pattern repeats.
    pub star: Option<usize>,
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
            star: None,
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

    /// Draws a pattern of the birds that suit it best. `progress` gets the fraction of the work that is done,
    /// and stops it by returning `false`, which is reported as an error.
    pub fn picture(
        self,
        birds: &[Bird],
        size: [u32; 2],
        choices: &Choices,
        progress: &dyn Fn(f32) -> bool,
    ) -> Result<Drawn> {
        ensure!(!birds.is_empty(), "there are no birds");
        let alone = choices.star.filter(|star| *star < birds.len());
        let takes_all = matches!(self, Self::Fit | Self::Escher | Self::Mosaic);
        if let Some(star) = alone.filter(|_| birds.len() > 1 && !takes_all) {
            let choices = Choices {
                star: Some(0),
                ..choices.clone()
            };
            let Drawn { picture, .. } =
                self.picture(&birds[star..=star], size, &choices, progress)?;
            return Ok(Drawn {
                picture,
                birds: vec![star],
            });
        }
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
        let (picture, chosen) = match self {
            Self::Rosette => {
                let mut rosette = Rosette::variant(birds, seed, dials.count(Dial::Rings));
                for ring in &mut rosette.rings {
                    ring.count = choices.copies.unwrap_or(ring.count);
                    ring.lean = dials.get(Dial::Lean).unwrap_or(ring.lean);
                    if let Some(is_facing) = dials.is_on(Dial::Facing) {
                        ring.is_paired = is_facing;
                        ring.count += usize::from(is_facing) * (ring.count % 2);
                    }
                    let distance = choices.spacing.map(|spacing| 1.0 + spacing / 0.4);
                    ring.distance = distance.or(ring.distance);
                }
                let chosen = Vec::from_iter(rosette.rings.iter().map(|ring| ring.bird));
                (rosette.picture(birds, size, &finish(&chosen)), chosen)
            }
            Self::Flower | Self::Tiles => {
                let bird = alone.unwrap_or_else(|| match choices.piece {
                    Some(piece) => nearest(birds, piece.at),
                    None => best_head(birds),
                });
                let ground = finish(&[bird]).ground;
                let ground = ground.context("flowers and tiles cannot be transparent")?;
                let source = Source::on_plain(&birds[bird], ground);
                let piece = source.piece(self == Self::Tiles, choices);
                (source.picture(&piece, size), vec![bird])
            }
            Self::Fit | Self::Escher => {
                let (fit, look) = self.fit(birds, choices);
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
                let finish = finish(&fit.birds);
                (found.picture(birds, size, &look, &finish), fit.birds)
            }
            Self::Mosaic => {
                let usual = Mosaic::of(birds);
                let mosaic = Mosaic {
                    bird: choices.star.unwrap_or(usual.bird).min(birds.len() - 1),
                    seed,
                    size: choices.copies.map_or(usual.size, Mosaic::size_for),
                    tint: dials.get(Dial::Tint).unwrap_or(usual.tint),
                    close: dials.get(Dial::Close).unwrap_or(usual.close),
                    face: dials.get(Dial::Face).unwrap_or(usual.face),
                    ..usual
                };
                let picture = mosaic.picture(birds, size, &finish(&[mosaic.bird]));
                (picture, (0..birds.len()).collect())
            }
            Self::Border => {
                let mut borders = Borders::of(birds, size, choices.copies);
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
                (borders.picture(birds, size, &finish(&chosen)), chosen)
            }
        };
        ensure!(progress(1.0), "stopped");
        Ok(Drawn {
            picture,
            birds: chosen,
        })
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
        let alone = choices.star.filter(|star| *star < birds.len());
        let (mut fit, mut look) = if self == Self::Escher {
            Fit::alternating(alone.unwrap_or_else(|| best(birds, 1)[0]))
        } else {
            let usual = Fit::of(birds, dials.count(Dial::Birds));
            let birds = alone.map_or(usual.birds, |star| vec![star]);
            (Fit { birds, ..usual }, Look::default())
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
pub fn best_head(birds: &[Bird]) -> usize {
    let has_head = |bird: &usize| Head::of(&birds[*bird].about).is_some();
    let best = best(birds, birds.len());
    best.iter().copied().find(has_head).unwrap_or(best[0])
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
        let birds = made_up::birds(3);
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
    fn a_piece_can_be_chosen_by_hand() -> Result<()> {
        let birds = made_up::birds(3);
        for (pattern, way) in [(Pattern::Flower, Way::Flower(5)), (Pattern::Tiles, Way::P4)] {
            let draw = |piece| {
                let choices = Choices {
                    ground: Ground::Plain([250, 240, 230]),
                    star: Some(1),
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
}
