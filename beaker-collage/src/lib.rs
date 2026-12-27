//! Arranges cutouts of birds in one picture, by their outlines and by where they look.
//!
//! This crate does not open files, run models or draw windows, and it also works in a browser. The crate
//! `beaker` turns photos into [`Bird`]s and offers this crate as `beaker::collage`.
//!
//! ```
//! use beaker_collage::{arrange, draw, image::{Rgba, RgbaImage}, made_up, Finish, Layout, Style};
//!
//! // Real birds come from `beaker::collage::cut_out`, or from `Bird::new` with a cutout.
//! let birds = made_up::birds(7);
//! let style = Style::of(Layout::Ring);
//! let ring = arrange(&birds, [900, 600], &style, &|_| true)?;
//! let mut canvas = RgbaImage::from_pixel(ring.size[0], ring.size[1], Rgba([200, 215, 230, 255]));
//! draw(&mut canvas, &birds, &ring.places, &Finish::default());
//! # anyhow::Ok(())
//! ```
//!
//! # From a bird to a picture
//!
//! 1. A [`Bird`] has a picture, an outline, and what the detector and the classifier know about it
//!    ([`About`]). Its fields and methods answer every question about a single bird: where it looks
//!    ([`Bird::gaze`], `None` if it looks at us), on which sides it is cut off, how large it can be shown.
//! 2. [`arrange`] leaves out birds that would spoil the picture, and calls the module of a [`Layout`]
//!    with the others. The result is an [`Arrangement`]: one [`Place`] for each bird, from back to
//!    front. A place is a position, a size, a turn, and whether the bird is mirrored, and nothing else.
//! 3. [`draw()`] draws the birds at their places on any canvas. A window draws them itself, as textured
//!    quads ([`Place::corners`], [`draw::Sticker`]), and moves them with [`motion::Motion`].
//!
//! # Units
//!
//! Points on a bird are in units: the origin is its center of mass, and 1 is its size to the eye.
//! [`Place::size`] is the length of a unit in pixels of the canvas, so birds with equal sizes look
//! equally large. [`Place::frame`] converts between the two. Angles are in degrees, 0 to the right and 90
//! down.
//!
//! # Writing a layout
//!
//! A layout is a module in `layouts` with a function that gets a `Task` (the birds, their relative sizes,
//! the canvas, the [`Style`] and a function to report progress) and returns places. Add it to [`Layout`],
//! with its defaults in [`Style::of`]. These parts do most of the work:
//!
//! * [`aim::Aiming::aim`] mirrors and turns a bird so that it looks at a point, away from it or in a
//!   direction. [`aim::Aiming::misfit`] says beforehand how badly a bird suits a direction.
//! * [`seats::seat`] decides who goes where, from a table of costs, and keeps birds of the same color
//!   apart.
//! * [`place::Posed`] is a bird with its outline on the canvas. [`place::Posed::gap`] measures how far two
//!   of them are apart, and in which direction to push them. With an inset, bodies and legs may overlap,
//!   but faces stay free.
//! * `packing::pack` fills the canvas with birds, as large as they can be.
//! * [`faces::uncover`] brings birds to the front so that no face is hidden, and [`faces::hidden`]
//!   measures what still is.
//! * [`geometry::Dice`] gives random numbers. Use only these, and `libm` instead of `f32::sin`, so that a
//!   seed gives the same picture everywhere.
//!
//! Captions need the species, which is in [`About::names`] if somebody or a model has named the bird, and
//! room below the birds, for which [`Place::bounds`] says where each bird ends.
//!
//! `cargo run --release -p beaker-collage --example collage` draws a layout with made-up birds or your own.
//! `--example speed` prints how long each step takes for 10, 40 and 100 birds.

pub mod aim;
pub mod bird;
mod distance;
pub mod draw;
pub mod faces;
pub mod geometry;
pub mod ground;
mod layouts;
#[doc(hidden)]
pub mod made_up;
pub mod motion;
mod packing;
pub mod place;
pub mod seats;

use anyhow::{ensure, Result};
pub use image;
use serde::{Deserialize, Serialize};

pub use aim::{Aiming, Gaze, Look};
pub use bird::{About, Bird, Names, Part};
pub use draw::{draw, Finish};
pub use geometry::{Point, Rect};
pub use place::Place;

use faces::uncover;
use geometry::median;
use layouts::{packed, ring, Task};

/// A bird that would have to be shown at less than this fraction of the usual size is left out.
const SMALLEST: f32 = 0.4;
/// Birds with a flaw are shown anyway if fewer than this many, or than half of all, would remain.
const FEW: usize = 6;
/// The fraction of the canvas that birds cover, for estimating their usual size.
const COVERED: f32 = 0.45;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Layout {
    /// Side by side all over the canvas.
    Packed,
    /// Around an oval.
    Ring,
}

/// What a person can choose about an arrangement.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Style {
    pub layout: Layout,
    pub gaze: Gaze,
    /// How far a bird may be turned to look where it should, in degrees, from 0 to 180. Birds in flight may
    /// turn twice as far.
    pub max_turn: f32,
    /// Whether birds may be mirrored, so that left and right are swapped.
    pub may_mirror: bool,
    /// The gap between birds, as a fraction of their size. If it is negative, birds overlap, but do not
    /// cover each other's faces.
    pub spacing: f32,
    /// Another seed gives another arrangement.
    pub seed: u64,
}

impl Style {
    /// The defaults for a layout.
    pub fn of(layout: Layout) -> Self {
        let (gaze, max_turn, spacing) = match layout {
            Layout::Packed => (Gaze::OneWay, 22.0, 0.06),
            Layout::Ring => (Gaze::In, 45.0, 0.05),
        };
        Self {
            layout,
            gaze,
            max_turn,
            may_mirror: true,
            spacing,
            seed: 0,
        }
    }

    pub fn aiming(&self) -> Aiming {
        Aiming {
            max_turn: self.max_turn,
            may_mirror: self.may_mirror,
            slack: 0.0,
        }
    }
}

/// Why a bird would spoil a picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Flaw {
    Torn,
    Blurred,
    TooSmall,
    CutOff,
}

impl std::fmt::Display for Flaw {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(match self {
            Flaw::Torn => "partly hidden in the photo",
            Flaw::Blurred => "too blurred",
            Flaw::TooSmall => "too small",
            Flaw::CutOff => "cut off by the edge of the photo",
        })
    }
}

/// Where each bird is on the canvas.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Arrangement {
    /// Width and height of the canvas in pixels. They have the ratio that was asked for, but can be less if
    /// birds would have to be enlarged.
    pub size: [u32; 2],
    /// From back to front.
    pub places: Vec<Place>,
    /// Birds without a place, and why.
    pub left_out: Vec<(usize, Flaw)>,
    /// Birds that have a place in spite of a flaw, because there are only a few birds.
    pub flawed: Vec<(usize, Flaw)>,
    /// The point around which the birds are arranged.
    pub center: Point,
}

/// Finds a place for each bird. The same arguments give the same places on every computer.
///
/// `size` is the width and height of the canvas in pixels. `progress` is called with the fraction that is
/// done, from several threads, and stops everything by returning `false`, which is reported as an
/// error.
pub fn arrange(
    birds: &[Bird],
    size: [u32; 2],
    style: &Style,
    progress: &(dyn Fn(f32) -> bool + Sync),
) -> Result<Arrangement> {
    ensure!(size[0] > 0 && size[1] > 0, "the canvas has no pixels");
    if birds.is_empty() {
        return Ok(Arrangement {
            size,
            ..Arrangement::default()
        });
    }
    let progress = |done: f32| {
        ensure!(progress(done), "stopped");
        Ok(())
    };
    let [width, height] = size.map(|side| side as f32);

    // The usual size is what the canvas allows, or less if most birds have too few pixels for that. Then
    // the canvas shrinks.
    let room = (COVERED * width * height / birds.len() as f32).sqrt();
    let usual = median(birds.iter().map(|bird| bird.unit)).map_or(room, |unit| unit.min(room));
    let crisp =
        median(birds.iter().map(|bird| bird.crisp())).map_or(usual, |crisp| crisp.min(usual));
    let mut flaws = Vec::from_iter(birds.iter().map(|bird| flaw(bird, usual, crisp)));
    let sides = match style.layout {
        // A bird that is cut off on one side stands at that side of the canvas.
        Layout::Packed => packed::sides(birds, size, usual, style),
        _ => birds.iter().map(|_| None).collect(),
    };
    for ((flaw, bird), side) in flaws.iter_mut().zip(birds).zip(&sides) {
        if bird.is_cut != [false; 4] && side.is_none() {
            *flaw = Some(Flaw::CutOff);
        }
    }
    let (chosen, left_out) = choose(&flaws);

    // Birds with more detail can be a little larger. Those with few pixels have to be smaller.
    let weight = |&k: &usize| {
        let detailed = libm::powf(birds[k].crisp() / crisp, 0.35).clamp(0.72, 1.12);
        detailed.min(birds[k].unit / usual).max(SMALLEST)
    };
    let enlarged = room / usual;
    let task = Task {
        birds: chosen.iter().map(|&k| &birds[k]).collect(),
        weights: chosen.iter().map(weight).collect(),
        largest: chosen.iter().map(|&k| birds[k].unit * enlarged).collect(),
        sides: chosen.iter().map(|&k| sides[k]).collect(),
        canvas: Point::new(width, height),
        style: Style {
            gaze: one_way(style.gaze, birds),
            ..*style
        },
        progress: &progress,
    };
    let (mut places, mut center) = match style.layout {
        Layout::Packed => packed::arrange(&task)?,
        Layout::Ring => ring::arrange(&task)?,
    };
    for place in &mut places {
        place.bird = chosen[place.bird];
    }
    // Lower birds are in front, unless they would cover a face.
    places.sort_by(|a, b| a.at.y.total_cmp(&b.at.y));
    uncover(birds, &mut places);

    // No bird is enlarged, except those that were not good enough in the first place.
    let sound = places.iter().filter(|place| flaws[place.bird].is_none());
    let scale = sound.map(|place| birds[place.bird].unit / place.size);
    let scale = scale.fold(1.0, f32::min);
    for place in &mut places {
        place.at = place.at * scale;
        place.size *= scale;
    }
    center = center * scale;
    let flawed = chosen.iter().filter_map(|&k| Some((k, flaws[k]?)));
    Ok(Arrangement {
        size: size.map(|side| ((side as f32 * scale).round() as u32).max(1)),
        flawed: flawed.collect(),
        places,
        left_out,
        center,
    })
}

/// Replaces [`Gaze::OneWay`] by the side to which more birds look.
fn one_way(gaze: Gaze, birds: &[Bird]) -> Gaze {
    let sides = birds.iter().filter_map(|bird| bird.gaze);
    let right: f32 = sides.map(|gaze| Point::toward(gaze).x.signum()).sum();
    match gaze {
        Gaze::OneWay if right < 0.0 => Gaze::Left,
        Gaze::OneWay => Gaze::Right,
        _ => gaze,
    }
}

/// What is wrong with a bird, if most others are shown at `usual` and look crisp at `crisp`.
fn flaw(bird: &Bird, usual: f32, crisp: f32) -> Option<Flaw> {
    let flaws = [
        (Flaw::TooSmall, bird.unit < SMALLEST * usual),
        (Flaw::Blurred, bird.crisp() < SMALLEST * crisp),
        (Flaw::Torn, bird.is_torn()),
    ];
    flaws
        .into_iter()
        .find_map(|(flaw, has)| has.then_some(flaw))
}

/// The birds to show, and those to leave out. Of the birds with a flaw, the best are kept if there
/// would be too few without them.
fn choose(flaws: &[Option<Flaw>]) -> (Vec<usize>, Vec<(usize, Flaw)>) {
    let count = flaws.len();
    let flawed = flaws.iter().enumerate();
    let mut flawed = Vec::from_iter(flawed.filter_map(|(k, flaw)| Some((k, (*flaw)?))));
    let enough = FEW.max(count.div_ceil(2)).min(count);
    let sound = count - flawed.len();
    flawed.sort_by_key(|(k, flaw)| (*flaw, *k));
    let mut left_out = flawed.split_off(enough.saturating_sub(sound).min(flawed.len()));
    left_out.sort_by_key(|(k, _)| *k);
    let is_chosen = |k: &usize| left_out.iter().all(|(other, _)| other != k);
    ((0..count).filter(is_chosen).collect(), left_out)
}

impl Arrangement {
    /// Lets all birds look at a point or in a direction, without moving them. This is fast enough to do it
    /// for each frame, but [`motion::Motion`] looks better in a window.
    pub fn look(&mut self, birds: &[Bird], look: Look, aiming: &Aiming) {
        for place in &mut self.places {
            *place = aiming.aim(&birds[place.bird], *place, look, 0.0).place;
        }
        uncover(birds, &mut self.places);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use geometry::wrap;

    const LAYOUTS: [Layout; 2] = [Layout::Packed, Layout::Ring];
    const SIZE: [u32; 2] = [1200, 800];

    fn arranged(birds: &[Bird], size: [u32; 2], style: &Style) -> Arrangement {
        arrange(birds, size, style, &|_| true).unwrap()
    }

    /// Where a bird looks, and the position of its head.
    fn gaze(birds: &[Bird], place: &Place) -> Option<(Point, f32)> {
        let bird = &birds[place.bird];
        let (head, _) = bird.head?;
        Some((place.frame().to_canvas(head), place.direction(bird.gaze?)))
    }

    #[test]
    fn all_birds_are_on_the_canvas_and_all_faces_can_be_seen() {
        for layout in LAYOUTS {
            for count in [1, 2, 3, 7, 16] {
                for size in [SIZE, [500, 1100]] {
                    let birds = made_up::birds(count);
                    let found = arranged(&birds, size, &Style::of(layout));
                    assert_eq!(found.places.len(), count, "{layout:?}");
                    let [width, height] = found.size.map(|side| side as f32);
                    for place in &found.places {
                        let bounds = place.bounds(&birds[place.bird]);
                        let is_in = bounds.left > -1.0
                            && bounds.top > -1.0
                            && bounds.right < width + 1.0
                            && bounds.bottom < height + 1.0;
                        assert!(is_in, "{layout:?} {count} {size:?}: {bounds:?}");
                        assert!(place.size <= 1.001 * birds[place.bird].unit);
                    }
                    let hidden = faces::hidden(&birds, &found.places);
                    let is_free = hidden.iter().all(|hidden| *hidden < 0.05);
                    assert!(is_free, "{layout:?} {count} {size:?}: {hidden:?}");
                }
            }
        }
    }

    #[test]
    fn birds_do_not_touch_unless_they_may_overlap() {
        for layout in LAYOUTS {
            let birds = made_up::birds(12);
            let style = Style::of(layout);
            let least_gap = |spacing: f32| {
                let found = arranged(&birds, [900, 600], &Style { spacing, ..style });
                let posed = |place: &Place| place::Posed::new(&birds[place.bird], *place, 0.0);
                let posed = Vec::from_iter(found.places.iter().map(posed));
                let sizes = median(found.places.iter().map(|place| place.size)).unwrap();
                let mut least = f32::INFINITY;
                for (k, one) in posed.iter().enumerate() {
                    for two in &posed[..k] {
                        least = least.min(one.gap(two, f32::INFINITY).distance / sizes);
                    }
                }
                (least, sizes)
            };
            let (apart, small) = least_gap(0.06);
            assert!(apart > 0.02, "{layout:?}: {apart}");
            let (overlapping, large) = least_gap(-0.2);
            assert!(overlapping < -0.05, "{layout:?}: {overlapping}");
            assert!(large > small, "{layout:?}: {large} {small}");
        }
    }

    #[test]
    fn birds_look_where_the_style_says() {
        let birds = made_up::birds(12);
        for layout in LAYOUTS {
            for gaze_of in [Gaze::In, Gaze::Out, Gaze::Left, Gaze::Right] {
                let style = Style {
                    gaze: gaze_of,
                    max_turn: 60.0,
                    ..Style::of(layout)
                };
                let found = arranged(&birds, SIZE, &style);
                let off = found.places.iter().filter_map(|place| {
                    let (head, gaze) = gaze(&birds, place)?;
                    // Nobody can tell where a bird looks that is at the center itself.
                    if (head - found.center).length() < place.size {
                        return None;
                    }
                    let wanted = match gaze_of {
                        Gaze::In => (found.center - head).angle(),
                        Gaze::Out => (head - found.center).angle(),
                        Gaze::Left => 180.0,
                        _ => 0.0,
                    };
                    Some(wrap(gaze - wanted).abs())
                });
                let off = Vec::from_iter(off);
                let mean = off.iter().sum::<f32>() / off.len() as f32;
                assert!(mean < 20.0, "{layout:?} {gaze_of:?}: {off:?}");
            }
        }
    }

    #[test]
    fn birds_can_stay_as_they_were() {
        let birds = made_up::birds(9);
        for layout in LAYOUTS {
            let style = Style {
                gaze: Gaze::AsPhotographed,
                ..Style::of(layout)
            };
            for place in arranged(&birds, SIZE, &style).places {
                assert!(place.turn == 0.0 && !place.is_mirrored);
            }
            let style = Style {
                may_mirror: false,
                max_turn: 10.0,
                ..Style::of(layout)
            };
            for place in arranged(&birds, SIZE, &style).places {
                assert!(place.turn.abs() <= 10.0 && !place.is_mirrored);
            }
        }
    }

    #[test]
    fn a_seed_always_gives_the_same_arrangement() {
        let birds = made_up::birds(10);
        for layout in LAYOUTS {
            let style = |seed| Style {
                seed,
                ..Style::of(layout)
            };
            let first = arranged(&birds, SIZE, &style(1));
            assert_eq!(first, arranged(&birds, SIZE, &style(1)));
            assert_ne!(first, arranged(&birds, SIZE, &style(2)));
        }
    }

    #[test]
    fn the_canvas_shrinks_when_birds_have_few_pixels() {
        let mut birds = made_up::birds(6);
        birds.iter_mut().for_each(|bird| bird.shrink(4.0));
        for layout in LAYOUTS {
            let found = arranged(&birds, [6000, 4000], &Style::of(layout));
            assert!(found.size[0] < 1500, "{:?}", found.size);
            let ratio = found.size[0] as f32 / found.size[1] as f32;
            assert!((ratio - 1.5).abs() < 0.01);
        }
    }

    #[test]
    fn bad_birds_are_left_out_while_there_are_enough_others() {
        let mut birds = made_up::birds(12);
        birds[4].shrink(20.0);
        birds[7].is_cut = [true, false, true, false];
        let style = Style::of(Layout::Packed);
        let found = arranged(&birds, SIZE, &style);
        assert_eq!(found.left_out, [(4, Flaw::TooSmall), (7, Flaw::CutOff)]);
        assert!(found.flawed.is_empty());
        let few = arranged(&birds[4..8], SIZE, &style);
        assert_eq!(few.places.len(), 4);
        assert!(few.left_out.is_empty());
        assert_eq!(few.flawed, [(0, Flaw::TooSmall), (3, Flaw::CutOff)]);
    }

    #[test]
    fn a_bird_that_was_cut_off_is_at_the_edge_of_the_canvas() {
        let mut birds = made_up::birds(8);
        birds[2].is_cut = [true, false, false, false];
        birds[5].is_cut = [false, false, false, true];
        let style = Style {
            may_mirror: false,
            ..Style::of(Layout::Packed)
        };
        let found = arranged(&birds, SIZE, &style);
        let bounds = |bird: usize| {
            let place = found.places.iter().find(|place| place.bird == bird);
            place.unwrap().bounds(&birds[bird])
        };
        assert!(bounds(2).left.abs() < 1.0);
        assert!((bounds(5).bottom - found.size[1] as f32).abs() < 1.0);
    }

    #[test]
    fn nothing_breaks_on_strange_input() {
        let birds = made_up::birds(5);
        for layout in LAYOUTS {
            let style = Style::of(layout);
            for size in [[1, 1], [3000, 1], [7, 900]] {
                arranged(&birds, size, &style);
            }
            assert!(arrange(&birds, [0, 5], &style, &|_| true).is_err());
            assert!(arranged(&[], SIZE, &style).places.is_empty());
            assert!(arrange(&birds, SIZE, &style, &|_| false).is_err());
            for spacing in [-5.0, 9.0] {
                arranged(&birds, SIZE, &Style { spacing, ..style });
            }
        }
    }
}
