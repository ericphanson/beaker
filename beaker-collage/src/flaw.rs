//! Which birds would spoil a picture.
//!
//! `evaluation/collage/RESULTS.md` describes how these limits were chosen, and how often people would disagree with them.

use serde::{Deserialize, Serialize};

use crate::bird::Bird;

/// A bird that would have to be shown at less than this fraction of the usual size is too small.
pub(crate) const SMALL: f32 = 0.25;
/// A bird is blurred if it only looks sharp at less than this fraction of the size at which most others do, or of its own size
/// if that is less.
const BLURRED: f32 = 0.5;
/// A bird is torn, for example by a branch, if its largest piece has less than this fraction of it.
pub(crate) const WHOLE: f32 = 0.85;
/// A bird is cut off if it touches the edge of the photo over more than this fraction of its length. Less is only the end of
/// a tail or of a wing.
pub(crate) const CUT: f32 = 0.15;
/// Birds with a flaw are shown anyway if fewer than this many, or than half of all, would remain.
const FEW: usize = 6;

/// Why a bird would spoil a picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Flaw {
    Torn,
    /// The detector found no head, although it found those of most others.
    Headless,
    Blurred,
    TooSmall,
    CutOff,
}

impl std::fmt::Display for Flaw {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(match self {
            Flaw::Torn => "partly hidden in the photo",
            Flaw::Headless => "its head cannot be seen",
            Flaw::Blurred => "too blurred",
            Flaw::TooSmall => "too small",
            Flaw::CutOff => "cut off by the edge of the photo",
        })
    }
}

/// What is wrong with a bird, if most others are shown at `usual` and look crisp at `crisp`, and maybe have a head.
pub(crate) fn of(bird: &Bird, usual: f32, crisp: f32, has_heads: bool) -> Option<Flaw> {
    // Several birds in one cutout have no common head.
    let is_headless = has_heads && bird.head.is_none() && bird.about.others == 0;
    let flaws = [
        (Flaw::TooSmall, bird.unit < SMALL * usual),
        (Flaw::Blurred, bird.crisp() < BLURRED * crisp.min(bird.unit)),
        (Flaw::Torn, bird.is_torn()),
        (Flaw::Headless, is_headless),
    ];
    flaws
        .into_iter()
        .find_map(|(flaw, has)| has.then_some(flaw))
}

/// The birds to show, and those to leave out. Of the birds with a flaw, the best are kept if there
/// would be too few without them.
pub(crate) fn choose(flaws: &[Option<Flaw>]) -> (Vec<usize>, Vec<(usize, Flaw)>) {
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

#[cfg(test)]
mod tests {
    use image::{Rgba, RgbaImage};

    use super::*;
    use crate::bird::About;

    /// 200 pixels long. At the bottom, only the first `feet` columns are part of the bird, and a gap divides it at `gap`.
    fn bird(feet: u32, gap: u32, is_at_edge: bool) -> Bird {
        let pixels = RgbaImage::from_fn(200, 100, |x, y| {
            let is_in = (y < 80 || x < feet) && !(gap..gap + 8).contains(&x);
            Rgba([90, 130, 170, if is_in { 255 } else { 0 }])
        });
        let about = About {
            at_edge: [false, false, false, is_at_edge],
            ..About::default()
        };
        Bird::new(pixels, about).unwrap()
    }

    #[test]
    fn only_the_edge_of_the_photo_cuts_birds_off() {
        assert_eq!(bird(20, 300, true).is_cut, [false; 4], "the end of a tail");
        assert_eq!(bird(60, 300, true).is_cut, [false, false, false, true]);
        assert_eq!(bird(200, 300, false).is_cut, [false; 4], "it is swimming");
    }

    #[test]
    fn a_bird_is_torn_if_a_large_piece_is_apart() {
        assert!(bird(200, 150, false).is_torn());
        assert!(!bird(200, 180, false).is_torn());
    }
}
