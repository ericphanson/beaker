//! Which birds would spoil a picture.
//!
//! The limits were set by eye, and tested later: `evaluation/collage/RESULTS.md` describes how often two judges agreed with them.
//! Two other sets of limits looked better, but did not pass their tests. The second one had stricter rules for missing parts
//! (`missing.rs`). With today's limits, collages still show birds that are partly hidden, if their cutout is in one piece.

use serde::{Deserialize, Serialize};

use crate::bird::Bird;

/// A bird is left out if it would have to be shown at less than this fraction of the usual size, or only looks sharp at less
/// than this fraction of the size at which most others do.
pub(crate) const SMALLEST: f32 = 0.4;
/// The largest piece of an intact cutout has at least this fraction of its area. In others, a branch or a leaf in front of the
/// bird is missing.
pub(crate) const WHOLE: f32 = 0.8;
/// At the edge of the photo, a bird is cut off if it touches the edge over more than this fraction of its length.
pub(crate) const CUT_AT_EDGE: f32 = 0.05;
/// Elsewhere, a straight side of this fraction is needed: the cutout model did not see the rest.
pub(crate) const CUT_ELSEWHERE: f32 = 0.35;
/// Blurred and small birds are shown anyway if fewer than this many, or than half of all, would remain.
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

impl Flaw {
    /// Whether a part of the bird cannot be seen.
    pub fn is_missing_part(self) -> bool {
        matches!(self, Flaw::Torn | Flaw::Headless | Flaw::CutOff)
    }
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
        (Flaw::TooSmall, bird.unit < SMALLEST * usual),
        (Flaw::Blurred, bird.crisp() < SMALLEST * crisp),
        (Flaw::Torn, bird.is_torn()),
        (Flaw::Headless, is_headless),
    ];
    flaws
        .into_iter()
        .find_map(|(flaw, has)| has.then_some(flaw))
}

/// The birds to show, and those to leave out. If there would be too few, the best of the blurred and small ones are kept.
/// Birds with a missing part are only kept if there are no others.
pub(crate) fn choose(flaws: &[Option<Flaw>]) -> (Vec<usize>, Vec<(usize, Flaw)>) {
    let count = flaws.len();
    let flawed = flaws.iter().enumerate();
    let mut flawed = Vec::from_iter(flawed.filter_map(|(k, flaw)| Some((k, (*flaw)?))));
    let enough = FEW.max(count.div_ceil(2)).min(count);
    let sound = count - flawed.len();
    flawed.sort_by_key(|(k, flaw)| (flaw.is_missing_part(), *flaw, *k));
    let whole = flawed.partition_point(|(_, flaw)| !flaw.is_missing_part());
    let most = if sound + whole > 0 { whole } else { count };
    let out = flawed.split_off(enough.saturating_sub(sound).min(most));
    let why = |k: usize| out.iter().find(|(other, _)| *other == k);
    let chosen = (0..count).filter(|k| why(*k).is_none());
    (
        chosen.collect(),
        (0..count).filter_map(why).copied().collect(),
    )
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
    fn a_short_line_at_the_edge_of_the_photo_cuts_a_bird_off() {
        let is_cut_below = |feet, is_at_edge| bird(feet, 300, is_at_edge).is_cut[3];
        assert!(!is_cut_below(5, true));
        assert!(is_cut_below(20, true));
        assert!(!is_cut_below(20, false));
        assert!(is_cut_below(100, false));
    }

    #[test]
    fn birds_with_a_missing_part_do_not_fill_up_a_small_collage() {
        use Flaw::{Blurred, CutOff, TooSmall, Torn};
        let left_out =
            |flaws: &[Option<Flaw>]| Vec::from_iter(choose(flaws).1.iter().map(|one| one.0));
        assert_eq!(
            left_out(&[Some(Torn), None, Some(CutOff), Some(Blurred)]),
            [0, 2]
        );
        assert_eq!(left_out(&[Some(CutOff), Some(TooSmall)]), [0]);
        assert!(left_out(&[Some(CutOff), Some(Torn)]).is_empty());
    }

    #[test]
    fn a_bird_is_torn_if_a_large_piece_is_apart() {
        assert!(bird(0, 140, false).is_torn());
        assert!(!bird(0, 180, false).is_torn());
    }
}
