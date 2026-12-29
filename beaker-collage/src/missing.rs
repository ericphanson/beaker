//! Stricter rules for birds that are not whole. Beaker does not use them, because they did not pass their test, which
//! `evaluation/collage/RESULTS.md` describes. Only the program of that test needs them, so call [`Bird::missing_part`] instead.

use crate::bird::{coverage, cut_share, largest_piece, Bird, CELLS, COVERED};
use crate::distance::distances;
use crate::flaw::Flaw;

/// At the edge of the photo, a bird is cut off if it touches the edge over more than this fraction of its length. Less is only
/// the end of the tail or of a wing.
const CUT: f32 = 0.15;
/// The largest piece of a whole bird has at least this fraction of its area.
const WHOLE: f32 = 0.95;
/// Gaps in a whole bird cover less than this fraction of the area of its body.
const GAPS: f32 = 0.02;
/// The radius of a circle that fits into the body but not into the legs, and that of one that does not fit into a gap. They are
/// fractions of the root of the area.
const LEG: f32 = 0.04;
const GAP: f32 = 0.05;

/// What a cutout looks like where something is missing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Traces {
    /// Over which fraction of its length the bird touches the edge of the photo.
    pub cut: f32,
    /// The fraction of the bird that is in its largest piece.
    pub largest: f32,
    /// The area of narrow gaps, which a branch or grass in front of the bird leaves, as a fraction of the area of the body.
    pub gaps: f32,
}

impl Traces {
    pub fn of(bird: &Bird) -> Self {
        let share = cut_share(&bird.pixels);
        let at_edge = share.iter().zip(bird.about.at_edge);
        let cut = at_edge.filter_map(|(share, at_edge)| at_edge.then_some(*share));
        let (is_in, columns) = cells(bird);
        let count = is_in.iter().filter(|is_in| **is_in).count();
        Self {
            cut: cut.fold(0.0, f32::max),
            largest: largest_piece(&is_in, columns) as f32 / count as f32,
            gaps: gaps(&is_in, columns, (count as f32).sqrt()),
        }
    }
}

/// What is missing of the bird, whatever the others are like.
pub fn missing_part(bird: &Bird) -> Option<Flaw> {
    let Traces { cut, largest, gaps } = Traces::of(bird);
    // There is a gap between two birds in one cutout, too.
    let is_torn = bird.about.others == 0 && (largest < WHOLE || gaps > GAPS);
    (is_torn.then_some(Flaw::Torn)).or((cut > CUT).then_some(Flaw::CutOff))
}

/// Which cells the bird covers, with room around it, and the number of columns.
fn cells(bird: &Bird) -> (Vec<bool>, usize) {
    const ROOM: usize = CELLS as usize / 4;
    let (cover, columns) = coverage(&bird.pixels);
    let least = cover.iter().copied().fold(0.0, f32::max).min(COVERED);
    let (wide, high) = (columns + 2 * ROOM, cover.len() / columns + 2 * ROOM);
    let mut is_in = vec![false; wide * high];
    for (row, cover) in is_in[ROOM * wide..]
        .chunks_exact_mut(wide)
        .zip(cover.chunks_exact(columns))
    {
        for (is_in, cover) in row[ROOM..].iter_mut().zip(cover) {
            *is_in = *cover >= least;
        }
    }
    (is_in, wide)
}

/// The area that is closed when the body, without thin parts such as legs, grows by the radius of a gap and shrinks again.
fn gaps(is_in: &[bool], columns: usize, side: f32) -> f32 {
    let inside = distances(is_in.iter().map(|is_in| !is_in), columns);
    let mut body = is_in.to_vec();
    if inside.iter().any(|depth| *depth > LEG * side) {
        let core = distances(inside.iter().map(|depth| *depth > LEG * side), columns);
        body = Vec::from_iter(core.iter().map(|far| *far <= LEG * side));
    }
    let around = distances(body.iter().copied(), columns);
    let outside = distances(around.iter().map(|far| *far > GAP * side), columns);
    let closed = outside.iter().zip(is_in);
    let closed = closed.filter(|(far, is_in)| **far > GAP * side && !**is_in);
    let body = body.iter().filter(|is_in| **is_in).count();
    closed.count() as f32 / body as f32
}

#[cfg(test)]
mod tests {
    use image::{Rgba, RgbaImage};

    use super::*;
    use crate::bird::About;

    /// A body of 200 by 100 pixels with a leg. `is_hidden` says what is missing of it.
    fn bird(is_at_edge: bool, is_hidden: impl Fn(u32, u32) -> bool) -> Bird {
        let pixels = RgbaImage::from_fn(200, 140, |x, y| {
            let is_in = (y < 100 || (95..100).contains(&x)) && !is_hidden(x, y);
            Rgba([90, 130, 170, if is_in { 255 } else { 0 }])
        });
        let about = About {
            at_edge: [is_at_edge, false, false, false],
            ..About::default()
        };
        Bird::new(pixels, about).unwrap()
    }

    #[test]
    fn a_whole_bird_is_not_missing_a_part() {
        let whole = bird(false, |_, _| false);
        assert_eq!(missing_part(&whole), None);
        assert!(Traces::of(&whole).gaps < 0.005, "beside the leg");
    }

    #[test]
    fn a_branch_in_front_of_a_bird_leaves_a_gap_or_pieces() {
        let gap = bird(false, |x, y| (60..66).contains(&x) && y > 10);
        assert_eq!(missing_part(&gap), Some(Flaw::Torn));
        assert_eq!(Traces::of(&gap).largest, 1.0);
        let pieces = bird(false, |x, _| (30..45).contains(&x));
        assert_eq!(missing_part(&pieces), Some(Flaw::Torn));
        let dent = bird(false, |x, y| (60..66).contains(&x) && y > 90);
        assert_eq!(missing_part(&dent), None);
    }

    #[test]
    fn only_the_edge_of_the_photo_cuts_a_bird_off() {
        assert_eq!(missing_part(&bird(true, |_, _| false)), Some(Flaw::CutOff));
        assert_eq!(
            missing_part(&bird(true, |x, y| x < 20 && y > 25)),
            None,
            "the end of its tail"
        );
    }
}
