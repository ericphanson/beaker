//! Which shots belong together, and which of them is best.

use std::cmp::Ordering;
use std::path::PathBuf;

use chrono::NaiveDateTime;

use crate::detector::Class;
use crate::sharpness::{Sharpness, Verdict};

/// Focal lengths that differ by less than this share give the same framing.
const SAME_ZOOM: f32 = 0.1;

/// Which of two shots is sharper is not to be told from blurs that differ by less.
const TIE: f32 = 5.0;

/// What decides to which series a shot belongs.
#[derive(Debug, Clone, PartialEq)]
pub struct Shot {
    pub folder: PathBuf,
    pub taken: Option<NaiveDateTime>,
    pub focal_mm: Option<f32>,
    pub portrait: bool,
}

impl Shot {
    /// Whether this shot, the next in time, goes on with the same view.
    fn follows(&self, before: &Shot, gap: f64) -> bool {
        let (Some(taken), Some(earlier)) = (self.taken, before.taken) else {
            return false;
        };
        let seconds = (taken - earlier).as_seconds_f64();
        let same_zoom = match (self.focal_mm, before.focal_mm) {
            (Some(a), Some(b)) => (a - b).abs() <= SAME_ZOOM * a.max(b),
            _ => true,
        };
        self.folder == before.folder
            && self.portrait == before.portrait
            && same_zoom
            && seconds <= gap
    }
}

/// Series of shots at one framing, each at most `gap` seconds after the one before. A shot without a
/// time is a series of its own. Gives indices into `shots`: each series by time, the series in the
/// order of their first shots.
pub fn group(shots: &[Shot], gap: f64) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..shots.len()).collect();
    order.sort_by(|&a, &b| {
        let key = |i: usize| (&shots[i].folder, shots[i].taken);
        key(a).cmp(&key(b))
    });
    let mut series: Vec<Vec<usize>> = Vec::new();
    for i in order {
        match series.last_mut() {
            Some(last) if shots[i].follows(&shots[last[last.len() - 1]], gap) => last.push(i),
            _ => series.push(vec![i]),
        }
    }
    series.sort_by_key(|series| series.iter().min().copied());
    series
}

/// What speaks for a bird: its head is seen, there are enough pixels to judge, and it is sharp.
/// Blur of a head and blur of a whole bird do not compare, so the first two come first.
pub fn better(a: Option<(Class, Sharpness)>, b: Option<(Class, Sharpness)>) -> Ordering {
    let (a, b) = (rank(a), rank(b));
    a.0.cmp(&b.0).then(a.1.total_cmp(&b.1))
}

/// Whether beaker cannot tell which of two birds is sharper.
pub fn tied(a: Option<(Class, Sharpness)>, b: Option<(Class, Sharpness)>) -> bool {
    let (a, b) = (rank(a), rank(b));
    a.0 == b.0 && a.0 < TOO_SMALL && (a.1 - b.1).abs() < TIE
}

const TOO_SMALL: u8 = 2;

fn rank(bird: Option<(Class, Sharpness)>) -> (u8, f32) {
    match bird {
        None => (3, 0.0),
        Some((_, s)) if s.verdict() == Verdict::TooSmall => (TOO_SMALL, -(s.pixels as f32)),
        Some((Class::Head, s)) => (0, s.blur),
        Some((_, s)) => (1, s.blur),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::NaiveDate;

    fn shot(second: f64, focal_mm: f32) -> Shot {
        let start = NaiveDate::from_ymd_opt(2026, 5, 1).unwrap();
        let start = start.and_hms_opt(6, 0, 0).unwrap();
        Shot {
            folder: "day".into(),
            taken: Some(start + chrono::Duration::milliseconds((second * 1000.0) as i64)),
            focal_mm: Some(focal_mm),
            portrait: false,
        }
    }

    #[test]
    fn a_pause_starts_a_series() {
        let shots = [0.0, 0.1, 4.9, 10.0].map(|t| shot(t, 400.0));
        assert_eq!(group(&shots, 5.0), [vec![0, 1, 2], vec![3]]);
        assert_eq!(group(&shots, 1.0), [vec![0, 1], vec![2], vec![3]]);
    }

    #[test]
    fn a_new_framing_starts_a_series() {
        let mut shots = vec![shot(0.0, 400.0), shot(1.0, 390.0), shot(2.0, 200.0)];
        shots.push(Shot {
            portrait: true,
            ..shot(3.0, 200.0)
        });
        assert_eq!(group(&shots, 5.0), [vec![0, 1], vec![2], vec![3]]);
    }

    #[test]
    fn shots_are_put_in_order_of_time_not_of_name() {
        let shots = [shot(9.0, 400.0), shot(0.0, 400.0), shot(8.0, 400.0)];
        assert_eq!(group(&shots, 5.0), [vec![2, 0], vec![1]]);
    }

    #[test]
    fn folders_and_shots_without_a_time_stay_apart() {
        let timeless = Shot {
            taken: None,
            ..shot(0.0, 400.0)
        };
        let elsewhere = Shot {
            folder: "night".into(),
            ..shot(0.0, 400.0)
        };
        let shots = [shot(0.0, 400.0), timeless.clone(), timeless, elsewhere];
        assert_eq!(group(&shots, 5.0).len(), 4);
        assert!(group(&[], 5.0).is_empty());
    }

    #[test]
    fn unknown_zoom_does_not_split() {
        let unknown = Shot {
            focal_mm: None,
            ..shot(1.0, 0.0)
        };
        let shots = [shot(0.0, 400.0), unknown];
        assert_eq!(group(&shots, 5.0), [vec![0, 1]]);
    }

    #[test]
    fn a_sharp_head_beats_a_soft_head_beats_a_sharp_back() {
        let s = |blur, pixels| Sharpness {
            blur,
            resolved: 1.0,
            pixels,
        };
        let order = [
            Some((Class::Head, s(20.0, 300))),
            Some((Class::Head, s(80.0, 300))),
            Some((Class::Bird, s(10.0, 900))),
            Some((Class::Head, s(5.0, 9))),
            None,
        ];
        for pair in order.windows(2) {
            assert_eq!(better(pair[0], pair[1]), Ordering::Less, "{pair:?}");
            assert!(!tied(pair[0], pair[1]), "{pair:?}");
        }
        let near = |class, a, b| tied(Some((class, s(a, 300))), Some((class, s(b, 300))));
        assert!(near(Class::Head, 20.0, 24.9) && near(Class::Bird, 24.9, 20.0));
        assert!(!near(Class::Head, 20.0, 25.0));
        assert!(!tied(order[3], order[3]) && !tied(None, None));
    }
}
