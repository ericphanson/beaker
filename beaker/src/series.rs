//! Which shots were taken in quick succession, which of them is sharpest, and which are thrown out
//! however the others look. How far that agrees with what people would join and keep:
//! evaluation/series/RESULTS.md and evaluation/cull/PLAN.md

use std::cmp::Ordering;
use std::path::PathBuf;

use chrono::NaiveDateTime;

use crate::detector::Class;
use crate::sharpness::Sharpness;

/// A focal length more than this many times longer or shorter gives another view.
const OTHER_VIEW: f32 = 2.0;

/// How much detail a head needs, unless told otherwise. Fitted to the photos in evaluation/cull: it throws out
/// five in six of those that two judges would delete, and one in 40 of those that they would keep.
pub const MIN_DETAIL: u16 = 150;

/// What decides to which series a shot belongs.
#[derive(Debug, Clone, PartialEq)]
pub struct Shot {
    pub folder: PathBuf,
    pub taken: Option<NaiveDateTime>,
    pub focal_mm: Option<f32>,
}

impl Shot {
    /// Whether this shot, the next in time, goes on with the same view.
    fn follows(&self, before: &Shot, gap: f64) -> bool {
        let (Some(taken), Some(earlier)) = (self.taken, before.taken) else {
            return false;
        };
        let seconds = (taken - earlier).as_seconds_f64();
        let same_zoom = match (self.focal_mm, before.focal_mm) {
            (Some(a), Some(b)) => a.max(b) <= OTHER_VIEW * a.min(b),
            _ => true,
        };
        self.folder == before.folder && same_zoom && seconds <= gap
    }
}

/// Series of shots without a great change of zoom, each at most `gap` seconds after the one before. A
/// shot without a time is a series of its own. Gives indices into `shots`: each series by time, the
/// series in the order of their first shots.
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

/// What speaks for a bird: first that its head is seen, then that its edges are narrow, in pixels,
/// whatever the size of the head. Those of a head and of a whole bird do not compare.
pub fn better(a: Option<(Class, Sharpness)>, b: Option<(Class, Sharpness)>) -> Ordering {
    let rank = |bird: Option<(Class, Sharpness)>| match bird {
        None => (2, 0.0),
        Some((Class::Head, s)) => (0, s.edge()),
        Some((_, s)) => (1, s.edge()),
    };
    let (a, b) = (rank(a), rank(b));
    a.0.cmp(&b.0).then(a.1.total_cmp(&b.1))
}

/// Whether a shot is thrown out, even if it is the best of its series: no head in it has enough detail,
/// because it is blurred or small. `None` is a shot without a head. About that nothing is known, so it stays.
pub fn lacks_detail(most: Option<f32>, min_detail: u16) -> bool {
    most.is_some_and(|detail| detail < f32::from(min_detail))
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
        }
    }

    #[test]
    fn a_pause_starts_a_series() {
        let shots = [0.0, 0.1, 4.9, 10.0].map(|t| shot(t, 400.0));
        assert_eq!(group(&shots, 5.0), [vec![0, 1, 2], vec![3]]);
        assert_eq!(group(&shots, 1.0), [vec![0, 1], vec![2], vec![3]]);
    }

    #[test]
    fn another_view_starts_a_series() {
        let shots = [(0.0, 400.0), (1.0, 200.0), (2.0, 401.0)].map(|(t, mm)| shot(t, mm));
        assert_eq!(group(&shots, 5.0), [vec![0, 1], vec![2]]);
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
    fn every_head_beats_a_sharp_back() {
        let s = |blur, edge, pixels: u32| Sharpness {
            blur,
            resolved: pixels as f32 / edge,
            pixels,
            detail: None,
        };
        let order = [
            Some((Class::Head, s(50.0, 1.4, 120))),
            // Less blur, but only because this head is larger
            Some((Class::Head, s(45.0, 1.5, 480))),
            Some((Class::Head, s(80.0, 3.0, 300))),
            Some((Class::Bird, s(30.0, 1.0, 900))),
            None,
        ];
        for pair in order.windows(2) {
            assert_eq!(better(pair[0], pair[1]), Ordering::Less, "{pair:?}");
        }
    }
}
