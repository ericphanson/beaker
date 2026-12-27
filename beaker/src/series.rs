//! Which shots were taken in quick succession, and which of them is sharpest. How far that agrees with
//! what people would join and keep: evaluation/series/RESULTS.md

use std::cmp::Ordering;
use std::path::{Path, PathBuf};

use chrono::NaiveDateTime;
use serde::{Deserialize, Serialize};

use crate::detector::{Bird, Class, Judged};
use crate::photo::{parent, real};

/// How many seconds may lie between the shots of a series, and how many of them to keep, unless told
/// otherwise.
pub const GAP: f64 = 2.0;
pub const KEEP: u16 = 1;

/// A focal length more than this many times longer or shorter gives another view.
const OTHER_VIEW: f32 = 2.0;

/// What decides to which series a shot belongs, and which is the best of a series.
#[derive(Debug, Clone, PartialEq)]
pub struct Shot {
    pub folder: PathBuf,
    pub taken: Option<NaiveDateTime>,
    pub focal_mm: Option<f32>,
    /// Of the sharpest bird.
    pub sharpness: Option<Judged>,
}

/// A photo's place among the shots like it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Place {
    /// Counts from 1, in the order of the photos.
    pub series: usize,
    /// 1 is the sharpest shot of the series.
    pub rank: usize,
    pub of: usize,
    pub keep: bool,
}

impl Shot {
    pub fn new(
        photo: &Path,
        taken: Option<NaiveDateTime>,
        focal_mm: Option<f32>,
        birds: &[Bird],
    ) -> Self {
        Self {
            folder: real(parent(photo)),
            taken,
            focal_mm,
            sharpness: sharpest(birds).and_then(|bird| bird.sharpness),
        }
    }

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
fn group(shots: &[&Shot], gap: f64) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..shots.len()).collect();
    order.sort_by(|&a, &b| {
        let key = |i: usize| (&shots[i].folder, shots[i].taken);
        key(a).cmp(&key(b))
    });
    let mut series: Vec<Vec<usize>> = Vec::new();
    for i in order {
        match series.last_mut() {
            Some(last) if shots[i].follows(shots[last[last.len() - 1]], gap) => last.push(i),
            _ => series.push(vec![i]),
        }
    }
    series.sort_by_key(|series| series.iter().min().copied());
    series
}

/// What speaks for a bird: first that its head is seen, then that its edges are narrow, in pixels,
/// whatever the size of the head. Those of a head and of a whole bird do not compare.
fn better(a: Option<Judged>, b: Option<Judged>) -> Ordering {
    let rank = |bird: Option<Judged>| match bird {
        None => (2, 0.0),
        Some(judged) => (
            usize::from(judged.part != Class::Head),
            judged.sharpness.edge(),
        ),
    };
    let (a, b) = (rank(a), rank(b));
    a.0.cmp(&b.0).then(a.1.total_cmp(&b.1))
}

/// The bird that a photo is judged by, unless there is nothing to judge.
pub fn sharpest(birds: &[Bird]) -> Option<&Bird> {
    let judged = birds.iter().filter(|bird| bird.sharpness.is_some());
    judged.min_by(|a, b| better(a.sharpness, b.sharpness))
}

/// How sharp the bird is that a photo is judged by.
pub fn judgement(birds: &[Bird]) -> String {
    match sharpest(birds).and_then(|bird| bird.sharpness) {
        None if birds.is_empty() => "no birds".to_string(),
        None => "nothing to judge".to_string(),
        Some(judged) => judged.to_string(),
    }
}

/// The shots by series, each with its index in `shots`: the sharpest of a series first, and the series
/// in the order of the shots.
pub fn rank(shots: &[&Shot], gap: f64, keep: u16) -> Vec<Vec<(usize, Place)>> {
    let mut ranked = Vec::new();
    for mut series in group(shots, gap) {
        // Stable, so among equals the earlier shot wins.
        series.sort_by(|&a, &b| better(shots[a].sharpness, shots[b].sharpness));
        let place = |(k, &i): (usize, &usize)| {
            let place = Place {
                series: ranked.len() + 1,
                rank: k + 1,
                of: series.len(),
                keep: k < keep.into() && shots[i].sharpness.is_some(),
            };
            (i, place)
        };
        ranked.push(series.iter().enumerate().map(place).collect());
    }
    ranked
}

impl Place {
    /// `None` for a photo without a bird, about which beaker knows nothing.
    pub fn stars(&self, birds: &[Bird]) -> Option<u8> {
        sharpest(birds)?;
        Some(if self.keep { 5 } else { 1 })
    }

    /// `series 3, 1 of 5, keep, head sharp (blur 12)`
    pub fn line(&self, birds: &[Bird]) -> String {
        format!(
            "series {}, {} of {}{}, {}",
            self.series,
            self.rank,
            self.of,
            if self.keep { ", keep" } else { "" },
            judgement(birds)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sharpness::{Sharpness, Verdict};
    use chrono::NaiveDate;

    fn shot(second: f64, focal_mm: f32) -> Shot {
        let start = NaiveDate::from_ymd_opt(2026, 5, 1).unwrap();
        let start = start.and_hms_opt(6, 0, 0).unwrap();
        Shot {
            folder: "day".into(),
            taken: Some(start + chrono::Duration::milliseconds((second * 1000.0) as i64)),
            focal_mm: Some(focal_mm),
            sharpness: None,
        }
    }

    fn judged(part: Class, blur: f32, edge: f32, pixels: u32) -> Judged {
        Judged {
            part,
            verdict: Verdict::Blurred,
            sharpness: Sharpness {
                blur,
                resolved: pixels as f32 / edge,
                pixels,
            },
        }
    }

    #[test]
    fn a_pause_starts_a_series() {
        let shots = [0.0, 0.1, 4.9, 10.0].map(|t| shot(t, 400.0));
        assert_eq!(group(&shots.each_ref(), 5.0), [vec![0, 1, 2], vec![3]]);
        assert_eq!(
            group(&shots.each_ref(), 1.0),
            [vec![0, 1], vec![2], vec![3]]
        );
    }

    #[test]
    fn another_view_starts_a_series() {
        let shots = [(0.0, 400.0), (1.0, 200.0), (2.0, 401.0)].map(|(t, mm)| shot(t, mm));
        assert_eq!(group(&shots.each_ref(), 5.0), [vec![0, 1], vec![2]]);
    }

    #[test]
    fn shots_are_put_in_order_of_time_not_of_name() {
        let shots = [shot(9.0, 400.0), shot(0.0, 400.0), shot(8.0, 400.0)];
        assert_eq!(group(&shots.each_ref(), 5.0), [vec![2, 0], vec![1]]);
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
        assert_eq!(group(&shots.each_ref(), 5.0).len(), 4);
        assert!(group(&[], 5.0).is_empty());
    }

    #[test]
    fn unknown_zoom_does_not_split() {
        let unknown = Shot {
            focal_mm: None,
            ..shot(1.0, 0.0)
        };
        let shots = [shot(0.0, 400.0), unknown];
        assert_eq!(group(&shots.each_ref(), 5.0), [vec![0, 1]]);
    }

    #[test]
    fn every_head_beats_a_sharp_back() {
        let order = [
            Some(judged(Class::Head, 50.0, 1.4, 120)),
            // Less blur, but only because this head is larger
            Some(judged(Class::Head, 45.0, 1.5, 480)),
            Some(judged(Class::Head, 80.0, 3.0, 300)),
            Some(judged(Class::Bird, 30.0, 1.0, 900)),
            None,
        ];
        for pair in order.windows(2) {
            assert_eq!(better(pair[0], pair[1]), Ordering::Less, "{pair:?}");
        }
    }

    #[test]
    fn stars_tell_what_to_keep_not_how_sharp_it_is() {
        let blurred = [Bird {
            sharpness: Some(judged(Class::Head, 90.0, 4.0, 300)),
            ..Bird::default()
        }];
        let place = |keep| Place {
            series: 1,
            rank: 1,
            of: 2,
            keep,
        };
        assert_eq!(place(true).stars(&blurred), Some(5));
        assert_eq!(place(false).stars(&blurred), Some(1));
        assert_eq!(place(false).stars(&[Bird::default()]), None);
    }
}
