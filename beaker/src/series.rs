//! Which shots were taken in quick succession, which of them is sharpest, and which are thrown out
//! however the others look. How far that agrees with what people would join and keep:
//! evaluation/series/RESULTS.md and evaluation/cull/PLAN.md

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

/// How much detail a head needs, unless told otherwise. Fitted to the photos in evaluation/cull: it throws out
/// four in five of those that two judges would delete, and one in 35 of those that they would keep.
pub const MIN_DETAIL: f32 = 11.5;

/// A focal length more than this many times longer or shorter gives another view.
const OTHER_VIEW: f32 = 2.0;

/// What decides to which series a shot belongs, which is the best of a series, and whether that will do.
#[derive(Debug, Clone, PartialEq)]
pub struct Shot {
    pub folder: PathBuf,
    pub taken: Option<NaiveDateTime>,
    pub focal_mm: Option<f32>,
    /// Of the sharpest bird.
    pub sharpness: Option<Judged>,
    /// The most that any head has.
    pub detail: Option<f32>,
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
    /// Whether it is thrown out for that, whatever its rank.
    #[serde(default)]
    pub lacks_detail: bool,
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
            detail: most_detail(birds),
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

fn most_detail(birds: &[Bird]) -> Option<f32> {
    let judged = birds.iter().filter_map(|bird| bird.sharpness);
    judged
        .filter_map(|one| one.sharpness.detail)
        .reduce(f32::max)
}

/// Whether a shot is thrown out, even if it is the best of its series: no head in it has enough detail,
/// because it is blurred or small. `None` is a shot without a head. About that nothing is known, so it stays.
fn lacks_detail(most: Option<f32>, min_detail: f32) -> bool {
    most.is_some_and(|detail| detail < min_detail)
}

/// How sharp the bird is that a photo is judged by, but with the detail of the head that has most.
pub fn judgement(birds: &[Bird]) -> String {
    match sharpest(birds).and_then(|bird| bird.sharpness) {
        None if birds.is_empty() => "no birds".to_string(),
        None => "nothing to judge".to_string(),
        Some(mut judged) => {
            judged.sharpness.detail = most_detail(birds);
            judged.to_string()
        }
    }
}

/// The shots by series, each with its index in `shots`: the sharpest of a series first, and the series
/// in the order of the shots. Of each at most `keep` are kept, and none without `min_detail`.
pub fn rank(shots: &[&Shot], gap: f64, keep: u16, min_detail: f32) -> Vec<Vec<(usize, Place)>> {
    let mut ranked = Vec::new();
    for mut series in group(shots, gap) {
        // Stable, so among equals the earlier shot wins.
        series.sort_by(|&a, &b| better(shots[a].sharpness, shots[b].sharpness));
        let mut left = keep;
        let place = |(k, &i): (usize, &usize)| {
            let lacks_detail = lacks_detail(shots[i].detail, min_detail);
            let keep = match shots[i].sharpness {
                Some(judged) if judged.part == Class::Head => left > 0 && !lacks_detail,
                // It does not move up when shots with a head are thrown out.
                Some(_) => left > 0 && k < keep.into(),
                None => false,
            };
            left -= u16::from(keep);
            let place = Place {
                series: ranked.len() + 1,
                rank: k + 1,
                of: series.len(),
                keep,
                lacks_detail,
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

    pub fn judgement(&self, birds: &[Bird]) -> String {
        let reason = if self.lacks_detail {
            "too little detail, "
        } else {
            ""
        };
        format!("{reason}{}", judgement(birds))
    }

    /// `series 3, 1 of 5, keep, head sharp (blur 12, detail 24.3)`
    pub fn line(&self, birds: &[Bird]) -> String {
        format!(
            "series {}, {} of {}{}, {}",
            self.series,
            self.rank,
            self.of,
            if self.keep { ", keep" } else { "" },
            self.judgement(birds)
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
            detail: None,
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
                detail: None,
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

    /// A bird whose head has this much detail, or that shows no head
    fn bird(detail: Option<f32>) -> Bird {
        let part = detail.map_or(Class::Bird, |_| Class::Head);
        let mut judged = judged(part, 90.0, 4.0, 300);
        judged.sharpness.detail = detail;
        Bird {
            sharpness: Some(judged),
            ..Bird::default()
        }
    }

    /// The places of photos, each with its minute and its birds, by series and rank
    fn places(photos: &[(u32, &[Bird])], keep: u16, min_detail: f32) -> Vec<Place> {
        let day = NaiveDate::from_ymd_opt(2026, 5, 1).unwrap();
        let shot = |&(minute, birds): &(u32, &[Bird])| {
            Shot::new(
                Path::new("a.jpg"),
                day.and_hms_opt(6, minute, 0),
                None,
                birds,
            )
        };
        let shots = Vec::from_iter(photos.iter().map(shot));
        let ranked = rank(&Vec::from_iter(&shots), GAP, keep, min_detail);
        ranked
            .into_iter()
            .flatten()
            .map(|(_, place)| place)
            .collect()
    }

    fn keeps(photos: &[(u32, &[Bird])], keep: u16, min_detail: f32) -> Vec<bool> {
        let places = places(photos, keep, min_detail);
        places.iter().map(|place| place.keep).collect()
    }

    #[test]
    fn a_shot_with_too_little_detail_is_never_kept() {
        let birds = [11.0, 12.5, 11.5, 11.49, 0.0].map(|detail| [bird(Some(detail))]);
        let [a, b, c, d, e] = &birds;
        // Two series: the best shot of the first has too little, and both shots of the second.
        let day: [(u32, &[Bird]); 5] = [(0, a), (0, b), (0, c), (9, d), (9, e)];
        assert_eq!(keeps(&day, 1, 11.5), [false, true, false, false, false]);
        assert_eq!(keeps(&day, 9, 11.5), [false, true, true, false, false]);
        assert_eq!(keeps(&day, 1, 0.0), [true, false, false, true, false]);
    }

    #[test]
    fn one_head_with_enough_detail_will_do() {
        let mut birds = [bird(Some(11.0)), bird(Some(12.5))];
        birds[1].sharpness.as_mut().unwrap().sharpness.resolved = 1.0;
        let place = places(&[(0, &birds)], 1, 11.5)[0];
        assert!(place.keep && !place.lacks_detail);
        assert_eq!(
            place.judgement(&birds),
            "head blurred (blur 90, detail 12.5)"
        );
    }

    #[test]
    fn a_single_blurred_shot_gets_one_star_and_the_reason() {
        let blurred = [bird(Some(11.499))];
        let [thrown_out, kept] = [11.5, 0.0].map(|limit| places(&[(0, &blurred)], 1, limit)[0]);
        assert_eq!(thrown_out.stars(&blurred), Some(1));
        assert_eq!(kept.stars(&blurred), Some(5));
        let reason = "series 1, 1 of 1, too little detail, head blurred (blur 90, detail 11.4)";
        assert_eq!(thrown_out.line(&blurred), reason);
        let line = "series 1, 1 of 1, keep, head blurred (blur 90, detail 11.4)";
        assert_eq!(kept.line(&blurred), line);
    }

    #[test]
    fn a_shot_without_a_head_is_not_thrown_out_and_one_without_a_bird_not_kept() {
        let headless = [bird(None)];
        let places = places(
            &[(0, &headless), (9, &[]), (10, &[Bird::default()])],
            1,
            11.5,
        );
        assert!(!places.iter().any(|place| place.lacks_detail));
        assert_eq!(places[0].stars(&headless), Some(5));
        assert_eq!(places[1].stars(&[]), None);
        assert_eq!(places[2].stars(&[Bird::default()]), None);
    }

    #[test]
    fn a_shot_without_a_head_does_not_take_the_place_of_a_blurred_one() {
        let [blurred, good, headless] = [Some(9.0), Some(20.0), None].map(|d| [bird(d)]);
        assert_eq!(keeps(&[(0, &blurred), (0, &headless)], 1, 11.5), [false; 2]);
        assert_eq!(
            keeps(&[(0, &blurred), (0, &headless)], 2, 11.5),
            [false, true]
        );
        assert_eq!(keeps(&[(0, &good), (0, &headless)], 2, 11.5), [true; 2]);
    }
}
