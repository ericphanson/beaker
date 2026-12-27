//! Groups shots taken in quick succession into series, and orders each series by how much one can see of
//! the bird's head. evaluation/series/RESULTS.md compares both with what people would do, and
//! evaluation/cull/RESULTS.md does so for the optional limit below which no shot is kept.

use std::path::{Path, PathBuf};

use chrono::NaiveDateTime;
use serde::{Deserialize, Serialize};

use crate::detector::{best, best_first, Bird, Worth};
use crate::photo::{parent, real};

/// How many seconds may lie between the shots of a series, and how many of them to keep, unless told
/// otherwise.
pub const GAP: f64 = 2.0;
pub const KEEP: u16 = 1;

/// A focal length more than this many times longer or shorter gives another view.
const OTHER_VIEW: f32 = 2.0;

/// What decides which series a shot belongs to, its rank there, and whether it has enough detail.
#[derive(Debug, Clone, PartialEq)]
pub struct Shot {
    pub folder: PathBuf,
    pub taken: Option<NaiveDateTime>,
    pub focal_mm: Option<f32>,
    /// That of the best bird. `None` if no bird could be measured.
    pub worth: Option<Worth>,
    /// The highest `detail` of any head in the photo.
    pub detail: Option<f32>,
}

/// A photo's place among the shots like it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Place {
    /// Counts from 1, in the order of the photos.
    pub series: usize,
    /// 1 is the best shot of the series.
    pub rank: usize,
    pub of: usize,
    pub keep: bool,
    /// Not kept, whatever its rank, because no head has the minimum detail.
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
            worth: best(birds).and_then(Bird::worth),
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

fn most_detail(birds: &[Bird]) -> Option<f32> {
    let judged = birds.iter().filter_map(|bird| bird.sharpness);
    judged
        .filter_map(|one| one.sharpness.detail)
        .reduce(f32::max)
}

/// How sharp the bird is that a photo is judged by, but with the detail of the head that has the most.
pub fn judgement(birds: &[Bird]) -> String {
    match best(birds).and_then(|bird| bird.sharpness) {
        None if birds.is_empty() => "no birds".to_string(),
        None => "nothing to judge".to_string(),
        Some(mut judged) => {
            judged.sharpness.detail = most_detail(birds);
            judged.to_string()
        }
    }
}

/// The shots by series, each with its index in `shots`: the best of a series first, and the series in the
/// order of the shots. At most `keep` of each series are kept, and never one without a bird. With
/// `min_detail`, a shot is not kept either if it shows heads but none of them has that much detail. A shot
/// in which no head was found has no detail to compare, so the limit does not apply to it.
pub fn rank(
    shots: &[&Shot],
    gap: f64,
    keep: u16,
    min_detail: Option<f32>,
) -> Vec<Vec<(usize, Place)>> {
    let mut ranked = Vec::new();
    for mut series in group(shots, gap) {
        // Stable, so among equals the earlier shot wins.
        series.sort_by(|&a, &b| best_first(shots[a].worth, shots[b].worth));
        let mut left = keep;
        let place = |(k, &i): (usize, &usize)| {
            let detail = shots[i].detail;
            let lacks_detail = detail.is_some_and(|d| min_detail.is_some_and(|min| d < min));
            // A shot without a head does not move up when shots with a head lack detail.
            let is_next = left > 0 && (detail.is_some() || k < keep.into());
            let keep = is_next && !lacks_detail && shots[i].worth.is_some();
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
        best(birds)?;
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
    use crate::detector::{Class, Found, Judged};
    use crate::geometry::BBox;
    use crate::sharpness::{Sharpness, Verdict};
    use chrono::NaiveDate;

    fn shot(second: f64, focal_mm: f32) -> Shot {
        let start = NaiveDate::from_ymd_opt(2026, 5, 1).unwrap();
        let start = start.and_hms_opt(6, 0, 0).unwrap();
        Shot {
            folder: "day".into(),
            taken: Some(start + chrono::Duration::milliseconds((second * 1000.0) as i64)),
            focal_mm: Some(focal_mm),
            worth: None,
            detail: None,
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

    /// A bird 1000 pixels across, with a head of the given size if any, and edges of the given width
    fn bird(head: Option<f32>, edge: f32) -> Bird {
        let found = |side| Found {
            bbox: BBox::new(0.0, 0.0, side, side),
            confidence: 0.9,
            angle_degrees: None,
        };
        let side = head.unwrap_or(1000.0);
        let sharpness = Sharpness {
            blur: 90.0,
            resolved: side / edge,
            pixels: side as u32,
            detail: head.map(|side| side.sqrt() / edge),
        };
        Bird {
            body: found(1000.0),
            head: head.map(found),
            sharpness: Some(Judged {
                part: head.map_or(Class::Bird, |_| Class::Head),
                verdict: Verdict::Blurred,
                sharpness,
            }),
            ..Bird::default()
        }
    }

    /// Photos given by minute and birds, as `rank` orders them: the index of each and its place
    fn ranked(
        photos: &[(u32, &[Bird])],
        keep: u16,
        min_detail: Option<f32>,
    ) -> Vec<(usize, Place)> {
        let day = NaiveDate::from_ymd_opt(2026, 5, 1).unwrap();
        let shot = |&(minute, birds): &(u32, &[Bird])| {
            let taken = day.and_hms_opt(6, minute, 0);
            Shot::new(Path::new("a.jpg"), taken, None, birds)
        };
        let shots = Vec::from_iter(photos.iter().map(shot));
        let ranked = rank(&Vec::from_iter(&shots), GAP, keep, min_detail);
        ranked.into_iter().flatten().collect()
    }

    /// The photos that are kept
    fn kept(photos: &[(u32, &[Bird])], keep: u16, min_detail: Option<f32>) -> Vec<usize> {
        let ranked = ranked(photos, keep, min_detail);
        let kept = ranked.iter().filter(|(_, place)| place.keep);
        kept.map(|&(i, _)| i).collect()
    }

    #[test]
    fn the_head_that_shows_the_most_comes_first_and_birds_without_one_last() {
        let birds = [
            [bird(None, 1.0)],        // 1000 edge widths across, but no head
            [bird(Some(400.0), 1.5)], // 267
            [bird(Some(800.0), 1.9)], // 421: wider edges, but the bird is closer
            [bird(Some(60.0), 0.9)],  // 67
            [bird(Some(800.0), 1.9)], // As good, but later
            [bird(None, 4.0)],
        ];
        let mut photos = Vec::from_iter(birds.iter().map(|birds| (0, &birds[..])));
        photos.push((0, &[]));
        let order = Vec::from_iter(ranked(&photos, 1, None).iter().map(|&(i, _)| i));
        assert_eq!(order, [2, 4, 1, 3, 0, 5, 6]);
    }

    #[test]
    fn a_photo_is_judged_by_its_best_bird() {
        let small_but_sharper = bird(Some(100.0), 1.0);
        let birds = [small_but_sharper, bird(None, 0.8), bird(Some(400.0), 1.6)];
        let other = [bird(Some(120.0), 1.0)];
        let places = ranked(&[(0, &other), (0, &birds)], 1, None);
        assert_eq!(places[0].0, 1);
        let line = "series 1, 1 of 2, keep, head blurred (blur 90, detail 12.5)";
        assert_eq!(places[0].1.line(&birds), line);
    }

    #[test]
    fn the_best_are_kept_however_blurred_but_nothing_without_a_bird() {
        let blurred = [bird(Some(30.0), 9.0)];
        let headless = [bird(None, 9.0)];
        let nothing = [Bird::default()];
        let day: [(u32, &[Bird]); 5] = [
            (0, &blurred),
            (0, &headless),
            (9, &headless),
            (10, &nothing),
            (11, &[]),
        ];
        assert_eq!(kept(&day, 1, None), [0, 2]);
        assert_eq!(kept(&day, 2, None), [0, 1, 2]);
        let places = ranked(&day, 1, None);
        assert!(!places.iter().any(|(_, place)| place.lacks_detail));
        let stars = |&(i, place): &(usize, Place)| place.stars(day[i].1);
        let stars = Vec::from_iter(places.iter().map(stars));
        assert_eq!(stars, [Some(5), Some(1), Some(5), None, None]);
    }

    /// A bird whose head has this much detail
    fn detailed(detail: f32) -> [Bird; 1] {
        [bird(Some(400.0), 20.0 / detail)]
    }

    #[test]
    fn a_shot_below_the_minimum_detail_is_never_kept() {
        let birds = [12.0, 12.5, 11.0, 11.49].map(detailed);
        let [a, b, c, d] = &birds;
        let day: [(u32, &[Bird]); 4] = [(0, a), (0, b), (0, c), (9, d)];
        assert_eq!(kept(&day, 1, Some(11.5)), [1]);
        assert_eq!(kept(&day, 9, Some(11.5)), [1, 0]);
        assert_eq!(kept(&day, 1, None), [1, 3]);
        // A detail equal to the limit is enough.
        assert_eq!(
            kept(
                &day[..1],
                1,
                Some(a[0].sharpness.unwrap().sharpness.detail.unwrap())
            ),
            [0]
        );
    }

    #[test]
    fn one_head_with_enough_detail_is_enough() {
        // The large head shows more, the small one has finer edges for its size.
        let birds = [bird(Some(900.0), 3.0), bird(Some(100.0), 0.8)];
        let place = ranked(&[(0, &birds)], 1, Some(11.5))[0].1;
        assert!(place.keep && !place.lacks_detail);
        let judgement = place.judgement(&birds);
        assert_eq!(judgement, "head blurred (blur 90, detail 12.5)");
    }

    #[test]
    fn a_shot_with_too_little_detail_gets_one_star_and_the_reason() {
        let blurred = detailed(11.4999);
        let place = |limit| ranked(&[(0, &blurred)], 1, limit)[0].1;
        assert_eq!(place(Some(11.5)).stars(&blurred), Some(1));
        assert_eq!(place(None).stars(&blurred), Some(5));
        let line = "series 1, 1 of 1, too little detail, head blurred (blur 90, detail 11.4)";
        assert_eq!(place(Some(11.5)).line(&blurred), line);
        let line = "series 1, 1 of 1, keep, head blurred (blur 90, detail 11.4)";
        assert_eq!(place(None).line(&blurred), line);
    }

    #[test]
    fn the_minimum_does_not_apply_without_a_head_but_such_a_shot_replaces_no_other() {
        let (blurred, good, headless) = (detailed(9.0), detailed(20.0), [bird(None, 9.0)]);
        let limit = Some(11.5);
        assert_eq!(kept(&[(0, &headless), (1, &[])], 1, limit), [0]);
        assert_eq!(kept(&[(0, &blurred), (0, &headless)], 1, limit), [0; 0]);
        assert_eq!(kept(&[(0, &blurred), (0, &headless)], 2, limit), [1]);
        assert_eq!(kept(&[(0, &good), (0, &headless)], 2, limit), [0, 1]);
    }
}
