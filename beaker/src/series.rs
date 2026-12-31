//! Grouping shots into series, ranking the shots of a series, and rejecting those with too little detail.
//!
//! See evaluation/series/RESULTS.md for how well the series and the ranking match the choices of people,
//! evaluation/outline/RESULTS.md for splitting them by pose, and evaluation/cull/RESULTS.md for the limit on the detail.

use std::path::{Path, PathBuf};

use chrono::NaiveDateTime;
use serde::{Deserialize, Serialize};

use crate::detector::{best, best_first, Bird, Judged, Worth};
use crate::photo::{parent, real};
use crate::sharpness::Sharpness;
use crate::sort::Sort;

/// How many seconds may lie between the shots of a series, and how many of them to keep, unless told
/// otherwise.
pub const GAP: f64 = 2.0;
pub const KEEP: u16 = 1;

/// A focal length more than this many times longer or shorter gives another view.
const OTHER_VIEW: f32 = 2.0;

/// Differences between two shots that weigh the same: between the places of the head in the bird's box, between the
/// directions of the bird and of its head in degrees, and by how much one box is wider for its height than the other.
const HEAD_MOVED: f32 = 0.2;
const BIRD_TURNED: f32 = 28.0;
const HEAD_TURNED: f32 = 38.0;
const WIDER: f32 = 1.38;

/// How shots are grouped into series, and which of them to keep.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Rules {
    /// The most seconds between two consecutive shots of a series.
    pub gap: f64,
    /// Whether to split the series by the pose of the bird. Each pose is then a series of its own.
    pub by_pose: bool,
    /// How many shots to keep of each series.
    pub keep: u16,
    /// A shot is not kept if it shows heads but none of them has this much detail. A shot in which no head was found has
    /// no detail to compare, so the limit does not apply to it.
    pub detail: Option<f32>,
}

impl Default for Rules {
    fn default() -> Self {
        Self {
            gap: GAP,
            by_pose: false,
            keep: KEEP,
            detail: None,
        }
    }
}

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
    /// That of the best bird, by which `Rules::by_pose` splits a series.
    pub posture: Option<Posture>,
}

/// How a bird holds itself, as far as the detector tells. `scene::Pose` is something else: what the bird is doing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Posture {
    /// The center of the head, as fractions of the width and height of the bird's box.
    head: Option<(f32, f32)>,
    /// Directions of the bird and of its head, in degrees.
    bird_angle: Option<f32>,
    head_angle: Option<f32>,
    /// Width of the bird's box, divided by its height.
    aspect: f32,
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
        let best = best(birds);
        Self {
            folder: real(parent(photo)),
            taken,
            focal_mm,
            worth: best.and_then(Bird::worth),
            detail: most_detail(birds),
            posture: best.and_then(Posture::of),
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

impl Posture {
    /// `None` if the bird's box is empty, which only happens in an odd JSON record.
    fn of(bird: &Bird) -> Option<Self> {
        let body = bird.body.bbox;
        let (width, height) = (body.width(), body.height());
        let place = |(x, y): (f32, f32)| ((x - body.x1) / width, (y - body.y1) / height);
        (width > 0.0 && height > 0.0).then(|| Self {
            head: bird.head.map(|head| place(head.bbox.center())),
            bird_angle: bird.body.angle_degrees,
            head_angle: bird.head.and_then(|head| head.angle_degrees),
            aspect: width / height,
        })
    }

    /// How differently the bird holds itself in two shots. Up to 1, they show the same pose. What is unknown in one of
    /// them is left out.
    fn apart(&self, other: &Self) -> f32 {
        let moved = |(a, b): ((f32, f32), (f32, f32))| (a.0 - b.0).hypot(a.1 - b.1) / HEAD_MOVED;
        let turned = |(a, b): (f32, f32)| {
            let around = (a - b).rem_euclid(360.0);
            around.min(360.0 - around)
        };
        let differences = [
            self.head.zip(other.head).map(moved),
            (self.bird_angle.zip(other.bird_angle)).map(|two| turned(two) / BIRD_TURNED),
            (self.head_angle.zip(other.head_angle)).map(|two| turned(two) / HEAD_TURNED),
            Some((self.aspect.ln() - other.aspect.ln()) / WIDER.ln()),
        ];
        let known = Vec::from_iter(differences.into_iter().flatten());
        4.0 * known.iter().map(|one| one * one).sum::<f32>() / known.len() as f32
    }
}

/// Series of shots without a great change of zoom, each at most `gap` seconds after the one before. A
/// shot without a time is a series of its own. Gives indices into `shots`: each series by time, the
/// series in the order of their first shots.
fn group(shots: &[&Shot], gap: f64) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..shots.len()).collect();
    order.order_by(|&a, &b| {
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
    series.order_by_key(|series| series.iter().min().copied());
    series
}

/// The poses in a series, in the order in which they first appear. The shots of a pose need not follow each other. Those
/// without a bird go to the first pose.
fn poses(shots: &[&Shot], series: &[usize]) -> Vec<Vec<usize>> {
    let posture = |&i: &usize| Some((i, shots[i].posture?));
    let seen = Vec::from_iter(series.iter().filter_map(posture));
    let blank = series.iter().filter(|&&i| shots[i].posture.is_none());
    let groups = linked(seen.len(), |a, b| seen[a].1.apart(&seen[b].1));
    let mut poses = Vec::from_iter(
        (groups.iter()).map(|group| Vec::from_iter(group.iter().map(|&k| seen[k].0))),
    );
    if poses.is_empty() {
        poses.push(Vec::new());
    }
    poses[0].extend(blank);
    let place = |i: &usize| (shots[*i].taken, *i);
    poses.iter_mut().for_each(|pose| pose.order_by_key(place));
    poses
}

/// Groups of the numbers below `count` in which no two are more than 1 `apart`, by complete linkage: joins the two
/// groups with the smallest largest distance, again and again. Of equal ones, it joins the first ones first.
fn linked(count: usize, apart: impl Fn(usize, usize) -> f32) -> Vec<Vec<usize>> {
    let mut groups = Vec::from_iter((0..count).map(|k| vec![k]));
    // The largest distance between two members of the groups i < j is `far[i][j]`, and `near[i]` is the nearest j.
    let distance = |i: usize, j: usize| if i < j { apart(i, j) } else { f32::INFINITY };
    let mut far =
        Vec::from_iter((0..count).map(|i| Vec::from_iter((0..count).map(|j| distance(i, j)))));
    let nearest = |row: &Vec<f32>| {
        let least = (0..count).min_by(|&a, &b| row[a].total_cmp(&row[b]));
        least.unwrap_or_default()
    };
    let mut near = Vec::from_iter(far.iter().map(nearest));
    while let Some(i) = (0..count).min_by(|&a, &b| far[a][near[a]].total_cmp(&far[b][near[b]])) {
        let j = near[i];
        if far[i][j] > 1.0 {
            break;
        }
        let joined = std::mem::take(&mut groups[j]);
        groups[i].extend(joined);
        for k in 0..count {
            let gone = std::mem::replace(&mut far[k.min(j)][k.max(j)], f32::INFINITY);
            let own = &mut far[k.min(i)][k.max(i)];
            *own = own.max(gone);
        }
        for k in 0..count {
            if k == i || near[k] == i || near[k] == j {
                near[k] = nearest(&far[k]);
            }
        }
    }
    groups.retain(|group| !group.is_empty());
    groups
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
        Some(judged) => {
            let detail = most_detail(birds);
            let sharpness = Sharpness {
                detail,
                ..judged.sharpness
            };
            Judged::new(judged.part, sharpness).to_string()
        }
    }
}

/// The shots by series, each with its index in `shots`: the best of a series first, and the series in the
/// order of the shots. A shot without a bird is never kept.
pub fn rank(shots: &[&Shot], rules: &Rules) -> Vec<Vec<(usize, Place)>> {
    let mut all = group(shots, rules.gap);
    if rules.by_pose {
        all = (all.iter())
            .flat_map(|series| poses(shots, series))
            .collect();
    }
    let mut ranked = Vec::new();
    for mut series in all {
        // Stable, so among equals the earlier shot wins.
        series.order_by(|&a, &b| best_first(shots[a].worth, shots[b].worth));
        let mut left = rules.keep;
        let place = |(k, &i): (usize, &usize)| {
            let detail = shots[i].detail;
            let lacks_detail = detail.is_some_and(|d| rules.detail.is_some_and(|min| d < min));
            // A shot without a head does not move up when shots with a head lack detail.
            let is_next = left > 0 && (detail.is_some() || k < rules.keep.into());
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
    use crate::detector::{Class, Found};
    use crate::geometry::BBox;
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
            posture: None,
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
            ..Found::default()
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
            sharpness: Some(Judged::new(
                head.map_or(Class::Bird, |_| Class::Head),
                sharpness,
            )),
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
        let rules = Rules {
            keep,
            detail: min_detail,
            ..Rules::default()
        };
        let ranked = rank(&Vec::from_iter(&shots), &rules);
        ranked.into_iter().flatten().collect()
    }

    /// The birds of the table in evaluation/outline/RESULTS.md: box, box of the head, directions of the bird and the head
    fn poses_of_the_evaluation() -> [Bird; 5] {
        [
            (
                [100.0, 100.0, 500.0, 400.0],
                0.0,
                Some(([400.0, 100.0, 500.0, 180.0], 0.0)),
            ),
            (
                [300.0, 120.0, 710.0, 420.0],
                10.0,
                Some(([590.0, 120.0, 690.0, 200.0], 340.0)),
            ),
            (
                [100.0, 100.0, 500.0, 400.0],
                180.0,
                Some(([150.0, 100.0, 250.0, 180.0], 180.0)),
            ),
            ([100.0, 100.0, 500.0, 400.0], 350.0, None),
            ([100.0, 100.0, 400.0, 400.0], 0.0, None),
        ]
        .map(|(body, angle, head)| {
            let found = |[x1, y1, x2, y2]: [f32; 4], angle| Found {
                bbox: BBox::new(x1, y1, x2, y2),
                angle_degrees: Some(angle),
                ..Found::default()
            };
            Bird {
                body: found(body, angle),
                head: head.map(|(head, angle)| found(head, angle)),
                ..bird(head.map(|_| 100.0), 1.0)
            }
        })
    }

    /// Shots of these birds within the same second. `None` is a photo without a bird.
    fn at_once(birds: &[Option<Bird>]) -> Vec<Shot> {
        let shot = |bird: &Option<Bird>| Shot {
            worth: bird.as_ref().and_then(Bird::worth),
            posture: bird.as_ref().and_then(Posture::of),
            ..shot(0.0, 400.0)
        };
        birds.iter().map(shot).collect()
    }

    const BY_POSE: Rules = Rules {
        gap: GAP,
        by_pose: true,
        keep: KEEP,
        detail: None,
    };

    #[test]
    fn poses_are_as_far_apart_as_in_the_evaluation() {
        let birds = poses_of_the_evaluation();
        let table: [&[f32]; 5] = [
            &[],
            &[0.463],
            &[73.53, 62.99],
            &[0.255, 1.032, 73.72],
            &[1.596, 2.136, 84.25, 1.851],
        ];
        let posture = |k: usize| Posture::of(&birds[k]).unwrap();
        for (a, row) in table.iter().enumerate() {
            for (b, expected) in row.iter().enumerate() {
                let found = posture(a).apart(&posture(b));
                assert!((found / expected - 1.0).abs() < 2e-3, "{a} {b}: {found}");
            }
        }
        let shots = at_once(&birds.map(Some));
        let split = poses(&Vec::from_iter(&shots), &[0, 1, 2, 3, 4]);
        assert_eq!(split, [vec![0, 3], vec![1], vec![2], vec![4]]);
    }

    #[test]
    fn each_pose_is_a_series_of_its_own() {
        // It looks back, looks forward twice, and looks back again. The last shot has no bird.
        let [forward, _, back, ..] = poses_of_the_evaluation();
        let [back, forward] = [Some(back), Some(forward)];
        let mut shots = at_once(&[back.clone(), forward.clone(), forward, back, None]);
        shots.push(shot(10.0, 400.0));
        let ranked = rank(&Vec::from_iter(&shots), &BY_POSE);
        let summary =
            |(i, place): &(usize, Place)| (*i, place.series, [place.rank, place.of], place.keep);
        let summary = Vec::from_iter(ranked.iter().flatten().map(summary));
        let expected = [
            (0, 1, [1, 3], true),
            (3, 1, [2, 3], false),
            (4, 1, [3, 3], false),
            (1, 2, [1, 2], true),
            (2, 2, [2, 2], false),
            (5, 3, [1, 1], false),
        ];
        assert_eq!(summary, expected);
    }

    #[test]
    fn the_pose_does_not_matter_by_default() {
        let shots = at_once(&poses_of_the_evaluation().map(Some));
        let mut without = shots.clone();
        without.iter_mut().for_each(|shot| shot.posture = None);
        let rank = |shots: &[Shot], rules: &Rules| rank(&Vec::from_iter(shots), rules);
        let ranked = rank(&shots, &Rules::default());
        assert_eq!(ranked.len(), 1);
        assert_eq!(ranked, rank(&without, &Rules::default()));
        assert_ne!(ranked, rank(&shots, &BY_POSE));
        // Neither does it for the settings that an earlier version has saved.
        let old = r#"{"gap":2.0,"keep":1,"detail":null}"#;
        assert_eq!(
            serde_json::from_str::<Rules>(old).unwrap(),
            Rules::default()
        );
    }

    #[test]
    fn groups_are_joined_from_the_closest_on_and_every_two_members_are_close() {
        let linked = |all: &[f32]| linked(all.len(), |a, b| (all[a] - all[b]).abs());
        assert_eq!(linked(&[0.0, 0.9, 1.7]), [vec![0], vec![1, 2]]);
        assert_eq!(linked(&[0.0, 0.8, 1.7]), [vec![0, 1], vec![2]]);
        assert_eq!(linked(&[1.0, 0.0, 2.0]), [vec![0, 1], vec![2]]);
        assert_eq!(
            linked(&[0.0, 5.0, 0.4, 5.5, 1.0]),
            [vec![0, 2, 4], vec![1, 3]]
        );
        assert_eq!(linked(&[1.0]), [vec![0]]);
        assert!(linked(&[]).is_empty());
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
        let line = "series 1, 1 of 2, keep, head (blur 90, detail 12.5)";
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
        assert_eq!(judgement, "head (blur 90, detail 12.5)");
    }

    #[test]
    fn a_shot_with_too_little_detail_gets_one_star_and_the_reason() {
        let blurred = detailed(11.4999);
        let place = |limit| ranked(&[(0, &blurred)], 1, limit)[0].1;
        assert_eq!(place(Some(11.5)).stars(&blurred), Some(1));
        assert_eq!(place(None).stars(&blurred), Some(5));
        let line = "series 1, 1 of 1, too little detail, head (blur 90, detail 11.4)";
        assert_eq!(place(Some(11.5)).line(&blurred), line);
        let line = "series 1, 1 of 1, keep, head (blur 90, detail 11.4)";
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
