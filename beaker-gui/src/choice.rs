//! What the photographer looks at and decides. No window, files or threads.

use std::collections::BTreeMap;

use beaker::commands::cull::{rank, Look, Place, GAP, KEEP};
use beaker::detector::Bird;
use beaker::photo::Source;
use beaker::series::MIN_DETAIL;

use crate::work::tell;

/// No photo further than this from the one shown is read ahead.
const FAR: usize = 8;

/// What beaker found in one photo.
pub struct Seen {
    pub look: Look,
    pub birds: Vec<Bird>,
    /// Width and height in pixels.
    pub size: [u32; 2],
    /// Those that the photographer decided on at an earlier time.
    pub stars: Option<u8>,
}

impl Seen {
    /// The bird that the photo is judged by.
    fn judged_bird(&self) -> Option<&Bird> {
        let part = |bird: &Bird| bird.head.unwrap_or(bird.body).bbox;
        let mut birds = self.birds.iter();
        birds.find(|bird| Some(part(bird)) == self.look.head)
    }
}

/// What becomes of one photo.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fate {
    pub photo: usize,
    pub keep: bool,
    /// Whether the photographer decided so, not beaker.
    pub is_decided: bool,
    /// `None` for a photo without a bird that the photographer left alone.
    pub stars: Option<u8>,
}

/// Photos are known by their index in `files`.
#[derive(Default)]
pub struct Choice {
    /// The photos, and after them what was opened but is no photo.
    pub files: Vec<Source>,
    /// How many of `files` are photos.
    pub photos: usize,
    /// `None` until beaker has looked.
    answers: Vec<Option<Result<Seen, String>>>,
    /// As `beaker cull` forms and sorts them. Last come the files that cannot be read, if any.
    series: Vec<Vec<usize>>,
    places: BTreeMap<usize, Place>,
    /// What the photographer decided: whether to keep a photo, or `None` to leave it to beaker.
    decisions: BTreeMap<usize, Option<bool>>,
    pub is_unsaved: bool,
    /// `None` until there is a photo to show.
    current: Option<usize>,
    /// Whether the photographer has chosen a photo. Until then the best of the first series is shown.
    has_begun: bool,
    only_kept: bool,
}

impl Choice {
    /// `problems` are what was opened but is no photo, and why.
    pub fn new(photos: Vec<Source>, problems: Vec<(String, anyhow::Error)>) -> Self {
        let mut choice = Self {
            photos: photos.len(),
            answers: photos.iter().map(|_| None).collect(),
            files: photos,
            ..Self::default()
        };
        for (name, problem) in problems {
            choice.files.push(Source {
                path: name.clone().into(),
                relative: name.into(),
            });
            choice.answers.push(Some(Err(tell(&problem))));
        }
        choice.sort();
        choice
    }

    pub fn answer(&mut self, photo: usize, answer: Result<Seen, String>) {
        self.answers[photo] = Some(answer);
        self.sort();
    }

    fn sort(&mut self) {
        let (seen, looks): (Vec<usize>, Vec<&Look>) = self
            .answers
            .iter()
            .enumerate()
            .filter_map(|(i, answer)| Some((i, &answer.as_ref()?.as_ref().ok()?.look)))
            .unzip();
        let ranked = rank(&looks, GAP, KEEP, MIN_DETAIL);
        let places = ranked.iter().flatten().map(|&(k, place)| (seen[k], place));
        self.places = places.collect();
        let series = |series: &Vec<(usize, Place)>| series.iter().map(|&(k, _)| seen[k]).collect();
        self.series = ranked.iter().map(series).collect();
        let failed = |&i: &usize| matches!(self.answers[i], Some(Err(_)));
        let failed: Vec<usize> = (0..self.answers.len()).filter(failed).collect();
        if !failed.is_empty() {
            self.series.push(failed);
        }
        // A file that cannot be read is shown first only if all photos are like it.
        let is_done = self.photos > 0 && self.answered() == self.photos;
        if !self.has_begun && (is_done || !self.places.is_empty()) {
            self.current = self.series.first().map(|series| series[0]);
        }
        self.settle();
    }

    /// The photo to show, if there is one.
    pub fn current(&self) -> Option<usize> {
        self.current.filter(|&photo| self.shows(photo))
    }

    pub fn go_to(&mut self, photo: usize) {
        self.current = Some(photo);
        self.has_begun = true;
    }

    pub fn answer_of(&self, photo: usize) -> Option<&Result<Seen, String>> {
        self.answers[photo].as_ref()
    }

    pub fn seen(&self, photo: usize) -> Option<&Seen> {
        self.answer_of(photo)?.as_ref().ok()
    }

    pub fn place(&self, photo: usize) -> Option<&Place> {
        self.places.get(&photo)
    }

    pub fn keeps(&self, photo: usize) -> bool {
        let proposed = || self.place(photo).is_some_and(|place| place.keep);
        self.decision(photo).unwrap_or_else(proposed)
    }

    /// What the photographer wants, now or by the stars of an earlier time.
    pub fn decision(&self, photo: usize) -> Option<bool> {
        let decided = self.decisions.get(&photo).copied();
        decided.unwrap_or_else(|| Some(self.seen(photo)?.stars? >= 3))
    }

    /// How many decisions come from stars written earlier.
    pub fn earlier_decisions(&self) -> usize {
        let is_earlier =
            |&&i: &&usize| !self.decisions.contains_key(&i) && self.decision(i).is_some();
        self.places.keys().filter(is_earlier).count()
    }

    /// Notes what the photographer wants with the photo shown; `None` leaves it to beaker.
    pub fn decide(&mut self, keep: Option<bool>) {
        let Some(photo) = self.current().filter(|&photo| self.seen(photo).is_some()) else {
            return;
        };
        if self.decision(photo) == keep {
            return;
        }
        self.decisions.insert(photo, keep);
        self.has_begun = true;
        self.is_unsaved = true;
        self.settle();
    }

    pub fn only_kept(&self) -> bool {
        self.only_kept
    }

    pub fn show_only_kept(&mut self, only_kept: bool) {
        self.only_kept = only_kept;
        self.settle();
    }

    fn shows(&self, photo: usize) -> bool {
        !self.only_kept || self.keeps(photo)
    }

    /// Moves on when the photo shown is no longer among those to show, within the series if possible.
    fn settle(&mut self) {
        if self.current().is_none() {
            let next = self.shot_beside(true);
            let series = |photo: Option<usize>| photo.and_then(|photo| self.row_of(photo));
            let row = series(self.current);
            let same = next.filter(|_| series(next) == row);
            let first = || self.first_shown(&self.series[row?]);
            let next = same.or_else(first).or(next).or(self.shot_beside(false));
            self.current = next.or(self.current);
        }
    }

    fn first_shown(&self, row: &[usize]) -> Option<usize> {
        row.iter().copied().find(|&photo| self.shows(photo))
    }

    /// The photos to show side by side: the series of the one shown, or all that are kept.
    pub fn strip(&self) -> Vec<usize> {
        if self.only_kept {
            let kept = self.series.iter().flatten().copied();
            return kept.filter(|&photo| self.keeps(photo)).collect();
        }
        let row = self.current.and_then(|photo| self.row_of(photo));
        row.map_or(Vec::new(), |row| self.series[row].clone())
    }

    /// Where in `series` a photo is.
    fn row_of(&self, photo: usize) -> Option<usize> {
        self.series.iter().position(|row| row.contains(&photo))
    }

    /// The next or previous shot; after the last one of a series comes the next series.
    pub fn shot_beside(&self, next: bool) -> Option<usize> {
        let current = self.current?;
        let shots: Vec<usize> = self.series.iter().flatten().copied().collect();
        let here = shots.iter().position(|&photo| photo == current)?;
        let shown = |&photo: &usize| self.shows(photo);
        if next {
            shots[here + 1..].iter().copied().find(shown)
        } else {
            shots[..here].iter().copied().rfind(shown)
        }
    }

    /// The best shot of the next or previous series.
    pub fn series_beside(&self, next: bool) -> Option<usize> {
        let row = self.row_of(self.current?)?;
        let first = |row: &Vec<usize>| self.first_shown(row);
        if next {
            self.series[row + 1..].iter().find_map(first)
        } else {
            self.series[..row].iter().rev().find_map(first)
        }
    }

    /// The photos to have at hand, most urgent first.
    pub fn at_hand(&self) -> Vec<usize> {
        let strip = self.strip();
        let here = strip.iter().position(|&photo| Some(photo) == self.current);
        let Some(here) = here else {
            return Vec::new();
        };
        let mut photos = vec![strip[here]];
        for away in 1..=FAR {
            photos.extend(strip.get(here + away));
            photos.extend(here.checked_sub(away).map(|k| strip[k]));
            // The strip of the kept ones holds the other series already.
            if away == 1 && !self.only_kept {
                photos.extend(self.series_beside(true));
                photos.extend(self.series_beside(false));
            }
        }
        photos.retain(|&photo| self.seen(photo).is_some());
        photos
    }

    /// Where to look closely, in pixels of the photo: at the same bird in all shots of a series, namely
    /// the one that the best shot is judged by. Where its head is not found, or not even the bird, it is
    /// where the best shot has it. `None` if there is no bird in the best shot either.
    ///
    /// Tried on series made from 120 public-domain photos with known shifts: 2 of 343 shots are more than
    /// 200 pixels off. With the head that each shot itself is judged by, it was 37. Not tried on real ones.
    pub fn focus(&self, photo: usize) -> Option<(f32, f32)> {
        let row = &self.series[self.row_of(photo)?];
        let (best, seen) = (self.seen(row[0])?, self.seen(photo)?);
        let model = best.judged_bird()?;
        let scale = |k: usize| seen.size[k] as f32 / best.size[k] as f32;
        let here = |(x, y): (f32, f32)| (x * scale(0), y * scale(1));
        let (x, y) = here(model.body.bbox.center());
        let area = model.body.bbox.area() * scale(0) * scale(1);
        // Among gulls round a pelican, size tells more than place.
        let unlike = |bird: &&Bird| {
            let at = bird.body.bbox.center();
            let far = (at.0 - x).hypot(at.1 - y) / area.sqrt();
            far + (bird.body.bbox.area() / area).ln().abs()
        };
        let likest = |a: &&Bird, b: &&Bird| unlike(a).total_cmp(&unlike(b));
        let head = model.head.unwrap_or(model.body).bbox.center();
        Some(match seen.birds.iter().min_by(likest) {
            Some(bird) if bird.head.is_some() && model.head.is_some() => bird.head?.bbox.center(),
            Some(bird) => {
                let (from, to) = (model.body.bbox, bird.body.bbox);
                let x = (head.0 - from.x1) / from.width().max(1.0);
                let y = (head.1 - from.y1) / from.height().max(1.0);
                (to.x1 + x * to.width(), to.y1 + y * to.height())
            }
            None => here(head),
        })
    }

    /// How many series there are, without the files that cannot be read.
    pub fn series_count(&self) -> usize {
        self.series.len() - usize::from(self.failed().next().is_some())
    }

    pub fn failed(&self) -> impl Iterator<Item = usize> + '_ {
        let has_failed = |&i: &usize| matches!(self.answers[i], Some(Err(_)));
        (0..self.answers.len()).filter(has_failed)
    }

    pub fn answered(&self) -> usize {
        self.answers[..self.photos].iter().flatten().count()
    }

    pub fn kept(&self) -> usize {
        self.places.keys().filter(|&&i| self.keeps(i)).count()
    }

    pub fn fates(&self) -> Vec<Fate> {
        let fate = |(&photo, &place): (&usize, &Place)| {
            // Without a bird beaker has no opinion, but the photographer may have one.
            let own = self.decision(photo).map(|keep| if keep { 5 } else { 1 });
            Fate {
                photo,
                keep: self.keeps(photo),
                is_decided: own.is_some(),
                stars: own.or(place.stars()),
            }
        };
        self.places.iter().map(fate).collect()
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use beaker::commands::detect::Judged;
    use beaker::detector::{Class, Found};
    use beaker::geometry::BBox;
    use beaker::series::Shot;
    use beaker::sharpness::Sharpness;

    pub fn source(name: &str) -> Source {
        Source {
            path: format!("day/{name}").into(),
            relative: name.into(),
        }
    }

    fn found(x: f32, y: f32, side: f32) -> Found {
        Found {
            bbox: BBox::new(x, y, x + side, y + side),
            confidence: 0.9,
            angle_degrees: None,
        }
    }

    /// A bird of 100 pixels at a place, whose head is 20 pixels from its corner.
    fn bird(x: f32, y: f32) -> Bird {
        Bird {
            body: found(x, y, 100.0),
            head: Some(found(x + 20.0, y + 20.0, 40.0)),
            eyes: Vec::new(),
            beak: None,
        }
    }

    /// A photo taken at a second of the day, with a head as blurred as `blur`, or without a bird.
    pub fn seen(second: u32, blur: Option<f32>) -> Seen {
        let day = chrono::NaiveDate::from_ymd_opt(2026, 5, 1).unwrap();
        let sharpness = blur.map(|blur| Sharpness {
            blur,
            resolved: 200.0 - blur,
            pixels: 200,
            detail: Some(400.0 - 4.0 * blur),
        });
        Seen {
            look: Look {
                shot: Shot {
                    folder: "day".into(),
                    taken: day.and_hms_opt(6, second / 60, second % 60),
                    focal_mm: None,
                },
                birds: usize::from(blur.is_some()),
                best: sharpness.map(|sharpness| Judged {
                    part: Class::Head,
                    verdict: sharpness.verdict(),
                    sharpness,
                }),
                head: blur.map(|_| BBox::new(100.0, 80.0, 140.0, 120.0)),
                pictures: None,
            },
            birds: Vec::from_iter(blur.map(|_| bird(80.0, 60.0))),
            size: [600, 400],
            stars: None,
        }
    }

    /// Two series, a photo without a bird, and one that cannot be read. Best first they are 2 0 1,
    /// 4 3 and 5; 6 is broken.
    pub const DAY: [Option<(u32, Option<f32>)>; 7] = [
        Some((0, Some(40.0))),
        Some((1, Some(60.0))),
        Some((2, Some(20.0))),
        Some((60, Some(50.0))),
        Some((61, Some(30.0))),
        Some((120, None)),
        None,
    ];

    pub fn answers() -> impl Iterator<Item = Result<Seen, String>> {
        let answer = |photo: Option<(u32, _)>| photo.map(|(second, blur)| seen(second, blur));
        let broken = || "it is cut short".to_string();
        DAY.into_iter()
            .map(move |photo| answer(photo).ok_or_else(broken))
    }

    pub fn sources() -> Vec<Source> {
        (0..DAY.len())
            .map(|i| source(&format!("{i}.jpg")))
            .collect()
    }

    fn problem() -> Vec<(String, anyhow::Error)> {
        vec![("no.txt".into(), anyhow::anyhow!("not a photo"))]
    }

    fn day() -> Choice {
        let mut choice = Choice::new(sources(), problem());
        for (i, answer) in answers().enumerate() {
            choice.answer(i, answer);
        }
        choice
    }

    /// Where one gets by going on with `step`.
    fn walk(choice: &mut Choice, step: impl Fn(&Choice) -> Option<usize>) -> Vec<usize> {
        let mut seen = Vec::from_iter(choice.current());
        while let Some(photo) = step(choice) {
            choice.go_to(photo);
            seen.push(photo);
        }
        seen
    }

    #[test]
    fn shots_follow_each_other_best_first_and_series_by_series() {
        let mut choice = day();
        choice.go_to(2);
        let forth = walk(&mut choice, |choice| choice.shot_beside(true));
        assert_eq!(forth, [2, 0, 1, 4, 3, 5, 6, 7]);
        let back = walk(&mut choice, |choice| choice.shot_beside(false));
        assert!(back.iter().eq(forth.iter().rev()));
        choice.go_to(1);
        let forth = walk(&mut choice, |choice| choice.series_beside(true));
        assert_eq!(forth, [1, 4, 5, 6]);
        let back = walk(&mut choice, |choice| choice.series_beside(false));
        assert_eq!(back, [6, 5, 4, 2]);
        assert_eq!(choice.strip(), [2, 0, 1]);
        assert_eq!((choice.series_count(), choice.failed().count()), (3, 2));
    }

    #[test]
    fn the_photographer_wins() {
        let mut choice = day();
        let keeps = |choice: &Choice| Vec::from_iter((0..8).filter(|&i| choice.keeps(i)));
        assert_eq!(keeps(&choice), [2, 4]);
        for (photo, keep) in [(2, false), (1, true), (5, true), (6, true)] {
            choice.go_to(photo);
            choice.decide(Some(keep));
        }
        // What cannot be read cannot be kept.
        assert_eq!(keeps(&choice), [1, 4, 5]);
        assert!(choice.is_unsaved && choice.decision(4).is_none());
        // More photos change the proposal, not the decision.
        choice.answer(6, Ok(seen(3, Some(5.0))));
        assert_eq!(keeps(&choice), [1, 4, 5, 6]);
        choice.go_to(2);
        choice.decide(None);
        assert_eq!(keeps(&choice), [1, 4, 5, 6]);
    }

    #[test]
    fn a_series_without_a_sharp_shot_keeps_none_unless_the_photographer_does() {
        let mut choice = Choice::new(vec![source("0.jpg"), source("1.jpg")], vec![]);
        // Details of 120 and 100
        for (i, blur) in [70.0, 75.0].into_iter().enumerate() {
            choice.answer(i, Ok(seen(i as u32, Some(blur))));
        }
        let place = choice.place(0).unwrap();
        assert!(place.rank == 1 && place.lacks_detail);
        let fates = |choice: &Choice| Vec::from_iter(choice.fates().iter().map(|f| f.stars));
        assert_eq!((choice.kept(), fates(&choice)), (0, vec![Some(1); 2]));
        choice.go_to(0);
        choice.decide(Some(true));
        assert_eq!((choice.kept(), fates(&choice)), (1, vec![Some(5), Some(1)]));
    }

    #[test]
    fn decisions_of_an_earlier_time_are_in_the_stars() {
        // Beaker proposes 2 and 4; earlier, 2 gave way to 0, 4 was kept, and 5, without a bird, was
        // rejected.
        let earlier = [Some(5), None, Some(1), None, Some(5), Some(1), None];
        let mut choice = Choice::new(sources(), problem());
        for ((i, answer), stars) in answers().enumerate().zip(earlier) {
            choice.answer(i, answer.map(|seen| Seen { stars, ..seen }));
        }
        let decisions = |choice: &Choice| Vec::from_iter((0..7).map(|i| choice.decision(i)));
        let [keep, reject] = [Some(true), Some(false)];
        assert_eq!(
            decisions(&choice),
            [keep, None, reject, None, keep, reject, None]
        );
        assert_eq!((choice.kept(), choice.earlier_decisions()), (2, 4));
        for fate in choice.fates() {
            assert_eq!(fate.is_decided, earlier[fate.photo].is_some());
            assert!(!fate.is_decided || fate.stars == earlier[fate.photo]);
        }
        assert!(!choice.is_unsaved);
        choice.go_to(2);
        choice.decide(None);
        assert!(choice.keeps(2) && choice.is_unsaved);
        assert_eq!(choice.earlier_decisions(), 3);
    }

    #[test]
    fn a_close_look_stays_with_the_bird_of_the_best_shot() {
        let mut choice = day();
        let mut change = |photo: usize, birds: Vec<Bird>, size| {
            let old = choice.answers[photo].take().unwrap().ok().unwrap();
            choice.answers[photo] = Some(Ok(Seen { birds, size, ..old }));
            choice.focus(photo)
        };
        let same = [600, 400];
        // 2 is the best shot, with its head at 120, 100. In 0 another bird is the sharper one.
        assert_eq!(
            change(2, vec![bird(80.0, 60.0)], same),
            Some((120.0, 100.0))
        );
        let two = vec![bird(300.0, 60.0), bird(90.0, 70.0)];
        assert_eq!(change(0, two, same), Some((130.0, 110.0)));
        let headless = Bird {
            head: None,
            ..bird(60.0, 60.0)
        };
        assert_eq!(change(1, vec![headless], same), Some((100.0, 100.0)));
        // No bird, in a photo of half the size.
        assert_eq!(change(1, vec![], [300, 200]), Some((60.0, 50.0)));
        assert_eq!(choice.focus(5), None);
    }

    #[test]
    fn stars_are_those_of_cull_but_for_the_decisions() {
        let stars = |choice: &Choice| Vec::from_iter(choice.fates().iter().map(|fate| fate.stars));
        let mut choice = day();
        let cull = [Some(1), Some(1), Some(5), Some(1), Some(5), None];
        assert_eq!(stars(&choice), cull);
        // 1 is blurred, and 5 has no bird.
        for (photo, keep) in [(1, true), (2, false), (5, true)] {
            choice.go_to(photo);
            choice.decide(Some(keep));
        }
        let own = [Some(1), Some(5), Some(1), Some(1), Some(5), Some(5)];
        assert_eq!(stars(&choice), own);
        choice.decide(Some(false));
        assert_eq!(stars(&choice)[5], Some(1));
        choice.decide(None);
        assert_eq!(stars(&choice)[5], None);
    }

    #[test]
    fn only_the_kept_are_shown_if_asked() {
        let mut choice = day();
        choice.go_to(1);
        choice.show_only_kept(true);
        // The kept one of the same series.
        assert_eq!((choice.current(), choice.strip()), (Some(2), vec![2, 4]));
        // A photo that is rejected gives way to another one.
        choice.decide(Some(false));
        assert_eq!(choice.current(), Some(4));
        assert_eq!(choice.shot_beside(false), None);
        choice.decide(Some(false));
        assert_eq!((choice.current(), choice.at_hand()), (None, vec![]));
        choice.show_only_kept(false);
        assert_eq!(choice.current(), Some(4));
    }

    #[test]
    fn neighbours_are_at_hand_before_photos_further_away() {
        let mut choice = day();
        choice.go_to(0);
        assert_eq!(choice.at_hand(), [0, 1, 2, 4]);
        choice.go_to(3);
        assert_eq!(choice.at_hand(), [3, 4, 5, 2]);
        choice.go_to(6);
        assert_eq!(choice.at_hand(), [5]);
    }

    #[test]
    fn photos_come_in_one_by_one() {
        let mut choice = Choice::new(sources(), problem());
        choice.answer(6, Err("it is cut short".into()));
        assert_eq!(choice.current(), None);
        choice.answer(0, Ok(seen(0, Some(40.0))));
        assert_eq!((choice.current(), choice.keeps(0)), (Some(0), true));
        choice.answer(1, Ok(seen(1, Some(30.0))));
        assert_eq!((choice.current(), choice.keeps(0)), (Some(1), false));
        choice.go_to(0);
        choice.answer(2, Ok(seen(2, Some(20.0))));
        // Now the photographer looks at this one, and it stays.
        assert_eq!((choice.current(), choice.keeps(2)), (Some(0), true));
        assert_eq!((choice.strip(), choice.answered()), (vec![2, 1, 0], 4));
    }

    #[test]
    fn without_photos_there_is_nothing_to_show() {
        let mut choice = Choice::new(vec![source("0.jpg")], problem());
        assert_eq!(choice.current(), None);
        choice.answer(0, Err("it is cut short".into()));
        assert_eq!((choice.current(), choice.series_count()), (Some(0), 0));
        let choice = Choice::new(vec![], problem());
        assert_eq!((choice.current(), choice.failed().count()), (None, 1));
    }
}
