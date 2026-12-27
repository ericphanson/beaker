//! What the photographer looks at and decides. No window, files or threads.

use std::collections::BTreeMap;

use beaker::detector::Bird;
use beaker::geometry::BBox;
use beaker::photo::Source;
use beaker::series::{rank, sharpest, Place, Shot, GAP, KEEP, MIN_DETAIL};

/// No photo further than this from the one shown is read ahead.
const FAR: usize = 8;

/// What beaker knows about one photo that it has read.
#[derive(Clone)]
pub struct Seen {
    pub shot: Shot,
    /// `None` until it is judged.
    pub birds: Option<Vec<Bird>>,
    /// Width and height in pixels.
    pub size: [u32; 2],
    /// Those that the photographer decided on at an earlier time.
    pub stars: Option<u8>,
}

impl Seen {
    pub fn birds(&self) -> &[Bird] {
        self.birds.as_deref().unwrap_or_default()
    }

    /// The head that the photo is judged by, or the bird if its head was not found.
    pub fn judged(&self) -> Option<BBox> {
        sharpest(self.birds()).map(|bird| bird.head.unwrap_or(bird.body).bbox)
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

/// Photos are known by their index in `photos`.
#[derive(Default)]
pub struct Choice {
    pub photos: Vec<Source>,
    /// `None` until beaker has read the photo.
    seen: Vec<Option<Seen>>,
    /// Why photos could not be read or judged.
    pub problems: BTreeMap<usize, String>,
    /// As `beaker cull` forms and sorts them, but also with photos that are not judged yet.
    series: Vec<Vec<usize>>,
    places: BTreeMap<usize, Place>,
    /// What the photographer decided: whether to keep a photo, or `None` to leave it to beaker.
    decisions: BTreeMap<usize, Option<bool>>,
    /// What was saved last, and nothing if that went wrong.
    saved: Option<Vec<Fate>>,
    /// `None` until there is a photo to show.
    current: Option<usize>,
    /// Whether the photographer has chosen a photo. Until then the best of the first series is shown.
    has_begun: bool,
    only_kept: bool,
}

impl Choice {
    pub fn new(photos: Vec<Source>) -> Self {
        Self {
            seen: photos.iter().map(|_| None).collect(),
            photos,
            ..Self::default()
        }
    }

    /// Notes what beaker knows about a photo, or why it knows no more. To be followed by `sort`.
    pub fn note(&mut self, photo: usize, answer: Result<Seen, String>) {
        self.problems.remove(&photo);
        match answer {
            Ok(seen) => self.seen[photo] = Some(seen),
            Err(problem) => drop(self.problems.insert(photo, problem)),
        }
    }

    /// Forms the series anew, which takes milliseconds if there are thousands of photos.
    pub fn sort(&mut self) {
        let (seen, shots): (Vec<usize>, Vec<&Shot>) = self
            .seen
            .iter()
            .enumerate()
            .filter_map(|(i, seen)| Some((i, &seen.as_ref()?.shot)))
            .unzip();
        let ranked = rank(&shots, GAP, KEEP, MIN_DETAIL);
        let places = ranked.iter().flatten().map(|&(k, place)| (seen[k], place));
        self.places = places.collect();
        let series = |series: &Vec<(usize, Place)>| series.iter().map(|&(k, _)| seen[k]).collect();
        self.series = ranked.iter().map(series).collect();
        if !self.has_begun {
            self.current = self.series.first().map(|series| series[0]);
        }
        self.settle();
    }

    /// The photo to show, if there is one.
    pub fn current(&self) -> Option<usize> {
        let shows = |&photo: &usize| self.places.contains_key(&photo) && self.shows(photo);
        self.current.filter(shows)
    }

    pub fn go_to(&mut self, photo: usize) {
        self.current = Some(photo);
        self.has_begun = true;
    }

    pub fn seen(&self, photo: usize) -> Option<&Seen> {
        self.seen[photo].as_ref()
    }

    pub fn is_judged(&self, photo: usize) -> bool {
        self.seen(photo).is_some_and(|seen| seen.birds.is_some())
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
        let Some(photo) = self.current() else {
            return;
        };
        if self.decision(photo) == keep {
            return;
        }
        self.decisions.insert(photo, keep);
        self.has_begun = true;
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
        let model = sharpest(best.birds())?;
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
        Some(match seen.birds().iter().min_by(likest) {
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

    pub fn series_count(&self) -> usize {
        self.series.len()
    }

    /// The photos that beaker has not judged yet, nor failed at.
    pub fn unjudged(&self) -> Vec<usize> {
        let is_open = |i: &usize| !self.is_judged(*i) && !self.problems.contains_key(i);
        (0..self.photos.len()).filter(is_open).collect()
    }

    pub fn kept(&self) -> usize {
        self.places.keys().filter(|&&i| self.keeps(i)).count()
    }

    /// What becomes of the photos that beaker has judged or the photographer decided on.
    pub fn fates(&self) -> Vec<Fate> {
        let fate = |(&photo, &place): (&usize, &Place)| {
            // Without a bird beaker has no opinion, but the photographer may have one.
            let own = self.decision(photo).map(|keep| if keep { 5 } else { 1 });
            let birds = self.seen(photo)?.birds.as_ref();
            (own.is_some() || birds.is_some()).then(|| Fate {
                photo,
                keep: self.keeps(photo),
                is_decided: own.is_some(),
                stars: own.or_else(|| place.stars(birds?)),
            })
        };
        self.places.iter().filter_map(fate).collect()
    }

    /// Notes that the photos were saved as they are now, or that something went wrong.
    pub fn note_saved(&mut self, is_whole: bool) {
        self.saved = Some(if is_whole { self.fates() } else { Vec::new() });
    }

    /// Whether more or something else is chosen than was saved.
    pub fn is_unsaved(&self) -> bool {
        self.fates() != self.saved.as_deref().unwrap_or_default()
    }

    /// Whether the photographer decided something here, or saved what beaker proposes.
    pub fn has_decided(&self) -> bool {
        self.saved.is_some() || !self.decisions.is_empty()
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use beaker::detector::{Class, Found, Judged};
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
            ..Bird::default()
        }
    }

    /// A photo taken at a second of the day, with a head as blurred as `blur`, or without a bird.
    pub fn seen(second: u32, blur: Option<f32>) -> Seen {
        let day = chrono::NaiveDate::from_ymd_opt(2026, 5, 1).unwrap();
        let birds = blur.map(|blur| {
            let sharpness = Sharpness {
                blur,
                resolved: 200.0 - blur,
                pixels: 200,
                detail: Some(400.0 - 4.0 * blur),
            };
            Bird {
                sharpness: Some(Judged {
                    part: Class::Head,
                    verdict: sharpness.verdict(),
                    sharpness,
                }),
                ..bird(80.0, 60.0)
            }
        });
        let birds = Vec::from_iter(birds);
        Seen {
            shot: Shot::new(
                "day/a.jpg".as_ref(),
                day.and_hms_opt(6, second / 60, second % 60),
                None,
                &birds,
            ),
            birds: Some(birds),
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

    fn day() -> Choice {
        let mut choice = Choice::new(sources());
        for (i, answer) in answers().enumerate() {
            choice.note(i, answer);
        }
        choice.sort();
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
        assert_eq!(forth, [2, 0, 1, 4, 3, 5]);
        let back = walk(&mut choice, |choice| choice.shot_beside(false));
        assert!(back.iter().eq(forth.iter().rev()));
        choice.go_to(1);
        let forth = walk(&mut choice, |choice| choice.series_beside(true));
        assert_eq!(forth, [1, 4, 5]);
        let back = walk(&mut choice, |choice| choice.series_beside(false));
        assert_eq!(back, [5, 4, 2]);
        assert_eq!(choice.strip(), [2, 0, 1]);
        assert_eq!(choice.series_count(), 3);
        assert_eq!(choice.problems[&6], "it is cut short");
    }

    #[test]
    fn the_photographer_wins() {
        let mut choice = day();
        let keeps = |choice: &Choice| Vec::from_iter((0..7).filter(|&i| choice.keeps(i)));
        assert_eq!(keeps(&choice), [2, 4]);
        for (photo, keep) in [(2, false), (1, true), (5, true)] {
            choice.go_to(photo);
            choice.decide(Some(keep));
        }
        assert_eq!(keeps(&choice), [1, 4, 5]);
        assert!(choice.decision(4).is_none());
        // More photos change the proposal, not the decision.
        answer(&mut choice, 6, Ok(seen(3, Some(5.0))));
        assert_eq!(keeps(&choice), [1, 4, 5, 6]);
        choice.go_to(2);
        choice.decide(None);
        assert_eq!(keeps(&choice), [1, 4, 5, 6]);
    }

    #[test]
    fn a_series_without_a_sharp_shot_keeps_none_unless_the_photographer_does() {
        let mut choice = Choice::new(vec![source("0.jpg"), source("1.jpg")]);
        // Details of 120 and 100
        for (i, blur) in [70.0, 75.0].into_iter().enumerate() {
            answer(&mut choice, i, Ok(seen(i as u32, Some(blur))));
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
        let mut choice = Choice::new(sources());
        for ((i, answer), stars) in answers().enumerate().zip(earlier) {
            choice.note(i, answer.map(|seen| Seen { stars, ..seen }));
        }
        choice.sort();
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
        assert!(!choice.has_decided());
        choice.go_to(2);
        choice.decide(None);
        assert!(choice.keeps(2) && choice.has_decided());
        assert_eq!(choice.earlier_decisions(), 3);
    }

    #[test]
    fn a_close_look_stays_with_the_bird_of_the_best_shot() {
        let mut choice = day();
        // The best shot.
        assert_eq!(choice.focus(2), Some((120.0, 100.0)));
        let mut change = |photo: usize, birds: Vec<Bird>, size| {
            let old = choice.seen[photo].take().unwrap();
            let birds = Some(birds);
            choice.seen[photo] = Some(Seen { birds, size, ..old });
            choice.focus(photo)
        };
        let same = [600, 400];
        let sharper = Bird {
            sharpness: seen(0, Some(1.0)).birds()[0].sharpness,
            ..bird(300.0, 60.0)
        };
        let two = vec![sharper, bird(90.0, 70.0)];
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
    }

    fn answer(choice: &mut Choice, photo: usize, answer: Result<Seen, String>) {
        choice.note(photo, answer);
        choice.sort();
    }

    /// The same photo before it is judged.
    fn unjudged(seen: Seen) -> Seen {
        let mut shot = seen.shot.clone();
        shot.sharpness = None;
        Seen {
            shot,
            birds: None,
            ..seen
        }
    }

    #[test]
    fn photos_come_in_one_by_one() {
        let mut choice = Choice::new(sources());
        answer(&mut choice, 6, Err("it is cut short".into()));
        assert_eq!(choice.current(), None);
        answer(&mut choice, 0, Ok(seen(0, Some(40.0))));
        assert_eq!((choice.current(), choice.keeps(0)), (Some(0), true));
        answer(&mut choice, 1, Ok(seen(1, Some(30.0))));
        assert_eq!((choice.current(), choice.keeps(0)), (Some(1), false));
        choice.go_to(0);
        answer(&mut choice, 2, Ok(seen(2, Some(20.0))));
        // Now the photographer looks at this one, and it stays.
        assert_eq!((choice.current(), choice.keeps(2)), (Some(0), true));
        assert_eq!(
            (choice.strip(), choice.unjudged()),
            (vec![2, 1, 0], vec![3, 4, 5])
        );
    }

    #[test]
    fn photos_are_shown_before_they_are_judged() {
        let mut choice = Choice::new(sources());
        for (i, blur) in [40.0, 60.0, 20.0].into_iter().enumerate() {
            answer(&mut choice, i, Ok(unjudged(seen(i as u32, Some(blur)))));
        }
        assert_eq!((choice.current(), choice.strip()), (Some(0), vec![0, 1, 2]));
        assert_eq!((choice.unjudged().len(), choice.kept()), (7, 0));
        assert_eq!(choice.fates(), []);
        answer(&mut choice, 1, Ok(seen(1, Some(60.0))));
        assert_eq!((choice.current(), choice.strip()), (Some(1), vec![1, 0, 2]));
        // Beaker says nothing about the others, but the photographer may.
        choice.go_to(0);
        choice.decide(Some(false));
        let fates = Vec::from_iter(choice.fates().iter().map(|fate| (fate.photo, fate.stars)));
        assert_eq!(fates, [(0, Some(1)), (1, Some(5))]);
    }

    #[test]
    fn a_photo_that_cannot_be_judged_stays_with_its_decision() {
        let mut choice = Choice::new(sources());
        for i in [0, 3] {
            answer(&mut choice, i, Ok(unjudged(seen(i as u32 * 60, None))));
        }
        choice.go_to(3);
        choice.decide(Some(true));
        for i in [0, 3] {
            answer(&mut choice, i, Err("the model failed".into()));
        }
        assert_eq!((choice.current(), choice.series_count()), (Some(3), 2));
        assert_eq!((choice.problems.len(), choice.unjudged().len()), (2, 5));
        let fates = Vec::from_iter(choice.fates().iter().map(|fate| (fate.photo, fate.stars)));
        assert_eq!(fates, [(3, Some(5))]);
    }

    #[test]
    fn what_was_saved_is_unsaved_again_once_beaker_chooses_another_shot() {
        let mut choice = Choice::new(sources());
        assert!(!choice.is_unsaved());
        answer(&mut choice, 0, Ok(seen(0, Some(40.0))));
        assert!(choice.is_unsaved() && !choice.has_decided());
        choice.note_saved(true);
        assert!(!choice.is_unsaved() && choice.has_decided());
        answer(&mut choice, 2, Ok(seen(2, Some(20.0))));
        assert!(choice.is_unsaved());
        choice.note_saved(false);
        assert!(choice.is_unsaved());
    }
}
