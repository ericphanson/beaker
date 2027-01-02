//! What the open page still needs, and one line for all of it, which never goes back.

use std::fmt;
use std::time::Duration;

use beaker::watch::grouped;

/// How long steps took with the example photos on 1 January 2027, in seconds: between an iPhone with a graphics chip and a
/// computer without one, where cutouts take six times as long compared with the rest. Only their relation matters.
pub const PER_MEGABYTE: f32 = 0.15;
pub const TO_OPEN: f32 = 0.5;
const PER_PHOTO: f32 = 0.35;
const PER_NAME: f32 = 0.2;
const PER_CUTOUT: f32 = 0.3;
const PER_BONES: f32 = 0.1;
const PER_SCENE: f32 = 0.8;
const PER_PICTURE: f32 = 0.2;

/// The line only appears if something takes longer than this, in seconds.
const SHORT: f64 = 0.3;
/// The first steps are counted. The progress of the others is unknown, so the line slows down during them: after this many seconds,
/// about a third of its remaining part is left.
const COUNTED: usize = 4;
const SLOW: f64 = 2.5;
/// How long the full line stays, and how long a text stays at least before the next step has its own, in seconds.
const FULL: f64 = 0.4;
const TEXT: f64 = 1.0;

/// How much is there of something, and how much there will be.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Part {
    pub done: usize,
    pub all: usize,
}

impl Part {
    /// So many of these are done.
    pub fn of<T>(all: impl IntoIterator<Item = T>, is_done: impl Fn(&T) -> bool) -> Self {
        all.into_iter().fold(Self::default(), |part, one| Self {
            done: part.done + usize::from(is_done(&one)),
            all: part.all + 1,
        })
    }

    pub fn left(self) -> usize {
        self.all.saturating_sub(self.done)
    }
}

/// `412 of 1,204`
impl fmt::Display for Part {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let [done, all] = [self.done, self.all].map(|count| grouped(count as u64));
        write!(f, "{done} of {all}")
    }
}

/// Everything that the open page still needs, also what beaker can only ask for later. The line, the buttons that wait and the
/// texts know nothing else. While nobody does anything, less and less is missing. What has failed is not missing, until somebody
/// wants another attempt.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Missing {
    /// Whether the analysis has not ended. Then other photos and birds can come.
    pub is_analyzing: bool,
    pub photos: Part,
    /// Photos in which the birds have their names.
    pub names: Part,
    /// Birds with their last cutout or outline.
    pub birds: Part,
    /// Birds whose joints beaker has looked for, if the page needs them.
    pub bones: Part,
    /// The plan of a scene or of birds that move, with all birds and their bones, and the picture of the place. A file needs
    /// nothing else, because the studio makes its frames.
    pub scene: bool,
    /// The large picture with all birds as it is going to stay, or the file that an open sheet offers.
    pub pictures: bool,
    /// The plan is not on the screen yet.
    pub frames: bool,
}

impl Missing {
    /// The steps in the order in which beaker takes them: what it does, how much is there, and how long the rest usually takes, without
    /// the models.
    fn steps(&self) -> [(&'static str, Part, f32); 7] {
        let one = |is_missing| Part {
            done: 0,
            all: usize::from(is_missing),
        };
        [
            ("Birds in", self.photos, PER_PHOTO),
            ("Names in", self.names, PER_NAME),
            ("Cutouts", self.birds, PER_CUTOUT),
            ("Bones", self.bones, PER_BONES),
            ("Setting the scene", one(self.scene), PER_SCENE),
            // Photos are also read and scored.
            ("Almost done", one(self.is_analyzing), TO_OPEN),
            (
                "Almost done",
                one(self.pictures || self.frames),
                PER_PICTURE,
            ),
        ]
    }

    /// The steps that are left, by their numbers, and in words: `Birds in 412 of 1,204`
    fn left(&self) -> impl Iterator<Item = (usize, String)> {
        let steps = self.steps().into_iter().enumerate();
        let left = steps.filter(|(_, (_, part, _))| part.left() > 0);
        left.map(|(number, (what, part, _))| {
            let text = match number < COUNTED {
                true => format!("{what} {part}"),
                false => what.into(),
            };
            (number, text)
        })
    }

    /// The same in words.
    pub fn steps_left(&self) -> impl Iterator<Item = String> {
        self.left().map(|(_, text)| text)
    }

    /// The step that beaker takes now.
    fn step(&self) -> Option<(usize, String)> {
        self.left().next()
    }

    pub fn is_empty(&self) -> bool {
        self.step().is_none()
    }
}

/// The line and the text for what is missing.
#[derive(Debug, Default)]
pub struct Wait {
    pub missing: Missing,
    time: f64,
    /// Since when it is there, how much of it is full, and how many seconds the remaining part stands for.
    line: Option<(f64, f32, f32)>,
    /// Everything has come, and until then the line is full.
    full: f64,
    /// The step that the text is about, and since when.
    text: Option<(usize, String, f64)>,
}

impl Wait {
    /// Notes what is missing now. If that takes longer than what was left before, the remaining part of the line stands for more.
    /// `loading` is how long it takes until the models are there, and what to say about that. Returns when to call this again, if
    /// nothing else happens.
    pub fn go_on(
        &mut self,
        missing: Missing,
        loading: (f32, Option<String>),
        time: f64,
    ) -> Option<Duration> {
        let had_all = std::mem::replace(&mut self.missing, missing).is_empty();
        let had_line = self.line.is_some() && self.share().is_some();
        let passed = time - std::mem::replace(&mut self.time, time);
        let Some(step) = missing.step() else {
            (self.line, self.text) = (None, None);
            if had_line {
                self.full = time + FULL;
            }
            // What waited for this can be shown now.
            let next = if had_all { self.full } else { time };
            return (!had_all || next > time).then(|| Duration::from_secs_f64(next - time));
        };
        let is_slow = step.0 >= COUNTED && loading.1.is_none();
        let rest = missing.steps();
        let rest = rest.iter().map(|(_, part, each)| part.left() as f32 * each);
        let rest = rest.sum::<f32>() + loading.0;
        self.line = Some(match self.line {
            None => (time, 0.0, rest),
            Some((since, share, before)) => {
                let passed = if is_slow { passed / SLOW } else { 0.0 };
                let left = (rest / before).min(1.0) * (-passed as f32).exp();
                (since, 1.0 - (1.0 - share) * left, rest)
            }
        });

        let (step, text) = loading.1.map_or(step, |text| (usize::MAX, text));
        let old = self.text.as_ref().map(|(old, _, since)| (*old, *since));
        let begun = old.filter(|(old, since)| *old == step || time - since < TEXT);
        let (shown, begun) = begun.unwrap_or((step, time));
        if shown == step {
            self.text = Some((step, text, begun));
        }
        // The line can appear or go on, and a text can take the place of another one.
        Some(Duration::from_millis(if is_slow { 100 } else { 300 }))
    }

    /// From 0 to 1, as long as there is a line.
    pub fn share(&self) -> Option<f32> {
        match self.line {
            Some((since, share, _)) => (self.time - since >= SHORT).then_some(share),
            None => (self.time < self.full).then_some(1.0),
        }
    }

    /// What beaker does, as long as the line grows.
    pub fn text(&self) -> Option<&str> {
        self.line.and(self.share()).map(|_| self.step())
    }

    /// The same, also if it may be over in a moment.
    pub fn step(&self) -> &str {
        let text = self.text.as_ref();
        text.map_or("Almost done", |(_, text, _)| text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Goes through what is missing in each tenth of a second. Returns what the line and the text were.
    fn watch(all: &[(Missing, f32)]) -> Vec<(Option<f32>, String)> {
        let mut wait = Wait::default();
        let look = |(k, (missing, loading)): (usize, &(Missing, f32))| {
            let text = (*loading > 0.0).then(|| "Models".into());
            wait.go_on(*missing, (*loading, text), k as f64 / 10.0);
            (wait.share(), wait.text().unwrap_or_default().to_string())
        };
        all.iter().enumerate().map(look).collect()
    }

    fn part(done: usize, all: usize) -> Part {
        Part { done, all }
    }

    #[test]
    fn the_line_never_goes_back_and_is_full_once() {
        let of_scene = Missing {
            scene: true,
            pictures: true,
            frames: true,
            ..Missing::default()
        };
        let find = (0..20).map(|k| Missing {
            is_analyzing: true,
            photos: part(k, 20),
            ..of_scene
        });
        let cut = (0..10).map(|k| Missing {
            birds: part(k, 10),
            bones: part(0, 10),
            ..of_scene
        });
        // Nobody knew that a model has to be loaded.
        let load = [(cut.clone().next().unwrap(), 8.0); 2];
        let frames = Missing {
            frames: true,
            ..Missing::default()
        };
        let end = [frames].into_iter().chain([Missing::default(); 15]);
        let [find, rest] = [
            Vec::from_iter(find),
            cut.chain([of_scene]).chain(end).collect(),
        ];
        let now = |all: Vec<Missing>| all.into_iter().map(|missing| (missing, 0.0));
        let seen = watch(&Vec::from_iter(now(find).chain(load).chain(now(rest))));
        let shares = Vec::from_iter(seen.iter().map(|(share, _)| *share));
        let begin = shares.iter().position(Option::is_some).unwrap();
        let end = shares.iter().position(|share| *share == Some(1.0)).unwrap();
        assert!(begin < 5 && shares[begin] < Some(0.2));
        assert!(shares[..end].is_sorted() && shares[end - 1] > Some(0.8));
        let mut after = shares[end..]
            .iter()
            .skip_while(|share| **share == Some(1.0));
        assert!(after.clone().count() > 0 && after.all(Option::is_none));
    }

    #[test]
    fn what_is_there_in_a_moment_has_no_line() {
        let scene = Missing {
            scene: true,
            ..Missing::default()
        };
        let picture = Missing {
            pictures: true,
            ..Missing::default()
        };
        for mut all in [vec![scene], vec![picture; 3]] {
            all.extend([Missing::default(); 9]);
            let seen = watch(&Vec::from_iter(
                all.into_iter().map(|missing| (missing, 0.0)),
            ));
            assert!(seen
                .iter()
                .all(|(share, text)| share.is_none() && text.is_empty()));
        }
    }

    #[test]
    fn the_line_goes_on_while_nobody_knows_how_long_it_takes() {
        let scene = Missing {
            scene: true,
            ..Missing::default()
        };
        let shares = watch(&[(scene, 0.0); 99]).into_iter();
        let shares = Vec::from_iter(shares.filter_map(|(share, _)| share));
        assert!(shares.is_sorted_by(|a, b| a < b) && shares.last() < Some(&1.0));
    }

    #[test]
    fn a_short_step_does_not_flash() {
        let birds = Missing {
            birds: part(1, 9),
            ..Missing::default()
        };
        let find = Missing {
            photos: part(1, 9),
            ..birds
        };
        let (find, load, cut) = ([(find, 0.0); 15], [(birds, 5.0)], [(birds, 0.0); 15]);
        let seen = watch(&[&find[..], &load, &cut].concat());
        let mut texts = Vec::from_iter(seen.iter().map(|(_, text)| text.as_str()));
        assert_eq!(texts.iter().filter(|text| **text == "Models").count(), 10);
        texts.dedup();
        assert_eq!(texts, ["", "Birds in 1 of 9", "Models", "Cutouts 1 of 9"]);
    }
}
