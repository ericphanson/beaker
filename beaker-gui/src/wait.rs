//! How far beaker is with everything that a page waits for, in one line that never goes back.

use std::time::Duration;

/// How long steps took with the example photos on 1 January 2027, in seconds: between an iPhone with a graphics chip and a
/// computer without one, where cutouts take six times as long compared with the rest. Only their relation matters.
pub const PER_MEGABYTE: f32 = 0.15;
pub const TO_OPEN: f32 = 0.5;
pub const PER_PHOTO: f32 = 0.35;
pub const PER_NAME: f32 = 0.2;
pub const PER_CUTOUT: f32 = 0.3;
pub const PER_BONES: f32 = 0.1;
pub const PER_SCENE: f32 = 0.8;

/// Between two steps, nothing is left to do for a moment. It is over after so many seconds and frames without work.
const PAUSE: (f64, u32) = (0.25, 4);
/// How long the full line stays, and how long a text stays at least before the next step has its own, in seconds.
const FULL: f64 = 0.4;
const TEXT: f64 = 1.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    Load,
    Find,
    Name,
    Cut,
    Bones,
    Scene,
}

/// What is still to be done.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Rest {
    /// How long that usually takes.
    pub seconds: f32,
    /// What beaker does now, in words.
    pub step: Option<(Step, String)>,
}

#[derive(Debug, Default)]
pub struct Wait {
    is_on: bool,
    /// How much of the line is full, and how many seconds the remaining part stands for.
    share: f32,
    rest: f32,
    /// Since when nothing is left to do, and for how many frames.
    idle: Option<(f64, u32)>,
    /// When it was over.
    ended: Option<f64>,
    /// The step that the text is about, and since when.
    text: Option<(Step, String, f64)>,
}

impl Wait {
    /// Notes what is left. If that is more than before, the remaining part of the line stands for more. Returns when to call
    /// this again, if nothing else happens.
    pub fn go_on(&mut self, rest: Rest, time: f64) -> Option<Duration> {
        let Rest { seconds, step } = rest;
        if seconds > 0.0 {
            if !self.is_on {
                (self.is_on, self.share, self.rest) = (true, 0.0, seconds);
            }
            if seconds < self.rest {
                self.share = 1.0 - (1.0 - self.share) * seconds / self.rest;
            }
            (self.rest, self.idle, self.ended) = (seconds, None, None);
            if let Some((step, text)) = step {
                let since = match &self.text {
                    Some((old, _, since)) if *old == step => Some(*since),
                    Some((.., since)) if time - since < TEXT => None,
                    _ => Some(time),
                };
                if let Some(since) = since {
                    self.text = Some((step, text, since));
                }
            }
            return None;
        }
        if self.is_on {
            let (since, frames) = self.idle.get_or_insert((time, 0));
            *frames += 1;
            if time - *since < PAUSE.0 || *frames < PAUSE.1 {
                return Some(Duration::ZERO);
            }
            *self = Self {
                ended: Some(time),
                ..Self::default()
            };
        }
        let left = self.ended? + FULL - time;
        if left <= 0.0 {
            self.ended = None;
            return None;
        }
        Some(Duration::from_secs_f64(left))
    }

    /// Whether something is still to come.
    pub fn is_on(&self) -> bool {
        self.is_on
    }

    /// From 0 to 1, as long as there is a line.
    pub fn share(&self) -> Option<f32> {
        match self.is_on {
            true => Some(self.share),
            false => self.ended.map(|_| 1.0),
        }
    }

    /// What beaker does.
    pub fn text(&self) -> Option<&str> {
        self.text.as_ref().map(|(_, text, _)| text.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Goes through what is left in each tenth of a second. Returns what the line and the text were.
    fn watch(rests: &[(f32, Option<Step>)]) -> Vec<(Option<f32>, String)> {
        let mut wait = Wait::default();
        let mut look = |(k, (seconds, step)): (usize, (f32, Option<Step>))| {
            let step = step.map(|step| (step, format!("{step:?}")));
            wait.go_on(Rest { seconds, step }, k as f64 / 10.0);
            (wait.share(), wait.text().unwrap_or_default().to_string())
        };
        rests.iter().copied().enumerate().map(&mut look).collect()
    }

    #[test]
    fn the_line_never_goes_back_and_is_full_once() {
        let find = (0..20).map(|k| (20.0 - k as f32, Some(Step::Find)));
        // The model for the cutouts also has to be loaded, which nobody knew.
        let load = [(8.0, Some(Step::Load)); 2];
        let cut = (0..10).map(|k| (5.0 - 0.5 * k as f32, Some(Step::Cut)));
        let gap = [(0.0, None); 2];
        let bones = [(3.0, Some(Step::Bones)), (1.0, Some(Step::Bones))];
        let end = [(0.0, None); 15];
        let all = find.chain(load).chain(cut).chain(gap).chain(bones);
        let seen = watch(&Vec::from_iter(all.chain(end)));
        let shares = Vec::from_iter(seen.iter().map(|(share, _)| *share));
        let end = shares.iter().position(|share| *share == Some(1.0)).unwrap();
        assert_eq!(shares[0], Some(0.0));
        assert!(shares[..end].is_sorted() && shares[end - 1] > Some(0.8));
        let after = shares[end..]
            .iter()
            .skip_while(|share| **share == Some(1.0));
        assert!(after.clone().count() > 0 && after.clone().all(Option::is_none));
    }

    #[test]
    fn a_short_step_does_not_flash() {
        let find = [(9.0, Some(Step::Find)); 15];
        let load = [(5.0, Some(Step::Load))];
        let cut = [(4.0, Some(Step::Cut)); 15];
        let seen = watch(&[&find[..], &load, &cut].concat());
        let mut texts = Vec::from_iter(seen.iter().map(|(_, text)| text.as_str()));
        assert_eq!(texts.iter().filter(|text| **text == "Load").count(), 10);
        texts.dedup();
        assert_eq!(texts, ["Find", "Load", "Cut"]);
    }
}
