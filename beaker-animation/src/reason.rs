//! Why a bird moves as it does, for people who want to see how beaker does it. A [`Reason`] is written down where the decision
//! is made, and not worked out again for the screen, so what people read is what really happened.
//!
//! A sentence begins with what one sees in the animation, and then says why. "Your photo" is always the photo of the bird, and
//! "the background" is the picture of the scene.

use beaker_collage::pose::Pose;
use serde::{Deserialize, Serialize};

/// People read at most so many sentences about a bird.
const MOST: usize = 3;

/// Something that beaker knows about a bird, and what follows from it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Reason {
    /// In few words, for example `Flying`, `Forest` or `About 58 cm long`.
    pub known: String,
    pub from: Source,
    /// How sure the model is, from 0 to 1. `None` if this isn't the answer of a model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sure: Option<f32>,
    /// What the bird does because of it, for example `Circles in the sky`.
    pub so: String,
    /// The sentence for people, which begins with `so`, for example `Circles in the sky, because it flies in your photo (beaker
    /// is 92% sure of that).` `None` if it would tell them nothing: it was chance, or one can't see what follows from it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

/// What people read about a bird: what one sees, and why.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sentence {
    /// The beginning, for example `Flies past`.
    pub bold: String,
    /// The rest with its punctuation, for example `, because it flies in your photo (beaker is 92% sure of that).`
    pub rest: String,
}

/// How beaker knows it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    /// The detector has seen it in the photo of the bird: what the bird does, where it lives and where its joints are.
    Photo,
    /// It is measured on the outline of the bird.
    Outline,
    /// It is typical of the species that the model has recognized.
    Species,
    /// The picture behind the birds has water, ground or sky there.
    Stage,
    /// Somebody has chosen it.
    Person,
    /// Nothing is known, so a random number decides.
    Chance,
}

impl Reason {
    pub fn new(known: impl Into<String>, from: Source, so: impl Into<String>) -> Self {
        Self {
            known: known.into(),
            from,
            sure: None,
            so: so.into(),
            text: None,
        }
    }

    pub fn sure(self, sure: f32) -> Self {
        let sure = Some(sure);
        Self { sure, ..self }
    }

    /// What the bird does in its photo. `sure` is how sure the detector is, and `so` what follows from it.
    pub(crate) fn of_pose(pose: Pose, sure: Option<f32>, so: &str) -> Self {
        let (known, why) = match pose {
            Pose::Flying => ("Flying", "it flies in your photo"),
            Pose::InWater => ("In the water", "it is in the water in your photo"),
            Pose::OnGround => ("On the ground", "it is on the ground in your photo"),
            Pose::InVegetation => (
                "In a tree or bush",
                "it is perched in a tree or bush in your photo",
            ),
            Pose::OnStructure => (
                "On a post or building",
                "it is perched on a post or building in your photo",
            ),
        };
        let reason = Self {
            sure,
            ..Self::new(known, Source::Photo, so)
        };
        reason.because(why)
    }

    /// Adds a sentence. `rest` is what follows after `so`.
    pub(crate) fn says(self, rest: &str) -> Self {
        let text = Some(format!("{}{rest}", self.so));
        Self { text, ..self }
    }

    /// Adds the sentence `so, because why`, and how sure beaker is about that.
    pub(crate) fn because(self, why: &str) -> Self {
        let sure = self.how_sure();
        self.says(&format!(", because {why}{sure}."))
    }

    fn how_sure(&self) -> String {
        let sure = |sure: f32| format!(" (beaker is {} sure of that)", percent(sure));
        self.sure.map(sure).unwrap_or_default()
    }

    /// For a bird that does the same as in its photo.
    pub(crate) fn same_in_photo(self) -> Self {
        let sure = self.how_sure();
        self.says(&format!(", as it does in your photo{sure}."))
    }

    /// Continues the sentence.
    pub(crate) fn and(mut self, more: &str) -> Self {
        if let Some(text) = &mut self.text {
            let end = text.trim_end_matches('.').len();
            text.truncate(end);
            *text += &format!(", and {more}.");
        }
        self
    }

    /// The same cause with another effect.
    pub(crate) fn so(mut self, so: impl Into<String>) -> Self {
        let so = so.into();
        if let Some(text) = &mut self.text {
            text.replace_range(..self.so.len(), &so);
        }
        Self { so, ..self }
    }

    pub fn sentence(&self) -> Option<Sentence> {
        let (bold, rest) = self.text.as_ref()?.split_at(self.so.len());
        Some(Sentence {
            bold: bold.into(),
            rest: rest.into(),
        })
    }
}

/// What people should read: the sentences of the most important reasons, which are the first ones.
pub fn sentences(reasons: &[Reason]) -> Vec<Sentence> {
    let all = reasons.iter().filter_map(Reason::sentence);
    all.take(MOST).collect()
}

/// Nothing is certain.
pub(crate) fn percent(sure: f32) -> String {
    format!("{:.0}%", (100.0 * sure).round().min(99.0))
}

/// The same text with a capital letter.
pub(crate) fn capitalized(text: &str) -> String {
    let mut letters = text.chars();
    let first = letters.next().map(|letter| letter.to_ascii_uppercase());
    String::from_iter(first.into_iter().chain(letters))
}

/// With two digits, because nobody knows more about a species.
pub(crate) fn rough(value: f32) -> f32 {
    let step = libm::powf(10.0, 1.0 - libm::log10f(value).floor());
    (value * step).round() / step
}

pub(crate) fn weight(grams: f32) -> String {
    match rough(grams) {
        grams @ ..1000.0 => format!("{grams:.0} g"),
        grams @ ..10000.0 => format!("{:.1} kg", grams / 1000.0),
        grams => format!("{:.0} kg", grams / 1000.0),
    }
}

/// Small numbers as words.
pub(crate) fn number(count: usize) -> String {
    const WORDS: [&str; 10] = [
        "no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    ];
    let word = WORDS.get(count).map(ToString::to_string);
    word.unwrap_or_else(|| count.to_string())
}
