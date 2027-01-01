//! Why a bird moves as it does, for people who want to see how beaker does it. A [`Reason`] is written down where the decision
//! is made, and not worked out again for the screen, so what people read is what really happened.

use serde::{Deserialize, Serialize};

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
        }
    }

    pub fn sure(self, sure: f32) -> Self {
        let sure = Some(sure);
        Self { sure, ..self }
    }
}
