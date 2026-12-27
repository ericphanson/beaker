//! What a bird is doing, and the habitat in the photo.
//!
//! The detector predicts both along with the birds. `evaluation/pose/RESULTS.md` describes how often they are correct.

use std::fmt;

use anyhow::{bail, Context, Result};
use serde::de::value::{Error, StrDeserializer};
use serde::de::{DeserializeOwned, IntoDeserializer};
use serde::{Deserialize, Serialize};

use crate::detector::{certain, or_certain};

/// Whether a bird is flying, or else where it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Pose {
    Flying,
    /// Swimming or standing in water.
    InWater,
    OnGround,
    /// On a branch, a reed or another plant.
    InVegetation,
    /// On something made by people, such as a wire, a post, a roof or a feeder.
    OnStructure,
}

/// Completes a phrase such as `2 birds in vegetation`.
impl fmt::Display for Pose {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Pose::Flying => "flying",
            Pose::InWater => "in water",
            Pose::OnGround => "on the ground",
            Pose::InVegetation => "in vegetation",
            Pose::OnStructure => "on a structure",
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Habitat {
    /// The sea, a lake or a river.
    OpenWater,
    /// A marsh, a reedbed or flooded trees.
    Wetland,
    /// Sand, mud or rocks at the edge of the water.
    Shore,
    Forest,
    /// Scrub, grassland, farmland or desert.
    OpenLand,
    RockOrSnow,
    /// Streets and buildings, and also gardens, parks and feeders.
    TownOrGarden,
}

impl fmt::Display for Habitat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Habitat::OpenWater => "open water",
            Habitat::Wetland => "wetland",
            Habitat::Shore => "shore",
            Habitat::Forest => "forest",
            Habitat::OpenLand => "open land",
            Habitat::RockOrSnow => "rock or snow",
            Habitat::TownOrGarden => "town or garden",
        })
    }
}

/// A `Pose` or `Habitat` that was predicted by the detector.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Label<T> {
    pub name: T,
    /// From 0 to 1. Defaults to 1, for labels that were entered by hand.
    #[serde(default = "certain", deserialize_with = "or_certain")]
    pub confidence: f32,
}

/// The classes of one output of the model, along with the minimum confidence for each of them. `None` for classes that
/// are not reported.
#[derive(Debug, PartialEq)]
pub(crate) struct Classes<T>(Vec<Option<(T, f32)>>);

impl<T: Copy + DeserializeOwned> Classes<T> {
    /// Reads the classes for `output` from the metadata of the model. Returns `None` if the model does not have this
    /// output.
    pub fn new(output: &str, metadata: impl Fn(&str) -> Option<String>) -> Result<Option<Self>> {
        let value = |suffix: &str| metadata(&format!("beaker.{output}{suffix}"));
        let Some(names) = value("") else {
            return Ok(None);
        };
        let hidden = value("_hidden").unwrap_or_default();
        let class = |name: &str| {
            if hidden.split(',').any(|hidden| hidden == name) {
                return Ok(None);
            }
            let deserializer: StrDeserializer<Error> = name.into_deserializer();
            let class = T::deserialize(deserializer)
                .with_context(|| format!("unknown {output} in the model: \"{name}\""))?;
            let threshold = value(&format!("_{name}_threshold")).or_else(|| value("_threshold"));
            let threshold = threshold.unwrap_or_default();
            match threshold.trim().parse() {
                Ok(least) if (0.0..=1.0).contains(&least) => Ok(Some((class, least))),
                _ => bail!(
                    "invalid threshold for the {output} \"{name}\" in the model: \"{threshold}\""
                ),
            }
        };
        let classes = names.split(',').map(class).collect::<Result<_>>()?;
        Ok(Some(Self(classes)))
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// The most likely class, unless it is hidden or its confidence is too low.
    pub fn best(&self, probabilities: impl Iterator<Item = f32>) -> Option<Label<T>> {
        let (class, confidence) = (self.0.iter().zip(probabilities))
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .filter(|(_, confidence)| confidence.is_finite())?;
        let (name, threshold) = (*class)?;
        (confidence >= threshold).then_some(Label { name, confidence })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn classes(change: (&str, &str)) -> Result<Option<Classes<Pose>>> {
        let metadata = [
            ("beaker.pose", "flying,in_water,in_hand"),
            ("beaker.pose_hidden", "in_hand"),
            ("beaker.pose_threshold", "0.5"),
            ("beaker.pose_flying_threshold", "0.7"),
        ];
        Classes::new("pose", |key| {
            let mut all = [change].into_iter().chain(metadata);
            all.find(|(name, _)| *name == key)
                .map(|(_, value)| value.to_string())
        })
    }

    #[test]
    fn only_the_most_likely_class_is_reported_if_it_is_likely_enough() {
        let classes = classes(("", "")).unwrap().unwrap();
        let best = |probabilities: [f32; 3]| {
            let label = classes.best(probabilities.into_iter());
            label.map(|label| (label.name, label.confidence))
        };
        assert_eq!(best([0.8, 0.2, 0.0]), Some((Pose::Flying, 0.8)));
        assert_eq!(best([0.3, 0.6, 0.1]), Some((Pose::InWater, 0.6)));
        // Each class can have its own threshold.
        assert_eq!(best([0.6, 0.3, 0.1]), None);
        assert_eq!(best([0.4, 0.45, 0.15]), None);
        // If a hidden class is the most likely one, the next one is not reported instead.
        assert_eq!(best([0.0, 0.1, 0.9]), None);
        assert_eq!(best([0.0, 0.9, f32::NAN]), None);
    }

    #[test]
    fn a_model_can_do_without_this_output_but_not_describe_it_wrongly() {
        assert!(Classes::<Habitat>::new("habitat", |_| None)
            .unwrap()
            .is_none());
        for change in [
            ("beaker.pose", "flying,in_water,upside_down"),
            ("beaker.pose_threshold", ""),
            ("beaker.pose_threshold", "high"),
            ("beaker.pose_flying_threshold", "1.5"),
        ] {
            assert!(classes(change).is_err(), "{change:?}");
        }
    }

    #[test]
    fn names_in_json_are_single_words() {
        let json = |habitat: Habitat| serde_json::to_string(&habitat).unwrap();
        assert_eq!(json(Habitat::RockOrSnow), "\"rock_or_snow\"");
        let by_hand: Label<Pose> = serde_json::from_str(r#"{"name":"on_ground"}"#).unwrap();
        assert_eq!((by_hand.name, by_hand.confidence), (Pose::OnGround, 1.0));
    }
}
