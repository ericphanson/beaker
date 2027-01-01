//! What somebody says about a scene.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::Deserialize;

use super::Plot;
use crate::pace::{Side, Way};

/// What somebody says about a scene: what is like in the options of `beaker animate`, and who is in it. Nothing has to be said, and the
/// scene decides the rest. People write it as a plan, a JSON file for `beaker animate --plan`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Brief {
    pub size: Option<[u32; 2]>,
    pub seconds: Option<f32>,
    pub seed: Option<u64>,
    pub plot: Option<Plot>,
    pub often: Option<f32>,
    pub much: Option<f32>,
    pub speed: Option<f32>,
    pub wind: Option<f32>,
    pub light: Option<f32>,
    /// The name of one of beaker's pictures, or the path of a photo.
    pub background: Option<String>,
    /// The file that describes the photo.
    pub stage: Option<PathBuf>,
    /// The birds of the scene, by names that somebody gives them. Empty if it is open which ones they are.
    pub birds: BTreeMap<String, Who>,
}

/// A bird of a [`Brief`]. The same bird of a photo can be there several times under different names.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Who {
    pub photo: PathBuf,
    /// A point on it, in fractions of the width and the height of the photo, if there are several birds.
    pub bird: Option<[f32; 2]>,
    pub often: Option<f32>,
    pub much: Option<f32>,
    pub way: Option<Way>,
    pub side: Option<Side>,
    /// What chance decides about it. Without it, its name does. See [`key`](crate::key).
    pub seed: Option<u32>,
}
