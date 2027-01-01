//! What somebody says about a scene.

use std::collections::BTreeMap;
use std::path::PathBuf;

use beaker_collage::geometry::Point;
use serde::Deserialize;

use super::{Plot, Stage};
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
    /// The left, top, right and bottom edge of the part of it that is shown at least, in fractions.
    pub part: Option<[f32; 4]>,
    /// The [scale](Where::scale) of all birds that have none of their own.
    pub scale: Option<f32>,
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
    /// See [`Where`].
    pub on: Option<String>,
    pub at: Option<At>,
    pub faces: Option<Side>,
    pub scale: Option<f32>,
}

/// Where somebody wants a bird to be, and how large. What isn't said is open.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Where {
    /// On what: `ground`, `water`, or what a [`Perch`](beaker_collage::Perch) of the background is called.
    pub on: Option<String>,
    /// A bird with a place stays there.
    pub at: Option<At>,
    /// The side to which it looks.
    pub faces: Option<Side>,
    /// How many times as large as it would be there, if the scale of the background is known, and otherwise, as usual.
    pub scale: Option<f32>,
}

/// A place in the background.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(
    untagged,
    expecting = "a place is a number from 0 to 1 on something, or a point [x, y] on the ground or the water"
)]
pub enum At {
    /// How far along a perch, from its first point at 0 to its last one at 1.
    Along(f32),
    /// In fractions of the width and the height of the picture.
    Point([f32; 2]),
}

impl Brief {
    /// Where this bird should be, or one that has no name here.
    pub fn place(&self, who: Option<&Who>) -> Where {
        let place = who.map(|who| Where {
            on: who.on.clone(),
            at: who.at,
            faces: who.faces,
            scale: who.scale,
        });
        let mut place = place.unwrap_or_default();
        place.scale = place.scale.or(self.scale);
        place
    }
}

impl Where {
    /// What is wrong about it with this background, or `None` if a bird can be there. Without a background, beaker chooses one that
    /// suits the birds.
    pub fn mistake(&self, stage: Option<&Stage>) -> Option<String> {
        let Some(on) = &self.on else {
            let why = "\"at\" needs \"on\", such as \"ground\"";
            return self.at.map(|_| why.into());
        };
        let is_surface = ["ground", "water"].contains(&on.as_str());
        let Some(stage) = stage else {
            let is_open = is_surface && self.at.is_none();
            return (!is_open).then(|| "a place needs a \"background\"".into());
        };
        let mut names = Vec::from_iter(stage.perches.iter().map(|perch| perch.called()));
        names.extend(stage.ground.map(|_| "ground"));
        names.extend(stage.water.map(|_| "water"));
        match names.iter().filter(|name| *name == on).count() {
            0 => {
                let names = names.iter().map(|name| format!("\"{name}\""));
                let names = Vec::from_iter(names).join(", ");
                return Some(format!(
                    "nothing in the background is called \"{on}\", only {names}"
                ));
            }
            1 => {}
            count => {
                let why = format!(
                    "{count} things in the background are called \"{on}\", so give them names"
                );
                return self.at.map(|_| why);
            }
        }
        let is_part = |at: &f32| (0.0..=1.0).contains(at);
        match self.at? {
            At::Along(at) if is_surface || !is_part(&at) => Some(match is_surface {
                true => format!("a place on the {on} is a point [x, y]"),
                false => format!("a place on the {on} is a number from 0 to 1"),
            }),
            At::Point(_) if !is_surface => {
                Some(format!("a place on the {on} is a number from 0 to 1"))
            }
            At::Point(at) if !at.iter().all(is_part) => {
                let why = "a point is in fractions of the background, from 0 to 1";
                Some(why.into())
            }
            At::Point([_, y]) => {
                let is_above = stage.horizon.is_some_and(|horizon| y <= horizon);
                is_above.then(|| format!("there is no {on} above the horizon"))
            }
            At::Along(_) => None,
        }
    }

    /// The place in the picture of the background.
    pub(super) fn point(&self, stage: &Stage) -> Option<Point> {
        match self.at? {
            At::Point([x, y]) => Some(Point::new(x, y)),
            At::Along(at) => {
                let on = self.on.as_ref()?;
                let perch = stage.perches.iter().find(|perch| perch.called() == on)?;
                // Widths and heights only have the same unit in pixels.
                let perch = perch.mapped(|at| Point::new(at.x * stage.ratio, at.y));
                let at = perch.at(at * perch.length());
                Some(Point::new(at.x / stage.ratio, at.y))
            }
        }
    }
}
