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
    /// Another photo that shows it in flight. It has no other bird.
    pub flying: Option<PathBuf>,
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
    /// What it does, in any order.
    #[serde(default)]
    pub acts: Vec<Deed>,
}

/// What a bird does at a second of the film.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Deed {
    pub time: f32,
    pub does: Does,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Does {
    /// It takes off and flies away.
    Leave,
    /// It lands in its place. If this is the first thing that it does, it isn't there at the beginning.
    Come,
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

impl Who {
    /// When it is away in a film of so many seconds, as in a [`Journey`](super::Journey), or what is wrong about it. The film is a
    /// loop, so whoever leaves also comes, even if nobody has said when.
    pub fn away(&self, seconds: f32) -> Result<Vec<[f32; 2]>, String> {
        /// How long it is away at least, and how long it sits between two flights.
        const AWAY: f32 = 4.0;
        const SITS: f32 = 2.0;
        /// It is away for this part of what is left of the film if nobody has said when it comes back.
        const LATER: f32 = 0.6;
        let mut acts = self.acts.clone();
        acts.sort_by(|a, b| a.time.total_cmp(&b.time));
        if let Some(Deed { time, .. }) = acts.iter().find(|act| !(0.0..seconds).contains(&act.time))
        {
            return Err(format!(
                "there is no second {time} in a film of {seconds} seconds"
            ));
        }
        let [Some(first), Some(last)] = [acts.first(), acts.last()].map(Option::<&_>::copied)
        else {
            return Ok(Vec::new());
        };
        if first.does == last.does {
            let time = match last.does {
                Does::Leave => last.time + (LATER * (seconds - last.time)).max(AWAY),
                Does::Come => seconds + (first.time - AWAY).min(-SITS),
            };
            let does = match last.does {
                Does::Leave => Does::Come,
                Does::Come => Does::Leave,
            };
            acts.push(Deed { time, does });
        }
        if first.does == Does::Come {
            acts.remove(0);
            acts.push(Deed {
                time: first.time + seconds,
                ..first
            });
        }
        let begins = acts.first().map(|act| act.time + seconds);
        let next = acts[1..].iter().map(|act| act.time).chain(begins);
        for (k, (act, next)) in acts.iter().zip(next).enumerate() {
            let (wanted, least, what) = match k % 2 {
                0 => (Does::Leave, AWAY, "\"leave\" and the next \"come\""),
                _ => (Does::Come, SITS, "\"come\" and the next \"leave\""),
            };
            if act.does != wanted {
                return Err("\"leave\" and \"come\" have to take turns".into());
            }
            if next - act.time < least {
                return Err(format!("there have to be {least} seconds between {what}"));
            }
        }
        let away = acts.chunks_exact(2);
        Ok(away.map(|pair| [pair[0].time, pair[1].time]).collect())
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whoever_leaves_comes_back() {
        use Does::{Come, Leave};
        let away = |acts: &[(f32, Does)]| {
            let acts = acts.iter().map(|&(time, does)| Deed { time, does });
            let who = Who {
                acts: acts.collect(),
                ..serde_json::from_str(r#"{"photo":"crow.jpg"}"#).unwrap()
            };
            who.away(36.0)
        };
        assert_eq!(away(&[]), Ok(vec![]));
        // In any order.
        let twice = [(20.0, Leave), (12.0, Come), (5.0, Leave), (28.0, Come)];
        assert_eq!(away(&twice), Ok(vec![[5.0, 12.0], [20.0, 28.0]]));
        // It isn't there at the beginning.
        assert_eq!(away(&[(5.0, Come), (31.0, Leave)]), Ok(vec![[31.0, 41.0]]));
        // The other half can be missing.
        for acts in [
            [(11.0, Leave)],
            [(34.5, Leave)],
            [(2.0, Come)],
            [(30.0, Come)],
        ] {
            let [time, other] = away(&acts).unwrap()[0];
            let (chosen, free) = match acts[0].1 {
                Leave => (time, other - time),
                Come => (other - 36.0, other - time),
            };
            assert_eq!(chosen, acts[0].0);
            assert!((4.0..36.0).contains(&free), "{acts:?}: {free}");
        }
        for (acts, hint) in [
            (&[(3.0, Leave), (5.0, Come)][..], "4 seconds"),
            (&[(3.0, Leave), (9.0, Come), (10.0, Leave)], "2 seconds"),
            (&[(3.0, Leave), (9.0, Leave), (20.0, Come)], "take turns"),
            (&[(36.0, Leave)], "no second 36"),
        ] {
            let why = away(acts).unwrap_err();
            assert!(why.contains(hint), "{why}");
        }
    }
}
