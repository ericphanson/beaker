//! What somebody says about a scene.

use std::collections::BTreeMap;
use std::path::PathBuf;

use beaker_collage::geometry::{Point, Rect};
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
    /// What chance decides about it. Without it, its name does. See [`key`](crate::key).
    pub seed: Option<u32>,
    /// See [`Where`].
    pub on: Option<String>,
    pub at: Option<At>,
    pub faces: Option<Side>,
    pub scale: Option<f32>,
    pub height: Option<f32>,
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
    /// For how many seconds, or for as long as usual.
    #[serde(rename = "for")]
    pub long: Option<f32>,
    /// Where it looks or hops. Without this, it hops to its place.
    pub to: Option<To>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Does {
    /// It takes off and flies away.
    Leave,
    /// It lands in its place. If this is the first thing that it does, it isn't there at the beginning.
    Come,
    Look,
    Preen,
    /// It picks at the ground.
    Peck,
    /// It flicks its tail.
    Tail,
    /// It hops along what it sits on, and stays there until the next hop. It is in its place again when the loop begins.
    Hop,
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(
    untagged,
    expecting = "\"to\" is \"up\", \"down\", \"left\", \"right\" or a number from 0 to 1"
)]
pub enum To {
    Look(Toward),
    /// As in [`At::Along`].
    Hop(f32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Toward {
    Up,
    Down,
    Left,
    Right,
}

impl Does {
    fn is_journey(self) -> bool {
        matches!(self, Self::Leave | Self::Come)
    }

    /// As in a plan.
    pub fn name(self) -> &'static str {
        match self {
            Self::Leave => "leave",
            Self::Come => "come",
            Self::Look => "look",
            Self::Preen => "preen",
            Self::Peck => "peck",
            Self::Tail => "tail",
            Self::Hop => "hop",
        }
    }
}

impl Deed {
    /// What is wrong about it in a film of so many seconds.
    fn mistake(&self, seconds: f32) -> Option<String> {
        let (time, does) = (self.time, self.does.name());
        let lasts = matches!(self.does, Does::Look | Does::Preen | Does::Peck);
        Some(match self.does {
            _ if !(0.0..seconds).contains(&time) => {
                format!("there is no second {time} in a film of {seconds} seconds")
            }
            Does::Look if !matches!(self.to, Some(To::Look(_))) => {
                "\"look\" needs \"to\": \"up\", \"down\", \"left\" or \"right\"".into()
            }
            Does::Hop => match self.to? {
                To::Hop(to) if (0.0..=1.0).contains(&to) => return None,
                _ => "a bird hops \"to\" a number from 0 to 1, as in \"at\"".into(),
            },
            _ if self.does != Does::Look && self.to.is_some() => {
                format!("leave out \"to\", because \"{does}\" has no direction")
            }
            _ if !lasts && self.long.is_some() => {
                format!("leave out \"for\", because \"{does}\" always takes the same time")
            }
            _ if self.long.is_some_and(|long| !(0.5..=30.0).contains(&long)) => {
                "\"for\" has to be between 0.5 and 30 seconds".into()
            }
            _ => return None,
        })
    }
}

/// Where somebody wants a bird to be, and how large. What isn't said is open.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Where {
    /// On what: `ground`, `water`, or what a [`Perch`](beaker_collage::Perch) of the background is called.
    pub on: Option<String>,
    /// A bird with a place stays there, and is never left out. One that flies does so around that place.
    pub at: Option<At>,
    /// The point of the bird that is there, in its own units. Otherwise, it is the one on which a bird stands, and this depends on what
    /// it does, so a bird that somebody carries from a wire to the ground would hop. One that sits or flies ignores it.
    pub held: Option<Point>,
    /// The side to which it looks.
    pub faces: Option<Side>,
    /// How many times as large as it would be there, if the scale of the background is known, and otherwise, as usual. What is usual
    /// depends on how many birds there are, so another bird makes all others smaller.
    pub scale: Option<f32>,
    /// The height of the bird as a part of the height of the picture. Nothing else changes it, and `scale` has no effect.
    pub height: Option<f32>,
}

/// A place in the background.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(
    untagged,
    expecting = "a place is a number from 0 to 1 on something, or a point [x, y] anywhere else"
)]
pub enum At {
    /// How far along a perch, from its first point at 0 to its last one at 1.
    Along(f32),
    /// In fractions of the width and the height of the picture of the background, and not of the part that is shown.
    Point([f32; 2]),
}

/// Whether this is the name of the ground or the water, and not of something in the background.
pub(super) fn is_surface(on: &str) -> bool {
    ["ground", "water"].contains(&on)
}

impl Brief {
    /// Where this bird should be, or one that has no name here.
    pub fn place(&self, who: Option<&Who>) -> Where {
        let place = who.map(|who| Where {
            on: who.on.clone(),
            at: who.at,
            held: None,
            faces: who.faces,
            scale: who.scale,
            height: who.height,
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
        let mut acts = self.acts(seconds, Does::is_journey)?;
        let [Some(first), Some(last)] = [acts.first(), acts.last()].map(Option::<&_>::copied)
        else {
            return Ok(Vec::new());
        };
        if first.does == last.does {
            let (time, does) = if last.does == Does::Leave {
                let later = (LATER * (seconds - last.time)).max(AWAY);
                (last.time + later, Does::Come)
            } else {
                (seconds + (first.time - AWAY).min(-SITS), Does::Leave)
            };
            acts.push(Deed { time, does, ..last });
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
        let (away, _) = acts.as_chunks();
        Ok(away.iter().map(|[a, b]| [a.time, b.time]).collect())
    }

    /// What it does in its place, in the right order, or what is wrong about it. `away` is from [`Who::away`].
    pub fn deeds(&self, away: &[[f32; 2]], seconds: f32) -> Result<Vec<Deed>, String> {
        /// So many seconds before and after a flight, it is busy with that.
        const BUSY: f32 = 1.0;
        let deeds = self.acts(seconds, |does| !does.is_journey())?;
        let is_away = |deed: &&Deed| {
            let times = [deed.time, deed.time + seconds];
            away.iter().any(|[leaves, lands]| {
                (times.iter()).any(|time| (leaves - BUSY..lands + BUSY).contains(time))
            })
        };
        if let Some(Deed { time, .. }) = deeds.iter().find(is_away) {
            return Err(format!("it is away at second {time}"));
        }
        let hops = deeds.iter().any(|deed| deed.does == Does::Hop);
        if hops && !matches!(self.at, Some(At::Along(_))) {
            let why = "it can only hop if it has a place \"at\" something, such as a bough";
            return Err(why.into());
        }
        Ok(deeds)
    }

    /// Some of its acts, in the right order, or what is wrong about them.
    fn acts(&self, seconds: f32, is_meant: impl Fn(Does) -> bool) -> Result<Vec<Deed>, String> {
        let acts = self.acts.iter().filter(|act| is_meant(act.does));
        let mut acts = Vec::from_iter(acts.copied());
        acts.sort_by(|a, b| a.time.total_cmp(&b.time));
        match acts.iter().find_map(|act| act.mistake(seconds)) {
            Some(mistake) => Err(mistake),
            None => Ok(acts),
        }
    }
}

impl Where {
    /// What is wrong about it with this background, or `None` if a bird can be there. Without a background, beaker chooses one that
    /// suits the birds. A point can be anywhere in the picture, also where beaker wouldn't put a bird.
    pub fn mistake(&self, stage: Option<&Stage>) -> Option<String> {
        let is_part = |at: &f32| (0.0..=1.0).contains(at);
        if let Some(At::Point(at)) = self.at {
            if !at.iter().all(is_part) {
                return Some("a point is in fractions of the background, from 0 to 1".into());
            }
        }
        let is_surface = self.on.as_deref().is_none_or(is_surface);
        let Some(stage) = stage else {
            let is_open = is_surface && self.at.is_none();
            return (!is_open).then(|| "a place needs a \"background\"".into());
        };
        match (&self.on, self.at) {
            (None, None) => return None,
            (None, Some(At::Along(_))) => {
                let why = "a number \"at\" something needs \"on\", and anywhere else, a place is a point [x, y]";
                return Some(why.into());
            }
            (Some(on), Some(At::Along(_))) if is_surface => {
                return Some(format!("a place on the {on} is a point [x, y]"));
            }
            // Somebody can know more about the picture than beaker.
            (_, Some(At::Point(_))) if is_surface => return None,
            _ => {}
        }
        let on = self.on.as_ref()?;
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
        let is_right = match self.at? {
            At::Along(at) => is_part(&at),
            At::Point(_) => false,
        };
        (!is_right).then(|| format!("a place on the {on} is a number from 0 to 1"))
    }

    /// What somebody may not expect, although nothing is wrong. `part` is what is shown of the background.
    pub fn remark(&self, stage: &Stage, part: Rect) -> Option<String> {
        let at = self.point(stage)?;
        if !part.contains(at) {
            return Some("its place is outside of the part of the background that is shown".into());
        }
        let on = self.on.as_deref().filter(|on| is_surface(on))?;
        stage
            .is_above(at)
            .then(|| format!("its place is above the horizon, so it is there without any {on}"))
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
    use serde_json::json;

    fn who(acts: serde_json::Value) -> Who {
        serde_json::from_value(json!({"photo": "crow.jpg", "acts": acts})).unwrap()
    }

    #[test]
    fn a_bird_does_things_in_its_place_while_it_is_there() {
        let deeds = |acts| {
            let who = who(acts);
            who.deeds(&who.away(36.0)?, 36.0)
        };
        let all = deeds(
            json!([{"time": 9, "does": "preen", "for": 3}, {"time": 5, "does": "come"},
            {"time": 7, "does": "look", "to": "down"}, {"time": 30, "does": "leave"}]),
        );
        let does = all.unwrap().into_iter().map(|deed| deed.does);
        assert_eq!(Vec::from_iter(does), [Does::Look, Does::Preen]);
        for (acts, hint) in [
            (json!([{"time": 3, "does": "look"}]), "needs \"to\""),
            (
                json!([{"time": 3, "does": "peck", "to": "down"}]),
                "leave out \"to\"",
            ),
            (
                json!([{"time": 3, "does": "tail", "for": 2}]),
                "leave out \"for\"",
            ),
            (json!([{"time": 3, "does": "preen", "for": 0}]), "between"),
            (json!([{"time": 40, "does": "tail"}]), "no second 40"),
            (
                json!([{"time": 3, "does": "come"}, {"time": 30, "does": "leave"}, {"time": 1, "does": "tail"}]),
                "away at second 1",
            ),
        ] {
            let why = deeds(acts).unwrap_err();
            assert!(why.contains(hint), "{why}");
        }
    }

    #[test]
    fn whoever_leaves_comes_back() {
        use Does::{Come, Leave};
        let away = |acts: &[(f32, Does)]| {
            let acts = acts
                .iter()
                .map(|(time, does)| json!({"time": time, "does": does.name()}));
            who(acts.collect()).away(36.0)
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
            let chosen = if acts[0].1 == Leave {
                time
            } else {
                other - 36.0
            };
            let free = other - time;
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
