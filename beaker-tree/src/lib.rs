//! A recordable coast. No time, drawing, file system, or species identifiers.
use serde::{Deserialize, Serialize};
mod almanac;
pub use almanac::*;
mod coast;
mod gifts;
pub use gifts::Gifts;
mod happiness;
mod life;
pub use happiness::{Feeling, Happiness};
mod margin;
mod record;
mod reports;
pub mod scene;
mod sites;
mod standing;
mod story;
pub use record::*;
pub use sites::*;
pub use story::*;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod trial;
pub use margin::date;

pub use beaker_world::STEPS as SECOND;
pub const PULSE: u32 = 2 * SECOND;
pub const DAY: u32 = 36 * PULSE;
pub const YEAR: u32 = 8 * DAY;
pub const BANK: usize = 65;
pub const MAX: usize = BANK + 192;
pub const LAST: u32 = YEAR * 10000 - 1;
pub const LIMIT: usize = 20000;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Trait {
    pub name: String,
    #[serde(default)]
    pub proper: bool,
    pub song: Option<String>,
    pub latin: String,
    pub mass: u32,
    pub social: i32,
    pub night: bool,
    pub migrant: u8,
    pub food: Vec<String>,
    pub level: String,
    pub nest: String,
    pub guild: String,
}
impl Trait {
    pub fn in_sentence(&self) -> String {
        if self.proper {
            self.name.clone()
        } else {
            self.name.to_lowercase()
        }
    }
    pub fn eats(&self, meal: &str) -> bool {
        self.food.iter().any(|f| f == meal)
    }
}

#[derive(Default, Copy, Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Weather {
    #[default]
    Fair,
    Rain,
    Drought,
    Storm,
    Frost,
    Mast,
    Passage,
}
#[derive(Default, Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Reason {
    #[default]
    Away,
    Feed,
    Diverted,
    Queue,
    Sleep,
    Brood,
    Crowded,
    Lost,
}
#[derive(Default, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Bird {
    #[serde(default)]
    pub family: Option<u32>,
    #[serde(default)]
    pub returned: Option<u32>,
    #[serde(default)]
    losses_today: u32,
    pub missed: Option<Flight>,
    pub seed: bool,
    pub streak: u32,
    pub record_streak: u32,
    pub blocked: Option<usize>,
    pub target: Option<usize>,
    pub goal: Option<usize>,
    pub seat: Option<usize>,
    pub home: Option<usize>,
    pub last: Option<usize>,
    pub source: Option<usize>,
    pub since: u32,
    pub until: u32,
    pub wait: u8,
    pub visits: u32,
    pub misses: u32,
    pub detours: u32,
    pub broods: u32,
    pub first: Option<u32>,
    pub last_year: u32,
    pub returns: u32,
    pub meals: u16,
    pub reason: Reason,
    pub fed: String,
}
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Input {
    pub site: usize,
    pub tool: Tool,
    pub x: i32,
    pub y: i32,
    pub at: i32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Note {
    pub frame: u32,
    pub bird: Option<usize>,
    pub site: Option<usize>,
    pub text: String,
}
#[derive(Default, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Flow {
    pub gain: i32,
    pub loss: i32,
    pub spill: i32,
}
impl Flow {
    fn exchange(&mut self, store: &mut i32, gain: i32, loss: i32, capacity: i32) {
        let before = *store;
        let used = loss.min(before + gain);
        let excess = (before + gain - used - capacity).max(0);
        *store = before + gain - used - excess;
        self.gain += gain;
        self.loss += used;
        self.spill += excess;
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct World {
    pub seed: u32,
    pub frame: u32,
    pub sites: Vec<Site>,
    pub birds: Vec<Bird>,
    #[serde(default)]
    tracks: Vec<life::Track>,
    pub record: Vec<(u32, Input)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    legacy: Option<(u32, usize)>,
    #[serde(default)]
    old_rules: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    abilities_at: Option<(u32, usize)>,
    #[serde(default)]
    before_abilities: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    later_at: Option<(u32, usize)>,
    #[serde(default)]
    before_v4: bool,
    // Only new cuts can start a decline. Saved histories before v5 are safe.
    #[serde(default)]
    health_from: usize,
    #[serde(default)]
    bare_since: Option<u32>,
    pub sap: i32,
    pub water: i32,
    pub sugar: Flow,
    pub rain: Flow,
    pub soil: i32,
    pub pests: i32,
    pub seeds: u8,
    pub weather: Weather,
    pub notes: Vec<Note>,
    pub milestones: Vec<Note>,
    pub discoveries: Vec<Note>,
    pub rings: Vec<Ring>,
    #[serde(default)]
    pub gifts: Gifts,
    #[serde(default)]
    pub evenings: Vec<Evening>,
    #[serde(default)]
    daybook: reports::Daybook,
    #[serde(default)]
    pub plate: Option<Plate>,
    #[serde(default)]
    pub morning: Option<Morning>,
    totals: Totals,
    pub seen: u32,
    pub families: u32,
    pub trees: u32,
    pub studies: u32,
    pub failed: u32,
    pub saved: u32,
    pub reach: i32,
    pub damage: u32,
    pub net: i32,
    pub winter_spill: i32,
}
/// Counter-based draws give independent streams per bird and event.
pub fn dice(seed: u32, at: u32, key: u32) -> u32 {
    let mut v = seed.wrapping_add(at.wrapping_mul(0x9e3779b9)) ^ key.wrapping_mul(0x782ab157);
    v = (v ^ (v >> 16)).wrapping_mul(0x7feb352d);
    v = (v ^ (v >> 15)).wrapping_mul(0x846ca68b);
    v ^ (v >> 16)
}

impl World {
    pub fn new(seed: u32, cast: &[Trait]) -> Self {
        Self::start(seed, cast, None, None, None)
    }
    fn start(
        seed: u32,
        cast: &[Trait],
        legacy: Option<(u32, usize)>,
        abilities_at: Option<(u32, usize)>,
        later_at: Option<(u32, usize)>,
    ) -> Self {
        let sites = starting_shore();
        let mut w = Self {
            seed,
            sites,
            birds: vec![Bird::default(); cast.len()],
            frame: 0,
            tracks: vec![],
            record: vec![],
            legacy,
            old_rules: legacy.is_some(),
            abilities_at,
            before_abilities: abilities_at.is_some(),
            later_at,
            before_v4: later_at.is_some(),
            health_from: 0,
            bare_since: None,
            sap: 34,
            water: 36,
            sugar: Flow::default(),
            rain: Flow::default(),
            soil: 2,
            pests: 0,
            seeds: 0,
            weather: Weather::Fair,
            notes: vec![],
            milestones: vec![],
            discoveries: vec![],
            rings: vec![],
            gifts: Gifts::default(),
            evenings: vec![],
            daybook: reports::Daybook::default(),
            plate: None,
            morning: None,
            totals: Totals::default(),
            seen: 0,
            families: 0,
            trees: 0,
            studies: 0,
            failed: 0,
            saved: 0,
            reach: 6,
            damage: 0,
            net: 0,
            winter_spill: 0,
        };
        w.fields();
        w
    }
    pub fn legacy(&self) -> bool {
        self.old_rules
    }
    pub fn abilities(&self) -> bool {
        !self.before_abilities
    }
    pub fn later(&self) -> bool {
        !self.before_v4
    }
    pub fn year(&self) -> u32 {
        self.frame / YEAR + 1
    }
    pub fn season(&self) -> u32 {
        self.frame / (2 * DAY) % 4
    }
    pub fn hour(&self) -> u32 {
        (self.frame % DAY * 24 / DAY + 6) % 24
    }
    pub fn dark(&self) -> bool {
        matches!(self.hour(),0..=4|20..)
    }
    pub fn pulse(&self) -> u32 {
        self.frame / PULSE
    }
    /// A storm or an empty store alone cannot end a game. The last living
    /// branch must have been cut by the player and left bare for six days.
    fn deadline(&self) -> Option<u32> {
        self.bare_since.map(|at| at + 6 * DAY)
    }
    pub fn dead(&self) -> bool {
        self.deadline().is_some_and(|end| self.frame >= end)
    }
    pub fn health(&self) -> Option<String> {
        let left = self.deadline()?.saturating_sub(self.frame).div_ceil(DAY);
        Some(match left {
            0 => "The tree died. Undo a cut, restore a save or start again.".into(),
            1 => "Last day! Grow a branch from the trunk to save the tree.".into(),
            _ => format!("Bare crown · {left} days left. Grow a branch from the trunk."),
        })
    }
    pub fn advance(&mut self, frames: u32, cast: &[Trait]) {
        let to = self
            .frame
            .saturating_add(frames)
            .min(LAST)
            .min(self.deadline().unwrap_or(LAST));
        while (self.pulse() + 1) * PULSE <= to {
            self.frame = (self.pulse() + 1) * PULSE;
            if self.frame.is_multiple_of(DAY) {
                self.tracks.clear();
                self.dawn(cast)
            }
            if self.pulse() % 6 == 0 {
                self.cycle(cast);
                self.gifts.wilted |= self.water == 0 || self.sap == 0;
            }
            let start = self.tracks.len();
            self.traffic(cast);
            self.count_trips(start);
            self.observe(cast);
        }
        self.frame = to;
    }
    pub fn note(&mut self, bird: Option<usize>, site: Option<usize>, text: String) {
        if self.notes.len() >= 40 {
            self.notes.remove(0);
        }
        self.notes.push(Note {
            frame: self.frame,
            bird,
            site,
            text,
        });
    }
    pub fn milestone(&mut self, bird: Option<usize>, site: Option<usize>, text: String) {
        self.note(bird, site, text);
        if self.milestones.len() >= 50 {
            self.milestones.remove(0);
        }
        self.milestones.push(self.notes.last().unwrap().clone())
    }
    pub fn study(&mut self, id: u32, bird: Option<usize>, site: Option<usize>, text: &str) {
        if self.studies & (1 << id) == 0 {
            self.studies |= 1 << id;
            self.milestone(bird, site, text.to_owned());
            self.discoveries.push(self.notes.last().unwrap().clone());
        }
    }
}
