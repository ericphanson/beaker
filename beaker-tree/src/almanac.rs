//! The tree remembers instants by their place in the record. None of the
//! choices below feed back into landing, nesting, growth or the weather.
use super::*;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Plate {
    pub frame: u32,
    pub edits: usize,
    pub bird: Option<usize>,
    pub story: String,
    merit: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Evening {
    pub frame: u32,
    pub text: String,
    pub newcomers: Vec<usize>,
    pub losses: Vec<(usize, u32)>,
    #[serde(default)]
    pub(crate) report: reports::Report,
}

/// One dawn on the island as it stood when the player returned. The host
/// supplies the local calendar day. Its value has no bearing on the game clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Morning {
    pub day: u32,
    pub frame: u32,
    pub edits: usize,
}

const NAMES: &[&str] = &[
    "Bramble", "Reed", "Sedge", "Ginger", "Sorrel", "Willow", "Laurel", "Fern", "Thistle", "Maple",
    "Myrtle", "Moss", "Hazel", "Clover", "Pepper", "Briar", "Linden", "Rose", "Indigo", "Ash",
    "Holly", "Flax", "Rue", "Ivy", "Sage", "Juniper", "Birch", "Alder", "Poppy", "Plum", "Olive",
    "Lemon",
];

impl World {
    pub fn family_name(&self, j: usize) -> String {
        let n = j + (dice(self.seed, 0, 340) as usize % NAMES.len());
        let name = NAMES[n % NAMES.len()];
        if j < NAMES.len() {
            name.into()
        } else {
            format!("{} {name}", NAMES[(j / NAMES.len() - 1) % NAMES.len()])
        }
    }

    fn evening(&mut self, cast: &[Trait]) {
        let mut newcomers = Vec::new();
        let mut losses = Vec::new();
        for (j, b) in self.birds.iter_mut().enumerate() {
            if b.first.is_some_and(|f| self.frame - f < DAY) {
                newcomers.push(j);
            }
            if b.losses_today > 0 {
                losses.push((j, std::mem::take(&mut b.losses_today)));
            }
        }
        let count = losses.iter().map(|(_, n)| n).sum::<u32>();
        let report = self.finish_report();
        let arrived = match &newcomers[..] {
            [] => String::new(),
            [j] => format!("the {} arrived", cast[*j].in_sentence()),
            list => format!("{} new species arrived", list.len()),
        };
        let lost = match count {
            0 => String::new(),
            1 => {
                let j = losses[0].0;
                let who = if self.birds[j].family.is_some() {
                    format!("the {} family", self.family_name(j))
                } else {
                    format!("the {}", cast[j].in_sentence())
                };
                format!("{who} lost a nest")
            }
            n => format!("{n} nests were lost"),
        };
        let text = match (newcomers.is_empty(), count) {
            (true, 0) => self.dusk_story(&report, cast),
            (true, _) => format!("Today {lost}. Keep food near the next nest."),
            (_, 0) => format!("Today {arrived}."),
            _ => format!("Today {arrived} and {lost}. Keep food near the next nest."),
        };
        if self.evenings.len() >= 24 {
            self.evenings.remove(0);
        }
        self.evenings.push(Evening {
            frame: self.frame,
            text,
            newcomers,
            losses,
            report,
        });
    }

    fn remember_visit(&mut self, cast: &[Trait], j: usize, seat: usize) {
        let b = &self.birds[j];
        let first = b.first == Some(b.since);
        let back = b.family.is_some() && b.returned == Some(b.since);
        let carrying = b.reason == Reason::Brood;
        let s = &self.sites[seat];
        let sky = cast[j].level == "sky";
        let since_last = self
            .rings
            .iter()
            .rev()
            .position(|r| r.plate.as_ref().is_some_and(|p| p.bird == Some(j)))
            .unwrap_or(64) as u32;
        // A new face takes precedence. Among equally recent visitors favor
        // an incident, warm light and a good view over an anonymous meal.
        let merit = 1
            + since_last * 256
            + if first {
                75
            } else if back {
                68
            } else if carrying {
                30
            } else {
                0
            }
            + if matches!(self.hour(),6..=8|16..=18) {
                17
            } else {
                0
            }
            + if s.hole > 0 || s.trunk { 12 } else { 0 }
            + if sky { 0 } else { 20 }
            + dice(self.seed, self.frame, 340 + j as u32) % 25;
        if self.plate.as_ref().is_some_and(|p| p.merit >= merit) {
            return;
        }
        let who = cast[j].in_sentence();
        let place = self.place(seat);
        let story = if sky {
            format!("The {who} swept over {place}.")
        } else if first {
            format!("The {who} first landed on {place}.")
        } else if back {
            format!("The {} family came back to the tree.", self.family_name(j))
        } else if carrying {
            format!("The {who} took {} to the nest.", margin::food(&b.fed))
        } else if s.hole > 0 {
            format!("The {who} visited the hollow.")
        } else if b.seed {
            format!("The {who} picked up a seed at {place}.")
        } else if b.reason == Reason::Diverted {
            format!("The {who} found a way around to {place}.")
        } else {
            format!("The {who} found {} near {place}.", margin::food(&b.fed))
        };
        self.plate = Some(Plate {
            frame: self.frame,
            edits: self.record.len(),
            bird: Some(j),
            story,
            merit,
        });
    }

    pub(crate) fn observe(&mut self, cast: &[Trait]) {
        if self.frame % DAY == DAY / 2 {
            self.evening(cast)
        }
        // A very quiet tree still gets its own moonlit view.
        if self.frame % YEAR == DAY * 3 / 4 && self.plate.is_none() {
            self.plate = Some(Plate {
                frame: self.frame,
                edits: self.record.len(),
                bird: None,
                story: "The first spring night on the shore.".into(),
                merit: 0,
            });
        }
        if self.frame % YEAR < PULSE || self.frame % YEAR + 3 * PULSE >= YEAR {
            return;
        }
        for j in 0..self.birds.len() {
            let b = &self.birds[j];
            if b.since + PULSE != self.frame
                || b.since / YEAR != self.frame / YEAR
                || b.reason == Reason::Sleep
            {
                continue;
            }
            if let Some(i) = b.seat {
                self.remember_visit(cast, j, i);
            }
        }
    }

    pub fn morning_visit(&self, cast: &[Trait]) -> Option<(Self, Option<usize>)> {
        let m = self.morning?;
        let mut view = self.rewind(cast, m.edits, m.frame)?;
        view.frame = (view.frame / DAY + 1) * DAY + PULSE;
        let seed = view.seed;
        view.seed = dice(seed, m.day, 650);
        // The habitat and nest sites are the player's. Try a different
        // departure order each morning, then let the usual traffic choose.
        for (j, b) in view.birds.iter_mut().enumerate() {
            b.seat = None;
            b.source = None;
            b.missed = None;
            b.wait = 0;
            b.until = if dice(view.seed, 0, j as u32) % 2 == 0 {
                0
            } else {
                view.frame + PULSE
            };
        }
        view.traffic(cast);
        if view.birds.iter().all(|b| b.seat.is_none()) {
            view.frame += PULSE;
            view.traffic(cast);
        }
        view.seed = seed;
        view.frame += PULSE;
        let hero = view
            .birds
            .iter()
            .enumerate()
            .filter(|(_, b)| b.seat.is_some())
            .max_by_key(|(j, b)| {
                (
                    cast[*j].level != "sky",
                    b.family.is_some(),
                    dice(seed, m.day, *j as u32),
                )
            })
            .map(|(j, _)| j);
        Some((view, hero))
    }
}
