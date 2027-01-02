//! The tree's reputation, evidence for the next step and warnings that
//! use the same pressure, water and winter costs as the live tree.
use super::*;
use margin::{date, row};
use serde_json::{json, Value};

impl Site {
    pub(crate) fn risk(&self, legacy: bool, storm: bool) -> u32 {
        let age = self.age / 48;
        let strain = (self.load * 20 / (self.thick * self.thick).max(1) - 1).max(0) as u32;
        let wind = if storm {
            2 + strain * 2 + self.lane as u32 / 4
        } else {
            0
        };
        let decay = if legacy {
            age.saturating_sub(22).min(10)
        } else {
            age.saturating_sub(self.thick as u32).min(8)
        };
        wind + self.wear.saturating_sub(4) as u32 + decay
    }
}

const TITLES: [&str; 6] = [
    "Sapling",
    "Refuge",
    "Nursery",
    "Haven",
    "Sanctuary",
    "Great Tree",
];
const GIFTS: [(&str, &str); 2] = [("Winter ivy", "winterberry"), ("Rain garden", "iris")];

impl World {
    fn level(&self) -> usize {
        if self.trees == 0 {
            usize::from(self.failed > 0 || self.birds.iter().any(|b| b.home.is_some()))
        } else if !self
            .birds
            .iter()
            .any(|b| b.family.is_some_and(|y| b.last_year > y))
        {
            2
        } else if !self.gifts.saved_day {
            3
        } else if !self.sites[BANK + 1..].iter().any(|s| s.trunk) {
            4
        } else {
            5
        }
    }
    pub fn rank(&self) -> (&'static str, &'static str) {
        let n = self.level();
        let text=match n {
            0=>"Shelter a first nest. A dipping branch makes thick cover.",
            1=>"Help a family raise young. Keep a clear route between nest and food until fall.",
            2=>"Welcome a family back next year. Keep its nest and the food it used.",
            3=>"Dig pools before summer. Keep water and sap through one day of drought after raising young.",
            4 if self.sites[..BANK].iter().any(|s|s.carrier.is_some())=>"Raise a daughter tree from year 24. Keep its sapling in the light for eight growing seasons.",
            4=>"Grow a distant perch above sunny ground. A fruit eater may drop a seed there.",
            _=>"Two generations share the shore. Keep the flight lanes between them open."
        };
        (TITLES[n], text)
    }
    pub(crate) fn progress_row(&self) -> Value {
        let (name, hint) = self.rank();
        row(
            "standing".into(),
            format!("{name} · Standing and gifts"),
            hint,
        )
    }

    pub(crate) fn warnings(&self) -> Vec<Value> {
        let mut rows = vec![];
        let living: Vec<_> = self
            .sites
            .iter()
            .enumerate()
            .skip(BANK)
            .filter(|(_, s)| !matches!(s.kind, Kind::Snag | Kind::Empty))
            .collect();
        let green = living.iter().filter(|(_, s)| s.radius > 0).count() as i32;
        let wood: i32 = living.iter().map(|(_, s)| dist(s.base, (s.x, s.y))).sum();
        let available = self.water + self.gifts.reserve;
        let demand = (5 + green / 5) * 6;
        let tenths = 10 * available / demand;
        let days = if tenths == 0 {
            "Less than a tenth of a dry day".into()
        } else {
            format!("About {}.{} dry days of water", tenths / 10, tenths % 10)
        };
        let advice = if self.beds() == 0 {
            "Dig twice near the trunk to store water before drought.".into()
        } else {
            format!(
                "{} water held in the reed beds. Keep the pools beside them deep.",
                self.gifts.reserve
            )
        };
        rows.push(row("set/Water".into(), days, advice));
        let remaining = (YEAR - self.frame % YEAR - 1) / (6 * PULSE);
        let budget = remaining.min(12) as i32 * (1 + wood / 1350 + wood / 1900 + self.pests / 5);
        let advice = if budget > self.capacity() {
            "Even a full store would run dry. Cut long outer branches."
        } else if budget > self.sap {
            "Save sap. Thin leaves that shade the crown."
        } else {
            "Enough at today’s size. Keep this much in reserve."
        };
        rows.push(row(
            "set/Light".into(),
            format!("Winter needs about {budget} sap"),
            advice,
        ));
        if let Some((i, limb)) = living
            .iter()
            .filter(|(_, s)| !s.trunk)
            .max_by_key(|(_, s)| s.risk(self.legacy(), true))
        {
            // Each three growing cycles add one unit of wood. The added
            // strain in risk() ends when 20 * load / thickness² falls below 2.
            let need = (10 * limb.load).isqrt() + 1 - limb.thick;
            let advice = if need <= 0 {
                "Grow elsewhere before the next storm.".to_owned()
            } else if limb.thick + need > 107 {
                "Cut an outer branch to lighten the load.".to_owned()
            } else if self.water == 0 || self.sap == 0 {
                "Keep sap and water in reserve so it can thicken.".to_owned()
            } else {
                let days = (need + 1) / 2;
                format!(
                    "Wait about {} before adding weight.",
                    margin::counted(days as u32, "day")
                )
            };
            rows.push(row(
                format!("site/{i}"),
                "Most exposed in a storm",
                format!("Check {}. {advice}", self.place(*i)),
            ));
        }
        rows
    }

    fn inscription(&self, k: usize) -> (&'static str, Option<&Note>) {
        if k == 0 {
            let text = if self.gifts.ivy.is_some() {
                "A returning family brings ivy to fruiting plants. Water keeps winter berries growing, even in frost."
            } else if self.gifts.hunger < 4 {
                "When winter empties the crop, a returning family can bring a vine that stays green."
            } else {
                "Your winter fruit ran out. Keep fruit near a successful nest for next year."
            };
            (text, self.gifts.ivy.as_ref())
        } else {
            let text = if self.gifts.marsh.is_some() {
                "Reeds beside deep pools store rain and seepage and return it to thirsty roots. They spread into nearby shallows."
            } else if self.gifts.dry < 3 {
                "A wetland bird can start a rain garden when roots run low. Plant reeds beside a deep pool before summer."
            } else {
                "The roots ran low. Keep reeds beside a deep pool and let a bird feed in the water there."
            };
            (text, self.gifts.marsh.as_ref())
        }
    }
    pub(crate) fn gift_row(&self, k: usize) -> Value {
        let (text, note) = self.inscription(k);
        let (name, plate) = GIFTS[k];
        let mut r = row(format!("gift/{k}"), name, text);
        r["art"] = json!(plate);
        r["earned"] = json!(note.is_some());
        r
    }
    pub(crate) fn standing_page(&self, kind: &str, k: usize, cast: &[Trait]) -> Value {
        let (name, hint) = self.rank();
        let mut rows = vec![];
        if kind == "gift" && k < GIFTS.len() {
            let (title, art) = GIFTS[k];
            let (detail, note) = self.inscription(k);
            if let Some(n) = note {
                rows.push(row(
                    n.bird.map(|j| format!("bird/{j}")).unwrap_or_default(),
                    date(n.frame),
                    n.text.clone(),
                ));
                let at = self
                    .sites
                    .iter()
                    .position(|s| if k == 0 { s.ivy } else { s.marsh });
                let (state, cost) = if k == 0 {
                    let vines = self.vine_count();
                    (format!("Plants with ivy · {vines}"),format!("The vines drink {} extra water per turn in winter. Leave only as many as the roots can feed.",(vines+1)/2))
                } else {
                    (format!("Water stored · {} of {}",self.gifts.reserve,self.beds()*48),"Keep reeds next to a deep pool. Leave a gap for waders beyond the spreading stems.".into())
                };
                rows.push(row(
                    at.map(|i| format!("site/{i}")).unwrap_or_default(),
                    state,
                    cost,
                ));
            } else {
                let example = cast
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| {
                        if k == 0 {
                            t.eats("fruit")
                        } else {
                            t.eats("fish") || t.eats("mud")
                        }
                    })
                    .max_by_key(|(j, _)| (self.birds[*j].broods, self.birds[*j].visits));
                if let Some((j, t)) = example {
                    rows.push(self.bird_row(j, t))
                }
                let tip = if k == 0 {
                    "Plant fruit high on a branch and thickets near the trunk. Leave shelter for a nest."
                } else {
                    "Dig twice for a pool. Dig once beside it and plant reeds in the shallows."
                };
                rows.push(row(
                    if k == 0 { "set/Food" } else { "set/Water" }.into(),
                    "What to try",
                    tip,
                ))
            }
            return json!({"title":title,"detail":detail,"art":art,"earned":note.is_some(),"back":"standing","rows":rows});
        }
        let level = self.level();
        let earned = [
            "A young shore.",
            "A bird made a nest here.",
            "A family raised young here.",
            "A family returned to the tree.",
            "The roots held through a drought.",
            "A daughter tree took root.",
        ];
        if level < 5 {
            rows.push(row(
                if level == 4 {
                    "watch"
                } else if level == 3 {
                    "health"
                } else {
                    "book"
                }
                .into(),
                format!("Next · {}", TITLES[level + 1]),
                hint,
            ));
        }
        for i in 0..GIFTS.len() {
            rows.push(self.gift_row(i))
        }
        if let Some(e) = self.evenings.last() {
            rows.push(row("evenings".into(), "Last evening", e.text.clone()))
        }
        rows.extend(self.warnings());
        for i in (0..level).rev() {
            rows.push(row(String::new(), TITLES[i], earned[i]))
        }
        json!({"title":name,"detail":earned[level],"rows":rows,"back":"book"})
    }
}
