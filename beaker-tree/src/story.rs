//! Remember a missed journey even if the wood is later cut away.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Delay {
    Weak,
    Occupied,
    Crowded,
    Narrow,
    Sight,
    Delivery,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Flight {
    pub frame: u32,
    pub from: (i32, i32),
    pub to: (i32, i32),
    pub hit: (i32, i32),
    pub obstacle: usize,
    pub why: Delay,
    pub kind: Kind,
    pub planted: u32,
    pub blocker: Option<usize>,
}
impl Flight {
    pub fn cause(&self, cast: &[Trait]) -> String {
        let place = self.kind.offer().name.to_lowercase();
        let who = self
            .blocker
            .map(|j| format!("The {}", cast[j].in_sentence()))
            .unwrap_or("Another bird".into());
        match self.why {
            Delay::Weak if matches!(self.kind, Kind::Snag | Kind::Berries) => {
                "Too weak. Grow a fork on plain living wood.".into()
            }
            Delay::Weak => "Too thin. Grow more branches beyond this fork.".into(),
            Delay::Occupied if self.obstacle < BANK => {
                format!("{who} got there first. They can take turns. Tap ? for another spot.")
            }
            Delay::Occupied => format!("{who} took the perch. Grow another nearby."),
            Delay::Crowded => format!("{who} flew too close. Space landings farther apart."),
            Delay::Narrow => format!("Tight by the {place}. Thin the leaves on one side."),
            Delay::Sight => format!("The {place} hid the food. Grow a perch to one side."),
            Delay::Delivery => {
                format!("The {place} blocked the way home. Clear a path to the nest.")
            }
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Totals {
    seen: u32,
    raised: u32,
    lost: u32,
    missed: u32,
    damage: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ring {
    #[serde(default)]
    pub plate: Option<Plate>,
    pub year: u32,
    pub new: u32,
    pub raised: u32,
    pub lost: u32,
    pub limbs: u32,
    pub broken: u32,
    pub misses: u32,
    pub sap: i32,
}

impl World {
    pub(crate) fn failed_flight(
        &mut self,
        j: usize,
        seat: usize,
        goal: usize,
        obstacle: usize,
        delivery: bool,
    ) {
        let s = &self.sites[obstacle];
        let blocker = self.birds.iter().position(|b| b.seat == Some(obstacle));
        let p = self.point(seat);
        let why = if delivery {
            Delay::Delivery
        } else if blocker.is_some() && seat == obstacle {
            Delay::Occupied
        } else if blocker.is_some() {
            Delay::Crowded
        } else if seat == obstacle {
            Delay::Narrow
        } else {
            Delay::Sight
        };
        let lane = matches!(why, Delay::Occupied | Delay::Crowded | Delay::Narrow);
        let from = if lane {
            (p.0 + if p.0 > 0 { 315 } else { -315 }, p.1 + 124)
        } else {
            p
        };
        let to = if lane { p } else { self.point(goal) };
        let hit = if lane {
            self.point(obstacle)
        } else {
            (s.shade_x, s.shade_y)
        };
        self.birds[j].missed = Some(Flight {
            frame: self.frame,
            from,
            to,
            hit,
            why,
            obstacle,
            blocker,
            kind: s.kind,
            planted: s.planted,
        });
    }
    fn totals(&self) -> Totals {
        Totals {
            seen: self.seen,
            raised: self.trees,
            lost: self.failed,
            missed: self.birds.iter().map(|b| b.misses).sum(),
            damage: self.damage,
        }
    }
    pub fn ring(&self) -> Ring {
        let n = self.totals();
        let p = &self.totals;
        Ring {
            plate: self.plate.clone(),
            year: self.year(),
            new: n.seen - p.seen,
            raised: n.raised - p.raised,
            lost: n.lost - p.lost,
            limbs: self.limb_count() as u32,
            broken: n.damage - p.damage,
            misses: n.missed - p.missed,
            sap: self.sap,
        }
    }
    pub(crate) fn finish_year(&mut self) {
        let mut r = self.ring();
        r.year -= 1;
        if self.rings.len() >= 64 {
            self.rings.remove(0);
        }
        self.rings.push(r);
        self.plate = None;
        self.totals = self.totals()
    }
    // A meal can change a future approach. Carry one seed to the next landing,
    // where it may fall onto open, moist ground outside a recently cleared patch.
    pub(crate) fn scatter(&mut self, j: usize, i: usize, meal: &str) {
        let drop = self.birds[j].seed;
        self.birds[j].seed = meal == "fruit";
        if !drop || i < BANK {
            return;
        }
        let k = self.ground(self.point(i).0);
        if !self.legacy()
            && k.abs_diff(CENTER) >= 6
            && self.open(k)
            && self.sites[BANK + 1..].iter().all(|s| !s.trunk)
        {
            let s = &mut self.sites[k];
            if s.carrier.is_none()
                && s.depth <= 0
                && s.wet >= 4
                && s.light >= 4
                && !matches!(s.kind, Kind::Log | Kind::Bank)
                && (s.cleared == 0 || self.frame.saturating_sub(s.cleared) > YEAR)
            {
                s.carrier = Some(j);
                s.growth = 0;
                self.study(
                    13,
                    Some(j),
                    Some(k),
                    "A seed fell far from the trunk. Leave it light and dry ground.",
                );
            }
        }
        let s = &mut self.sites[k];
        if s.wet >= 4
            && s.depth <= 0
            && matches!(s.kind, Kind::Bare | Kind::Meadow)
            && (s.cleared == 0 || self.frame.saturating_sub(s.cleared) > DAY)
        {
            s.sprouts = (s.sprouts + 1).min(5);
            if s.sprouts == 4 {
                self.study(
                    9,
                    Some(j),
                    Some(k),
                    "Fruit eaters planted a thicket below their next perch.",
                );
            }
        }
    }
}
