//! An empty winter and thirsty roots can earn new relationships. They
//! follow feeding visits, never a click in the book or a purchase.
use super::*;
use Kind::*;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Gifts {
    pub hunger: u32,
    pub dry: u32,
    pub ivy: Option<Note>,
    pub marsh: Option<Note>,
    pub reserve: i32,
    pub saved_day: bool,
    pub wilted: bool,
    pub gardens_drink: u32,
    pub spread: u32,
    pub released: u32,
    #[cfg(test)]
    #[serde(skip)]
    pub blocked: u8,
}

impl World {
    pub(crate) fn adjacent_pool(&self, i: usize) -> bool {
        i < BANK
            && [i.saturating_sub(1), (i + 1).min(BANK - 1)]
                .into_iter()
                .any(|k| self.open(k) && self.sites[k].kind == Pool)
    }
    pub fn vine_count(&self) -> i32 {
        self.sites.iter().filter(|s| s.ivy).count() as i32
    }
    pub fn beds(&self) -> i32 {
        self.sites[..BANK].iter().filter(|s| s.marsh).count() as i32
    }
    pub fn gift(&self) -> Option<&Note> {
        [&self.gifts.ivy, &self.gifts.marsh]
            .into_iter()
            .flatten()
            .max_by_key(|n| n.frame)
    }
    fn enabled(&self, _bit: u8) -> bool {
        #[cfg(test)]
        if self.gifts.blocked & _bit != 0 {
            return false;
        }
        self.abilities()
    }
    pub(crate) fn carry(&mut self, j: usize, food: usize, meal: &str, t: &Trait) {
        if meal == "fruit"
            && self.gifts.hunger >= 4
            && self.enabled(1)
            && self.birds[j].family.is_some_and(|y| y < self.year())
        {
            if self.gifts.ivy.is_none() {
                self.milestone(
                    Some(j),
                    Some(food),
                    format!(
                        "The {} family brought ivy. Berries can last all winter.",
                        self.family_name(j)
                    ),
                );
                self.gifts.ivy = self.notes.last().cloned();
            }
            self.sites[food].ivy = true;
        }
        if food >= BANK
            || self.gifts.dry < 3
            || !self.enabled(2)
            || !matches!(self.sites[food].kind, Reeds | Shallows | Pool)
        {
            return;
        }
        let at = (food.saturating_sub(1)..=(food + 1).min(BANK - 1))
            .find(|&k| self.sites[k].kind == Reeds && self.adjacent_pool(k));
        if let Some(i) = at {
            if self.gifts.marsh.is_none() {
                self.milestone(
                    Some(j),
                    Some(i),
                    format!(
                        "The {} seeded a rain garden. The reeds will store water.",
                        t.in_sentence()
                    ),
                );
                self.gifts.marsh = self.notes.last().cloned();
            }
            self.sites[i].marsh = true;
        }
    }

    pub(crate) fn tend_gifts(&mut self) {
        if self.gifts.ivy.is_some() {
            for s in &mut self.sites {
                if !matches!(s.kind, Thicket | Berries) {
                    s.ivy = false
                }
            }
        }
        if self.gifts.marsh.is_none() {
            return;
        }
        for i in 0..BANK {
            // Roots remain in the mud at low tide. Filling the basin or
            // clearing the bed removes them, including its share of storage.
            let basin = [i.saturating_sub(1), (i + 1).min(BANK - 1)]
                .into_iter()
                .any(|k| self.open(k) && (self.sites[k].kind == Pool || self.sites[k].y < -36));
            if self.sites[i].marsh && !basin {
                self.sites[i].marsh = false;
            }
        }
        self.gifts.reserve = self.gifts.reserve.min(self.beds() * 48);
    }

    pub(crate) fn rain_garden(&mut self) {
        if self.gifts.marsh.is_none() {
            return;
        }
        let mut edges = [false; BANK];
        for (i, s) in self.sites.iter().enumerate().take(BANK) {
            if s.marsh {
                for (j, edge) in edges
                    .iter_mut()
                    .enumerate()
                    .skip(i.saturating_sub(2))
                    .take(5)
                {
                    if self.open(j) && self.sites[j].kind == Shallows && j.abs_diff(i) <= 2 {
                        *edge = true
                    }
                }
            }
        }
        for (i, edge) in edges.iter().enumerate() {
            if *edge && self.sites[i].sprouts < 3 {
                self.sites[i].sprouts = 4;
                self.gifts.spread += 1;
            }
        }
    }
    pub(crate) fn water_roots(&mut self, gain: i32, loss: i32) {
        let vines = if self.season() == 3 {
            self.vine_count()
        } else {
            0
        };
        let drink = (vines + 1) / 2;
        self.gifts.gardens_drink += drink as u32;
        // Root mats intercept fresh runoff as well as root-store overflow.
        // Count water once on delivery to the tree.
        let previous = self.rain.spill;
        let release = (24 + loss + drink - self.water - gain).clamp(0, self.gifts.reserve.min(12));
        self.gifts.released += release as u32;
        self.gifts.reserve -= release;
        self.rain
            .exchange(&mut self.water, gain + release, loss + drink, 60);
        if self.gifts.marsh.is_some() {
            let catch = match self.weather {
                Weather::Rain | Weather::Storm => 5 * self.beds(),
                Weather::Drought | Weather::Frost => 0,
                // On an ordinary day the deep pool also seeps into the bed.
                _ => {
                    2 * (0..BANK)
                        .filter(|&i| self.sites[i].marsh && self.adjacent_pool(i))
                        .count() as i32
                }
            };
            self.gifts.reserve =
                (self.gifts.reserve + self.rain.spill - previous + catch).min(48 * self.beds());
        }
        if self.water < 18 {
            self.gifts.dry += 1;
            if self.gifts.dry == 1 && self.abilities() {
                self.study(
                    15,
                    None,
                    None,
                    "The roots are thirsty. Leave reeds beside a pool for wetland birds.",
                );
            }
        }
        if self.season() == 3
            && self
                .sites
                .iter()
                .any(|s| matches!(s.kind, Thicket | Berries))
            && !self
                .sites
                .iter()
                .any(|s| matches!(s.kind, Thicket | Berries) && s.stock > 0)
        {
            self.gifts.hunger += 1;
            if self.gifts.hunger == 1 && self.abilities() {
                self.study(
                    14,
                    None,
                    None,
                    "The last berries are gone. A returning family could bring winter ivy.",
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cast() -> Vec<Trait> {
        crate::tests::cast()
    }
    #[test]
    fn only_a_later_fruit_visit_can_grow_ivy() {
        let cast = cast();
        let Some((j, t)) = cast.iter().enumerate().find(|(_, t)| t.eats("fruit")) else {
            return;
        };
        let mut w = World::new(8, &cast);
        let i = BANK + 1;
        w.sites[i].graft = true;
        w.fields();
        w.carry(j, i, "fruit", t);
        assert!(w.gifts.ivy.is_none());
        w.gifts.hunger = 5;
        w.birds[j].family = Some(w.year());
        w.carry(j, i, "fruit", t);
        assert!(w.gifts.ivy.is_none());
        w.frame += YEAR;
        w.carry(j, i, "fruit", t);
        assert!(w.sites[i].ivy);
        let at = w.gifts.ivy.as_ref().unwrap().frame;
        w.frame += DAY;
        w.carry(j, i, "fruit", t);
        assert_eq!(w.gifts.ivy.as_ref().unwrap().frame, at);
        w.break_at(i, &cast);
        w.fields();
        assert_eq!(w.vine_count(), 0);
    }
    #[test]
    fn a_reed_bed_only_returns_what_it_collected() {
        let mut w = World::new(1, &[]);
        let i = CENTER - 3;
        w.sites[i].y = -30;
        w.sites[i].sprouts = 4;
        w.sites[i - 1].y = -60;
        w.fields();
        w.gifts.marsh = Some(Note {
            frame: 0,
            site: Some(i),
            bird: None,
            text: String::new(),
        });
        w.sites[i].marsh = true;
        w.weather = Weather::Frost;
        w.water_roots(50, 0);
        let reserve = w.gifts.reserve;
        assert_eq!(reserve, w.rain.spill);
        for _ in 0..15 {
            w.water_roots(0, 8);
        }
        assert_eq!(w.gifts.released as i32, reserve);
        assert_eq!(w.gifts.reserve, 0);
        w.sites[i - 1].y = 5;
        w.fields();
        assert_eq!(w.beds(), 0);
    }
}
