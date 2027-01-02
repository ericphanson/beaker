//! The player's reading position is separate from the record.
//! Advance on real observations or edits, regardless of order.
use super::*;

const BIRD: u32 = 1;
const BRANCH: u32 = 2;
const SHADE: u32 = 4;
const POOL: u32 = 8;
const MEAL: u32 = 16;
const STANDING: u32 = 32;

#[derive(Default, Deserialize)]
#[serde(default)]
pub struct Reading {
    pub learned: u32,
    pub tool: String,
    pub lens: String,
    pub opened: String,
    pub spot: Option<usize>,
    pub help: bool,
}
impl World {
    pub fn spring(&self, read: Reading, cast: &[Trait], art: &[Art]) -> Value {
        let mut flags = read.learned;
        let tool = read.tool.as_str();
        let lens = read.lens.as_str();
        let (page, n) = read.opened.split_once('/').unwrap_or((&read.opened, ""));
        let i = n.parse::<usize>().unwrap_or(usize::MAX);
        match page {
            "bird" if self.birds.get(i).is_some_and(|b| b.first.is_some()) => flags |= BIRD,
            "standing" => flags |= STANDING,
            _ => {}
        }
        let shade = (0..self.sites.len())
            .filter(|&j| self.open(j) && self.sites[j].light < 10)
            .min_by_key(|&j| (self.sites[j].light, j.abs_diff(CENTER)));
        let pool = (0..BANK)
            .filter(|&j| self.open(j) && self.sites[j].kind == Pool)
            .min_by_key(|&j| j.abs_diff(CENTER - 4));
        if self.record.iter().any(|(_, a)| a.tool == Tool::Grow) {
            flags |= BRANCH
        }
        if pool.is_some() {
            flags |= POOL
        }
        if let Some(j) = read.spot.filter(|&j| self.open(j)) {
            let s = self.sites[j];
            if lens == "Light" && (s.light < 10 || shade.is_none()) {
                flags |= SHADE
            }
            if lens == "Food" && s.stock > 0 && !s.kind.offer().food.is_empty() {
                flags |= MEAL
            }
        }
        if read.help {
            return self.idea(cast, pool);
        }
        let mut target = None;
        let mut end = None;
        let mut action = String::new();
        let tapped = |mask| flags & mask != 0;
        let text = if !tapped(BIRD) {
            let visitor = self
                .birds
                .iter()
                .enumerate()
                .filter(|(j, b)| *j < art.len() && b.seat.is_some() && self.frame >= b.since + 25)
                .min_by_key(|(j, b)| (cast[*j].level == "sky", b.since));
            if let Some((j, _)) = visitor {
                if let Some(p) = self.body(j, &cast[j], &art[j], 0.) {
                    target = Some((p.x as i32, (p.y + p.size * 0.33) as i32));
                }
                action = format!("bird/{j}");
                "Tap the visitor to see why it came."
            } else {
                action = "nearby".into();
                "Watch for a landing, then tap the bird."
            }
        } else if !tapped(BRANCH) {
            target = Some(self.sites[BANK].wood(1000));
            end = Some((230, 260));
            if tool == "Grow" {
                "Draw a branch along the arrow."
            } else {
                action = "Grow".into();
                "Choose Grow to make a landing."
            }
        } else if !tapped(SHADE) {
            let at = shade.unwrap_or(BANK);
            target = Some(self.point(at));
            if tool != "Watch" || lens != "Light" {
                action = "set/Light".into();
                "Tap here to follow the sunlight."
            } else if shade.is_none() {
                "Tap the sun on the trunk."
            } else {
                "Tap the shadow to see what casts it."
            }
        } else if !tapped(POOL) {
            let bank = self.dig_here();
            if let Some(k) = bank {
                target = Some(self.point(k))
            }
            if tool != "Dig" {
                action = "Dig".into();
                "Choose Dig to make a fishing pool."
            } else if self.sap < 5 {
                "Let sunlight refill five sap."
            } else if bank.is_some_and(|k| self.sites[k].depth > 0) {
                "Dig there again for deeper water."
            } else {
                "Dig in the ring below the low branch."
            }
        } else if !tapped(MEAL) {
            if tool != "Watch" || lens != "Food" {
                action = "set/Food".into();
                "Tap here to find a meal."
            } else {
                let live = |&j: &usize| {
                    self.open(j)
                        && self.sites[j].stock > 0
                        && !self.sites[j].kind.offer().food.is_empty()
                };
                let at = pool
                    .filter(live)
                    .or_else(|| (0..self.sites.len()).find(live));
                target = at.map(|j| self.point(j));
                if at.is_some() && at == pool {
                    "Tap the fish to check the pool."
                } else if at.is_some() {
                    "Tap the circled meal."
                } else {
                    "Watch for food when the light returns."
                }
            }
        } else if !tapped(STANDING) {
            action = "standing".into();
            "Tap here to see what birds can bring."
        } else {
            ""
        };
        json!({"learned":flags,"text":text,"done":text.is_empty(),"target":target,"end":end,"action":action})
    }
    fn dig_here(&self) -> Option<usize> {
        (0..BANK)
            .filter(|&j| {
                self.open(j)
                    && !self.sites[j].graft
                    && self.sites[j].carrier.is_none()
                    && !self.birds.iter().any(|b| b.home == Some(j))
                    && self
                        .price(Input {
                            site: j,
                            tool: Tool::Dig,
                            x: 0,
                            y: 0,
                            at: 1000,
                        })
                        .is_ok()
            })
            .min_by_key(|&j| (j.abs_diff(CENTER - 4), j))
    }
    fn idea(&self, cast: &[Trait], pool: Option<usize>) -> Value {
        let line = |text: &str, action: &str, place: Option<usize>| json!({"text":text,"action":action,"target":place.map(|j|self.point(j))});
        if self.sap < 5 {
            return line(
                "Low sap. Check the sun above the leaves.",
                "set/Light",
                None,
            );
        }
        if self.water < 18 && pool.is_some() {
            if let Some(i) = (0..BANK).find(|&i| {
                self.open(i)
                    && self.sites[i].kind == Shallows
                    && self.adjacent_pool(i)
                    && self
                        .check(Input {
                            tool: Tool::Plant,
                            site: i,
                            x: 0,
                            y: 0,
                            at: 1000,
                        })
                        .is_ok()
            }) {
                return line(
                    "The roots are thirsty. Plant reeds beside the pool.",
                    "Plant",
                    Some(i),
                );
            }
        }
        if pool.is_none() {
            if let Some(j) = self.dig_here() {
                return line(
                    "Dig a pool below this low perch for divers.",
                    "Dig",
                    Some(j),
                );
            }
        }
        if let Some((j, f)) = self
            .birds
            .iter()
            .enumerate()
            .filter_map(|(j, b)| Some((j, b.missed.as_ref()?)))
            .filter(|(_, f)| self.frame - f.frame < DAY && self.open(f.obstacle))
            .max_by_key(|(_, f)| f.frame)
        {
            return line(&f.cause(cast), &format!("trace/{j}"), Some(f.obstacle));
        }
        line(self.rank().1, "standing", None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_reader_can_discover_the_pool_and_its_fish_before_the_first_bird() {
        let mut w = World::new(1, &[]);
        for _ in 0..2 {
            assert!(w.apply(
                Input {
                    site: CENTER - 4,
                    tool: Tool::Dig,
                    x: 0,
                    y: 0,
                    at: 1000
                },
                &[]
            ))
        }
        let before = w.clone();
        let r = w.spring(
            Reading {
                spot: Some(CENTER - 4),
                lens: "Food".into(),
                ..Default::default()
            },
            &[],
            &[],
        );
        let learned = r["learned"].as_u64().unwrap() as u32;
        assert_eq!(learned & (POOL | MEAL), POOL | MEAL);
        assert!(r["text"].as_str().unwrap().contains("bird"));
        let suggestion = w.spring(
            Reading {
                help: true,
                ..Default::default()
            },
            &[],
            &[],
        );
        assert!(suggestion["text"].is_string());
        assert_eq!(w, before)
    }
}
