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
    pub feed: Option<usize>,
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
        if flags & BRANCH == 0 && self.record.iter().any(|(_, a)| a.tool == Tool::Grow) {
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
        if let Some(j) = read.feed {
            return self
                .feeding_hint(j, cast)
                .unwrap_or_else(|| self.idea(cast, pool));
        }
        if read.help {
            return self.idea(cast, pool);
        }
        let mut target = None;
        let mut end = None;
        let mut action = String::new();
        let tapped = |mask| flags & mask != 0;
        let text = if !tapped(BIRD) && (tool != "Watch" || !lens.is_empty()) {
            action = "set/Clear".into();
            "Tap here to watch the birds."
        } else if !tapped(BIRD) {
            let visitor = self
                .birds
                .iter()
                .enumerate()
                .filter(|(j, b)| {
                    *j < art.len()
                        && cast[*j].level != "sky"
                        && b.seat.is_some()
                        && self.frame >= b.since + 25
                        && self.frame + 30 < b.until
                })
                .min_by_key(|(_, b)| b.since);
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
            if tool != "Grow" {
                action = "Grow".into();
                "Choose Grow. A new branch gives birds a place to land."
            } else if let Some((tip, price)) = self.branch_here() {
                if self.sap < price {
                    "Let the leaves make more sap."
                } else {
                    target = Some(self.sites[BANK].wood(1000));
                    end = Some(tip);
                    "Drag from the ring along the arrow. Check the sap price."
                }
            } else {
                "Grow from a living branch into open sky."
            }
        } else if !tapped(SHADE) {
            if tool != "Watch" || lens != "Light" {
                action = "set/Light".into();
                "Sunlit leaves make sap for building. Tap here to see sunlight."
            } else if let Some(at) = shade {
                target = Some(self.point(at));
                "Tap the circled shadow to see which leaves block the sun."
            } else {
                target = Some(self.point(BANK));
                "Tap the sun on the trunk."
            }
        } else if !tapped(POOL) {
            if tool != "Dig" {
                action = "Dig".into();
                "Choose Dig. Two digs in one spot make a fishing pool."
            } else if self.sap < 5 {
                "Let sunlight refill five sap."
            } else if let Some(k) = self.dig_here() {
                target = Some(self.point(k));
                if self.sites[k].depth > 0 {
                    "Waders like shallows. Dig in the ring again for fish."
                } else {
                    "Dig in the ring below the perch. Divers need both."
                }
            } else {
                "Look for open ground beside the water."
            }
        } else if !tapped(MEAL) {
            if tool != "Watch" || lens != "Food" {
                action = "set/Food".into();
                "Tap here to find a meal. Each bird eats different food."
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
                    "Tap the circled fish to see how much food is left."
                } else if at.is_some() {
                    "Tap the circled meal."
                } else {
                    "Watch for food when the light returns."
                }
            }
        } else if !tapped(STANDING) {
            action = "standing".into();
            "Tap here to see what birds can bring. Try ? for help."
        } else {
            ""
        };
        json!({"learned":flags,"text":text,"done":text.is_empty(),"target":target,"end":end,"action":action})
    }
    // On a restored shore a spring shoot can already occupy the first tip.
    fn branch_here(&self) -> Option<((i32, i32), i32)> {
        [(230, 260), (160, 138), (-170, 143), (100, 310), (-255, 290)]
            .into_iter()
            .find_map(|(x, y)| {
                self.price(Input {
                    site: BANK,
                    tool: Tool::Grow,
                    x,
                    y,
                    at: 1000,
                })
                .ok()
                .map(|price| ((x, y), price))
            })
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
    // Advice is optional. Price edits on a copy and ask the actual visitor
    // whether the new landing would help before suggesting anyone spend sap.
    fn feeding_hint(&self, j: usize, cast: &[Trait]) -> Option<Value> {
        let f = self.birds.get(j)?.missed.as_ref()?;
        if f.why != Delay::Occupied || f.obstacle >= BANK {
            return None;
        }
        let name = &cast.get(j)?.name;
        let busy = f.obstacle;
        if let Some(i) = self.feeding_spot(j, cast, busy) {
            return Some(
                json!({"feeding":true,"text":format!("{name} can also feed here. Tap the ring to see why."),"action":format!("eyes/{j}"), "target": self.point(i)}),
            );
        }
        let mut places: Vec<_> = (0..BANK)
            .filter(|&i| {
                i != busy
                    && self.open(i)
                    && !self.sites[i].graft
                    && self.sites[i].carrier.is_none()
                    && matches!(self.sites[i].kind, Bare | Meadow | Shallows)
                    && !self
                        .birds
                        .iter()
                        .any(|b| b.home == Some(i) || b.seat == Some(i))
            })
            .collect();
        places.sort_by_key(|i| i.abs_diff(busy));
        for site in places {
            for tool in [Tool::Plant, Tool::Dig] {
                let input = Input {
                    tool,
                    site,
                    x: 0,
                    y: 0,
                    at: 1000,
                };
                if self.check(input).is_err() {
                    continue;
                }
                let mut next = self.clone();
                if next.apply(input, cast) && next.feeding_spot(j, cast, busy) == Some(site) {
                    let kind = next.sites[site].kind.offer().name.to_lowercase();
                    return Some(
                        json!({"feeding":true,"text":format!("{name} can wait. Or tap the ring to make a {}.",kind),
                        "action":format!("{tool:?}"), "target":self.point(site)}),
                    );
                }
            }
        }
        Some(
            json!({"feeding":true,"text":format!("{name} can feed here when the other bird leaves. Just wait."),"action":"set/Food","target":self.point(busy)}),
        )
    }

    fn idea(&self, cast: &[Trait], pool: Option<usize>) -> Value {
        if let Some((j, _)) = self
            .birds
            .iter()
            .enumerate()
            .filter_map(|(j, b)| Some((j, b.missed.as_ref()?)))
            .filter(|(_, f)| {
                f.why == Delay::Occupied && f.obstacle < BANK && self.frame - f.frame < DAY
            })
            .max_by_key(|(_, f)| f.frame)
        {
            if let Some(v) = self.feeding_hint(j, cast) {
                return v;
            }
        }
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
    fn a_wish_only_points_at_an_action_the_current_tool_can_take() {
        let mut w = World::new(1, &[]);
        let wish = |w: &World, learned, tool: &str| {
            w.spring(
                Reading {
                    learned,
                    tool: tool.into(),
                    ..Default::default()
                },
                &[],
                &[],
            )
        };
        assert_eq!(wish(&w, 0, "Cut")["action"], "set/Clear");
        assert!(wish(&w, BIRD, "Cut")["target"].is_null());
        let arrow = wish(&w, BIRD, "Grow");
        assert!(arrow["target"].is_array() && arrow["end"].is_array());
        w.sap = 0;
        assert!(wish(&w, BIRD, "Grow")["target"].is_null());
        assert!(wish(&w, BIRD | BRANCH | SHADE, "Dig")["target"].is_null());
        w.sap = 34;
        assert!(wish(&w, BIRD | BRANCH | SHADE, "Dig")["target"].is_array());
    }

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
