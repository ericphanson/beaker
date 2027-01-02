//! What the margins say, independent of the GUI.
use super::*;
use serde_json::{json, Value};

const SEASONS: [&str; 4] = ["Spring", "Summer", "Fall", "Winter"];
pub fn date(frame: u32) -> String {
    format!(
        "{} · Year {}",
        SEASONS[(frame / (2 * DAY) % 4) as usize],
        frame / YEAR + 1
    )
}
impl World {
    pub(crate) fn place(&self, i: usize) -> String {
        let s = &self.sites[i];
        if s.trunk {
            return "the trunk".into();
        }
        if i == CENTER {
            return "the roots".into();
        }
        if i < BANK {
            return format!(
                "the {} on the {} bank",
                s.kind.offer().name.to_lowercase(),
                if i < CENTER { "west" } else { "east" }
            );
        }
        let height = if s.y < 310 {
            "low"
        } else if s.y < 700 {
            "middle"
        } else {
            "high"
        };
        format!(
            "the {height} {} on the {}",
            if s.kind == Kind::Snag {
                "snag"
            } else {
                "branch"
            },
            if s.x < 0 { "left" } else { "right" }
        )
    }
}
fn nest(n: &str) -> &'static str {
    match n {
        "hole" => "a small hollow",
        "largeHole" => "a deep hollow",
        "platform" => "an open fork",
        "ground" => "a meadow or shallows",
        "burrow" => "a steep bank",
        "reed" => "reeds",
        _ => "a thicket or thick cover",
    }
}
pub(crate) fn food(f: &str) -> &str {
    match f {
        "mud" => "water insects",
        "bugs" => "insects",
        "prey" => "small prey",
        "greens" => "tender shoots",
        _ => f,
    }
}
pub(crate) fn need(t: &Trait) -> &'static str {
    match t.guild.as_str() {
        "dive" if t.mass >= 100 => "Keep a low fishing perch above a pool and a steep bank.",
        "dive" => "Put a pool and a fishing perch close together.",
        "climb" => "Leave dead wood standing for beetles.",
        "hunt" if t.night => "Leave a hollow by a meadow to widen over three years.",
        "hunt" if t.eats("fish") => "Keep a pool under a high open fork.",
        "hunt" => "Grow a high open fork above a meadow.",
        "fly" => "Leave reeds for midges.",
        "wade" if t.social >= 4 => {
            "Keep reeds and shallow water near a deep pool. Leave a clear approach."
        }
        "wade" if t.mass >= 800 => "Make shallows beside a deep pool. Keep the approach clear.",
        "wade" => "Leave an open edge at the water.",
        "walk" if t.eats("greens") => "Leave grass and reeds for night visitors.",
        "walk" => "Try a meadow, fallen log or thicket.",
        _ if t.mass > 2000 && t.level == "low" => "Leave a broad low fork near water.",
        _ if t.mass > 2000 => "Keep a meadow under a high fork.",
        _ if t.nest == "reed" => "Let reeds grow for insects and seeds.",
        _ if t.level == "high" => "Plant fruit on a strong limb high in the crown.",
        _ if t.eats("fruit") => "Plant fruit above the lowest branch.",
        _ => "Grow a leaf fan for seeds.",
    }
}
pub(crate) fn counted(n: u32, noun: &str) -> String {
    format!("{n} {noun}{}", if n == 1 { "" } else { "s" })
}
pub(crate) fn row(key: String, title: impl Into<String>, detail: impl Into<String>) -> Value {
    json!({"key":key,"title":title.into(),"detail":detail.into()})
}
impl World {
    fn note_row(&self, n: &Note) -> Value {
        let site = n.site.filter(|&i| {
            self.open(i) && {
                let s = self.sites[i];
                // A freed wood index may have become a different branch.
                (i < BANK || s.planted <= n.frame)
                    && (n.bird.is_none() || s.carrier == n.bird || s.hole > 0)
            }
        });
        let key = site
            .map(|i| format!("site/{i}"))
            .or_else(|| n.bird.map(|j| format!("bird/{j}")))
            .unwrap_or_default();
        row(key, &n.text, date(n.frame))
    }
    fn place_row(&self, i: usize, cast: &[Trait]) -> Value {
        let s = self.sites[i];
        let title = if s.trunk && i != BANK {
            "Daughter tree".into()
        } else if let Some(j) = s.carrier {
            format!("Sapling from the {}", cast[j].in_sentence())
        } else if s.hole == 1 {
            "Widening hollow".into()
        } else if s.hole == 2 {
            "Deep hollow".into()
        } else {
            s.kind.offer().name.to_owned()
        };
        let detail = if let Some(at) = s.deep_at() {
            format!("{} · {}", self.place(i), date(at))
        } else if s.carrier.is_some() && i < BANK {
            let state = if self.sapling(i) {
                "Ready for Plant".into()
            } else if s.depth > 0 {
                "Flooded. Wait for the water to fall.".into()
            } else if s.light < 4 {
                "Shaded. Thin the leaves above.".into()
            } else {
                format!("{} of 8 seasons", s.growth / 36)
            };
            format!("{} · {state}", self.place(i))
        } else {
            self.place(i)
        };
        let mut r = row(format!("site/{i}"), title, detail);
        r["plate"] = json!(s.kind);
        r
    }
    pub(crate) fn bird_row(&self, j: usize, t: &Trait) -> Value {
        let b = &self.birds[j];
        let detail = if let Some(i) = b.seat {
            format!("{} · {}", self.place(i), self.reason(j))
        } else if b.first.is_some() {
            format!(
                "{} · {}",
                counted(b.visits, "visit"),
                counted(b.broods, "brood")
            )
        } else {
            need(t).into()
        };
        let name = if b.family.is_some() {
            format!("{} · {} family", t.name, self.family_name(j))
        } else {
            t.name.clone()
        };
        let mut r = row(format!("bird/{j}"), name, detail);
        r["bird"] = json!(j);
        r["night"] = json!(t.night);
        if t.song.is_some() {
            r["song"] = json!(t.song.as_deref());
        }
        r["seen"] = json!(b.first.is_some());
        r
    }
    fn reason(&self, j: usize) -> String {
        let b = &self.birds[j];
        match b.reason {
            Reason::Queue => "Waiting to land. Leave another spot nearby.".into(),
            Reason::Away => "Away from the tree.".into(),
            Reason::Crowded => "No free landing. Leave a second spot.".into(),
            Reason::Lost => "My nesting place is gone. Protect the next nest until fall.".into(),
            Reason::Sleep => "I’m resting near my nest.".into(),
            Reason::Diverted => "I found another landing.".into(),
            Reason::Brood => "I’m taking food back to the nest.".into(),
            Reason::Feed => {
                if b.seat != b.source {
                    format!("I can see {} from here.", food(&b.fed))
                } else {
                    format!("I found {} here.", food(&b.fed))
                }
            }
        }
    }
    pub fn summary(&self, cast: &[Trait]) -> Value {
        let present: Vec<_> = self
            .birds
            .iter()
            .enumerate()
            .filter(|(_, b)| b.seat.is_some())
            .map(|(j, _)| {
                let mut r = self.bird_row(j, &cast[j]);
                if let Some(h) = self.happiness(j, cast) {
                    r["happiness"] = json!(h.score);
                }
                r
            })
            .collect();
        let latest = self
            .milestones
            .last()
            .filter(|n| self.frame - n.frame < 4 * PULSE)
            .or_else(|| self.notes.last())
            .map(|n| n.text.as_str())
            .unwrap_or("The first visitors are on their way.");
        let rewind = self.record.last().and_then(|&(at, _)| {
            (self.frame - at >= DAY).then(|| {
                format!(
                    "Undo will take you back to {} and lose all the days since. Go back?",
                    date(at)
                )
            })
        });
        let evening = self
            .evenings
            .last()
            .map(|e| json!({"frame":e.frame,"text":e.text,"priority":!e.newcomers.is_empty() || !e.losses.is_empty()}));
        let plate=self.rings.last().map(|r|json!({"frame":r.year*YEAR,"text":format!("A new plate from year {} is in the field book.",r.year)}));
        let gift=self.gift().map(|n|json!({"frame":n.frame,"site":n.site,"text":n.text,"key":if Some(n)==self.gifts.ivy.as_ref() {"gift/0"}else{"gift/1"}}));
        json!({"dead":self.dead(),"health":self.health(),"gift":gift,"evening":evening,"plate":plate,"date":date(self.frame),"rewind":rewind,"hour":self.hour(),"day":self.frame/DAY%2+1,"season":self.season(),"weather":self.weather,
     "sap":self.sap,"water":self.water,"changes":self.record.len(),"net":self.net,"present":present,"seen":self.seen,"frame":self.frame,"latest":latest,"rank":self.rank(),"trees":self.trees})
    }
    pub fn panel(&self, key: &str, cast: &[Trait]) -> Value {
        let (kind, n) = key.split_once('/').unwrap_or((key, ""));
        let i = n.parse::<usize>().unwrap_or(usize::MAX);
        let mut rows = vec![];
        let detail: String;
        let mut back = "";
        let mut bird = None;
        if kind == "mood" {
            if let Some(h) = self.happiness(i, cast) {
                return self.feelings_page(i, cast, h);
            }
        }
        let title = match kind {
            "happiness" => return self.visitors(cast),
            "standing" | "gift" => return self.standing_page(kind, i, cast),
            "bird" if i < cast.len() => {
                back = "book";
                bird = Some(i);
                let t = &cast[i];
                let b = &self.birds[i];
                detail = t.latin.clone();
                if let Some(h) = self.happiness(i, cast) {
                    rows.push(h.summary(i))
                }
                rows.push(row(
                    format!("eyes/{i}"),
                    "Through this bird’s eyes",
                    "Look for a landing, food and a nest site.",
                ));
                if let Some(year) = b.family {
                    let name = self.family_name(i);
                    let story = if let Some(frame) = b.returned.filter(|f| f / YEAR + 1 > year) {
                        format!("First brood in year {year}. Back in {}.", date(frame))
                    } else {
                        format!("First brood in year {year}. Look for them next spring.")
                    };
                    rows.push(row(String::new(), format!("The {name} family"), story));
                }
                if b.first.is_some() {
                    rows.push(row(
                        String::new(),
                        self.reason(i),
                        format!(
                            "{} · {} · {}",
                            counted(b.visits, "visit"),
                            counted(b.returns, "return"),
                            counted(b.broods, "brood")
                        ),
                    ));
                }
                if let Some(f) = &b.missed {
                    if f.why == Delay::Occupied && f.obstacle < BANK {
                        rows.push(row(
                            format!("feed/{i}"),
                            "Find a feeding spot",
                            "The birds can take turns. Tap to see where else this bird could feed.",
                        ));
                    }
                    rows.push(row(
                        format!("trace/{i}"),
                        "Trace the last missed flight",
                        format!("{} · {}", f.cause(cast), date(f.frame)),
                    ));
                }
                if b.broods > 0 {
                    rows.push(row(
                        String::new(),
                        format!("Best run of successful nests · {}", b.record_streak),
                        format!("{} in a row at present.", b.streak),
                    ));
                }
                rows.push(row(
                    String::new(),
                    if t.night {
                        "Night visitor"
                    } else if t.migrant > 0 {
                        "Seasonal visitor"
                    } else {
                        "Day visitor"
                    },
                    need(t),
                ));
                rows.push(row(
                    String::new(),
                    format!(
                        "{} g · {}",
                        t.mass,
                        t.food
                            .iter()
                            .map(|x| food(x))
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                    format!("Nests in {}.", nest(&t.nest)),
                ));
                if let Some(h) = b.home {
                    rows.push(row(
                        format!("site/{h}"),
                        "Nest",
                        format!(
                            "{} · {} meals delivered, {} needed",
                            self.place(h),
                            b.meals,
                            self.need(h, t)
                        ),
                    ))
                }
                if let Some(p) = b.seat.or(b.last) {
                    rows.push(row(format!("site/{p}"), "Last landing", self.place(p)))
                }
                if let Some(f) = b.first {
                    rows.push(row(
                        String::new(),
                        format!("First seen in {}", date(f)),
                        format!("{} missed landings · {} detours", b.misses, b.detours),
                    ))
                }
                t.name.clone()
            }
            "trace" if i < cast.len() && self.birds[i].missed.is_some() => {
                let f = self.birds[i].missed.as_ref().unwrap();
                detail = f.cause(cast);
                back = "book";
                cast[i].name.clone()
            }
            "site" if self.open(i) => {
                back = "grow";
                let s = self.sites[i];
                let kind = if s.trunk {
                    "Trunk"
                } else {
                    s.kind.offer().name
                };
                detail = format!("{} · {} sap available", self.place(i), self.sap);
                if s.kind != Kind::Empty {
                    rows.push(row(
                        String::new(),
                        format!(
                            "Light {} · Flight room {} / 10",
                            self.light(i),
                            self.lane(i)
                        ),
                        format!(
                            "{} meals left · {} waits · {} wear",
                            s.stock, s.queue, s.wear
                        ),
                    ));
                    for (j, b) in self.birds.iter().enumerate() {
                        if b.home == Some(i) || b.seat == Some(i) {
                            rows.push(self.bird_row(j, &cast[j]))
                        }
                    }
                }

                if s.ivy || s.marsh {
                    rows.push(self.gift_row(usize::from(s.marsh)))
                }
                if let Some(year) = s.scar {
                    rows.push(row(
                        String::new(),
                        format!("Broken in year {year}"),
                        format!("{} from a climber.", counted(s.drills as u32, "visit")),
                    ));
                }
                if let Some(j) = s.carrier {
                    let hint = if s.trunk {
                        "This is the daughter tree.".into()
                    } else if self.sites[BANK + 1..].iter().any(|s| s.trunk) {
                        "This sapling will stay in the understory.".into()
                    } else if self.sapling(i) {
                        "Tap Plant here to raise the second tree.".into()
                    } else if s.depth > 0 {
                        "Wait for the water to fall. Raising this bank would uproot the seedling."
                            .into()
                    } else if s.light < 4 {
                        "Too dark to grow. Thin the leaves above.".into()
                    } else {
                        format!("{} of 8 growing seasons in the light. Plant can raise one from year 24.",s.growth/36)
                    };
                    rows.push(row(
                        format!("bird/{j}"),
                        format!("The {} dropped this seed.", cast[j].in_sentence()),
                        hint,
                    ))
                }
                if let Some(at) = s.deep_at() {
                    rows.push(row(
                        String::new(),
                        "The hollow is widening",
                        format!("A larger bird could move in around {}.", date(at)),
                    ))
                }
                rows.push(row(
                    String::new(),
                    if s.trunk {
                        "The trunk holds the crown. Grow from any height."
                    } else {
                        s.kind.offer().text
                    },
                    format!("Cover {} · Noise {} · Moisture {}", s.cover, s.noise, s.wet),
                ));
                if i >= BANK {
                    if self.bud().is_some_and(|bud| bud.parent == Some(i)) {
                        rows.push(row(
                            String::new(),
                            "A bud for next spring",
                            "Surplus sap will feed a side shoot here if the space stays open.",
                        ))
                    }
                    rows.push(row(
                        String::new(),
                        format!("{} of growth", counted(s.age / 48, "year")),
                        format!("{} units of load on {} units of wood.", s.load, s.thick),
                    ))
                }
                if s.hole == 2 {
                    "Deep hollow"
                } else if s.hole == 1 {
                    "Hollow"
                } else {
                    kind
                }
                .into()
            }
            "watch" | "grow" => {
                let watch = kind == "watch";
                if watch {
                    back = "book"
                }
                detail = if watch {
                    "Follow a seedling or a widening hollow.".into()
                } else {
                    self.rank().1.into()
                };
                if watch {
                    if let Some(i) = self.bud().and_then(|b| b.parent) {
                        rows.push(row(
                            format!("site/{i}"),
                            "A bud for next spring",
                            self.place(i),
                        ))
                    }
                }
                for j in (BANK..self.sites.len())
                    .chain(0..BANK)
                    .filter(|&j| self.open(j))
                {
                    let s = self.sites[j];
                    if !watch || s.hole > 0 || s.carrier.is_some() || s.trunk && j != BANK {
                        rows.push(self.place_row(j, cast));
                    }
                }
                if rows.is_empty() {
                    rows.push(row(String::new(),"Leave dead wood standing.","Climbers can open a hollow. A fruit eater can leave a seed under a distant perch."))
                }
                if watch {
                    "Places to watch".into()
                } else {
                    "Places".into()
                }
            }
            "nearby" => {
                detail = "Tap a visitor to find its landing.".into();
                back = "book";
                for (j, t) in cast.iter().enumerate() {
                    if self.birds[j].seat.is_some() {
                        rows.push(self.bird_row(j, t))
                    }
                }
                "Here now".into()
            }
            "book" => {
                detail = format!(
                    "{} of {} seen · {} species raised young",
                    self.seen,
                    cast.len(),
                    self.families
                );
                rows.push(self.progress_row());
                rows.push(row(
                    "happiness".into(),
                    "Happiness",
                    "See who needs help and what you can change.",
                ));
                if self.morning.is_some() {
                    rows.push(row(
                        "review/0".into(),
                        "Dawn watch",
                        "See the visit from this morning.",
                    ))
                }
                rows.push(row(
                    "nearby".into(),
                    "Here now",
                    format!(
                        "{} at the tree",
                        counted(
                            self.birds.iter().filter(|b| b.seat.is_some()).count() as u32,
                            "bird"
                        )
                    ),
                ));
                rows.push(row(
                    "journal".into(),
                    "Journal",
                    "Who came and who turned back.",
                ));
                rows.push(row(
                    "rings".into(),
                    "Growth rings and plates",
                    if self.rings.is_empty() {
                        "The first plate will be ready next spring.".into()
                    } else {
                        format!("Replay a visit from year {}.", self.year() - 1)
                    },
                ));
                rows.push(row(
                    "watch".into(),
                    "Places to watch",
                    "Buds, hollows and saplings.",
                ));
                rows.push(row(
                    "studies".into(),
                    "Field notes",
                    format!("{} connections found", self.discoveries.len()),
                ));
                for seen in [true, false] {
                    for (j, t) in cast.iter().enumerate() {
                        if self.birds[j].first.is_some() == seen {
                            rows.push(self.bird_row(j, t))
                        }
                    }
                }
                "Field book".to_string()
            }
            "events" => {
                back = "journal";
                detail = "Firsts, changes in the tree and families that raised young.".into();
                for n in self.milestones.iter().rev() {
                    rows.push(self.note_row(n))
                }
                "Milestones".into()
            }
            "rings" => {
                back = "book";
                detail = format!(
                    "{} · {} species have nested successfully.",
                    self.rank().0,
                    self.families
                );
                for r in std::iter::once(&self.ring()).chain(self.rings.iter().rev()) {
                    let plate = r.plate.as_ref().filter(|_| r.year < self.year());
                    let mut entry = row(
                        if plate.is_some() {
                            format!("review/{}", r.year)
                        } else {
                            String::new()
                        },
                        format!(
                            "Year {} · {} · {} new species",
                            r.year,
                            counted(r.raised, "brood"),
                            r.new
                        ),
                        format!(
                            "{}{} limbs · {} broken · {} nests lost · {} missed flights",
                            plate.map(|p| format!("{} ", p.story)).unwrap_or_default(),
                            r.limbs,
                            r.broken,
                            r.lost,
                            r.misses
                        ),
                    );
                    if let Some(j) = plate.and_then(|p| p.bird) {
                        entry["bird"] = json!(j);
                        entry["seen"] = json!(true);
                    }
                    rows.push(entry)
                }
                "Growth rings".into()
            }
            "studies" => {
                back = "book";
                detail = "One entry for each connection you discover.".into();
                for n in self.discoveries.iter().rev() {
                    rows.push(self.note_row(n))
                }
                if rows.is_empty() {
                    rows.push(row(
                        String::new(),
                        "Look below a low perch.",
                        "Dig twice in the same spot. A clear view of fish can bring a diver.",
                    ));
                }
                "Field notes".into()
            }
            "evenings" | "flock" | "stayed" | "raised" | "losses" | "turned" | "archive" => {
                return self.report_page(kind, i, cast)
            }
            "journal" => {
                if let Some(e) = self.evenings.last() {
                    rows.push(row("evenings".into(), "Evenings", e.text.clone()))
                }
                rows.push(row(
                    "events".into(),
                    "Milestones",
                    self.milestones
                        .last()
                        .map(|n| n.text.as_str())
                        .unwrap_or("The first year has begun."),
                ));
                back = "book";
                detail = format!("{} broods · {} nests lost", self.trees, self.failed);
                rows.extend(
                    self.birds
                        .iter()
                        .enumerate()
                        .filter(|(_, b)| b.wait > 0)
                        .map(|(j, b)| {
                            row(
                                format!("bird/{j}"),
                                &cast[j].name,
                                b.missed.as_ref().map(|f| f.cause(cast)).unwrap_or_else(|| {
                                    format!(
                                        "Waiting for {}. Leave a second landing.",
                                        self.place(b.target.unwrap_or(CENTER))
                                    )
                                }),
                            )
                        }),
                );
                for n in self.notes.iter().rev() {
                    rows.push(self.note_row(n))
                }
                "Journal".to_string()
            }
            _ => {
                detail = self.rank().1.into();
                rows.push(self.progress_row());
                rows.extend(self.warnings());
                rows.push(row(
                    String::new(),
                    format!(
                        "Sap {}/{} · Water {}/60",
                        self.sap,
                        self.capacity(),
                        self.water
                    ),
                    format!("Last change {:+} sap. Sunlit leaves feed the roots. Keep a reserve for winter.",self.net),
                ));
                rows.push(row(
                    String::new(),
                    format!("Soil {} · Pests {}", self.soil, self.pests),
                    "Logs enrich the soil. Insect eaters protect the leaves.",
                ));
                rows.push(row(
                    String::new(),
                    format!("Seeds saved · {}", self.seeds),
                    "Each seed saves five sap on a leafy planting.",
                ));
                if let Some(i) = self.bud().and_then(|b| b.parent) {
                    rows.push(row(
                        format!("site/{i}"),
                        "A side shoot is forming",
                        format!("Spare sap may open a bud on {} next spring.", self.place(i)),
                    ));
                }
                let next = self.forecast(self.frame / DAY + 1);
                let advice = match next {
                    Weather::Drought => {
                        "Dig a deep pool today to fill the roots before the dry spell."
                    }
                    Weather::Storm => "Leave weight off the most exposed branch.",
                    Weather::Frost => "Save sap and keep water for winter fruit.",
                    Weather::Rain => "Plant reeds beside a pool for wetland birds.",
                    Weather::Mast => "Plant fruit now for a larger crop.",
                    Weather::Passage => "Leave a free landing for migrants.",
                    Weather::Fair => "Four seasons pass in eight days.",
                };
                rows.push(row(String::new(), format!("Tomorrow · {next:?}"), advice));
                rows.push(row(
                    "grow".into(),
                    "Places",
                    format!(
                        "{} branches · the roots reach {} paces each way.",
                        self.limb_count(),
                        self.reach
                    ),
                ));
                rows.push(row(
                    "watch".into(),
                    "Places to watch",
                    "Buds, hollows and saplings.",
                ));
                rows.push(row(
                    "rings".into(),
                    "Growth rings",
                    "Read the story of each year.",
                ));
                self.rank().0.into()
            }
        };
        let can_focus = kind == "site" || bird.is_some_and(|j| self.birds[j].last.is_some());
        json!({"title":title,"detail":detail,"rows":rows,"back":back,"bird":bird,"focus":can_focus})
    }
}
