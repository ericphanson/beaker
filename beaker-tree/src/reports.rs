//! Dusk to dusk. Keep the outcome of an approach separate from the
//! intermediate waits, even when the map itself clears at dawn.
use super::*;
use margin::{counted, date, row};
use serde_json::{json, Value};

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct Visitor {
    arrived: u32,
    here: bool,
    fledged: bool,
    misses: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Trouble {
    bird: usize,
    flight: Flight,
    count: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Report {
    visitors: Vec<Visitor>,
    waits: u32,
    trouble: Option<Trouble>,
}
impl Report {
    fn group(&self, select: impl Fn(&Visitor) -> bool) -> Vec<usize> {
        self.visitors
            .iter()
            .enumerate()
            .filter_map(|(j, v)| select(v).then_some(j))
            .collect()
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Daybook {
    report: Report,
    troubles: Vec<Trouble>,
}

impl Daybook {
    fn bird(&mut self, j: usize) -> &mut Visitor {
        let v = &mut self.report.visitors;
        if v.len() <= j {
            v.resize(j + 1, Visitor::default())
        }
        &mut v[j]
    }

    pub(crate) fn arrived(&mut self, j: usize) {
        self.bird(j).arrived += 1
    }
    pub(crate) fn waited(&mut self) {
        self.report.waits += 1
    }
    pub(crate) fn fledged(&mut self, j: usize) {
        self.bird(j).fledged = true
    }
    pub(crate) fn turned(&mut self, j: usize, f: &Flight) {
        self.bird(j).misses += 1;
        if let Some(t) = self
            .troubles
            .iter_mut()
            .find(|t| t.flight.why == f.why && t.flight.obstacle == f.obstacle)
        {
            t.count += 1;
            t.bird = j;
            t.flight = f.clone();
        } else {
            self.troubles.push(Trouble {
                bird: j,
                flight: f.clone(),
                count: 1,
            })
        }
    }
}

const GROUPS: [(&str, &str); 5] = [
    ("flock", "Visitors"),
    ("stayed", "Here at dusk"),
    ("raised", "Raised young"),
    ("losses", "Lost a nest"),
    ("turned", "Turned back"),
];

impl Evening {
    fn group(&self, key: &str) -> Vec<usize> {
        let r = &self.report;
        match key {
            "flock" => {
                let mut js = r.group(|v| v.arrived > 0);
                js.sort_by_key(|&j| {
                    (
                        !self.newcomers.contains(&j),
                        std::cmp::Reverse(r.visitors[j].arrived),
                    )
                });
                js
            }
            "stayed" => r.group(|v| v.here),
            "raised" => r.group(|v| v.fledged),
            "losses" => self.losses.iter().map(|&(j, _)| j).collect(),
            "turned" => {
                let mut js = r.group(|v| v.misses > 0);
                js.sort_by_key(|&j| std::cmp::Reverse(r.visitors[j].misses));
                js
            }
            _ => vec![],
        }
    }
}

fn label(frame: u32) -> String {
    format!("{} · Day {}", date(frame), frame / DAY % 2 + 1)
}

impl World {
    pub(crate) fn finish_report(&mut self) -> Report {
        let mut day = std::mem::take(&mut self.daybook);
        for (j, b) in self.birds.iter().enumerate() {
            if b.seat.is_some() {
                day.bird(j).here = true;
            }
        }
        // Choose the leading cause across the whole tree, then show its
        // busiest site. Prefer a site still present, and recent ties.
        let mut totals = std::collections::BTreeMap::new();
        for t in &day.troubles {
            *totals.entry(t.flight.why as u8).or_insert(0_u32) += t.count;
        }
        day.report.trouble = day
            .troubles
            .into_iter()
            .max_by_key(|t| {
                (
                    totals[&(t.flight.why as u8)],
                    self.survives(&t.flight),
                    t.count,
                    t.flight.frame,
                )
            })
            .map(|mut t| {
                t.count = totals[&(t.flight.why as u8)];
                t
            });
        day.report
    }

    fn survives(&self, f: &Flight) -> bool {
        self.open(f.obstacle) && (f.obstacle < BANK || self.sites[f.obstacle].planted == f.planted)
    }

    pub(crate) fn dusk_story(&self, r: &Report, cast: &[Trait]) -> String {
        let pick = |g: Vec<usize>| {
            g.into_iter()
                .max_by_key(|&j| dice(self.seed, self.frame, j as u32))
        };
        if let Some(j) = pick(r.group(|v| v.fledged)) {
            return format!("The {} family raised young.", self.family_name(j));
        }
        if let Some((j, _)) =
            self.birds.iter().enumerate().find(|(_, b)| {
                b.family.is_some() && b.returned.is_some_and(|f| self.frame - f < DAY)
            })
        {
            return format!("The {} family came back to the tree.", self.family_name(j));
        }
        if let Some(t) = r
            .trouble
            .as_ref()
            .filter(|_| dice(self.seed, self.frame, 719) % 3 == 0)
        {
            return format!(
                "The {} turned back. {}",
                cast[t.bird].in_sentence(),
                t.flight.cause(cast)
            );
        }
        if let Some(j) = pick(r.group(|v| v.here)) {
            let i = self.birds[j].seat.unwrap();
            let who = cast[j].in_sentence();
            return if cast[j].level == "sky" {
                format!("The {who} was still flying at dusk.")
            } else {
                format!("At dusk the {who} was by {}.", self.place(i))
            };
        }
        if let Some(j) = pick(r.group(|v| v.arrived > 0)) {
            return format!("The {} visited before dusk.", cast[j].in_sentence());
        }
        if let Some(t) = &r.trouble {
            return format!(
                "The {} turned back. {}",
                cast[t.bird].in_sentence(),
                t.flight.cause(cast)
            );
        }
        "The shore was quiet at dusk.".into()
    }

    fn cause_row(&self, t: &Trouble, cast: &[Trait]) -> Value {
        let f = &t.flight;
        let cause = match f.why {
            Delay::Weak => "Thin wood",
            Delay::Occupied => "Busy landings",
            Delay::Crowded => "Crowded approaches",
            Delay::Narrow => "Too little wing room",
            Delay::Sight => "Hidden food",
            Delay::Delivery => "Blocked trips home",
        };
        let title = format!("{cause} · {}", counted(t.count, "missed flight"));
        let who = cast[t.bird].in_sentence();
        if self.survives(f) {
            let s = &self.sites[f.obstacle];
            let mut advice = f.cause(cast);
            if f.why == Delay::Weak && f.obstacle >= BANK {
                let t = &cast[t.bird];
                if life::supports(s, t) {
                    advice = "The wood can carry this bird now. Keep the approach clear.".into();
                } else if t.mass >= 1700 && !matches!(s.kind, Kind::Snag | Kind::Berries) {
                    // A heavy visitor needs thickness² >= mass on an open fork.
                    // Even a well watered limb can add only two units per day.
                    let goal = (t.mass - 1).isqrt() as i32 + 1;
                    if goal > s.thick {
                        let days = (goal - s.thick + 1) / 2;
                        advice = format!(
                            "Grow beyond this fork. Allow about {} to thicken.",
                            counted(days as u32, "day")
                        );
                    }
                }
            }
            row(
                format!("site/{}", f.obstacle),
                title,
                format!(
                    "The {who} turned back at {}. {advice}",
                    self.place(f.obstacle)
                ),
            )
        } else {
            row(
                format!("bird/{}", t.bird),
                title,
                format!("The branch has changed. Check the latest flight of the {who}."),
            )
        }
    }

    fn trend(&self, frame: u32) -> Value {
        let years = self
            .rings
            .iter()
            .rev()
            .filter(|r| r.year <= frame / YEAR)
            .take(3)
            .collect::<Vec<_>>();
        let Some(first) = years.last() else {
            return row(
                "rings".into(),
                "Growth rings",
                "Compare the years here after the first winter.",
            );
        };
        let trend = |value: fn(&Ring) -> u32| {
            years
                .iter()
                .rev()
                .map(|r| value(r).to_string())
                .collect::<Vec<_>>()
                .join(" → ")
        };
        let title = if first.year == years[0].year {
            format!("Year {}", first.year)
        } else {
            format!("Years {}–{}", first.year, years[0].year)
        };
        row(
            "rings".into(),
            title,
            format!(
                "Broods {} · Lost nests {} · Missed flights {}",
                trend(|r| r.raised),
                trend(|r| r.lost),
                trend(|r| r.misses)
            ),
        )
    }

    fn evening_rows(&self, e: &Evening, cast: &[Trait]) -> Vec<Value> {
        let r = &e.report;
        let mut rows = vec![];
        if let Some(t) = &r.trouble {
            rows.push(self.cause_row(t, cast))
        }
        for (key, title) in GROUPS {
            let group = e.group(key);
            if group.is_empty() {
                continue;
            }
            let mut list = group
                .iter()
                .take(2)
                .map(|&j| cast[j].name.clone())
                .collect::<Vec<_>>();
            if group.len() > 2 {
                list.push(format!("{} more", group.len() - 2))
            }
            let mut entry = row(format!("{key}/{}", e.frame), title, list.join(" · "));
            if key == "flock" {
                entry["bird"] = json!(group[0]);
                entry["seen"] = json!(true);
            }
            rows.push(entry);
        }
        if r.waits > 0 || r.trouble.is_some() {
            let misses = r.visitors.iter().map(|v| v.misses).sum::<u32>();
            rows.push(row(
                "set/Flights".into(),
                "Check today’s flight lanes",
                format!(
                    "{} · {}",
                    counted(r.waits, "wait"),
                    counted(misses, "missed flight")
                ),
            ))
        }
        rows.push(self.trend(e.frame));
        if self.evenings.len() > 1 {
            rows.push(row(
                "archive".into(),
                "Other evenings",
                "Look back through the last 24 reports.",
            ))
        }
        rows
    }

    fn flock(&self, e: &Evening, group: &str, cast: &[Trait]) -> Vec<Value> {
        let mut rows = vec![];
        for j in e.group(group) {
            let mut details = vec![];
            if e.newcomers.contains(&j) {
                details.push("First visit".into())
            }
            if let Some(v) = e.report.visitors.get(j) {
                if v.arrived > 0 {
                    details.push(counted(v.arrived, "arrival"))
                }
                if v.here {
                    details.push("Here at dusk".into())
                }
                if v.fledged {
                    details.push(format!("The {} family raised young.", self.family_name(j)))
                }
                if v.misses > 0 {
                    details.push(format!(
                        "{} · Trace the last missed flight.",
                        counted(v.misses, "missed flight")
                    ))
                }
            }
            if let Some((_, n)) = e.losses.iter().find(|(k, _)| *k == j) {
                details.push(format!(
                    "Lost {}. Keep food close to the next nest.",
                    counted(*n, "nest")
                ))
            }
            let mut entry = row(
                format!("bird/{j}"),
                cast[j].name.clone(),
                details.join(" · "),
            );
            entry["bird"] = json!(j);
            entry["seen"] = json!(self.birds[j].first.is_some_and(|f| f <= e.frame));
            rows.push(entry)
        }
        rows
    }

    pub(crate) fn report_page(&self, kind: &str, i: usize, cast: &[Trait]) -> Value {
        let latest = self.evenings.last();
        let e = self
            .evenings
            .iter()
            .find(|e| e.frame as usize == i)
            .or(latest);
        let (title, detail, rows, back) = if kind == "archive" {
            let rows = self
                .evenings
                .iter()
                .rev()
                .map(|e| row(format!("evenings/{}", e.frame), label(e.frame), &e.text))
                .collect();
            (
                "Evenings".into(),
                "From dusk to dusk.".into(),
                rows,
                "evenings".into(),
            )
        } else if let Some(e) = e {
            if let Some((_, name)) = GROUPS.iter().find(|(key, _)| *key == kind) {
                (
                    (*name).into(),
                    label(e.frame),
                    self.flock(e, kind, cast),
                    format!("evenings/{}", e.frame),
                )
            } else {
                (
                    label(e.frame),
                    e.text.clone(),
                    self.evening_rows(e, cast),
                    if e.frame == latest.unwrap().frame {
                        "journal".into()
                    } else {
                        "archive".into()
                    },
                )
            }
        } else {
            (
                "Evenings".into(),
                "The first report comes at dusk.".into(),
                vec![],
                "journal".into(),
            )
        };
        json!({"title":title,"detail":detail,"rows":rows,"back":back,"bird":null,"focus":false})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cast() -> Vec<Trait> {
        crate::tests::cast()
    }

    #[test]
    fn one_report_per_dusk_covers_the_night_and_the_following_day() {
        let cast = cast();
        let mut w = World::new(12, &cast);
        let mut visitors = vec![0; cast.len()];
        let (mut misses, mut broods, mut waits) = (0, 0, 0);
        for _ in 0..(2 * YEAR / PULSE) {
            w.advance(PULSE, &cast);
            for (j, b) in w.birds.iter().enumerate() {
                if b.since == w.frame && b.seat.is_some() {
                    visitors[j] += 1;
                }
                if b.reason == Reason::Queue
                    && b.missed.as_ref().is_some_and(|f| f.frame == w.frame)
                {
                    waits += 1;
                }
            }
            if w.frame % DAY != DAY / 2 {
                continue;
            }
            let e = w.evenings.last().unwrap();
            assert_eq!(e.frame, w.frame);
            assert_eq!(e.report.waits, waits);
            waits = 0;
            for (j, b) in w.birds.iter().enumerate() {
                let v = e.report.visitors.get(j).cloned().unwrap_or_default();
                assert_eq!(v.here, b.seat.is_some());
                assert_eq!(v.arrived, visitors[j]);
                visitors[j] = 0;
                misses += v.misses;
                broods += u32::from(v.fledged);
            }
            assert_eq!(misses, w.birds.iter().map(|b| b.misses).sum::<u32>());
            assert_eq!(broods, w.trees);
        }
        assert_eq!(w.evenings.len(), 16);
        let mut quiet = World::new(1, &[]);
        quiet.advance(4 * YEAR, &[]);
        assert_eq!(quiet.evenings.len(), 24);
        assert!(quiet
            .evenings
            .iter()
            .all(|e| !e.text.is_empty() && e.report.trouble.is_none()));
    }

    #[test]
    fn the_main_delay_is_a_cause_across_sites_and_links_to_its_busiest_branch() {
        let cast = cast();
        let mut w = World::new(8, &cast);
        for (why, i, n) in [
            (Delay::Narrow, BANK + 1, 3),
            (Delay::Narrow, BANK + 2, 2),
            (Delay::Occupied, CENTER, 4),
        ] {
            w.failed_flight(0, i, i, i, false);
            let mut f = w.birds[0].missed.clone().unwrap();
            f.why = why;
            for _ in 0..n {
                w.daybook.turned(0, &f)
            }
        }
        let report = w.finish_report();
        let t = report.trouble.unwrap();
        assert_eq!(t.count, 5);
        assert_eq!(w.cause_row(&t, &cast)["key"], format!("site/{}", BANK + 1));
        w.sites[BANK + 1].planted = t.flight.frame + 1;
        assert_ne!(w.cause_row(&t, &cast)["key"], format!("site/{}", BANK + 1));
    }
}
