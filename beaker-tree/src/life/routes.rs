//! Record the endpoints at the time of each trip. A cut, a new shoot, or the
//! tide moving a perch must not move paths already flown. The initial leg in
//! from outside the picture is schematic, as in the missed-flight replay.
use super::*;
use serde_json::{json, Value};
use std::collections::BTreeMap;

type Point = (i32, i32);

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Track {
    bird: usize,
    seat: usize,
    goal: usize,
    from: Point,
    to: Point,
    leg: Leg,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
enum Leg {
    Arrival,
    Meal,
    Delivery,
    Turn(Flight),
}

impl World {
    // A report spans two halves of the flight map. Read each new leg once
    // while the result of this pulse is still known, including overnight.
    pub(crate) fn count_trips(&mut self, start: usize) {
        for trip in &self.tracks[start..] {
            let j = trip.bird;
            match &trip.leg {
                Leg::Arrival => self.daybook.arrived(j),
                Leg::Turn(f)
                    if f.why == Delay::Delivery || self.birds[j].reason == Reason::Crowded =>
                {
                    self.daybook.turned(j, f)
                }
                Leg::Turn(_) => self.daybook.waited(),
                _ => {}
            }
        }
    }

    pub(super) fn land_track(&mut self, bird: usize, seat: usize, goal: usize) {
        let p = self.point(seat);
        self.tracks.push(Track {
            bird,
            seat,
            goal: seat,
            from: (p.0 + if p.0 > 0 { 315 } else { -315 }, p.1 + 124),
            to: p,
            leg: Leg::Arrival,
        });
        if seat != goal {
            self.tracks.push(Track {
                bird,
                seat,
                goal,
                from: p,
                to: self.point(goal),
                leg: Leg::Meal,
            });
        }
    }

    pub(super) fn delivery_track(&mut self, bird: usize, seat: usize, goal: usize) {
        if seat != goal {
            self.tracks.push(Track {
                bird,
                seat,
                goal,
                from: self.point(seat),
                to: self.point(goal),
                leg: Leg::Delivery,
            });
        }
    }

    pub(super) fn turn_back(&mut self, bird: usize, seat: usize, goal: usize) {
        if let Some(f) = &self.birds[bird].missed {
            self.tracks.push(Track {
                bird,
                seat,
                goal,
                from: f.from,
                to: f.hit,
                leg: Leg::Turn(f.clone()),
            });
        }
    }

    // Only group trips when the layer is open. Equal endpoints in deterministic
    // order yield the same strokes in a replay, including after a day at 64x.
    pub(crate) fn flight_marks(&self) -> Vec<Value> {
        let mut lines = BTreeMap::new();
        for r in &self.tracks {
            let step = match r.leg {
                Leg::Arrival => 0,
                Leg::Meal | Leg::Delivery => 1,
                Leg::Turn(_) => 2,
            };
            *lines.entry((step, r.from, r.to)).or_insert(0_u32) += 1;
        }
        lines.into_iter().map(|((step,(x,y),(u,v)),n)|
            json!({"kind":"flight","x":x,"y":y,"u":u,"v":v,"n":n,"step":step})
        ).collect()
    }

    pub(crate) fn flight_reason(&self, i: usize, cast: &[Trait]) -> String {
        let mut visits = 0;
        let mut last = None;
        let mut stopped = None;
        for r in &self.tracks {
            if let Leg::Turn(f) = &r.leg {
                if r.seat == i || r.goal == i || f.obstacle == i {
                    stopped = Some((r.bird, f))
                }
            } else if r.seat == i || r.goal == i {
                if matches!(r.leg, Leg::Arrival) {
                    visits += 1;
                }
                last = Some(r)
            }
        }
        if let Some((j, f)) = stopped {
            return format!(
                "The {} turned back. {}",
                cast[j].in_sentence(),
                f.cause(cast)
            );
        }
        if let Some(r) = last {
            let who = cast[r.bird].in_sentence();
            return match r.leg {
                Leg::Delivery => format!("The {who} took food home this way."),
                Leg::Meal => format!("The {who} came this way for food."),
                _ if cast[r.bird].level == "sky" => format!("The {who} flew over this spot."),
                _ if visits > 1 => format!("{visits} landings here today. The {who} was last."),
                _ => format!("The {who} landed here today."),
            };
        }
        "No flights recorded here since dawn.".into()
    }
}

// A bird's view considers the places it could use at its feeding time.
// Migration and sleep still affect the time of the next actual visit.
pub(super) struct Forager {
    pub(super) shore: bool,
    pub(super) reach: i32,
    pub(super) preferred: i32,
    pub(super) wings: i32,
}
impl Forager {
    pub(super) fn new(t: &Trait) -> Self {
        let guild = t.guild.as_str();
        let shore =
            matches!(guild, "walk" | "wade" | "fly") || guild == "perch" && t.nest == "reed";
        let reach = match guild {
            "dive" => 465,
            "hunt" => 1250,
            "wade" => 130,
            _ if !shore && (t.eats("fish") || t.eats("prey")) => 840,
            _ => 0,
        };
        let preferred = match t.level.as_str() {
            "high" | "sky" => 750,
            "mid" => 420,
            "low" => 190,
            _ => 0,
        };
        Self {
            shore,
            reach,
            preferred,
            wings: width(t),
        }
    }

    // Same physical tests in the map and in competition for a landing.
    // Very heavy birds can try a weak branch, then turn back in view.
    pub(super) fn refusal(&self, t: &Trait, s: &Site, p: &Approach) -> Option<&'static str> {
        let guild = t.guild.as_str();
        let y = p.at.1;
        if !self.shore {
            if s.trunk && guild != "climb" {
                return Some("Grow a branch out from the trunk.");
            }
            if !supports(s, t) && t.mass < 1700 {
                return Some("Too thin. Grow more branches beyond this one.");
            }
        }
        match guild {
            "walk" if s.depth > if t.eats("greens") { 30 } else { 0 } => {
                Some("Too wet to walk. Raise the bank.")
            }
            "wade" if s.depth <= 0 => Some("Dig once for shallow water."),
            "wade" if s.depth > (12 + 4 * self.wings).min(36) => {
                Some("Too deep to wade. Raise one edge.")
            }
            "fly" if s.wet < 5 => Some("Plant reeds for midges."),
            "dive" if y <= 45 => Some("Grow a perch above the water."),
            "dive" if y > self.reach => Some("Grow a lower perch for diving."),
            "climb" if s.kind != Kind::Snag && s.scar.is_none() => {
                Some("Cut a branch once and leave the snag.")
            }
            "hunt" if t.night && s.hole < 2 => Some("Leave a hollow to widen over three years."),
            "hunt" if !t.night && y < 360 => Some("Grow a higher lookout for hunting."),
            "walk" | "wade" | "fly" | "dive" | "climb" | "hunt" => None,
            _ if self.shore && (s.depth <= 0 || s.cover <= 0) => {
                Some("Plant reeds in the shallows.")
            }
            _ if self.shore => None,
            _ if y < self.preferred / 2 => Some("Grow a higher branch."),
            _ if t.level == "low" && y >= 480 => Some("Grow a lower branch."),
            _ => None,
        }
        .or_else(|| {
            (p.danger && t.mass < 200 && s.cover < 4)
                .then_some("A hunter is near. Grow cover by the landing.")
        })
    }
}

const SEAT: u8 = 1;
const FOOD: u8 = 2;
const NEST: u8 = 4;

#[derive(Default, Clone)]
struct Prospect {
    flags: u8,
    seat_problem: Option<&'static str>,
    meal: Option<&'static str>,
    blocked: Option<usize>,
    feeds: Option<&'static str>,
    reached: bool,
}
impl World {
    fn prospects(&self, j: usize, cast: &[Trait]) -> Vec<Prospect> {
        let t = &cast[j];
        let habitat = Forager::new(t);
        let places = self.approaches_except(cast, Some(j));
        let mut map = vec![Prospect::default(); places.len()];
        // Three independent resources. A perch may lack a pool in reach,
        // a stocked pool may lack a perch, and a nest still needs deliveries.
        for (i, p) in places.iter().enumerate().filter(|(_, p)| p.open) {
            let s = &self.sites[i];
            let entry = &mut map[i];
            if fits(s, t)
                && !self
                    .birds
                    .iter()
                    .enumerate()
                    .any(|(k, b)| k != j && b.home == Some(i))
            {
                entry.flags |= NEST;
            }
            if (i < BANK) == (habitat.shore || habitat.reach > 0) {
                entry.meal = p.food.iter().find(|meal| t.eats(meal)).copied();
                if entry.meal.is_some() {
                    entry.flags |= FOOD
                }
            }
            entry.seat_problem = if (i < BANK) != habitat.shore {
                Some(if habitat.shore {
                    "Tap dry grass for seeds or a thicket for bugs."
                } else {
                    "Grow a perch in the tree."
                })
            } else if let Some(text) = habitat.refusal(t, s, p) {
                Some(text)
            } else if !habitat.shore && !supports(s, t) {
                Some(if matches!(s.kind, Kind::Snag | Kind::Berries) {
                    "Grow a fork on plain living wood."
                } else {
                    "Too thin. Grow more branches beyond this fork."
                })
            } else if s.lane < habitat.wings {
                Some("Tight landing. Thin the leaves on one side.")
            } else if p.blocked.is_some() {
                Some("This landing is busy. Wait until the bird leaves.")
            } else {
                None
            };
            if entry.seat_problem.is_none() {
                entry.flags |= SEAT
            }
        }
        let shore = habitat.shore;
        self.foraging(j, t, &places, habitat, |r| {
            if r.blocked.is_some() {
                return;
            }
            if !shore && r.seat != r.food {
                if let Some(k) = self.obstacle(r.seat, r.food, t.mass) {
                    map[r.seat].blocked = Some(k);
                    map[r.food].blocked = Some(k);
                    return;
                }
            }
            map[r.seat].feeds = Some(r.meal);
            map[r.food].reached = true;
        });
        map
    }

    /// The same search used by the bird's-eye view. A spare landing
    /// must have room for this visitor and an unobstructed route to food.
    pub(crate) fn feeding_spot(&self, j: usize, cast: &[Trait], busy: usize) -> Option<usize> {
        self.prospects(j, cast)
            .iter()
            .enumerate()
            .filter(|(i, e)| *i != busy && *i < BANK && e.feeds.is_some() && e.flags & SEAT != 0)
            .min_by_key(|(i, _)| i.abs_diff(busy))
            .map(|(i, _)| i)
    }

    pub(crate) fn bird_marks(&self, j: usize, cast: &[Trait]) -> Vec<Value> {
        if j >= cast.len() {
            return vec![];
        }
        self.prospects(j, cast)
            .iter()
            .enumerate()
            .filter(|(i, _)| self.open(*i))
            .map(|(i, e)| {
                let (x, y) = self.point(i);
                json!({"kind":"bird","i":i,"x":x,"y":y,"step":e.flags})
            })
            .collect()
    }

    pub(crate) fn bird_reason(&self, j: usize, i: usize, cast: &[Trait]) -> String {
        if j >= cast.len() || !self.open(i) {
            return String::new();
        }
        let t = &cast[j];
        let map = self.prospects(j, cast);
        let entry = &map[i];
        let mut text = if let Some(meal) = entry.feeds {
            if entry.meal == Some(meal) {
                format!("I can feed on {} here.", margin::food(meal))
            } else {
                format!("I can reach {} from here.", margin::food(meal))
            }
        } else if entry.reached {
            format!("I can get {} here.", margin::food(entry.meal.unwrap()))
        } else if let Some(k) = entry.blocked {
            format!(
                "The {} hides my food. Grow a perch to one side.",
                self.sites[k].kind.offer().name.to_lowercase()
            )
        } else if let Some(meal) = entry.meal {
            let why = if t.guild == "dive" && i < BANK {
                "Grow a low perch nearby."
            } else if t.guild == "hunt" && i < BANK {
                if t.night {
                    "Leave a hollow nearby to widen over three years."
                } else {
                    "Grow a high lookout nearby."
                }
            } else if t.guild == "wade" && self.sites[i].depth > 36 {
                "Raise one edge for wading."
            } else {
                entry.seat_problem.unwrap_or("Leave a landing nearby.")
            };
            format!("I see {}. {why}", margin::food(meal))
        } else if let Some(why) = entry.seat_problem {
            why.into()
        } else if t.guild == "dive" {
            "Dig twice below this perch for fish.".into()
        } else {
            format!("Food is out of reach. {}", margin::need(t))
        };
        if entry.flags & NEST != 0 {
            text.push_str(if self.birds[j].home == Some(i) {
                " My nest is here."
            } else {
                " I could nest here."
            });
        } else if fits(&self.sites[i], t) {
            text.push_str(" Occupied. Leave another nest site nearby.");
        }
        text
    }
}

impl World {
    /// Count the landings from which this bird could reach a meal now.
    /// Use the same clearances, diets and nest tests as the bird's map.
    pub(crate) fn comfort(&self, j: usize, cast: &[Trait]) -> (usize, Option<&'static str>, bool) {
        let map = self.prospects(j, cast);
        let mut meals = map
            .iter()
            .filter(|p| p.flags & SEAT != 0)
            .filter_map(|p| p.feeds);
        let meal = meals.next();
        let routes = usize::from(meal.is_some()) + meals.count();
        (routes, meal, map.iter().any(|p| p.flags & NEST != 0))
    }
}
