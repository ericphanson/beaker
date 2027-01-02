//! A feeding trip has two ends. A fisher needs a perch, a view of food,
//! and enough space to get through. The nest is a third, independent point.
use super::*;
mod routes;
use routes::Forager;
pub(crate) use routes::Track;

#[derive(Clone, Copy)]
struct Trip {
    bird: usize,
    seat: usize,
    food: usize,
    value: i32,
    meal: &'static str,
    why: Reason,
    blocked: Option<usize>,
}

// This snapshot is shared by everyone deciding on the same pulse.
#[derive(Clone, Copy, Default)]
struct Approach {
    at: (i32, i32),
    food: &'static [&'static str],
    open: bool,
    blocked: Option<usize>,
    crowd: i32,
    danger: bool,
}

fn distance((x, y): (i32, i32), (a, b): (i32, i32)) -> i32 {
    let (u, v) = ((x - a).abs(), (y - b).abs());
    u.max(v) + u.min(v) / 2
}

// Large wings need more space. A heavy nest needs a thicker base than a visit.
fn width(t: &Trait) -> i32 {
    (t.mass.max(1).ilog2() as i32 - 5).clamp(1, 7)
}
pub(crate) fn supports(s: &Site, t: &Trait) -> bool {
    if t.mass >= 1700 {
        return s.kind == Kind::Fork && t.mass <= (s.thick * s.thick) as u32;
    }
    t.mass <= (2 * s.thick * s.thick) as u32
}
fn fits(s: &Site, t: &Trait) -> bool {
    if s.lane < width(t) {
        return false;
    }
    match t.nest.as_str() {
        "cup" => s.cover >= 5 && s.depth <= 0,
        "platform" => s.thick >= 18 && s.cover <= 3 && !s.trunk && supports(s, t),
        "ground" => s.thick == 0 && s.depth <= 0 && s.cover < 5,
        "burrow" => s.kind == Kind::Bank,
        "hole" => s.hole > 0,
        "largeHole" => s.hole >= 2,
        "reed" => s.kind == Kind::Reeds,
        _ => false,
    }
}

impl World {
    fn settle(&self, t: &Trait, seat: usize) -> Option<usize> {
        let start = self.point(seat);
        let mut best = None;
        for (i, s) in self.sites.iter().enumerate() {
            if !self.open(i) || !fits(s, t) || self.birds.iter().any(|b| b.home == Some(i)) {
                continue;
            }
            let d = distance(start, self.point(i));
            if d > 840 {
                continue;
            }
            let value = self.noise(i) * (t.social - 2) - d / 50 + s.lane / 2;
            if best.is_none_or(|(v, _)| value > v) {
                best = Some((value, i))
            }
        }
        best.map(|p| p.1)
    }

    fn approaches(&self, cast: &[Trait]) -> Vec<Approach> {
        self.approaches_except(cast, None)
    }

    fn approaches_except(&self, cast: &[Trait], except: Option<usize>) -> Vec<Approach> {
        let mut places = vec![Approach::default(); self.sites.len()];
        for (i, s) in self.sites.iter().enumerate() {
            if self.open(i) {
                places[i].open = true;
                places[i].at = self.point(i);
                if s.stock > 0 {
                    places[i].food = s.kind.offer().food
                }
            }
        }
        for (j, (b, t)) in self.birds.iter().zip(cast).enumerate() {
            if Some(j) == except {
                continue;
            }
            let Some(seat) = b.seat else { continue };
            let at = places[seat].at;
            let arriving = self.frame - b.since < 3 * PULSE;
            for (i, p) in places.iter_mut().enumerate() {
                if !p.open {
                    continue;
                }
                let d = distance(at, p.at);
                if d > 310 {
                    continue;
                }
                p.crowd += 1;
                p.danger |= t.guild == "hunt";
                // Even an empty seat can be inaccessible during another landing.
                if d < 50 + 6 * width(t)
                    || arriving && d < 180 && self.sites[seat].lane.min(self.sites[i].lane) <= 6
                {
                    p.blocked = Some(seat)
                }
            }
            places[seat].blocked = Some(seat);
        }
        places
    }

    fn request(&self, j: usize, t: &Trait, places: &[Approach]) -> Option<Trip> {
        let b = &self.birds[j];
        if self.season() == 3
            && (t.migrant == 2 || t.migrant == 1 && dice(self.seed, self.year(), j as u32) % 3 == 0)
        {
            return None;
        }
        let habitat = Forager::new(t);

        if t.night != self.dark() && !matches!(self.hour(),5..=7|17..=19) {
            let i = b.home?;
            return (places[i].open
                && places[i].blocked.is_none()
                && t.level != "sky"
                && (i < BANK) == habitat.shore
                && fits(&self.sites[i], t))
            .then_some(Trip {
                bird: j,
                seat: i,
                food: i,
                value: 2,
                meal: "",
                why: Reason::Sleep,
                blocked: None,
            });
        }

        self.foraging(j, t, places, habitat, |_| {})
    }

    // The map sees all alternatives, including the ones that lose the bid.
    fn foraging(
        &self,
        j: usize,
        t: &Trait,
        places: &[Approach],
        habitat: Forager,
        mut see: impl FnMut(Trip),
    ) -> Option<Trip> {
        let b = &self.birds[j];
        let home = b.home.map(|h| places[h].at);
        let Forager {
            shore,
            reach,
            preferred,
            wings,
        } = habitat;
        let guild = t.guild.as_str();
        // Check a hunter's diet once per ground patch, regardless of how
        // many lookouts can see it. A wader only needs its immediate neighbors.
        let mut prey = [(0usize, ""); BANK];
        let mut count = 0;
        if !shore && reach > 0 {
            for (k, q) in places[..BANK].iter().enumerate() {
                if let Some(&meal) = q.food.iter().find(|f| t.eats(f)) {
                    prey[count] = (k, meal);
                    count += 1;
                }
            }
            if count == 0 {
                return None;
            }
        }
        let mut best = None::<Trip>;
        let coast = self.reach as usize;
        let range = if shore {
            CENTER - coast..CENTER + coast + 1
        } else {
            BANK..places.len()
        };
        let early = self.frame % DAY < 3 * PULSE;

        for i in range {
            let p = &places[i];
            if !p.open || (p.food.is_empty() && reach == 0) {
                continue;
            }
            let s = &self.sites[i];
            let y = p.at.1;
            if habitat.refusal(t, s, p).is_some() {
                continue;
            }

            let local = if reach == 0 || shore {
                p.food.iter().find(|f| t.eats(f))
            } else {
                None
            };
            if reach == 0 && local.is_none() {
                continue;
            }
            let mut value =
                24 + (t.social - 2) * p.crowd + if t.mass < 200 { s.cover } else { s.lane }
                    - (y - preferred).abs() / 90
                    + (dice(self.seed, self.pulse() / 4, (i + MAX * j) as u32) % 8) as i32;
            // The first foragers of the morning favor a sheltered low
            // branch while the ground is still in darkness.
            if early && !t.night && t.mass < 200 && !shore && s.cover >= 3 {
                value += (36 - (y - 225).abs() / 9).max(0);
            }
            if guild == "climb" && s.hole == 0 {
                value += 12
            }
            if b.last == Some(i) {
                value += if b.fed == "fruit" { -4 } else { 4 }
            }
            if let Some(h) = home {
                value += 9 - distance(h, p.at) / 60
            }
            let weak = !shore && !supports(s, t);
            if weak {
                value -= 42;
            }
            let blocked = p.blocked.or((s.lane < wings || weak).then_some(i));
            if b.wait >= 2 && blocked.is_some() {
                value -= 100
            }
            let mut consider = |k: usize, meal: &'static str, d: i32| {
                let mut score = value + i32::from(self.sites[k].stock) - d / 75
                    + if meal == "fruit" { 7 } else { 0 };
                // Remember the last unsuccessful trip before trying a detour.
                let same = b.target == Some(i) && b.goal == Some(k);
                if same && b.wait > 0 {
                    score -= 35
                }
                let trip = Trip {
                    bird: j,
                    seat: i,
                    food: k,
                    value: score,
                    meal,
                    why: if b.wait > 0 && !same {
                        Reason::Diverted
                    } else {
                        Reason::Feed
                    },
                    blocked,
                };
                see(trip);
                if best.is_none_or(|r| score > r.value) {
                    best = Some(trip)
                }
            };
            if let Some(&meal) = local {
                consider(i, meal, 0)
            }
            // Test the actual line of sight once, on the trip it chose,
            // so that a failed dive is observable.
            if !shore {
                for &(k, meal) in &prey[..count] {
                    let at = places[k].at;
                    let d = distance(p.at, at);
                    if at.1 < y && d <= reach {
                        consider(k, meal, d)
                    }
                }
            } else if reach > 0 {
                for k in [i.wrapping_sub(1), i + 1] {
                    if k >= BANK {
                        continue;
                    }
                    let q = &places[k];
                    let d = distance(p.at, q.at);
                    if d <= reach {
                        if let Some(&meal) = q.food.iter().find(|f| t.eats(f)) {
                            consider(k, meal, d)
                        }
                    }
                }
            }
        }
        let mut trip = best?;
        if trip.blocked.is_none() && trip.seat != trip.food && !shore {
            trip.blocked = self.obstacle(trip.seat, trip.food, t.mass)
        }
        Some(trip)
    }

    fn wait_for(&mut self, r: Trip, obstruction: usize, cast: &[Trait]) {
        self.failed_flight(r.bird, r.seat, r.food, obstruction, false);
        if r.seat >= BANK && !supports(&self.sites[r.seat], &cast[r.bird]) {
            self.birds[r.bird].missed.as_mut().unwrap().why = Delay::Weak;
        }
        self.turn_back(r.bird, r.seat, r.food);
        let b = &mut self.birds[r.bird];
        b.target = Some(r.seat);
        b.goal = Some(r.food);
        b.blocked = Some(obstruction);
        b.wait += 1;
        b.reason = Reason::Queue;
        let s = &mut self.sites[r.seat];
        s.queue = s.queue.saturating_add(1);
        if b.wait >= 4 {
            b.wait = 0;
            b.misses += 1;
            b.reason = Reason::Crowded;
            b.until = self.frame + PULSE * 4;
            if b.misses == 1
                || self
                    .notes
                    .last()
                    .is_none_or(|n| self.frame - n.frame > 12 * PULSE)
            {
                let why = b.missed.as_ref().unwrap().cause(cast);
                self.note(
                    Some(r.bird),
                    Some(obstruction),
                    format!("The {} turned back. {why}", cast[r.bird].in_sentence()),
                );
            }
        }
    }

    pub(crate) fn traffic(&mut self, cast: &[Trait]) {
        let mut occupied = 0;
        for (j, b) in self.birds.iter_mut().enumerate() {
            if b.seat.is_some() {
                if self.frame >= b.until {
                    b.seat = None;
                    b.source = None;
                    b.until =
                        self.frame + PULSE * (1 + dice(self.seed, self.frame, 500 + j as u32) % 6);
                    b.reason = Reason::Away;
                } else {
                    occupied += 1
                }
            }
        }
        let rush = matches!(self.hour(),5..=8|16..=19) || self.weather == Weather::Passage;
        if !rush && self.pulse() % 2 != 0 && occupied > 0 {
            return;
        }
        let places = self.approaches(cast);

        let limit =
            1 + (places.iter().filter(|p| p.open).count() / 28).min(if rush { 2 } else { 1 });
        let mut arrivals = Vec::with_capacity(cast.len());
        for (j, t) in cast.iter().enumerate() {
            let b = &self.birds[j];
            if b.seat.is_some() || b.until > self.frame {
                continue;
            }
            let Some(mut r) = self.request(j, t, &places) else {
                continue;
            };
            if let Some(block) = r.blocked {
                self.wait_for(r, block, cast);
                continue;
            }
            r.value += (dice(self.seed, self.frame, 400 + j as u32) % 33) as i32
                + t.mass.max(1).ilog2() as i32
                + 10 * i32::from(b.wait)
                + 10 * i32::from(b.first.is_none());
            arrivals.push(r)
        }
        // Each candidate saw the same world. Commit the strongest bids first.
        arrivals.sort_unstable_by_key(|r| (-r.value, r.bird));
        let mut landed = [0; 3];
        let mut n = 0;
        for r in arrivals {
            if let Some(&i) = landed[..n]
                .iter()
                .find(|&&i| distance(places[i].at, places[r.seat].at) < 185)
            {
                self.wait_for(r, i, cast)
            } else if r.why == Reason::Sleep || self.sites[r.food].stock > 0 {
                self.land(r, &cast[r.bird]);
                landed[n] = r.seat;
                n += 1;
                if n == limit {
                    break;
                }
            }
        }
    }

    fn land(&mut self, r: Trip, t: &Trait) {
        let Trip {
            bird: j,
            seat: i,
            food: p,
            meal,
            why,
            ..
        } = r;
        let year = self.year();
        let home = self.birds[j].home;
        let journey = home.map_or(0, |h| distance(self.point(i), self.point(h)))
            + distance(self.point(i), self.point(p));
        self.land_track(j, i, p);
        self.scatter(j, i, meal);
        let b = &mut self.birds[j];
        b.seat = Some(i);
        b.source = Some(p);
        b.since = self.frame;
        b.reason = why;
        b.wait = 0;
        // Longer trips use time that could have gone to the next delivery.
        let stay = if why == Reason::Sleep {
            8
        } else {
            4 + dice(self.seed, self.frame, 800 + j as u32) % 4 + (journey / 240).min(8) as u32
        };
        b.until = self.frame + PULSE * stay;
        if why == Reason::Sleep {
            return;
        }
        if why == Reason::Diverted {
            b.detours += 1
        }
        b.last = Some(i);
        b.visits += 1;
        b.fed.clear();
        b.fed.push_str(meal);
        let first = b.first.is_none();
        if first {
            self.seen += 1;
            b.first = Some(self.frame)
        }
        if b.last_year > 0 && b.last_year != year {
            b.returned = Some(self.frame);
            b.returns += 1
        }
        b.last_year = year;
        let s = &mut self.sites[p];
        s.stock -= 1;
        s.fed = s.fed.saturating_add(1);
        match meal {
            "fruit" => self.seeds = (self.seeds + 1).min(3),
            "bugs" => self.pests = (self.pests - 1).max(0),
            "greens" => s.sprouts = s.sprouts.saturating_sub(1),
            _ => {}
        }
        if first {
            self.note(
                Some(j),
                Some(i),
                format!("The {} found {}.", t.in_sentence(), margin::food(meal)),
            );
        }
        if !self.legacy()
            && self.birds[j].returned == Some(self.frame)
            && self.birds[j].family.is_some()
        {
            self.note(
                Some(j),
                Some(i),
                format!(
                    "The {} family is back. Look for the {}.",
                    self.family_name(j),
                    t.in_sentence()
                ),
            );
        }
        self.carry(j, p, meal, t);
        let wood = &mut self.sites[i];
        if t.guild == "climb" && wood.hole == 0 {
            wood.drills += 1;
            if wood.drills >= 3 {
                wood.hole = 1;
                wood.opened = Some(self.frame);
                self.study(
                    0,
                    Some(j),
                    Some(i),
                    &format!("{} opened a hollow in dead wood.", t.name),
                );
            }
        }
        if t.guild == "dive" {
            self.study(
                1,
                Some(j),
                Some(i),
                "A clear dive from a perch led to fish.",
            )
        }
        if t.guild == "fly" {
            self.study(
                4,
                Some(j),
                Some(i),
                "A flight of midges rose above the water. A swift shape followed.",
            )
        }
        if why == Reason::Diverted {
            self.study(
                5,
                Some(j),
                Some(i),
                "A waiting bird found another way to a meal.",
            )
        }
        if self.season() >= 2 {
            return;
        }
        if home.is_none() && self.birds[j].visits >= 2 {
            if let Some(h) = self.settle(t, i) {
                self.birds[j].home = Some(h);
                self.note(
                    Some(j),
                    Some(h),
                    format!("The {} started a nest.", t.in_sentence()),
                );
            }
        }
        if let Some(h) = self.birds[j].home {
            // A meal still feeds the parent even if it can't get home in time.
            if let Some(obstacle) = (i != h).then(|| self.obstacle(i, h, t.mass)).flatten() {
                let b = &mut self.birds[j];
                b.misses += 1;
                b.target = Some(i);
                b.goal = Some(h);
                b.blocked = Some(obstacle);
                self.failed_flight(j, i, h, obstacle, true);
                self.turn_back(j, i, h);
            } else if distance(self.point(i), self.point(h)) <= 840 {
                self.delivery_track(j, i, h);
                let b = &mut self.birds[j];
                b.meals += 1;
                if b.meals >= 2 {
                    b.reason = Reason::Brood
                }
            }
        }
    }

    pub fn need(&self, h: usize, t: &Trait) -> u16 {
        let disturbance = (self.noise(h) - t.social).max(0);
        let shortage = if self.sap < 6 { 2 } else { 0 };
        (3 + width(t) / 3 + disturbance + shortage) as u16
    }

    pub(crate) fn fledge(&mut self, cast: &[Trait]) {
        let year = self.year();
        for (j, t) in cast.iter().enumerate() {
            let Some(h) = self.birds[j].home else {
                continue;
            };
            let need = self.need(h, t);
            let b = &mut self.birds[j];
            let fed = b.meals;
            let fit = fits(&self.sites[h], t);
            if fit && fed >= need {
                if b.broods == 0 {
                    b.family = Some(year);
                    self.families += 1
                }
                self.daybook.fledged(j);
                self.trees += 1;
                b.broods += 1;
                b.streak += 1;
                b.record_streak = b.record_streak.max(b.streak);
                if t.nest == "platform" && t.guild == "wade" {
                    self.soil = (self.soil + 2).min(10);
                    self.sites[h].wear = self.sites[h].wear.saturating_add(2);
                    self.study(
                        6,
                        Some(j),
                        Some(h),
                        "The colony fed the soil but wore the wood. Grow a second fork.",
                    );
                }
                if self.sites[h].hole > 0 && t.guild != "climb" {
                    self.study(
                        7,
                        Some(j),
                        Some(h),
                        "A second family raised young inside the old hollow.",
                    );
                }
                self.note(
                    Some(j),
                    Some(h),
                    format!("The {} raised young here.", t.in_sentence()),
                );
            } else {
                self.failed += 1;
                b.losses_today += 1;
                b.home = None;
                b.streak = 0;
                let why = if fit {
                    format!("Only {fed} of {need} meals. Keep food close by.")
                } else {
                    "The site changed. Leave the next nest undisturbed until fall.".to_owned()
                };
                self.note(
                    Some(j),
                    Some(h),
                    format!("The {} left the nest. {why}", t.in_sentence()),
                );
            }
        }
    }
}

impl World {
    /// Compare possible destinations with the finger still down. Keep the
    /// bids private: this is a hint, not a reservation for the next arrival.
    pub(crate) fn prospect(&self, cast: &[Trait], i: usize) -> Option<usize> {
        let places = self.approaches(cast);
        cast.iter()
            .enumerate()
            .filter_map(|(j, t)| {
                let r = self.request(j, t, &places)?;
                ((r.food == i || r.seat == i) && r.blocked.is_none()).then_some((
                    j,
                    r.value + if self.birds[j].first.is_none() { 40 } else { 0 },
                ))
            })
            .max_by_key(|&(_, v)| v)
            .map(|p| p.0)
    }
}
