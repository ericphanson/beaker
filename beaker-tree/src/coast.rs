//! Light, carrying capacity and the changing waterline.
use super::*;
use Kind::*;
use Weather::*;

impl World {
    pub fn capacity(&self) -> i32 {
        72 + 2 * self.limb_count().saturating_sub(5) as i32
    }
    pub fn forecast(&self, day: u32) -> Weather {
        let roll = dice(self.seed, day, 930) % 100;
        // One dry summer gives a tended wetland a chance to help early.
        // Keep the first year varied. If an imported record already lived
        // through that summer, use the next complete one on the new coast.
        let resume = self.later_at.map_or(0, |(at, _)| at / DAY);
        let next_full_summer = resume / 8 + u32::from(resume % 8 >= 2);
        match (day / 2 % 4, roll) {
            (_, _) if day == 0 => Fair,
            (1, _) if self.later() && day / 8 == next_full_summer.max(1) => Drought,
            (0, 0..=15) | (2, 0..=19) => Passage,
            (0, 16..=25) | (3, 0..=39) => Frost,
            (1, 0..=39) => Drought,
            (2, 20..=44) => Mast,
            (_, 45..=52) if day > 2 => Storm,
            (_, 53..=72) => Rain,
            _ => Fair,
        }
    }
    /// Ordered work list independent of the order in which old slots were reused.
    fn scaffold(&mut self) {
        let mut pending = [0u16; MAX];
        let mut end = Vec::new();
        for s in &mut self.sites[BANK..] {
            if let Some(p) = s.parent {
                pending[p] += 1;
                s.load = dist(s.base, (s.x, s.y)) / 36 + if s.kind == Snag { 0 } else { 3 };
            }
        }
        for (i, s) in self.sites.iter().enumerate().skip(BANK) {
            if s.kind != Empty && pending[i] == 0 {
                end.push(i)
            }
        }
        while let Some(i) = end.pop() {
            if let Some(p) = self.sites[i].parent.filter(|p| *p >= BANK) {
                self.sites[p].load += self.sites[i].load;
                pending[p] -= 1;
                if pending[p] == 0 {
                    end.push(p)
                }
            }
        }
    }
    pub(crate) fn fields(&mut self) {
        self.scaffold();
        let mut shadows = Vec::new();
        for i in 0..self.sites.len() {
            if !self.open(i) {
                continue;
            }
            if i < BANK {
                let s = self.sites[i];
                let depth = s.tide - s.y;
                let steep = [i.saturating_sub(1), (i + 1).min(BANK - 1)]
                    .iter()
                    .any(|&j| s.y - self.sites[j].y >= 65 && self.sites[j].y < self.sites[j].tide);
                let kind = if depth > 36 {
                    Pool
                } else if depth > 0 {
                    if s.sprouts >= 3 {
                        Reeds
                    } else {
                        Shallows
                    }
                } else if steep {
                    Bank
                } else if s.kind == Log && s.age < 96 {
                    Log
                } else if s.sprouts >= 4 && (s.graft || s.age >= 8) {
                    Thicket
                } else if s.sprouts >= 1 || s.kind == Meadow {
                    Meadow
                } else {
                    Bare
                };
                let next = &mut self.sites[i];
                next.depth = depth;
                if s.kind != kind {
                    next.stock = if kind == Bare { 0 } else { 3 };
                    next.kind = kind;
                }
            } else {
                let s = &mut self.sites[i];
                if s.kind != Snag {
                    s.kind = if s.graft {
                        Berries
                    } else if s.trunk || s.load > 14 && s.thick >= 27 {
                        Fork
                    } else if s.vigor >= 4 && s.y < s.base.1 {
                        Screen
                    } else {
                        Leaves
                    };
                }
            }
            let s = &mut self.sites[i];
            s.radius = match s.kind {
                Leaves | Screen | Berries => s.width() * 32 / 100,
                Thicket => 72,
                Reeds => 44,
                _ => 0,
            };
            s.shade_x = s.x + s.facing() * s.width() * 63 / 100;
            s.shade_y = s.y + s.width() * 32 / 100 + if i < BANK { s.radius } else { 0 };
            if s.radius > 0 {
                shadows.push((i, s.shade_x, s.shade_y, s.radius))
            }
        }
        self.tend_gifts();
        let homes: Vec<_> = self
            .birds
            .iter()
            .filter_map(|b| b.home)
            .map(|p| {
                (
                    p,
                    self.point(p),
                    if self.sites[p].kind == Fork { 3 } else { 1 },
                )
            })
            .collect();
        for i in 0..self.sites.len() {
            if !self.open(i) {
                continue;
            }
            let p = self.point(i);
            let s = &mut self.sites[i];
            let mut light = 10;
            let mut cover = s.kind.offer().cover * 2;
            let mut room = [10; 2];
            for &(j, x, y, r) in &shadows {
                if i == j {
                    continue;
                }
                let dx = x - p.0;
                let dy = y - p.1;
                if dx.abs() > r + 260 {
                    continue;
                }
                if dy > 48 && dx.abs() < r + 26 {
                    light -= if dx.abs() < r * 2 / 3 { 4 } else { 2 }
                }
                if dy.abs() < r + 95 {
                    if dx.abs() < r + 95 {
                        cover += 2;
                    }
                    let cost = if dx.abs() < r + 62 { 6 } else { 3 };
                    room[usize::from(dx > 0)] -= cost;
                    if dx.abs() < r / 2 {
                        room[usize::from(dx <= 0)] -= 2
                    }
                }
            }
            s.light = light.max(0);
            s.lane = (room[0].max(room[1]) - cover / 3).max(0);
            s.cover = cover.min(10);
            s.noise = homes
                .iter()
                .filter(|(j, q, _)| i != *j && dist(p, *q) < 260)
                .map(|v| v.2)
                .sum::<i32>()
                .min(10);
            s.wet = if i < BANK {
                (6 + s.depth / 10 - light / 4 + self.soil / 3).clamp(0, 10)
            } else {
                (self.water / 6).min(10)
            };
        }
    }
    /// Once the store is full, surplus sap can feed one lateral bud.
    /// A fork with just one child can branch once. Pruning that offshoot
    /// must leave the opening the player made.
    pub fn bud(&self) -> Option<Site> {
        if self.legacy()
            || self.limb_count() >= MAX - BANK
            || self.sugar.spill - self.winter_spill < 12
        {
            return None;
        }
        let mut best = None;
        let mut score = 0;
        let crown = &self.sites[BANK..];
        for (i, s) in self.sites.iter().enumerate().skip(BANK) {
            if s.trunk
                || s.branched
                || s.age < 48
                || s.kind != Fork
                || s.vigor < 3
                || s.y < 336
                || crown.iter().filter(|v| v.parent == Some(i)).count() != 1
            {
                continue;
            }
            let base = s.wood(880);
            for (k, (dx, dy)) in [
                (-238, 85),
                (-182, 185),
                (-78, 244),
                (32, 256),
                (137, 205),
                (221, 111),
                (-254, 15),
                (247, 24),
            ]
            .into_iter()
            .enumerate()
            {
                let (x, y) = (base.0 + dx, base.1 + dy);
                if y > self.ceiling() || x.abs() > (self.reach + 2) * SPACING {
                    continue;
                }
                let sign = dx.signum();
                let (u, v) = (x + sign * 181, y + 116);
                // Seek sky over the projected fan, leaving occupied crowns
                // and low fishing perches alone.
                let mut room = 470;
                let mut light = 10;
                for other in crown.iter().filter(|v| v.kind != Empty) {
                    if dist((x, y), (other.x, other.y)) < 159 {
                        room = 0;
                        break;
                    }
                    room = room.min(dist((u, v), (other.shade_x, other.shade_y)) - other.radius);
                    if (u - other.shade_x).abs() < other.radius + 50 && other.shade_y > v {
                        light -= 3
                    }
                }
                if room < 181 || light < 4 {
                    continue;
                }
                let roll = dice(self.seed, self.year(), (i * 10 + k) as u32);
                let value = room / 5 + light * 11 - u.abs() / 50 - v / 90 + (roll % 26) as i32;
                if value > score {
                    score = value;
                    best = Some(Site {
                        x,
                        y,
                        base,
                        parent: Some(i),
                        join: 880,
                        bend: (roll % 39) as i32 - 19,
                        kind: Leaves,
                        thick: 13,
                        vigor: 3,
                        stock: 2,
                        ..Default::default()
                    });
                }
            }
        }
        best
    }

    pub(crate) fn dawn(&mut self, cast: &[Trait]) {
        if self.weather == Drought && !self.gifts.wilted && self.trees > 0 {
            self.gifts.saved_day = true;
        }
        self.gifts.wilted = false;
        self.weather = self.forecast(self.frame / DAY);
        self.rain_garden();
        if self.frame.is_multiple_of(YEAR) {
            self.finish_year();
            if let Some(mut bud) = self.bud() {
                let i = bud.parent.unwrap();
                self.sites[i].branched = true;
                bud.planted = self.frame;
                self.add(bud);
                self.milestone(
                    None,
                    Some(i),
                    "Last summer’s spare sap put out a new shoot.".into(),
                );
            }
            self.winter_spill = self.sugar.spill;
            self.saved = self.sap as u32;
            self.pests /= 2;
            for b in &mut self.birds {
                b.meals = 0;
            }
        }
        if self.frame % YEAR == YEAR / 2 {
            self.soil = (self.soil + 2).min(10);
            self.fledge(cast);
        }
        if self.seen >= 3 {
            self.reach = (6 + (self.year() - 1).min(20) as i32 + (self.families / 2) as i32)
                .min(CENTER as i32);
        }
        if self.legacy() && self.year() >= 8 && self.families >= 2 && self.studies & (1 << 12) == 0
        {
            self.study(
                12,
                None,
                None,
                "New roots have reached the far bank. Plant a second tree there.",
            );
        }
        if !self.legacy() && self.year() >= FIRST_GROVE && self.studies & (1 << 12) == 0 {
            if let Some(i) = (0..BANK).find(|&i| self.sapling(i)) {
                self.study(
                    12,
                    self.sites[i].carrier,
                    Some(i),
                    "A sapling is ready. Plant beside its roots to raise a second tree.",
                );
            }
        }
        let legacy = self.legacy();
        let mut risk = 0;
        let mut weakest = 0;
        for (i, s) in self.sites.iter_mut().enumerate() {
            s.queue /= 2;
            s.fed /= 2;
            if i < BANK || s.trunk || matches!(s.kind, Snag | Empty) {
                continue;
            }
            let loss = s.risk(legacy, self.weather == Storm);
            let trial = dice(self.seed, self.frame, 920 + i as u32) % 200;
            if loss > trial + risk {
                weakest = i;
                risk = loss - trial
            }
        }
        if risk > 0 {
            self.damage += 1;
            self.break_at(weakest, cast);
            self.milestone(
                None,
                Some(weakest),
                format!(
                    "{} broke a limb. Beetles move into the wood.",
                    if self.weather == Storm {
                        "A storm"
                    } else {
                        "Time"
                    }
                ),
            );
        }
    }
    pub(crate) fn cycle(&mut self, _cast: &[Trait]) {
        let legacy = self.legacy();
        let winter = self.season() == 3;
        let rain = matches!(self.weather, Rain | Storm);
        let drought = self.weather == Drought;
        let mut leaf = 0;
        let mut length = 0;
        let mut green = 0;
        let mut ponds = 0;
        let mut logs = 0;
        let age = self.pulse() / 6;
        let mut opened = None;
        let mut weathered = None;
        for i in 0..self.sites.len() {
            if !self.open(i) {
                continue;
            }
            let s = &mut self.sites[i];
            s.age += 1;
            if i < BANK {
                if s.carrier.is_some() && s.light >= 4 && s.depth <= 0 && !winter {
                    s.growth = (s.growth + 1).min(ROOTED)
                }
                let target = match self.weather {
                    Rain => 22,
                    Storm => 30,
                    Drought => -12 - 3 * s.light,
                    Frost => -10,
                    _ => 0,
                };
                if s.marsh {
                    s.sprouts = s.sprouts.max(4)
                }
                let target = if s.marsh && (!drought || self.gifts.reserve > 0) {
                    target.clamp(s.y + 1, 36 + s.y)
                } else {
                    target
                };
                s.tide += (target - s.tide).clamp(-8, 8);
                if s.kind == Pool && i.abs_diff(CENTER) < 10 {
                    ponds += 1
                }
                if s.kind == Log {
                    logs += 1
                }
                if s.depth > 36 || s.depth < -8 && s.kind == Reeds {
                    s.sprouts = s.sprouts.saturating_sub(1)
                } else if !s.graft && s.age > 3 && s.age % 4 == 0 {
                    if s.depth > 0 && s.depth <= 36 {
                        s.sprouts = (s.sprouts + 1).min(5)
                    } else if s.kind == Bare && rain && s.wet > 1 {
                        s.sprouts = 1
                    }
                }
            } else {
                if !legacy && s.deep_at().is_some_and(|at| self.frame >= at) {
                    s.hole = 2;
                    opened = Some((i, 2));
                }
                if s.kind == Snag {
                    if s.hole == 0 && (s.drills >= 3 || s.age >= 48 * 4) {
                        s.hole = 1;
                        s.opened = Some(self.frame);
                        opened = Some((i, 1))
                    } else if legacy && s.hole == 1 && s.age >= 96 {
                        s.hole = 2;
                        opened = Some((i, 2))
                    }
                } else {
                    // A standing fork can shelter a family while it still feeds
                    // the crown. It needs decades of support and a wet spell.
                    if rain && s.age >= 48 * 20 && s.thick >= 42 && s.hole == 0 && s.kind == Fork {
                        s.hole = 1;
                        s.opened = Some(self.frame);
                        weathered = Some(i);
                    }
                    length += dist(s.base, (s.x, s.y));
                    let leaves = s.radius > 0;
                    if leaves {
                        leaf += s.light * s.vigor as i32;
                        green += 1;
                    }
                    let girth = if legacy {
                        if s.trunk {
                            96
                        } else {
                            (s.load + 16).min(80)
                        }
                    } else if s.trunk {
                        if i == BANK {
                            (64 + s.load / 2).min(161)
                        } else {
                            (29 + s.load / 3).min(84)
                        }
                    } else {
                        (16 + s.load * 3 / 4).min(107)
                    };
                    if s.age % 3 == 0 && s.thick < girth && self.water > 0 && self.sap > 0 {
                        s.thick += 1
                    }
                    // The mature scaffold lives on the leaves it holds up.
                    // Shading its bark does not starve it like a terminal bud.
                    let supported = !legacy && s.load > 14 && s.thick >= 27;
                    if (self.water == 0 || self.sap == 0 || (s.light == 0 && !supported))
                        && s.age % 5 == 0
                    {
                        s.vigor = s.vigor.saturating_sub(1).max(1);
                        s.wear = s.wear.saturating_add(1);
                    } else if s.age % 4 == 0 && (s.light >= 4 || supported) && self.water > 10 {
                        s.vigor = (s.vigor + 1).min(5);
                        s.wear = s.wear.saturating_sub(1)
                    }
                }
            }
            let ripe = s.kind == Berries || s.kind == Thicket;
            if s.kind == Bare || s.kind == Fork {
                s.stock = 0
            } else if s.ivy && self.water > 0 && (winter || self.weather == Frost) {
                s.stock = (s.stock + 4).min(8);
            } else if ripe && self.weather == Mast {
                s.stock = 9
            } else if ripe && (winter || self.weather == Frost)
                || s.kind == Reeds && s.depth <= 0
                || i >= BANK && self.sap == 0
            {
                s.stock = s.stock.saturating_sub(2)
            } else {
                let amount = if winter || s.light < 4 {
                    1
                } else if s.wet > 4 {
                    3
                } else {
                    2
                };
                s.stock = (s.stock + amount).min(6);
            }
        }
        if let Some(i) = weathered {
            self.study(
                10,
                None,
                Some(i),
                "Rain settled in an old fork. A hollow opened in living wood.",
            );
        }
        if let Some((i, n)) = opened {
            self.study(
                if n == 2 { 3 } else { 11 },
                None,
                Some(i),
                if n == 2 {
                    "Time opened the grain. A larger bird could shelter here."
                } else {
                    "A small cavity opened in standing dead wood."
                },
            );
        }
        if age % 6 == 0 {
            self.soil = (self.soil - 1 + logs).clamp(0, 10);
        }
        self.water_roots(
            if drought {
                0
            } else {
                3 + self.soil / 3 + if rain { 6 } else { 0 } + ponds.min(4)
            },
            2 + green / 5 + if drought { 3 } else { 0 },
        );
        let gross = if !self.dark() && !winter {
            3 + leaf / (if self.water == 0 { 85 } else { 35 }) + self.soil / 4
        } else {
            1
        };
        let cost = length / 1350 + if winter { 2 + length / 1900 } else { 0 } + self.pests / 5;
        let cap = self.capacity();
        self.net = gross - cost;
        self.sugar.exchange(&mut self.sap, gross, cost, cap);
        let hatch = (green + (dice(self.seed, age, 172) % 8) as i32) / 8;
        self.pests = (self.pests + hatch - 1).clamp(0, 10);
        self.fields();
    }
}
