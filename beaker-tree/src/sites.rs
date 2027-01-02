use super::*;
use Kind::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Deserialize, Serialize)]
pub enum Kind {
    #[default]
    Empty,
    Meadow,
    Log,
    Thicket,
    Pool,
    Shallows,
    Reeds,
    Bank,
    Leaves,
    Berries,
    Screen,
    Fork,
    Snag,
    Bare,
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Site {
    #[serde(default)]
    pub ivy: bool,
    #[serde(default)]
    pub marsh: bool,
    pub kind: Kind,
    pub age: u32,
    pub stock: u8,
    pub hole: u8,
    pub opened: Option<u32>,
    // A seed carries the identity of the bird that dropped it. Only
    // bright, unflooded growing seasons count toward a young trunk.
    pub carrier: Option<usize>,
    pub branched: bool,
    pub growth: u16,
    pub wear: u8,
    pub planted: u32,
    pub queue: u16,
    pub fed: u16,
    pub drills: u8,
    pub sprouts: u8,
    pub x: i32,
    pub y: i32,
    pub base: (i32, i32),
    pub parent: Option<usize>,
    pub join: i32,
    pub thick: i32,
    pub load: i32,
    pub bend: i32,
    pub scar: Option<u32>,
    pub depth: i32,
    pub tide: i32,
    pub light: i32,
    pub noise: i32,
    pub wet: i32,
    pub lane: i32,
    pub cover: i32,
    pub cleared: u32,
    pub vigor: u8,
    pub graft: bool,
    pub trunk: bool,
    pub shade_x: i32,
    pub shade_y: i32,
    pub radius: i32,
}
/// The offer table is shared by the economics, seat search and field margins.
#[derive(Serialize)]
pub struct Offer {
    pub kind: Kind,
    pub name: &'static str,
    pub cost: i32,
    pub food: &'static [&'static str],
    pub cover: i32,
    pub text: &'static str,
}
impl Kind {
    pub fn offer(self) -> Offer {
        let (name, cost, food, cover, text): (_, _, &'static [&str], _, _) = match self {
            Bare => (
                "Sand",
                0,
                &[],
                0,
                "A clear patch. Grass returns after rain.",
            ),
            Empty => ("Clear", 0, &[], 0, "Leave room for light and large wings."),
            Meadow => (
                "Meadow",
                6,
                &["seeds", "bugs", "prey", "greens"],
                1,
                "Grass feeds seed eaters. Mice draw hunters at night.",
            ),
            Log => (
                "Fallen log",
                9,
                &["bugs"],
                1,
                "Beetles feed ground birds. Decay feeds the roots.",
            ),
            Thicket => (
                "Thicket",
                11,
                &["fruit", "bugs"],
                3,
                "Small families nest in cover. Fruit ripens in fall.",
            ),
            Pool => (
                "Deep pool",
                13,
                &["fish"],
                0,
                "Fish gather under low branches. Deep water lasts through drought.",
            ),
            Shallows => (
                "Shallows",
                7,
                &["mud"],
                0,
                "Waders need space. A nearby pool keeps the shallows wet.",
            ),
            Reeds => (
                "Reeds",
                9,
                &["bugs", "seeds", "greens"],
                2,
                "Midges draw swifts. Stems shelter nests but narrow the approach.",
            ),
            Bank => (
                "Steep bank",
                10,
                &["mud"],
                0,
                "Divers dig nests beside a pool. A low branch makes a lookout.",
            ),
            Leaves => (
                "Leaf fan",
                10,
                &["bugs", "seeds"],
                2,
                "Sunlit leaves make sap. A low fan overlooks the water.",
            ),
            Berries => (
                "Fruit spray",
                12,
                &["fruit"],
                1,
                "A crop draws fruit eaters. They bring seeds for the next planting.",
            ),
            Screen => (
                "Thick cover",
                9,
                &["bugs"],
                3,
                "A quiet place for cup nests. It shades the branches below.",
            ),
            Fork => (
                "Open fork",
                14,
                &[],
                0,
                "Strong enough for a platform nest. Large wings need open space.",
            ),
            Snag => (
                "Dead wood",
                7,
                &["bugs"],
                0,
                "A climber digs for beetles. Three visits can open a nest hole.",
            ),
        };
        Offer {
            kind: self,
            name,
            cost,
            food,
            cover,
            text,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub enum Tool {
    Grow,
    Cut,
    Dig,
    Raise,
    Plant,
}
use Tool::*;
pub const SPACING: i32 = 84;
pub const CENTER: usize = BANK / 2;
pub const FIRST_GROVE: u32 = 24;
pub const ROOTED: u16 = 8 * 36;
pub const DEEP: u32 = 3 * YEAR;

pub fn dist(a: (i32, i32), b: (i32, i32)) -> i32 {
    let x = a.0 - b.0;
    let y = a.1 - b.1;
    (x * x + y * y).isqrt()
}
/// Position on a bowed branch in thousandths. Both drawing and placement use this curve.
impl Site {
    pub fn deep_at(&self) -> Option<u32> {
        (self.hole == 1).then(|| self.opened.unwrap_or(self.planted) + DEEP)
    }

    pub fn wood(&self, u: i32) -> (i32, i32) {
        let (x, y) = self.base;
        let dx = self.x - x;
        let dy = self.y - y;
        let bend = self.bend * 4 * u * (1000 - u) / 1000000;
        let len = dist(self.base, (self.x, self.y)).max(1);
        (
            x + dx * u / 1000 + dy * bend / len,
            y + dy * u / 1000 - dx * bend / len,
        )
    }
    pub fn project(&self, x: i32, y: i32) -> i32 {
        let (a, b) = self.base;
        let dx = self.x - a;
        let dy = self.y - b;
        ((((x - a) * dx + (y - b) * dy) as i64 * 1000 / (dx * dx + dy * dy).max(1) as i64)
            .clamp(0, 1000)) as i32
    }
    pub fn facing(&self) -> i32 {
        if self.x < self.base.0 {
            -1
        } else {
            1
        }
    }
    pub fn width(&self) -> i32 {
        // The first leaf opens quickly. The spray keeps growing for two days.
        let base = match self.kind {
            Berries => 345,
            Screen => 300,
            Leaves => 405,
            _ => 0,
        };
        let growth = (72 + self.age.min(12) as i32 * 3).min(100);
        base * growth / 100 * (85 + self.vigor as i32 * 3) / 100
    }
}
pub fn starting_shore() -> Vec<Site> {
    let mut sites: Vec<_> = (0..BANK)
        .map(|i| {
            let d = (i as i32 - CENTER as i32).abs();
            let x = (i as i32 - CENTER as i32) * SPACING;
            let y = if d <= 6 {
                28 - 3 * d
            } else {
                10 + (i * 17 % 44) as i32
            };
            Site {
                x,
                y,
                kind: if d == 2 && x > 0 {
                    Log
                } else if d == 5 && x > 0 {
                    Thicket
                } else if d == 1 || d == 3 {
                    Meadow
                } else {
                    Bare
                },
                vigor: 5,
                age: 40,
                stock: 4,
                ..Default::default()
            }
        })
        .collect();
    for (i, (x, y, parent, kind, thick)) in [
        (10, 195, CENTER, Fork, 62),
        (-157, 202, BANK, Leaves, 31),
        (40, 401, BANK, Fork, 43),
        (183, 354, BANK + 2, Screen, 23),
        (-38, 548, BANK + 2, Leaves, 27),
    ]
    .into_iter()
    .enumerate()
    {
        let p = sites[parent];
        sites.push(Site {
            x,
            y,
            base: (p.x, p.y),
            parent: Some(parent),
            join: 1000,
            kind,
            thick,
            bend: [4, 9, -14, 15, 12][i],
            trunk: i == 0,
            age: 52,
            stock: 5,
            vigor: 5,
            ..Default::default()
        });
    }
    sites
}
impl World {
    pub fn open(&self, i: usize) -> bool {
        self.sites.get(i).is_some_and(|s| {
            s.kind != Empty && (i >= BANK || i.abs_diff(CENTER) <= self.reach as usize)
        })
    }
    pub fn ground(&self, x: i32) -> usize {
        ((x + SPACING / 2).div_euclid(SPACING) + CENTER as i32).clamp(0, BANK as i32 - 1) as usize
    }
    pub fn ceiling(&self) -> i32 {
        760 + (self.year().min(55) as i32 - 1) * 76 + (self.trees.min(60) as i32) * 12
    }
    pub fn limb_count(&self) -> usize {
        self.sites[BANK..]
            .iter()
            .filter(|s| s.kind != Empty)
            .count()
    }
    pub fn light(&self, i: usize) -> i32 {
        self.sites[i].light
    }
    pub fn lane(&self, i: usize) -> i32 {
        self.sites[i].lane
    }
    pub fn noise(&self, i: usize) -> i32 {
        self.sites[i].noise
    }
    pub fn point(&self, i: usize) -> (i32, i32) {
        let s = &self.sites[i];
        let d = s.facing();
        let w = s.width();
        match s.kind {
            Leaves => (s.x + d * w * 381 / 1000, s.y + w * 267 / 1000),
            Berries => (s.x + d * w * 522 / 1000, s.y + w * 343 / 1000),
            Screen => (s.x + d * w * 336 / 1000, s.y + w * 304 / 1000),
            Snag => (s.x, s.y + 8),
            Fork => {
                let (x, y) = s.wood(825);
                (x, y + s.thick * 4 / 10)
            }
            Log => (s.x - 16, s.y + 25),
            Reeds => (s.x, s.tide + 74),
            _ => (s.x, s.y.max(s.tide)),
        }
    }
    pub fn obstacle(&self, from: usize, to: usize, mass: u32) -> Option<usize> {
        let (x, y) = self.point(from);
        let (a, b) = self.point(to);
        let (dx, dy) = (a - x, b - y);
        let len = (dx * dx + dy * dy).max(1);
        let wing = 12 + mass.min(4000).isqrt() as i32;
        let mut nearest = len;
        let mut collision = None;
        for (i, s) in self.sites.iter().enumerate() {
            if i == from || i == to || s.radius == 0 {
                continue;
            }
            let (u, v) = (s.shade_x - x, s.shade_y - y);
            let dot = u * dx + v * dy;
            if dot <= 0 || dot >= nearest {
                continue;
            }
            let r = (s.radius * 2 / 3 + wing) as i64;
            let cross = (v * dx - u * dy) as i64;
            if cross * cross < r * r * len as i64 {
                nearest = dot;
                collision = Some(i)
            }
        }
        collision
    }
    fn roots(&self, i: usize) -> bool {
        self.sites[BANK..]
            .iter()
            .any(|s| s.trunk && s.parent == Some(i))
    }
    pub fn sapling(&self, i: usize) -> bool {
        if !self.legacy() {
            return self.year() >= FIRST_GROVE
                && i < BANK
                && self.open(i)
                && self.sites[i].carrier.is_some()
                && self.sites[i].growth >= ROOTED
                && self.sites[i].depth <= 0
                && self.sites[i].light >= 4
                && self.sites[BANK + 1..].iter().all(|s| !s.trunk);
        }
        self.year() >= 8
            && self.families >= 2
            && i < BANK
            && self.sites[i].depth <= 0
            && self.sites[BANK..]
                .iter()
                .filter(|s| s.trunk)
                .all(|s| (s.x - self.sites[i].x).abs() > 740)
    }
    pub fn check(&self, input: Input) -> Result<i32, String> {
        if self.dead() {
            return Err("The tree died. Undo a cut or restore a save.".into());
        }
        let cost = self.price(input)?;
        if cost > self.sap {
            return Err(format!(
                "{} sap short. Let sunlit leaves refill it.",
                cost - self.sap
            ));
        }
        Ok(cost)
    }
    pub(crate) fn price(&self, input: Input) -> Result<i32, String> {
        let Input {
            tool,
            site: i,
            x,
            y,
            at,
        } = input;
        if self.record.len() >= LIMIT {
            return Err("Record full. Save a copy and start a new tree.".into());
        }
        if !self.open(i) {
            return Err("Beyond the roots. Try closer to the trunk.".into());
        }
        let s = &self.sites[i];
        let cost = match tool {
            Grow => {
                if i < BANK || s.kind == Snag {
                    return Err("Start on living wood.".into());
                }
                if !(0..=1000).contains(&at)
                    || x.abs_diff(0) > (self.reach as u32 + 2) * 84
                    || !(96..=self.ceiling()).contains(&y)
                {
                    return Err("Stay inside the tree’s reach.".into());
                }
                let len = dist(s.wood(at), (x, y));
                if !(90..=360).contains(&len) {
                    return Err("Draw farther from the starting point.".into());
                }
                if self.sites[BANK..]
                    .iter()
                    .any(|v| v.kind != Empty && dist((x, y), (v.x, v.y)) < 62)
                {
                    return Err("Leave room between the tips.".into());
                }
                if self.limb_count() >= MAX - BANK {
                    return Err("Cut a snag to free space.".into());
                }
                5 + len / 32 + ((y - s.y).max(0) / 120)
            }
            Dig | Raise => {
                if i >= BANK || self.roots(i) {
                    return Err("Choose open ground away from a trunk.".into());
                }
                if tool == Dig && s.y <= -66 {
                    return Err("Rock below. Dig beside it.".into());
                }
                if tool == Raise && s.y >= 108 {
                    return Err("Too high. Raise the bank beside it.".into());
                }
                5
            }
            Cut => {
                if s.trunk {
                    return Err("Leave the trunk standing.".into());
                }
                if i < BANK && !matches!(s.kind, Meadow | Reeds | Thicket | Log) {
                    return Err("Try a plant, log or limb.".into());
                }
                0
            }
            Plant => {
                if s.kind == Snag || s.depth > 36 || self.roots(i) {
                    return Err("Try living wood or a shallow margin.".into());
                }
                if self.sapling(i) && self.limb_count() < MAX - BANK {
                    26
                } else if s.graft || matches!(s.kind, Thicket | Reeds) {
                    return Err("Already planted. Try bare ground or a leafy tip.".into());
                } else if self.seeds > 0 {
                    4
                } else {
                    9
                }
            }
        };
        Ok(cost)
    }
    pub(crate) fn add(&mut self, site: Site) {
        if let Some(i) = self.sites.iter().position(|s| s.kind == Empty) {
            for b in &mut self.birds {
                if b.last == Some(i) {
                    b.last = None
                }
                if b.target == Some(i) || b.blocked == Some(i) || b.goal == Some(i) {
                    b.target = None;
                    b.blocked = None;
                    b.goal = None
                }
            }
            for n in &mut self.notes {
                if n.site == Some(i) {
                    n.site = None
                }
            }
            self.sites[i] = site;
        } else {
            self.sites.push(site)
        }
    }
    fn evict(&mut self, i: usize, cast: &[Trait]) {
        for (j, b) in self.birds.iter_mut().enumerate() {
            if b.seat == Some(i) || b.source == Some(i) {
                b.seat = None;
                b.source = None;
                b.until = self.frame + PULSE;
            }
            if b.home == Some(i) {
                self.failed += 1;
                b.losses_today += 1;
                b.home = None;
                b.streak = 0;
                b.meals = 0;
                b.reason = Reason::Lost;
                self.notes.push(Note {
                    frame: self.frame,
                    bird: Some(j),
                    site: Some(i),
                    text: format!("{} lost a nesting place.", cast[j].name),
                });
                if self.notes.len() > 40 {
                    self.notes.remove(0);
                }
            }
        }
    }
    pub fn cuts(&self, i: usize) -> Vec<usize> {
        let mut branch = vec![i];
        let mut k = 0;
        while k < branch.len() {
            let p = branch[k];
            k += 1;
            for (i, s) in self.sites.iter().enumerate().skip(BANK) {
                if s.parent == Some(p) && s.kind != Empty {
                    branch.push(i)
                }
            }
        }
        branch
    }
    pub(crate) fn break_at(&mut self, i: usize, cast: &[Trait]) {
        let cut = self.cuts(i);
        for &j in &cut {
            self.evict(j, cast)
        }
        for &j in &cut[1..] {
            self.sites[j] = Site::default();
        }
        if self.sites[i].kind == Snag {
            self.sites[i] = Site::default();
            return;
        }
        let g = self.ground(self.sites[i].x);
        if !self.roots(g) && self.sites[g].depth <= 0 {
            self.evict(g, cast);
            self.sites[g].kind = Log;
            self.sites[g].age = 0;
            self.sites[g].stock = 4;
        }
        let year = self.year();
        let s = &mut self.sites[i];
        (s.x, s.y) = s.wood(680);
        s.bend /= 2;
        s.kind = Snag;
        s.scar = Some(year);
        s.age = 0;
        s.stock = 5;
        s.graft = false;
    }
    pub fn apply(&mut self, input: Input, cast: &[Trait]) -> bool {
        let Ok(price) = self.check(input) else {
            return false;
        };
        let Input {
            tool,
            site: i,
            x,
            y,
            at,
        } = input;
        self.record.push((self.frame, input));
        let cap = self.capacity();
        self.sugar.exchange(&mut self.sap, 0, price, cap);
        let p = self.sites[i];
        match tool {
            Grow => {
                let bend = dice(self.seed, self.frame, i as u32) % 38;
                self.add(Site {
                    x,
                    y,
                    base: p.wood(at),
                    parent: Some(i),
                    join: at,
                    bend: bend as i32 - 18,
                    kind: Leaves,
                    thick: 15,
                    planted: self.frame,
                    vigor: 3,
                    stock: 2,
                    ..Default::default()
                });
            }
            Cut if i >= BANK => self.break_at(i, cast),
            Cut | Dig | Raise => {
                self.evict(i, cast);
                let s = &mut self.sites[i];
                s.y = (p.y
                    + match tool {
                        Dig => -40,
                        Raise => 40,
                        _ => 0,
                    })
                .clamp(-76, 120);
                s.kind = Bare;
                s.sprouts = 0;
                s.carrier = None;
                s.marsh = false;
                s.growth = 0;
                s.age = 0;
                s.cleared = self.frame;
                s.stock = 2;
                s.graft = false;
            }
            Plant if price == 26 => {
                self.add(Site {
                    x: p.x,
                    y: p.y + 200,
                    parent: Some(i),
                    join: 1000,
                    trunk: true,
                    carrier: p.carrier,
                    base: (p.x, p.y),
                    thick: 22,
                    kind: Leaves,
                    vigor: 3,
                    planted: self.frame,
                    stock: 2,
                    ..Default::default()
                });
                self.sites[i].carrier = None;
                self.study(
                    8,
                    p.carrier,
                    Some(i),
                    "A second tree took root in the light.",
                );
            }
            Plant => {
                if price == 4 {
                    self.seeds -= 1;
                    self.study(
                        2,
                        None,
                        Some(i),
                        "A fruit eater brought the seed for this planting.",
                    );
                }
                let s = &mut self.sites[i];
                s.graft = true;
                s.sprouts = 5;
                s.stock = 4;
                s.vigor = 4;
                s.planted = self.frame;
                s.kind = if i >= BANK {
                    Berries
                } else if s.depth > 0 {
                    Reeds
                } else {
                    Thicket
                };
            }
        }
        self.fields();
        if tool == Grow {
            self.bare_since = None;
        } else if tool == Cut
            && i >= BANK
            && p.kind != Snag
            && self.record.len() > self.health_from
            && self.sites[BANK..]
                .iter()
                .all(|s| s.trunk || matches!(s.kind, Snag | Empty))
        {
            self.bare_since.get_or_insert(self.frame);
        }
        true
    }
}
