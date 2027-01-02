//! cargo test --release --lib trial::gifts -- --ignored --nocapture
//! Each pair shares every gesture and weather draw through the pulse
//! preceding the first visit that unlocked the ability.
use super::*;
use Kind::*;
use Tool::*;

const FIRST: u32 = 301;
const N: u32 = 24;
const YEARS: u32 = 16;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Plan {
    Orchard,
    Wetland,
    Mixed,
}

fn tend(w: &World, plan: Plan) -> Option<Input> {
    let edit = |tool, site| Input {
        tool,
        site,
        x: 0,
        y: 0,
        at: 1000,
    };
    let allowed = |a| {
        w.check(a).is_ok_and(|cost| {
            cost + if w.year() == 1 {
                0
            } else if w.season() >= 2 {
                18
            } else {
                4
            } <= w.sap
        })
    };
    // A deep pool with a reed bed and a bare shelf. Keep the low perch
    // above the western pool. Let some of the other shallows go wild.
    if plan != Plan::Orchard {
        for d in [-4_i32, 4] {
            let at = |off| (CENTER as i32 + d + off) as usize;
            let sign = d.signum();
            for (off, target) in [(0, -42), (sign, 0), (-sign, 0), (2 * sign, 0)] {
                let i = at(off);
                if w.sites[i].y > target && allowed(edit(Dig, i)) {
                    return Some(edit(Dig, i));
                }
            }
            let i = at(sign);
            if w.sites[i].kind == Shallows && allowed(edit(Plant, i)) {
                return Some(edit(Plant, i));
            }
        }
    }
    let limbs = w.limb_count();
    let live = || {
        w.sites
            .iter()
            .enumerate()
            .skip(BANK + 1)
            .filter(|(_, s)| !matches!(s.kind, Snag | Empty))
    };
    if plan != Plan::Wetland {
        for i in [CENTER + 1, CENTER - 2] {
            if matches!(w.sites[i].kind, Meadow | Bare) && allowed(edit(Plant, i)) {
                return Some(edit(Plant, i));
            }
        }
        let fruit = live().filter(|(_, s)| s.kind == Berries).count();
        if fruit < 2 + limbs / if plan == Plan::Mixed { 6 } else { 4 } {
            if let Some((i, _)) = live()
                .filter(|(i, s)| s.kind == Leaves && s.y > 250 && allowed(edit(Plant, *i)))
                .max_by_key(|(_, s)| s.light)
            {
                return Some(edit(Plant, i));
            }
        }
    }
    if limbs >= (8 + 2 * w.year() as usize).min(36) {
        return None;
    }
    // Leave room between tips. Let a dipping spray screen a cup nest.
    let mut best = None;
    let mut score = 0;
    for (i, s) in live().filter(|(_, s)| s.y >= 250) {
        for (dx, dy) in [(-213, 94), (213, 94), (-212, -105), (212, -105), (18, 243)] {
            let a = Input {
                tool: Grow,
                site: i,
                x: s.x + dx,
                y: s.y + dy,
                at: 880,
            };
            if !allowed(a) {
                continue;
            }
            let room = live()
                .map(|(_, b)| (a.x - b.x).abs() + (a.y - b.y).abs())
                .min()
                .unwrap_or(0);
            let value = room
                + s.light * 3
                + if dy < 0 && !live().any(|(_, b)| b.y < b.base.1) {
                    300
                } else {
                    0
                };
            if value > score {
                best = Some(a);
                score = value
            }
        }
    }
    best
}

const METRICS: [&str; 12] = [
    "Empty fruit cycles",
    "Low water cycles",
    "Winter fruit meals",
    "Ivy water demand",
    "Water released",
    "Reed expansions",
    "Open shallow cycles",
    "Dry roots cycles",
    "Missed flights",
    "Lost nests",
    "Broods",
    "Broken limbs",
];
type Counts = [i32; METRICS.len()];
fn counters(w: &World) -> Counts {
    let g = &w.gifts;
    [
        g.hunger as i32,
        g.dry as i32,
        0,
        g.gardens_drink as i32,
        g.released as i32,
        g.spread as i32,
        0,
        0,
        w.birds.iter().map(|b| b.misses as i32).sum(),
        w.failed as i32,
        w.trees as i32,
        w.damage as i32,
    ]
}

fn follow(mut w: World, cast: &[Trait], bit: u8, allow: bool) -> Counts {
    let before = counters(&w);
    if !allow {
        w.gifts.blocked = bit
    }
    let (mut meals, mut shallow, mut dry) = (0, 0, 0);
    for _ in 0..2 * YEAR / PULSE {
        w.advance(PULSE, cast);
        if w.season() == 3 {
            meals += w
                .birds
                .iter()
                .filter(|b| b.since == w.frame && b.fed == "fruit" && b.reason != Reason::Sleep)
                .count() as i32;
        }
        if w.pulse() % 6 == 0 {
            shallow += w.sites[..BANK]
                .iter()
                .filter(|s| s.kind == Shallows)
                .count() as i32;
            dry += i32::from(w.water == 0);
        }
    }
    assert_eq!(
        if bit == 1 {
            w.gifts.ivy.is_some()
        } else {
            w.gifts.marsh.is_some()
        },
        allow
    );
    let mut counts = counters(&w);
    for (v, base) in counts.iter_mut().zip(before) {
        *v -= base
    }
    counts[2] = meals;
    counts[6] = shallow;
    counts[7] = dry;
    counts
}

#[derive(Default)]
struct Pairs {
    shortage: usize,
    times: Vec<u32>,
    wait: Vec<u32>,
    paired: Vec<(Counts, Counts)>,
}
impl Pairs {
    fn report(&mut self, label: &str) {
        let n = self.paired.len();
        println!(
            "{label}: {} of {N} experienced shortage, {n} earned the ability.",
            self.shortage
        );
        if n == 0 {
            return;
        }
        self.times.sort_unstable();
        self.wait.sort_unstable();
        let minutes = |frames: u32| frames as f64 / (60 * SECOND) as f64;
        let median = |v: &[u32]| (minutes(v[(n - 1) / 2]) + minutes(v[n / 2])) / 2.;
        println!("  First, median and last unlock (minutes): {:.1}, {:.1}, {:.1}. First shortage strictly earlier in {}/{}; median lead {:.1} min.",
          minutes(self.times[0]),median(&self.times),minutes(self.times[n-1]),
          self.wait.iter().filter(|&&t|t>0).count(),n,median(&self.wait));
        println!("  Two years untouched     on     off   on > off   on < off");
        for (k, name) in METRICS.iter().enumerate() {
            let (mut on, mut off, mut more, mut less) = (0, 0, 0, 0);
            for (a, b) in &self.paired {
                on += a[k];
                off += b[k];
                more += i32::from(a[k] > b[k]);
                less += i32::from(a[k] < b[k]);
            }
            println!(
                "  {name:21} {:6.1} {:6.1} {more:8} {less:10}",
                on as f64 / n as f64,
                off as f64 / n as f64
            );
        }
    }
}

#[test]
#[ignore = "Matched counterfactuals for the release build"]
fn gifts() {
    let cast: Vec<Trait> = crate::tests::cast();
    println!("Seeds {FIRST}..={}, {YEARS} years. Only gestures. Six resource cycles per day, eight days per year.",FIRST+N-1);
    for plan in [Plan::Orchard, Plan::Wetland, Plan::Mixed] {
        let mut pairs = [Pairs::default(), Pairs::default()];
        let (mut both, mut ivy_first) = (0, 0);
        for seed in FIRST..FIRST + N {
            let mut w = World::new(seed, &cast);
            let mut hint = [None, None];
            while w.frame < YEARS * YEAR {
                let interval = if w.year() == 1 { DAY / 4 } else { DAY };
                if w.frame.is_multiple_of(interval) {
                    if let Some(input) = tend(&w, plan) {
                        assert!(w.apply(input, &cast))
                    }
                }
                w.advance(PULSE, &cast);
                for (i, n) in [w.gifts.hunger, w.gifts.dry].into_iter().enumerate() {
                    if n > 0 && hint[i].is_none() {
                        hint[i] = Some(w.frame);
                        pairs[i].shortage += 1
                    }
                }
            }
            if let (Some(a), Some(b)) = (&w.gifts.ivy, &w.gifts.marsh) {
                both += 1;
                ivy_first += i32::from(a.frame < b.frame);
            }
            for (i, note) in [&w.gifts.ivy, &w.gifts.marsh].into_iter().enumerate() {
                let Some(event) = note else { continue };
                let time = event.frame;
                let prefix = w.record.partition_point(|(at, _)| *at < time);
                let before = w.rewind(&cast, prefix, time - PULSE).unwrap();
                let mut earned = before.clone();
                earned.advance(PULSE, &cast);
                let j = event.bird.unwrap();
                if i == 0 {
                    assert_eq!(&earned.gifts.ivy, note);
                    assert!(
                        earned.gifts.hunger >= 4
                            && earned.birds[j].family.is_some_and(|y| y < earned.year())
                    );
                } else {
                    assert_eq!(&earned.gifts.marsh, note);
                    assert!(earned.gifts.dry >= 3);
                }
                let p = &mut pairs[i];
                p.times.push(time);
                p.wait.push(time - hint[i].unwrap());
                let on = follow(before.clone(), &cast, 1 << i, true);
                let off = follow(before, &cast, 1 << i, false);
                p.paired.push((on, off));
            }
        }
        println!("\n{plan:?}: {both} earned both, {ivy_first} got ivy first.");
        pairs[0].report("Ivy");
        pairs[1].report("Rain garden");
    }
}

// A gardener who follows the hints. The high graft and two low thickets
// are close to cover. One pool gets reeds along the outside edge and a
// separate open shelf on the inside, under the first low perch.
fn early_garden(w: &World) -> Option<Input> {
    let edit = |tool, site| Input {
        tool,
        site,
        x: 0,
        y: 0,
        at: 1000,
    };
    for (tool, site) in [
        (Plant, BANK + 4),
        (Dig, CENTER - 4),
        (Dig, CENTER - 4),
        (Dig, CENTER - 5),
        (Plant, CENTER - 5),
        (Plant, CENTER + 1),
        (Plant, CENTER - 2),
        (Dig, CENTER - 3),
    ] {
        let a = edit(tool, site);
        let spot = w.sites[site];
        let need = match tool {
            Dig if site == CENTER - 4 => spot.y > -42,
            Dig => spot.y > 0,
            Plant if site == CENTER - 5 => spot.kind == Shallows,
            Plant if site < BANK => matches!(spot.kind, Meadow | Bare),
            Plant => spot.kind == Leaves,
            _ => false,
        };
        if need && w.check(a).is_ok() {
            return Some(a);
        }
    }
    None
}

#[test]
#[ignore = "Early gifts on held-out coasts"]
fn first_evening() {
    let cast: Vec<Trait> = crate::tests::cast();
    for (first, old, spring) in [
        (601, true, false),
        (601, false, false),
        (901, true, true),
        (901, false, true),
    ] {
        let n = 128;
        let both = evening_sample(&cast, first, n, old, spring);
        if !old {
            assert!(both * 10 >= 9 * n);
        }
    }
}

#[test]
fn opening_shore_can_earn_both_by_half_an_hour() {
    let cast: Vec<Trait> = crate::tests::cast();
    assert_eq!(evening_sample(&cast, 2, 1, false, true), 1);
}

fn evening_sample(cast: &[Trait], first: u32, n: u32, old: bool, spring: bool) -> u32 {
    let limit = 30 * 60 * SECOND;
    let mut both = 0;
    let mut by_twenty = 0;
    let mut ivy = vec![];
    let mut marsh = vec![];
    for seed in first..first + n {
        let mut w = World::new(seed, cast);
        // Compare equal starts under each set of rules, without importing
        // a save or changing any habitat or resource.
        w.before_v4 = old;
        if spring {
            w.advance(8 * SECOND, cast);
            assert!(w.apply(
                Input {
                    tool: Grow,
                    site: BANK,
                    x: 230,
                    y: 260,
                    at: 1000
                },
                cast
            ));
            for _ in 0..2 {
                w.advance(4 * SECOND, cast);
                assert!(w.apply(
                    Input {
                        tool: Dig,
                        site: CENTER - 4,
                        x: 0,
                        y: 0,
                        at: 1000
                    },
                    cast
                ));
            }
        }
        while w.frame < limit {
            if w.frame.is_multiple_of(DAY / 4) {
                if let Some(a) = early_garden(&w) {
                    assert!(w.apply(a, cast))
                }
            }
            w.advance(PULSE, cast);
            if w.gifts.ivy.is_some() && w.gifts.marsh.is_some() {
                both += 1;
                by_twenty += u32::from(w.frame <= 20 * 60 * SECOND);
                break;
            }
        }
        if let Some(g) = w.gifts.ivy {
            ivy.push(g.frame)
        }
        if let Some(g) = w.gifts.marsh {
            marsh.push(g.frame)
        }
    }
    println!(
        "Seeds {first}..{}, previous rules {old}, spring {spring}. Both by minute 20 on {by_twenty}, by minute 30 on {both} of {n} shores.",
        first + n - 1
    );
    for (name, times) in [("Winter ivy", &mut ivy), ("Rain garden", &mut marsh)] {
        times.sort_unstable();
        let k = times.len();
        if k > 0 {
            let mins = |i: usize| times[i] as f64 / (60 * SECOND) as f64;
            println!(
                "{name}: {k}/{n}. First, median and last by then (min): {:.1}, {:.1}, {:.1}.",
                mins(0),
                (mins((k - 1) / 2) + mins(k / 2)) / 2.,
                mins(k - 1)
            );
        }
    }
    both
}
