use super::*;

// Fictional visitors exercise the rules independently of anyone's photos.
pub(crate) fn cast() -> Vec<Trait> {
    [
        ("perch", "low", "hole", "seeds", 25),
        ("perch", "mid", "cup", "bugs fruit", 40),
        ("walk", "ground", "cup", "fruit bugs", 75),
        ("climb", "trunk", "hole", "bugs", 55),
        ("dive", "low", "burrow", "fish", 35),
        ("wade", "low", "platform", "fish mud", 550),
        ("walk", "ground", "ground", "mud bugs", 60),
        ("perch", "low", "reed", "seeds bugs", 70),
        ("hunt", "high", "largeHole", "prey", 400),
        ("fly", "sky", "hole", "bugs", 45),
    ]
    .into_iter()
    .cycle()
    .take(24)
    .enumerate()
    .map(|(i, (guild, level, nest, food, mass))| Trait {
        name: format!("Visitor {i}"),
        proper: false,
        latin: String::new(),
        song: None,
        mass,
        social: (i % 4) as i32,
        night: guild == "hunt",
        migrant: (i / 10) as u8,
        food: food.split_whitespace().map(str::to_owned).collect(),
        level: level.into(),
        nest: nest.into(),
        guild: guild.into(),
    })
    .collect()
}

fn check(w: &World, initial: &World, cast: &[Trait]) {
    // Includes purchases, storage overflow and costs clipped by an empty store.
    for (old, now, flow) in [
        (initial.sap, w.sap, &w.sugar),
        (initial.water, w.water, &w.rain),
    ] {
        assert!(now >= 0 && flow.gain >= 0 && flow.loss >= 0 && flow.spill >= 0);
        assert_eq!(old + flow.gain, now + flow.loss + flow.spill);
    }
    let mut seats = [false; MAX];
    let mut nests = [false; MAX];
    let mut seen = 0;
    let mut families = 0;
    let mut broods = 0;
    assert_eq!(w.birds.len(), cast.len());
    for (b, t) in w.birds.iter().zip(cast) {
        assert_eq!(b.first.is_some(), b.visits > 0);
        assert_eq!(b.seat.is_some(), b.source.is_some());
        if let Some(i) = b.seat {
            assert!(!seats[i], "Two birds on seat {i} at {}", w.frame);
            seats[i] = true;
            assert!(b.since <= w.frame && w.frame < b.until);
            let p = b.source.unwrap();
            assert_ne!(w.sites[i].kind, Kind::Empty);
            assert_ne!(w.sites[p].kind, Kind::Empty);
            if matches!(b.reason, Reason::Feed | Reason::Diverted | Reason::Brood) {
                assert!(t.eats(&b.fed));
            }
        }
        if let Some(i) = b.home {
            assert!(!nests[i], "Two families in nest {i} at {}", w.frame);
            nests[i] = true;
            assert_ne!(w.sites[i].kind, Kind::Empty);
        }
        seen += u32::from(b.first.is_some());
        families += u32::from(b.broods > 0);
        broods += b.broods;
    }
    assert_eq!((w.seen, w.families, w.trees), (seen, families, broods));
    for (i, site) in w.sites.iter().enumerate() {
        if i >= BANK && site.kind != Kind::Empty {
            // Each living or broken limb has an unbroken path to a root.
            let mut k = i;
            let mut traversed = 0;
            while k >= BANK {
                assert!(w.open(k));
                k = w.sites[k].parent.unwrap();
                traversed += 1;
                assert!(traversed <= w.sites.len() - BANK);
            }
            assert!(w.open(k));
        }
    }
}

fn edit(tool: Tool, site: usize) -> Input {
    Input {
        tool,
        site,
        x: 0,
        y: 0,
        at: 1000,
    }
}

// Use arbitrary lists and orders of traits, including an empty shore.
#[test]
fn random_trees_conserve_resources_and_replay() {
    let mut cast = cast();
    for seed in 0..8 {
        if seed == 7 {
            cast.clear();
        } else {
            cast.reverse();
        }
        let initial = World::new(seed, &cast);
        let mut w = initial.clone();
        let mut saved: Option<World> = None;
        for turn in 0..(YEAR * 7 / PULSE) {
            // Mix taps on the same frame and jumps straddling a pulse boundary.
            let roll = |key| dice(seed, turn, key);
            let dt = 1 + roll(0) % (2 * PULSE);
            w.advance(dt, &cast);
            check(&w, &initial, &cast);
            if turn % 4 == 0 {
                for key in 1..=2 {
                    let r = roll(key);
                    let input = if r % 2 == 0 {
                        let site = BANK + roll(key + 2) as usize % (w.sites.len() - BANK);
                        let p = w.sites[site];
                        let tool = match (r / 2) % 6 {
                            0 => Tool::Cut,
                            1 => Tool::Plant,
                            _ => Tool::Grow,
                        };
                        Input {
                            site,
                            tool,
                            x: p.x + (roll(key + 4) % 591) as i32 - 295,
                            y: p.y + (roll(key + 6) % 320) as i32 - 40,
                            at: (roll(key + 8) % 1001) as i32,
                        }
                    } else {
                        let site = (CENTER as i32 - w.reach
                            + (roll(key + 2) % (2 * w.reach + 1) as u32) as i32)
                            as usize;
                        edit(
                            [Tool::Dig, Tool::Raise, Tool::Cut, Tool::Plant][(r as usize / 2) % 4],
                            site,
                        )
                    };
                    let before = w.sap;
                    let price = w.check(input);
                    if w.apply(input, &cast) {
                        assert_eq!(w.sap, before - price.unwrap());

                        assert_eq!(w.record.last(), Some(&(w.frame, input)));
                        if let Some(resumed) = &mut saved {
                            resumed.advance(w.frame - resumed.frame, &cast);
                            assert!(resumed.apply(input, &cast));
                        }
                    } else {
                        assert!(price.is_err());
                        assert_eq!(w.sap, before);
                    }
                    check(&w, &initial, &cast);
                }
            }
            if saved.is_none() && w.frame > YEAR {
                let snapshot = serde_json::to_vec(&w).unwrap();
                saved = Some(serde_json::from_slice(&snapshot).unwrap());
            }
        }
        let mut resumed = saved.unwrap();
        resumed.advance(w.frame - resumed.frame, &cast);
        assert_eq!(resumed, w);
        assert_eq!(World::replay(seed, &cast, &w.record, w.frame).unwrap(), w);
    }
}

#[test]
fn malformed_records_and_impossible_taps_do_nothing() {
    let cast = cast();
    let mut w = World::new(73, &cast);
    let initial = w.clone();

    let dig = edit(Tool::Dig, CENTER - 1);
    let far = Input {
        x: i32::MIN,
        y: i32::MAX,
        ..edit(Tool::Grow, BANK)
    };
    for bad in [
        edit(Tool::Dig, usize::MAX),
        edit(Tool::Dig, BANK),
        edit(Tool::Grow, CENTER - 1),
        edit(Tool::Cut, BANK),
        far,
    ] {
        assert!(!w.apply(bad, &cast));
        assert_eq!(w, initial);
        assert!(World::replay(w.seed, &cast, &[(0, bad)], 0).is_none());
    }
    for (record, end) in [
        (vec![(1, dig)], 0),
        (vec![(1, dig), (0, dig)], 1),
        (vec![(0, dig); LIMIT + 1], 0),
        (vec![], LAST + 1),
    ] {
        assert!(World::replay(w.seed, &cast, &record, end).is_none());
    }
}

#[test]
fn even_after_a_century_a_bare_trunk_can_start_over() {
    let cast = cast();
    let initial = World::new(11, &cast);
    let mut w = initial.clone();
    for year in 1..=100 {
        // Exhaust the reserve and remove everything that can be removed.
        for site in 0..BANK {
            w.apply(edit(Tool::Dig, site), &cast);
            w.apply(edit(Tool::Raise, site), &cast);
        }
        for site in 0..w.sites.len() {
            w.apply(edit(Tool::Cut, site), &cast);
            w.apply(edit(Tool::Cut, site), &cast);
        }
        assert!(w.sites[BANK..]
            .iter()
            .all(|s| s.kind == Kind::Empty || s.trunk));
        check(&w, &initial, &cast);
        w.advance(YEAR / 2, &cast);
        let trunk = w.sites[BANK];
        let shoot = Input {
            x: trunk.x - 180,
            y: trunk.y + 100,
            ..edit(Tool::Grow, BANK)
        };
        assert!(w.apply(shoot, &cast), "Year {year}: {:?}", w.check(shoot));
        w.advance(YEAR / 2, &cast);
        check(&w, &initial, &cast);
    }
}

// A controlled dawn. Keep light, food and arrival lanes unchanged and only
// move a branch across the line from this seat to the nearer pool.
fn fishing() -> (World, Vec<Trait>) {
    let cast = vec![Trait {
        proper: false,
        song: None,
        name: "Diver".into(),
        latin: String::new(),
        mass: 40,
        food: vec!["fish".into()],
        social: 1,
        night: false,
        migrant: 0,
        guild: "dive".into(),
        level: "low".into(),
        nest: "burrow".into(),
    }];
    let mut w = World::new(0, &cast);
    w.sites.truncate(BANK);
    for s in &mut w.sites {
        s.radius = 0;
        s.stock = 0
    }
    for i in [CENTER - 2, CENTER + 2] {
        let s = &mut w.sites[i];
        s.kind = Kind::Pool;
        s.y = -70;
        s.stock = 3;
    }
    w.sites.push(Site {
        x: 95,
        y: 215,
        base: (42, 190),
        thick: 24,
        kind: Kind::Fork,
        lane: 10,
        ..Default::default()
    });
    (w, cast)
}

#[test]
fn the_birds_map_separates_a_perch_from_the_food_it_can_reach() {
    let (mut w, cast) = fishing();
    let pool = CENTER + 2;
    let shore = CENTER + 1;
    w.sites[shore].kind = Kind::Bank;
    w.sites[shore].lane = 10;
    let flags = |w: &World, i: usize| {
        let p = w.point(i);
        w.bird_marks(0, &cast)
            .iter()
            .find(|m| m["x"] == p.0 && m["y"] == p.1)
            .unwrap()["step"]
            .as_u64()
            .unwrap()
    };
    let before = w.clone();
    assert_eq!(flags(&w, BANK), 1);
    assert_eq!(flags(&w, pool), 2);
    assert_eq!(flags(&w, shore), 4);
    let clear = w.bird_reason(0, pool, &cast);
    assert_eq!(w, before);
    w.sites.push(Site {
        kind: Kind::Leaves,
        shade_x: 126,
        shade_y: 110,
        radius: 60,
        ..Default::default()
    });
    assert_eq!(flags(&w, pool), 2);
    assert_ne!(w.bird_reason(0, pool, &cast), clear);
    w.advance(PULSE, &cast);
    let miss = w.birds[0].missed.as_ref().unwrap();
    assert!(w
        .flight_marks()
        .iter()
        .any(|m| m["step"] == 2 && m["u"] == miss.hit.0 && m["v"] == miss.hit.1));
    assert!(w.flight_reason(pool, &cast).contains(&miss.cause(&cast)));
    w.advance(PULSE, &cast);
    assert_eq!(flags(&w, BANK), 1, "A bird does not block itself.");
    assert!(w
        .flight_marks()
        .iter()
        .any(|m| m["step"] == 1 && m["u"] == w.point(CENTER - 2).0));
}

#[test]
fn a_new_day_replaces_yesterdays_routes() {
    let (mut w, cast) = fishing();
    w.advance(PULSE, &cast);
    let marks = w.flight_marks();
    assert!(!marks.is_empty());
    w.sites[BANK].x += 40;
    assert_eq!(w.flight_marks(), marks);
    // Keep every visitor away over the day boundary.
    w.birds[0].until = 2 * DAY;
    w.advance(DAY - PULSE, &cast);
    assert!(w.flight_marks().is_empty());
}

#[test]
fn the_clear_dive_can_cross_the_trunk() {
    let (mut w, cast) = fishing();
    let mut clear = w.clone();
    clear.advance(PULSE, &cast);
    assert_eq!(clear.birds[0].source, Some(CENTER + 2));
    w.sites.push(Site {
        kind: Kind::Leaves,
        shade_x: 126,
        shade_y: 110,
        radius: 60,
        ..Default::default()
    });
    w.advance(PULSE, &cast);
    let b = &w.birds[0];
    assert_eq!(b.blocked, Some(BANK + 1));
    assert_eq!(b.goal, Some(CENTER + 2));
    assert!(b.seat.is_none());
    w.advance(PULSE, &cast);
    assert_eq!(w.birds[0].seat, clear.birds[0].seat);
    assert_eq!(w.birds[0].source, Some(CENTER - 2));
    assert_eq!(w.sites[CENTER + 2].stock, clear.sites[CENTER + 2].stock + 1);
}

#[test]
fn narrow_approach_can_delay_a_bird_at_an_empty_seat() {
    let (mut w, mut cast) = fishing();
    cast.push(cast[0].clone());
    w.birds.push(Bird::default());
    w.sites.push(Site {
        x: 218,
        base: (168, 213),
        ..w.sites[BANK]
    });
    let mut narrow = w.clone();
    narrow.sites[BANK].lane = 4;
    for game in [&mut w, &mut narrow] {
        game.advance(3 * PULSE, &cast);
    }
    let seated = |w: &World| w.birds.iter().filter(|b| b.seat.is_some()).count();
    assert_eq!(seated(&w), 2);
    assert_eq!(seated(&narrow), 1);
    assert!(narrow.birds.iter().any(|b| b.wait > 0));
    narrow.advance(PULSE, &cast);
    assert_eq!(seated(&narrow), 2);
}

#[test]
fn the_scene_can_recover_a_missed_flight_after_a_cut() {
    let cast = cast();
    let mut w = World::new(2, &cast);
    for _ in 0..2 {
        assert!(w.apply(edit(Tool::Dig, CENTER - 3), &cast));
    }
    w.advance(DAY, &cast);
    let Some((j, miss)) = w
        .birds
        .iter()
        .enumerate()
        .find_map(|(j, b)| b.missed.clone().map(|m| (j, m)))
    else {
        panic!("No test flight in a day of competition for a single pool.")
    };
    w.apply(edit(Tool::Cut, BANK + 2), &cast);
    let n = w.record.partition_point(|(at, _)| *at < miss.frame);
    let then = World::replay(w.seed, &cast, &w.record[..n], miss.frame).unwrap();
    assert_eq!(then.birds[j].missed.as_ref(), Some(&miss));
    let o = scene::Options {
        follow: Some(j),
        progress: 45,
        ..Default::default()
    };
    let scene = then.picture(&cast, &[], &o);
    assert!(scene.routes.iter().any(|r| (r[2], r[3]) == miss.hit));
}

#[test]
fn a_new_crown_cannot_erase_the_history_of_the_old_one() {
    let cast = cast();
    let mut w = World::new(5, &cast);
    w.advance(YEAR * 3, &cast);
    let rings = w.rings.clone();
    assert_eq!(rings.iter().map(|r| r.raised).sum::<u32>(), w.trees);
    assert_eq!(rings.iter().map(|r| r.lost).sum::<u32>(), w.failed);
    assert!(w.apply(edit(Tool::Cut, BANK + 1), &cast));
    assert_eq!(w.rings, rings);
    let replay = World::replay(w.seed, &cast, &w.record, w.frame).unwrap();
    assert_eq!(w, replay);
}

#[test]
fn asking_for_a_preview_preserves_the_world() {
    let cast = cast();
    let mut w = World::new(3, &cast);
    w.advance(DAY / 2, &cast);
    let before = w.clone();
    let b = w.sites[BANK];
    let tap = scene::Gesture {
        start: [b.x, b.y],
        end: [b.x + 217, b.y - 56],
        radius: 48,
        tool: Some(Tool::Grow),
        lens: String::new(),
        bird: None,
    };
    let result = w.gesture(tap, &cast, &[]);
    let input = serde_json::from_value(result["input"].clone()).unwrap();
    assert_eq!(w, before);
    let cost = w.check(input).unwrap();
    assert!(w.apply(input, &cast));
    assert_eq!(w.sap, before.sap - cost);
    assert_eq!(w.limb_count(), before.limb_count() + 1);
}

#[test]
fn the_daughter_tree_requires_a_real_journey_and_years_of_light() {
    // One visitor carries a seed west from another meal. The land over
    // the roots can be equally damp and still has no seed.
    let mut w = World::new(77, &[]);
    w.birds.push(Bird::default());
    let site = CENTER - 6;
    w.sites[site].wet = 6;
    w.sites[site].light = 8;
    let mut perch = w.sites[BANK + 1];
    let (a, b) = w.point(BANK + 1);
    perch.x += w.sites[site].x - a;
    perch.y += 200 - b;
    w.sites.push(perch);
    let at = w.sites.len() - 1;
    w.scatter(0, at, "fruit");
    assert_eq!(w.sites[site].carrier, None);
    w.scatter(0, at, "bugs");
    assert_eq!(w.sites[site].carrier, Some(0));
    // Keep the experiment independent of the cast and the weather.
    w.birds.clear();
    w.frame = FIRST_GROVE * YEAR;
    w.sites[site].light = 0;
    w.cycle(&[]);
    assert_eq!(w.sites[site].growth, 0);
    w.sites[site].depth = 10;
    w.cycle(&[]);
    assert_eq!(w.sites[site].growth, 0);
    for _ in 0..ROOTED {
        w.sites[site].depth = 0;
        w.sites[site].light = 9;
        w.cycle(&[]);
    }
    w.sites[site].light = 9;
    assert!(w.sapling(site));
    let q = CENTER + 6;
    assert!(!w.sapling(q));
    w.sap = 32;
    assert!(w.apply(edit(Tool::Plant, site), &[]));
    w.sites[q].carrier = Some(0);
    w.sites[q].growth = ROOTED;
    w.sites[q].light = 9;
    assert!(!w.sapling(q));
    assert_eq!(w.sites.iter().filter(|s| s.trunk).count(), 2);
}

#[test]
fn a_new_hole_in_an_old_snag_stays_small() {
    let mut w = World::new(91, &[]);
    assert!(w.apply(edit(Tool::Cut, BANK + 1), &[]));
    w.advance(4 * YEAR, &[]);
    let hole = w.sites[BANK + 1];
    assert_eq!(hole.hole, 1);
    let until = hole.deep_at().unwrap();
    w.advance(until - w.frame - PULSE, &[]);
    assert_eq!(w.sites[BANK + 1].hole, 1);
    w.advance(PULSE, &[]);
    assert_eq!(w.sites[BANK + 1].hole, 2);
}

#[test]
fn a_busy_landing_points_to_food_this_bird_can_reach() {
    let cast = cast();
    let mut w = World::new(2, &cast);
    let shore = CENTER - 4;
    w.birds[0].seat = Some(shore);
    w.failed_flight(2, shore, shore, shore, false);
    let before = w.clone();
    let h = w.spring(
        scene::Reading {
            help: true,
            ..Default::default()
        },
        &cast,
        &[],
    );
    assert_eq!(before, w);
    let action = h["action"].as_str().unwrap();
    let i = (0..BANK)
        .find(|&i| serde_json::json!(w.point(i)) == h["target"])
        .unwrap();
    if let Ok(tool) = serde_json::from_value(h["action"].clone()) {
        assert!(w.apply(edit(tool, i), &cast));
    } else {
        assert_eq!(action, "eyes/2", "{h}");
    }
    assert_eq!(Some(i), w.feeding_spot(2, &cast, shore));
    assert_ne!(i, shore);
}

#[test]
fn the_last_cut_allows_six_days_to_regrow_and_a_save_can_be_reused() {
    let cast = cast();
    let mut w = World::new(4, &cast);
    w.advance(121, &cast);
    for site in BANK + 1..w.sites.len() {
        w.apply(edit(Tool::Cut, site), &cast);
    }
    assert!(w.health().unwrap().contains("6 days"));
    let save = w.save();
    w.advance(6 * DAY - 1, &cast);
    assert!(!w.dead());
    assert!(w.health().unwrap().contains("Last day"));
    let shoot = Input {
        x: -180,
        y: w.sites[BANK].y + 100,
        ..edit(Tool::Grow, BANK)
    };
    let mut rescued = w.clone();
    assert!(rescued.apply(shoot, &cast));
    rescued.advance(YEAR, &cast);
    assert!(rescued.health().is_none());
    w.advance(YEAR, &cast);
    assert!(w.dead());
    assert_eq!(w.frame, 121 + 6 * DAY);
    assert!(!w.apply(shoot, &cast));
    assert_eq!(w.save().replay(&cast).unwrap(), w);
    let mut too_late = w.save();
    too_late.frame += 1;
    assert!(too_late.replay(&cast).is_none());
    for _ in 0..2 {
        let mut restored = save.replay(&cast).unwrap();
        assert!(!restored.dead());
        assert!(restored.apply(shoot, &cast));
        assert!(restored.health().is_none());
    }
    assert!(!w.rewind(&cast, w.record.len() - 1, 121).unwrap().dead());
    let mut old = save;
    old.version = 4;
    old.frame += YEAR;
    let past = old.replay(&cast).unwrap();
    assert!(past.health().is_none());
    assert_eq!(past.save().replay(&cast).unwrap(), past);
}

#[test]
fn weather_alone_never_kills_a_tree() {
    let mut w = World::new(2, &[]);
    w.advance(100 * YEAR, &[]);
    assert_eq!(w.frame, 100 * YEAR);
    assert!(w.health().is_none());
}
