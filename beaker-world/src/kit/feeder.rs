//! The game of visitors that come to a feeder: see `visit.rs`.

use beaker_collage::geometry::{Dice, Point};
use beaker_collage::traits::Offer;

use super::{Game, Rule, Situation};
use crate::visit::{GAPS, PATIENCE};
use crate::{
    Actor, Bird, Doing, Floor, Goes, Habit, Input, On, Perch, Reason, Record, Spot, State, Surface,
    Taste, Thing, Travel, World, STEPS,
};

pub const FEEDER: Game = Game {
    deal: feeder,
    step: World::step,
    rules: RULES,
    unfinished,
    patience,
    situations: SITUATIONS,
};

/// A species with rounded numbers from the table of `beaker::traits`: its name, its mass in grams, how much of its food are seeds,
/// fruit, nectar, insects, and dead animals, and how much of it is on the ground or on the water, in bushes, and higher up.
pub struct Kind {
    pub name: &'static str,
    grams: f32,
    eats: [f32; 5],
    heights: [f32; 3],
    company: f32,
    grips: bool,
    swims: bool,
}

const fn kind(name: &'static str, grams: f32, eats: [f32; 5], heights: [f32; 3]) -> Kind {
    Kind {
        name,
        grams,
        eats,
        heights,
        company: 0.09,
        grips: true,
        swims: false,
    }
}

/// Birds of gardens, parks and ponds, which eat different things.
pub const KINDS: [Kind; 16] = [
    kind("Blue Tit", 11.0, [0.2, 0.2, 0.1, 0.5, 0.0], [0.1, 0.3, 0.6]),
    kind(
        "Great Tit",
        15.0,
        [0.2, 0.2, 0.1, 0.4, 0.1],
        [0.0, 0.2, 0.8],
    ),
    kind(
        "Greenfinch",
        27.0,
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [0.4, 0.3, 0.3],
    ),
    kind(
        "Dark-eyed Junco",
        18.0,
        [0.7, 0.0, 0.0, 0.3, 0.0],
        [0.6, 0.1, 0.3],
    ),
    Kind {
        company: 0.25,
        ..kind(
            "House Sparrow",
            27.0,
            [0.6, 0.0, 0.0, 0.1, 0.0],
            [0.5, 0.5, 0.0],
        )
    },
    kind(
        "European Robin",
        18.0,
        [0.1, 0.2, 0.0, 0.4, 0.1],
        [0.5, 0.5, 0.0],
    ),
    kind(
        "Red-breasted Nuthatch",
        11.0,
        [0.5, 0.0, 0.0, 0.5, 0.0],
        [0.0, 0.33, 0.67],
    ),
    kind(
        "Downy Woodpecker",
        27.0,
        [0.1, 0.1, 0.0, 0.8, 0.0],
        [0.0, 0.2, 0.8],
    ),
    kind(
        "Baltimore Oriole",
        32.0,
        [0.0, 0.2, 0.2, 0.6, 0.0],
        [0.3, 0.1, 0.6],
    ),
    kind(
        "American Robin",
        79.0,
        [0.0, 0.5, 0.0, 0.5, 0.0],
        [0.2, 0.4, 0.4],
    ),
    kind(
        "Ruby-throated Hummingbird",
        3.0,
        [0.0, 0.0, 0.6, 0.4, 0.0],
        [0.0, 0.4, 0.6],
    ),
    kind("Blue Jay", 95.0, [0.4, 0.2, 0.0, 0.2, 0.0], [0.4, 0.2, 0.4]),
    kind(
        "Mourning Dove",
        114.0,
        [0.9, 0.0, 0.0, 0.0, 0.0],
        [0.6, 0.4, 0.0],
    ),
    kind("Magpie", 237.0, [0.1, 0.1, 0.0, 0.2, 0.2], [0.7, 0.1, 0.2]),
    Kind {
        grips: false,
        company: 0.49,
        ..kind(
            "Wild Turkey",
            6320.0,
            [0.2, 0.2, 0.0, 0.2, 0.0],
            [0.9, 0.1, 0.0],
        )
    },
    Kind {
        grips: false,
        company: 0.36,
        swims: true,
        ..kind(
            "Mallard",
            1100.0,
            [0.3, 0.0, 0.0, 0.3, 0.0],
            [1.0, 0.0, 0.0],
        )
    },
];

impl Kind {
    /// `number` is its position in [`KINDS`].
    fn bird(number: usize, key: u32, home: Point, dice: &mut Dice) -> Bird {
        let Self {
            grams,
            eats: [seeds, fruit, nectar, insects, dead],
            heights,
            company,
            grips,
            swims,
            ..
        } = KINDS[number];
        // Half of the small ones sit on a twig in their photos.
        let usual = match dice.roll() {
            _ if swims => Bird::swims(key, [home.x, home.y]),
            roll if grips && roll < 0.5 => Bird::stays(key, [home.x, home.y]),
            _ => Bird::walks(key, [home.x, home.y]),
        };
        Bird {
            // As in scenes, a pigeon is only about twice as long as a wren.
            size: 0.03 * libm::powf(grams, 0.17),
            half: dice.between(0.6, 1.1),
            high: dice.between(0.8, 1.6),
            reach: dice.between(0.3, 0.9),
            taste: Taste {
                likes: [seeds, fruit, nectar, insects, (insects + dead).min(1.0)],
                heights,
                grams,
                kind: number as u32,
                company,
                grips,
                sits: !swims,
                hides_feet: !swims && dice.roll() < 0.1,
                below: dice.between(0.0, 0.6),
            },
            ..usual
        }
    }
}

/// A random feeder, which closes in the end.
pub fn feeder(seed: u64) -> Record {
    let mut dice = Dice::new(seed);
    let width = dice.between(0.8, 2.0);
    let mut floor = match dice.below(4) {
        0 => Floor::paper(width),
        1 => Floor::lawn(width).brook(0.4 * width, 0.6 * width),
        2 => Floor::lawn(width),
        // Nothing but boughs in front of the sky
        _ => Floor {
            areas: Vec::new(),
            ..Floor::lawn(width)
        },
    };
    let rect = floor.rect;
    for area in &mut floor.areas {
        // Birds can come from outside.
        area.rect.left -= if area.rect.left == rect.left {
            0.5
        } else {
            0.0
        };
        area.rect.right += if area.rect.right == rect.right {
            0.5
        } else {
            0.0
        };
    }
    let food = |dice: &mut Dice| Offer::ALL[dice.below(Offer::ALL.len())];
    let point = |dice: &mut Dice, [top, bottom]: [f32; 2]| {
        Point::new(dice.between(0.0, width), dice.between(top, bottom))
    };
    if !floor.is_paper() {
        let least = usize::from(floor.areas.is_empty());
        for number in 0..least + dice.below(4) {
            let (from, is_broad) = (point(&mut dice, [0.2, 0.8]), dice.roll() < 0.3);
            let way = Point::new(dice.between(0.0, 0.6), dice.between(-0.15, 0.15));
            floor.perches.push(Perch {
                number,
                line: vec![from, from + way],
                holds: [20.0, 60.0, 300.0, 10_000.0][dice.below(4)],
                is_broad,
                near: dice.between(0.8, 1.3),
                offers: (dice.roll() < 0.5).then(|| (food(&mut dice), 1 + dice.below(12) as u32)),
            });
        }
    }
    let mut record = Record::on(floor.clone());
    record.seed = dice.below(1 << 20) as u32;
    for key in 0..1 + dice.below(12) as u32 {
        let (home, kind) = (point(&mut dice, [0.1, 0.9]), dice.below(KINDS.len()));
        record.birds.push(Kind::bird(kind, key, home, &mut dice));
        let habit = Habit {
            faces_left: dice.roll() < 0.5,
            turn: if floor.is_paper() {
                dice.between(-40.0, 40.0)
            } else {
                0.0
            },
            ..Habit::default()
        };
        record.habits.insert(key, habit);
    }
    let put = |dice: &mut Dice| {
        let on_perch = dice.roll() < 0.5 && !floor.perches.is_empty();
        let at = match on_perch {
            true => floor.perches[dice.below(floor.perches.len())].at(dice.roll()),
            false => point(dice, [0.0, 1.0]),
        };
        let (food, count) = (food(dice), 1 + dice.below(9) as u32);
        let at = (dice.roll() < 0.8).then_some(at);
        Input::Put { food, at, count }
    };
    let begin = [0, 0, 90][dice.below(3)];
    record.inputs.push((begin, Input::Open));
    let mut step = begin;
    for _ in 0..1 + dice.below(5) {
        let input = put(&mut dice);
        record.inputs.push((step, input));
        step += [0, 200, 600][dice.below(3)];
    }
    if dice.roll() < 0.2 {
        let tapped = dice.below(12) as u32;
        record.inputs.push((step, Input::Tap(tapped)));
    }
    let end = step + 20 * STEPS + dice.below(40 * STEPS as usize) as u32;
    record.inputs.push((end, Input::Close));
    record
}

fn visitors(world: &World) -> impl Iterator<Item = &Actor> {
    let visits = |actor: &&Actor| actor.bird.mind == crate::Mind::Visits;
    world.birds.iter().filter(visits)
}

/// Each bird that was a visitor already, before and after the step.
fn both<'a>(before: &'a World, after: &'a World) -> impl Iterator<Item = (&'a Actor, &'a Actor)> {
    let all = visitors(after);
    all.filter_map(|new| {
        let mut birds = before.birds.iter();
        let old = birds.find(|old| old.bird.key == new.bird.key)?;
        (old.bird.mind == new.bird.mind).then_some((old, new))
    })
}

/// Visitors that are in their places and not on their way.
fn resting(world: &World) -> impl Iterator<Item = (&Actor, Spot)> {
    visitors(world).filter_map(|actor| {
        let rests = matches!(actor.doing, Doing::Sits(_) | Doing::Picks { .. });
        Some((actor, actor.spot.filter(|_| rests)?))
    })
}

fn portions(things: &[Thing]) -> u32 {
    things.iter().map(|thing| thing.left).sum()
}

/// Whether a state is so far outside of the picture that nobody sees the bird.
fn is_outside(world: &World, bird: &Bird, state: &State) -> bool {
    let (rect, reach) = (world.floor.rect, bird.half * bird.size * state.near);
    state.at.x < rect.left - reach || state.at.x > rect.right + reach
}

const RULES: &[Rule] = &[
    Rule {
        name: "Nobody sits where somebody else is",
        broken: |_, after, _| {
            let all = Vec::from_iter(resting(after));
            let pairs = all.iter().enumerate();
            let mut pairs =
                pairs.flat_map(|(k, one)| all[k + 1..].iter().map(move |two| (one, two)));
            pairs.find_map(|((a, at), (b, there))| {
                /// A bird that walks can stop half a step before or behind its place.
                const LEAST: f32 = 0.6 * GAPS[0];
                // People have put them there in a design.
                let are_home = at.is_home && there.is_home;
                let gap = after.gap(&a.bird, at, &b.bird, there);
                (!are_home && gap < LEAST).then(|| {
                    format!(
                        "birds {} and {} are only {gap:.2} apart",
                        a.bird.key, b.bird.key
                    )
                })
            })
        },
    },
    Rule {
        name: "The food adds up",
        broken: |before, after, _| {
            let eaten = |world: &World| visitors(world).map(|actor| actor.eaten).sum::<u32>();
            let is_new = |thing: &&Thing| thing.key >= before.put;
            let new = after
                .things
                .iter()
                .filter(is_new)
                .map(|thing| thing.left)
                .sum::<u32>();
            let was = portions(&before.things) + eaten(before) + new;
            let is = portions(&after.things) + eaten(after);
            (was != is).then(|| format!("there were {was} bites, and now there are {is}"))
        },
    },
    Rule {
        name: "Birds only eat what they like",
        broken: |before, after, _| {
            both(before, after).find_map(|(_, new)| {
                let Doing::Picks { thing, .. } = new.doing else {
                    return None;
                };
                let all = before.things.iter().chain(&after.things);
                let offer = all
                    .clone()
                    .find(|one| one.key == thing)
                    .map(|one| one.offers);
                let likes = offer.map_or(0.0, |offer| new.bird.taste.likes[offer as usize]);
                (likes < 0.05).then(|| format!("bird {} eats {offer:?}", new.bird.key))
            })
        },
    },
    Rule {
        name: "Whoever leaves is gone",
        broken: |_, after, _| {
            visitors(after).find_map(|actor| {
                let (has_spot, is_there) = (actor.spot.is_some(), actor.state.is_some());
                let is_wrong = match actor.doing {
                    Doing::Away(_) => has_spot || is_there,
                    Doing::Sits(_) | Doing::Picks { .. } => !has_spot || !is_there,
                    _ => false,
                };
                is_wrong.then(|| format!("bird {} is {:?}", actor.bird.key, actor.doing))
            })
        },
    },
    Rule {
        name: "Nobody appears or vanishes in the picture",
        broken: |before, after, _| {
            both(before, after).find_map(|(old, new)| {
                let bird = &new.bird;
                let one = match (&old.state, &new.state) {
                    (None, Some(state)) | (Some(state), None) => state,
                    _ => return None,
                };
                (!is_outside(after, bird, one))
                    .then(|| format!("bird {} is at {:?}", bird.key, one.at))
            })
        },
    },
    Rule {
        name: "Nobody jumps",
        broken: |before, after, _| {
            /// Lengths in a step, in the air and otherwise.
            const MOST: [f32; 2] = [0.25, 0.05];
            both(before, after).find_map(|(old, new)| {
                let (old, state) = (old.state.as_ref()?, new.state.as_ref()?);
                let place = |state: &State| {
                    let up = state.up * new.bird.size * state.near;
                    state.at - Point::new(0.0, up)
                };
                let far = (place(state) - place(old)).length();
                let flies = [old, state]
                    .iter()
                    .any(|one| matches!(one.goes, Goes::Darts { .. }));
                let most = MOST[usize::from(!flies)];
                (far.is_nan() || far > most)
                    .then(|| format!("bird {} went {far:.2} lengths", new.bird.key))
            })
        },
    },
    Rule {
        name: "Birds without visible feet don't stand on the ground",
        broken: |_, after, _| {
            resting(after).find_map(|(actor, spot)| {
                // A bird that was always there can stand behind grass.
                let is_new = spot.perch.is_none() && !spot.is_home;
                let is_wrong = actor.bird.taste.hides_feet && is_new;
                (is_wrong && !after.floor.is_paper())
                    .then(|| format!("bird {} is on the ground", actor.bird.key))
            })
        },
    },
    Rule {
        name: "The last bird waits for another one",
        broken: |before, after, _| {
            let is_empty = !visitors(after).any(|actor| actor.spot.is_some());
            both(before, after)
                .filter(|_| is_empty)
                .find_map(|(old, new)| {
                    let likes = |thing: &Thing| new.bird.taste.likes[thing.offers as usize] > 0.1;
                    let is_food = before.things.iter().any(likes);
                    let waited = (after.step - old.since) as f32 / STEPS as f32;
                    let is_short = waited < PATIENCE[0];
                    let leaves = old.spot.is_some() && new.why == Reason::Full && is_short;
                    (leaves && is_food).then(|| format!("bird {} has left", new.bird.key))
                })
        },
    },
    Rule {
        name: "A perch holds whoever sits on it",
        broken: |_, after, _| {
            resting(after).find_map(|(actor, spot)| {
                let (taste, perch) = (actor.bird.taste, &after.floor.perches[spot.perch?]);
                let holds = taste.grams <= perch.holds && (taste.grips || perch.is_broad);
                (!holds).then(|| format!("bird {} is too heavy or can't hold on", actor.bird.key))
            })
        },
    },
    Rule {
        name: "Birds are where their place is, and can be seen",
        broken: |_, after, _| {
            resting(after).find_map(|(actor, spot)| {
                let state = actor.state.as_ref()?;
                let off = (state.at - spot.goal.at).length();
                let is_seen = after.floor.rect.contains(state.at);
                (off > 1e-3 || !(is_seen || spot.is_home))
                    .then(|| format!("bird {} is at {:?}", actor.bird.key, state.at))
            })
        },
    },
    Rule {
        name: "One bird sets off at a time",
        broken: |before, after, _| {
            let goes = |actor: &Actor| matches!(actor.doing, Doing::Flies(_) | Doing::Goes(_));
            // From a place, or from outside
            let rests = |actor: &Actor| matches!(actor.doing, Doing::Sits(_) | Doing::Away(_));
            let count = both(before, after).filter(|(old, new)| rests(old) && goes(new));
            let count = count.count();
            (count > 1).then(|| format!("{count} birds do"))
        },
    },
];

/// Everybody has to leave after the end.
fn unfinished(world: &World) -> Option<String> {
    let there = visitors(world).filter(|actor| actor.state.is_some());
    let there = Vec::from_iter(there.map(|actor| actor.bird.key));
    (!there.is_empty()).then(|| format!("the birds {there:?} are still there"))
}

/// They leave one after the other, and the slowest ones on foot.
fn patience(world: &World) -> u32 {
    (20 + 12 * world.birds.len() as u32) * STEPS
}

/// Whether a visitor begins to do something in this step for such a reason.
fn does(before: &World, after: &World, is_it: impl Fn(&Actor, &Actor) -> bool) -> bool {
    both(before, after).any(|(old, new)| old.doing != new.doing && is_it(old, new))
}

const SITUATIONS: &[Situation] = &[
    Situation {
        name: "a bird eats on a perch",
        happens: |before, after, _| {
            does(before, after, |_, new| {
                let is_up = new.spot.is_some_and(|spot| spot.perch.is_some());
                is_up && matches!(new.doing, Doing::Picks { .. })
            })
        },
    },
    Situation {
        name: "a bird eats on the floor",
        happens: |before, after, _| {
            let is_floor = !after.floor.is_paper();
            is_floor
                && does(before, after, |_, new| {
                    let is_low = new.spot.is_some_and(|spot| spot.perch.is_none());
                    is_low && matches!(new.doing, Doing::Picks { .. })
                })
        },
    },
    Situation {
        name: "a bird eats in a collage",
        happens: |before, after, _| {
            let picks = |new: &Actor| matches!(new.doing, Doing::Picks { .. });
            after.floor.is_paper() && does(before, after, |_, new| picks(new))
        },
    },
    Situation {
        name: "a bird waits for food that another one has",
        happens: |before, after, _| {
            does(before, after, |_, new| {
                new.state.is_some() && matches!(new.why, Reason::Waits { .. })
            })
        },
    },
    Situation {
        name: "a bird gives way to a heavier one and stays near",
        happens: |before, after, _| {
            does(before, after, |_, new| {
                new.spot.is_some() && matches!(new.why, Reason::GivesWay { .. })
            })
        },
    },
    Situation {
        name: "a bird gives way to a heavier one and leaves",
        happens: |before, after, _| {
            does(before, after, |_, new| {
                new.spot.is_none() && matches!(new.why, Reason::GivesWay { .. })
            })
        },
    },
    Situation {
        name: "a bird leaves because it has eaten enough",
        happens: |before, after, _| {
            does(before, after, |_, new| {
                new.spot.is_none() && new.why == Reason::Full
            })
        },
    },
    Situation {
        name: "the last bird stays for a while",
        happens: |_, after, _| visitors(after).any(|bird| bird.why == Reason::Alone),
    },
    Situation {
        name: "a bird stays away because there is nothing for it",
        happens: |_, after, _| {
            visitors(after).any(|bird| {
                matches!(
                    (bird.doing, bird.why),
                    (Doing::Away(_), Reason::Misses(Some(_)))
                )
            })
        },
    },
    Situation {
        name: "a bird comes on foot",
        happens: |before, after, _| {
            does(before, after, |old, new| {
                let walks = matches!(new.bird.travel, Travel::Walks { .. });
                walks && old.state.is_none() && matches!(new.doing, Doing::Goes(_))
            })
        },
    },
    Situation {
        name: "a bird swims to food",
        happens: |_, after, _| {
            let on_water = |state: &State| state.on == On::Water;
            visitors(after).any(|actor| {
                actor.state.as_ref().is_some_and(on_water)
                    && matches!(actor.doing, Doing::Picks { .. })
            })
        },
    },
    Situation {
        name: "birds that were there before become visitors",
        happens: |before, after, inputs| {
            let was_there = before.birds.iter().any(|actor| actor.state.is_some());
            before.step > 0 && was_there && inputs.contains(&Input::Open) && after.step > 0
        },
    },
    Situation {
        name: "food grows on a twig",
        happens: |_, after, _| after.things.iter().any(|thing| thing.grows),
    },
    Situation {
        name: "there is only water or nothing below the perches",
        happens: |_, after, _| {
            let areas = &after.floor.areas;
            areas.iter().all(|area| area.surface == Surface::Water)
        },
    },
];
