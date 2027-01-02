//! The game of this crate: birds that come to food and go home.

use beaker_collage::geometry::{Dice, Point, Rect};

use super::{Game, Rule, Situation};
use crate::{
    Actor, Area, Bird, Doing, Floor, Input, Mind, Pose, Reason, Record, Script, Thing, Way, World,
    STEPS, TURN,
};

pub const GARDEN: Game = Game {
    deal: garden,
    step: World::step,
    rules: RULES,
    unfinished,
    patience,
    situations: SITUATIONS,
};

/// A random game. It first decides what kind of game it is, and leaves some things out. Otherwise, all games would be similar
/// mixtures, and extreme ones would never happen, such as 40 seeds in one place.
pub fn garden(seed: u64) -> Record {
    let mut dice = Dice::new(seed);
    let mut chance = |chance: f32| dice.roll() < chance;
    let (paper, brook, heap) = (chance(0.3), chance(0.4), chance(0.3));
    // Birds that are alike and live at whole numbers often arrive in the same step
    let alike = chance(0.3);
    let all = [Way::Walk, Way::Hop, Way::Swim, Way::Fly, Way::Look];
    let mut ways = Vec::from(all);
    ways.retain(|_| chance(0.5));
    if ways.is_empty() {
        ways = all.into();
    }
    let strolling = dice.roll();
    let hungry = dice.between(0.3, 1.5);
    let tapping = [0.0, 0.1, 0.3, 1.0][dice.below(4)];
    let count = [0, 1, 3, 12, 40][dice.below(5)];
    // The most steps between two inputs
    let pause = [0, 10, 120][dice.below(3)];

    let (width, height) = (dice.between(4.0, 16.0), dice.between(3.0, 8.0));
    let mut floor = match paper {
        true => Floor::paper(width, height),
        false => Floor::lawn(width, height),
    };
    if brook {
        floor = floor.brook(0.4 * width, 0.6 * width);
    }
    let point = |dice: &mut Dice, within: Rect| {
        let x = dice.between(within.left, within.right);
        let y = dice.between(within.top, within.bottom);
        let whole = Point::new(x.round(), y.round());
        match alike && within.contains(whole) {
            true => whole,
            false => Point::new(x, y),
        }
    };
    let mut record = Record::on(floor.clone());
    record.seed = dice.below(1 << 20) as u32;
    for key in 0..1 + dice.below(10) as u32 {
        let way = ways[dice.below(ways.len())];
        let mut areas = floor.areas.clone();
        areas.retain(|area| area.surface.carries(way) || way == Way::Look);
        let Some(area) = areas.get(dice.below(areas.len())) else {
            continue;
        };
        let home = point(&mut dice, area.rect);
        let to = point(&mut dice, area.rect);
        let (size, speed) = (dice.between(0.3, 1.5), dice.between(0.7, 4.0));
        record.birds.push(Bird {
            key,
            size: if alike { 1.0 } else { size },
            speed: if alike { 1.5 } else { speed },
            way,
            mind: if dice.roll() < hungry {
                Mind::Food
            } else {
                Mind::Script
            },
            script: Script {
                home,
                faces_left: dice.roll() < 0.5,
                stroll: (dice.roll() < strolling).then_some(to),
            },
        });
    }
    // Some food falls beside the floor, and some taps are for birds that don't exist
    let around = floor.rect.grown(0.5);
    let heap = heap.then(|| point(&mut dice, floor.rect));
    let mut step = dice.below(300) as u32;
    for _ in 0..count {
        let input = match dice.roll() < tapping {
            true => Input::Tap(dice.below(12) as u32),
            false => Input::Food(heap.unwrap_or_else(|| point(&mut dice, around))),
        };
        record.inputs.push((step, input));
        step += dice.below(pause + 1) as u32;
    }
    record
}

const RULES: &[Rule] = &[
    Rule {
        name: "Nobody is where they can't go",
        broken: |_, after| {
            let wrong = |actor: &&Actor| {
                let at = actor.state.pose.at;
                let here =
                    |area: &Area| area.rect.contains(at) && area.surface.carries(actor.bird.way);
                !after.floor.areas.iter().any(here) && !follows_script(after, actor)
            };
            let actor = after.birds.iter().find(wrong)?;
            Some(format!(
                "bird {} is at {:?}",
                actor.bird.key, actor.state.pose.at
            ))
        },
    },
    Rule {
        name: "Nobody eats in the place of another bird",
        broken: |_, after| {
            let spot = |actor: &Actor| match actor.state.doing {
                Doing::Eat { spot, .. } => Some(spot),
                Doing::Script => None,
            };
            let all = || after.birds.iter();
            let eaters = all().filter_map(|actor| Some((actor, spot(actor)?)));
            let mut pairs = eaters.flat_map(|(a, at)| {
                let others = all().filter(|b| b.bird.key != a.bird.key);
                let places = others.flat_map(|b| {
                    let places = [Some(b.bird.script.home), spot(b)];
                    places.into_iter().flatten().map(move |place| (b, place))
                });
                places.map(move |(b, place)| (a, at, b, place))
            });
            let (a, _, b, place) = pairs.find(|(a, at, b, place)| {
                let room = radius(after, a, *at) + radius(after, b, *place);
                (*at - *place).length() < 0.89 * room
            })?;
            let (a, b) = (a.bird.key, b.bird.key);
            Some(format!(
                "bird {a} wants to eat in the place of bird {b}, {place:?}"
            ))
        },
    },
    Rule {
        name: "Nobody jumps",
        broken: |before, after| {
            let mut birds = after.birds.iter().zip(&before.birds);
            birds.find_map(|(actor, old)| {
                let (new, old) = (actor.state.pose, old.state.pose);
                let stride = 2.0 * radius(after, actor, old.at) * actor.bird.speed / STEPS as f32;
                let (far, turned) = ((new.at - old.at).length(), (new.facing - old.facing).abs());
                // Coordinates of about 10 have six digits
                let wrong = far > stride + 1e-4 || turned > TURN + 1e-4;
                let key = actor.bird.key;
                wrong.then(|| {
                    format!("bird {key} moved {far} of at most {stride}, and turned {turned}")
                })
            })
        },
    },
    Rule {
        name: "Each seed is eaten once",
        broken: |_, after| {
            let eaten: u32 = after.birds.iter().map(|actor| actor.state.eaten).sum();
            let (left, put) = (after.things.len() as u32, after.put);
            (eaten + left != put).then(|| format!("{eaten} eaten, {left} left, {put} put down"))
        },
    },
    Rule {
        name: "All numbers are finite",
        broken: |_, after| {
            let finite = |actor: &&Actor| {
                let Pose { at, facing } = actor.state.pose;
                at.x.is_finite() && at.y.is_finite() && facing.is_finite()
            };
            let actor = after.birds.iter().find(|actor| !finite(actor))?;
            Some(format!(
                "bird {} is at {:?}",
                actor.bird.key, actor.state.pose
            ))
        },
    },
    Rule {
        name: "A bird only leaves its script for a reason",
        broken: |before, after| {
            let mut birds = after.birds.iter().zip(&before.birds);
            let (actor, _) = birds.find(|(actor, old)| {
                let stays = actor.state.doing == Doing::Script && actor.state.looks == 0;
                stays
                    && old.state.looks == 0
                    && follows_script(before, old)
                    && !follows_script(after, actor)
            })?;
            Some(format!(
                "bird {} is at {:?}",
                actor.bird.key, actor.state.pose
            ))
        },
    },
    Rule {
        name: "A bird names the thing that it goes to as its reason",
        broken: |_, after| {
            let wrong = |actor: &&Actor| match (actor.state.doing, actor.state.why) {
                (Doing::Eat { thing, .. }, Reason::Best { thing: named, .. }) => thing != named,
                (Doing::Eat { .. }, _) | (Doing::Script, Reason::Best { .. }) => true,
                (Doing::Script, _) => false,
            };
            let actor = after.birds.iter().find(wrong)?;
            Some(format!("bird {} is {:?}", actor.bird.key, actor.state))
        },
    },
];

const SITUATIONS: &[Situation] = &[
    Situation {
        name: "Two birds want the same food in the same step",
        happens: |before, after, _| {
            let begins = |key: u32, food: u32| {
                let mut birds = after.birds.iter().zip(&before.birds);
                birds.any(|(actor, old)| {
                    let goes =
                        matches!(actor.state.doing, Doing::Eat { thing, .. } if thing == food);
                    actor.bird.key == key && goes && old.state.doing == Doing::Script
                })
            };
            after.birds.iter().any(|actor| match actor.state.why {
                Reason::Taken { thing, by } => begins(by, thing),
                _ => false,
            })
        },
    },
    Situation {
        name: "A bird waits, because others have all the food",
        happens: |before, after, _| {
            let waits = |actor: &Actor| matches!(actor.state.why, Reason::Taken { .. });
            let mut birds = after.birds.iter().zip(&before.birds);
            birds.any(|(actor, old)| waits(actor) && waits(old))
        },
    },
    Situation {
        name: "Nobody can reach the food",
        happens: |_, after, _| {
            let hungry = after
                .birds
                .iter()
                .filter(|actor| actor.bird.mind == Mind::Food);
            let mut reasons = hungry.map(|actor| actor.state.why).peekable();
            reasons.peek().is_some() && reasons.all(|why| why == Reason::OutOfReach)
        },
    },
    Situation {
        name: "A bird is tapped while it turns around",
        happens: |before, _, inputs| {
            tapped(before, inputs, |actor| actor.state.pose.facing.abs() < 1.0)
        },
    },
    Situation {
        name: "A bird is tapped while it eats",
        happens: |before, _, inputs| {
            tapped(before, inputs, |actor| match actor.state.doing {
                Doing::Eat { spot, .. } => actor.state.pose.at == spot,
                Doing::Script => false,
            })
        },
    },
    Situation {
        name: "Food makes a bird turn back on its way home",
        happens: |before, after, _| {
            let mut birds = after.birds.iter().zip(&before.birds);
            birds.any(|(actor, old)| {
                let begins = old.state.doing == Doing::Script && actor.state.doing != Doing::Script;
                begins && !follows_script(before, old)
            })
        },
    },
    Situation {
        name: "An input is impossible",
        happens: |before, after, inputs| {
            let food = |input: &&Input| matches!(input, Input::Food(_));
            after.put - before.put < inputs.iter().filter(food).count() as u32
        },
    },
];

fn tapped(world: &World, inputs: &[Input], is: fn(&Actor) -> bool) -> bool {
    let mut birds = world.birds.iter();
    birds.any(|actor| inputs.contains(&Input::Tap(actor.bird.key)) && is(actor))
}

fn radius(world: &World, actor: &Actor, at: Point) -> f32 {
    actor.bird.size * world.floor.scale(at) / 2.0
}

fn follows_script(world: &World, actor: &Actor) -> bool {
    actor.state.pose == actor.bird.scripted(&world.floor, world.step)
}

/// In the end, the food is eaten, everybody is home, and nobody waits.
fn unfinished(world: &World) -> Option<String> {
    let food = world
        .things
        .iter()
        .find(|thing| must_be_eaten(world, thing));
    let food = food.map(|thing| format!("food {} is still there", thing.key));
    let bird = || {
        let done = |actor: &&Actor| {
            let waits = matches!(actor.state.why, Reason::Taken { .. });
            follows_script(world, actor) && actor.state.doing == Doing::Script && !waits
        };
        let actor = world.birds.iter().find(|actor| !done(actor))?;
        Some(format!(
            "bird {} is still {:?}",
            actor.bird.key, actor.state
        ))
    };
    food.or_else(bird)
}

/// Whether a bird can certainly reach this food: it has enough room on all sides, and nobody lives nearby. This is stricter than
/// the rule by which birds decide, and doesn't use it. Otherwise, a world in which nobody ever finds food would pass the test.
fn must_be_eaten(world: &World, thing: &Thing) -> bool {
    let reaches = |actor: &Actor| {
        let (bird, size) = (&actor.bird, 2.0 * radius(world, actor, thing.at));
        let goes = |area: &Area| {
            let inner = area.rect.grown(-size);
            let from = actor.bird.way == Way::Fly || area.rect.contains(bird.script.home);
            area.surface.carries(bird.way) && from && inner.contains(thing.at)
        };
        let mut others = world
            .birds
            .iter()
            .filter(|other| other.bird.key != bird.key);
        let alone = others.all(|other| {
            let far = (other.bird.script.home - thing.at).length();
            far > 2.0 * size + 2.0 * radius(world, other, other.bird.script.home)
        });
        bird.mind == Mind::Food && world.floor.areas.iter().any(goes) && alone
    };
    world.birds.iter().any(reaches)
}

/// Enough time for the slowest bird to cross the floor once for each seed, and then some to go home and to meet its script there.
fn patience(world: &World) -> u32 {
    let hungry = world.birds.iter().filter(|actor| actor.bird.speed > 0.0);
    let slowest = hungry.map(|actor| actor.bird.speed * actor.bird.size * world.floor.far);
    let slowest = slowest.fold(f32::INFINITY, f32::min) / STEPS as f32;
    // A bird that goes around others moves forward with at least 0.8 of its speed. It also has to turn around and to eat
    let cross = world.floor.rect.size().length() / (0.8 * slowest);
    (world.things.len() as u32 + 8) * (cross as u32 + 4 * STEPS)
}
