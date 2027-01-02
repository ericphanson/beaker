//! The game of this crate: birds that come to food and go home.

use beaker_collage::geometry::{Dice, Point, Rect};

use super::{Game, Rule, Situation};
use crate::{
    Actor, Area, Bird, Doing, Floor, Goes, Habit, Input, Mind, Motion, Reason, Record, State,
    Surface, Thing, Travel, World, STEPS,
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
    let (paper, brook) = (chance(0.3), chance(0.4));
    // Birds that are alike and live at round numbers often want the same
    let alike = chance(0.3);
    let all = [0, 1, 2, 3];
    let mut kinds = Vec::from(all);
    kinds.retain(|_| chance(0.5));
    if kinds.is_empty() {
        kinds = all.into();
    }
    let strolling = dice.roll();
    let hungry = dice.between(0.3, 1.5);

    let width = dice.between(0.6, 2.5);
    let mut floor = match paper {
        true => Floor::paper(width),
        false => Floor::lawn(width),
    };
    if brook {
        floor = floor.brook(0.4 * width, 0.6 * width);
    }
    let point = |dice: &mut Dice, within: Rect| {
        let x = dice.between(within.left, within.right);
        let y = dice.between(within.top, within.bottom);
        let round = Point::new((8.0 * x).round() / 8.0, (8.0 * y).round() / 8.0);
        match alike && within.contains(round) {
            true => round,
            false => Point::new(x, y),
        }
    };
    let mut record = Record::on(floor.clone());
    record.seed = dice.below(1 << 20) as u32;
    for key in 0..1 + dice.below(10) as u32 {
        let travel = match kinds[dice.below(kinds.len())] {
            0 => Travel::Walks {
                step: dice.between(0.2, 1.0),
                rate: dice.between(0.6, 4.5),
                phase: [0.0, 0.25, dice.between(0.01, 0.49)][dice.below(3)],
            },
            1 => Travel::Swims {
                speed: dice.between(0.3, 1.2),
            },
            2 => Travel::Flies,
            _ => Travel::Stays,
        };
        let mut areas = floor.areas.clone();
        areas.retain(|area| area.surface.carries(&travel) || !travel.moves());
        let Some(area) = areas.get(dice.below(areas.len())) else {
            continue;
        };
        let bird = Bird {
            size: dice.between(0.03, 0.15),
            half: dice.between(0.4, 1.0),
            high: dice.between(0.6, 2.0),
            reach: dice.between(0.3, 0.9),
            travel,
            mind: if dice.roll() < hungry {
                Mind::Food
            } else {
                Mind::Script
            },
            ..Bird::stays(key, [0.0; 2])
        };
        let (home, to) = (point(&mut dice, area.rect), point(&mut dice, area.rect));
        let usual = Bird::walks(key, [home.x, home.y]);
        let bird = match alike && matches!(travel, Travel::Walks { .. }) {
            true => usual,
            false => Bird { home, ..bird },
        };
        record.birds.push(bird);
        let strolls = dice.roll() < strolling;
        let is_turned = !strolls && area.surface == Surface::Paper;
        let habit = Habit {
            faces_left: dice.roll() < 0.5,
            turn: if is_turned {
                dice.between(-40.0, 40.0)
            } else {
                0.0
            },
            strolls: strolls.then_some(to),
            // Some hardly rest, or are busy whenever they do
            rests: [1, 5, 120][dice.below(3)],
            preens: dice.roll() < 0.3,
        };
        record.habits.insert(key, habit);
    }
    record.inputs = inputs(&mut dice, &floor, &Vec::from_iter(0..12), point);
    record
}

/// Random food and taps on birds with these `keys`. Some food falls beside the floor.
pub fn inputs(
    dice: &mut Dice,
    floor: &Floor,
    keys: &[u32],
    point: impl Fn(&mut Dice, Rect) -> Point,
) -> Vec<(u32, Input)> {
    let heap = (dice.roll() < 0.3).then(|| point(dice, floor.rect));
    let tapping = [0.0, 0.1, 0.3, 1.0][dice.below(4)];
    let handfuls = [0.0, 0.0, 0.3, 1.0][dice.below(4)];
    let most = if handfuls > 0.0 { 24 } else { 40 };
    let count = [0, 1, 3, 12, most][dice.below(5)];
    // The most steps between two inputs
    let pause = [0, 10, 120][dice.below(3)];
    let around = floor.rect.grown(0.1);
    let mut step = dice.below(300) as u32;
    let mut input = || {
        let input = match dice.roll() < tapping {
            true => Input::Tap(keys[dice.below(keys.len())]),
            false => {
                let at = heap.unwrap_or_else(|| point(dice, around));
                match dice.roll() < handfuls {
                    true => Input::Handful(at),
                    false => Input::Food(at),
                }
            }
        };
        let now = step;
        step += dice.below(pause + 1) as u32;
        (now, input)
    };
    (0..count).map(|_| input()).collect()
}

/// Each bird that can be seen before and after a step.
fn pairs<'a>(
    before: &'a World,
    after: &'a World,
) -> impl Iterator<Item = (&'a Actor, &'a State, &'a State)> {
    let birds = after.birds.iter().zip(&before.birds);
    birds.filter_map(|(actor, old)| Some((actor, old.state.as_ref()?, actor.state.as_ref()?)))
}

/// What is wrong with the way of a bird in one step.
fn slides(world: &World, previous: &Actor, actor: &Actor) -> Option<String> {
    let (old, new) = (previous.state.as_ref()?, actor.state.as_ref()?);
    let way = new.at - old.at;
    if matches!(new.goes, Goes::Walks { .. })
        && new.up == 0.0
        && old.up == 0.0
        && way.x * new.facing < 0.0
    {
        return Some("walks backward".into());
    }
    // A script chooses its own steps. Check the stride when the world leads the bird.
    let follows = |actor: &Actor| actor.doing.follows() || matches!(actor.doing, Doing::Look(_));
    if follows(previous) && follows(actor) {
        return None;
    }
    let (bird, floor) = (&actor.bird, &world.floor);
    let unit = bird.unit(floor, old.at).max(bird.unit(floor, new.at));
    let (turned, up) = ((new.facing - old.facing).abs(), (new.up - old.up).abs());
    // What is in the air also turns as its script wants.
    let quick = if bird.travel == Travel::Flies {
        0.7
    } else {
        0.35
    };
    if turned > quick || up > 0.1 {
        return Some(format!("turns by {turned} and goes up by {up}"));
    }
    let Travel::Walks { step, .. } = bird.travel else {
        // Its script can go on while it swims back
        let most = match bird.travel {
            Travel::Swims { speed } => 1.6 * speed * unit / STEPS as f32 + 1e-5,
            _ => 0.05,
        };
        return (way.length() > most).then(|| format!("goes {} of {most}", way.length()));
    };
    let walks = |state: &State| match state.goes {
        Goes::Walks {
            steps,
            pace,
            stride,
        } => (steps, pace, Point::new(state.facing * stride.x, stride.y)),
        _ => (0.0, 0.0, Point::default()),
    };
    let ((from, _, before), (to, pace, after)) = (walks(old), walks(new));
    if pace == 0.0 && to.fract() != 0.0 {
        return Some(format!("stands after {to} steps"));
    }
    if new.up == 0.0 && old.up == 0.0 && (turned > 0.0 || old.turn != new.turn) {
        return Some("turns around while it stands on its feet".into());
    }
    if floor.is_paper() && old.up + new.up > 0.0 {
        let most = 0.4 * unit;
        return (way.length() > most).then(|| format!("hops {} of {most}", way.length()));
    }
    if let Motion::Turns {
        since,
        places: [from, to],
    } = previous.motion
    {
        let (part, _) = crate::go::turning((since + 1) as f32, [0.0, 1.0]);
        let expected = from.at + (to.at - from.at) * part;
        if new.at != old.at && new.up == 0.0 && old.up == 0.0 {
            return Some("hops without leaving the ground".into());
        }
        let off = (new.at - expected).length();
        return (off > 1e-6).then(|| format!("lands {off} from the path of its hop"));
    }
    // If it counts from 0 again, it has ended the last step
    let [ends, begins] = match to >= from {
        true => [0.0, to - from],
        false => [from.ceil() - from, to],
    };
    let (steps, long) = (ends + begins, step * unit);
    let off = (way - (before * ends + after * begins) * long).length();
    // Its steps may have begun to lead elsewhere meanwhile, and it ends exactly where it wants to be
    let change = (after - before).length() * steps;
    let most = (0.02 + 0.1 * steps + change) * long;
    (off > most).then(|| format!("is {off} from where {steps} steps lead, more than {most}"))
}

const RULES: &[Rule] = &[
    Rule {
        name: "Nobody is where they can't go",
        broken: |_, after, _| {
            let mut birds = pairs(after, after);
            let (actor, state, _) = birds.find(|(actor, state, _)| {
                let bird = &actor.bird;
                // A bird that has to stop needs up to two steps for that.
                let beyond = match bird.travel {
                    Travel::Walks { step, .. } => 2.0 * step * bird.unit(&after.floor, state.at),
                    _ => 1e-4,
                };
                let here = |area: &Area| {
                    area.surface.carries(&bird.travel) && area.rect.grown(beyond).contains(state.at)
                };
                actor.doing.goes() && !after.floor.areas.iter().any(here)
            })?;
            Some(format!(
                "bird {} is at {:?}: {actor:?}",
                actor.bird.key, state.at
            ))
        },
    },
    Rule {
        name: "On paper, nobody leaves the picture on the way",
        broken: |_, after, _| {
            let (actor, state, _) = pairs(after, after).find(|(actor, state, _)| {
                let (bird, floor) = (&actor.bird, &after.floor);
                let unit = bird.unit(floor, state.at);
                // A bird that only has to stop ends its step, wherever that is.
                let goes = matches!(actor.motion, Motion::Walks { to: Some(_), .. });
                let Travel::Walks { step, .. } = bird.travel else {
                    return false;
                };
                if !goes || state.goes == Goes::STANDS || !floor.is_paper() {
                    return false;
                }
                let room = Rect {
                    left: floor.rect.left + bird.half * unit,
                    right: floor.rect.right - bird.half * unit,
                    top: floor.rect.top + bird.high * unit,
                    bottom: floor.rect.bottom,
                };
                // The first and the last part of its steps lead straight ahead.
                !room.grown(0.6 * step * unit).contains(state.at)
            })?;
            Some(format!("bird {} is at {:?}", actor.bird.key, state.at))
        },
    },
    Rule {
        name: "Nobody eats in the place of another bird",
        broken: |_, after, _| {
            let spot = |actor: &Actor| match actor.doing {
                Doing::Eat { goal, .. } => Some(goal.at),
                _ => None,
            };
            let all = || after.birds.iter();
            let eaters = all().filter_map(|actor| Some((actor, spot(actor)?)));
            let mut pairs = eaters.flat_map(|(a, at)| {
                let others = all().filter(|b| b.bird.key != a.bird.key);
                let others = others.filter(|b| b.bird.is_on_floor(&after.floor));
                let places = others.flat_map(|b| {
                    let places = [Some(b.bird.home), spot(b)];
                    places.into_iter().flatten().map(move |place| (b, place))
                });
                places.map(move |(b, place)| (a, at, b, place))
            });
            let (a, _, b, place) = pairs.find(|(a, at, b, place)| {
                let room = a.bird.radius(&after.floor, *at) + b.bird.radius(&after.floor, *place);
                after.floor.apart(*at, *place) < 0.89 * room
            })?;
            let (a, b) = (a.bird.key, b.bird.key);
            Some(format!(
                "bird {a} wants to eat in the place of bird {b}, {place:?}"
            ))
        },
    },
    Rule {
        name: "Feet never slide",
        broken: |before, after, _| {
            before
                .birds
                .iter()
                .zip(&after.birds)
                .find_map(|(old, actor)| {
                    let what = slides(after, old, actor)?;
                    Some(format!("bird {} {what}: {actor:?}", actor.bird.key))
                })
        },
    },
    Rule {
        name: "Each seed is eaten once",
        broken: |_, after, _| {
            let eaten: u32 = after.birds.iter().map(|actor| actor.eaten).sum();
            let (left, put) = (after.things.len() as u32, after.put);
            (eaten + left != put).then(|| format!("{eaten} eaten, {left} left, {put} put down"))
        },
    },
    Rule {
        name: "All numbers are finite",
        broken: |_, after, _| {
            let (actor, state, _) = pairs(after, after).find(|(_, state, _)| {
                let State {
                    at,
                    up,
                    near,
                    facing,
                    turn,
                    ..
                } = state;
                let all = [at.x, at.y, *up, *near, *facing, *turn];
                !all.iter().all(|number| number.is_finite())
            })?;
            Some(format!("bird {} is {state:?}", actor.bird.key))
        },
    },
    Rule {
        name: "A bird that follows its script does exactly what the script says",
        broken: |_, after, script| {
            let mut birds = after.birds.iter();
            let actor = birds.find(|actor| {
                let is_scripted = actor.doing == Doing::Script;
                is_scripted && actor.state != script.state(actor.bird.key, after.step)
            })?;
            Some(format!("bird {} is {:?}", actor.bird.key, actor.state))
        },
    },
    Rule {
        name: "A bird that has come back is where the script says, and leaves something out",
        broken: |_, after, script| {
            let mut birds = after.birds.iter();
            let actor = birds.find(|actor| {
                let is_back = matches!(actor.doing, Doing::Joins(_));
                let still = |state: State| State {
                    begun: Vec::new(),
                    ..state
                };
                let now = script.state(actor.bird.key, after.step);
                is_back && (actor.state == now || actor.state.clone().map(still) != now.map(still))
            })?;
            Some(format!("bird {} is {:?}", actor.bird.key, actor.state))
        },
    },
    Rule {
        name: "A bird names the thing that it goes to as its reason",
        broken: |_, after, _| {
            let wrong = |actor: &&Actor| match (actor.doing, actor.why) {
                (Doing::Eat { thing, .. }, Reason::Best { thing: named, .. })
                | (Doing::Pass { thing, .. }, Reason::InTheAir { thing: named }) => thing != named,
                (Doing::Eat { .. } | Doing::Pass { .. }, _) | (_, Reason::Best { .. }) => true,
                _ => false,
            };
            let actor = after.birds.iter().find(wrong)?;
            Some(format!("bird {} is {actor:?}", actor.bird.key))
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
                    let eats = |doing: Doing| doing.eats(food);
                    actor.bird.key == key && eats(actor.doing) && !eats(old.doing)
                })
            };
            after.birds.iter().any(|actor| match actor.why {
                Reason::Taken { thing, by } => begins(by, thing),
                _ => false,
            })
        },
    },
    Situation {
        name: "A bird waits, because others have all the food",
        happens: |before, after, _| {
            let waits = |actor: &Actor| matches!(actor.why, Reason::Taken { .. });
            let mut birds = after.birds.iter().zip(&before.birds);
            birds.any(|(actor, old)| waits(actor) && waits(old))
        },
    },
    Situation {
        name: "Nobody can reach the food",
        happens: |_, after, _| {
            let mut hungry = after.birds.iter();
            let mut reasons = hungry
                .by_ref()
                .filter(|actor| actor.bird.mind == Mind::Food)
                .map(|actor| actor.why)
                .peekable();
            reasons.peek().is_some() && reasons.all(|why| why == Reason::OutOfReach)
        },
    },
    Situation {
        name: "A bird is tapped while it turns around",
        happens: |before, _, inputs| {
            tapped(before, inputs, |actor| {
                matches!(actor.motion, Motion::Turns { .. })
            })
        },
    },
    Situation {
        name: "A bird is tapped on its way to food",
        happens: |before, _, inputs| {
            tapped(before, inputs, |actor| {
                let eats = matches!(actor.doing, Doing::Eat { .. });
                eats && matches!(actor.motion, Motion::Walks { .. })
            })
        },
    },
    Situation {
        name: "A bird is tapped while it eats",
        happens: |before, _, inputs| {
            tapped(before, inputs, |actor| {
                matches!(actor.doing, Doing::Eat { .. }) && !actor.begun.is_empty()
            })
        },
    },
    Situation {
        name: "Food makes a bird turn back on its way home",
        happens: |before, after, _| {
            let mut birds = after.birds.iter().zip(&before.birds);
            birds.any(|(actor, old)| {
                let begins = matches!(actor.doing, Doing::Eat { .. });
                begins && matches!(old.doing, Doing::Back(_)) && old.waits == 0
            })
        },
    },
    Situation {
        name: "A bird comes back while its script does something that it had begun before",
        happens: |_, after, _| {
            let mut birds = after.birds.iter();
            birds.any(|actor| matches!(actor.doing, Doing::Joins(_)))
        },
    },
    Situation {
        name: "A bird misses its script, because others were in its way",
        happens: |before, after, _| {
            let mut birds = after.birds.iter().zip(&before.birds);
            birds.any(|(actor, old)| match (old.doing, actor.doing) {
                (Doing::Back(Some(old)), Doing::Back(Some(new))) => old.at != new.at,
                _ => false,
            })
        },
    },
    Situation {
        name: "A bird in the air passes over food",
        happens: |_, after, _| {
            let mut birds = after.birds.iter();
            birds.any(|actor| matches!(actor.doing, Doing::Pass { .. }))
        },
    },
    Situation {
        name: "An input is impossible",
        happens: |before, after, inputs| {
            let food = |input: &&Input| matches!(input, Input::Food(_) | Input::Handful(_));
            after.put - before.put < inputs.iter().filter(food).count() as u32
        },
    },
];

fn tapped(world: &World, inputs: &[Input], is: fn(&Actor) -> bool) -> bool {
    let mut birds = world.birds.iter();
    birds.any(|actor| inputs.contains(&Input::Tap(actor.bird.key)) && is(actor))
}

/// In the end, the food is eaten, everybody follows their script, and nobody waits.
fn unfinished(world: &World) -> Option<String> {
    let mut things = world.things.iter();
    let food = things.find(|thing| must_be_eaten(world, thing));
    let food = food.map(|thing| format!("food {} is still there", thing.key));
    let bird = || {
        let done = |actor: &&Actor| {
            let waits = matches!(actor.why, Reason::Taken { .. } | Reason::New { .. });
            actor.doing == Doing::Script && !waits
        };
        let actor = world.birds.iter().find(|actor| !done(actor))?;
        Some(format!("bird {} is still {actor:?}", actor.bird.key))
    };
    food.or_else(bird)
}

/// Whether a bird can certainly reach this food: it has enough room on all sides, and nobody lives nearby. This is stricter than
/// the rule by which birds decide, and doesn't use it. Otherwise, a world in which nobody ever finds food would pass the test.
fn must_be_eaten(world: &World, thing: &Thing) -> bool {
    let floor = &world.floor;
    let reaches = |actor: &Actor| {
        let bird = &actor.bird;
        let reach = bird.reach * bird.unit(floor, thing.at);
        let goes = |area: &Area| {
            let inner = area
                .rect
                .grown(-1.1 * (reach + bird.radius(floor, thing.at)));
            let above = if floor.is_paper() { bird.high } else { 0.0 };
            let has_room = thing.at.y > above * bird.unit(floor, thing.at);
            let is_in = has_room && inner.contains(thing.at) && area.rect.contains(bird.home);
            area.surface.carries(&bird.travel) && is_in
        };
        let mut others = world.birds.iter();
        let alone = others.all(|other| {
            let room = bird.radius(floor, thing.at) + other.bird.radius(floor, other.bird.home);
            let far = floor.apart(other.bird.home, thing.at);
            other.bird.key == bird.key || far > 1.1 * (room + reach)
        });
        bird.mind == Mind::Food && floor.areas.iter().any(goes) && alone
    };
    world.birds.iter().any(reaches)
}

/// Enough steps for the slowest bird to cross the floor once for each seed, and then some to go home and to meet its script there.
fn patience(world: &World) -> u32 {
    let rect = world.floor.rect.size();
    let farthest = world.floor.areas.iter().map(|area| area.rect.top);
    let least = world.floor.sizes.at(farthest.fold(rect.y, f32::min));
    let crosses = world.birds.iter().map(|actor| {
        let bird = &actor.bird;
        let speed = match bird.travel {
            Travel::Walks { step, rate, .. } => step * rate,
            Travel::Swims { speed } => speed,
            _ => return 0.0,
        };
        // It may go up or down only slowly, and passes others
        (rect.x + 3.0 * rect.y) / (0.7 * speed * bird.size * bird.near * least)
    });
    let seconds = crosses.fold(0.0, f32::max) + 15.0;
    (world.things.len() as f32 + 10.0) as u32 * (seconds * STEPS as f32) as u32
}
