//! Two by two, bill to bill.
//!
//! Two birds look each other in the eye without being turned if one looks as far up as the other looks
//! down. So a bird that looks up gets a partner that looks down. Each pair is then packed as if it were
//! a single bird.

use anyhow::Result;
use rayon::prelude::*;

use super::packed::fill;
use super::{Arranged, Task};
use crate::aim::Look;
use crate::bird::Bird;
use crate::geometry::{elevation, Dice, Point};
use crate::packing::{pack, Room};
use crate::place::{Place, Posed};
use crate::reason::{Reason, Source};
use crate::setting::Setting;
use crate::Gaze;

/// Attempts per bird to exchange partners.
const EXCHANGES: usize = 200;
/// What it costs in degrees if two partners have the same color, or if one flies and the other does not,
/// and for each size of the birds by which wings or feet keep their heads apart.
const SAME_COLOR: f32 = 15.0;
const HALF: f32 = 60.0;
const ONLY_ONE_FLIES: f32 = 60.0;
const APART: f32 = 30.0;
/// The gap between partners, compared with that between pairs.
const NEARER: f32 = 0.2;

/// One or two birds with their places, around the origin, where the usual bird has size 1.
type Couple = Vec<Place>;

pub(crate) fn arrange(task: &Task) -> Result<Arranged> {
    let center = task.canvas / 2.0;
    let mut dice = Dice::new(task.style.seed);
    let couples = partners(task, &mut dice);
    let members = couples.iter().map(|couple| {
        let members = couple.iter().map(|place| (task.birds[place.bird], *place));
        Bird::joined(&Vec::from_iter(members))
    });
    let joined = Vec::from_iter(members);
    let largest = |couple: &Couple| {
        let sizes = couple
            .iter()
            .map(|place| task.largest[place.bird] / place.size);
        sizes.fold(f32::INFINITY, f32::min)
    };
    let as_one = Task {
        birds: joined.iter().collect(),
        weights: vec![1.0; couples.len()],
        sizes: vec![1.0; couples.len()],
        largest: couples.iter().map(largest).collect(),
        usual: task.usual,
        sides: vec![None; couples.len()],
        canvas: task.canvas,
        near: None,
        style: task.style.clone(),
        progress: task.progress,
    };
    let found = pack(&as_one, Room::Around(center), &|_| Look::AsPhotographed)?;
    let mut places = Vec::new();
    for (whole, couple) in found.iter().zip(&couples) {
        places.extend(couple.iter().map(|place| Place {
            at: whole.at + place.at * whole.size,
            size: place.size * whole.size,
            ..*place
        }));
    }
    places.sort_by_key(|place| place.bird);
    fill(task, &mut places);
    let partner = |bird: usize| {
        let pair = couples.iter().filter(|couple| couple.len() > 1).flatten();
        let mut pairs = pair.clone().zip(pair.skip(1)).step_by(2);
        let (one, two) = pairs.find(|(one, two)| [one.bird, two.bird].contains(&bird))?;
        Some(if one.bird == bird { two.bird } else { one.bird })
    };
    let look = |place: &Place| {
        let is_to_partner = matches!(task.style.gaze, Gaze::In | Gaze::Out);
        if !is_to_partner {
            return Some(task.look(center, 0.0));
        }
        let other = &places[partner(place.bird)?];
        let (head, _) = task.birds[other.bird].head.unwrap_or_default();
        Some(task.look(other.frame().to_canvas(head), 0.0))
    };
    let looks = places.iter().map(look).collect();
    let alone = couples.iter().filter(|couple| couple.len() == 1).flatten();
    let alone = alone.filter(|_| task.birds.len() > 1);
    let reasons = alone.map(|place| (place.bird, why_alone(task.birds[place.bird])));
    Ok(Arranged {
        reasons: reasons.collect(),
        setting: Setting::default(),
        places,
        center,
        looks,
    })
}

/// Why a bird has no partner, as in [`partners`].
fn why_alone(bird: &Bird) -> Reason {
    let so = "Has no partner";
    match bird.looks_at_us() {
        true => {
            let reason = Reason::new("Looks at the camera", Source::Photo, so);
            let reason = reason.because("the number of birds is odd");
            reason.and("it looks at the camera in your photo")
        }
        false => {
            let reason = Reason::new("Odd number of birds", Source::Photo, so);
            reason.because("the number of birds is odd")
        }
    }
}

/// Gives each bird the partner that suits it best. If one is left over, it is one that looks at us, or
/// that suits nobody.
fn partners(task: &Task, dice: &mut Dice) -> Vec<Couple> {
    let count = task.birds.len();
    // Each bird is measured once, and not again next to each of the others.
    let inset = (-task.style.spacing / 2.0).max(0.0);
    let posed = |bird| Posed::new(bird, Place::new(0, Point::default(), 1.0), inset);
    let posed = Vec::from_iter(task.birds.iter().map(|bird| posed(bird)));
    let couple = Vec::from_par_iter((0..count).into_par_iter().map(|a| {
        let couple = |b: usize| (a < b).then(|| couple(task, &posed, a, b));
        Vec::from_iter((0..count).map(couple))
    }));
    let cost = |a: usize, b: usize| {
        if a == count || b == count {
            let alone = a.min(b);
            return if task.birds[alone].gaze.is_none() {
                0.0
            } else {
                45.0
            };
        }
        let known = couple[a.min(b)][a.max(b)].as_ref();
        known.map_or(f32::INFINITY, |(cost, _)| *cost)
    };
    // From the bird that looks down most to the one that looks up most. The first gets the last, and so
    // on, with a place for nobody if the number is odd.
    let up = |k: &usize| task.birds[*k].gaze.map_or(0.0, elevation);
    let mut order = Vec::from_iter(0..count);
    order.sort_by(|a, b| up(a).total_cmp(&up(b)));
    if count % 2 == 1 {
        order.insert(count / 2 + 1, count);
    }
    let places = order.len();
    let partner = |k: usize| places - 1 - k;
    for _ in 0..EXCHANGES * count {
        let (a, b) = (dice.below(places), dice.below(places));
        if a == b || a == partner(b) {
            continue;
        }
        let sum =
            |order: &[usize]| cost(order[a], order[partner(a)]) + cost(order[b], order[partner(b)]);
        let before = sum(&order);
        order.swap(a, b);
        if sum(&order) > before - 1e-3 {
            order.swap(a, b);
        }
    }
    let pair = |k: usize| {
        let (a, b) = (
            order[k].min(order[partner(k)]),
            order[k].max(order[partner(k)]),
        );
        match &couple[a].get(b) {
            Some(Some((_, couple))) => couple.clone(),
            _ => {
                let mut place = Place::new(a, Point::default(), task.weights[a]);
                let look = task.look(Point::default(), 0.0);
                if !matches!(task.style.gaze, Gaze::In | Gaze::Out) {
                    place = task
                        .style
                        .aiming()
                        .aim(task.birds[a], place, look, 0.0)
                        .place;
                }
                vec![place]
            }
        }
    };
    (0..places / 2).map(pair).collect()
}

/// Two birds next to each other, and what this costs, in degrees.
fn couple(task: &Task, posed: &[Posed], a: usize, b: usize) -> (f32, Couple) {
    let birds = [a, b].map(|k| task.birds[k]);
    // The one on the left looks right, unless they look away from each other.
    let toward = match task.style.gaze {
        Gaze::In => [0.0, 180.0],
        Gaze::Out => [180.0, 0.0],
        _ => [f32::NAN; 2],
    };
    let options = [[a, b], [b, a]].map(|pair| side_by_side(task, posed, pair, toward));
    let [first, second] = options;
    let (mut cost, couple) = if second.0 < first.0 { second } else { first };
    let colors = birds[0].color.iter().zip(&birds[1].color);
    let differ = colors.map(|(a, b)| (a - b).abs()).sum::<f32>();
    cost += SAME_COLOR * HALF / (HALF + differ);
    let [flies, too] = birds.map(|bird| bird.about.is_flying());
    if flies != too {
        cost += ONLY_ONE_FLIES;
    }
    (cost, couple)
}

/// Turns two birds toward each other and puts them as near to each other as the outlines allow, the
/// second to the right of the first, so that their heads are on the line along which they look.
fn side_by_side(task: &Task, posed: &[Posed], pair: [usize; 2], toward: [f32; 2]) -> (f32, Couple) {
    let aiming = task.style.aiming();
    let birds = pair.map(|k| task.birds[k]);
    let start = pair.map(|k| Place::new(k, Point::default(), task.weights[k]));
    // With the elevations e and f, the line rises by (e - f) / 2, and both are turned by (e + f) / 2.
    let up = birds.map(|bird| bird.gaze.map(elevation));
    let mut cost = 0.0;
    let mut line = 0.0;
    let places = if toward[0].is_nan() {
        [0, 1].map(|k| {
            let look = task.look(task.canvas / 2.0, 0.0);
            let aimed = aiming.aim(birds[k], start[k], look, 0.0);
            cost += aiming.cost(&aimed);
            aimed.place
        })
    } else {
        let rise = match up {
            [Some(e), Some(f)] => (e - f) / 2.0,
            [Some(e), None] => e.clamp(-20.0, 20.0),
            [None, Some(f)] => (-f).clamp(-20.0, 20.0),
            [None, None] => 0.0,
        };
        line = if toward[0] == 0.0 { -rise } else { rise };
        let directions = if toward[0] == 0.0 {
            [line, line + 180.0]
        } else {
            [line + 180.0, line]
        };
        [0, 1].map(|k| {
            let aimed = aiming.aim(birds[k], start[k], Look::Toward(directions[k]), 0.0);
            cost += aiming.cost(&aimed) * 2.0;
            // Nobody can look a bird in the eye that looks at us.
            cost += if birds[k].gaze.is_none() { 25.0 } else { 0.0 };
            aimed.place
        })
    };
    // Heads one above the other do not look like a pair.
    cost += (line.abs() - 30.0).max(0.0);

    let head = |k: usize| birds[k].head.map_or(Point::default(), |(center, _)| center);
    let mut one = places[0];
    one.at = one.at - one.frame().to_canvas(head(0));
    let mut two = places[1];
    let gap = task.style.spacing.max(0.0) * NEARER;
    let [mut first, mut second] = pair.map(|k| posed[k].clone());
    first.put(one);
    let from_head = two.at - two.frame().to_canvas(head(1));
    let mut has_room = |distance: f32| {
        two.at = Point::toward(line) * distance + from_head;
        second.put(two);
        (first.has_gap(&second, gap), two)
    };
    // From far away toward the first, up to where they touch.
    let (mut near, mut far) = (0.0, 8.0);
    let mut distance = far;
    while distance > 0.0 {
        distance -= 0.1;
        if has_room(distance).0 {
            far = distance;
        } else {
            near = distance;
            break;
        }
    }
    for _ in 0..5 {
        let middle = (near + far) / 2.0;
        if has_room(middle).0 {
            far = middle;
        } else {
            near = middle;
        }
    }
    let (_, two) = has_room(far);
    let sizes = [0, 1].map(|k| birds[k].head.map_or(0.0, |(_, size)| size));
    cost += APART * (far - sizes[0] - sizes[1]).max(0.0);
    (cost, vec![one, two])
}
