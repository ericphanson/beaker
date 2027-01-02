//! A collage while birds come, and when all are there. People watch it, so whoever is on the canvas stays there. At the end, some birds
//! leave, and the others grow where they are until the canvas is full again.

use anyhow::Result;

use super::{stare, Arranged, Task};
use crate::bird::Bird;
use crate::geometry::Point;
use crate::packing::{grow_between, Room, EXTRA};
use crate::place::Place;
use crate::setting::Setting;
use crate::{Arrangement, Layout, Style};

/// The size at which a bird starts that comes into the place of another one, as a fraction of the size that it gets if there is room.
const FIRST: f32 = 0.4;

/// How far the middle of a bird moves at most while it grows, to the side, up or down, as a fraction of the diagonal of the canvas.
/// `None` if birds can't grow, because they stand in rows or in front of each other.
fn nudge(layout: &Layout) -> Option<f32> {
    match layout {
        Layout::Packed | Layout::Stare(_) | Layout::Shape(_) => Some(0.08),
        // They would leave the line on which they are.
        Layout::Ring | Layout::Flock(_) => Some(0.02),
        _ => None,
    }
}

/// The last arrangement, made from the one `before` it. `chosen` are the birds of the task, by their positions in that one.
pub(crate) fn arrange(
    task: &Task,
    before: &Arrangement,
    have_left: bool,
    chosen: &[usize],
) -> Result<Arranged> {
    let position = |bird: usize| chosen.iter().position(|k| *k == bird);
    let times = task.canvas.x / before.size[0] as f32;
    let mut before = before.clone().scaled(times);
    for caption in &mut before.setting.captions {
        caption.bird = caption.bird.and_then(position);
    }
    let place = |place: &Place| {
        let bird = position(place.bird)?;
        Some(Place { bird, ..*place })
    };
    let mut places = Vec::from_iter(before.places.iter().filter_map(place));
    let star = match task.style.layout {
        Layout::Stare(star) => star,
        _ => None,
    };
    let nudge = nudge(&task.style.layout);
    // If nobody leaves, there is nothing to fill.
    let have_left = have_left || places.len() < before.places.len();
    if let Some(nudge) = nudge.filter(|_| have_left) {
        let sizes = |k: usize| {
            let Place { bird, size, .. } = places[k];
            let weight = match star {
                Some(star) if bird == star => stare::weight(task, star),
                _ => task.weights[bird],
            };
            let goal = (EXTRA * task.usual * weight).min(task.largest[bird]);
            Some([size, goal.max(size)])
        };
        let room = room(&before.setting, before.center);
        let its = Vec::from_iter(places.iter().map(|place| task.birds[place.bird]));
        let grown = grow_between(&its, task.canvas, &task.style, room, &places, &sizes, nudge);
        let larger = |(now, place): (Place, Place)| if now.size < place.size { place } else { now };
        places = grown.into_iter().zip(places).map(larger).collect();
    }
    let center = before.center;
    let look = |place: &Place| {
        let along = (place.at - center).angle() + 90.0;
        (nudge.is_some() && Some(place.bird) != star).then(|| task.look(center, along))
    };
    Ok(Arranged {
        looks: places.iter().map(look).collect(),
        reasons: Vec::from_iter(
            star.and_then(|star| stare::reason(&task.birds, star, true, &places)),
        ),
        center,
        setting: before.setting,
        places,
    })
}

/// Gives some birds that have come in the place of others as much room as their neighbors leave them, but no more than they have.
/// The neighbors stay as they are.
pub(crate) fn squeeze(
    arrangement: &mut Arrangement,
    birds: &[Bird],
    style: &Style,
    is_new: &dyn Fn(usize) -> bool,
) {
    if nudge(&style.layout).is_none() {
        return;
    }
    let [width, height] = arrangement.size.map(|side| side as f32);
    let places = &arrangement.places;
    let its = Vec::from_iter(places.iter().map(|place| &birds[place.bird]));
    let sizes = |k: usize| {
        let Place { bird, size, .. } = places[k];
        is_new(bird).then_some([FIRST * size, size])
    };
    let room = room(&arrangement.setting, arrangement.center);
    let canvas = Point::new(width, height);
    arrangement.places = grow_between(&its, canvas, style, room, places, &sizes, 0.0);
}

fn room(setting: &Setting, center: Point) -> Room<'_> {
    match &setting.paper {
        Some(paper) => Room::Within(paper),
        None => Room::Around(center),
    }
}
