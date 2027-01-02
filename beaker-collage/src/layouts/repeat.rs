//! A tile for wrapping paper: birds side by side that continue at the opposite edge. In every other row
//! they look the other way.

use anyhow::Result;

use super::{Arranged, Task};
use crate::aim::Look;
use crate::geometry::Point;
use crate::packing::{pack, Room};
use crate::place::Place;
use crate::Gaze;

/// The height of a row, compared with the side of the square that each bird has on average.
const ROW: f32 = 1.3;

pub(crate) fn arrange(task: &Task) -> Result<Arranged> {
    let canvas = task.canvas;
    let count = task.birds.len().max(1) as f32;
    let square = (canvas.x * canvas.y / count).sqrt();
    // An even number, because the first row is also the one after the last.
    let rows = 2.0 * (canvas.y / (2.0 * ROW * square)).round().max(1.0);
    let look = |at: Point| {
        let is_odd = (at.y / canvas.y * rows).floor().rem_euclid(2.0) == 1.0;
        match task.style.gaze {
            Gaze::In | Gaze::Around => Look::Toward(if is_odd { 180.0 } else { 0.0 }),
            Gaze::Out => Look::Toward(if is_odd { 0.0 } else { 180.0 }),
            _ => task.look(canvas / 2.0, 0.0),
        }
    };
    let packed = pack(task, Room::Endless, &look)?;
    let mut places = Vec::new();
    for place in packed {
        let at = Point::new(
            place.at.x.rem_euclid(canvas.x),
            place.at.y.rem_euclid(canvas.y),
        );
        for (x, y) in (-1..=1).flat_map(|y| (-1..=1).map(move |x| (x, y))) {
            let at = at + Point::new(x as f32 * canvas.x, y as f32 * canvas.y);
            let copy = Place { at, ..place };
            let bounds = copy.bounds(task.birds[place.bird]);
            // Its border and shadow are a little larger than the bird.
            let more = 0.15 * place.size;
            let is_on = bounds.right > -more
                && bounds.bottom > -more
                && bounds.left < canvas.x + more
                && bounds.top < canvas.y + more;
            if is_on {
                places.push(copy);
            }
        }
    }
    let looks = places.iter().map(|place| Some(look(place.at))).collect();
    Ok(Arranged {
        places,
        center: canvas / 2.0,
        looks,
        ..Arranged::default()
    })
}
