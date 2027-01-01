//! Birds side by side all over the canvas, like stickers on a poster.

use anyhow::Result;

use super::{Arranged, Side, Task};
use crate::bird::Bird;
use crate::geometry::{Point, Rect};
use crate::packing::{pack, settle, Room};
use crate::place::Place;
use crate::setting::Setting;
use crate::{Gaze, Style};

/// Birds that are cut off take up at most this fraction of a side of the canvas.
const FULL: f32 = 0.9;

pub(crate) fn arrange(task: &Task) -> Result<Arranged> {
    let center = task.canvas / 2.0;
    let look = |at: Point| task.look(center, (at - center).angle() + 90.0);
    let room = Room::Around(center);
    let mut places = match &task.near {
        Some(near) => settle(task, room, &look, near)?,
        None => pack(task, room, &look)?,
    };
    if task.sides.iter().all(Option::is_none) {
        fill(task, &mut places);
    }
    Ok((places, center, Setting::default()))
}

/// Enlarges a finished arrangement so that it reaches the edges of the canvas.
pub(crate) fn fill(task: &Task, places: &mut [Place]) {
    let bounds = places
        .iter()
        .map(|place| place.bounds(task.birds[place.bird]));
    let bounds = Rect::around(bounds.flat_map(|bounds| bounds.corners()));
    // The same space as at the edge that is reached already.
    let Point { x, y } = task.canvas;
    let edges = [bounds.left, bounds.top, x - bounds.right, y - bounds.bottom];
    let margin = edges.into_iter().fold(f32::INFINITY, f32::min).max(0.0);
    let room = task.canvas - Point::new(margin, margin) * 2.0;
    let zoom = (room.x / bounds.size().x).min(room.y / bounds.size().y);
    for place in places {
        place.at = (place.at - bounds.center()) * zoom + task.canvas / 2.0;
        place.size *= zoom;
    }
}

/// Where birds that are cut off have to be, as long as there is room for them at the edge of the
/// canvas. `None` for all others.
pub(crate) fn sides(
    birds: &[Bird],
    canvas: [u32; 2],
    usual: f32,
    style: &Style,
) -> Vec<Option<Side>> {
    let [width, height] = canvas.map(|side| FULL * side as f32);
    let mut room = [height, width, height, width];
    let side = |bird: &Bird| {
        let [left, top, right, bottom] = bird.is_cut;
        if bird.is_cut == [false; 4] || left && right || top && bottom {
            return None;
        }
        let needs = Rect::around(bird.outline.extremes.iter().copied()).size() * usual;
        let needs = [needs.y, needs.x, needs.y, needs.x];
        let as_it_was = Side {
            touches: bird.is_cut,
            is_mirrored: false,
        };
        let mirrored = Side {
            touches: [right, top, left, bottom],
            is_mirrored: true,
        };
        let has_room = |side: &Side| (0..4).all(|k| !side.touches[k] || needs[k] <= room[k]);
        let may_mirror = style.may_mirror && style.gaze != Gaze::AsPhotographed;
        let options = [Some(as_it_was), may_mirror.then_some(mirrored)];
        let side = options.into_iter().flatten().find(has_room)?;
        for k in (0..4).filter(|&k| side.touches[k]) {
            room[k] -= needs[k];
        }
        Some(side)
    };
    birds.iter().map(side).collect()
}
