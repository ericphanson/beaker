//! Everybody looks at one bird, which is larger than the others and in their midst.

use anyhow::Result;

use super::packed::fill;
use super::{Arranged, Task};
use crate::bird::Bird;
use crate::geometry::Point;
use crate::packing::{pack, Room};
use crate::place::{Place, Posed};
use crate::setting::Setting;

/// How much larger the star is than others.
const LARGER: f32 = 1.5;
/// Where it is, as a fraction of the height. Few photographed birds look up, so there should be more
/// above the star than below it.
const LOW: f32 = 0.56;
/// The part of the canvas that birds cover, for estimating the size of the star.
const COVERED: f32 = 0.42;
/// If its face is farther than this from where the others look, in sizes, they are packed again, at most
/// so often.
const NEAR: f32 = 0.12;
const ROUNDS: usize = 3;

pub(crate) fn arrange(task: &Task, star: Option<usize>) -> Result<Arranged> {
    let star = star.unwrap_or_else(|| most_striking(&task.birds));
    let middle = Point::new(0.5 * task.canvas.x, LOW * task.canvas.y);
    if task.birds.is_empty() {
        return Ok((Vec::new(), middle, Setting::default()));
    }
    // The star stays as it was photographed, wherever it looks.
    let as_photographed = Bird::joined(&[(task.birds[star], Place::new(0, Point::default(), 1.0))]);
    let mut birds = task.birds.clone();
    birds[star] = &as_photographed;
    let mut weights = task.weights.clone();
    weights[star] = LARGER;
    let areas = weights.iter().map(|weight| weight * weight).sum::<f32>();
    let size = (COVERED * task.canvas.x * task.canvas.y / areas).sqrt() * LARGER;
    let (head, _) = task.birds[star].head.unwrap_or_default();
    let mut face = Place::new(star, middle, size).frame().to_canvas(head);
    let packed = Task {
        birds,
        weights,
        ..task.clone()
    };
    let mut places = Vec::new();
    for _ in 0..ROUNDS {
        let look = |at: Point| task.look(face, (at - face).angle() + 90.0);
        places = pack(&packed, Room::Around(middle), &look)?;
        // Only now it is known where the face is.
        let place = places[star];
        let moved = place.frame().to_canvas(head) - face;
        face += moved;
        if moved.length() < NEAR * place.size {
            break;
        }
    }
    // Where there is room, birds turn toward where the face is in the end.
    let aiming = task.style.aiming();
    let posed = |place: &Place| Posed::new(task.birds[place.bird], *place, 0.0);
    let mut all = Vec::from_iter(places.iter().map(posed));
    for k in (0..places.len()).filter(|k| *k != star) {
        let place = places[k];
        let look = task.look(face, (place.at - face).angle() + 90.0);
        let Some(aimed) = aiming.on_side(task.birds[k], place, look) else {
            continue;
        };
        let least = task.style.spacing * place.size;
        let gap = |one: &Posed| {
            let others = all.iter().filter(|other| other.place.bird != k);
            others
                .map(|other| one.gap(other, least).distance)
                .fold(least, f32::min)
        };
        let turned = posed(&aimed.place);
        if gap(&turned) >= gap(&all[k]) {
            all[k] = turned;
            places[k] = aimed.place;
        }
    }
    fill(task, &mut places);
    let face = places[star].frame().to_canvas(head);
    Ok((places, face, Setting::default()))
}

/// A bird that looks at us, and of several the one with the most detail.
fn most_striking(birds: &[&Bird]) -> usize {
    let looks = |k: &usize| (birds[*k].looks_at_us(), birds[*k].crisp());
    let compare = |a: &usize, b: &usize| {
        let ((a, sharp), (b, sharper)) = (looks(a), looks(b));
        a.cmp(&b).then(sharp.total_cmp(&sharper))
    };
    (0..birds.len()).max_by(compare).unwrap_or(0)
}
