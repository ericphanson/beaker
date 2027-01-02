//! Everybody looks at one bird, which is larger than the others and in their midst.

use anyhow::Result;

use super::packed::fill;
use super::{Arranged, Task};
use crate::bird::Bird;
use crate::geometry::{median, Point};
use crate::packing::{pack, Room};
use crate::place::{Place, Posed};
use crate::reason::{Reason, Source, SAME_SIZE};
use crate::setting::Setting;
use crate::Dial;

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
    let is_chosen = star.is_some();
    let star = star.unwrap_or_else(|| most_striking(&task.birds));
    let middle = Point::new(0.5 * task.canvas.x, LOW * task.canvas.y);
    if task.birds.is_empty() {
        return Ok(Arranged {
            center: middle,
            ..Arranged::default()
        });
    }
    // The star stays as it was photographed, wherever it looks.
    let as_photographed = Bird::joined(&[(task.birds[star], Place::new(0, Point::default(), 1.0))]);
    let mut birds = task.birds.clone();
    birds[star] = &as_photographed;
    let mut weights = task.weights.clone();
    let larger = weight(task, star);
    weights[star] = larger;
    let areas = weights.iter().map(|weight| weight * weight).sum::<f32>();
    let size = (COVERED * task.canvas.x * task.canvas.y / areas).sqrt() * larger;
    let (head, _) = task.birds[star].head.unwrap_or_default();
    let first = Place::new(star, middle, size);
    let mut face = first.frame().to_canvas(head);
    let packed = Task {
        birds,
        weights,
        ..task.clone()
    };
    let mut places = Vec::new();
    for _ in 0..ROUNDS {
        let look = |at: Point| task.look(face, (at - face).angle() + 90.0);
        let room = Room::Around(middle);
        places = pack(&packed, room, &look)?;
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
                .map(|other| one.gap(other, least))
                .fold(least, f32::min)
        };
        let mut turned = all[k].clone();
        turned.put(aimed.place);
        if gap(&turned) >= gap(&all[k]) {
            all[k] = turned;
            places[k] = aimed.place;
        }
    }
    fill(task, &mut places);
    let face = places[star].frame().to_canvas(head);
    let look = |place: &Place| {
        let look = task.look(face, (place.at - face).angle() + 90.0);
        (place.bird != star).then_some(look)
    };
    Ok(Arranged {
        looks: places.iter().map(look).collect(),
        reasons: Vec::from_iter(reason(&task.birds, star, is_chosen, &places)),
        center: face,
        setting: Setting::default(),
        places,
    })
}

/// The weight of the star.
pub(super) fn weight(task: &Task, star: usize) -> f32 {
    task.sizes[star] * task.style.dials.get(Dial::Middle).unwrap_or(LARGER)
}

/// Why this bird is the star, if there are others.
pub(super) fn reason(
    birds: &[&Bird],
    star: usize,
    is_chosen: bool,
    places: &[Place],
) -> Option<(usize, Reason)> {
    let middle = places.iter().find(|place| place.bird == star)?;
    let others = places.iter().filter(|place| place.bird != star);
    let usual = median(others.map(|place| place.size))?;
    let is_larger = middle.size > SAME_SIZE.end() * usual;
    Some((star, why(birds, star, is_chosen, is_larger)))
}

fn why(birds: &[&Bird], star: usize, is_chosen: bool, is_larger: bool) -> Reason {
    let so = match is_larger {
        true => "In the middle and larger than the others",
        false => "In the middle",
    };
    if is_chosen {
        return Reason::new("Your choice", Source::Person, so).because("you chose it");
    }
    if !birds[star].looks_at_us() {
        return Reason::new("Sharpest bird", Source::Photo, so).because("it is the sharpest one");
    }
    let reason = Reason::new("Looks at the camera", Source::Photo, so);
    let reason = reason.because("it looks at the camera in your photo");
    match birds.iter().filter(|bird| bird.looks_at_us()).count() {
        1 => reason,
        _ => reason.and("is the sharpest of those that do"),
    }
}

/// A bird that looks at us, and of several the one with the most detail.
pub(crate) fn most_striking(birds: &[&Bird]) -> usize {
    let looks = |k: &usize| (birds[*k].looks_at_us(), birds[*k].crisp());
    let compare = |a: &usize, b: &usize| {
        let ((a, sharp), (b, sharper)) = (looks(a), looks(b));
        a.cmp(&b).then(sharp.total_cmp(&sharper))
    };
    (0..birds.len()).max_by(compare).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bird::Names;
    use crate::traits::{Flight, Gait, Life, Traits};
    use crate::{arrange, made_up, Layout, Sizes, Style};

    #[test]
    fn the_middle_bird_is_larger_than_others_of_its_size() {
        let mut birds = made_up::birds(7);
        for (k, bird) in birds.iter_mut().enumerate() {
            let traits = Traits {
                mass: if k < 2 { 10.0 } else { 500.0 },
                wing: 100.0,
                company: 0.0,
                life: Life::Percher,
                gait: Gait::Hops,
                flight: Flight::Flaps,
                is_nocturnal: false,
                diet: None,
                foraging: None,
                habitat: None,
                migration: None,
            };
            bird.about.names = Some(Names {
                traits: Some(traits),
                ..Names::default()
            });
        }
        // How much larger the bird in the middle is than a usual one.
        let larger = |star, middle, sizes: Sizes| {
            let dials = [(Dial::Middle, middle), (Dial::Sizes, sizes as u8 as f32)];
            let style = Style {
                dials: dials.into_iter().collect(),
                ..Style::of(Layout::Stare(Some(star)))
            };
            let places = arrange(&birds, [600, 400], &style, &|_| true)
                .unwrap()
                .places;
            let size = |k| places.iter().find(|place| place.bird == k).unwrap().size;
            size(star) / size(6)
        };
        for sizes in [Sizes::Equal, Sizes::Natural] {
            let by = larger(0, 300.0, sizes) / larger(0, 150.0, sizes);
            assert!(by > 1.4, "{by}"); // The others are enlarged where there is room
        }
        let of_species = |star| {
            let [natural, equal] =
                [Sizes::Natural, Sizes::Equal].map(|sizes| larger(star, 150.0, sizes));
            natural / equal
        };
        let [wren, crow] = [0, 5].map(of_species);
        assert!(wren < 0.7 && crow > 0.9, "{wren} {crow}");
    }
}
