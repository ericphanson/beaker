//! Which bird lies on top, and what is hidden by it.

use crate::bird::Bird;
use crate::place::Place;

/// Covering less of a face than this does not matter.
const BARELY: f32 = 0.05;

/// The fraction of each face that other birds hide. `places` is ordered from back to front.
pub fn hidden(birds: &[Bird], places: &[Place]) -> Vec<f32> {
    let frames = Vec::from_iter(places.iter().map(Place::frame));
    let hidden = |k: usize| {
        let face = &birds[places[k].bird].face;
        let is_hidden = |p: &&crate::geometry::Point| {
            let p = frames[k].to_canvas(**p);
            (k + 1..places.len()).any(|above| {
                let bird = &birds[places[above].bird];
                bird.outline.distance(frames[above].to_bird(p)) < 0.0
            })
        };
        face.iter().filter(is_hidden).count() as f32 / face.len().max(1) as f32
    };
    (0..places.len()).map(hidden).collect()
}

/// Reorders birds, which are given from back to front, so that nobody covers the face of another if
/// that can be avoided. Birds change places only where it helps, so that a picture that moves stays
/// calm.
pub fn uncover(birds: &[Bird], places: &mut Vec<Place>) {
    *places = order(birds, places)
        .into_iter()
        .map(|k| places[k])
        .collect();
}

/// The positions of the birds in `places`, in the order in which [`uncover`] puts them.
pub(crate) fn order(birds: &[Bird], places: &[Place]) -> Vec<usize> {
    let count = places.len();
    let frames = Vec::from_iter(places.iter().map(Place::frame));
    // For each bird the faces that it would cover if it were above them, and how much of them.
    let mut covers = vec![Vec::new(); count];
    for (below, place) in places.iter().enumerate() {
        let bird = &birds[place.bird];
        let Some((center, size)) = bird.head else {
            continue;
        };
        let center = frames[below].to_canvas(center);
        for (above, other) in places.iter().enumerate() {
            let outline = &birds[other.bird].outline;
            // Farther away than the face and its bill reach.
            let distance = outline.distance(frames[above].to_bird(center)) * other.size;
            if above == below || distance > 2.0 * size * place.size {
                continue;
            }
            let is_covered = |p: &&crate::geometry::Point| {
                outline.distance(frames[above].to_bird(frames[below].to_canvas(**p))) < 0.0
            };
            let count = bird.face.iter().filter(is_covered).count();
            let share = count as f32 / bird.face.len().max(1) as f32;
            if share > BARELY {
                covers[above].push((below, share));
            }
        }
    }
    // From the front, always take the bird that covers the least of those that are left. Of several, take
    // the one that was in front before.
    let mut costs = Vec::from_iter(covers.iter().map(|c| c.iter().map(|(_, s)| s).sum::<f32>()));
    let mut left = Vec::from_iter(0..count);
    let mut order = Vec::with_capacity(count);
    while !left.is_empty() {
        let cost = |k: usize| (costs[left[k]] / BARELY).round();
        let cheaper = |a: &usize, b: &usize| cost(*b).total_cmp(&cost(*a)).then(a.cmp(b));
        let Some(next) = (0..left.len()).max_by(cheaper) else {
            break;
        };
        let front = left.remove(next);
        for (above, covers) in covers.iter().enumerate() {
            let covered = covers.iter().filter(|(below, _)| *below == front);
            costs[above] -= covered.map(|(_, share)| share).sum::<f32>();
        }
        order.push(front);
    }
    order.reverse();
    order
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Point;
    use crate::made_up;

    #[test]
    fn a_face_is_hidden_until_its_bird_comes_to_the_front() {
        let birds = made_up::birds(3);
        let (head, _) = birds[0].head.unwrap();
        // The middle of the second bird is on the head of the first.
        let place = |bird, at| Place::new(bird, at, 100.0);
        let mut places = vec![
            place(0, Point::default()),
            place(1, head * 100.0),
            place(2, Point::new(900.0, 0.0)),
        ];
        let before = hidden(&birds, &places);
        assert!(before[0] > 0.5 && before[1..] == [0.0, 0.0], "{before:?}");
        uncover(&birds, &mut places);
        assert!(hidden(&birds, &places).iter().all(|share| *share < 0.1));
        let order = Vec::from_iter(places.iter().map(|place| place.bird));
        assert_eq!(order, [1, 0, 2], "the third need not move");
        let calm = places.clone();
        uncover(&birds, &mut places);
        assert_eq!(places, calm);
    }
}
