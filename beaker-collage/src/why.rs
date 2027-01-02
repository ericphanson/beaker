//! Why birds are as large as they are, and look where they do, in all layouts. Each layout knows the reasons for its own places,
//! and `flaw` those for birds that are left out.

use crate::aim::{Chosen, Look};
use crate::bird::Bird;
use crate::geometry::{wrap, Point};
use crate::layouts::{branch, there, Task};
use crate::place::Place;
use crate::reason::{compared, Reason, Source, SAME_SIZE};
use crate::{Gaze, Layout};

/// What decided about the size of a bird. Each number is a factor, which is 1 for the usual bird.
pub(crate) struct Size {
    /// How large its species is.
    pub species: f32,
    /// How large it can be with the pixels that it has in its photo.
    pub photo: f32,
    /// How large it looks in the end, at least and at most.
    pub seen: [f32; 2],
    /// How many other birds there are.
    pub others: usize,
}

impl Size {
    /// `None` if it is about as large as the others, or if that has another cause.
    pub fn why(&self, bird: &Bird) -> Option<Reason> {
        /// A bird that is crisp at less than this fraction of its size is blurred.
        const CRISP: f32 = 0.8;
        let [least, most] = self.seen;
        let (small, large) = (*SAME_SIZE.start(), *SAME_SIZE.end());
        let of_species = |times: f32| {
            let about = &bird.about;
            Reason::of_size(about.names.as_ref(), about.is_flying(), times, self.others)
        };
        if least > large && self.species > large {
            return Some(of_species(least));
        }
        if most >= small {
            return None;
        }
        if self.species < small && self.species <= self.photo {
            return Some(of_species(most));
        }
        let (known, why) = match bird.crisp() < CRISP * bird.unit {
            true => ("Less detail", "it would look blurry at a larger size"),
            false => ("Few pixels", "it has few pixels in your photo"),
        };
        let reason = Reason::new(known, Source::Photo, compared(most, self.others));
        (self.photo < small).then(|| reason.because(why))
    }
}

/// Why a bird of a layout looks where it does in this one of the `places`, where it should `look`.
pub(crate) fn it_looks(
    task: &Task,
    places: &[Place],
    place: &Place,
    look: Look,
    chosen: Chosen,
) -> Option<Reason> {
    let is_at_bird = matches!(task.style.layout, Layout::Stare(_));
    let look = match look {
        Look::At(head) if is_at_bird && task.style.gaze == Gaze::In => {
            Look::At(part_of_other(task, places, place, head).unwrap_or(head))
        }
        look => look,
    };
    let is_on_twig = task.style.layout == Layout::Branch;
    // On a slope, a bird leans, but doesn't look elsewhere.
    let level = Place {
        turn: if is_on_twig { 0.0 } else { place.turn },
        ..*place
    };
    let (bird, there) = (task.birds[place.bird], there(&task.style, look));
    task.style.aiming().why(bird, &level, look, there, chosen)
}

/// The part of another bird at which a bird looks, or almost. It should look at the `head`, but people see that it looks at the other
/// one wherever it looks at it.
fn part_of_other(task: &Task, places: &[Place], place: &Place, head: Point) -> Option<Point> {
    /// So many points are compared from side to side, and from top to bottom.
    const POINTS: usize = 9;
    let bird = task.birds[place.bird];
    let (from, way) = (place.frame().to_canvas(bird.head?.0), bird.gaze?);
    let way = place.direction(way);
    let covers = |other: &Place, at: Point| {
        let outline = &task.birds[other.bird].outline;
        outline.distance(other.frame().to_bird(at))
    };
    let others = places.iter().filter(|other| other.bird != place.bird);
    let other = others.min_by(|a, b| covers(a, head).total_cmp(&covers(b, head)))?;
    let bounds = other.bounds(task.birds[other.bird]);
    let points = (0..POINTS * POINTS).map(|k| {
        let [x, y] = [k % POINTS, k / POINTS].map(|k| (k as f32 + 0.5) / POINTS as f32);
        let size = bounds.size();
        Point::new(bounds.left + x * size.x, bounds.top + y * size.y)
    });
    let points = points.filter(|at| covers(other, *at) < 0.0);
    let off = |at: &Point| wrap((*at - from).angle() - way).abs();
    points.min_by(|a, b| off(a).total_cmp(&off(b)))
}

/// The reasons that are the same for all places of a bird. Most birds have only one.
pub(crate) fn everywhere(mut reasons: impl Iterator<Item = Vec<Reason>>) -> Vec<Reason> {
    let mut first = reasons.next().unwrap_or_default();
    for others in reasons {
        first.retain(|why| others.contains(why));
    }
    first
}

/// Why a bird isn't upright, if the place is the cause.
pub(crate) fn it_leans(task: &Task, place: &Place) -> Option<Reason> {
    let is_on_twig = task.style.layout == Layout::Branch;
    is_on_twig.then(|| branch::why_leans(place)).flatten()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::median;
    use crate::{arrange_with, made_up, Arrangement, Dial, Gaze, Shape, Sizes, Style, LEFT_OUT};

    const SIZE: [u32; 2] = [1200, 800];
    const COUNT: usize = 11;
    /// These are cut off, torn and blurred.
    const FLAWED: [usize; 3] = [2, 5, 9];

    /// Birds of small and large species, of which one is cut off, one has few pixels, and one is blurred.
    fn birds() -> Vec<Bird> {
        let mut birds = made_up::of_masses(made_up::birds(COUNT), &[15.0, 300.0, 5000.0]);
        birds[FLAWED[0]].is_cut = [true; 4];
        birds[FLAWED[1]].unit *= 0.1;
        birds[FLAWED[2]].unit *= 0.5;
        birds
    }

    fn arranged(birds: &[Bird], wanted: &[usize], style: &Style) -> Arrangement {
        arrange_with(birds, wanted, SIZE, style, &|_| true).unwrap()
    }

    fn styles() -> impl Iterator<Item = Style> {
        Layout::ALL.into_iter().map(Style::of)
    }

    #[test]
    fn every_bird_is_there_or_left_out_for_a_reason() {
        let birds = birds();
        for style in styles() {
            let found = arranged(&birds, &[], &style);
            for (k, reasons) in found.reasons.iter().enumerate() {
                let is_there = found.places.iter().any(|place| place.bird == k);
                let why_not = reasons.iter().filter(|why| why.so == LEFT_OUT);
                let why_not = Vec::from_iter(why_not);
                assert_eq!(why_not.len(), usize::from(!is_there), "{style:?} {k}");
                assert!(why_not.iter().all(|why| why.text.is_some()));
                assert!(is_there || reasons.len() == 1, "{reasons:?}");
                for why in reasons {
                    let text = why.text.as_ref();
                    assert!(text.is_none_or(|text| text.starts_with(&why.so)), "{why:?}");
                }
            }
        }
    }

    #[test]
    fn birds_that_are_called_large_or_small_are() {
        let birds = birds();
        let mut told = 0;
        for style in styles() {
            for sizes in Sizes::ALL {
                let mut style = style.clone();
                style.dials.set(Dial::Sizes, Some(sizes as u8 as f32));
                let found = arranged(&birds, &[], &style);
                let usual = median(found.places.iter().map(|place| place.size)).unwrap();
                let others = found.places.iter().map(|place| place.bird);
                let others = std::collections::BTreeSet::from_iter(others).len() - 1;
                for place in &found.places {
                    let times = place.size / usual;
                    let mut reasons = found.reasons[place.bird].iter();
                    let of_size = [0.5, 2.0].map(|times| compared(times, others));
                    let why = reasons.find(|why| of_size.contains(&why.so.as_str()));
                    if let Some(why) = why {
                        assert_eq!(why.so, compared(times, others), "{style:?} {why:?}");
                        told += 1;
                    }
                }
            }
        }
        assert!(told > 0);
    }

    #[test]
    fn birds_that_are_said_to_look_somewhere_do() {
        let birds = birds();
        let mut told = [0, 0];
        for layout in [Layout::Packed, Layout::Ring] {
            for gaze in [Gaze::In, Gaze::Out, Gaze::Left, Gaze::Right] {
                let style = Style {
                    gaze,
                    ..Style::of(layout.clone())
                };
                let found = arranged(&birds, &[], &style);
                let look = match gaze {
                    Gaze::In => Look::At(found.center),
                    Gaze::Out => Look::AwayFrom(found.center),
                    Gaze::Left => Look::Toward(180.0),
                    _ => Look::Toward(0.0),
                };
                let there = there(&style, look);
                for place in &found.places {
                    let bird = &birds[place.bird];
                    let mut reasons = found.reasons[place.bird].iter();
                    let Some(why) = reasons.find(|why| why.so.ends_with(there)) else {
                        continue;
                    };
                    let head = place.frame().to_canvas(bird.head.unwrap().0);
                    let off = look.from(head).unwrap() - place.direction(bird.gaze.unwrap());
                    let is_right = wrap(off).abs() < 61.0;
                    let is_said = why.so.starts_with("Looks");
                    assert!(is_right || !is_said, "{style:?} {off}: {why:?}");
                    told[usize::from(is_said)] += 1;
                }
            }
        }
        assert!(told.iter().all(|count| *count > 0), "{told:?}");
    }

    /// A bird that looks at the feet of the one in the middle doesn't look past it.
    #[test]
    fn birds_that_are_said_to_look_past_the_one_in_the_middle_do() {
        const MIDDLE: usize = 3;
        let birds = birds();
        let mut told = 0;
        for seed in 0..6 {
            let style = Style {
                seed,
                ..Style::of(Layout::Stare(Some(MIDDLE)))
            };
            let found = arranged(&birds, &[], &style);
            let there = there(&style, Look::At(Point::default()));
            let middle = found.places.iter().find(|place| place.bird == MIDDLE);
            let middle = middle.unwrap();
            let looks_at = |place: &Place| {
                let bird = &birds[place.bird];
                let head = place.frame().to_canvas(bird.head.unwrap().0);
                let way = Point::toward(place.direction(bird.gaze.unwrap()));
                let outline = &birds[MIDDLE].outline;
                let mut steps = (1..200).map(|k| head + way * (k as f32 * 5.0));
                steps.any(|at| outline.distance(middle.frame().to_bird(at)) < 0.0)
            };
            for place in &found.places {
                let mut reasons = found.reasons[place.bird].iter();
                let why = reasons.find(|why| why.so.ends_with(there));
                if let Some(why) = why.filter(|why| !why.so.starts_with("Looks")) {
                    assert!(!looks_at(place), "{seed}: {why:?}");
                    told += 1;
                }
            }
        }
        assert!(told > 0);
    }

    #[test]
    fn only_what_a_person_has_chosen_is_called_their_choice() {
        let birds = birds();
        let chosen = |found: &Arrangement| {
            let all = found.reasons.iter().enumerate();
            let by_hand = |reasons: &[Reason]| reasons.iter().any(|why| why.from == Source::Person);
            Vec::from_iter(all.filter(|(_, why)| by_hand(why)).map(|(k, _)| k))
        };
        for style in styles() {
            assert!(chosen(&arranged(&birds, &[], &style)).is_empty());
            let found = arranged(&birds, &FLAWED[..1], &style);
            assert!(found.places.iter().any(|place| place.bird == FLAWED[0]));
            let is_right = |by_hand: &[usize]| by_hand == &FLAWED[..1];
            assert!(is_right(&chosen(&found)), "{style:?}");
            let original = &found.reasons[FLAWED[0]];
            let automatic = Reason::edited(original, false, false, false, 1.0);
            assert!(automatic.iter().all(|why| why.from != Source::Person));
            assert_eq!(Reason::edited(original, true, false, false, 1.0), *original);
            let moved = Reason::edited(original, false, true, false, 1.0);
            assert!(moved.iter().any(|why| why.from == Source::Person));
            assert!(moved.iter().all(|why| !original.contains(why)));
        }
        for layout in [Layout::Stare(Some(3)), Layout::Shape(Shape::Bird(Some(3)))] {
            let found = arranged(&birds, &[], &Style::of(layout));
            assert_eq!(chosen(&found), [3]);
        }
        let usual = Style::of(Layout::Ring);
        let styles = [
            Style {
                gaze: Gaze::At(Point::new(0.1, 0.1)),
                ..usual.clone()
            },
            // Only some of them look to the same side without being mirrored.
            Style {
                may_mirror: false,
                ..Style::of(Layout::Packed)
            },
            Style {
                max_turn: 0.0,
                ..usual
            },
        ];
        for style in styles {
            assert!(
                !chosen(&arranged(&birds, &[], &style)).is_empty(),
                "{style:?}"
            );
        }
    }
}
