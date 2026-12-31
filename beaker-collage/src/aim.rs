//! Making birds look somewhere, by mirroring and turning them.
//!
//! Mirroring swaps left and right but keeps how far up a bird looks. So a bird can always look to
//! the right side, and only the difference in elevation has to be turned. Photographed birds mostly
//! look level or a little down, which is why layouts choose who goes where before they turn anyone.

use serde::{Deserialize, Serialize};

use crate::bird::Bird;
use crate::geometry::{wrap, Point};
use crate::place::Place;

/// What a degree of turning costs, in degrees of looking past the target.
const TURNING: f32 = 0.25;
/// Birds in flight look natural when turned this many times as far as others.
const IN_FLIGHT: f32 = 2.0;
/// How many degrees count as behind a bird, on each side, for birds that turn only a little.
const BEHIND: f32 = 75.0;
/// A target within this many head sizes of the middle of the head has less and less of an effect. The direction to it
/// changes with every little movement, and a bird can't look at its own head anyway.
const NEAR: f32 = 1.0;
/// Rounds in which the turn and the position of the head are matched to each other, and how far they go
/// each time. All the way would swing back and forth if the target is near the head.
const ROUNDS: usize = 6;
const PACE: f32 = 0.65;

/// Where birds look. Each layout has its own default.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Gaze {
    AsPhotographed,
    /// At the center of the layout.
    In,
    /// Away from the center of the layout.
    Out,
    Left,
    Right,
    /// To the left or to the right, whichever more birds do already.
    OneWay,
    /// Along the line on which the birds stand, one behind the other.
    Around,
    /// At a point, in fractions of the width and height of the canvas.
    At(Point),
}

/// Where one bird should look from its place.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Look {
    AsPhotographed,
    /// In a direction, in degrees.
    Toward(f32),
    /// At a point of the canvas.
    At(Point),
    /// Away from a point of the canvas.
    AwayFrom(Point),
}

impl Look {
    /// The direction for a head at this position. `None` for a bird that stays as photographed.
    pub fn from(self, head: Point) -> Option<f32> {
        match self {
            Look::AsPhotographed => None,
            Look::Toward(direction) => Some(direction),
            Look::At(point) => Some((point - head).angle()),
            Look::AwayFrom(point) => Some((head - point).angle()),
        }
    }
}

/// How much a bird may be changed to look where it should.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aiming {
    /// The largest turn in degrees. 0 leaves all birds as upright as they were, and 180 lets them turn all
    /// the way around. Birds in flight may turn twice as far.
    pub max_turn: f32,
    pub may_mirror: bool,
    /// Nobody notices when a bird looks past its target by this many degrees, but everybody notices a bird
    /// that leans. So it is turned only by what is more.
    pub slack: f32,
}

/// A bird that was aimed, and by how many degrees it looks past the target.
#[derive(Debug, Clone, Copy)]
pub struct Aimed {
    pub place: Place,
    pub miss: f32,
}

impl Aiming {
    /// Mirrors and turns a bird around its middle so that it looks where it should. All layouts and the
    /// live motion use this function.
    ///
    /// `loyalty` keeps a bird on the side to which it looks now, unless the other side is better by this
    /// many degrees. Use 0 for a bird that has not been aimed before.
    pub fn aim(&self, bird: &Bird, place: Place, look: Look, loyalty: f32) -> Aimed {
        let [now, other] = [place.is_mirrored, !place.is_mirrored].map(|is_mirrored| {
            self.on_side(
                bird,
                Place {
                    is_mirrored,
                    ..place
                },
                look,
            )
        });
        match (now, other) {
            (Some(now), Some(other)) if self.cost(&other) + loyalty < self.cost(&now) => other,
            (Some(now), _) => now,
            (None, Some(other)) => other,
            // It cannot be aimed.
            (None, None) => Aimed {
                place: Place {
                    turn: 0.0,
                    is_mirrored: false,
                    ..place
                },
                miss: 0.0,
            },
        }
    }

    /// The best that the bird can do without changing sides. `None` if it may not be on this side, or
    /// cannot be aimed.
    ///
    /// Compare both sides with this function, not with where the head is now: when a bird is mirrored,
    /// its head moves to the other side of its body, and with it the direction to the target.
    pub fn on_side(&self, bird: &Bird, mut place: Place, look: Look) -> Option<Aimed> {
        let gaze = bird.gaze.filter(|_| look != Look::AsPhotographed)?;
        if place.is_mirrored && !self.may_mirror {
            return None;
        }
        // The present turn does not matter, so that a bird that moves always has the same goal while its
        // target is at rest.
        place.turn = 0.0;
        let mut miss = 0.0;
        for round in 0..ROUNDS {
            let (head, size) = bird.head.unwrap_or_default();
            let head = place.frame().to_canvas(head);
            let target = look.from(head)?;
            let effect = match look {
                Look::At(point) | Look::AwayFrom(point) => {
                    ((point - head).length() / (NEAR * size * place.size).max(0.01)).min(1.0)
                }
                _ => 1.0,
            };
            let needed = wrap(target - place.direction(gaze) + place.turn);
            let turn = effect * self.turn(bird, needed);
            let is_direct = matches!(look, Look::Toward(_));
            let pace = if is_direct || round == 0 { 1.0 } else { PACE };
            place.turn = wrap(place.turn + pace * wrap(turn - place.turn));
            miss = effect * wrap(needed - place.turn).abs();
            if is_direct {
                break;
            }
        }
        Some(Aimed { place, miss })
    }

    /// By how much a bird is turned that should look elsewhere by so many degrees. What is behind it cannot
    /// be reached from either side, so it turns less and less. Otherwise it would tremble when the target
    /// is right behind it, because its head moves when it turns.
    pub(crate) fn turn(&self, bird: &Bird, needed: f32) -> f32 {
        let needed = wrap(needed);
        let max_turn = self.max_turn_of(bird);
        let turn = (needed.abs() - self.slack).max(0.0).copysign(needed);
        let behind = BEHIND * (1.0 - max_turn / 180.0);
        let reach = ((180.0 - needed.abs()) / behind.max(0.1)).min(1.0);
        turn.clamp(-max_turn * reach, max_turn * reach)
    }

    /// The largest turn of this bird, in degrees.
    pub fn max_turn_of(&self, bird: &Bird) -> f32 {
        (self.max_turn
            * if bird.about.is_flying() {
                IN_FLIGHT
            } else {
                1.0
            })
        .min(180.0)
    }

    /// How bad a result is, in degrees. On equal terms, a bird stays as it was photographed.
    pub fn cost(&self, aimed: &Aimed) -> f32 {
        let mirrored = if aimed.place.is_mirrored { 0.01 } else { 0.0 };
        (aimed.miss - self.slack).max(0.0) + TURNING * aimed.place.turn.abs() + mirrored
    }

    /// What it costs to give a place where birds should look in this direction to this bird, in square
    /// degrees, for [`seat`](crate::seats::seat). Large misses count much more than small ones. Birds
    /// without a known gaze fit anywhere, so they get the places where the others would miss most.
    pub fn misfit(&self, bird: &Bird, direction: f32) -> f32 {
        let place = Place::new(0, Point::default(), 1.0);
        let aimed = self.aim(bird, place, Look::Toward(direction), 0.0);
        let miss = (aimed.miss - self.slack).max(0.0);
        miss * miss + 0.05 * aimed.place.turn * aimed.place.turn
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bird::About;
    use crate::made_up;
    use crate::pose::Pose;

    fn aiming(max_turn: f32) -> Aiming {
        Aiming {
            max_turn,
            may_mirror: true,
            slack: 0.0,
        }
    }

    /// Where the bird looks on the canvas.
    fn gaze(bird: &Bird, place: &Place) -> f32 {
        place.direction(bird.gaze.unwrap())
    }

    /// It turns back as the point comes to its head, instead of turning around when the point passes.
    #[test]
    fn a_point_that_passes_the_head_does_not_jerk_the_bird() {
        for bird in made_up::birds(8) {
            let Some((head, size)) = bird.head.filter(|_| bird.gaze.is_some()) else {
                continue;
            };
            let place = Place::new(0, Point::new(300.0, 300.0), 100.0);
            let head = place.frame().to_canvas(head);
            for way in [0.0, 50.0, 100.0, 150.0] {
                let turn = |away: f32| {
                    let point = head + Point::toward(way) * (away * size * place.size);
                    let aimed = aiming(20.0).on_side(&bird, place, Look::At(point));
                    aimed.unwrap().place.turn
                };
                assert!(turn(0.0).abs() < 1.0, "{}", turn(0.0));
                let turns = Vec::from_iter((-60..=60).map(|k| turn(k as f32 / 40.0)));
                for pair in turns.windows(2) {
                    assert!((pair[1] - pair[0]).abs() < 4.0, "{turns:?}");
                }
            }
        }
    }

    #[test]
    fn birds_look_at_a_point_from_wherever_they_are() {
        let birds = made_up::birds(8);
        let target = Point::new(500.0, 400.0);
        for (k, bird) in birds.iter().enumerate() {
            let at = target + Point::toward(k as f32 * 45.0 + 10.0) * 300.0;
            let place = Place::new(k, at, 60.0);
            let look = Look::At(target);
            let aimed = aiming(180.0).aim(bird, place, look, 0.0);
            let Some((head, _)) = bird.head.filter(|_| bird.gaze.is_some()) else {
                assert_eq!(aimed.place, place, "its gaze is unknown");
                continue;
            };
            let head = aimed.place.frame().to_canvas(head);
            let off = wrap((target - head).angle() - gaze(bird, &aimed.place));
            assert!(off.abs() < 1.0 && aimed.miss < 1.0, "{k}: {off}");
            // The turn is limited, and the miss is what is left.
            let limited = aiming(10.0).aim(bird, place, look, 0.0);
            assert!(limited.place.turn.abs() <= 10.0);
            assert!(limited.miss <= aimed.place.turn.abs());
        }
    }

    /// The detector sees which way a head points even if it is too small to show an eye or a bill.
    #[test]
    fn birds_without_eye_and_bill_look_at_a_point_too() {
        let seen = made_up::birds(1).remove(0);
        let about = About {
            eyes: Vec::new(),
            bill: None,
            ..seen.about.clone()
        };
        let far = Bird::new((*seen.pixels).clone(), about).unwrap();
        assert!(far.hides_face() && !seen.hides_face());
        let place = Place::new(0, Point::default(), 100.0);
        let look = Look::At(Point::new(200.0, 300.0));
        let [far, seen] = [&far, &seen].map(|bird| aiming(180.0).aim(bird, place, look, 0.0));
        assert!(far.miss < 1.0, "{far:?}");
        assert_eq!(far.place, seen.place);
    }

    #[test]
    fn birds_in_flight_may_turn_farther() {
        let mut bird = made_up::birds(1).remove(0);
        let place = Place::new(0, Point::default(), 100.0);
        let up = |bird: &Bird| aiming(10.0).aim(bird, place, Look::Toward(-90.0), 0.0);
        let standing = up(&bird);
        bird.about.pose = Some(Pose::Flying);
        let flying = up(&bird);
        assert!((standing.place.turn.abs() - 10.0).abs() < 0.01);
        assert!((flying.place.turn.abs() - 20.0).abs() < 0.01);
        assert!(flying.miss < standing.miss);
    }

    #[test]
    fn mirroring_alone_reaches_the_other_side() {
        let bird = &made_up::birds(1)[0];
        let place = Place::new(0, Point::default(), 100.0);
        let elevations = [0.0, 180.0].map(|direction| {
            let aimed = aiming(0.0).aim(bird, place, Look::Toward(direction), 0.0);
            let looks_right = Point::toward(gaze(bird, &aimed.place)).x > 0.0;
            assert_eq!(looks_right, direction == 0.0);
            assert_eq!(aimed.place.turn, 0.0);
            aimed.miss
        });
        assert!((elevations[0] - elevations[1]).abs() < 0.01);
        let still = Aiming {
            may_mirror: false,
            ..aiming(0.0)
        };
        for direction in [0.0, 180.0] {
            let aimed = still.aim(bird, place, Look::Toward(direction), 0.0);
            assert_eq!(aimed.place, place);
        }
    }

    #[test]
    fn a_loyal_bird_changes_sides_only_for_a_good_reason() {
        let bird = &made_up::birds(1)[0];
        let place = Place::new(0, Point::default(), 100.0);
        let looks = |degrees| Look::Toward(degrees);
        let up = aiming(20.0).aim(bird, place, looks(-89.0), 0.0).place;
        // Slightly to the other side of vertical, both sides are about equally good.
        let still = aiming(20.0).aim(bird, up, looks(-91.0), 12.0).place;
        assert_eq!(still.is_mirrored, up.is_mirrored);
        let over = aiming(20.0).aim(bird, up, looks(-140.0), 12.0).place;
        assert_ne!(over.is_mirrored, up.is_mirrored);
    }
}
