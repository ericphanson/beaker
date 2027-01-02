//! Birds in motion, for a window: they turn smoothly toward the pointer, turn over like cards when they
//! have to look to the other side, and glide to a new arrangement.
//!
//! This only computes where the birds are. Call [`Motion::step`] once for each frame and draw what it
//! returns, for example [`Sticker`](crate::draw::Sticker)s as textures.

use std::collections::BTreeMap;

use crate::aim::{Aiming, Look};
use crate::bird::Bird;
use crate::faces::order;
use crate::geometry::{wrap, Dice, Point};
use crate::place::{Place, Stance};

/// How long a bird takes for most of a turn, in seconds, and how much this differs from bird to bird.
const TURN: f32 = 0.12;
const PACE: [f32; 2] = [0.75, 1.25];
/// The same for gliding to another place, usually and [slowly](Motion::is_slow).
const GLIDE: [f32; 2] = [0.18, 0.7];
/// No bird turns faster, in degrees per second.
const FASTEST: f32 = 720.0;
/// Birds that jerk their heads turn in this time, and only if the target has moved by so many degrees or
/// they have not turned for so many seconds.
const JERK: f32 = 0.03;
const JERK_AT: f32 = 7.0;
const JERK_AFTER: f32 = 1.4;

/// The other side must be better by this many degrees for some time before a bird turns over. After
/// that, the side that it left is worse by as much, so that a pointer at rest never makes it turn
/// back.
const LOYALTY: f32 = 12.0;
/// That time in seconds. It differs between birds, because the picture would be empty for a moment if
/// all turned over at once.
const HESITATION: [f32; 2] = [0.04, 0.30];
/// How long a bird takes to turn over, in seconds.
const OVER: f32 = 0.34;
/// The least width of a bird that turns over. It never vanishes.
const THINNEST: f32 = 0.025;
/// Halfway, it is larger by this fraction and higher by this many sizes.
const LARGER: f32 = 0.07;
const HIGHER: f32 = 0.05;

/// How to draw a bird in one frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pose {
    pub place: Place,
    /// The width of the bird, in its own frame, compared with the usual. Less than 1 while it turns
    /// over.
    pub width: f32,
    /// How far it is lifted off the canvas while it turns over, from 0 to 1. The shadow of a lifted bird is
    /// farther away and fainter.
    pub lift: f32,
}

/// The positions and speeds of all birds. [`Place::bird`] tells it which bird is which, so a bird has to keep its
/// position in the list as long as it is shown.
#[derive(Debug, Clone, Default)]
pub struct Motion {
    /// From back to front.
    birds: Vec<Moving>,
    /// Whether birds move their heads in jerks, as real ones do.
    pub is_jerky: bool,
    /// Birds that a person has turned. They stay so, wherever the others look.
    pub turned: BTreeMap<usize, Stance>,
    /// Whether birds take their time on the way to another place, for a change that nobody has asked for.
    pub is_slow: bool,
}

#[derive(Debug, Clone)]
struct Moving {
    /// Its place in the arrangement.
    home: Place,
    is_leaving: bool,
    now: Place,
    speed: Point,
    growth: f32,
    spin: f32,
    /// The turn that it wants, and for how long it has.
    goal: f32,
    waited: f32,
    /// How long it has wanted to be on the other side, in seconds.
    hesitated: f32,
    /// How long it has been turning over.
    over: Option<f32>,
    pace: f32,
    hesitation: f32,
}

impl Motion {
    /// Birds at rest at these places, from back to front.
    pub fn new(places: &[Place]) -> Self {
        Self {
            birds: places.iter().map(|place| Moving::new(*place)).collect(),
            ..Self::default()
        }
    }

    /// Sends the birds to other places. Birds without a place shrink away, and new ones grow.
    pub fn go(&mut self, places: &[Place]) {
        let mut old = std::mem::take(&mut self.birds);
        for bird in &mut old {
            bird.is_leaving = true;
        }
        for place in places {
            let known = old.iter().position(|bird| bird.home.bird == place.bird);
            self.birds.push(match known {
                Some(k) => Moving {
                    home: *place,
                    is_leaving: false,
                    ..old.remove(k)
                },
                None => {
                    let mut new = Moving::new(*place);
                    new.now.size = 0.0;
                    new
                }
            });
        }
        old.append(&mut self.birds);
        self.birds = old;
    }

    /// Shows a bird at once as it is under a finger that turns and enlarges it.
    pub fn follow(&mut self, bird: usize, stance: Stance, size: f32) {
        for moving in self.birds.iter_mut().filter(|one| one.home.bird == bird) {
            let sized = |place: Place| Place { size, ..place };
            moving.home = sized(moving.home.with(stance));
            moving.now = sized(moving.now.with(stance));
            (moving.goal, moving.spin, moving.growth) = (stance.turn, 0.0, 0.0);
            (moving.hesitated, moving.over) = (0.0, None);
        }
    }

    /// Moves everything on by some time, and returns the birds from back to front. With a target, birds
    /// look there. Without one, they return to how they were arranged.
    pub fn step(
        &mut self,
        birds: &[Bird],
        target: Option<(Look, Aiming)>,
        seconds: f32,
    ) -> Vec<Pose> {
        // After a pause, for example of a hidden window, all is where it should be.
        let seconds = seconds.clamp(0.0, 1.0);
        let glide = GLIDE[usize::from(self.is_slow)];
        for moving in &mut self.birds {
            let own = self.turned.get(&moving.home.bird);
            if let Some(own) = own {
                moving.home = moving.home.with(*own);
            }
            let target = target.filter(|_| own.is_none());
            moving.glide(glide, seconds);
            moving.step(&birds[moving.home.bird], target, self.is_jerky, seconds);
        }
        self.birds
            .retain(|bird| !bird.is_leaving || bird.now.size > 0.02 * bird.home.size);
        if target.is_some() {
            // Birds that have turned can cover other faces than before.
            let places = Vec::from_iter(self.birds.iter().map(|bird| bird.now));
            let order = order(birds, &places).into_iter();
            self.birds = order.map(|k| self.birds[k].clone()).collect();
        }
        if self.is_still() {
            self.birds.iter_mut().for_each(Moving::arrive);
        }
        let (over, still): (Vec<_>, Vec<_>) = self.birds.iter().partition(|b| b.over.is_some());
        still.into_iter().chain(over).map(Moving::pose).collect()
    }

    /// Whether another step without a new target would change nothing, so that a window can stop drawing. What is left of a way is too
    /// short to be seen, and the next step ends it.
    pub fn is_still(&self) -> bool {
        self.birds.iter().all(|bird| {
            let away =
                (bird.home.at - bird.now.at).length() + (bird.home.size - bird.now.size).abs();
            let speed = bird.speed.length() + bird.growth.abs();
            let turning = (bird.goal - bird.now.turn).abs() + bird.spin.abs() * TURN;
            let is_turning_over = bird.over.is_some() || bird.hesitated > 0.0;
            away < 0.2 && speed < 2.0 && turning < 0.05 && !is_turning_over && !bird.is_leaving
        })
    }
}

impl Moving {
    fn new(place: Place) -> Self {
        let mut dice = Dice::new(place.bird as u64);
        Self {
            home: place,
            is_leaving: false,
            now: place,
            speed: Point::default(),
            growth: 0.0,
            spin: 0.0,
            goal: place.turn,
            waited: 0.0,
            hesitated: 0.0,
            over: None,
            pace: dice.between(PACE[0], PACE[1]),
            hesitation: dice.between(HESITATION[0], HESITATION[1]),
        }
    }

    /// Ends the way. Otherwise the bird would move on a little whenever something else has the page drawn.
    fn arrive(&mut self) {
        self.now = Place {
            turn: self.goal,
            is_mirrored: self.now.is_mirrored,
            ..self.home
        };
        (self.speed, self.growth, self.spin) = (Point::default(), 0.0, 0.0);
    }

    /// Moves it toward its place. It takes `glide` seconds for most of the way.
    fn glide(&mut self, glide: f32, seconds: f32) {
        let glide = glide * self.pace;
        spring(
            &mut self.now.at.x,
            &mut self.speed.x,
            self.home.at.x,
            glide,
            seconds,
        );
        spring(
            &mut self.now.at.y,
            &mut self.speed.y,
            self.home.at.y,
            glide,
            seconds,
        );
        let size = if self.is_leaving { 0.0 } else { self.home.size };
        spring(&mut self.now.size, &mut self.growth, size, glide, seconds);
    }

    /// Turns it, and mirrors it if it has to.
    fn step(&mut self, bird: &Bird, target: Option<(Look, Aiming)>, is_jerky: bool, seconds: f32) {
        self.waited += seconds;
        let wanted = match target {
            Some((look, aiming)) if bird.gaze.is_some() => {
                aiming.aim(bird, self.now, look, LOYALTY).place
            }
            _ => self.home,
        };
        let wants_over = wanted.is_mirrored != self.now.is_mirrored && self.over.is_none();
        self.hesitated = if wants_over {
            self.hesitated + seconds
        } else {
            0.0
        };
        if self.hesitated > self.hesitation {
            self.hesitated = 0.0;
            self.over = Some(0.0);
        }
        if !wants_over {
            let is_new = wrap(wanted.turn - self.goal).abs() > JERK_AT;
            if !is_jerky || target.is_none() || is_new || self.waited > JERK_AFTER {
                self.goal = wanted.turn;
                self.waited = 0.0;
            }
        }
        if let Some(over) = self.over {
            let after = over + seconds;
            if over < OVER / 2.0 && after >= OVER / 2.0 {
                self.now.is_mirrored = !self.now.is_mirrored;
            }
            self.over = (after < OVER).then_some(after);
        }

        // The short way round.
        let goal = self.now.turn + wrap(self.goal - self.now.turn);
        let before = self.now.turn;
        let time = if is_jerky { JERK } else { TURN * self.pace };
        spring(&mut self.now.turn, &mut self.spin, goal, time, seconds);
        let most = FASTEST * seconds;
        self.now.turn = wrap(self.now.turn.clamp(before - most, before + most));
        self.spin = self.spin.clamp(-FASTEST, FASTEST);
    }

    fn pose(&self) -> Pose {
        let Some(over) = self.over else {
            return Pose {
                place: self.now,
                width: 1.0,
                lift: 0.0,
            };
        };
        let part = over / OVER;
        // Slow at both ends.
        let eased = if part < 0.5 {
            2.0 * part * part
        } else {
            1.0 - 2.0 * (1.0 - part) * (1.0 - part)
        };
        let Point { x: cos, y: lift } = Point::toward(180.0 * eased);
        let mut place = self.now;
        place.at.y -= HIGHER * lift * place.size;
        place.size *= 1.0 + LARGER * lift;
        Pose {
            place,
            width: cos.abs().max(THINNEST),
            lift,
        }
    }
}

/// Moves a value toward its goal like a spring that never swings past it. The result does not depend on
/// how the time is divided into frames.
fn spring(value: &mut f32, speed: &mut f32, goal: f32, time: f32, seconds: f32) {
    let rate = 2.0 / time;
    let away = *value - goal;
    let push = (*speed + rate * away) * seconds;
    let left = libm::expf(-rate * seconds);
    *value = goal + (away + push) * left;
    *speed = (*speed - rate * push) * left;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{arrange, made_up, Layout, Style};

    const FRAME: f32 = 1.0 / 60.0;
    const AIMING: Aiming = Aiming {
        max_turn: 20.0,
        may_mirror: true,
        slack: 0.0,
    };

    fn row(count: usize) -> Vec<Place> {
        let at = |k: usize| Point::new(100.0 + 150.0 * k as f32, 300.0);
        (0..count).map(|k| Place::new(k, at(k), 60.0)).collect()
    }

    #[test]
    fn a_bird_that_a_person_has_turned_does_not_follow() {
        let birds = made_up::birds(6);
        let mut motion = Motion::new(&row(6));
        let stance = Stance {
            turn: 33.0,
            is_mirrored: true,
        };
        motion.turned.insert(2, stance);
        let look = Look::At(Point::new(300.0, -500.0));
        for _ in 0..180 {
            motion.step(&birds, Some((look, AIMING)), 1.0 / 60.0);
        }
        let poses = motion.step(&birds, Some((look, AIMING)), 0.0);
        let of = |bird: usize| poses.iter().find(|pose| pose.place.bird == bird).unwrap();
        assert!((of(2).place.turn - 33.0).abs() < 0.1 && of(2).place.is_mirrored);
        assert!([0, 1, 3, 4, 5]
            .iter()
            .any(|bird| of(*bird).place.turn != 0.0));
        // Under a finger, it does not lag behind.
        let stance = Stance {
            turn: -80.0,
            ..stance
        };
        motion.turned.insert(2, stance);
        motion.follow(2, stance, 90.0);
        let poses = motion.step(&birds, None, 1.0 / 60.0);
        let its = poses.iter().find(|pose| pose.place.bird == 2).unwrap();
        assert_eq!((its.place.stance(), its.place.size), (stance, 90.0));
    }

    #[test]
    fn birds_end_up_as_if_they_had_been_aimed_at_once() {
        let birds = made_up::birds(6);
        let mut motion = Motion::new(&row(6));
        let look = Look::At(Point::new(420.0, 40.0));
        let mut poses = Vec::new();
        for _ in 0..180 {
            poses = motion.step(&birds, Some((look, AIMING)), FRAME);
        }
        assert!(motion.is_still());
        for pose in poses {
            let home = row(6)[pose.place.bird];
            let aimed = AIMING.aim(&birds[home.bird], home, look, LOYALTY).place;
            assert_eq!(pose.place.is_mirrored, aimed.is_mirrored);
            assert!((pose.place.turn - aimed.turn).abs() < 0.5);
            assert_eq!((pose.width, pose.lift), (1.0, 0.0));
        }
        // Without a target, they go back.
        for _ in 0..180 {
            motion.step(&birds, None, FRAME);
        }
        assert!(motion.is_still());
        for pose in motion.step(&birds, None, FRAME) {
            let home = row(6)[pose.place.bird];
            assert_eq!(pose.place.is_mirrored, home.is_mirrored);
            assert!((pose.place.turn - home.turn).abs() < 0.1);
        }
    }

    #[test]
    fn a_pointer_that_trembles_makes_no_bird_flicker() {
        let birds = made_up::birds(6);
        let mut dice = Dice::new(2);
        // On the bodies, on the heads and right above them.
        for (dx, dy) in [(0.0, 0.0), (10.0, -40.0), (0.0, -250.0), (-30.0, 90.0)] {
            let mut motion = Motion::new(&row(6));
            let mut changes = 0;
            let mut sides = [false; 6];
            for _ in 0..600 {
                let mut tremble = || dice.between(-2.0, 2.0);
                let pointer = Point::new(400.0 + dx + tremble(), 300.0 + dy + tremble());
                for pose in motion.step(&birds, Some((Look::At(pointer), AIMING)), FRAME) {
                    let side = &mut sides[pose.place.bird];
                    changes += usize::from(*side != pose.place.is_mirrored);
                    *side = pose.place.is_mirrored;
                }
            }
            assert!(
                changes <= 6,
                "{changes} changes with the pointer at {dx}, {dy}"
            );
        }
    }

    /// Where the pointer rests, all birds come to rest, too, in every layout.
    #[test]
    fn nobody_flickers_in_any_layout() {
        let birds = made_up::birds(12);
        for layout in Layout::ALL {
            let style = Style::of(layout);
            let found = arrange(&birds, [900, 600], &style, &|_| true).unwrap();
            let count = found.places.len();
            let size = found.places[0].size;
            let mut motion = Motion::new(&found.places);
            let mut dice = Dice::new(5);
            // On the heads and bodies of several birds, and between them.
            for k in [0, count / 3, count / 2, count - 1] {
                let place = found.places[k];
                let head = birds[place.bird]
                    .head
                    .map_or(place.at, |(head, _)| place.frame().to_canvas(head));
                let near = head + Point::toward(dice.between(0.0, 360.0)) * (0.6 * size);
                for pointer in [head, place.at, near] {
                    let look = Some((Look::At(pointer), style.aiming()));
                    let mut before = motion.step(&birds, look, FRAME);
                    let mut turned_over = 0;
                    for frame in 0..180 {
                        let poses = motion.step(&birds, look, FRAME);
                        assert_eq!(poses.len(), count);
                        let was = |place: &Place| {
                            let same = |old: &&Pose| {
                                old.place.bird == place.bird
                                    && (old.place.at - place.at).length() < 0.2 * size
                            };
                            before.iter().find(same).unwrap().place
                        };
                        for pose in &poses {
                            let old = was(&pose.place);
                            let turned = wrap(pose.place.turn - old.turn).abs();
                            assert!(
                                turned <= 1.01 * FASTEST * FRAME,
                                "{}: {turned}",
                                style.layout.name()
                            );
                            turned_over += usize::from(old.is_mirrored != pose.place.is_mirrored);
                        }
                        if frame > 120 {
                            // Nobody moves or changes from front to back.
                            for (pose, old) in poses.iter().zip(&before) {
                                assert_eq!(pose.place.at, old.place.at, "{}", style.layout.name());
                                assert!(
                                    (pose.place.turn - old.place.turn).abs() < 0.05,
                                    "{} frame {frame} {pointer:?} {pose:?} {old:?}",
                                    style.layout.name()
                                );
                            }
                        }
                        before = poses;
                    }
                    assert!(
                        turned_over <= count,
                        "{}: {turned_over}",
                        style.layout.name()
                    );
                    assert!(motion.is_still());
                }
            }
        }
    }

    #[test]
    fn birds_come_and_go() {
        let birds = made_up::birds(3);
        let places = row(3);
        let mut motion = Motion::new(&places[..2]);
        motion.go(&places[1..]);
        let first = motion.step(&birds, None, FRAME);
        assert_eq!(first.len(), 3);
        for _ in 0..240 {
            motion.step(&birds, None, FRAME);
        }
        let last = motion.step(&birds, None, FRAME);
        let shown = Vec::from_iter(last.iter().map(|pose| pose.place.bird));
        assert_eq!(shown, [1, 2]);
        assert!((last[1].place.size - 60.0).abs() < 0.1);
        assert!(motion.is_still());
    }
}
