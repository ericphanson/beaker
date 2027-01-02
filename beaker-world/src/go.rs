//! How birds get somewhere, one step of the world after the other.
//!
//! Feet don't slide: a bird stands on both feet after a whole number of its steps, and its place only moves with them. So it can't
//! stop anywhere else, and if it is stopped on its way, it ends the step that it has begun. Where its steps lead only changes
//! while one leg is below its body or while it is in the air, as [`Travel::Walks`] describes. It turns around in a small hop.

use beaker_collage::geometry::{Point, Rect};
use serde::{Deserialize, Serialize};

use crate::{side, Actor, Bird, Doing, Goes, State, Travel, World, STEPS, USUAL};

/// So many steps it takes to turn around.
pub const TURNS: u32 = STEPS / 2;
/// How high a bird hops while it turns around, in units, and how much higher if it is also turned by one degree or comes down one
/// unit farther away.
const HOP: [f32; 3] = [0.06, 0.003, 0.08];
/// How long it takes until a bird walks with its usual speed, in seconds, and its speed in the end.
const RAMP: f32 = 0.35;
const SLOWEST: f32 = 0.1;
/// Limit how far a step leads up or down in the picture, in steps and in units of the bird.
/// Otherwise a long-legged bird grows too much while one foot is on the ground.
const STEEP: f32 = 0.5;
/// A step can be longer than usual by this much if the bird gets there with one step less.
const LONGER: f32 = 0.05;
/// A bird that eats doesn't go to a place that is nearer than this part of a step.
const CLOSE: f32 = 0.5;
/// How much a bird that passes another one goes up or down in the picture with each step, and how much a swimmer goes aside while it
/// goes forward by 1. Both are less than 1, so they get nearer to their goal in any case.
const ASIDE: [f32; 2] = [0.3, 0.6];
/// How fast a swimmer turns, for which half a turn is 2, and how long it takes until it is fast and until it is slow again, in seconds.
const AROUND: f32 = 0.08;
const GLIDES: f32 = 0.8;

/// What a bird on its feet has to end before it can do something else.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Motion {
    /// Nothing. Birds that don't walk are always free.
    Free,
    /// It stands after `count` of its steps, and is there then. `None` if it only has to stop.
    Walks { to: Option<Point>, count: f32 },
    /// It hops from one place to another one, or comes down where it was. Meanwhile, it turns around or isn't turned any more.
    Turns { since: u32, places: [Goal; 2] },
}

/// Where a bird wants to be, and how.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Goal {
    pub at: Point,
    pub facing: f32,
    pub turn: f32,
}

/// The direction of a bird after so many steps of a turn, and how high it is then.
pub(crate) fn turning(since: f32, [from, to]: [f32; 2]) -> (f32, f32) {
    let turns = TURNS as f32;
    let part = since.min(turns) / turns;
    let share = match since >= turns {
        true => 1.0,
        false => 0.5 - 0.5 * Point::toward(180.0 * part * part * (3.0 - 2.0 * part)).x,
    };
    (
        from + (to - from) * share,
        HOP[0] * 4.0 * part * (1.0 - part),
    )
}

/// How far a bird has to walk. Going up or down in the picture takes longer.
pub(crate) fn steep(way: Point, step: f32) -> f32 {
    way.x.abs().max(way.y.abs() * step.max(1.0) / STEEP)
}

/// The next time at which a bird that walks stands on both feet, if it stops now.
fn soonest(steps: f32, pace: f32, rate: f32, phase: f32) -> f32 {
    (steps + ends(phase).max(pace * pace * rate * RAMP / 2.0)).ceil()
}

/// The last part of the last step leads to where the bird looks. It begins with one leg below the body, so that the other parts can
/// lead elsewhere.
fn ends(phase: f32) -> f32 {
    if phase > 0.0 {
        0.5 - phase
    } else {
        0.0
    }
}

impl Motion {
    /// What a bird is doing in a state that its script has made.
    pub(crate) fn of(bird: &Bird, state: &State) -> Self {
        match (bird.travel, state.goes) {
            (Travel::Walks { rate, phase, .. }, Goes::Walks { steps, pace, .. }) if pace > 0.0 => {
                Self::Walks {
                    to: None,
                    count: soonest(steps, pace, rate, phase),
                }
            }
            _ => Self::Free,
        }
    }
}

impl World {
    /// About how many seconds a bird needs to go there and to turn around.
    pub(crate) fn time(&self, bird: &Bird, from: Point, to: Point) -> f32 {
        let unit = (bird.unit(&self.floor, from) + bird.unit(&self.floor, to)) / 2.0;
        let way = to - from;
        match bird.travel {
            Travel::Walks { step, rate, .. } => {
                let count = (steep(way, step) / (step * unit)).ceil();
                count / rate + RAMP + 2.0 * TURNS as f32 / STEPS as f32
            }
            Travel::Swims { speed } => {
                let turns = 2.0 * 2.0 / (AROUND * STEPS as f32);
                way.length() / (speed * unit) + GLIDES + turns
            }
            Travel::Flies | Travel::Stays => 0.0,
        }
    }

    /// Moves a bird by one step toward its goal, or lets it stop if it has none. Returns whether it is there, or stands.
    pub(crate) fn go(
        &self,
        actor: &Actor,
        goal: Option<Goal>,
        state: &mut State,
        motion: &mut Motion,
    ) -> bool {
        match actor.bird.travel {
            Travel::Walks { step, .. } => {
                // It doesn't have to be exactly in front of its food.
                let near = match actor.doing {
                    Doing::Eat { .. } | Doing::Goes(_) => {
                        CLOSE * step * actor.bird.unit(&self.floor, state.at)
                    }
                    _ => 0.0,
                };
                self.walk(&actor.bird, goal, near, state, motion)
            }
            Travel::Swims { speed } => self.swim(actor, speed, goal, state),
            Travel::Flies | Travel::Stays => true,
        }
    }

    fn walk(
        &self,
        bird: &Bird,
        goal: Option<Goal>,
        near: f32,
        state: &mut State,
        motion: &mut Motion,
    ) -> bool {
        match *motion {
            Motion::Free => {
                state.goes = Goes::STANDS;
                let Some(goal) = goal else { return true };
                let now = Goal::of(state);
                let [stands, last] = [now, goal].map(|place| self.upright(bird, &place));
                let Travel::Walks { step, phase, .. } = bird.travel else {
                    unreachable!()
                };
                let way = last - stands;
                let long = step * bird.unit(&self.floor, stands);
                let finish = ends(phase) * step * bird.unit(&self.floor, last);
                let is_near = |at: Point| (at - now.at).length() <= near;
                let is_there = is_near(goal.at) && now.turn == goal.turn;
                // Hop if the straight parts at the beginning and end of a step wouldn't fit,
                // or if the bird would have to turn twice to walk less than a step.
                let turns = way.x * now.facing < 0.0 && now.facing == goal.facing;
                let short = way.x.abs() < phase * long + finish || (turns && way.length() <= long);
                let hop = if is_there {
                    Goal { at: now.at, ..goal }
                } else if now.turn == 0.0 && is_near(last) {
                    goal
                } else if stands == now.at && now.turn == 0.0 && short {
                    if way.length() <= long {
                        Goal {
                            at: last,
                            facing: goal.facing,
                            turn: 0.0,
                        }
                    } else {
                        Goal {
                            at: stands + way.unit() * long,
                            ..now
                        }
                    }
                } else {
                    Goal {
                        at: stands,
                        facing: if way.x == 0.0 {
                            now.facing
                        } else {
                            way.x.signum()
                        },
                        turn: 0.0,
                    }
                };
                if hop != now {
                    *motion = Motion::Turns {
                        since: 0,
                        places: [now, hop],
                    };
                    return false;
                }
                if !is_there {
                    *motion = Motion::Walks {
                        to: Some(last),
                        count: 1.0,
                    };
                }
                is_there
            }
            Motion::Turns { since, places } => {
                let since = since + 1;
                let [from, to] = places;
                let (share, up) = turning(since as f32, [0.0, 1.0]);
                let way = to.at - from.at;
                let far = way.length() / bird.unit(&self.floor, to.at);
                let higher = HOP[1] * (to.turn - from.turn).abs() + HOP[2] * far;
                state.up = up * (1.0 + higher / HOP[0]);
                if since < TURNS {
                    state.at = from.at + way * share;
                    state.facing = from.facing + (to.facing - from.facing) * share;
                    state.turn = from.turn + (to.turn - from.turn) * share;
                    *motion = Motion::Turns { since, places };
                } else {
                    (state.at, state.facing, state.turn) = (to.at, to.facing, to.turn);
                    *motion = Motion::Free;
                }
                state.near = bird.near(&self.floor, state.at);
                false
            }
            Motion::Walks { to, count } => {
                self.make_steps(bird, goal, to, count, state, motion);
                false
            }
        }
    }

    /// Where the feet of a bird are if it isn't turned any more in this place. Somebody may have turned a bird on paper, or put it
    /// at the edge. It turns around its middle, and goes as far into the picture as it has to.
    fn upright(&self, bird: &Bird, place: &Goal) -> Point {
        let at = place.at;
        if !self.floor.is_paper() {
            return at;
        }
        let half = bird.high / 2.0 * bird.unit(&self.floor, at);
        let up = Point::toward(place.turn - 90.0) * half;
        let middle = at + up + Point::new(0.0, half);
        let inside = |at: Point, rect: Rect| {
            Point::new(
                at.x.clamp(rect.left, rect.right),
                at.y.clamp(rect.top, rect.bottom),
            )
        };
        let middle = match place.turn == 0.0 {
            true => at,
            false => middle,
        };
        let area = self.floor.between(&bird.travel, at, at);
        let stands = inside(middle, bird.room(&self.floor, at));
        area.map_or(stands, |area| inside(stands, area))
    }

    fn make_steps(
        &self,
        bird: &Bird,
        goal: Option<Goal>,
        mut to: Option<Point>,
        mut count: f32,
        state: &mut State,
        motion: &mut Motion,
    ) {
        let (
            Travel::Walks { step, rate, phase },
            Goes::Walks {
                mut steps,
                pace,
                mut stride,
            },
        ) = (bird.travel, state.goes)
        else {
            return;
        };
        if to.is_some() && to != goal.map(|goal| self.upright(bird, &goal)) {
            (to, count) = (None, soonest(steps, pace, rate, phase));
        }
        // It gets faster, unless it would be too fast to stop then.
        let most = rate * RAMP / 2.0;
        let faster = (pace + 1.0 / (RAMP * STEPS as f32)).min(1.0);
        let begins = to.is_some() && steps == 0.0;
        let pace = match faster * faster * most > count - steps && !begins {
            true => faster.min(((count - steps) / most).sqrt()),
            false => faster,
        };
        let pace = pace.max(SLOWEST);
        let ends = ends(phase);
        let left = rate * pace / STEPS as f32;
        if steps < count {
            if let Some(to) = to.filter(|_| phase == 0.0 && steps == 0.0) {
                (stride, count) = self.lead(bird, step, phase, steps, to, state);
            } else if steps == 0.0 {
                stride = USUAL;
                // Enough for the first change, which decides how many there are.
                count = count.max(1.0);
            }
            // End a simulation step exactly where the stride changes. Otherwise the film
            // interpolates the old stride while the bird already moves with the new one.
            let change = (steps - phase).round() + phase;
            let mut next = if steps < change { change } else { change + 1.0 };
            if ends > 0.0 && steps < count - ends {
                next = next.min(count - ends);
            }
            let until = next.min(count).min(steps + left);
            // On the last stride, cover the remaining distance evenly. The length of a step
            // changes with depth, so summing small steps would miss the goal.
            if let Some(to) = to.filter(|_| steps >= phase && count - ends - steps <= 1.0) {
                let (target, end) = if steps < count - ends {
                    (
                        to - USUAL * (state.facing * ends * step * bird.unit(&self.floor, to)),
                        count - ends,
                    )
                } else {
                    (to, count)
                };
                state.at += (target - state.at) * ((until - steps) / (end - steps));
            } else {
                let far = (until - steps) * step * bird.unit(&self.floor, state.at);
                state.at += Point::new(state.facing * stride.x, stride.y) * far;
            }
            state.near = bird.near(&self.floor, state.at);

            // So that rounding never leaves a tiny rest
            steps = match count - until < 1e-4 {
                true => count,
                false => until,
            };
            if steps == count - ends && ends > 0.0 {
                stride = USUAL;
            } else if let Some(to) = to.filter(|_| steps == next && steps < count) {
                (stride, count) = self.lead(bird, step, phase, steps, to, state);
            }
        }
        let stands = steps >= count;
        // It puts down its feet as it gets slower.
        let pace = pace.min(((count - steps) / most).sqrt());
        state.goes = Goes::Walks {
            steps,
            pace,
            stride,
        };
        *motion = Motion::Walks { to, count };
        if stands {
            *motion = Motion::Free;
            state.at = to.unwrap_or(state.at);
            state.near = bird.near(&self.floor, state.at);
        }
    }

    /// Where the steps of a bird have to lead from here on, so that it is there after a whole number of them, and this number.
    fn lead(
        &self,
        bird: &Bird,
        step: f32,
        phase: f32,
        steps: f32,
        to: Point,
        state: &State,
    ) -> (Point, f32) {
        let middle = (state.at + to) / 2.0;
        let long = step * bird.unit(&self.floor, middle);
        let ends = ends(phase);
        let way = Point::new(state.facing * (to.x - state.at.x), to.y - state.at.y) / long;
        let way = way - USUAL * (ends * step * bird.unit(&self.floor, to) / long);
        let needs = steep(way, step) - LONGER;
        let count = (steps + ends + needs.max(0.25)).ceil();
        if way.x > 2.0 {
            let aside = self.aside(bird, state.at, USUAL * state.facing, 2.0 * long);
            let down = aside * state.facing * ASIDE[0];
            let y = state.at.y + down * long;
            let area = self.floor.between(&bird.travel, state.at, to);
            let has_room = |area: Rect| area.contains(Point::new(to.x, y));
            let room = bird.room(&self.floor, to);
            if aside != 0.0 && area.is_some_and(has_room) && (room.top..).contains(&y) {
                return (Point::new(1.0, down), count);
            }
        }
        (way / (count - ends - steps), count)
    }

    fn swim(&self, actor: &Actor, speed: f32, goal: Option<Goal>, state: &mut State) -> bool {
        let bird = &actor.bird;
        let from = actor.state.as_ref().map_or(state.at, |state| state.at);
        let pace = match state.goes {
            Goes::Swims { pace, .. } => pace,
            _ => 0.0,
        };
        let unit = bird.unit(&self.floor, state.at);
        let stops = goal.is_none();
        // It glides on until it is slow.
        let ahead = USUAL * state.facing.signum();
        let goal = goal.unwrap_or(Goal {
            at: state.at + ahead * unit,
            facing: ahead.x,
            turn: state.turn,
        });
        let way = goal.at - state.at;
        let far = way.length();
        let facing = match far > 0.5 * unit {
            true => side(way, state.facing),
            false => goal.facing,
        };
        let turns = facing != state.facing && far > 0.5 * unit;
        state.facing += (facing - state.facing).clamp(-AROUND, AROUND);
        let most = match turns || stops {
            true => 0.0,
            false => (far / (speed * unit * GLIDES / 2.0))
                .sqrt()
                .clamp(0.15, 1.0),
        };
        let change = 1.0 / (GLIDES * STEPS as f32);
        let pace = (pace + (most - pace).clamp(-2.0 * change, change)).max(0.0);
        let moves = pace * speed * unit / STEPS as f32;
        let is_there = far <= moves.max(1e-6) && !turns;
        if stops && pace == 0.0 {
            // It stays where it is.
        } else if is_there {
            state.at = goal.at;
        } else if moves > 0.0 && far > 0.0 {
            let ahead = way / far;
            let aside = self.aside(bird, state.at, ahead, 2.0 * bird.half * unit) * ASIDE[1];
            let ahead = (ahead + Point::new(-ahead.y, ahead.x) * aside).unit();
            state.at += ahead * moves;
        }
        let area = |to: Point| self.floor.between(&bird.travel, from, to);
        if let Some(area) = area(goal.at).or_else(|| area(from)) {
            // Both ends of the way are in the area, so the nearest point in it is not farther from the goal
            state.at.x = state.at.x.clamp(area.left, area.right);
            state.at.y = state.at.y.clamp(area.top, area.bottom);
        }
        state.near = bird.near(&self.floor, state.at);
        state.goes = Goes::Swims {
            strokes: (0.9 * self.step as f32 / STEPS as f32).fract(),
            pace: if is_there { 0.0 } else { pace },
            speed: (state.at.x - from.x) * STEPS as f32,
        };
        (is_there || stops && pace == 0.0) && state.facing == goal.facing
    }

    /// To which side a bird goes to pass the nearest other one that is in its way, at most so `far` in front of it: -1 or 1, where
    /// 1 is to the right as somebody sees it who looks ahead. 0 if nobody is there.
    fn aside(&self, bird: &Bird, at: Point, ahead: Point, far: f32) -> f32 {
        let right = Point::new(-ahead.y, ahead.x);
        let others = self.birds.iter().filter(|other| other.bird.key != bird.key);
        let in_way = others.filter_map(|other| {
            let there = other.state.as_ref()?;
            if !matches!(
                other.bird.travel,
                Travel::Walks { .. } | Travel::Swims { .. }
            ) {
                return None;
            }
            let to = there.at - at;
            let to = Point::new(to.x, to.y / self.floor.flat);
            let room = bird.radius(&self.floor, at) + other.bird.radius(&self.floor, there.at);
            let (front, beside) = (to.dot(ahead), to.dot(right));
            let close = (0.0..far + room).contains(&front) && beside.abs() < 0.8 * room;
            close.then_some((front, other.bird.key, beside))
        });
        let nearest = in_way.min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        nearest.map_or(0.0, |(_, _, beside)| if beside < 0.0 { 1.0 } else { -1.0 })
    }
}
