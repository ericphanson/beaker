//! A flock in flight. All distances are in meters and times in steps unless stated otherwise.
mod neighbors;
mod shape;

use crate::STEPS;
use beaker_collage::geometry::Dice;
use neighbors::Tree;
use serde::{Deserialize, Serialize};
use shape::Shape;

/// Across, toward the viewer, up.
pub type Place = [f32; 3];
const DT: f32 = 1.0 / STEPS as f32;
const UP: Place = [0., 0., 1.];
const MIN_SPEED: f32 = 7.;
const MAX_SPEED: f32 = 11.;
const ACCELERATION: f32 = 28.;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Input {
    Go(Place),
    /// Add a sphere that birds fly around.
    Avoid {
        center: Place,
        radius: f32,
    },
    Dive {
        from: Place,
        to: Place,
        steps: u32,
    },
    /// Follow the closed outline for this many steps, including the approach.
    Shape {
        outline: Vec<Place>,
        steps: u32,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Flock {
    pub step: u32,
    pub birds: Vec<Bird>,
    seed: u32,
    goal: Place,
    obstacles: Vec<(Place, f32)>,
    dive: Option<(Place, Place, u32)>,
    shape: Option<Shape>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Bird {
    pub key: u32,
    pub at: Place,
    /// Meters per second.
    pub velocity: Place,
    /// From the belly toward the back, perpendicular to the direction of flight.
    pub up: Place,
    /// One wingbeat goes from zero to one.
    pub phase: f32,
    dice: u64,
    drift: Place,
    alarm: u32,
    along: Option<f32>,
    delay: f32,
}

fn add(a: Place, b: Place) -> Place {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub(a: Place, b: Place) -> Place {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn mul(a: Place, k: f32) -> Place {
    a.map(|x| x * k)
}
fn dot(a: Place, b: Place) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn length(a: Place) -> f32 {
    dot(a, a).sqrt()
}
fn unit(a: Place) -> Place {
    mul(a, 1. / length(a).max(1e-6))
}
fn across(a: Place, forward: Place) -> Place {
    sub(a, mul(forward, dot(a, forward)))
}

impl Flock {
    pub fn new(seed: u32, goal: Place) -> Self {
        Self {
            step: 0,
            birds: Vec::new(),
            seed,
            goal,
            obstacles: vec![],
            dive: None,
            shape: None,
        }
    }

    /// Give each bird a distinct key and its initial direction.
    pub fn add(&mut self, key: u32, at: Place, direction: Place) {
        let mut dice = Dice::new((u64::from(self.seed) << 32) | u64::from(key));
        let forward = if length(direction) < 0.001 {
            [1., 0., 0.]
        } else {
            unit(direction)
        };
        let vertical = if forward[2].abs() > 0.99 {
            [0., 1., 0.]
        } else {
            UP
        };
        self.birds.push(Bird {
            key,
            at,
            velocity: mul(forward, dice.between(8., 10.)),
            up: unit(across(vertical, forward)),
            phase: dice.roll(),
            dice: dice.seed(),
            drift: [0.; 3],
            alarm: 0,
            along: None,
            delay: dice.roll(),
        });
    }

    /// Advance by 1/30 s. Each input takes effect before the step with its number.
    pub fn step(&mut self, inputs: &[(u32, Input)]) {
        self.birds.sort_unstable_by_key(|b| b.key);
        for (step, input) in inputs {
            if *step != self.step {
                continue;
            }
            match input {
                Input::Go(at) => self.goal = *at,
                Input::Avoid { center, radius } if *radius > 0. => {
                    self.obstacles.push((*center, *radius))
                }
                Input::Dive { from, to, steps } if *steps > 0 => {
                    self.dive = Some((*from, mul(sub(*to, *from), 1. / *steps as f32), *steps));
                }
                Input::Shape { outline, steps } => {
                    if let Some(shape) = Shape::new(outline, *steps) {
                        for bird in &mut self.birds {
                            bird.along = None;
                        }
                        self.shape = Some(shape);
                    }
                }
                _ => {}
            }
        }
        if let Some(shape) = &mut self.shape {
            shape.assign(&mut self.birds);
        }
        let tree = Tree::new(&self.birds);
        self.birds = self
            .birds
            .iter()
            .enumerate()
            .map(|(i, b)| b.fly(self, tree.nearest(b.at, i)))
            .collect();
        if let Some((at, v, left)) = self.dive {
            self.dive = (left > 1).then(|| (add(at, v), v, left - 1));
        }
        if let Some(shape) = &mut self.shape {
            shape.age += 1;
            if shape.age >= shape.steps {
                self.shape = None;
            }
        }
        self.step += 1;
    }

    pub fn falcon(&self) -> Option<Place> {
        self.dive.map(|d| d.0)
    }
}

impl Bird {
    pub fn direction(&self) -> Place {
        unit(self.velocity)
    }

    pub fn near(&self) -> f32 {
        self.at[1]
    }

    fn fly(mut self, flock: &Flock, nearest: [(f32, usize); neighbors::N]) -> Self {
        let mut dice = Dice::new(self.dice);
        let mut toward = [0.; 3];
        let mut apart = [0.; 3];
        let mut align = [0.; 3];
        let mut warning = false;
        let mut count = 0.;
        for (distance, i) in nearest {
            let Some(other) = flock.birds.get(i) else {
                break;
            };
            let d = sub(other.at, self.at);
            let r = distance.sqrt();
            if r < 1.5 {
                apart = sub(apart, mul(d, 1.5 / r.max(0.1) - 1.));
            }
            toward = add(toward, d);
            align = add(align, sub(other.velocity, self.velocity));
            count += 1.;
            warning |= other.alarm == 3 && r < 6.;
        }
        let mut force = mul(apart, 10.);
        if count > 0. {
            force = add(force, mul(add(toward, align), 3. / count));
        }
        // Wind varies slowly over the flock. Nearby birds also share a turn through alignment.
        let [x, y, z] = self.at;
        let t = flock.step as f32 * DT;
        let wind = [
            libm::sinf(0.2 * z + t),
            libm::sinf(0.22 * x - t),
            libm::sinf(0.25 * y + 0.7 * t),
        ];
        self.drift = add(
            mul(self.drift, 0.94),
            [(); 3].map(|_| dice.between(-1., 1.)),
        );
        force = add(force, add(mul(wind, 3.), self.drift));
        let goal = sub(flock.goal, self.at);
        // A small group can keep circling on its own if the goal allows as much
        // room as it does for thousands of birds.
        let wide = 1. + 0.3 * (flock.birds.len() as f32).sqrt();
        let [a, b, c] = goal;
        let outside = length([a, 1.3 * b, 2. * c]) - wide;
        let pull = (outside * 7. / wide).clamp(0., 10. + 12. / wide);
        let mut steer = mul(unit(goal), pull);
        steer[2] += 0.45 * (0.6 * goal[2] - self.velocity[2]);
        if let Some(shape) = &flock.shape {
            steer = shape.steer(&mut self, steer, wind);
        }
        force = add(force, steer);

        force = self.escape(flock.falcon(), warning, force);
        self.advance(force, &flock.obstacles);
        self.dice = dice.seed();
        self
    }

    fn escape(&mut self, falcon: Option<Place>, warning: bool, mut force: Place) -> Place {
        // A bird can pass the warning on once, after two steps. The turn itself is shorter
        // than the time before it will react to another warning.
        let away = falcon.map(|p| sub(self.at, p)).filter(|&d| length(d) < 7.);
        if self.alarm == 0 && (warning || away.is_some()) {
            self.alarm = 1;
        }
        let forward = self.direction();
        if self.alarm > 0 {
            if self.alarm < 24 {
                let side = unit([-forward[1], forward[0], 0.]);
                let angle = self.alarm as f32 * std::f32::consts::TAU / 24.;
                force = add(force, mul(side, 19. * libm::sinf(angle)));
            }
            self.alarm = (self.alarm + 1) % (3 * STEPS);
        }
        if let Some(d) = away {
            force = add(mul(force, 0.2), mul(unit(d), 45.));
        }

        force
    }

    fn advance(&mut self, mut force: Place, obstacles: &[(Place, f32)]) {
        let forward = self.direction();
        let speed = length(self.velocity);
        force = add(force, mul(forward, 2. * (9. - speed)));
        for &(center, radius) in obstacles {
            let offset = sub(self.at, center);
            let ahead = -dot(offset, forward);
            let miss = across(offset, forward);
            if length(offset) < radius {
                // A new obstacle can surround a bird. Keep flying straight until clear.
                force = [0.; 3];
                break;
            }
            if ahead > 0. && ahead < radius + 10. && length(miss) < radius + 2. {
                let side = if length(miss) < 0.01 {
                    self.up
                } else {
                    unit(miss)
                };
                force = mul(side, ACCELERATION);
            }
        }

        let dv = mul(force, DT * ACCELERATION / length(force).max(ACCELERATION));
        // Limit braking before turning. Scaling a short velocity back up to
        // minimum speed could otherwise make the turn exceed the limit.
        let dv = add(
            dv,
            mul(forward, (MIN_SPEED - speed - dot(dv, forward)).max(0.)),
        );
        let v = add(self.velocity, dv);
        self.velocity = mul(unit(v), length(v).clamp(MIN_SPEED, MAX_SPEED));
        self.at = add(self.at, mul(self.velocity, DT));
        let lift = unit(across(add(dv, mul(UP, 9.81 * DT)), self.direction()));
        self.up = unit(across(add(self.up, mul(lift, 0.3)), self.direction()));
        self.phase = (self.phase + DT * (5. + 0.1 * speed + 0.1 * v[2])).fract();
    }
}

#[cfg(test)]
mod tests;
