//! Other ways to bend a bird, to compare them with [`Skin::bent`].

use beaker_collage::geometry::Point;

use crate::skin::{Pose, Skin, Weights};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Way {
    /// Parts of the angle.
    Blended,
    /// Every vertex belongs to one part, like a paper puppet.
    Hinged,
    /// The parts are stiff, and what is between them deforms as little as possible (as-rigid-as-possible).
    Rigid,
}

impl Skin {
    pub fn bent_as(&self, way: Way, pose: &Pose) -> Vec<Point> {
        let step = |x: f32| if x > 0.5 { 1.0 } else { 0.0 };
        let hinged = |w: &Weights| Weights {
            head: step(w.head),
            tail: step(w.tail),
            carried: w.carried,
            chest: w.chest,
        };
        match way {
            Way::Blended => self.bent(pose),
            Way::Hinged => {
                let points = self.rest.iter().zip(&self.weights);
                points
                    .map(|(p, w)| self.moved(*p, &hinged(w), pose))
                    .collect()
            }
            Way::Rigid => self.rigid(pose),
        }
    }

    /// Sorkine and Alexa 2007, with the weights of the edges from the cotangents, solved by repeated averaging.
    fn rigid(&self, pose: &Pose) -> Vec<Point> {
        let is_free = |w: &Weights| {
            let is_between = |x: f32| x > 0.02 && x < 0.98;
            is_between(w.head) || is_between(w.tail) || is_between(w.carried)
        };
        let mut edges: Vec<Vec<(usize, f32)>> = vec![Vec::new(); self.rest.len()];
        for triangle in &self.triangles {
            for k in 0..3 {
                let [a, b, c] = [k, (k + 1) % 3, (k + 2) % 3].map(|k| triangle[k] as usize);
                let (u, v) = (self.rest[a] - self.rest[c], self.rest[b] - self.rest[c]);
                let cotangent = (u.dot(v) / (u.x * v.y - u.y * v.x).abs().max(1e-6)).max(0.0) / 2.0;
                edges[a].push((b, cotangent + 1e-3));
                edges[b].push((a, cotangent + 1e-3));
            }
        }
        // Starting from the blended positions, it needs few rounds.
        let mut now = self.bent(pose);
        let free = Vec::from_iter(
            (0..now.len()).filter(|&k| is_free(&self.weights[k]) && !edges[k].is_empty()),
        );
        for _ in 0..60 {
            let turn = |k: usize| {
                let (mut cos, mut sin) = (0.0, 0.0);
                for &(j, weight) in &edges[k] {
                    let (from, to) = (self.rest[j] - self.rest[k], now[j] - now[k]);
                    cos += weight * from.dot(to);
                    sin += weight * (from.x * to.y - from.y * to.x);
                }
                Point::new(cos, sin).unit()
            };
            let turns = Vec::from_iter((0..now.len()).map(turn));
            for _ in 0..4 {
                for &k in &free {
                    let (mut sum, mut total) = (Point::default(), 0.0);
                    for &(j, weight) in &edges[k] {
                        let both = (turns[k] + turns[j]) / 2.0;
                        let from = self.rest[k] - self.rest[j];
                        let turned = Point::new(
                            both.x * from.x - both.y * from.y,
                            both.y * from.x + both.x * from.y,
                        );
                        sum += (now[j] + turned) * weight;
                        total += weight;
                    }
                    now[k] = sum / total;
                }
            }
        }
        now
    }
}
