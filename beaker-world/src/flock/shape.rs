use super::*;

const TRAVEL: f32 = 8.5 * DT;

/// Each bird follows a point moving along the outline. Measure distance along it in
/// meters so the spacing of the vertices doesn't affect the speed of the birds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Shape {
    path: Vec<(f32, Place)>,
    perimeter: f32,
    pub age: u32,
    pub steps: u32,
}

impl Shape {
    pub fn new(outline: &[Place], steps: u32) -> Option<Self> {
        if outline.len() < 3 || steps == 0 {
            return None;
        }
        let mut path = vec![(0., outline[0])];
        let mut perimeter = 0.;
        for (&a, &b) in outline.iter().zip(outline.iter().cycle().skip(1)) {
            perimeter += length(sub(b, a));
            path.push((perimeter, b));
        }
        (perimeter > 0.).then_some(Self {
            path,
            perimeter,
            age: 0,
            steps,
        })
    }

    fn point(&self, d: f32) -> Place {
        let i = self.path.partition_point(|p| p.0 <= d);
        let (start, a) = self.path[i - 1];
        let (end, b) = self.path[i];
        add(a, mul(sub(b, a), (d - start) / (end - start)))
    }

    // Give each batch a complete loop. A bird takes the nearest remaining point to
    // where it will be in a second, so it seldom has to turn back.
    pub fn assign(&self, birds: &mut [Bird]) {
        let batches = (2 * STEPS as usize).min(birds.len());
        let k = self.age as usize;
        if k >= batches {
            return;
        }
        let n = birds.len();
        let batch = &mut birds[k * n / batches..(k + 1) * n / batches];
        let mut places: Vec<_> = (0..batch.len())
            .map(|i| {
                let part = (i as f32 + k as f32 / batches as f32) / batch.len() as f32;
                let d = (self.perimeter * part + TRAVEL * k as f32) % self.perimeter;
                (d, self.point(d))
            })
            .collect();
        for bird in batch {
            let to = add(bird.at, bird.velocity);
            let mut best = f32::MAX;
            let mut pick = 0;
            for (i, &(_, p)) in places.iter().enumerate() {
                let v = sub(p, to);
                if dot(v, v) < best {
                    best = dot(v, v);
                    pick = i;
                }
            }
            bird.along = Some(places.swap_remove(pick).0);
        }
    }

    pub fn steer(&self, bird: &mut Bird, force: Place, wind: Place) -> Place {
        let Some(d) = &mut bird.along else {
            return force;
        };
        let t = self.age as f32 * DT;
        let free = (self.steps - self.age) as f32 * DT;
        let follow = (t / 3.5).min(1.) * (free - 1.4 * bird.delay).clamp(0., 1.);
        let at = self.point(*d);
        *d = (*d + TRAVEL) % self.perimeter;
        let velocity = mul(sub(self.point(*d), at), 1. / DT);
        let pull = add(
            mul(add(sub(at, bird.at), mul(wind, 0.85)), 6.),
            mul(sub(velocity, bird.velocity), 4.),
        );
        add(mul(force, 1. - follow), mul(pull, follow))
    }
}
