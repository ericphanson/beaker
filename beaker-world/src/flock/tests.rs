use super::*;

fn random(dice: &mut Dice) -> Place {
    [(); 3].map(|_| dice.bell())
}

fn start(seed: u32) -> (Flock, Dice) {
    let mut dice = Dice::new(seed.into());
    let mut flock = Flock::new(seed, [0.; 3]);
    for key in 0..dice.below(80) {
        flock.add(key as u32, mul(random(&mut dice), 4.), random(&mut dice));
    }
    (flock, dice)
}

#[test]
fn nearest_agrees_with_trying_every_bird() {
    for seed in 0..50 {
        let (mut flock, _) = start(seed);
        // Include ties, coincident birds and distant groups.
        for b in &mut flock.birds {
            b.at = b.at.map(|x| (x / 3.).round());
            if b.key < 3 {
                b.at[1] += 500.;
            }
        }
        let tree = Tree::new(&flock.birds);
        for (i, b) in flock.birds.iter().enumerate() {
            let mut all: Vec<_> = flock
                .birds
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(j, other)| {
                    let d = sub(other.at, b.at);
                    (dot(d, d), j)
                })
                .collect();
            all.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
            all.resize(neighbors::N, (f32::INFINITY, usize::MAX));
            assert_eq!(tree.nearest(b.at, i).as_slice(), all);
        }
    }
}

#[test]
fn random_flights() {
    for seed in 0..16 {
        let (mut flock, mut dice) = start(seed);
        let mut copy = flock.clone();
        let center = random(&mut dice);
        let radius = dice.between(1., 6.);
        let mut inside = vec![0; flock.birds.len()];
        let inputs = [
            (0, Input::Go(mul(random(&mut dice), 12.))),
            (10, Input::Avoid { center, radius }),
            (
                25,
                Input::Dive {
                    from: mul(random(&mut dice), 10.),
                    to: mul(random(&mut dice), 10.),
                    steps: 40,
                },
            ),
            (
                55,
                Input::Shape {
                    outline: (0..8).map(|_| mul(random(&mut dice), 10.)).collect(),
                    steps: 170,
                },
            ),
        ];
        for step in 0..250 {
            if step % 47 == 0 {
                copy = serde_json::from_slice(&serde_json::to_vec(&copy).unwrap()).unwrap();
            }
            copy.birds.reverse();
            copy.step(&inputs);
            let before = flock.birds.clone();
            flock.step(&inputs);
            assert_eq!(flock, copy);
            for (i, (b, old)) in flock.birds.iter().zip(before).enumerate() {
                let speed = length(b.velocity);
                assert!((MIN_SPEED - 1e-5..=MAX_SPEED + 1e-5).contains(&speed));
                assert!(length(sub(b.velocity, old.velocity)) <= DT * ACCELERATION + 1e-5);
                assert!(
                    dot(old.direction(), b.direction())
                        >= 1.
                            - 0.5
                                * (DT * ACCELERATION / MIN_SPEED)
                                * (DT * ACCELERATION / MIN_SPEED)
                );
                assert!(dot(b.up, b.direction()).abs() < 1e-5 && (length(b.up) - 1.).abs() < 1e-5);
                if step >= 10 && length(sub(b.at, center)) < radius {
                    inside[i] += 1;
                    assert!(inside[i] as f32 <= (2. * radius / (MIN_SPEED * DT)).ceil());
                } else {
                    inside[i] = 0;
                }
            }
        }
    }
}

fn together(birds: &[Bird]) -> bool {
    let mut left: Vec<_> = birds.iter().collect();
    let mut group = vec![];
    if let Some(first) = left.pop() {
        group.push(first);
    }
    while let Some(b) = group.pop() {
        left.retain(|other| {
            if length(sub(other.at, b.at)) <= 8. {
                group.push(*other);
                return false;
            }
            true
        });
    }
    left.is_empty()
}

#[test]
fn gather_after_a_dive() {
    for seed in 0..256 {
        let (mut flock, mut dice) = start(seed);
        let from = mul(unit(random(&mut dice)), 15.);
        let inputs = [(
            0,
            Input::Dive {
                from,
                to: mul(from, -1.),
                steps: STEPS,
            },
        )];
        for _ in 0..STEPS {
            flock.step(&inputs);
        }
        assert!(
            (0..4 * STEPS).any(|_| {
                flock.step(&[]);
                together(&flock.birds)
            }),
            "seed {seed}"
        );
    }
}

#[test]
fn the_warning_travels_from_bird_to_bird() {
    let mut flock = Flock::new(0, [0.; 3]);
    for key in 0..5 {
        flock.add(key, [key as f32 * 4., 0., 0.], [0., 1., 0.]);
    }
    let mut quiet = flock.clone();
    quiet.step(&[]);
    flock.step(&[(
        0,
        Input::Dive {
            from: [-5., 0., 0.],
            to: [-6., 0., 0.],
            steps: 1,
        },
    )]);
    assert_ne!(flock.birds[0], quiet.birds[0]);
    assert_eq!(flock.birds[1..], quiet.birds[1..]);
    assert!(flock.falcon().is_none());
    for _ in 0..STEPS {
        flock.step(&[]);
        if flock.birds.last().unwrap().alarm > 0 {
            assert!(flock.birds.iter().all(|b| b.alarm > 0));
            return;
        }
    }
    panic!("the warning did not reach the other end");
}

#[test]
fn turn_before_reaching_a_tree() {
    let mut flock = Flock::new(1, [25., 0., 0.]);
    for i in 0..40 {
        flock.add(i, [-24., i as f32 * 0.1 - 2., 0.], [1., 0., 0.]);
    }
    let radius = 6.;
    for _ in 0..8 * STEPS {
        flock.step(&[(
            0,
            Input::Avoid {
                center: [0.; 3],
                radius,
            },
        )]);
        assert!(flock.birds.iter().all(|b| length(b.at) >= radius));
    }
    assert!(flock.birds.iter().all(|b| b.at[0] > radius));
}

#[test]
fn birds_follow_the_outline_then_leave_it() {
    let (mut flock, _) = start(19);
    let radius = 14.;
    let outline = (0..64)
        .map(|k| {
            let t = std::f32::consts::TAU * k as f32 / 64.;
            mul([libm::cosf(t), 0., libm::sinf(t)], radius)
        })
        .collect();
    let inputs = [(
        0,
        Input::Shape {
            outline,
            steps: 12 * STEPS,
        },
    )];
    for _ in 0..8 * STEPS {
        flock.step(&inputs);
    }
    for b in &flock.birds {
        let [x, _, z] = b.at;
        assert!((length(b.at) - radius).abs() < radius / 3.);
        assert!(dot([-z, 0., x], b.velocity) > 0.);
    }
    for _ in 0..10 * STEPS {
        flock.step(&[]);
    }
    assert!(flock.birds.iter().all(|b| length(b.at) < radius));
}
