use super::*;
use beaker_collage::{bough, Decoration};

fn permutations(order: &mut [usize], i: usize, visit: &mut impl FnMut(&[usize])) {
    if i == order.len() {
        visit(order);
    }
    for j in i..order.len() {
        order.swap(i, j);
        permutations(order, i + 1, visit);
        order.swap(i, j);
    }
}

fn puzzles(mut check: impl FnMut(&[Bird], Puzzle)) {
    let mut dice = Dice::new(0);
    for d in Decoration::ALL {
        let canvas = Point::new(1200., 900.);
        let plants = bough::stand(&[*d], canvas, dice.seed());
        let Some(plant) = plants.first() else {
            continue;
        };
        let twigs = plant.perches();
        for n in 3..=MAX {
            let mut birds = vec![Bird::default(); n];
            for bird in &mut birds {
                bird.size = dice.below(n) as f32 + 1.;
                if dice.below(3) != 0 && n % 4 != 0 {
                    bird.diet.seeds = dice.below(101) as u8;
                    bird.diet.invertebrates = 100 - bird.diet.seeds;
                    bird.foraging.ground = dice.below(101) as u8;
                    bird.foraging.canopy = 100 - bird.foraging.ground;
                }
            }
            let seed = dice.seed();
            let make = || Puzzle::make(&birds, &twigs, Rect::of_size(canvas), seed).unwrap();
            let p = make();
            assert_eq!(p, make());
            for place in &p.places {
                assert_eq!(place.at, twigs[place.twig].at(place.along));
                assert!(place.room > 0. && Rect::of_size(canvas).contains(place.at));
            }
            check(&birds, p);
        }
    }
}

#[test]
fn wishes_follow_from_the_picture_or_species() {
    puzzles(|birds, p| {
        let n = birds.len();
        let solution = p.solutions(&vec![None; n], 2);
        assert_eq!(solution.len(), 1);
        let full: Vec<_> = solution[0].iter().copied().map(Some).collect();
        for b in 0..n {
            assert!((1..=3).contains(&p.wishes.iter().filter(|w| w.bird == b).count()));
            let mut partial = full.clone();
            partial[b] = None;
            for &w in &p.wishes {
                assert_eq!(w.answer(&full), Answer::Met);
                let changed = w.bird == b || w.other() == Some(b);
                assert_eq!(
                    w.answer(&partial),
                    if changed { Answer::Open } else { Answer::Met }
                );
            }
        }
        for &w in &p.wishes {
            if let Some(other) = w.other() {
                assert!(!p
                    .wishes
                    .iter()
                    .any(|v| v.bird == other && v.other() == Some(w.bird)));
            }
            let a = birds[w.bird];
            let b = || birds[w.other().unwrap()];
            let spot = p.places[solution[0][w.bird]];
            let mut all = p.places.iter();
            assert!(match w.why {
                Fact::Ground => a.foraging.ground >= 30 && all.all(|q| q.at.y <= spot.at.y),
                Fact::Canopy => a.foraging.canopy >= 30 && all.all(|q| q.at.y >= spot.at.y),
                Fact::Largest =>
                    birds.iter().all(|b| b.size <= a.size) && all.all(|q| q.room <= spot.room),
                Fact::Seeds => a.diet.seeds >= 30 && b().diet.seeds >= 30,
                Fact::Invertebrates => a.diet.invertebrates >= 30 && b().diet.invertebrates >= 30,
                Fact::Size(order) => a.size.partial_cmp(&b().size) == Some(order),
            });
        }
    });
}

#[test]
fn all_and_only_solutions_and_each_hint_has_a_proof() {
    puzzles(|birds, mut p| {
        let n = birds.len();
        let mut places = vec![None; n];
        let mut steps = vec![];
        let mut wrong = vec![None; n];
        let first = p.hint(&wrong).unwrap();
        wrong[first.bird] = Some((first.place + 1) % n);
        assert!(p.hint(&wrong).is_none());
        while let Some(h) = p.hint(&places) {
            assert!(places[h.bird].is_none());
            steps.push((places.clone(), h.wishes, h.bird, h.place));
            places[h.bird] = Some(h.place);
        }
        assert!(p.wishes.iter().all(|w| w.answer(&places) == Answer::Met));
        if n > 7 {
            return;
        }
        // Removing wishes also checks cases with more than one solution.
        for reduced in [false, true] {
            if reduced {
                steps.clear();
                p.wishes.truncate(p.wishes.len() / 2);
                let empty = vec![None; n];
                if let Some(h) = p.hint(&empty) {
                    steps.push((empty, h.wishes, h.bird, h.place));
                }
            }
            let mut expected = Vec::new();
            permutations(&mut (0..n).collect::<Vec<_>>(), 0, &mut |order| {
                let full: Vec<_> = order.iter().copied().map(Some).collect();
                let met = |i: usize| p.wishes[i].answer(&full) == Answer::Met;
                if (0..p.wishes.len()).all(met) {
                    expected.push(order.to_vec());
                }
                for (given, proof, b, place) in &steps {
                    if given
                        .iter()
                        .zip(order)
                        .all(|(g, &o)| g.is_none_or(|v| v == o))
                        && proof.iter().copied().all(met)
                    {
                        assert_eq!(order[*b], *place);
                    }
                }
            });
            let mut actual = p.solutions(&vec![None; n], usize::MAX);
            actual.sort();
            expected.sort();
            assert_eq!(actual, expected);
        }
    });
}
