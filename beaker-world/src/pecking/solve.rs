use super::{Puzzle, Wants, Wish, MAX};

#[derive(Debug, PartialEq, Eq, PartialOrd, Ord, Clone, Copy)]
pub enum Difficulty {
    Single,
    Pair,
    Chain,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Hint {
    pub bird: usize,
    pub place: usize,
    /// Indices in [`Puzzle::wishes`]. The last empty perch needs no proof.
    pub wishes: Vec<usize>,
}

// Each bit is a possible perch. A wish restricts both birds even before either has landed.
type Choices = [u16; MAX];

fn narrow(choices: &mut [u16], wishes: &[Wish]) -> bool {
    use Wants::*;
    loop {
        let mut changed = false;
        let mut taken = 0;
        let (mut seen, mut shared) = (0, 0);
        for &bits in choices.iter() {
            shared |= seen & bits;
            seen |= bits;
            if bits == 0 {
                return false;
            }
            if bits.is_power_of_two() {
                if bits & taken != 0 {
                    return false;
                }
                taken |= bits;
            }
        }
        if seen.count_ones() as usize != choices.len() {
            return false;
        }
        // A perch that only one bird can take fixes that bird too.
        for bits in choices.iter_mut().filter(|v| !v.is_power_of_two()) {
            let before = *bits;
            *bits &= !taken;
            if *bits & !shared != 0 {
                *bits &= !shared;
                if !bits.is_power_of_two() {
                    return false;
                }
            }
            changed |= *bits != before;
        }
        for &w in wishes {
            let a = w.bird;
            let b = w.other().unwrap_or(a);
            let (x, y) = (choices[a], choices[b]);
            let adjacent = |v: u16| (v << 1) | (v >> 1);
            let apart = |v: u16| {
                // A perch works if at least one choice for the other bird is far enough away.
                let mut allowed = 0;
                let mut rest = v;
                while rest != 0 {
                    let one = rest & rest.wrapping_neg();
                    allowed |= !(one | adjacent(one));
                    rest ^= one;
                }
                allowed
            };
            let (left, right) = match w.wants {
                At(place) => (1 << place, u16::MAX),
                Beside(_) => (adjacent(y), adjacent(x)),
                JustLeft(_) => (y >> 1, x << 1),
                JustRight(_) => (y << 1, x >> 1),
                Apart(_) => (apart(y), apart(x)),
            };
            choices[a] &= left;
            choices[b] &= right;
            changed |= choices[a] != x || choices[b] != y;
        }
        if !changed {
            return true;
        }
    }
}

fn search(
    mut choices: Choices,
    n: usize,
    wishes: &[Wish],
    found: &mut impl FnMut(&[u16]) -> bool,
) -> bool {
    if !narrow(&mut choices[..n], wishes) {
        return false;
    }
    let next = (0..n)
        .filter(|&b| !choices[b].is_power_of_two())
        .min_by_key(|&b| choices[b].count_ones());
    let Some(b) = next else {
        return found(&choices[..n]);
    };
    let mut bits = choices[b];
    while bits != 0 {
        choices[b] = bits & bits.wrapping_neg();
        if search(choices, n, wishes, found) {
            return true;
        }
        bits ^= choices[b];
    }
    false
}

impl Puzzle {
    fn choices(&self, places: &[Option<usize>]) -> Option<Choices> {
        let n = self.places.len();
        if places.len() != n {
            return None;
        }
        let mut choices = [(1 << n) - 1; MAX];
        for (i, &p) in places.iter().enumerate() {
            if let Some(p) = p {
                if p >= n {
                    return None;
                }
                choices[i] = 1 << p;
            }
        }
        Some(choices)
    }

    /// Up to `limit` completions, indexed by bird.
    pub fn solutions(&self, places: &[Option<usize>], limit: usize) -> Vec<Vec<usize>> {
        let mut out = vec![];
        if let Some(choices) = self.choices(places).filter(|_| limit > 0) {
            search(choices, places.len(), &self.wishes, &mut |masks| {
                out.push(masks.iter().map(|m| m.trailing_zeros() as usize).collect());
                out.len() >= limit
            });
        }
        out
    }

    /// No hint if the arrangement can't be completed, or if no new place follows.
    pub fn hint(&self, places: &[Option<usize>]) -> Option<Hint> {
        let solution = self.solutions(places, 1).pop()?;
        self.next(places, &solution)
    }

    fn next(&self, places: &[Option<usize>], solution: &[usize]) -> Option<Hint> {
        let n = places.len();
        let initial = self.choices(places)?;
        let wishes = &self.wishes;
        // First look for short proofs, without trying different arrangements.
        let simple = |rules: &[Wish]| {
            let mut possible = initial;
            narrow(&mut possible[..n], rules);
            (0..n).find(|&b| places[b].is_none() && possible[b].is_power_of_two())
        };
        let hint = |bird: usize, wishes| Hint {
            bird,
            place: solution[bird],
            wishes,
        };
        if let Some(b) = simple(&[]) {
            return Some(hint(b, vec![]));
        }
        for (i, &w) in wishes.iter().enumerate() {
            if let Some(b) = simple(&[w]) {
                return Some(hint(b, vec![i]));
            }
        }
        for (i, &w) in wishes.iter().enumerate() {
            for (j, &v) in wishes[..i].iter().enumerate() {
                if let Some(b) = simple(&[v, w]) {
                    return Some(hint(b, vec![j, i]));
                }
            }
        }
        // Try every other perch for this bird. Drop any wish whose absence still leaves none.
        for b in 0..n {
            if places[b].is_some() {
                continue;
            }
            let mut other = initial;
            other[b] &= !(1 << solution[b]);
            let alternative = |rules: &[Wish]| search(other, n, rules, &mut |_| true);
            if alternative(wishes) {
                continue;
            }
            let mut proof = wishes.clone();
            let mut indices: Vec<_> = (0..proof.len()).collect();
            for i in (0..proof.len()).rev() {
                let w = proof.remove(i);
                if alternative(&proof) {
                    proof.insert(i, w);
                } else {
                    indices.remove(i);
                }
            }
            return Some(hint(b, indices));
        }
        None
    }

    /// How many wishes the hardest hint uses along a solution.
    pub fn difficulty(&self) -> Difficulty {
        let mut places = vec![None; self.places.len()];
        let solution = self.solutions(&places, 1).pop().unwrap();
        let mut level = Difficulty::Single;
        while let Some(h) = self.next(&places, &solution) {
            match h.wishes.len() {
                0 | 1 => (),
                2 => level = Difficulty::Pair,
                _ => return Difficulty::Chain,
            }
            places[h.bird] = Some(h.place);
        }
        level
    }
}
