//! Sorting with one algorithm for all types. The standard library compiles several kilobytes for each type and order, which
//! made up 5% of the website's program.

use std::cmp::Ordering;

pub trait Sort<T> {
    /// Like `sort_by`.
    fn order_by(&mut self, compare: impl Fn(&T, &T) -> Ordering);

    /// Like `sort_by_key`.
    fn order_by_key<K: Ord>(&mut self, key: impl Fn(&T) -> K) {
        self.order_by(|a, b| key(a).cmp(&key(b)));
    }
}

impl<T> Sort<T> for [T] {
    fn order_by(&mut self, compare: impl Fn(&T, &T) -> Ordering) {
        let mut from = positions(self.len(), &|a, b| compare(&self[a], &self[b]));
        for first in 0..self.len() {
            // Each item moves to its place, and leaves a place for the next one, until the first place is reached again.
            let mut at = first;
            while from[at] != first {
                let next = std::mem::replace(&mut from[at], at);
                self.swap(at, next);
                at = next;
            }
            from[at] = at;
        }
    }
}

/// Where each item is now, in the order that they should have.
fn positions(len: usize, compare: &dyn Fn(usize, usize) -> Ordering) -> Vec<usize> {
    let mut positions = Vec::from_iter(0..len);
    positions.sort_by(|&a, &b| compare(a, b));
    positions
}

/// Collects items into a `BTreeMap` or `BTreeSet` one by one. `collect` sorts them first, with code for their type.
pub fn gather<T, All: Default + Extend<T>>(items: impl IntoIterator<Item = T>) -> All {
    let mut all = All::default();
    all.extend(items);
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_sorts_like_the_standard_library() {
        for len in [0, 1, 2, 3, 10, 200] {
            // Few different keys, so that the order of equal items matters.
            let items = Vec::from_iter((0..len).map(|k| (k * 7919 % 13, k.to_string())));
            let mut expected = items.clone();
            expected.sort_by_key(|item| item.0);
            let mut ordered = items;
            ordered.order_by_key(|item| item.0);
            assert_eq!(ordered, expected);
        }
    }
}
