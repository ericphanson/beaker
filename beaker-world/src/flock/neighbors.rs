//! An exact search for the seven nearest birds, even when a few are far from the flock.
use super::*;

pub(super) const N: usize = 7;

// The birds are in key order. For equal distances the smaller index wins.
type Best = [(f32, usize); N];

struct Box3 {
    low: Place,
    high: Place,
    axis: usize,
    right: usize,
}

pub(super) struct Tree {
    points: Vec<(Place, usize)>,
    boxes: Vec<Box3>,
}

const LEAF: usize = 16;

impl Tree {
    pub fn new(birds: &[Bird]) -> Self {
        let mut points: Vec<_> = birds.iter().enumerate().map(|(i, b)| (b.at, i)).collect();
        let mut boxes = Vec::with_capacity(points.len() / 4 + 1);
        divide(&mut points, &mut boxes);
        Self { points, boxes }
    }

    pub fn nearest(&self, at: Place, i: usize) -> Best {
        let mut best = [(f32::INFINITY, usize::MAX); N];
        search(&self.points, &self.boxes, at, i, &mut best);
        best
    }
}

// Store a box followed by the whole left subtree, then the right one.
fn divide(points: &mut [(Place, usize)], boxes: &mut Vec<Box3>) -> usize {
    let mut low = [f32::MAX; 3];
    let mut high = [f32::MIN; 3];
    for &(p, _) in points.iter() {
        for k in 0..3 {
            low[k] = low[k].min(p[k]);
            high[k] = high[k].max(p[k]);
        }
    }
    let axis = (0..3)
        .max_by(|&a, &b| (high[a] - low[a]).total_cmp(&(high[b] - low[b])))
        .unwrap();
    let index = boxes.len();
    boxes.push(Box3 {
        low,
        high,
        axis,
        right: 0,
    });
    if points.len() > LEAF {
        let half = points.len() / 2;
        points.select_nth_unstable_by(half, |a, b| a.0[axis].total_cmp(&b.0[axis]));
        let (left, right) = points.split_at_mut(half);
        divide(left, boxes);
        boxes[index].right = divide(right, boxes) - index;
    }
    index
}

fn search(points: &[(Place, usize)], boxes: &[Box3], at: Place, i: usize, best: &mut Best) {
    let b = &boxes[0];
    let d = [0, 1, 2].map(|k| (at[k] - b.high[k]).max(b.low[k] - at[k]).max(0.0));
    if dot(d, d) > best[N - 1].0 {
        return;
    }
    if points.len() > LEAF {
        let (left, right) = points.split_at(points.len() / 2);
        let (a, c) = boxes[1..].split_at(b.right - 1);
        if at[b.axis] < a[0].high[b.axis] {
            search(left, a, at, i, best);
            search(right, c, at, i, best);
        } else {
            search(right, c, at, i, best);
            search(left, a, at, i, best);
        }
        return;
    }
    for &(p, j) in points {
        let offset = sub(p, at);
        let item = (dot(offset, offset), j);
        if item < best[N - 1] && j != i {
            let mut k = N - 1;
            while k > 0 && item < best[k - 1] {
                best[k] = best[k - 1];
                k -= 1;
            }
            best[k] = item;
        }
    }
}
