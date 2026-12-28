//! Birds behind each other on a grid of cells, for counting how much of a bird would be hidden.
//!
//! The birds in front are placed first. What they cover is counted with sums along the rows of the grid,
//! so that a place for another bird costs only one subtraction for each run of cells in a row of the
//! bird.

use crate::bird::Bird;
use crate::geometry::{Point, Rect};
use crate::place::Place;

/// How far around the head, in head sizes, nothing much should be hidden.
const NEAR: f32 = 1.25;
/// The lower part of a bird, and its feet, as fractions of its height.
const LOW: f32 = 0.32;
const FEET: f32 = 0.14;

/// Some of the cells of a bird, as runs: the row, and the first column and the one after the last.
#[derive(Debug, Clone, Default)]
pub(super) struct Cells {
    runs: Vec<(i32, i32, i32)>,
    pub count: usize,
}

impl Cells {
    /// Cells come row by row, from left to right.
    fn push(&mut self, [x, y]: [i32; 2]) {
        self.count += 1;
        match self.runs.last_mut() {
            Some((row, _, end)) if *row == y && *end == x => *end += 1,
            _ => self.runs.push((y, x, x + 1)),
        }
    }
}

/// The cells of a bird, counted from its middle.
#[derive(Debug, Clone)]
pub(super) struct Stamp {
    pub all: Cells,
    pub face: Cells,
    /// The head and what is around it.
    pub near: Cells,
    pub low: Cells,
    pub feet: Cells,
    /// The cells right below the bird, where something could support it.
    pub under: Cells,
    pub bounds: Rect,
    /// The center and the size of the head, or the upper part of a bird without a known head.
    pub head: (Point, f32),
}

impl Stamp {
    /// The size and the position of `place` are in cells.
    pub fn new(bird: &Bird, place: Place) -> Self {
        let place = Place {
            at: Point::default(),
            ..place
        };
        let frame = place.frame();
        let bounds = place.bounds(bird);
        let head = match bird.head {
            Some((center, size)) => (frame.to_canvas(center), size * place.size),
            None => (Point::new(0.0, bounds.top * 0.6), 0.5 * place.size),
        };
        let [left, right] = [bounds.left.floor() as i32, bounds.right.ceil() as i32];
        let [top, bottom] = [bounds.top.floor() as i32, bounds.bottom.ceil() as i32];
        let mut stamp = Self {
            all: Cells::default(),
            face: Cells::default(),
            near: Cells::default(),
            low: Cells::default(),
            feet: Cells::default(),
            under: Cells::default(),
            bounds,
            head,
        };
        let height = bounds.size().y;
        let mut lowest = vec![i32::MIN; (right - left) as usize];
        for y in top..bottom {
            for x in left..right {
                let center = Point::new(x as f32 + 0.5, y as f32 + 0.5);
                let p = frame.to_bird(center);
                if bird.outline.distance(p) > 0.0 {
                    continue;
                }
                let at = [x, y];
                lowest[(x - left) as usize] = y;
                stamp.all.push(at);
                let from_head = (center - head.0).length();
                if bird.is_near_face(p, 0.0) {
                    stamp.face.push(at);
                }
                if from_head < NEAR * head.1 {
                    stamp.near.push(at);
                } else if center.y > bounds.bottom - LOW * height {
                    stamp.low.push(at);
                }
                let foot = (FEET * height).max(2.0);
                if center.y > bounds.bottom - foot && from_head > 0.7 * head.1 {
                    stamp.feet.push(at);
                }
            }
        }
        for below in 1..=3 {
            let lowest = (left..).zip(&lowest).filter(|(_, y)| **y > i32::MIN);
            lowest.for_each(|(x, y)| stamp.under.push([x, y + below]));
        }
        stamp
    }
}

/// What the birds in front cover. The origin is in the middle of the lowest row that can be seen.
#[derive(Debug, Clone)]
pub(super) struct Front {
    /// Columns to the left and to the right of the origin, and rows above it.
    half: i32,
    high: i32,
    taken: Vec<bool>,
    /// For each cell how many of its row are taken before it, and for each row one more for all.
    sums: Vec<i32>,
}

impl Front {
    /// Nothing is covered above the lowest row, and everything below it.
    pub fn new(half: f32, high: f32) -> Self {
        let (half, high) = (half.ceil().max(1.0) as i32, high.ceil().max(1.0) as i32);
        let cells = (2 * half * high) as usize;
        Self {
            half,
            high,
            taken: vec![false; cells],
            sums: vec![0; cells + high as usize],
        }
    }

    /// The fraction of these cells that is covered if the middle of the bird is here.
    pub fn hidden(&self, cells: &Cells, [x, y]: [i32; 2]) -> f32 {
        let wide = 2 * self.half;
        let count = |&(row, first, end): &(i32, i32, i32)| {
            let row = row + y + self.high;
            if row < 0 {
                return 0;
            }
            if row >= self.high {
                return end - first;
            }
            let sum = |column: i32| {
                let column = (column + x + self.half).clamp(0, wide);
                self.sums[(row * (wide + 1) + column) as usize]
            };
            sum(end) - sum(first)
        };
        cells.runs.iter().map(count).sum::<i32>() as f32 / cells.count.max(1) as f32
    }

    /// Adds a bird in front of all that come later.
    pub fn cover(&mut self, stamp: &Stamp, [x, y]: [i32; 2]) {
        let wide = 2 * self.half;
        for &(row, first, end) in &stamp.all.runs {
            let row = row + y + self.high;
            if !(0..self.high).contains(&row) {
                continue;
            }
            let [first, end] = [first, end].map(|column| (column + x + self.half).clamp(0, wide));
            let start = (row * wide) as usize;
            self.taken[start + first as usize..start + end as usize].fill(true);
            let mut sum = 0;
            let sums = (row * (wide + 1)) as usize;
            for column in 0..wide as usize {
                sum += i32::from(self.taken[start + column]);
                self.sums[sums + column + 1] = sum;
            }
        }
    }
}
