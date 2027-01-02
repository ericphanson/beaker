//! Points, angles, boxes and random numbers.
//!
//! Angles are in degrees, as in a picture: 0 points to the right and 90 down. Everything here gives
//! the same result on every system, which `f32::sin` and its relatives do not (see `clippy.toml`).

use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Point {
    pub x: f32,
    pub y: f32,
}

impl Point {
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    /// The point at distance 1 from the origin in this direction.
    pub fn toward(degrees: f32) -> Self {
        let (sin, cos) = libm::sincosf(degrees.to_radians());
        Self::new(cos, sin)
    }

    /// The direction from the origin to this point, from -180 to 180.
    pub fn angle(self) -> f32 {
        libm::atan2f(self.y, self.x).to_degrees()
    }

    pub fn dot(self, other: Self) -> f32 {
        self.x * other.x + self.y * other.y
    }

    pub fn length(self) -> f32 {
        self.dot(self).sqrt()
    }

    /// To a tenth of a pixel.
    pub(crate) fn rounded(self) -> Self {
        Self::new(rounded(self.x, 1), rounded(self.y, 1))
    }

    /// The same direction with length 1. The origin stays where it is.
    pub fn unit(self) -> Self {
        self / self.length().max(1e-6)
    }
}

impl Add for Point {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self::new(self.x + other.x, self.y + other.y)
    }
}

impl AddAssign for Point {
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

impl Sub for Point {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        Self::new(self.x - other.x, self.y - other.y)
    }
}

impl Neg for Point {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y)
    }
}

impl Mul<f32> for Point {
    type Output = Self;
    fn mul(self, times: f32) -> Self {
        Self::new(self.x * times, self.y * times)
    }
}

impl Div<f32> for Point {
    type Output = Self;
    fn div(self, by: f32) -> Self {
        Self::new(self.x / by, self.y / by)
    }
}

/// With so many digits after the point. Rounding the result again changes nothing.
pub(crate) fn rounded(number: f32, digits: u32) -> f32 {
    let times = 10_u32.pow(digits) as f32;
    (number * times).round() / times
}

/// The same angle between -180 and 180.
pub fn wrap(degrees: f32) -> f32 {
    let turned = degrees + 180.0;
    // The remainder takes time, and is rarely needed.
    let turned = match turned.abs() < 360.0 {
        true => turned,
        false => turned % 360.0,
    };
    (if turned < 0.0 { turned + 360.0 } else { turned }) - 180.0
}

/// How far a direction points up, from -90 to 90. Mirroring a bird does not change it.
pub fn elevation(degrees: f32) -> f32 {
    let from_right = wrap(degrees).abs();
    from_right.min(180.0 - from_right) * -wrap(degrees).signum()
}

/// The point after a fraction of a curve with these control points (de Casteljau).
pub fn on_curve(points: &[Point], part: f32) -> Point {
    let mut points = points.to_vec();
    for last in (1..points.len()).rev() {
        for k in 0..last {
            points[k] = points[k] + (points[k + 1] - points[k]) * part;
        }
    }
    points[0]
}

/// A box, in pixels or in any other unit.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Rect {
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
}

impl Rect {
    /// The smallest box around these points.
    pub fn around(points: impl IntoIterator<Item = Point>) -> Self {
        let empty = Self {
            left: f32::INFINITY,
            top: f32::INFINITY,
            right: f32::NEG_INFINITY,
            bottom: f32::NEG_INFINITY,
        };
        let join = |a: Self, p: Point| Self {
            left: a.left.min(p.x),
            top: a.top.min(p.y),
            right: a.right.max(p.x),
            bottom: a.bottom.max(p.y),
        };
        points.into_iter().fold(empty, join)
    }

    /// From the origin.
    pub const fn of_size(size: Point) -> Self {
        Self {
            left: 0.0,
            top: 0.0,
            right: size.x,
            bottom: size.y,
        }
    }

    /// How far to move this box, so that no part of it is outside of a canvas of this size. Where the box `before` was beyond
    /// an edge, so may this.
    pub fn back_into(&self, canvas: Point, before: &Self) -> Point {
        let push = |before: [f32; 2], now: [f32; 2], side: f32| {
            let near = if before[0] < 0.0 { 0.0 } else { -now[0] };
            let far = if before[1] > side { 0.0 } else { side - now[1] };
            near.max(0.0) + far.min(0.0)
        };
        Point::new(
            push(
                [before.left, before.right],
                [self.left, self.right],
                canvas.x,
            ),
            push(
                [before.top, before.bottom],
                [self.top, self.bottom],
                canvas.y,
            ),
        )
    }

    /// With this much more on each side.
    pub fn grown(&self, by: f32) -> Self {
        Self {
            left: self.left - by,
            top: self.top - by,
            right: self.right + by,
            bottom: self.bottom + by,
        }
    }

    pub fn contains(&self, point: Point) -> bool {
        (self.left..=self.right).contains(&point.x) && (self.top..=self.bottom).contains(&point.y)
    }

    /// What a box shows of a photo of this size that is mirrored at its edges.
    pub fn folded(&self, size: Point) -> Self {
        let fold = |low: f32, high: f32, long: f32| {
            let (first, last) = ((low / long).floor(), (high / long).floor());
            let (a, b) = (mirrored(low, long), mirrored(high, long));
            match (last - first) as i32 {
                0 => (a.min(b), a.max(b)),
                // One edge is inside of the box.
                1 if last % 2.0 == 0.0 => (0.0, a.max(b)),
                1 => (a.min(b), long),
                _ => (0.0, long),
            }
        };
        let (left, right) = fold(self.left, self.right, size.x);
        let (top, bottom) = fold(self.top, self.bottom, size.y);
        Self {
            left,
            top,
            right,
            bottom,
        }
    }

    pub fn size(&self) -> Point {
        Point::new(self.right - self.left, self.bottom - self.top)
    }

    pub fn center(&self) -> Point {
        Point::new(self.left + self.right, self.top + self.bottom) / 2.0
    }

    /// The side of a square with the same area.
    pub fn side(&self) -> f32 {
        let Point { x, y } = self.size();
        (x.max(0.0) * y.max(0.0)).sqrt()
    }

    pub fn corners(&self) -> [Point; 4] {
        [
            Point::new(self.left, self.top),
            Point::new(self.right, self.top),
            Point::new(self.right, self.bottom),
            Point::new(self.left, self.bottom),
        ]
    }

    /// The box around its corners after they moved.
    pub fn map(&self, f: impl Fn(Point) -> Point) -> Self {
        Self::around([
            f(Point::new(self.left, self.top)),
            f(Point::new(self.right, self.bottom)),
        ])
    }
}

/// Where a point beyond an edge is in a picture of this size that is mirrored at its edges.
pub(crate) fn mirrored(at: f32, size: f32) -> f32 {
    let at = at.rem_euclid(2.0 * size);
    at.min(2.0 * size - at)
}

/// Random numbers that only depend on the seed (SplitMix64).
#[derive(Debug, Clone)]
pub struct Dice(u64);

impl Dice {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// From 0 to just under 1.
    pub fn roll(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1_u32 << 24) as f32
    }

    pub fn between(&mut self, least: f32, most: f32) -> f32 {
        least + (most - least) * self.roll()
    }

    /// Approximately normally distributed around 0, with a standard deviation of 1.
    pub fn bell(&mut self) -> f32 {
        let sum: f32 = (0..6).map(|_| self.roll()).sum();
        (sum - 3.0) * 1.41
    }

    /// Dice for a task that runs at the same time as others.
    pub fn fork(&mut self) -> Self {
        Self(self.next())
    }

    /// A seed for other dice.
    pub fn seed(&mut self) -> u64 {
        self.next()
    }

    /// A whole number less than `count`.
    pub fn below(&mut self, count: usize) -> usize {
        (self.next() % count.max(1) as u64) as usize
    }
}

/// The value in the middle, or the upper one of two. `None` if there are no values.
pub fn median(values: impl IntoIterator<Item = f32>) -> Option<f32> {
    let mut values = Vec::from_iter(values);
    values.sort_by(f32::total_cmp);
    values.get(values.len() / 2).copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn angles_wrap_and_have_an_elevation() {
        for (angle, wrapped, up) in [
            (0.0, 0.0, 0.0),
            (90.0, 90.0, -90.0),
            (190.0, -170.0, 10.0),
            (-30.0, -30.0, 30.0),
            (150.0, 150.0, -30.0),
            (-540.0, -180.0, 0.0),
            (725.0, 5.0, -5.0),
        ] {
            assert_eq!(wrap(angle), wrapped, "{angle}");
            assert_eq!(elevation(angle).abs(), f32::abs(up), "{angle}");
            assert!(elevation(angle) * up >= 0.0, "{angle}");
        }
        assert!((Point::toward(130.0).angle() - 130.0).abs() < 1e-3);
    }

    #[test]
    fn boxes_are_folded_at_the_edges_of_a_photo() {
        let folded = |left: f32, right: f32| {
            let whole = Rect {
                left,
                top: 0.1,
                right,
                bottom: 0.2,
            };
            let Rect { left, right, .. } = whole.folded(Point::new(1.0, 0.5));
            [left, right].map(|side| (side * 100.0).round() / 100.0)
        };
        assert_eq!(folded(0.2, 0.4), [0.2, 0.4]);
        assert_eq!(folded(-0.2, 0.1), [0.0, 0.2]);
        assert_eq!(folded(0.7, 1.4), [0.6, 1.0]);
        assert_eq!(folded(-0.4, -0.3), [0.3, 0.4]);
        assert_eq!(folded(1.9, 2.3), [0.0, 0.3]);
        assert_eq!(folded(-0.5, 1.5), [0.0, 1.0]);
    }

    #[test]
    fn dice_are_fair_enough() {
        let mut dice = Dice::new(3);
        let sum: f32 = (0..1000).map(|_| dice.between(-1.0, 1.0)).sum();
        assert!(sum.abs() < 60.0, "{sum}");
        assert!((0..1000).all(|_| dice.below(7) < 7));
    }
}
