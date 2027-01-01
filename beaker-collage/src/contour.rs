//! The edge of a shape as closed lines, for vector graphics.

use std::collections::BTreeMap;

use crate::geometry::Point;

/// The closed lines around everything that is negative in a grid, with the shape always on the same side. They go through
/// the points between two neighbors at which the value would be 0. The first cell has its center at 0.5, 0.5. What is outside
/// of the grid does not belong to the shape.
pub(crate) fn contours(values: &[f32], columns: usize) -> Vec<Vec<Point>> {
    let rows = values.len().checked_div(columns).unwrap_or(0);
    // The grid with a cell more on each side.
    let wide = columns + 2;
    let value = |[x, y]: [usize; 2]| {
        let is_there = (1..=columns).contains(&x) && (1..=rows).contains(&y);
        let value = is_there.then(|| values[(y - 1) * columns + x - 1]);
        value.unwrap_or(f32::INFINITY)
    };
    // Each square between four centers joins the sides at which the line enters it to those at which it leaves it. A side is
    // known by its first corner and its direction.
    let side = |a: [usize; 2], b: [usize; 2]| {
        let first = a.min(b);
        2 * (first[1] * wide + first[0]) + usize::from(a[0] == b[0])
    };
    let mut next = BTreeMap::new();
    for y in 0..=rows {
        for x in 0..=columns {
            let corners = [[x, y], [x + 1, y], [x + 1, y + 1], [x, y + 1]];
            let is_in = corners.map(|corner| value(corner) < 0.0);
            for k in 0..4 {
                let (here, after) = (k, (k + 1) % 4);
                if is_in[here] || !is_in[after] {
                    continue;
                }
                // The line goes around the corners of the shape that follow each other.
                let last = (after..after + 4).find(|k| !is_in[(k + 1) % 4]);
                let last = last.expect("one corner is outside") % 4;
                let enters = side(corners[here], corners[after]);
                let leaves = side(corners[last], corners[(last + 1) % 4]);
                next.insert(enters, leaves);
            }
        }
    }
    let point = |side: usize| {
        let (x, y) = (side / 2 % wide, side / 2 / wide);
        let down = side % 2;
        let (here, there) = (value([x, y]), value([x + 1 - down, y + down]));
        // Nobody knows how near the shape is to a side of the grid that it touches: half a cell.
        let part = match here.is_finite() && there.is_finite() {
            true => here / (here - there),
            false => 0.5,
        };
        let moved = [(1 - down) as f32, down as f32].map(|way| way * part);
        Point::new(x as f32 + moved[0] - 0.5, y as f32 + moved[1] - 0.5)
    };
    let mut lines = Vec::new();
    while let Some((first, mut at)) = next.pop_first() {
        let mut line = vec![point(first)];
        while at != first {
            line.push(point(at));
            at = next.remove(&at).expect("a line has no end");
        }
        lines.push(line);
    }
    lines
}

/// A closed line with only as many of its points as are needed to stay this close to it (Douglas and Peucker).
pub(crate) fn simplified(line: &[Point], tolerance: f32) -> Vec<Point> {
    let Some(first) = line.first() else {
        return Vec::new();
    };
    let count = line.len();
    let far = |a: &usize, b: &usize| {
        let far = |k: usize| (line[k] - *first).length();
        far(*a).total_cmp(&far(*b))
    };
    let middle = (0..count).max_by(far).unwrap_or(0);
    let mut is_kept = vec![false; count];
    (is_kept[0], is_kept[middle]) = (true, true);
    let mut open = vec![(0, middle), (middle, count)];
    while let Some((from, to)) = open.pop() {
        let (a, b) = (line[from], line[to % count]);
        let along = (b - a).unit();
        let off = |k: usize| {
            let p = line[k] - a;
            (p.x * along.y - p.y * along.x).abs()
        };
        let farthest = (from + 1..to).max_by(|a, b| off(*a).total_cmp(&off(*b)));
        if let Some(k) = farthest.filter(|k| off(*k) > tolerance) {
            is_kept[k] = true;
            open.extend([(from, k), (k, to)]);
        }
    }
    let kept = line.iter().zip(is_kept).filter(|(_, is_kept)| *is_kept);
    kept.map(|(p, _)| *p).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_ring_has_two_edges_that_run_in_opposite_directions() {
        let center = |k: usize| Point::new((k % 60) as f32 + 0.5, (k / 60) as f32 + 0.5);
        let from_ring = |p: Point| ((p - Point::new(30.0, 25.0)).length() - 15.0).abs() - 5.0;
        let values = Vec::from_iter((0..60 * 50).map(|k| from_ring(center(k))));
        let lines = contours(&values, 60);
        let areas = Vec::from_iter(lines.iter().map(|line| {
            let line = simplified(line, 0.05);
            assert!(line.len() < 80, "{}", line.len());
            assert!(line.iter().all(|p| from_ring(*p).abs() < 0.1));
            let next = line.iter().cycle().skip(1);
            let areas = line.iter().zip(next).map(|(a, b)| a.x * b.y - a.y * b.x);
            areas.sum::<f32>() / 2.0
        }));
        let [outer, inner] = areas[..] else {
            panic!("{areas:?}");
        };
        let expected = std::f32::consts::PI * 400.0;
        assert!((outer.abs() / expected - 1.0).abs() < 0.02, "{areas:?}");
        assert!((inner / outer + 0.25).abs() < 0.01, "{areas:?}");
    }

    #[test]
    fn shapes_that_touch_at_a_corner_or_the_side_are_closed() {
        let values = [-1.0, 1.0, 1.0, -1.0];
        let lines = contours(&values, 2);
        assert_eq!(Vec::from_iter(lines.iter().map(Vec::len)), [4, 4]);
        assert!(contours(&[], 0).is_empty());
    }
}
