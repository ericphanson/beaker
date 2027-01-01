//! Which part of the photo shows which leg, and how the mesh is cut between two legs, so that they can pass each other.

use std::collections::{BTreeMap, VecDeque};

use beaker_collage::geometry::{median, Point};
use beaker_collage::Bird;

use crate::grid::Grid;
use crate::limbs::Leg;
use crate::rig::{legs, Line, Rig, Shape};
use crate::skin::{shares_of, Skin, Weights};
use crate::wings::from_line;

/// Legs that are farther apart than this, in cells of the grid, are easy to tell apart. The next four are about others.
const APART: f32 = 3.0;
/// If less than this part of the line of a leg is visible and apart from the other leg, they can't be told apart.
const LEAST_SEEN: f32 = 0.35;
/// The same if the middle of a leg is less than this inside of the bird, in cells of the grid.
const LEAST_DEPTH: f32 = 0.25;
/// Half of the width of a leg, as a part of its length. If one of them is wider, mostly feet can be seen, which can't be told
/// apart well, or something else that the bird stands on or holds.
const WIDEST: f32 = 0.112;
/// How far the part above the hip that both legs need goes up, compared to the girth of the bird.
const ABOVE: f32 = 0.3;
/// Where the lines of two legs are closer than this, compared to both widths, one of them covers the other.
const CLOSE: f32 = 0.85;
/// What moves less than this with a leg belongs to the body.
const LITTLE: f32 = 0.02;
/// How many pieces the side of a triangle has where the mesh is cut.
const PIECES: usize = 3;

/// How far a point is from the line of a leg, which goes on to the toes.
fn from_leg(leg: &Leg, at: Point) -> f32 {
    let ankle = leg.ankle.unwrap_or(leg.hip);
    let toes = leg.foot + (leg.foot - ankle) * 0.2;
    from_line(at, [leg.hip, ankle]).min(from_line(at, [ankle, toes]))
}

/// Half of the width of a leg between its joints, in units: the median along its line.
fn half_width(leg: &Leg, cells: &[usize], grid: &Grid) -> f32 {
    let ankle = leg.ankle.unwrap_or((leg.hip + leg.foot) / 2.0);
    let mut counts = BTreeMap::new();
    for at in cells.iter().map(|k| grid.center(*k)) {
        let lines = [[leg.hip, ankle], [ankle, leg.foot]];
        let lower = usize::from(from_line(at, lines[1]) < from_line(at, lines[0]));
        let [from, to] = lines[lower];
        let along = (at - from).dot((to - from).unit());
        if (0.0..(to - from).length()).contains(&along) {
            let row = (lower, (along / grid.cell) as usize);
            *counts.entry(row).or_insert(0.0) += 0.5 * grid.cell;
        }
    }
    median(counts.into_values()).unwrap_or(0.0)
}

/// How deep the line of a leg is inside of the bird, in units. It is 0 if another part covers the leg.
fn depth(bird: &Bird, leg: &Leg) -> f32 {
    let ankle = leg.ankle.unwrap_or((leg.hip + leg.foot) / 2.0);
    let (upper, lower) = ([leg.hip, ankle], [ankle, leg.foot]);
    let places = [
        (upper, 0.5),
        (upper, 0.8),
        (lower, 0.3),
        (lower, 0.6),
        (lower, 0.9),
    ];
    let depths = places.map(|([from, to], at)| -bird.outline.distance(from + (to - from) * at));
    median(depths).unwrap_or(0.0).max(0.0)
}

/// The legs of the rig, and the cells of the photo that show them.
pub(crate) struct Legs {
    pub cells: Vec<(Leg, Vec<usize>)>,
    /// How much of each cell belongs to each of two legs, or to the body. Where a leg covers the other one, or nearly so,
    /// the cell belongs to both.
    shares: [Vec<f32>; 2],
    /// Which cells show a leg.
    is_leg: Vec<bool>,
    /// Whether there is so much between two legs that they only meet in the feathers, which are not cut then.
    are_apart: bool,
    /// Why they can't pass each other.
    pub hindrance: Option<&'static str>,
}

impl Legs {
    /// A person can have moved a foot, so that it is not at the end of a thin part.
    pub fn of(bird: &Bird, rig: &Rig, shape: &Shape) -> Self {
        let Shape { grid, is_in } = shape;
        let mut found = legs(bird, rig, shape);
        let mut its = Vec::from_iter(rig.legs.iter().map(|leg| {
            let away = |one: &Line| (one.from - leg.hip).length() + (one.to - leg.foot).length();
            // Another grid gives slightly other joints.
            if let Some(k) = found.iter().position(|(one, _)| away(one) < 0.15) {
                return (*leg, found.swap_remove(k).1);
            }
            let is_near =
                |k: &usize| is_in[*k] && from_leg(leg, grid.center(*k)) < 0.35 * rig.girth;
            (*leg, (0..grid.len()).filter(is_near).collect())
        }));
        add_toes(&mut its, shape);
        let (mut shares, mut are_apart) = ([Vec::new(), Vec::new()], false);
        let hindrance = match &mut its[..] {
            [] => Some("No legs found"),
            [_] => Some("Only one leg found"),
            [one, other] => {
                let both = [one.0, other.0];
                let is_visible = divide([&mut one.1, &mut other.1], both, shape);
                let cells = [&one.1, &other.1];
                let widths = [0, 1].map(|leg| half_width(&both[leg], cells[leg], grid));
                shares = shared(both, cells, widths, rig, shape);
                let is_hidden = |leg: &Leg| depth(bird, leg) < LEAST_DEPTH * grid.cell;
                let is_short =
                    |leg: usize| widths[leg] > WIDEST * (both[leg].foot - both[leg].hip).length();
                are_apart = (APART * grid.cell..f32::INFINITY).contains(&gap(both, cells, grid));
                match is_visible && !both.iter().any(is_hidden) {
                    _ if are_apart => None,
                    false => Some("One leg covers the other"),
                    true if is_short(0) || is_short(1) => Some("Its legs are too short"),
                    true => None,
                }
            }
            _ => Some("Too many legs found"),
        };
        let mut is_leg = vec![false; grid.len()];
        for k in its.iter().flat_map(|(_, cells)| cells) {
            is_leg[*k] = true;
        }
        Self {
            cells: its,
            shares,
            is_leg,
            are_apart,
            hindrance,
        }
    }
}

/// How far apart two legs are where they are nearest, in units. They always meet at the body.
fn gap(legs: [Leg; 2], cells: [&Vec<usize>; 2], grid: &Grid) -> f32 {
    let [one, other] = [0, 1].map(|leg| {
        let Leg { hip, foot, .. } = legs[leg];
        let at = cells[leg].iter().map(|&k| grid.center(k));
        Vec::from_iter(at.filter(|at| (*at - hip).length() > 0.3 * (foot - hip).length()))
    });
    let gaps = (one.iter()).flat_map(|at| other.iter().map(move |other| (*at - *other).length()));
    gaps.fold(f32::INFINITY, f32::min)
}

/// How much of each cell belongs to each of two legs, from 0 to 1. The cells that only one of them needs are given.
fn shared(
    legs: [Leg; 2],
    cells: [&Vec<usize>; 2],
    widths: [f32; 2],
    rig: &Rig,
    Shape { grid, is_in }: &Shape,
) -> [Vec<f32>; 2] {
    let away = |leg: usize, k: usize| from_leg(&legs[leg], grid.center(k));
    // The body belongs to the nearer leg.
    let nearer = |k: usize| usize::from(away(1, k) < away(0, k));
    let mut owners = Vec::from_iter((0..grid.len()).map(nearer));
    let mut is_leg = vec![false; grid.len()];
    for (leg, cells) in cells.iter().enumerate() {
        for k in *cells {
            (owners[*k], is_leg[*k]) = (leg, true);
        }
    }
    [0, 1].map(|leg| {
        let Leg { hip, ankle, foot } = legs[leg];
        // Both legs need the part that they come out of.
        let root = [
            hip,
            hip + (hip - ankle.unwrap_or(foot)).unit() * ABOVE * rig.girth,
        ];
        let reach = widths[leg] + 0.5 * grid.cell;
        let is_needed = |k: usize| {
            // The lines of legs side by side are as far from each other as the legs are wide. If one leg is in front of the
            // other, they are closer.
            let is_covered = away(0, k) + away(1, k) < CLOSE * (widths[0] + widths[1]);
            owners[k] == leg
                || is_leg[k] && is_covered && away(leg, k) < reach
                || from_line(grid.center(k), root) < reach
        };
        let share = |k: usize| is_in[k].then(|| f32::from(u8::from(is_needed(k))));
        grid.filled(is_in, &Vec::from_iter((0..grid.len()).map(share)))
    })
}

/// Toes that are farther away are only connected to the body through the leg.
fn add_toes(its: &mut [(Leg, Vec<usize>)], Shape { grid, is_in }: &Shape) {
    let mut rest = is_in.clone();
    for k in its.iter().flat_map(|(_, cells)| cells) {
        rest[*k] = false;
    }
    let (piece, sizes) = grid.pieces(&rest);
    for (leg, cells) in its {
        let mut are_toes = vec![false; sizes.len()];
        for next in cells.iter().flat_map(|&k| grid.around(k)) {
            if let Some(piece) = piece[next] {
                are_toes[piece] = true;
            }
        }
        for k in 0..grid.len() {
            let away = |from: Point| (grid.center(k) - from).length();
            if let Some(piece) = piece[k].filter(|_| away(leg.hip) < away(leg.foot)) {
                are_toes[piece] = false;
            }
        }
        cells.extend((0..grid.len()).filter(|&k| piece[k].is_some_and(|piece| are_toes[piece])));
    }
}

/// Divides the cells of two legs where the connection between their lines is narrowest, and if they touch along their
/// length, in the middle. Returns whether enough of each line can be seen beside the other leg.
///
/// This is a minimum cut, which has the size of the largest flow from one line to the other.
fn divide(cells: [&mut Vec<usize>; 2], legs: [Leg; 2], Shape { grid, is_in }: &Shape) -> bool {
    const FREE: u32 = u32::MAX;
    let away = |leg: usize, k: usize| from_leg(&legs[leg], grid.center(k)) / grid.cell;
    let mut is_open = vec![false; grid.len()];
    let all = Vec::from_iter(cells.iter().flat_map(|cells| cells.iter().copied()));
    all.iter().for_each(|k| is_open[*k] = true);
    let seeds = [0, 1].map(|leg| {
        let is_on_line =
            |k: &usize| away(leg, *k) < 0.75 && away(1 - leg, *k) > away(leg, *k) + 1.0;
        let mut seeds = Vec::from_iter(all.iter().copied().filter(is_on_line));
        seeds.sort_unstable();
        seeds.dedup();
        seeds
    });
    let is_apart = [0, 1].map(|leg| {
        let joints = [
            legs[leg].hip,
            legs[leg].ankle.unwrap_or(legs[leg].hip),
            legs[leg].foot,
        ];
        let length: f32 = joints
            .windows(2)
            .map(|ends| (ends[1] - ends[0]).length())
            .sum();
        seeds[leg].len() as f32 > LEAST_SEEN * length / grid.cell
    });

    // To the right, to the left, down and up
    let columns = grid.columns;
    let next = |k: usize, way: usize| match way {
        0 => (k % columns + 1 < columns).then_some(k + 1),
        1 => (!k.is_multiple_of(columns)).then(|| k - 1),
        2 => (k + columns < grid.len()).then_some(k + columns),
        _ => k.checked_sub(columns),
    };
    // How much can still flow from each cell in each way. Far from the middle, a cut costs more.
    let cost = |k: usize| 5.0 + (away(0, k) - away(1, k)).abs();
    let mut room = vec![[0_u32; 4]; grid.len()];
    for &k in &all {
        room[k] = [0, 1, 2, 3].map(|way| {
            let next = next(k, way).filter(|next| is_open[*next]);
            next.map_or(0, |next| (cost(k) + cost(next)) as u32)
        });
    }
    let mut is_end = vec![false; grid.len()];
    seeds[1].iter().for_each(|k| is_end[*k] = true);
    let from_first = loop {
        let mut came = vec![FREE; grid.len()];
        let mut open = VecDeque::from_iter(seeds[0].iter().copied());
        seeds[0].iter().for_each(|k| came[*k] = 4);
        let mut end = None;
        while let Some(k) = open.pop_front() {
            if is_end[k] {
                end = Some(k);
                break;
            }
            for (way, room) in room[k].iter().enumerate() {
                let to = next(k, way).filter(|to| *room > 0 && came[*to] == FREE);
                if let Some(to) = to {
                    came[to] = way as u32;
                    open.push_back(to);
                }
            }
        }
        let Some(end) = end else {
            break Vec::from_iter(came.iter().map(|way| *way != FREE));
        };
        // Back along the way, first to find the least room on it
        let path = std::iter::successors(Some((end, came[end] as usize)), |(k, way)| {
            let before = next(*k, way ^ 1)?;
            Some((before, came[before] as usize))
        });
        let steps = Vec::from_iter(path.take_while(|(_, way)| *way < 4));
        let before = |(k, way): (usize, usize)| next(k, way ^ 1).unwrap_or(k);
        let least = steps.iter().map(|step| room[before(*step)][step.1]);
        let least = least.min().unwrap_or(0);
        for &(k, way) in &steps {
            let from = before((k, way));
            room[from][way] -= least;
            room[k][way ^ 1] += least;
        }
    };
    // Pieces without a line belong to the nearest leg.
    let (piece, sizes) = grid.pieces(&is_open);
    let mut has_line = vec![false; sizes.len()];
    for piece in seeds.iter().flatten().filter_map(|k| piece[*k]) {
        has_line[piece] = true;
    }
    let is_first = |k: &usize| match piece[*k].is_some_and(|piece| has_line[piece]) {
        true => from_first[*k],
        false => away(0, *k) < away(1, *k),
    };
    let mut all = all;
    all.sort_unstable();
    all.dedup();
    let mut owners = vec![None; grid.len()];
    for k in all {
        owners[k] = Some(usize::from(!is_first(&k)));
    }
    // What isn't connected to the line of its leg is part of the other leg, or a feather.
    for leg in [0, 1] {
        let (piece, sizes) = grid.pieces(&Vec::from_iter(
            owners.iter().map(|owner| *owner == Some(leg)),
        ));
        let [mut has_line, mut is_at_other, mut is_at_body] =
            [false; 3].map(|no| vec![no; sizes.len()]);
        for (k, piece) in piece
            .iter()
            .enumerate()
            .filter_map(|(k, piece)| Some((k, (*piece)?)))
        {
            has_line[piece] |= away(leg, k) < 1.0;
            is_at_other[piece] |= grid.touching(k).any(|next| owners[next] == Some(1 - leg));
            is_at_body[piece] |= grid
                .touching(k)
                .any(|next| is_in[next] && owners[next].is_none());
        }
        for (owner, piece) in owners.iter_mut().zip(piece) {
            match piece.filter(|piece| !has_line[*piece]) {
                Some(piece) if is_at_other[piece] => *owner = Some(1 - leg),
                Some(piece) if is_at_body[piece] => *owner = None,
                _ => {}
            }
        }
    }
    for (leg, cells) in cells.into_iter().enumerate() {
        *cells = (0..grid.len())
            .filter(|k| owners[*k] == Some(leg))
            .collect();
    }
    is_apart == [true; 2]
}

impl Skin {
    /// Cuts the mesh between two legs, so that each has triangles of its own, and nothing is stretched between them when they
    /// pass each other.
    pub(crate) fn part_legs(&mut self, legs: &Legs, Shape { grid, is_in }: &Shape) {
        let [one, other] = self.rig.legs[..] else {
            return;
        };
        let share = |w: &Weights, leg: usize| w.ankles[leg] + w.feet[leg];
        let owners = Vec::from_iter(self.weights.iter().map(|w| {
            let nearest = usize::from(share(w, 1) > share(w, 0));
            (share(w, nearest) > LITTLE).then_some(nearest)
        }));
        let layers = [0, 1].map(|leg| if self.is_behind(leg) { 1 } else { 2 });
        let mut parts = [const { Vec::new() }; 3];
        // The vertices of a leg that belong to the other one.
        let mut copies = BTreeMap::new();
        for triangle in std::mem::take(&mut self.triangles) {
            let owner = triangle.map(|k| owners[k as usize]);
            let rest = triangle.map(|k| self.rest[k as usize]);
            let at = |[a, b, c]: [f32; 3]| rest[0] * a + rest[1] * b + rest[2] * c;
            let cells = corners().map(|p| grid.cell_at(at(p)).filter(|cell| is_in[*cell]));
            let has_leg = cells.iter().flatten().any(|cell| legs.is_leg[*cell]);
            let has_body = cells.iter().flatten().any(|cell| !legs.is_leg[*cell]);
            if owner == [None; 3] || has_body && !has_leg {
                parts[0].push(triangle);
                continue;
            }
            let shows = |leg: usize| {
                let mut cells = cells.iter().flatten();
                cells.any(|cell| legs.is_leg[*cell] && legs.shares[leg][*cell] >= 0.5)
            };
            if legs.are_apart && shows(0) && shows(1) {
                parts[layers[0]].push(triangle);
                continue;
            }
            let seen =
                [0, 1].map(|leg| corners().map(|p| grid.at(&legs.shares[leg], at(p)) >= 0.5));
            for leg in [0, 1] {
                let is_whole = seen[leg].iter().all(|is_seen| *is_seen);
                let is_needed = owner.contains(&Some(leg))
                    || seen[1 - leg].iter().any(|is_seen| !is_seen)
                    || shows(leg);
                if !is_needed || !seen[leg].contains(&true) {
                    continue;
                }
                let own = triangle.map(|k| {
                    // Where the legs are close, its weights have a little of both.
                    let is_pure = match legs.are_apart {
                        true => owners[k as usize] == Some(leg),
                        false => share(&self.weights[k as usize], 1 - leg) <= LITTLE,
                    };
                    if owners[k as usize].is_none() || is_pure {
                        return k;
                    }
                    *copies.entry((k, leg)).or_insert_with(|| {
                        let at = self.rest[k as usize];
                        let leg_ = [one, other][leg];
                        let mut weights = self.weights[k as usize];
                        let [carried, ankle, foot] = match grid.cell_at(at) {
                            Some(cell) if is_in[cell] && !legs.is_leg[cell] => {
                                let [ankle, foot] = [weights.ankles[leg], weights.feet[leg]];
                                [1.0 - ankle - foot, ankle, foot]
                            }
                            _ => shares_of(leg_, at),
                        };
                        (weights.ankles, weights.feet) = ([0.0; 2], [0.0; 2]);
                        (weights.ankles[leg], weights.feet[leg]) = (ankle, foot);
                        if leg_.ankle.is_some() {
                            weights.carried = carried;
                        }
                        self.rest.push(at);
                        self.weights.push(weights);
                        self.rest.len() as u32 - 1
                    })
                });
                let part = &mut parts[layers[leg]];
                match is_whole {
                    true => part.push(own),
                    false => self.clip(own, |p| grid.at(&legs.shares[leg], p) - 0.5, part),
                }
            }
        }
        self.parts = parts.each_ref().map(Vec::len);
        self.triangles = parts.concat();
    }

    /// Adds what is left of a triangle where a function is above 0. The new vertices lie on the triangle, also when it moves,
    /// because what they follow is a mean of what its corners follow.
    fn clip(&mut self, triangle: [u32; 3], value: impl Fn(Point) -> f32, part: &mut Vec<[u32; 3]>) {
        let corners = corners();
        let corner = |row: usize, k: usize| row * (row + 1) / 2 + k;
        let up = (0..PIECES).flat_map(|row| (0..=row).map(move |k| (row, k)));
        let up = up.map(|(row, k)| [corner(row, k), corner(row + 1, k), corner(row + 1, k + 1)]);
        let down = (1..PIECES).flat_map(|row| (0..row).map(move |k| (row, k)));
        let down =
            down.map(|(row, k)| [corner(row, k), corner(row + 1, k + 1), corner(row, k + 1)]);
        let [a, b, c] = triangle.map(|k| (self.rest[k as usize], self.weights[k as usize]));
        let place = |[x, y, z]: [f32; 3]| a.0 * x + b.0 * y + c.0 * z;
        let values = corners.map(|p| value(place(p)));
        // Each vertex once: on a line between two of the corners, or on one of them
        let mut known = BTreeMap::new();
        for piece in up.chain(down) {
            let mut ends = Vec::new();
            for (from, to) in [(0, 1), (1, 2), (2, 0)].map(|(k, next)| (piece[k], piece[next])) {
                if values[from] > 0.0 {
                    ends.push((from, from));
                }
                if (values[from] > 0.0) != (values[to] > 0.0) {
                    ends.push((from.min(to), from.max(to)));
                }
            }
            let ends = Vec::from_iter(ends.into_iter().map(|(from, to)| {
                *known.entry((from, to)).or_insert_with(|| {
                    let along = match from == to {
                        true => 0.0,
                        false => values[from] / (values[from] - values[to]),
                    };
                    let p = [0, 1, 2]
                        .map(|k| corners[from][k] + (corners[to][k] - corners[from][k]) * along);
                    self.rest.push(place(p));
                    self.weights.push(Weights::mean([&a.1, &b.1, &c.1], p));
                    self.rest.len() as u32 - 1
                })
            }));
            for pair in ends.windows(2).skip(1) {
                part.push([ends[0], pair[0], pair[1]]);
            }
        }
    }
}

/// Places in a triangle, from its first corner down to the two others: the shares of its corners.
fn corners() -> [[f32; 3]; (PIECES + 1) * (PIECES + 2) / 2] {
    let rows = (0..=PIECES).flat_map(|row| (0..=row).map(move |k| (row, k)));
    let mut rows =
        rows.map(|(row, k)| [PIECES - row, row - k, k].map(|share| share as f32 / PIECES as f32));
    std::array::from_fn(|_| rows.next().unwrap_or_default())
}
