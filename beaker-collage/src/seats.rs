//! Deciding which bird gets which place.

use crate::bird::Bird;
use crate::geometry::Dice;

/// Attempts per place to exchange two birds so that neighbors differ more in color.
const EXCHANGES: usize = 80;
/// What it costs if neighbors have the same color, and the difference (the sum over red, green and
/// blue) at which it costs half. In the units of `seat`, where missing by 20 degrees costs 20.
const SAME_COLOR: f32 = 37.0;
const HALF: f32 = 40.0;
/// Square degrees per unit of cost.
const DEGREES: f32 = 0.05;

/// Gives each place to a bird, so that the sum of `cost[place][bird]` is small and neighbors have
/// different colors. Returns the bird for each place. There must be as many birds as places.
///
/// The costs are in square degrees, such as [`Aiming::misfit`](crate::aim::Aiming::misfit), to which a
/// layout can add its own. `neighbors` lists the places next to each place.
pub fn seat(
    cost: &[Vec<f32>],
    birds: &[&Bird],
    neighbors: &[Vec<usize>],
    dice: &mut Dice,
) -> Vec<usize> {
    let mut seats = assign(cost);
    exchange(&mut seats, cost, birds, neighbors, dice);
    seats
}

/// Exchanges birds where that lowers the cost. Starts from the present seats, which keep most birds.
pub fn exchange(
    seats: &mut [usize],
    cost: &[Vec<f32>],
    birds: &[&Bird],
    neighbors: &[Vec<usize>],
    dice: &mut Dice,
) {
    let like = |a: usize, b: usize| {
        let pairs = birds[a].color.iter().zip(&birds[b].color);
        SAME_COLOR * HALF / (HALF + pairs.map(|(a, b)| (a - b).abs()).sum::<f32>())
    };
    let cost_at = |seats: &[usize], place: usize| {
        let bird = seats[place];
        let nearby = neighbors[place]
            .iter()
            .map(|&other| like(bird, seats[other]));
        cost[place][bird] * DEGREES + nearby.sum::<f32>()
    };
    for _ in 0..EXCHANGES * seats.len() {
        let (a, b) = (dice.below(seats.len()), dice.below(seats.len()));
        let before = cost_at(seats, a) + cost_at(seats, b);
        seats.swap(a, b);
        if cost_at(seats, a) + cost_at(seats, b) > before - 1e-3 {
            seats.swap(a, b);
        }
    }
}

/// The assignment with the least total cost: for each row of `cost` its column (the Hungarian method,
/// in cubic time). No row may be longer than another, and there must be at least as many columns as
/// rows.
pub fn assign(cost: &[Vec<f32>]) -> Vec<usize> {
    let rows = cost.len();
    let columns = cost.first().map_or(0, Vec::len);
    // Rows and columns are counted from 1, and 0 stands for none.
    let mut row_price = vec![0.0_f64; rows + 1];
    let mut column_price = vec![0.0_f64; columns + 1];
    let mut row_of = vec![0; columns + 1];
    for row in 1..=rows {
        // Finds the cheapest way to give the new row a column, which may move other rows.
        row_of[0] = row;
        let mut least = vec![f64::INFINITY; columns + 1];
        let mut came_from = vec![0; columns + 1];
        let mut is_done = vec![false; columns + 1];
        let mut column = 0;
        while row_of[column] != 0 {
            is_done[column] = true;
            let current = row_of[column];
            let (mut next, mut step) = (0, f64::INFINITY);
            for k in (1..=columns).filter(|&k| !is_done[k]) {
                let price = row_price[current] + column_price[k];
                let excess = f64::from(cost[current - 1][k - 1]) - price;
                if excess < least[k] {
                    (least[k], came_from[k]) = (excess, column);
                }
                if least[k] < step {
                    (step, next) = (least[k], k);
                }
            }
            for k in 0..=columns {
                if is_done[k] {
                    row_price[row_of[k]] += step;
                    column_price[k] -= step;
                } else {
                    least[k] -= step;
                }
            }
            column = next;
        }
        while column != 0 {
            row_of[column] = row_of[came_from[column]];
            column = came_from[column];
        }
    }
    let mut seats = vec![0; rows];
    for (column, row) in row_of.iter().enumerate().skip(1) {
        if *row != 0 {
            seats[row - 1] = column - 1;
        }
    }
    seats
}

#[cfg(test)]
mod tests {
    use super::*;

    fn total(cost: &[Vec<f32>], seats: &[usize]) -> f32 {
        seats
            .iter()
            .enumerate()
            .map(|(k, &seat)| cost[k][seat])
            .sum()
    }

    /// Every way to give the rows different columns.
    fn least(cost: &[Vec<f32>], taken: &mut Vec<usize>) -> f32 {
        let Some(row) = cost.get(taken.len()) else {
            return total(cost, taken);
        };
        let mut best = f32::INFINITY;
        for column in 0..row.len() {
            if !taken.contains(&column) {
                taken.push(column);
                best = best.min(least(cost, taken));
                taken.pop();
            }
        }
        best
    }

    #[test]
    fn no_assignment_is_cheaper() {
        let mut dice = Dice::new(1);
        for (rows, columns) in [(1, 1), (3, 3), (5, 5), (4, 6)] {
            for _ in 0..20 {
                let row = |_| (0..columns).map(|_| dice.between(0.0, 9.0)).collect();
                let cost = Vec::from_iter((0..rows).map(row));
                let seats = assign(&cost);
                assert!((total(&cost, &seats) - least(&cost, &mut Vec::new())).abs() < 1e-3);
            }
        }
        assert!(assign(&[]).is_empty());
    }
}
