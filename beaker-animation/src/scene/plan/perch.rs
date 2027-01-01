//! Birds that sit, and the wires on which they do.

use beaker_collage::geometry::Point;
use beaker_collage::Perch;

use super::{Planner, Player, Why, TOGETHER};
use crate::pace::{Side, Way, TURNS};
use crate::reason::{Reason, Source};
use crate::scene::route::{Route, Sit};
use crate::scene::View;

impl Planner<'_> {
    /// Birds on wires, in random order and with random gaps.
    pub fn perch(&mut self, players: &[&Player], has_others: bool) -> Vec<Perch> {
        if players.is_empty() {
            return Vec::new();
        }
        let Point { x: across, y: down } = self.canvas;
        let lowest = if has_others { self.clear } else { down };
        let (room, most) = match self.sky {
            Some(sky) => (lowest.min(sky), if has_others { 2 } else { 4 }),
            None => (lowest, 1),
        };
        let mut order = self.shuffled(players.len());
        // Nobody sits above a bird that flies away.
        let leaves = |k: &usize| Some(players[*k].bird) == self.leaves;
        if let Some(k) = order.iter().position(leaves) {
            order.swap(0, k);
        }
        let on_wire = |number: usize, count: usize| {
            let own = order.iter().skip(number).step_by(count);
            Vec::from_iter(own.map(|k| players[*k]))
        };
        // How far the birds of each wire reach above and below it.
        let rows = |count: usize| {
            let row = |number: usize| {
                let own = on_wire(number, count);
                let reach = |far: fn(&Player) -> f32| {
                    let far = own.iter().map(|player| far(player) * player.size);
                    far.fold(0.0, f32::max) + 0.03 * down
                };
                let high = reach(|player| player.base().y - player.bounds.top);
                let low = reach(|player| player.bounds.bottom - player.base().y);
                [high, low]
            };
            Vec::from_iter((0..count).map(row))
        };
        let wide = |player: &Player| player.bounds.size().x * player.size;
        let all = players.iter().map(|player| wide(player)).sum::<f32>();
        let count = ((all / (0.62 * across)).ceil() as usize).max(players.len().div_ceil(TOGETHER));
        let count = count.clamp(1, most);
        // Birds can be a little smaller for another wire, but not much.
        let high = |count: usize| rows(count).as_flattened().iter().sum::<f32>();
        let count = (1..=count)
            .rev()
            .find(|count| room / high(*count) > 0.75)
            .unwrap_or(1);
        let less = (room / high(count)).min(1.0);
        // Above others, the wires are in the upper part of the air.
        let margin = (room - less * high(count)) / (count + 1 + usize::from(has_others)) as f32;
        let margin = if self.sky.is_some() { margin } else { 0.0 };

        let mut perches = Vec::new();
        let mut top = margin;
        for (number, [high, low]) in rows(count).into_iter().enumerate() {
            let y = top + less * high;
            top = y + less * low + margin;
            let sag = self.dice.between(0.012, 0.025) * down;
            let tilt = self.dice.between(-0.015, 0.015) * down;
            let perch = Perch::wire([
                Point::new(0.0, y - tilt),
                Point::new(across / 2.0, y + 2.0 * sag),
                Point::new(across, y + tilt),
            ]);
            let so = if count == 1 {
                "Sits on the wire"
            } else {
                "Sits on a wire"
            };
            let why = Why::new(Way::Sit, "Sits", so);
            let mut own = on_wire(number, count);
            let first = self.dice.below(own.len());
            own.rotate_left(first);
            own.sort_by_key(|player| match player.wish.side {
                Some(Side::Left) => 0,
                None => 1,
                Some(Side::Right) => 2,
            });
            self.line_up(&own, players.len(), less, &perch, why);
            perches.push(perch);
        }
        perches
    }

    /// The birds of one perch, side by side. `all` counts those of all perches.
    fn line_up(&mut self, own: &[&Player], all: usize, less: f32, perch: &Perch, mut why: Why) {
        /// How much larger the gap is between birds on one side and the others.
        const APART: f32 = 5.0;
        let long = perch.length();
        // Where each bird looks, when it turns around, and how far it reaches to both sides of its feet.
        let turns = self.times(own, TURNS, 0, 0.0, |player| player.view != View::Front);
        let seats = own
            .iter()
            .zip(turns)
            .enumerate()
            .map(|(k, (player, turns))| {
                let looks_right = player.looks_right();
                let goes_right = match self.dice.roll() < 0.75 {
                    true => 2 * k + 1 < own.len(),
                    false => looks_right,
                };
                let foot = player.base().x;
                let mut sides = [foot - player.bounds.left, player.bounds.right - foot];
                if goes_right != looks_right {
                    sides.reverse();
                }
                if !turns.is_empty() {
                    sides = [sides[0].max(sides[1]); 2];
                }
                (goes_right, turns, sides.map(|side| side * player.size))
            });
        let seats = Vec::from_iter(seats);
        let used = seats
            .iter()
            .map(|(.., [left, right])| left + right)
            .sum::<f32>();
        // Too many birds on one wire get smaller.
        let less = (0.86 * long / used).min(less);
        let mut shares = Vec::from_iter((0..=own.len()).map(|_| self.dice.between(0.5, 1.0)));
        // Those that somebody wants on one side are apart from the others.
        for (side, is_left) in [(Side::Left, true), (Side::Right, false)] {
            let count = own
                .iter()
                .filter(|player| player.wish.side == Some(side))
                .count();
            if count > 0 {
                shares[if is_left { count } else { own.len() - count }] *= APART;
            }
        }
        let gap = (long - less * used).max(0.0) / shares.iter().sum::<f32>();
        if less < 0.97 {
            let so = format!("Drawn {:.0}% smaller", 100.0 * (1.0 - less));
            let known = match all {
                1 => "Little room above the others".into(),
                _ => format!("{all} birds share the wires"),
            };
            why = why.with(Reason::new(known, Source::Stage, so));
        }
        let mut along = 0.0;
        for ((player, share), (goes_right, turns, [left, right])) in
            own.iter().zip(&shares).zip(seats)
        {
            along += gap * share + less * left;
            let own = Player {
                size: less * player.size,
                ..(*player).clone()
            };
            let route = Route::Sit(Sit {
                at: perch.at(along),
                goes_right,
                turns,
                near: 1.0,
            });
            self.add(&[&own], true, why.clone(), |_, _| vec![route.clone()]);
            along += less * right;
        }
    }
}
