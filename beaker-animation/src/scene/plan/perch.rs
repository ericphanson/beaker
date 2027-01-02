//! Birds that sit: on something in the picture, such as a fence, or else on wires in the sky.
//!
//! In pictures by people who have watched birds, they rarely sit at even distances. Two or three are close together, then there is a
//! gap, and somewhere one sits alone. So birds come in groups here, and all distances are random. The only rules are what anybody
//! would see as a mistake otherwise: the feet are on the thing, and nobody is in front of somebody's head.

use std::cmp::Ordering;

use beaker_collage::bough;
use beaker_collage::geometry::{Dice, Point};
use beaker_collage::perch::Kind;
use beaker_collage::reason::{capitalized, number, Reason, Source};
use beaker_collage::traits::{Flight, Life};
use beaker_collage::Perch;

use super::room::LEAST;
use super::{Planner, Player, Why, LEFT_OUT, TOGETHER};
use crate::dice::{shuffle, For};
use crate::pace::{Side, Way, TURNS};
use crate::scene::habit::Role;
use crate::scene::route::{Route, Sit};
use crate::scene::stage::name_of;
use crate::scene::{Plant, View};

/// The largest group of birds that sit close together.
const GROUP: usize = 4;
/// How likely a bird joins another one that it belongs to, and any other one.
const JOINS: [f32; 2] = [0.8, 0.28];
/// The distance between two birds of a group, and the least distance between two groups, in widths of a bird.
const CLOSE: [f32; 2] = [0.02, 0.32];
const APART: f32 = 1.5;
/// Birds stay this far away from the sides of the canvas, as a part of its width.
pub(super) const MARGIN: f32 = 0.045;

/// How likely a bird that stands on the ground in its photo is on something in the picture instead, if others are there.
const UP: f32 = 0.18;

/// A bird with the place that it needs.
#[derive(Clone)]
struct Seat<'a, 'b> {
    player: &'a Player<'b>,
    goes_right: bool,
    /// How far it reaches to the left and to the right of its feet at its full size.
    reach: [f32; 2],
}

/// Where a bird sits: on which perch, how far from its left end, and where it looks.
#[derive(Clone, Copy)]
pub(super) struct Place {
    pub perch: usize,
    pub along: f32,
    pub goes_right: bool,
}

/// Birds that sit close together, from left to right.
type Group<'a, 'b> = Vec<&'a Player<'b>>;

/// Perches with the groups on each of them.
struct Rows<'a, 'b> {
    groups: Vec<Vec<Group<'a, 'b>>>,
    perches: Vec<Perch>,
    /// How much smaller the birds have to be at least, for another reason than their neighbors.
    less: f32,
}

impl Seat<'_, '_> {
    fn wide(&self) -> f32 {
        self.reach[0] + self.reach[1]
    }
}

/// Measures a perch so that a bird needs as much of it at the far end as at the near one, where it is larger: all distances are
/// those at which birds have their full size.
pub(super) struct Ruler {
    length: f32,
    /// How large birds are at the left and at the right end, compared with their full size.
    ends: [f32; 2],
}

impl Ruler {
    /// How large birds are so far from the left end.
    pub fn near(&self, along: f32) -> f32 {
        let [left, right] = self.ends;
        let part = match self.length {
            0.0 => 0.5,
            length => (along / length).clamp(0.0, 1.0),
        };
        left + (right - left) * part
    }

    /// How much the size changes with each pixel, or `None` if it hardly does.
    fn slope(&self) -> Option<f32> {
        let [left, right] = self.ends;
        let is_flat = self.length == 0.0 || (right - left).abs() < 0.01 * left;
        (!is_flat).then_some((right - left) / self.length)
    }

    fn full(&self) -> f32 {
        match self.slope() {
            Some(slope) => libm::logf(self.ends[1] / self.ends[0]) / slope,
            None => self.length / self.ends[0],
        }
    }

    /// How far from the left end this distance is.
    fn along(&self, distance: f32) -> f32 {
        match self.slope() {
            Some(slope) => self.ends[0] * (libm::expf(distance * slope) - 1.0) / slope,
            None => distance * self.ends[0],
        }
    }
}

impl Planner {
    /// Some birds that stand on the ground in their photos are on a wall or on something else: if there is no ground in the picture, if
    /// somebody wants it, and now and then by chance, but not most of them.
    pub fn go_up(&mut self, players: &mut [Player]) {
        let walkers = players.iter().filter(|player| player.role == Role::Walk);
        let mut left = walkers.count() / 3;
        for player in players
            .iter_mut()
            .filter(|player| player.role == Role::Walk)
        {
            if player.on().is_some() || !player.can_go_up(self.in_picture()) {
                player.wish.way = player.wish.way.filter(|way| *way != Way::Sit);
                continue;
            }
            let (known, from, why) = match (self.ground, player.wish.way) {
                (None, _) => {
                    player.ways.clear();
                    let why = "the background has no ground";
                    ("No ground in the background", Source::Stage, why)
                }
                (_, Some(Way::Sit)) => ("Your choice", Source::Person, "you chose it"),
                (_, None)
                    if player.was_up() || left > 0 && player.own.dice(For::Up).roll() < UP =>
                {
                    left = left.saturating_sub(1);
                    let why = "birds are in such places now and then";
                    ("Chance", Source::Chance, why)
                }
                _ => {
                    player.ways.push(Way::Sit);
                    continue;
                }
            };
            player.ways.insert(0, Way::Sit);
            player.role = Role::Perch;
            player.is_up = true;
            let so = "Is not on the ground, as in your photo";
            player
                .reasons
                .push(Reason::new(known, from, so).because(why));
        }
    }

    /// The plant to which this perch belongs, if it isn't in the picture.
    pub fn plant_of(&self, perch: usize) -> Option<&Plant> {
        self.plants
            .iter()
            .find(|plant| plant.twigs.contains(&perch))
    }

    /// How many birds have room on the plants. The others sit on something in the picture.
    fn room_on_plants(&self) -> usize {
        let planted = Vec::from_iter(self.plants.iter().map(|plant| plant.planted));
        bough::room(&planted)
    }

    /// The size of birds on the plants, or `None` if nobody sits there.
    pub fn size_on_plants(&self, players: &[Player]) -> Option<f32> {
        let sitting = players.iter().filter(|player| player.role == Role::Perch);
        let count = sitting.count().min(self.room_on_plants());
        let planted = Vec::from_iter(self.plants.iter().map(|plant| plant.planted));
        (count > 0).then(|| bough::size(&planted, count, self.canvas))
    }

    /// Takes away the birds for which there is no room on the plants, if there is nothing else on which they can sit. The bird
    /// that leaves stays there, as those that somebody wants.
    pub fn make_room(&self, players: &mut Vec<Player>) -> Vec<(usize, Reason)> {
        let has_others = self
            .plants
            .first()
            .is_none_or(|plant| plant.twigs.start > 0);
        if has_others {
            return Vec::new();
        }
        let is_first = |player: &Player| player.is_wanted || self.times_away(player.bird).is_some();
        let sitting = |player: &&Player| player.role == Role::Perch;
        let first = players
            .iter()
            .filter(sitting)
            .filter(|player| is_first(player));
        let mut room = self.room_on_plants().saturating_sub(first.count());
        let mut left_out = Vec::new();
        players.retain(|player| {
            if player.role != Role::Perch || is_first(player) {
                return true;
            }
            if room > 0 {
                room -= 1;
                return true;
            }
            let why = Reason::new("No room on the plants", Source::Stage, LEFT_OUT);
            left_out.push((
                player.bird,
                why.because("there is no room for more birds on the plants"),
            ));
            false
        });
        left_out
    }

    /// Takes away the plants on which no bird would sit. Alone, they look forgotten.
    pub fn thin_out(&mut self, players: &[Player]) {
        let sitting = players.iter().filter(|player| player.role == Role::Perch);
        let count = sitting.count();
        if let Some(plant) = self.plants.get(count) {
            // Their twigs are the last ones.
            self.places.truncate(plant.twigs.start);
            self.plants.truncate(count);
        }
    }

    /// Birds on the plants in front, as in a collage on a branch.
    fn sit_on_plants(&mut self, players: &[&Player], places: &[Perch]) {
        let planted = Vec::from_iter(self.plants.iter().map(|plant| plant.planted));
        let birds = players.iter().map(|player| player.photo);
        let sizes = players.iter().map(|player| player.size);
        let seed = self.all.dice(For::Perch).seed();
        let seats = bough::seats(
            birds.collect(),
            sizes.collect(),
            &planted,
            self.canvas,
            seed,
        );
        // Birds turn around where they have room for it.
        let bounds = |seat: &bough::Seat| seat.place.bounds(players[seat.place.bird].photo);
        let can_turn = seats.iter().filter(|seat| {
            let own = bounds(seat);
            let far = (seat.at.x - own.left).max(own.right - seat.at.x);
            let mut others = seats
                .iter()
                .filter(|other| other.place.bird != seat.place.bird);
            others.all(|other| {
                let other = bounds(other);
                let is_beside = other.right < seat.at.x - far || seat.at.x + far < other.left;
                is_beside || other.bottom < own.top || own.bottom < other.top
            })
        });
        let can_turn = Vec::from_iter(can_turn.map(|seat| players[seat.place.bird].bird));
        let sitting = Vec::from_iter(seats.iter().map(|seat| players[seat.place.bird]));
        let turns = self.times(&sitting, TURNS, 0, 0.0, |player| {
            can_turn.contains(&player.bird) && player.view != View::Front
        });
        let first = self.plants.first().map_or(0, |plant| plant.twigs.start);
        for ((seat, player), turns) in seats.into_iter().zip(sitting).zip(turns) {
            let perch = first + seat.twig;
            let mut why = self.why_sits(places, perch);
            // The feet that the rig has are at the same point as in a collage.
            let at = seat.place.frame().to_bird(seat.at);
            let mut off = (player.base() - at) * seat.place.size;
            if seat.place.is_mirrored {
                off.x = -off.x;
            }
            let less = seat.place.size / player.size;
            if less < 0.97 {
                let known = format!(
                    "{} birds have little room",
                    capitalized(&number(players.len()))
                );
                let so = format!("Drawn {:.0}% smaller", 100.0 * (1.0 - less));
                why = why.with(Reason::new(known, Source::Stage, so));
            }
            let own = Player {
                size: player.exact.unwrap_or(seat.place.size),
                perch: Some(perch),
                is_flat: places[perch].kind.is_broad(),
                ..player.clone()
            };
            let route = Route::Sit(Sit {
                at: seat.at + off,
                goes_right: player.looks_right() != seat.place.is_mirrored,
                turns,
                near: 1.0,
            });
            self.add_there(&own, why.of(&own), &route);
            self.smaller = self.smaller.min(less);
        }
    }

    /// Gives birds that sit their places. If others sit there already, they keep theirs. Otherwise, it is the best of some random
    /// arrangements, in which the birds are easy to see and don't cover those that are in the picture.
    pub fn perch(&mut self, players: &[&Player], has_others: bool) {
        /// So many arrangements are compared, unless one of them is perfect.
        const TRIES: usize = 40;
        if players.is_empty() {
            return;
        }
        if !self.perches.is_empty() {
            for player in players {
                self.sit_beside(player, has_others);
            }
            return;
        }
        let sit = |players: &[&Player]| -> (f32, Self) {
            let mut planner = self.clone();
            planner.sit(players, has_others);
            let new = &planner.tracks[self.tracks.len()..];
            let cost = new.iter().map(|track| self.cost(track, true)).sum();
            (cost, planner)
        };
        let (mut least, mut best) = sit(players);
        let (count, size) = (best.tracks.len(), 0.999 * best.smaller);
        for k in 1..TRIES {
            if least == 0.0 {
                break;
            }
            let others = players.iter().map(|player| Player {
                own: player.own.again(k),
                ..(*player).clone()
            });
            let others = Vec::from_iter(others);
            let (cost, planner) = sit(&Vec::from_iter(&others));
            // Nobody is left out or drawn smaller for a better place.
            if cost < least && planner.tracks.len() >= count && planner.smaller >= size {
                (least, best) = (cost, planner);
            }
        }
        *self = best;
    }

    /// One random arrangement of the birds that sit.
    fn sit(&mut self, players: &[&Player], has_others: bool) {
        if self.plants.is_empty() {
            let rows = self.rows(players, has_others);
            self.places.clear();
            self.line_up(&rows);
            self.perches = rows.perches;
            return;
        }
        let (first, others) = self.split(players);
        let rows = (!others.is_empty()).then(|| self.rows(&others, has_others));
        let places = std::mem::take(&mut self.places);
        self.sit_on_plants(&first, &places);
        rows.iter().for_each(|rows| self.line_up(rows));
        self.perches = places;
    }

    /// Those that are on the plants in front, as many as have room there, and the others, which sit on something in the picture.
    fn split<'a, 'b>(
        &self,
        players: &[&'a Player<'b>],
    ) -> (Vec<&'a Player<'b>>, Vec<&'a Player<'b>>) {
        let mut first = players.to_vec();
        let Some(plant) = self.plants.first() else {
            return (Vec::new(), first);
        };
        first.sort_by_key(|player| !player.is_wanted);
        let most = match plant.twigs.start {
            0 => first.len(),
            _ => self.room_on_plants().min(first.len()),
        };
        let others = first.split_off(most);
        (first, others)
    }

    /// Who sits where in the picture, or on which wire, if these birds are all that do.
    fn rows<'a, 'b>(&self, players: &[&'a Player<'b>], has_others: bool) -> Rows<'a, 'b> {
        let groups = self.groups(players);
        let in_picture = match self.plants.first() {
            Some(plant) => &self.places[..plant.twigs.start],
            None => &self.places,
        };
        if in_picture.is_empty() {
            return self.string_wires(groups, players.len(), has_others);
        }
        Rows {
            groups: self.share_places(groups, in_picture),
            perches: in_picture.to_vec(),
            less: 1.0,
        }
    }

    /// Why a bird sits on one of these, which has this number.
    pub fn why_sits(&self, perches: &[Perch], number: usize) -> Why {
        if let Some(plant) = self.plant_of(number) {
            let name = plant.planted.decoration.name();
            let known = format!("{} in front", capitalized(name));
            return Why::new(Way::Sit, "Sits", format!("Sits on the {name}")).with(Reason::new(
                known,
                Source::Stage,
                "Sits on it",
            ));
        }
        let perch = &perches[number];
        let name = perch.called();
        let others = perches.iter().filter(|other| other.called() == name);
        let so = match others.count() {
            1 => format!("Sits on the {name}"),
            _ => format!("Sits on a {name}"),
        };
        let why = Why::new(Way::Sit, "Sits", so);
        if perch.is_drawn {
            return why;
        }
        let known = format!("{} in the background", capitalized(name));
        why.with(Reason::new(known, Source::Stage, "Sits on it"))
    }

    /// Birds of one species or from one photo are often together, and others sometimes.
    fn groups<'a, 'b>(&self, players: &[&'a Player<'b>]) -> Vec<Group<'a, 'b>> {
        let photo = |player: &Player| self.choice.shots.get(player.bird).map(|shot| shot.photo);
        let belongs = |a: &Player, b: &Player| {
            let same_species = a.habit.name().is_some() && a.habit.name() == b.habit.name();
            same_species || photo(a).is_some() && photo(a) == photo(b)
        };
        let mut players = players.to_vec();
        shuffle(&mut players, For::Group, |player| player.own);
        let mut groups: Vec<Group> = Vec::new();
        for player in players {
            let joins = |group: &Group| {
                if group.len() >= GROUP || group[0].wish.side != player.wish.side {
                    return false;
                }
                let [same, other] = JOINS;
                let is_same = group.iter().any(|one| belongs(one, player));
                // Three are less likely than two.
                let chance = if is_same { same } else { other } / (group.len() as f32).sqrt();
                let mut dice = player.own.with(group[0].own).dice(For::Group);
                dice.roll() < chance
            };
            match groups.iter().position(joins) {
                Some(group) => groups[group].push(player),
                None => groups.push(vec![player]),
            }
        }
        groups
    }

    /// Distributes the groups over the places. The more room there is, the more likely it is that a group goes there.
    fn share_places<'a, 'b>(
        &self,
        mut groups: Vec<Group<'a, 'b>>,
        places: &[Perch],
    ) -> Vec<Vec<Group<'a, 'b>>> {
        let full = Vec::from_iter(places.iter().map(|perch| self.ruler(perch).full()));
        let wide = |group: &Group| group.iter().map(|player| player.wide()).sum::<f32>();
        let mut rows = vec![Vec::new(); places.len()];
        while let Some(mut group) = groups.pop() {
            let holds = |k: &usize| group.iter().all(|player| player.fits(&places[*k]));
            let hold = Vec::from_iter((0..places.len()).filter(holds));
            let split = |group: Group<'a, 'b>| group.into_iter().map(|player| vec![player]);
            if hold.is_empty() && group.len() > 1 {
                groups.extend(split(group));
                continue;
            }
            // In widths of a bird whose size is 1.
            let free = |k: usize| match places[k].is_point() {
                _ if !hold.contains(&k) => 0.0,
                // There is room for one bird.
                true if rows[k].is_empty() => 1.5 * wide(&group),
                true => 0.0,
                false => {
                    let used = rows[k].iter().map(wide).sum::<f32>();
                    (full[k] - 1.5 * used).max(0.0)
                }
            };
            let free = Vec::from_iter((0..places.len()).map(free));
            let fits = |k: &usize| free[*k] > 1.2 * wide(&group);
            let can = Vec::from_iter((0..places.len()).filter(fits));
            if can.is_empty() && group.len() > 1 && self.sizes.meter.is_some() {
                // They aren't made smaller to be together.
                groups.extend(split(group));
                continue;
            }
            let most = |a: &usize, b: &usize| free[*a].total_cmp(&free[*b]);
            let place = match can.is_empty() {
                true => (hold.iter().copied())
                    .filter(|k| !places[*k].is_point())
                    .max_by(most),
                false => {
                    let roll = group[0].own.dice(For::Perch).roll();
                    let mut left = roll * can.iter().map(|k| free[*k]).sum::<f32>();
                    let is_it = |k: &&usize| {
                        left -= free[**k];
                        left <= 0.0
                    };
                    can.iter().find(is_it).or(can.last()).copied()
                }
            };
            let Some(place) = place else {
                continue;
            };
            if places[place].is_point() && group.len() > 1 {
                groups.push(group.split_off(1));
            }
            rows[place].push(group);
        }
        rows
    }

    /// Wires across the picture, one above the other, with the birds on them.
    fn string_wires<'a, 'b>(
        &self,
        mut groups: Vec<Group<'a, 'b>>,
        all: usize,
        has_others: bool,
    ) -> Rows<'a, 'b> {
        let Point { x: across, y: down } = self.canvas;
        let lowest = if has_others { self.clear } else { down };
        let (room, most) = (lowest.min(self.wires), if has_others { 2 } else { 4 });
        // Nobody sits above a bird that flies away.
        let leaves = |group: &Group| group.iter().any(|one| self.times_away(one.bird).is_some());
        if let Some(k) = groups.iter().position(leaves) {
            groups.swap(0, k);
        }
        let wide = |group: &Group| group.iter().map(|player| player.wide()).sum::<f32>();
        // Each group goes to the wire with the fewest birds.
        let on_wires = |count: usize| {
            let mut rows = vec![Vec::new(); count];
            for group in &groups {
                let used = |row: &Vec<Group>| row.iter().map(wide).sum::<f32>();
                let fewest = rows.iter_mut().min_by(|a, b| used(a).total_cmp(&used(b)));
                fewest.expect("there is a wire").push(group.clone());
            }
            rows
        };
        // How far the birds of each wire reach above and below it.
        let reaches = |count: usize| {
            let row = |groups: Vec<Group>| {
                let reach = |far: fn(&Player) -> f32| {
                    let far = groups
                        .iter()
                        .flatten()
                        .map(|player| far(player) * player.size);
                    far.fold(0.0, f32::max) + 0.03 * down
                };
                let high = reach(|player| player.base().y - player.bounds.top);
                let low = reach(|player| player.bounds.bottom - player.base().y);
                [high, low]
            };
            Vec::from_iter(on_wires(count).into_iter().map(row))
        };
        let count = groups.iter().map(wide).sum::<f32>() / (0.62 * across);
        let count = (count.ceil() as usize).max(all.div_ceil(TOGETHER));
        let count = count.clamp(1, most).min(groups.len());
        // Birds can be a little smaller for another wire, but not much.
        let high = |count: usize| reaches(count).as_flattened().iter().sum::<f32>();
        let count = (1..=count)
            .rev()
            .find(|count| room / high(*count) > 0.75)
            .unwrap_or(1);
        let less = (room / high(count)).min(1.0);
        // Above others, the wires are in the upper part of the air.
        let margin = (room - less * high(count)) / (count + 1 + usize::from(has_others)) as f32;

        let mut dice = self.all.dice(For::Wires);
        let mut top = margin;
        let wires = reaches(count).into_iter().map(|[high, low]| {
            let y = top + less * high;
            top = y + less * low + margin;
            self.wire(y, &mut dice)
        });
        Rows {
            perches: wires.collect(),
            groups: on_wires(count),
            less,
        }
    }

    /// A wire whose ends are at about this height.
    pub fn wire(&self, y: f32, dice: &mut Dice) -> Perch {
        let Point { x: across, y: down } = self.canvas;
        let sag = dice.between(0.012, 0.025) * down;
        let tilt = dice.between(-0.015, 0.015) * down;
        Perch::wire([
            Point::new(0.0, y - tilt),
            Point::new(across / 2.0, y + 2.0 * sag),
            Point::new(across, y + tilt),
        ])
    }

    /// How large birds are on this perch, because of its distance. If nobody knows the scale of the picture, they are still large
    /// enough to be seen far away.
    pub fn ruler(&self, perch: &Perch) -> Ruler {
        const FAR: f32 = 0.55;
        let ends = match (self.sizes.meter, perch.meter) {
            (Some(meter), Some(ends)) => ends.map(|end| end / meter),
            _ => [perch.stands.map_or(1.0, |y| self.sizes.at(y).max(FAR)); 2],
        };
        Ruler {
            length: perch.length(),
            ends,
        }
    }

    /// Puts the birds of each perch side by side, and returns them with the least distances between them. At the scale of a place,
    /// they are closer together before they get smaller.
    fn beside<'a, 'b>(
        &self,
        rows: &Rows<'a, 'b>,
        full: f32,
    ) -> Vec<(Vec<Vec<Seat<'a, 'b>>>, Vec<f32>)> {
        let all = rows.groups.iter().zip(&rows.perches);
        let all = all.map(|(groups, perch)| {
            let groups = self.seats(groups.clone());
            let gaps = self.gaps(&groups, perch, rows.less / full);
            (groups, gaps)
        });
        all.collect()
    }

    /// Which part of a perch the birds need at most, with the least distances between them, and whether one end is left empty.
    fn full(&self) -> (f32, bool) {
        const FULL: [f32; 2] = [0.75, 0.95];
        /// How often one end of each perch is left empty, and which part the birds need then.
        const EMPTY: f32 = 0.4;
        const LESS_FULL: [f32; 2] = [0.5, 0.68];
        let mut dice = self.all.dice(For::Full);
        let is_empty = dice.roll() < EMPTY;
        let full = if is_empty { LESS_FULL } else { FULL };
        let full = match self.sizes.meter {
            Some(_) => FULL[1],
            None => dice.between(full[0], full[1]),
        };
        (full, is_empty)
    }

    /// How many times as large as they should be these birds can be on this perch.
    fn room(&self, groups: &[Vec<Seat>], gaps: &[f32], perch: &Perch, full: f32) -> f32 {
        let seats = || groups.iter().flatten();
        // Their heads are on the canvas, too.
        let heads = seats().map(|seat| self.headroom(seat.player, perch));
        let heads = heads.fold(f32::MAX, f32::min);
        let needs = seats().map(Seat::wide).chain(gaps.iter().copied());
        let needs = needs.sum::<f32>();
        if perch.is_point() || needs == 0.0 {
            return heads;
        }
        let long = self.ruler(perch).full();
        if self.sizes.meter.is_none() {
            return heads.min(full * long.max(needs / gaps.len() as f32) / needs);
        }
        // Only their feet have to be on it. How far they reach over the ends depends on their size, too.
        let fits = |less: f32| {
            less * needs <= full * (long + self.over(groups, perch, less).iter().sum::<f32>())
        };
        let (mut least, mut most) = (0.0, 2.0);
        for _ in 0..12 {
            let middle = (least + most) / 2.0;
            match fits(middle) {
                true => least = middle,
                false => most = middle,
            }
        }
        heads.min(least)
    }

    /// The same for the room above it.
    fn headroom(&self, player: &Player, perch: &Perch) -> f32 {
        let top = perch.line.iter().map(|at| at.y).fold(f32::MAX, f32::min);
        let near = self.ruler(perch).ends.into_iter().fold(0.0, f32::max);
        let high = (player.base().y - player.bounds.top) * player.size;
        0.97 * top / (high * near)
    }

    /// How far the first and the last bird can reach over the ends of a perch, as its [`Ruler`] measures it, if all are so much smaller. They stay on the canvas.
    fn over(&self, groups: &[Vec<Seat>], perch: &Perch, less: f32) -> [f32; 2] {
        let seats = || groups.iter().flatten();
        let (Some(first), Some(last)) = (seats().next(), seats().last()) else {
            return [0.0; 2];
        };
        let margin = MARGIN * self.canvas.x;
        let ends = [perch.line[0], perch.line[perch.line.len() - 1]];
        let ruler = self.ruler(perch);
        let free = [
            (ends[0].x - margin) / ruler.ends[0],
            (self.canvas.x - margin - ends[1].x) / ruler.ends[1],
        ];
        let reach = [first.reach[0], last.reach[1]];
        [0, 1].map(|k| (less * reach[k]).min(free[k].max(0.0)))
    }

    /// One of these birds for which there is no room at the scale of this place, or that has no place at all, and what it would sit on.
    /// Those that are `first` stay, if there is any place for them. `ranks` has the best birds first.
    pub fn without_seat(
        &self,
        players: &[&Player],
        ranks: &[usize],
        is_first: impl Fn(&Player) -> bool,
    ) -> Option<(usize, String)> {
        let has_others = players.iter().any(|player| player.role != Role::Perch);
        let sit = players.iter().filter(|player| player.role == Role::Perch);
        let (_, sit) = self.split(&Vec::from_iter(sit.copied()));
        if sit.is_empty() {
            return None;
        }
        let rank = |bird: usize| ranks.iter().position(|other| *other == bird);
        let rows = self.rows(&sit, has_others);
        let name = |perches: &[Perch]| name_of(perches).to_owned();
        let seated = Vec::from_iter(rows.groups.iter().flatten().flatten().map(|one| one.bird));
        let lost = sit.iter().filter(|player| !seated.contains(&player.bird));
        let lost = lost.max_by_key(|player| (!is_first(player), rank(player.bird)));
        if let Some(player) = lost {
            return Some((player.bird, name(&rows.perches)));
        }
        if self.sizes.meter.is_none() || self.choice.squeeze {
            return None;
        }
        let (full, _) = self.full();
        for ((groups, gaps), perch) in self.beside(&rows, full).iter().zip(&rows.perches) {
            if self.room(groups, gaps, perch, full).min(rows.less) >= LEAST {
                continue;
            }
            let here = groups
                .iter()
                .flatten()
                .filter(|seat| !is_first(seat.player));
            // One whose head would be above the picture leaves before its neighbors.
            let is_high = |seat: &Seat| self.headroom(seat.player, perch) < LEAST;
            let last = here.max_by_key(|seat| (is_high(seat), rank(seat.player.bird)));
            if let Some(seat) = last {
                return Some((seat.player.bird, name(std::slice::from_ref(perch))));
            }
        }
        None
    }

    /// How much smaller these birds have to be so that all of them have room where they sit.
    pub fn less(&self, players: &[&Player], has_others: bool) -> f32 {
        let (_, others) = self.split(players);
        if others.is_empty() {
            return 1.0;
        }
        let rows = self.rows(&others, has_others);
        let (full, _) = self.full();
        let all = self.beside(&rows, full);
        let room = all.iter().zip(&rows.perches);
        let room = room.map(|((groups, gaps), perch)| self.room(groups, gaps, perch, full));
        room.fold(rows.less, f32::min)
    }

    /// The groups of each perch, side by side. All birds together are smaller than they should be if there is little room on one of
    /// the perches.
    fn line_up(&mut self, rows: &Rows) {
        /// So many random rows are compared if they aren't as wanted.
        const ROWS: usize = 40;
        let perches = &rows.perches;
        let count = rows.groups.iter().flatten().map(Vec::len).sum::<usize>();
        let (full, is_empty) = self.full();
        let all = self.beside(rows, full);
        let room = all.iter().zip(perches);
        let room = room.map(|((groups, gaps), perch)| self.room(groups, gaps, perch, full));
        let less = room.fold(rows.less, f32::min).min(self.common);
        self.smaller = less;
        let mut rows = Vec::new();
        for ((groups, gaps), perch) in all.iter().zip(perches) {
            let mut best: Option<(usize, Vec<f32>)> = None;
            let aside = if is_empty { 8.0 } else { 1.0 };
            for k in 0..ROWS {
                let along = self.row(groups, gaps, perch, [less, aside], k);
                let wrong = self.wrong(groups, perch, &along, less);
                if best.as_ref().is_none_or(|(least, _)| wrong < *least) {
                    best = Some((wrong, along));
                }
                if wrong == 0 {
                    break;
                }
            }
            let along = best.map_or(Vec::new(), |(_, along)| along);
            rows.push(Vec::from_iter(groups.iter().flatten().zip(along)));
        }
        // Birds turn around where they have room for it. They don't get more for that, because more motion would change their places.
        let can_turn = rows.iter().flat_map(|row| self.can_turn(row, less));
        let can_turn = Vec::from_iter(can_turn);
        let players = rows.iter().flatten().map(|(seat, _)| seat.player);
        let turns = self.times(&Vec::from_iter(players), TURNS, 0, 0.0, |player| {
            can_turn.contains(&player.bird)
        });
        let mut turns = turns.into_iter();
        for (number_of_perch, row) in rows.into_iter().enumerate() {
            let perch = &perches[number_of_perch];
            let ruler = self.ruler(perch);
            let mut why = self.why_sits(perches, number_of_perch);
            if less < 0.97 {
                let so = format!("Drawn {:.0}% smaller", 100.0 * (1.0 - less));
                let known = match count {
                    1 => "Little room above it".into(),
                    _ => format!("{} birds sit side by side", capitalized(&number(count))),
                };
                why = why.with(Reason::new(known, Source::Stage, so));
            }
            for (seat, along) in row {
                let own = Player {
                    size: less * seat.player.size,
                    ..seat.player.clone()
                };
                let place = Place {
                    perch: number_of_perch,
                    along: ruler.along(along),
                    goes_right: seat.goes_right,
                };
                let turns = turns.next().unwrap_or_default();
                let (own, route) = self.sits(&own, perch, place, turns);
                self.add_there(&own, why.clone().of(&own), &route);
            }
        }
    }

    /// A bird in its place on this perch.
    pub fn sits<'b>(
        &self,
        player: &Player<'b>,
        perch: &Perch,
        place: Place,
        turns: Vec<f32>,
    ) -> (Player<'b>, Route) {
        /// How far below the line the feet are, as a part of the height of the bird.
        const DEEP: f32 = 0.04;
        // In a picture, the line is the upper edge of something that has a surface. Exactly on it, a bird seems to float.
        let is_exact = perch.is_drawn || self.plant_of(place.perch).is_some();
        let deep = if is_exact { 0.0 } else { DEEP };
        let near = player.near_or(self.ruler(perch).near(place.along));
        let high = player.bounds.size().y * player.size * near;
        let route = Route::Sit(Sit {
            at: perch.at(place.along) + Point::new(0.0, deep * high),
            goes_right: place.goes_right,
            turns,
            near,
        });
        let player = Player {
            perch: Some(place.perch),
            is_flat: perch.kind.is_broad(),
            ..player.clone()
        };
        (player, route)
    }

    /// Puts the groups of a perch in a random order, and decides where each bird looks.
    fn seats<'a, 'b>(&self, mut groups: Vec<Group<'a, 'b>>) -> Vec<Vec<Seat<'a, 'b>>> {
        /// Most birds look into the picture, and most of a group look to the same side.
        const INWARD: f32 = 0.75;
        const SAME: f32 = 0.78;
        shuffle(&mut groups, For::Order, |group| group[0].own);
        groups.sort_by_key(|group| match group[0].wish.side {
            Some(Side::Left) => 0,
            None => 1,
            Some(Side::Right) => 2,
        });
        let count = groups.len();
        let mut rows = Vec::new();
        for (k, group) in groups.into_iter().enumerate() {
            let mut dice = group[0].own.dice(For::Order);
            let is_left = match (2 * k + 1).cmp(&count) {
                Ordering::Less => true,
                Ordering::Equal => dice.roll() < 0.5,
                Ordering::Greater => false,
            };
            let together = is_left == (dice.roll() < INWARD);
            let mut row = Vec::new();
            for player in group {
                let goes_right = together == (player.own.dice(For::Faces).roll() < SAME);
                let goes_right = player.faces_right(goes_right);
                row.push(Seat {
                    player,
                    goes_right,
                    reach: player.reach(goes_right),
                });
            }
            rows.push(row);
        }
        rows
    }

    /// The least distance before each bird, and after the last one. If the perch is full, the groups are closer together. `less` is
    /// the factor for the size of the birds.
    fn gaps(&self, groups: &[Vec<Seat>], perch: &Perch, less: f32) -> Vec<f32> {
        let seats = || groups.iter().flatten();
        let birds = seats().map(Seat::wide).sum::<f32>();
        let usual = birds / seats().count().max(1) as f32;
        let apart = APART * usual * groups.len().saturating_sub(1) as f32;
        let is_full = |apart: f32| less * (birds + apart) > self.ruler(perch).full();
        let apart = match is_full(apart) {
            true if self.sizes.meter.is_some() && is_full(0.5 * apart) => CLOSE[1],
            true => 0.5 * APART,
            false => APART,
        };
        let mut gaps = Vec::new();
        for (k, group) in groups.iter().enumerate() {
            gaps.push(if k == 0 { 0.0 } else { apart * usual });
            let close = group[1..].iter().map(|seat| {
                let mut dice = seat.player.own.dice(For::Gap);
                dice.between(CLOSE[0], CLOSE[1]) * usual
            });
            gaps.extend(close);
        }
        gaps.push(0.0);
        gaps
    }

    /// How far from the left end of the perch each bird sits, as its [`Ruler`] measures it, at random. `less` is the factor for the size of the birds, and one
    /// end gets `aside` times as much room as by chance.
    fn row(
        &self,
        groups: &[Vec<Seat>],
        gaps: &[f32],
        perch: &Perch,
        [less, aside]: [f32; 2],
        number: usize,
    ) -> Vec<f32> {
        /// How much larger the gap is between birds that somebody wants on one side and the others.
        const ASIDE: f32 = 6.0;
        let seats = || groups.iter().flatten();
        let Some(first) = seats().next() else {
            return Vec::new();
        };
        // How the room that is left is distributed over the gaps: very unevenly, but not within a group.
        let mut shares = Vec::new();
        let share = |dice: &mut Dice| -libm::logf(dice.roll().max(1e-3));
        for group in groups {
            let own = group[0].player.own.again(number);
            shares.push(share(&mut own.dice(For::Row)));
            shares.extend((1..group.len()).map(|_| 0.0));
        }
        let all = self.all.with(first.player.own).again(number);
        let mut dice = all.dice(For::Row);
        shares.push(share(&mut dice));
        let count = seats().count();
        shares[if dice.roll() < 0.5 { 0 } else { count }] *= aside;
        for (side, is_left) in [(Side::Left, true), (Side::Right, false)] {
            let these = seats().filter(|seat| seat.player.wish.side == Some(side));
            let these = these.count();
            if these > 0 {
                shares[if is_left { these } else { count - these }] += ASIDE;
            }
        }
        // At an end, only the feet have to be on the perch, and the rest of the bird on the canvas.
        let over = self.over(groups, perch, less);
        let needs = seats().map(Seat::wide).sum::<f32>() + gaps.iter().sum::<f32>();
        let free = (self.ruler(perch).full() + over[0] + over[1] - less * needs).max(0.0);
        let free = free / shares.iter().sum::<f32>();
        let mut at = -over[0];
        let along = seats().zip(gaps.iter().zip(&shares));
        let along = along.map(|(seat, (gap, share))| {
            at += less * (gap + seat.reach[0]) + free * share;
            let along = at;
            at += less * seat.reach[1];
            along
        });
        along.collect()
    }

    /// The birds of a perch that can turn around without touching others, also if their neighbors turn around.
    fn can_turn(&self, row: &[(&Seat, f32)], less: f32) -> Vec<usize> {
        let mut areas = Vec::from_iter(row.iter().map(|(seat, along)| {
            let [left, right] = seat.reach.map(|reach| less * reach);
            [along - left, along + right]
        }));
        let mut can = Vec::new();
        for (k, (seat, along)) in row.iter().enumerate() {
            let far = less * seat.reach[0].max(seat.reach[1]);
            let [left, right] = [along - far, along + far];
            let is_free = (k == 0 || areas[k - 1][1] <= left)
                && areas.get(k + 1).is_none_or(|next| right <= next[0]);
            if is_free && seat.player.can_turn() {
                areas[k] = [left, right];
                can.push(seat.player.bird);
            }
        }
        can
    }

    /// How many birds are on the wrong side, or in front of or behind a bird that is in the picture already.
    fn wrong(&self, groups: &[Vec<Seat>], perch: &Perch, along: &[f32], less: f32) -> usize {
        let seats = groups.iter().flatten().zip(along);
        let ruler = self.ruler(perch);
        let wrong = seats.map(|(seat, along)| {
            let along = ruler.along(*along);
            let at = perch.at(along);
            let is_left = at.x < self.canvas.x / 2.0;
            let side = seat.player.wish.side;
            let is_wrong = side.is_some_and(|side| (side == Side::Left) != is_left);
            let near = seat.player.near_or(ruler.near(along));
            let [left, right] = seat.reach.map(|reach| reach * near);
            let [left, right] = [at.x - left, at.x + right];
            let size = near * less * seat.player.size;
            let (base, bounds) = (seat.player.base().y, seat.player.bounds);
            let top = at.y - size * (base - bounds.top);
            let bottom = at.y + size * (bounds.bottom - base);
            let meets = self.own.iter().any(|own| {
                own.left < right && left < own.right && own.top < bottom && top < own.bottom
            });
            usize::from(is_wrong) + usize::from(meets)
        });
        wrong.sum()
    }
}

impl Why {
    /// The same for this bird. One from the ground stands there.
    pub(super) fn of(mut self, player: &Player) -> Self {
        if player.is_up {
            self.verb = "Stands";
            self.so = self.so.replacen("Sits", "Stands", 1);
        }
        self
    }
}

impl Player<'_> {
    fn wide(&self) -> f32 {
        self.bounds.size().x * self.size
    }

    /// How far it reaches to the left and to the right of its feet.
    pub fn reach(&self, goes_right: bool) -> [f32; 2] {
        let foot = self.base().x;
        let mut reach = [foot - self.bounds.left, self.bounds.right - foot];
        if goes_right != self.looks_right() {
            reach.reverse();
        }
        reach.map(|reach| reach * self.size)
    }

    /// Whether it could stand on one of these, although the photo shows it on the ground.
    pub fn can_go_up(&self, perches: &[Perch]) -> bool {
        /// What is heavier is never on them, in grams.
        const ON_BROAD: f32 = 8000.0;
        const ON_POST: f32 = 6000.0;
        const ON_RAILING: f32 = 2500.0;
        const ON_BOUGH: f32 = 700.0;
        let fits = |kind: Kind| {
            let Some(traits) = self.habit.traits() else {
                return kind.is_broad();
            };
            let (most, others) = match kind {
                _ if kind.is_broad() => (ON_BROAD, &[][..]),
                Kind::Post => (ON_POST, &[Life::Swimmer][..]),
                Kind::Fence | Kind::Railing => (ON_RAILING, &[Life::Swimmer][..]),
                _ => (ON_BOUGH, &[Life::Swimmer, Life::Wader, Life::Ground][..]),
            };
            let flies = traits.flight != Flight::Never;
            flies && traits.mass < most && !others.contains(&traits.life)
        };
        let fits = |perch: &Perch| fits(perch.kind) && self.fits(perch);
        !self.hides_feet() && perches.iter().any(fits)
    }
}
