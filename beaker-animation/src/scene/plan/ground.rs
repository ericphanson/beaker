//! The second step: which part of the stage is on the canvas, and where in it birds can swim, stand, sit and fly.

use std::collections::BTreeMap;

use beaker_collage::geometry::{Point, Rect};
use beaker_collage::Perch;

use super::perch::MARGIN;
use super::{
    beside, place, real, Has, Hides, Measure, Planner, Player, Sizes, LOWEST_SKY, WIDE_PERCH,
};
use crate::dice::{Own, PICTURE};
use crate::pace::Moments;
use crate::scene::brief::{At, Does, To};
use crate::scene::stage::{Needs, Stage};
use crate::scene::tones::Tones;
use crate::scene::{Choice, Plant};

impl Planner {
    /// What is there for these birds, and what they could sit on if nobody does.
    pub fn new(
        stage: &Stage,
        needs: Needs,
        players: &[Player],
        choice: &Choice,
        (plants, twigs): (&[Plant], &[Perch]),
        keys: &[u32],
    ) -> (Self, Vec<Perch>) {
        let [width, height] = choice.size.map(|side| side as f32);
        let pixel = 1.0 / height;
        let (width, height) = (width / height, 1.0);
        let canvas = Point::new(width, height);
        let part = match choice.part {
            Some(part) => stage.framed(part, width),
            None => place::part(stage, players, needs, width),
        };
        let on_canvas = |y: f32| (y - part.top) / part.size().y * height;
        let across = |x: f32| ((x - part.left) / part.size().x).clamp(0.0, 1.0) * width;
        let is_used = |name: &str| (players.iter()).any(|player| player.on() == Some(name));
        let zone = |zone: Option<[f32; 2]>, name: &str| {
            let [far, near] = zone?.map(on_canvas);
            // At the very top, the heads of the birds would be outside.
            let has_room = far < 0.93 * height && near > 0.2 * height;
            let is_used = || {
                let mut placed = players.iter().filter(|player| player.is_placed());
                placed.any(|player| player.on() == Some(name))
            };
            (has_room || is_used()).then_some([far.max(0.0), near.min(height)])
        };
        let bands = [zone(stage.water, "water"), zone(stage.ground, "ground")];
        let ([water, ground], room) = beside(plants, bands, stage.across.map(across), canvas);
        // In front of the sky, birds are seen best. Without enough of it, wires are in front of hills, trees or houses, but not of
        // the water and the ground, unless these begin near the top. Above beaker's own pictures, they look good everywhere.
        let wires = match (stage.scenery, on_canvas(stage.sky)) {
            (Some(_), _) => height,
            (None, sky) if sky > LOWEST_SKY * height => sky,
            _ => {
                let far = water.into_iter().chain(ground).map(|[far, _]| far);
                far.fold(height, f32::min).max(0.4 * height)
            }
        };
        let horizon = stage.horizon.map(on_canvas);
        // Only what can be seen of a fence is a place for birds, and its lower end can be far below the canvas.
        let places = stage.perches.iter().filter_map(|perch| {
            let is_wanted = is_used(perch.called());
            let margin = if is_wanted { 0.0 } else { MARGIN * width };
            let mapped = perch.mapped(|at| to_canvas(part, canvas, at));
            let mut perch = mapped.between(margin, width - margin)?;
            let of_ground = || {
                perch
                    .stands
                    .and_then(|y| real::meter(horizon, stage.eye, y))
            };
            perch.meter = perch.meter.or_else(|| of_ground().map(|meter| [meter; 2]));
            let is_seen = |at: &Point| (0.1..=0.97).contains(&(at.y / height));
            (is_wanted || perch.line.iter().all(is_seen)).then_some(perch)
        });
        let places = Vec::from_iter(places);
        // If nobody sits there, somebody who comes later can.
        let (mut places, unused) = match needs.perched {
            0 => (Vec::new(), places),
            _ => (places, Vec::new()),
        };
        let in_picture = places.len();
        places.extend_from_slice(twigs);

        let used = [
            water.filter(|_| needs.water > 0),
            ground.filter(|_| needs.ground > 0),
        ];
        let mut zones = Vec::from_iter(used.into_iter().flatten());
        if zones.is_empty() {
            zones.extend(water.into_iter().chain(ground));
        }
        let end = match stage.sky {
            0.0 => height,
            sky => on_canvas(sky),
        };
        let tops = || zones.iter().map(|zone| zone[0]);
        let air = tops().reduce(f32::max).unwrap_or(end);
        // Birds that fly past are above those that sit, unless it is a small thing, such as a bough.
        let is_wide = |perch: &&Perch| perch.length() > WIDE_PERCH * width;
        let seats = places[..in_picture]
            .iter()
            .filter(is_wide)
            .flat_map(|perch| &perch.line);
        let air = seats.map(|at| at.y).fold(air, f32::min);
        // In a photo of a place, everything below the horizon is lower than the eyes of a person.
        let eyes = horizon.filter(|_| stage.eye.is_some());
        let air = eyes.map_or(air, |eyes| air.min(eyes));
        let clear = tops().reduce(f32::min).unwrap_or(end);
        let own = stage.birds.iter().map(|&[left, top, right, bottom]| Rect {
            left: across(left),
            top: on_canvas(top),
            right: across(right),
            bottom: on_canvas(bottom),
        });
        let planner = Self {
            stage: stage.clone(),
            tones: Tones::behind(stage),
            part,
            choice: choice.clone(),
            keys: keys.to_vec(),
            asked: BTreeMap::new(),
            kept: BTreeMap::new(),
            reasons: Vec::new(),
            canvas,
            pixel,
            air: air.clamp(0.4 * height, height),
            clear: clear.clamp(0.4 * height, height),
            water,
            ground,
            wires,
            horizon,
            room,
            sides: None,
            sizes: Sizes::real(horizon, stage.eye, &zones, &places[..in_picture])
                .unwrap_or_else(|| Sizes::new(horizon, &zones, on_canvas(1.0))),
            own: own.collect(),
            plants: (plants.iter())
                .map(|plant| plant.clone().after(in_picture))
                .collect(),
            places,
            cover: (stage.cover.as_ref()).map(|cover| Hides::new(cover, &part, [width, height])),
            all: Own::new(choice.seed, PICTURE),
            count: players.len().max(1),
            long: choice.seconds * choice.lively.possible().speed,
            moments: Moments::default(),
            usual: Moments::default(),
            begin: 0.0,
            begins: Vec::new(),
            passes: Vec::new(),
            pod: 0.0,
            away: Vec::new(),
            actors: Vec::new(),
            tracks: Vec::new(),
            perches: Vec::new(),
            measure: Measure::default(),
            smaller: 1.0,
            common: 1.0,
            alike: None,
        };
        (planner, unused)
    }

    /// The stage without those parts that birds need and of which too little is on the canvas, and what these are. `None` if there is
    /// enough of everything.
    pub fn too_little(&self, needs: Needs) -> Option<(Stage, Vec<&'static str>)> {
        let stage = &self.stage;
        let no_water = needs.water > 0 && stage.water.is_some() && self.water.is_none();
        let no_ground = needs.ground > 0 && stage.ground.is_some() && self.ground.is_none();
        let gone = [(no_water, "water"), (no_ground, "ground")];
        let gone = gone.into_iter().filter(|(is_gone, _)| *is_gone);
        let gone = Vec::from_iter(gone.map(|(_, what)| what));
        if gone.is_empty() {
            return None;
        }
        let mut less = stage.clone();
        less.water = stage.water.filter(|_| !no_water);
        less.ground = stage.ground.filter(|_| !no_ground);
        let first = self.plants.first();
        if first.map_or(self.places.len(), |plant| plant.twigs.start) == 0 {
            less.perches.clear();
        }
        Some((less, gone))
    }

    /// What is on the canvas.
    pub fn has(&self) -> Has<'_> {
        Has {
            perches: self.in_picture(),
            water: self.water.is_some(),
            ground: self.ground.is_some(),
            cover: self.cover.is_some(),
            is_photo: self.stage.scenery.is_none(),
        }
    }

    /// What birds can sit on apart from wires, whether somebody does or not.
    pub fn in_picture(&self) -> &[Perch] {
        match self.perches.first() {
            Some(perch) if !perch.is_drawn => &self.perches,
            _ => &self.places,
        }
    }

    /// Where the places are that somebody has chosen for a bird.
    pub fn fix(&self, player: &mut Player) {
        let Some(chosen) = player.place else {
            return;
        };
        let point = |at: Point| to_canvas(self.part, self.canvas, at);
        let at = chosen.point(&self.stage);
        if let Some(at) = at {
            self.go_onto(player, point(at));
        }
        player.fixed = at.map(|at| {
            let has_distance = self.stage.surface(at).is_some();
            self.fixed(player, point(at), has_distance)
        });
        let hops = (self.deeds(player.bird)).filter(|deed| deed.does == Does::Hop);
        let hops = hops.filter_map(|deed| {
            let mut there = chosen.clone();
            if let Some(To::Hop(to)) = deed.to {
                there.at = Some(At::Along(to));
            }
            Some((self.time_of(deed.time), point(there.point(&self.stage)?)))
        });
        player.hops = hops.collect();
    }
}

/// A point of the picture on the canvas, which shows a part of it.
fn to_canvas(part: Rect, canvas: Point, at: Point) -> Point {
    let (at, size) = (at - Point::new(part.left, part.top), part.size());
    Point::new(at.x / size.x * canvas.x, at.y / size.y * canvas.y)
}

/// What these birds need from a picture. Some could also stand on something that is in it, if there are these `seats`.
pub(super) fn needs_on(players: &[Player], stage: &Stage, seats: &[Perch]) -> Needs {
    let goes_up = |player: &&Player| {
        let wants = stage.ground.is_none() || player.wish.way == Some(super::Way::Sit);
        wants && player.can_go_up(seats) || player.is_put_onto(stage)
    };
    let needs = super::needs_of(players);
    Needs {
        perched: needs.perched + players.iter().filter(goes_up).count(),
        ..needs
    }
}
