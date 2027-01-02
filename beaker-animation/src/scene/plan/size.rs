//! The third step: how large birds are, compared with each other and with the picture.

use beaker_collage::geometry::{median, Point, Rect};
use beaker_collage::reason::{Reason, Source};
use beaker_collage::{Bird, Sizes};

use super::real::Larger;
use super::{
    chosen, shared_by, Planner, Player, BLURRED, DIFFERENT, FULL_SKY, HIGHEST, LARGEST, SMALLER,
    SPECK, WIDEST,
};
use crate::scene::habit::Role;
use crate::scene::route::Route;
use crate::scene::Choice;
use crate::Skin;

/// What the sizes of all birds depend on. Those that come later are measured in the same way.
#[derive(Debug, Clone, Default)]
pub(super) struct Measure {
    /// The size of a bird whose species is as large as the `middle` one, in lengths per unit, and the root of the true size of that
    /// species. The true sizes of a swan and a wren are too different for one picture, but not their roots.
    usual: f32,
    middle: Option<f32>,
    /// The same for birds on the plants in front. They are as large as in a collage, and only compared with each other.
    on_plants: Option<(f32, Option<f32>)>,
    /// In a place whose scale is known, everything else follows from that.
    real: Option<Larger>,
    /// How much smaller birds in the air are, because they share the sky.
    in_sky: f32,
    /// The size of the bird in the middle, and how many others there are.
    seen: f32,
    others: usize,
}

impl Planner {
    /// Gives all birds their sizes as if each of them was alone, and returns how many times as large as the others its species
    /// makes each of them, and reasons for the whole scene.
    pub fn measure(&mut self, players: &mut [Player]) -> (Vec<f32>, Vec<Reason>) {
        let mut reasons = Vec::new();
        let sizes = self.choice.sizes;
        let alone = players
            .iter()
            .map(|player| player.true_size() / player.together());
        self.alike = (sizes == Sizes::Equal).then(|| median(alone)).flatten();
        let canvas = self.canvas;
        let to_come = self.choice.expected.min(self.choice.most);
        let count = players.len().max(to_come).max(1) as f32;
        let side = canvas
            .x
            .min(canvas.y)
            .min(0.8 * (canvas.x * canvas.y).sqrt());
        let usual = LARGEST * side / libm::powf(count, SMALLER);
        let middle = median(players.iter().filter_map(Player::root));
        let usual = match self.size_of_own(&self.stage.traits, middle) {
            // The birds in the picture show how far away it is. Specks are no fun, however.
            Some((size, known)) => {
                let so = "The birds are about as large as those in the background";
                let why = Reason::new(known, Source::Stage, so);
                reasons.push(why.says(", so that they seem to be there together."));
                size.clamp(SPECK * usual, usual)
            }
            None => usual,
        };
        let on_plants = self.size_on_plants(players).map(|size| {
            let sitting = players.iter().filter(|player| player.role == Role::Perch);
            (size, median(sitting.filter_map(Player::root)))
        });
        // With true sizes, those on the plants are compared with all others.
        let (usual, on_plants) = match (sizes, on_plants) {
            (Sizes::True, Some((size, _))) => (usual.min(size), None),
            _ => (usual, on_plants),
        };
        let real = self.larger(players, 1.0, canvas.x.min(canvas.y));
        reasons.extend(match (sizes, &real) {
            (Sizes::Equal, _) => Some(chosen("All birds are about equally large")),
            (_, Some(real)) => Some(real.why()),
            (Sizes::True, None) => Some(chosen("The sizes differ as much as in nature")),
            (Sizes::Natural, None) => None,
        });
        self.measure = Measure {
            usual,
            middle,
            on_plants,
            real,
            in_sky: 1.0,
            ..Measure::default()
        };
        if sizes == Sizes::True && self.measure.real.is_none() {
            // The largest bird has to fit into the picture, and the others stay as small beside it as they are.
            let fits = |player: &Player| self.most(player) / self.size_alone(player).0;
            self.measure.usual *= players.iter().map(fits).fold(1.0, f32::min);
        }
        let times = players.iter_mut().map(|player| self.size(player));
        (times.collect(), reasons)
    }

    /// The size that a bird should have, if it was alone. And how many times as large as the others its species makes it, and how much
    /// of that is because it is a group.
    fn size_alone(&self, player: &Player) -> (f32, f32, f32) {
        let Measure {
            usual,
            middle,
            on_plants,
            real,
            ..
        } = &self.measure;
        let canvas = self.canvas;
        // A group isn't larger because of its species.
        let group = player.together();
        let on_plant = on_plants.filter(|_| player.role == Role::Perch);
        let middle = on_plant.map_or(*middle, |(_, middle)| middle);
        let times = player.root().zip(middle);
        let times = times.map_or(group.sqrt(), |(own, middle)| own / middle);
        let (times, of_group) = match (self.choice.sizes, real) {
            (Sizes::Equal, _) => (group.sqrt(), group.sqrt()),
            (Sizes::True, _) | (_, Some(_)) => (times * times, group),
            (Sizes::Natural, None) => (times.clamp(DIFFERENT[0], DIFFERENT[1]), group.sqrt()),
        };
        let usual = match real {
            Some(larger) => self.real_size(player, larger, canvas.x.min(canvas.y)),
            None => usual * times,
        };
        let usual = on_plant.map_or(usual, |(size, _)| size * times);
        (usual, times, of_group)
    }

    /// The largest size at which the bird fits into the picture.
    fn most(&self, player: &Player) -> f32 {
        let canvas = self.canvas;
        // Where it will probably be, compared with the place at which it has its full size.
        let near = self.near_of(player);
        let Point { x: wide, y: high } = player.bounds.size();
        let room = match player.role {
            Role::Fly => self.air,
            _ => canvas.y,
        };
        (WIDEST * canvas.x / (wide * near)).min(HIGHEST * room / (high * near))
    }

    /// Gives a bird its size, and returns how many times as large as the others its species makes it.
    fn size(&self, player: &mut Player) -> f32 {
        let (usual, times, of_group) = self.size_alone(player);
        if let (Some(size), Some(place)) = (player.exact, player.place) {
            let part = 100.0 * place.height.unwrap_or_default();
            player.size = size;
            player.why_size = Some(chosen(&format!("{part:.0}% as high as the picture")));
            return times;
        }
        if let Some(scale) = player.place.and_then(|place| place.scale) {
            let (usual, so) = self.usual_size(player, usual);
            player.size = scale * usual;
            player.why_size = Some(chosen(&format!("{scale} times as large as {so}")));
            return times;
        }
        if self.choice.sizes == Sizes::True {
            // Exactly that, even if its photo is blurred
            player.size = match self.measure.real {
                Some(_) => usual,
                None => usual.min(self.most(player)),
            };
            return times / of_group;
        }
        let size = usual.min(self.most(player));
        let near = self.near_of(player);
        // A blurred bird is smaller, but not by much, because the blur of dark and white birds is hard to measure.
        let crisp = match player.photo.about.detail {
            Some(detail) if detail <= BLURRED => {
                (1.4 * player.photo.crisp() * self.pixel / near).max(0.75 * size)
            }
            _ => f32::MAX,
        };
        let coarse = 1.6 * player.photo.unit * self.pixel / near;
        player.size = size.min(crisp).min(coarse);
        player.why_size = (player.size < size).then(|| {
            let why = |known| Reason::new(known, Source::Photo, "Made smaller");
            match crisp < coarse {
                true => why("Blurred in its photo").says(" to hide the blur in your photo."),
                false => why("Small in its photo")
                    .because("it is small in your photo and would look blurred otherwise"),
            }
        });
        times / of_group
    }

    /// Makes all birds so much smaller that they have room, and says why each of them is as large as it is. `times` is from
    /// [`measure`](Self::measure).
    pub fn share(&mut self, players: &mut [Player], times: Vec<f32>) -> Vec<Reason> {
        let (common, why) = self.make_smaller(players);
        let mut reasons = Vec::from_iter(why);
        reasons.extend(self.share_sky(players));
        self.common = common;
        // Those on perches get smaller later.
        let middle = median(players.iter().map(|player| self.seen(player))).unwrap_or(1.0);
        (self.measure.seen, self.measure.others) = (middle, players.len().saturating_sub(1));
        for (player, times) in players.iter_mut().zip(times) {
            self.why_size(player, times);
        }
        reasons
    }

    /// The same for a bird that comes later.
    pub fn size_of_one_more(&self, player: &mut Player) {
        let times = self.size(player);
        player.shrink(self.common);
        if player.role == Role::Fly || self.choice.sizes == Sizes::True {
            player.size *= self.measure.in_sky;
        }
        self.why_size(player, times);
    }

    /// How large it is beside the others.
    fn seen(&self, player: &Player) -> f32 {
        match player.role {
            Role::Perch => self.common * player.size,
            _ => player.size,
        }
    }

    fn why_size(&self, player: &mut Player, times: f32) {
        // The size in the scene can also have other causes.
        let seen = self.seen(player) / self.measure.seen;
        let times = match times < 1.0 {
            true => times.max(seen).min(1.0),
            false => times.min(seen).max(1.0),
        };
        let is_flying = player.role == Role::Fly;
        let why = || (player.habit).why_size(is_flying, times, self.measure.others);
        player.why_size = Some(player.why_size.take().unwrap_or_else(why));
    }

    /// Makes birds that circle smaller if nobody is below them, because their wings need a lot of room.
    fn share_sky(&mut self, players: &mut [Player]) -> Option<Reason> {
        let is_on_surface = |player: &Player| !matches!(player.role, Role::Fly | Role::Perch);
        let is_true = self.choice.sizes == Sizes::True;
        if players.iter().any(is_on_surface) || is_true && self.measure.real.is_some() {
            return None;
        }
        let area = |player: &Player| {
            let Point { x, y } = player.bounds.size();
            x * y * player.size * player.size
        };
        let flying = |player: &&mut Player| player.role == Role::Fly && player.exact.is_none();
        let all = (players.iter_mut().filter(flying))
            .map(|player| area(player))
            .sum::<f32>();
        let less = (FULL_SKY * self.canvas.x * self.air / all.max(f32::MIN_POSITIVE))
            .sqrt()
            .min(1.0);
        for player in players.iter_mut().filter(|one| is_true || flying(one)) {
            player.size *= less;
        }
        self.measure.in_sky = less;
        let count = players.iter_mut().filter(flying).count();
        let so = "The birds in the sky are small";
        (less < 1.0).then(|| shared_by(count, "share the sky", so))
    }
}

impl Player<'_> {
    /// The root of the true size of its species.
    fn root(&self) -> Option<f32> {
        let size = self.habit.size(self.role == Role::Fly);
        size.map(f32::sqrt)
    }
}

impl Planner {
    /// Measures the birds already in the scene together, without choosing another cast or new routes.
    pub fn resize(&mut self, birds: &[Bird], skins: &[Skin], choice: &Choice) {
        self.choice.sizes = choice.sizes;
        let mut actors = std::mem::take(&mut self.actors);
        let tracks = std::mem::take(&mut self.tracks);
        let mut players = Vec::from_iter(actors.iter().map(|actor| {
            let k = actor.bird;
            let mut player = Player::new(
                k,
                &birds[k],
                &skins[k],
                actor.key,
                choice,
                Some(&self.stage),
            );
            self.fix(&mut player);
            player.role = actor.role;
            player
        }));
        players.sort_by_key(|player| player.key);

        // At the start of a scene the perches in the picture are still empty and there are no wires.
        let places = self.in_picture().to_vec();
        let perches = std::mem::take(&mut self.perches);
        let unused = std::mem::replace(&mut self.places, places);
        let (times, mut why) = self.measure(&mut players);
        why.extend(self.share(&mut players, times));
        // The first reason explains the choice of stage.
        self.reasons.truncate(1);
        self.reasons.extend(why);
        let sit = players
            .iter()
            .filter(|one| one.role == Role::Perch && !one.is_placed());
        let sit = Vec::from_iter(sit);
        self.smaller = 1.0;
        self.perch(&sit, sit.len() < players.len());
        let sitting = std::mem::take(&mut self.actors);
        self.perches = perches;
        self.places = unused;
        self.tracks.clear();

        let mut grew = Vec::new();
        for (k, actor) in actors.iter_mut().enumerate() {
            let player = players.iter().find(|one| one.bird == actor.bird).unwrap();
            let chosen = player
                .place
                .is_some_and(|place| place.height.is_some() || place.scale.is_some());
            if !chosen {
                let on_perch = sitting.iter().find(|one| one.bird == actor.bird);
                let size = on_perch.map_or(player.size, |one| one.body.size);
                if size > actor.body.size && !player.is_placed() {
                    grew.push((k, player));
                }
                actor.body.size = size;
                actor.script.size = size;
                if let Some((old, new)) = actor.why_size.as_mut().zip(player.why_size.as_ref()) {
                    if let Some(reason) = actor.reasons.iter_mut().find(|why| *why == old) {
                        reason.clone_from(new);
                    }
                    old.clone_from(new);
                }
            }
            self.tracks.push(self.track(actor, player));
        }
        self.actors = actors;
        for (k, player) in grew {
            self.make_space(k, player, &tracks[k]);
        }
    }

    /// Keep a larger bird inside the picture. On a shared perch, look for the closest gap.
    fn make_space(&mut self, k: usize, player: &Player, before: &super::Track) {
        let bounds = |track: &super::Track| {
            Rect::around(track.iter().flatten().flat_map(|spot| spot.area.corners()))
        };
        let area = bounds(&self.tracks[k]);
        let by = area.back_into(self.canvas, &bounds(before));
        let actor = &self.actors[k];
        let mut route = actor.script.route.clone();
        match &mut route {
            Route::Sit(sit) if actor.perch.is_some() => {
                let perch = &self.perches[actor.perch.unwrap()];
                let others = self
                    .actors
                    .iter()
                    .enumerate()
                    .filter(|(i, other)| *i != k && other.perch == actor.perch);
                let neighbors = others.map(|(i, _)| bounds(&self.tracks[i]));
                let neighbors =
                    neighbors.filter(|other| other.top < area.bottom && area.top < other.bottom);
                let gaps = Vec::from_iter(
                    neighbors.map(|other| (other.left - area.right, other.right - area.left)),
                );
                let fits = |dx: f32| gaps.iter().all(|(left, right)| dx <= *left || dx >= *right);
                if by == Point::default() && fits(0.0) {
                    return;
                }
                let near = perch.nearest(sit.at);
                let offset = sit.at - perch.at(near);
                let moves = gaps.iter().flat_map(|(left, right)| [*left, *right]);
                let moves = [by.x].into_iter().chain(moves).filter(|dx| {
                    fits(*dx) && area.left + dx >= 0.0 && area.right + dx <= self.canvas.x
                });
                let dx = moves
                    .min_by(|a, b| a.abs().total_cmp(&b.abs()))
                    .unwrap_or(by.x);
                let along = perch.nearest(sit.at + Point::new(dx, by.y) - offset);
                sit.at = perch.at(along) + offset;
            }
            Route::Ground(ground) => ground.from.x += by.x,
            Route::Float(float) => float.at.x += by.x,
            Route::Circle(circle) => circle.center += by,
            Route::Hover(hover) => hover.at += by,
            _ => return,
        }
        self.actors[k].script.route = route;
        self.tracks[k] = self.track(&self.actors[k], player);
    }
}
