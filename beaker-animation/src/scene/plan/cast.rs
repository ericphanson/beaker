//! The first step: who is in a scene, and what each of them can do there.

use beaker_collage::geometry::{Dice, Rect};
use beaker_collage::perch::Perch;
use beaker_collage::pose::Habitat;
use beaker_collage::reason::{Reason, Source};
use beaker_collage::{foot, Bird, Scenery};

use super::{
    drop_misfits, drop_repeated, fault, find_pair, full, needs_of, pick, Fault, Has, Player, FEW,
    LEFT_OUT, SHORTEST_TRIP,
};
use crate::dice::{For, Own};
use crate::pace::Way;
use crate::scene::habit::{hidden_feet, Habit, Role, View};
use crate::scene::stage::Stage;
use crate::scene::{Choice, Plot};
use crate::skin::Skin;

pub(super) struct Cast<'a> {
    /// Those that are there, in the order of their keys. So the same birds have the same places in any order of the list.
    pub players: Vec<Player<'a>>,
    /// The positions of these in the list, and the others that could be there. Both begin with the best one.
    pub ranks: Vec<usize>,
    pub later: Vec<Player<'a>>,
    /// Who flies away, as which bird if there is such a photo, and when, in the time of the birds.
    pub journeys: Vec<(usize, Option<Player<'a>>, Vec<[f32; 2]>)>,
    /// Whether nobody flies, because all birds rest.
    pub rests: bool,
    pub most: usize,
    pub left_out: Vec<(usize, Reason)>,
}

impl<'a> Player<'a> {
    /// A bird with this position in the list, and all that is known about it before it has a place.
    pub fn new(
        bird: usize,
        photo: &'a Bird,
        skin: &'a Skin,
        key: u32,
        choice: &'a Choice,
        stage: Option<&Stage>,
    ) -> Self {
        let (role, reasons) = Role::of(photo, &skin.rig);
        let (view, why_view) = View::of(photo, &skin.rig);
        let bounds = Rect::around(photo.outline.extremes.iter().copied());
        let place = choice.places.get(&bird);
        let exact = place.and_then(|place| place.height);
        let mut player = Player {
            bird,
            key,
            photo,
            own: Own::new(choice.seed, key),
            is_wanted: choice.wanted.contains(&bird) || place.is_some_and(|one| one.at.is_some()),
            role,
            own_role: role,
            habit: Habit::of(photo),
            view,
            why_view,
            skin,
            bounds,
            feet: hidden_feet(photo),
            sits_on: skin.rig.legs.is_empty().then(|| foot(photo)),
            size: 0.0,
            flaw: None,
            reasons,
            why_size: None,
            ways: Vec::new(),
            wish: choice
                .lively
                .allow(choice.wishes.get(&bird).copied().unwrap_or_default()),
            leaves: false,
            place,
            fixed: None,
            is_free: false,
            exact: exact.map(|part| part / bounds.size().y.max(f32::MIN_POSITIVE)),
            hops: Vec::new(),
            perch: None,
            is_up: false,
            is_flat: false,
            was: None,
            why_stays: None,
            is_extra: false,
        };
        player.go_on(stage);
        (player.ways, player.why_stays) = player.ways(choice.plot);
        player.is_extra =
            choice.plot == Plot::Rest && player.role == Role::Fly && !player.is_placed();
        let stays = |way: &Way| matches!(way, Way::Stay | Way::Drift | Way::Sit);
        let is_away = choice.journeys.contains_key(&bird);
        if (is_away || player.is_placed()) && player.role != Role::Fly {
            // It stays where somebody has put it, or comes back to there.
            (player.ways).retain(|way| stays(way) || *way == Way::Leave && !is_away);
        }
        // If there is only one, nobody has to choose it. Whether a bird from the ground can sit on something depends on the stage.
        let is_open = |way: &Way| player.role == Role::Walk && *way == Way::Sit;
        let can = |way: &Way| player.ways.len() > 1 && player.ways.contains(way) || is_open(way);
        player.wish.way = player.wish.way.filter(can);
        if player.wish.way == Some(Way::Leave) {
            player.leaves = true;
            player.wish.way = player.ways.iter().copied().find(stays);
        }
        if player.is_placed() {
            player.wish.side = None;
            // Somebody who passes by would rarely be there.
            let circles = player.ways.contains(&Way::Circle).then_some(Way::Circle);
            player.wish.way = player.wish.way.or(circles);
        }
        player
    }
}

impl<'a> Cast<'a> {
    /// Takes away birds that only count for the stage and the sizes until they come.
    pub fn wait_for(&mut self, coming: &[usize]) {
        let is_there = |bird: &usize| !coming.contains(bird);
        self.players.retain(|player| is_there(&player.bird));
        self.later.retain(|player| is_there(&player.bird));
        self.left_out.retain(|(bird, _)| is_there(bird));
        self.journeys.retain(|(who, flying, _)| {
            is_there(who) && flying.iter().all(|flying| is_there(&flying.bird))
        });
    }

    /// Chooses among all birds of the list. `stage` is there if somebody has chosen it, or if the last attempt has shown that some
    /// birds have no place there. `seats` is what birds can sit on, and there is no room for the birds of `no_room`.
    pub fn new(
        all: Vec<Player<'a>>,
        choice: &Choice,
        stage: Option<&Stage>,
        seats: &[Perch],
        no_room: &[(usize, Reason)],
    ) -> Self {
        // These are only other pictures of birds that leave.
        let flying =
            |player: &Player| (choice.journeys.values()).any(|one| one.flying == Some(player.bird));
        let (doubles, mut players): (Vec<_>, Vec<_>) = all.into_iter().partition(flying);
        let mut left_out = Vec::new();
        players.retain(|player| {
            let is_there = choice.there.contains(&player.bird);
            let is_there = is_there && !player.is_placed() && player.was.is_none();
            if is_there {
                let why = Reason::new("In the background already", Source::Stage, LEFT_OUT);
                let why = why.because("it is in the background already");
                left_out.push((player.bird, why));
            }
            !is_there
        });
        players.sort_by_key(|player| player.key);
        let has_heads = has_heads(&players);
        let fault = |player: &Player| fault(player.photo, player.role, has_heads);
        let has = stage.map(|stage| Has::of(stage, seats));
        left_out.extend(drop_repeated(&mut players, choice, |player| {
            let is_fine = fault(player).is_none() && has.is_none_or(|has| has.suits(player));
            (player.is_sure(), is_fine, player.worth())
        }));
        // As long as more birds come, there can be better ones.
        let waits = choice.expected > 0 && choice.coming.is_empty();
        left_out.extend(drop_faulty(&mut players, waits, fault));
        if let Some(has) = has {
            left_out.extend(drop_misfits(&mut players, has));
        }
        players.retain(|player| !no_room.iter().any(|(bird, _)| *bird == player.bird));

        let rests =
            choice.plot == Plot::Rest && players.iter().any(|player| player.role != Role::Fly);
        if !rests {
            players
                .iter_mut()
                .for_each(|player| player.is_extra = false);
        }
        let speed = choice.lively.possible().speed;
        let mut journeys = Vec::from_iter(choice.journeys.iter().filter_map(|(who, journey)| {
            let flying = match journey.flying {
                Some(bird) => Some(doubles.iter().find(|one| one.bird == bird)?.clone()),
                None => None,
            };
            let times = journey.away.iter();
            let times = times.map(|times| times.map(|time| time * speed));
            Some((*who, flying, times.collect()))
        }));
        let mut chosen = None;
        // Birds in the air don't rest. One of them can be the same bird as one that does.
        let (mut flying, mut players): (Vec<_>, Vec<_>) =
            (players.into_iter()).partition(|player| player.is_extra);
        let is_new = players.iter().all(|player| player.was.is_none());
        let has_time = choice.seconds * speed >= SHORTEST_TRIP;
        // If somebody wants certain birds to leave, no others do.
        let is_open = players.iter().all(|player| !player.leaves);
        let resting = players.iter().filter(|player| is_open || player.leaves);
        let pair =
            find_pair(resting, &flying).filter(|_| is_new && journeys.is_empty() && has_time);
        if let Some((who, k)) = pair {
            chosen = Some(who);
            journeys.push((who, Some(flying.swap_remove(k)), Vec::new()));
        }
        for one in players.iter().filter(|one| one.leaves && has_time) {
            if !journeys.iter().any(|(who, ..)| *who == one.bird) {
                journeys.push((one.bird, None, Vec::new()));
            }
        }
        left_out.extend(flying.iter().map(Player::not_at_rest));

        // Nobody with a place is left out.
        let count = |is_one: fn(&Player) -> bool| players.iter().filter(|one| is_one(one)).count();
        let there = count(|one| one.was.is_some()).min(choice.most);
        let most = choice.most.max(there).max(count(|one| one.is_placed()));
        let (ranks, later) = pick(&mut players, most, chosen);
        left_out.extend(later.iter().map(|player| (player.bird, full(most))));
        Self {
            players,
            ranks,
            later,
            journeys,
            rests,
            most,
            left_out,
        }
    }

    /// The stage for these birds, the pictures that suit them, and why it is that stage. `is_chosen` is whether it was a person who
    /// has chosen it, and not beaker.
    pub fn stage(&self, stage: Option<&Stage>, is_chosen: bool) -> (Stage, Vec<Scenery>, Reason) {
        let mut habitats: Vec<(Habitat, usize)> = Vec::new();
        for player in &self.players {
            if let Some(habitat) = player.photo.about.habitat {
                match habitats.iter_mut().find(|(known, _)| *known == habitat) {
                    Some((_, count)) => *count += 1,
                    None => habitats.push((habitat, 1)),
                }
            }
        }
        let needs = needs_of(&self.players);
        let suiting = Stage::suiting(needs, &habitats);
        let pictures = suiting.iter().filter_map(|one| one.scenery).collect();
        // The same bird decides if others come, as long as its key is the lowest one.
        let choose = || {
            let dice = self.players.first().map(|one| one.own.dice(For::Stage));
            Stage::choose(needs, &habitats, dice.unwrap_or(Dice::new(0)))
        };
        let stage = stage.cloned().unwrap_or_else(choose);
        let known = match stage.scenery {
            Some(_) => "A chosen picture",
            None => "Your own photo",
        };
        let why = match is_chosen {
            true => Reason::new(known, Source::Person, "It is behind the birds"),
            false => stage.why(needs, &habitats, self.players.len()),
        };
        (stage, pictures, why)
    }
}

/// Whether the heads of most birds can be seen.
pub(super) fn has_heads(players: &[Player]) -> bool {
    let heads = players.iter().filter(|player| player.photo.head.is_some());
    2 * heads.count() > players.len()
}

/// Takes away birds with a fault, unless somebody wants them or there are few others and nobody `waits` for more. Returns them with
/// the reasons.
fn drop_faulty(
    players: &mut Vec<Player>,
    waits: bool,
    fault: impl Fn(&Player) -> Option<Fault>,
) -> Vec<(usize, Reason)> {
    let faults = Vec::from_iter(players.iter().map(fault));
    let without = faults.iter().filter(|fault| fault.is_none()).count();
    let is_small = |fault: &Option<Fault>| fault.as_ref().is_some_and(|fault| !fault.is_large);
    // Birds with a large fault are better than nothing.
    let shows_large = without == 0 && !faults.iter().any(is_small);
    let mut faults = faults.into_iter();
    let mut left_out = Vec::new();
    players.retain_mut(|player| {
        let Some(fault) = faults.next().flatten() else {
            return true;
        };
        let has_few = shows_large || !fault.is_large && without < FEW;
        let is_shown = player.is_sure() || has_few && !waits;
        if is_shown {
            player.flaw = Some(fault.but_shown(player.is_wanted));
        } else {
            let why = Reason::new(fault.known, fault.from, LEFT_OUT);
            left_out.push((player.bird, why.because(fault.because)));
        }
        is_shown
    });
    left_out
}
