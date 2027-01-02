//! What beaker decides about a collage when a person has left it open: for how many birds the design is, the paper, and the
//! special birds. Everything is decided here, once and early, and stays in `Decided`, because a person looks at the collage
//! while more birds come.

use std::collections::BTreeSet;

use beaker::collage::ground::{pale, suiting};
use beaker::collage::{Bird, Favorites};
use beaker::sort::{gather, Sort};

use super::cast::{best_first, Seat};
use super::Collages;
use crate::collage::Kind;
use crate::view::Cx;

/// The special birds are chosen among so many.
pub const ENOUGH: usize = 5;
/// So many have to do if beaker has waited for the first number of seconds, and whatever is there after the second one, even if
/// these are only round pieces of photos. Otherwise, the speed of the device doesn't matter.
const FEWER: usize = 3;
const PATIENCE: [f64; 2] = [4.0, 8.0];
/// Cutouts that were made before come one right after the other. As long as no pause is longer, beaker waits for all birds if no
/// more are to be found, and arranges them together. So whoever opens the collage again sees the same one.
const PAUSE: f64 = 0.5;
/// How many strong colors are offered as paper.
const COLORS: usize = 4;

impl Collages {
    /// Decides what is not decided yet, as soon as enough birds are cut out. No picture that needs a decision is made before it.
    pub fn decide(&mut self, cx: &Cx, time: f64) {
        let has_colors = !self.choice.decided.colors.is_empty();
        let kinds = self.without_special_bird();
        if has_colors && kinds.is_empty() || self.ready().is_empty() {
            self.since = None;
            return;
        }
        let waited = time - *self.since.get_or_insert(time);
        if self.come_quickly(time, waited) {
            return;
        }
        let small = |cast: &super::Cast, birds: &[(u32, u32)]| {
            let birds = birds.iter().map(|(_, bird)| cast.judged(*bird));
            birds.collect::<Vec<Bird>>()
        };
        if !has_colors {
            // One bird, two birds and more have different designs, so nobody decides after the first of two.
            let count = self.count();
            let needed = if count > 2 { 1 } else { count };
            let Some(birds) = self.candidates(cx, needed, waited, true) else {
                return;
            };
            let birds = small(&self.cast, &birds);
            let birds = Vec::from_iter(&birds);
            let strong = suiting(&birds).into_iter().take(COLORS);
            let decided = &mut self.choice.decided;
            decided.count = count;
            decided.colors = [pale(&birds)].into_iter().chain(strong).collect();
            self.sceneries.clear();
            self.offered.clear();
        }
        if let Some(seats) = self.first_birds(cx, waited, true) {
            let birds = small(&self.cast, &seats);
            let favorites = Favorites::among(&birds);
            for kind in kinds {
                let its = match kind {
                    Kind::Branch => {
                        let seed = self.choice.recipe.tuning(kind).seed;
                        favorites.on_branch(self.count(), seed)
                    }
                    _ => favorites.of(&kind.design()),
                };
                let its = its.into_iter().map(|k| seats[k].0).collect();
                self.choice.decided.stars.insert(kind, its);
            }
        }
        // "Undo" goes back to what was chosen before this, but not to another decision.
        let now = self.choice.decided.clone();
        let before = self.before.iter_mut().chain(&mut self.past);
        for old in before.map(|(choice, _)| &mut choice.decided) {
            if old.colors.is_empty() {
                (old.count, old.colors) = (now.count, now.colors.clone());
            }
            if old.stars.is_empty() {
                old.stars.clone_from(&now.stars);
            }
        }
    }

    /// Whether it is better to wait for all cutouts, because they come one right after the other.
    pub fn come_quickly(&mut self, time: f64, waited: f64) -> bool {
        let seats = self.seats();
        let left = seats.iter().filter(|seat| seat.waits).count();
        if left != self.last_cut.0 || waited == 0.0 {
            self.last_cut = (left, time);
        }
        let is_quick = time - self.last_cut.1 < PAUSE && waited < PATIENCE[0];
        !self.is_growing && left > 0 && is_quick
    }

    /// The designs that need a special bird and have none, because it is not decided yet or has left the collage.
    fn without_special_bird(&self) -> Vec<Kind> {
        let seats = self.seats().into_iter().filter(|seat| seat.out.is_none());
        let there: BTreeSet<u32> = gather(seats.map(|seat| seat.id));
        let stars = &self.choice.decided.stars;
        let has_one = |kind: &Kind| {
            let mut its = stars.get(kind).into_iter().flatten();
            its.any(|seat| there.contains(seat))
        };
        let count = self.count();
        let kinds = Kind::ALL.into_iter();
        let kinds = kinds.filter(|kind| kind.has_special(count) && !has_one(kind));
        kinds.collect()
    }

    /// Whether everything is decided that the picture of a design needs. Those in which every bird has one place only need their
    /// paper, and the first picture of others needs a few birds.
    pub fn is_decided(&self, kind: Kind) -> bool {
        let decided = &self.choice.decided;
        if kind.has_special(self.count()) {
            !self.special_in(kind).is_empty()
        } else if self.choice.recipe.places(kind, 1) > 0 {
            !decided.colors.is_empty()
        } else {
            !decided.stars.is_empty()
        }
    }

    /// The birds for which beaker decides what stays when more of them come, after so many seconds. For some decisions, they don't
    /// have to be cut out.
    pub fn first_birds(&self, cx: &Cx, waited: f64, are_cut: bool) -> Option<Vec<(u32, u32)>> {
        let sure = self.present() + self.cast.to_come(cx);
        self.candidates(cx, ENOUGH.min(sure), waited, are_cut)
    }

    /// The birds among which beaker chooses, with their seats. These are the first `count` birds, or all of them if all are cut out
    /// and no more come. `None` if it is better to wait for cutouts, after so many seconds.
    fn candidates(
        &self,
        cx: &Cx,
        count: usize,
        waited: f64,
        are_cut: bool,
    ) -> Option<Vec<(u32, u32)>> {
        let seats = self.in_order(cx);
        let is_settled = |seat: &Seat| seat.shown.is_some() && !(are_cut && seat.next.is_some());
        let has_all = !self.is_growing && seats.iter().all(is_settled);
        let [is_late, is_too_late] = PATIENCE.map(|most| waited > most);
        let count = if is_late { count.min(FEWER) } else { count };
        let first = if has_all { seats.len() } else { count };
        let is_enough = seats.len() >= count && seats.iter().take(first).all(is_settled);
        if !is_enough && !is_too_late {
            return None;
        }
        let ready = seats.iter().filter_map(|seat| Some((seat.id, seat.shown?)));
        let ready = Vec::from_iter(ready);
        let mut best = ready.clone();
        best.retain(|(_, bird)| !are_cut || self.cast.is_cut(*bird));
        if best.is_empty() {
            best = ready;
        }
        best.truncate(first);
        (!best.is_empty()).then_some(best)
    }

    /// The seats with birds, in the order in which beaker looks at them: that of the photos as long as more are analyzed, and then
    /// those with the best photos first. So the decision doesn't depend on which cutout is there first. Nothing depends on a bird that
    /// is not whole, unless there are no others.
    pub fn in_order(&self, cx: &Cx) -> Vec<Seat> {
        let mut seats = self.seats();
        let has_others = seats.iter().any(|seat| !seat.is_flawed);
        seats.retain(|seat| seat.out.is_none() && !(seat.is_flawed && has_others));
        let item = |seat: &Seat| self.cast.item(seat.id);
        if self.is_growing {
            seats.order_by_key(item);
        } else {
            let ranked = best_first(cx.collection, seats.iter().map(item).collect());
            seats.order_by_key(|seat| ranked.iter().position(|one| *one == item(seat)));
        }
        seats
    }
}
