//! Which birds are in the collage. Each bird gets a number, which it keeps as long as the photos are open, so that it
//! stays the same bird while others are found, cut out or chosen.
//!
//! Beaker only chooses whole birds. Only the cutout shows whether something is missing, and making one takes a while, so it
//! tries the best bird of a species or series first, and then the next ones. Until one of them is whole, the round piece of
//! the first one stays in its seat, so that nothing else moves.
//!
//! While photos are being analyzed, each bird joins the others with the best photo of its series, and keeps it. A better photo
//! of the same species that comes later is no reason to change the collage, but Shuffle takes it.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use beaker::collage::{About, Bird, Decoration, Flaw};
use beaker::sort::{gather, Sort};
use beaker::species::Rank;
use image::{Rgba, RgbaImage};

use crate::collage::cutouts::{Cut, Cutout, NoCutout};
use crate::collage::{reason, Source};
use crate::collection::{merit, Collection, Item, Photo, Query};
use crate::view::Cx;

/// More birds than this would be too small to look at.
const MOST: usize = 40;
const MOST_ON_PHONE: usize = 24;
/// With fewer species, several photos of each make a better collage.
const FEW: usize = 5;
/// Instead of the position of a photo, for the numbers of decorations.
const DECORATIONS: usize = usize::MAX - 1;
/// How many birds of a species or a series are tried until one is whole.
const TRIES: usize = 4;
/// A bird joins before all photos of its series are analyzed if so many of them are.
const SHOTS: usize = 6;
/// A bird touches the edge of its photo if less than this fraction of the photo is between them.
const EDGE: f32 = 0.005;

/// What there is to show of a bird.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Picture {
    None,
    /// A round piece of the photo.
    Round,
    Cut,
}

/// What is known about the cutout of a bird.
#[derive(Debug, Clone, PartialEq)]
enum Known {
    Nothing,
    /// There is one, which shows what is missing.
    Cut(Option<Flaw>),
    /// There is none, and why.
    Failed(&'static str),
    /// The model doesn't work, for this reason. The round piece has to do until a person wants another attempt.
    NoModel(String),
}

struct Member {
    item: Item,
    picture: Picture,
    known: Known,
    /// Whether beaker has looked for its joints.
    knows_joints: bool,
    /// How many times as many pixels its cutout has from side to side as the small copy in `Cast::birds`.
    scale: f32,
}

/// What happens to birds that beaker finds while the collage is open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum New {
    /// They wait until a person asks for them.
    Wait,
    /// They join the others, which all stay.
    Join,
    /// No more photos come. Those that are still missing join all at once, and second photos of a species leave, as soon as
    /// all pictures are there. See `Cast::complete`.
    Complete,
}

/// A place for a bird in the collage.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Seat {
    /// The number of the bird that was meant for it first. See `collage::Choice`.
    pub id: u32,
    /// The bird that has it.
    pub bird: u32,
    /// The bird whose picture is there. This is another one until that of `bird` is made.
    pub shown: Option<u32>,
    /// Why beaker leaves it empty.
    pub out: Option<&'static str>,
    /// The bird that has to be cut out before this is final.
    pub next: Option<u32>,
}

#[derive(Default)]
pub struct Cast {
    /// By their numbers.
    members: Vec<Member>,
    /// Small copies of the birds, also by their numbers.
    pub birds: Vec<Bird>,
    /// The seats that beaker proposes, in the order in which their birds were found.
    pub offered: Vec<u32>,
    /// Those that it proposes in their place when all of these birds are cut out. Until then, nobody comes or leaves.
    pub coming: Option<Vec<u32>>,
    /// The birds that beaker tries for a seat, best first.
    tries: BTreeMap<u32, Vec<u32>>,
    /// In whose place a bird has come. That one is shown until there is a picture of the new one.
    before: BTreeMap<u32, u32>,

    /// The birds that beaker would propose if it looked again, and those that it has proposed.
    next: Vec<Vec<Item>>,
    taken: Vec<Vec<Item>>,
    /// For every bird of which there is at most one in the collage, the species or the series for which that one stands.
    groups: HashMap<Item, usize>,
    /// The series of which not all photos are analyzed yet, and how many are.
    unfinished: HashMap<usize, usize>,
    /// Whether the birds are one of each species or one of each series.
    pub by: Source,
    /// The best of those that have to be asked for.
    pub new: Vec<Item>,
    /// How many birds there can be.
    most: usize,
    seen: Option<(u64, Query, Source)>,

    /// Goes up when a bird that has come for another one is cut out, and gets its final place there.
    pub fits: u32,
    /// The seats that stay empty if none of their birds is whole.
    settled: BTreeSet<u32>,
    /// No bird is whole, so the best ones are shown as they are.
    takes_all: bool,
    /// Whether joints have come since `joints` went up.
    has_new_joints: bool,
    /// Goes up when birds have got their joints, once for all birds in the collage.
    pub joints: u32,
    /// These birds get no picture, although they are being cut out.
    #[cfg(test)]
    held_back: Vec<u32>,
}

impl Cast {
    pub fn item(&self, number: u32) -> Item {
        self.members[number as usize].item
    }

    /// The number of a bird, if it has one.
    pub fn known(&self, item: Item) -> Option<u32> {
        let known = self.members.iter().position(|member| member.item == item);
        known.map(|number| number as u32)
    }

    pub fn number(&mut self, item: Item) -> u32 {
        self.known(item).unwrap_or_else(|| {
            self.members.push(Member {
                item,
                picture: Picture::None,
                known: Known::Nothing,
                knows_joints: false,
                scale: 1.0,
            });
            self.members.len() as u32 - 1
        })
    }

    /// The number of a decoration, which is moved and turned like a bird.
    pub fn decoration(&mut self, decoration: Decoration) -> u32 {
        let number = self.number(Item::bird(DECORATIONS, decoration as usize));
        if self.birds.get(number as usize).is_none() {
            self.keep(number, nobody());
        }
        number
    }

    /// Remembers what a bird or a decoration looks like.
    pub fn keep(&mut self, number: u32, bird: Bird) {
        while self.birds.len() <= number as usize {
            self.birds.push(nobody());
        }
        self.birds[number as usize] = bird;
    }

    fn has_picture(&self, number: u32) -> bool {
        self.members[number as usize].picture != Picture::None
    }

    pub fn is_cut(&self, number: u32) -> bool {
        self.members[number as usize].picture == Picture::Cut
    }

    /// The small copy of a bird, which says how many pixels the bird really has.
    pub fn judged(&self, number: u32) -> Bird {
        let mut bird = self.birds[number as usize].clone();
        bird.unit *= self.members[number as usize].scale;
        bird
    }

    /// Whether beaker would not choose this bird, because it is not whole or cannot be cut out.
    fn is_rejected(&self, number: u32) -> bool {
        self.flaw(number).is_some()
    }

    /// What is wrong with a bird, as far as its cutout shows it.
    pub fn flaw(&self, number: u32) -> Option<&'static str> {
        match self.members[number as usize].known {
            Known::Nothing | Known::NoModel(_) => None,
            Known::Cut(flaw) => flaw.map(reason),
            Known::Failed(why) => Some(why),
        }
    }

    /// Why the model doesn't work, if birds have no cutout because of that.
    pub fn problem(&self) -> Option<&str> {
        self.members.iter().find_map(|member| match &member.known {
            Known::NoModel(problem) => Some(problem.as_str()),
            _ => None,
        })
    }

    /// Gives these birds another attempt.
    pub fn try_again(&mut self) {
        for member in &mut self.members {
            if matches!(member.known, Known::NoModel(_)) {
                member.known = Known::Nothing;
            }
        }
    }

    /// The birds that beaker tries for a seat, without those that a person has given a seat of their own.
    fn tries<'a>(
        &'a self,
        seat: u32,
        seats: &'a [u32],
        wanted: &'a BTreeSet<u32>,
    ) -> impl Iterator<Item = u32> + 'a {
        let others = self.tries.get(&seat).map_or(&[][..], |tries| &tries[1..]);
        let is_free = |bird: &u32| !(wanted.contains(bird) && seats.contains(bird));
        [seat]
            .into_iter()
            .chain(others.iter().copied().filter(is_free))
    }

    /// Whether a seat may have an incomplete bird.
    fn takes_any(&self, seat: u32, wanted: &BTreeSet<u32>) -> bool {
        self.takes_all || wanted.contains(&seat)
    }

    /// Which birds have these seats.
    pub fn seats(&self, seats: &[u32], wanted: &BTreeSet<u32>) -> Vec<Seat> {
        let mut all = Vec::from_iter(seats.iter().map(|&id| {
            if self.takes_any(id, wanted) {
                self.own_seat(id)
            } else {
                self.seat(id, seats, wanted)
            }
        }));
        // A bird can have come back while another one still waits in its place.
        let is_there = |seat: &&Seat| seat.shown == Some(seat.bird);
        let there: BTreeSet<u32> = gather(all.iter().filter(is_there).map(|seat| seat.bird));
        for seat in &mut all {
            let is_other = |shown: &u32| *shown != seat.bird && there.contains(shown);
            if seat.shown.as_ref().is_some_and(is_other) {
                seat.shown = None;
            }
        }
        all
    }

    /// Whether beaker has left a seat empty, although it could have had this bird.
    pub fn is_empty_for(&self, seat: &Seat, bird: u32) -> bool {
        let tries = self.tries.get(&seat.id);
        seat.out.is_some() && tries.is_some_and(|tries| tries.contains(&bird))
    }

    /// The seat of a bird that a person has chosen.
    fn own_seat(&self, id: u32) -> Seat {
        let mut shown = Some(id);
        for _ in 0..=self.before.len() {
            shown = shown.and_then(|bird| match self.has_picture(bird) {
                true => Some(bird),
                false => self.before.get(&bird).copied(),
            });
        }
        let (mut out, mut next) = (None, None);
        match self.members[id as usize].known {
            Known::Failed(why) if !self.has_picture(id) => out = Some(why),
            Known::Nothing => next = Some(id),
            // The cutout of an incomplete bird was not kept.
            Known::Cut(_) if !self.is_cut(id) => next = Some(id),
            _ => {}
        }
        Seat {
            id,
            bird: id,
            shown: shown.filter(|&bird| out.is_none() && self.has_picture(bird)),
            out,
            next,
        }
    }

    /// A seat for which beaker chooses.
    fn seat(&self, id: u32, seats: &[u32], wanted: &BTreeSet<u32>) -> Seat {
        let tries = Vec::from_iter(self.tries(id, seats, wanted));
        let best = tries.iter().position(|&bird| !self.is_rejected(bird));
        let tried = &tries[..best.map_or(tries.len(), |best| best + 1)];
        let best = best.map(|best| tries[best]);
        let is_unknown = |bird: &u32| self.members[*bird as usize].known == Known::Nothing;
        let next = best.filter(is_unknown);
        let has_picture = |bird: &u32| self.has_picture(*bird);
        let shown = best.filter(|bird| next.is_none() && has_picture(bird));
        let shown = shown.or_else(|| tried.iter().copied().find(has_picture));
        let is_over = best.is_none() && (shown.is_none() || self.settled.contains(&id));
        Seat {
            id,
            bird: shown.or(best).unwrap_or(id),
            shown: shown.filter(|_| !is_over),
            out: self.flaw(id).filter(|_| is_over),
            next,
        }
    }

    /// How many birds have their final picture, and how many there are.
    pub fn cut(&self, seats: &[Seat]) -> [usize; 2] {
        let there = seats.iter().filter(|seat| seat.out.is_none());
        let is_done = |seat: &&Seat| seat.next.is_none();
        [there.clone().filter(is_done).count(), there.count()]
    }

    /// Of how many cutouts beaker knows the joints, as far as it finds any, and how many cutouts there are.
    pub fn joined(&self, seats: &[Seat]) -> [usize; 2] {
        let birds = || seats.iter().filter_map(|seat| seat.shown);
        let birds = || birds().filter(|bird| self.is_cut(*bird));
        let is_done = |bird: &u32| self.members[*bird as usize].knows_joints;
        [birds().filter(is_done).count(), birds().count()]
    }

    /// Whether nothing more is to come for these seats.
    pub fn is_complete(&self, seats: &[Seat], with_joints: bool) -> bool {
        let is_all = |[done, all]: [usize; 2]| done == all;
        is_all(self.cut(seats)) && (!with_joints || is_all(self.joined(seats)))
    }

    /// How many of these birds have no cutout because the model doesn't work.
    pub fn without_model(&self, seats: &[Seat]) -> usize {
        let known = |seat: &Seat| &self.members[seat.bird as usize].known;
        let is_one = |seat: &&Seat| matches!(known(seat), Known::NoModel(_));
        seats.iter().filter(is_one).count()
    }

    /// Looks which birds there are. `seats` are those of the collage, if they are not the offered ones. Birds with the seats
    /// `special` don't leave because of another photo of them.
    pub fn look(
        &mut self,
        cx: &Cx,
        source: Source,
        seats: Option<&[u32]>,
        new: New,
        special: &[u32],
    ) {
        self.most = most(cx);
        let now = (cx.collection.version(), cx.query.clone(), source);
        if self.seen.as_ref() != Some(&now) {
            if self.seen.as_ref().is_some_and(|seen| seen.2 != source) {
                self.offered.clear();
                self.taken.clear();
            }
            self.propose_from(cx, source);
            self.seen = Some(now);
            self.coming = None;
        }
        match new {
            New::Join => self.join(cx),
            _ if self.offered.is_empty() => {
                if self.next != self.taken {
                    self.offered = self.best();
                    self.taken.clone_from(&self.next);
                }
            }
            New::Complete if self.next != self.taken => {
                if self.coming.is_none() {
                    let offered = self.offered.clone();
                    self.coming = Some(self.completed(&offered, special));
                }
            }
            _ => self.coming = None,
        }
        self.new = match new {
            New::Wait => self.missing(cx, seats),
            _ => Vec::new(),
        };
    }

    /// Notes what beaker would choose now.
    fn propose_from(&mut self, cx: &Cx, source: Source) {
        let collection = cx.collection;
        let (by, groups) = proposed(cx, source);
        self.by = by;
        let all = groups.iter().enumerate();
        let all = all.flat_map(|(k, items)| items.iter().map(move |item| (*item, k)));
        self.groups = all.collect();
        self.next = chosen(cx, by, groups);
        self.unfinished.clear();
        if cx.status.is_working() {
            let is_left = |photo: &Photo| !photo.is_analyzed() && photo.problem.is_none();
            let photos = || collection.photos.iter().enumerate();
            for (photo, _) in photos().filter(|(_, photo)| is_left(photo)) {
                self.unfinished.insert(collection.first_of(photo), 0);
            }
            for (photo, _) in photos().filter(|(_, photo)| !is_left(photo)) {
                let count = self.unfinished.get_mut(&collection.first_of(photo));
                count.into_iter().for_each(|count| *count += 1);
            }
        }
    }

    /// Takes the birds that were to come. Without the model, some can have no picture, and then those before stay.
    pub fn complete(&mut self, wanted: &BTreeSet<u32>) {
        self.taken.clone_from(&self.next);
        if let Some(mut coming) = self.coming.take() {
            // In the meantime, birds can have taken free places, and the seats have their order.
            let place = |seat: &u32| self.offered.iter().position(|one| one == seat);
            coming.order_by_key(|seat| place(seat).unwrap_or(usize::MAX));
            let is_ready = |seat: Seat| seat.out.is_some() || seat.shown.is_some();
            if self.seats(&coming, wanted).into_iter().all(is_ready) {
                self.offered = coming;
            }
        }
    }

    /// The birds that beaker would propose now, but that are not there. Another photo of one that is there is not new.
    fn missing(&self, cx: &Cx, seats: Option<&[u32]>) -> Vec<Item> {
        let there = self.offered.iter().chain(seats.into_iter().flatten());
        let group = |item: Item| match self.by {
            Source::Series => cx.collection.first_of(item.photo),
            _ => cx.collection.same(item),
        };
        let there = HashSet::<usize>::from_iter(there.map(|&bird| group(self.item(bird))));
        let first = self.next.iter().map(|tries| tries[0]);
        first
            .filter(|item| !there.contains(&group(*item)))
            .collect()
    }

    /// How many birds can still join those that are there: one for each series that is not finished, and those that wait.
    pub fn to_come(&self, cx: &Cx) -> usize {
        let missing = self.missing(cx, None);
        let there = self.offered.iter().map(|&seat| self.item(seat));
        let there = there.chain(missing.iter().copied());
        let there = there.map(|item| cx.collection.first_of(item.photo));
        let there = HashSet::<usize>::from_iter(there);
        let others = self.unfinished.keys();
        missing.len() + others.filter(|series| !there.contains(series)).count()
    }

    /// Adds the birds that are missing, and changes nothing else. Those whose series goes on wait for better photos. A bird of a
    /// species that is there already would have to leave again, so if others have names, those without one wait for theirs.
    fn join(&mut self, cx: &Cx) {
        let has_name = |item: &Item| {
            let birds = cx.collection.photos[item.photo].birds();
            let bird = item.bird.and_then(|bird| birds.get(bird));
            bird.is_some_and(|bird| bird.species.is_some())
        };
        let will_have_names = cx.status.unnamed > 0 && cx.status.nameless.is_none();
        let waits_for_names = will_have_names && self.next.iter().any(|tries| has_name(&tries[0]));
        let goes_on = |item: &Item| {
            let analyzed = self.unfinished.get(&cx.collection.first_of(item.photo));
            analyzed.is_some_and(|count| *count < SHOTS)
        };
        let mut new = self.missing(cx, None);
        new.retain(|item| !goes_on(item) && (!waits_for_names || has_name(item)));
        new.truncate(self.most.saturating_sub(self.offered.len()));
        for item in new {
            let tries = self.next.iter().find(|tries| tries[0] == item).cloned();
            let seat = self.seat_for(tries.unwrap_or(vec![item]));
            self.offered.push(seat);
        }
    }

    /// The same collage with the birds that are missing. Of two photos of a bird, the one that is `special` stays, or else the
    /// first. All others stay as they are.
    pub fn completed(&mut self, seats: &[u32], special: &[u32]) -> Vec<u32> {
        let mut there = HashSet::new();
        let mut first = seats.to_vec();
        first.order_by_key(|seat| !special.contains(seat));
        let stays = first.into_iter().filter(|seat| {
            let group = self.groups.get(&self.item(*seat));
            group.is_some_and(|group| there.insert(*group) || special.contains(seat))
        });
        let stays = BTreeSet::from_iter(stays);
        let mut all = seats.to_vec();
        all.retain(|seat| stays.contains(seat));
        let is_new = |tries: &&Vec<Item>| {
            let group = self.groups.get(&tries[0]);
            group.is_some_and(|group| !there.contains(group))
        };
        let new = Vec::from_iter(self.next.iter().filter(is_new).cloned());
        let room = self.most.saturating_sub(all.len());
        all.extend(new.into_iter().take(room).map(|tries| self.seat_for(tries)));
        all
    }

    /// Gives a seat to each species or series that beaker would choose now, with its best photo.
    pub fn best(&mut self) -> Vec<u32> {
        let next = self.next.clone().into_iter();
        next.map(|tries| self.seat_for(tries)).collect()
    }

    /// The seat of the first of these birds. The others are tried if it is not whole.
    fn seat_for(&mut self, tries: Vec<Item>) -> u32 {
        let tries = Vec::from_iter(tries.into_iter().map(|item| self.number(item)));
        let seat = tries[0];
        if self.tries.get(&seat) != Some(&tries) {
            self.settled.remove(&seat);
            self.tries.insert(seat, tries);
        }
        seat
    }

    /// A bird comes in the place of another one.
    pub fn swap(&mut self, before: u32, bird: u32) {
        self.before.insert(bird, before);
    }

    /// The birds that have to be cut out for these seats.
    pub fn ask(
        &mut self,
        collection: &Collection,
        seats: &[u32],
        wanted: &BTreeSet<u32>,
        with_joints: bool,
    ) -> Vec<Cut> {
        let is_out = |&seat: &u32| {
            let mut tries = self.tries(seat, seats, wanted);
            !wanted.contains(&seat) && tries.all(|bird| self.is_rejected(bird))
        };
        self.takes_all = !seats.is_empty() && seats.iter().all(is_out);
        let cuts = self.missing_cuts(collection, seats, wanted, with_joints);
        if cuts.is_empty() {
            self.settled.extend(seats);
        }
        cuts
    }

    /// The birds that `Shuffle` would take and that are not in the collage, because nobody should have to wait for them then.
    pub fn ask_ahead(
        &mut self,
        collection: &Collection,
        wanted: &BTreeSet<u32>,
        with_joints: bool,
    ) -> Vec<Cut> {
        let best = self.best();
        self.missing_cuts(collection, &best, wanted, with_joints)
    }

    fn missing_cuts(
        &self,
        collection: &Collection,
        seats: &[u32],
        wanted: &BTreeSet<u32>,
        with_joints: bool,
    ) -> Vec<Cut> {
        let next = self.seats(seats, wanted).into_iter();
        let next = next.filter_map(|seat| seat.next);
        next.filter_map(|bird| self.cut_of(collection, bird, with_joints))
            .collect()
    }

    /// The birds whose joints beaker has to look for, once they are cut out. A bird gets those that are stored with its cutout.
    pub fn ask_joints(
        &mut self,
        collection: &Collection,
        seats: &[u32],
        wanted: &BTreeSet<u32>,
    ) -> Vec<Cut> {
        let birds = self.seats(seats, wanted).into_iter();
        let birds = birds.filter_map(|seat| seat.shown);
        let birds = birds.filter(|bird| self.is_cut(*bird));
        let birds = birds.filter(|bird| !self.members[*bird as usize].knows_joints);
        let cuts = birds.filter_map(|bird| self.cut_of(collection, bird, true));
        let cuts = Vec::from_iter(cuts);
        if cuts.is_empty() {
            self.joints += u32::from(std::mem::take(&mut self.has_new_joints));
        }
        cuts
    }

    fn cut_of(&self, collection: &Collection, number: u32, with_joints: bool) -> Option<Cut> {
        let Member { item, picture, .. } = self.members[number as usize];
        let photo = collection.photos.get(item.photo)?;
        Some(Cut {
            number,
            path: photo.source.path.clone(),
            width: photo.size()?[0],
            index: item.bird?,
            bird: photo.birds().get(item.bird?)?.clone(),
            habitat: photo.record.habitat.map(|habitat| habitat.name),
            has_round: picture != Picture::None,
            has_cutout: picture == Picture::Cut,
            with_joints,
        })
    }

    /// Takes the answer about the joints of a bird. Returns whether it is new.
    pub fn put_joints(&mut self, number: u32, has_joints: bool) -> bool {
        let member = self.members.get_mut(number as usize);
        let is_new = |member: &&mut Member| member.picture == Picture::Cut && !member.knows_joints;
        let Some(member) = member.filter(is_new) else {
            return false;
        };
        member.knows_joints = true;
        self.has_new_joints |= has_joints;
        true
    }

    #[cfg(test)]
    pub fn knows_joints(&self, bird: u32) -> bool {
        self.members[bird as usize].knows_joints
    }

    /// Takes a picture of a bird. Returns whether it is to be shown.
    pub fn put(
        &mut self,
        number: u32,
        cutout: &Result<Box<Cutout>, NoCutout>,
        wanted: &BTreeSet<u32>,
    ) -> bool {
        #[cfg(test)]
        if self.held_back.contains(&number) {
            return false;
        }
        let takes_any = self.takes_any(number, wanted);
        let was_swapped = self.before.contains_key(&number);
        let Some(member) = self.members.get_mut(number as usize) else {
            return false;
        };
        // An answer can come twice.
        if member.picture == Picture::Cut {
            return false;
        }
        if let Err(NoCutout::Model(problem)) = cutout {
            member.known = Known::NoModel(problem.clone());
            return false;
        }
        let bird = cutout.as_ref().ok().and_then(|cutout| cutout.small());
        let (Ok(cutout), Some(bird)) = (cutout, bird) else {
            member.known = Known::Failed(match member.picture {
                Picture::None => "Cannot be shown",
                _ => "No clear outline",
            });
            return false;
        };
        if cutout.is_round {
            if member.picture == Picture::Round {
                return false;
            }
            member.picture = Picture::Round;
        } else {
            let flaw = bird.missing_part();
            member.known = Known::Cut(flaw);
            if flaw.is_some() && !takes_any {
                return false;
            }
            self.fits += u32::from(was_swapped);
            member.picture = Picture::Cut;
            member.knows_joints = bird.about.joints.is_some();
        }
        let longest = |pixels: &RgbaImage| pixels.width().max(pixels.height()) as f32;
        member.scale = longest(&cutout.pixels) / longest(&bird.pixels);
        self.keep(number, bird);
        true
    }

    /// These birds have no picture until the next call, which gives it back to them.
    #[cfg(test)]
    pub fn hold_back(&mut self, birds: Vec<u32>) {
        for bird in std::mem::replace(&mut self.held_back, birds) {
            self.members[bird as usize].picture = Picture::Cut;
        }
        for &bird in &self.held_back {
            self.members[bird as usize].picture = Picture::None;
        }
    }

    #[cfg(test)]
    pub fn next_tries(&self) -> &[Vec<Item>] {
        &self.next
    }

    /// As while a bird is cut out that is a round piece of its photo until then, and after it.
    #[cfg(test)]
    pub fn cut_out_last(&mut self, bird: u32, is_done: bool) {
        let member = &mut self.members[bird as usize];
        (member.picture, member.known) = match is_done {
            true => (Picture::Cut, Known::Cut(None)),
            false => (Picture::Round, Known::Nothing),
        };
    }

    /// The pictures are gone, and have to be made again.
    pub fn forget(&mut self) {
        for member in &mut self.members {
            (member.picture, member.known) = (Picture::None, Known::Nothing);
            member.knows_joints = false;
        }
        self.settled.clear();
    }

    /// The photos have other places in the collection now. Returns the numbers of the birds whose photos are gone.
    pub fn move_to(&mut self, place: impl Fn(Item) -> Option<Item>) -> BTreeSet<u32> {
        let mut gone = BTreeSet::new();
        let all = (0..).zip(&mut self.members);
        for (number, member) in all.filter(|(_, member)| member.item.photo != DECORATIONS) {
            member.item = place(member.item).unwrap_or_else(|| {
                gone.insert(number);
                Item::bird(usize::MAX, number as usize)
            });
        }
        let is_there = |bird: &u32| !gone.contains(bird);
        self.offered.retain(is_there);
        self.tries.retain(|seat, tries| {
            tries.retain(is_there);
            is_there(seat)
        });
        self.before
            .retain(|bird, before| is_there(bird) && is_there(before));
        for tries in &mut self.taken {
            *tries = tries.iter().filter_map(|item| place(*item)).collect();
        }
        self.taken.retain(|tries| !tries.is_empty());
        self.next.clone_from(&self.taken);
        self.coming = None;
        self.seen = None;
        self.new.clear();
        self.try_again();
        gone
    }

    /// The photos of the same bird that could take the place of this one, best first, with the present one. Unless the
    /// species is certain, only those of the same series show the same bird.
    pub fn others(&self, cx: &Cx, item: Item) -> Vec<Item> {
        let collection = cx.collection;
        let first = |item: Item| collection.first_of(item.photo);
        let is_near = |other: Item| self.by != Source::Series || first(other) == first(item);
        let all = cx.shown.kinds.iter().flat_map(|kind| &kind.items);
        let own = collection.same(item);
        let is_same = |other: &&Item| collection.same(**other) == own && is_near(**other);
        let mut others = Vec::from_iter(all.filter(is_same).copied());
        if !others.contains(&item) {
            others.push(item);
        }
        best_first(collection, others)
    }
}

/// Holds the number of a bird that has no picture yet.
fn nobody() -> Bird {
    let pixels = RgbaImage::from_pixel(8, 8, Rgba([0, 0, 0, 255]));
    let mut bird = Bird::new(pixels, About::default()).expect("it has pixels");
    bird.pixels = Arc::new(RgbaImage::new(1, 1));
    bird
}

/// How many birds beaker puts into a collage.
pub fn most(cx: &Cx) -> usize {
    if cx.frame.is_desk() {
        MOST
    } else {
        MOST_ON_PHONE
    }
}

/// Of each group of birds, beaker chooses one: those of a species or those of a series.
fn proposed(cx: &Cx, source: Source) -> (Source, Vec<Vec<Item>>) {
    match source {
        Source::Nobody => (Source::Species, Vec::new()),
        Source::Auto if cx.shown.species >= FEW => (Source::Species, species(cx)),
        Source::Species => (Source::Species, species(cx)),
        Source::Auto | Source::Series => (Source::Series, series(cx)),
    }
}

/// The birds that beaker would choose, each with those that it would try next.
fn chosen(cx: &Cx, by: Source, groups: Vec<Vec<Item>>) -> Vec<Vec<Item>> {
    let collection = cx.collection;
    let best = |items: Vec<Item>| {
        let mut items = best_first(collection, items);
        items.truncate(TRIES);
        items
    };
    let mut groups = Vec::from_iter(groups.into_iter().map(best));
    if by == Source::Series {
        groups.order_by(Ord::cmp);
    }
    let most = most(cx);
    if groups.len() > most {
        let firsts = groups.iter().map(|group| group[0]).collect();
        let mut firsts = best_first(collection, firsts);
        firsts.order_by_key(|item| collection.name(*item).0 != Rank::Species);
        firsts.truncate(most);
        groups.retain(|group| firsts.contains(&group[0]));
    }
    groups
}

/// The birds of each species, and those of each series whose species is not certain. If a species is known in another shot
/// of the series, they most likely are the same bird, which is in the collage already.
fn species(cx: &Cx) -> Vec<Vec<Item>> {
    let first = |item: &Item| cx.collection.first_of(item.photo);
    let (species, unsure) = cx.shown.kinds.split_at(cx.shown.species);
    let named = species.iter().flat_map(|kind| &kind.items).map(first);
    let named = HashSet::<usize>::from_iter(named);
    let unsure = unsure
        .iter()
        .filter(|kind| !named.contains(&first(&kind.best)));
    let all = species.iter().chain(unsure);
    all.map(|kind| kind.items.clone()).collect()
}

fn series(cx: &Cx) -> Vec<Vec<Item>> {
    let mut groups = BTreeMap::<usize, Vec<Item>>::new();
    for item in cx.shown.kinds.iter().flat_map(|kind| &kind.items) {
        let group = groups.entry(cx.collection.first_of(item.photo));
        group.or_default().push(*item);
    }
    groups.into_values().collect()
}

/// Sorts birds for a collage. A photo can be fine although the bird is not whole, so this is not the order in which `cull`
/// ranks photos: birds that touch the edge of the photo or show no head come after the others, and birds in photos that the
/// person has rejected come last.
pub fn best_first(collection: &Collection, items: Vec<Item>) -> Vec<Item> {
    let judged = items.into_iter().filter_map(|item| {
        let photo = &collection.photos[item.photo];
        let bird = photo.birds().get(item.bird?)?;
        let is_rejected = collection.decision(item.photo) == Some(false);
        let is_whole = bird.head.is_some() && !is_at_edge(collection, item);
        let merit = merit(collection.stars(item.photo), bird);
        Some(((is_rejected, !is_whole), merit, item))
    });
    let mut judged = Vec::from_iter(judged);
    judged.order_by(|(a, better, _), (b, worse, _)| {
        let by_merit = || worse.partial_cmp(better).unwrap_or(Ordering::Equal);
        a.cmp(b).then_with(by_merit)
    });
    judged.into_iter().map(|(.., item)| item).collect()
}

/// Whether a bird touches the edge of its photo, so that a part of it may be missing.
pub fn is_at_edge(collection: &Collection, item: Item) -> bool {
    let photo = &collection.photos[item.photo];
    let bird = item.bird.and_then(|bird| photo.birds().get(bird));
    let Some(([width, height], bird)) = photo.size().zip(bird) else {
        return false;
    };
    let (bbox, [width, height]) = (bird.body.bbox, [width as f32, height as f32]);
    let least = EDGE * width.max(height);
    let room = [bbox.x1, bbox.y1, width - bbox.x2, height - bbox.y2];
    room.into_iter().any(|room| room < least)
}

#[cfg(test)]
mod tests {
    use beaker::collage::made_up;

    use super::super::Collages;
    use super::*;
    use crate::collage::Choice;
    use crate::collection::tests::day;

    /// A cutout of a bird, in two pieces if it is torn.
    fn cutout(is_torn: bool, is_round: bool) -> Result<Box<Cutout>, NoCutout> {
        let bird = made_up::birds(1).remove(0);
        let mut pixels = (*bird.pixels).clone();
        if is_torn {
            let middle = pixels.width() / 2;
            for (x, _, pixel) in pixels.enumerate_pixels_mut() {
                if x.abs_diff(middle) < 6 {
                    pixel.0[3] = 0;
                }
            }
        }
        let cutout = Cutout {
            pixels,
            about: bird.about,
            is_round,
        };
        let has_flaw = cutout.small().unwrap().missing_part().is_some();
        assert_eq!(has_flaw, is_torn);
        Ok(cutout.into())
    }

    struct Table {
        collection: Collection,
        cast: Cast,
        wanted: BTreeSet<u32>,
    }

    impl Table {
        /// One seat for the three egrets, and one for the two magpies.
        fn new() -> Self {
            let collection = day();
            let photos = |photos: &[usize]| {
                let items = photos.iter().map(|&photo| Item::bird(photo, 0));
                best_first(&collection, items.collect())
            };
            let cast = Cast {
                next: vec![photos(&[0, 1, 2]), photos(&[3, 4])],
                ..Cast::default()
            };
            let mut table = Self {
                collection,
                cast,
                wanted: BTreeSet::new(),
            };
            table.cast.offered = table.cast.best();
            table
        }

        fn ask(&mut self) -> Vec<u32> {
            let seats = self.cast.offered.clone();
            let cuts = self.cast.ask(&self.collection, &seats, &self.wanted, false);
            cuts.iter().map(|cut| cut.number).collect()
        }

        fn ask_joints(&mut self) -> Vec<u32> {
            let seats = self.cast.offered.clone();
            let cuts = self.cast.ask_joints(&self.collection, &seats, &self.wanted);
            cuts.iter().map(|cut| cut.number).collect()
        }

        fn put_all(&mut self, cutouts: &[(u32, bool)]) {
            for (bird, is_torn) in cutouts {
                self.put(*bird, *is_torn, false);
            }
        }

        /// The model doesn't work, so there is only a round piece of this bird.
        fn fail(&mut self, bird: u32) {
            let problem = NoCutout::Model("no memory".into());
            assert!(!self.cast.put(bird, &Err(problem), &self.wanted));
        }

        fn put(&mut self, bird: u32, is_torn: bool, is_round: bool) -> bool {
            let cutout = cutout(is_torn, is_round);
            self.cast.put(bird, &cutout, &self.wanted)
        }

        fn seats(&self) -> Vec<Seat> {
            self.cast.seats(&self.cast.offered, &self.wanted)
        }

        fn shown(&self) -> Vec<Option<u32>> {
            self.seats().iter().map(|seat| seat.shown).collect()
        }
    }

    #[test]
    fn beaker_tries_other_birds_until_one_is_whole() {
        let mut table = Table::new();
        let [egret, magpie] = [0, 3];
        assert_eq!(table.cast.offered, [egret, magpie]);
        assert_eq!(table.ask(), [egret, magpie]);
        // Round pieces are shown at once.
        assert!(table.put(egret, false, true) && table.put(magpie, false, true));
        assert_eq!(table.shown(), [Some(egret), Some(magpie)]);
        // The first egret stays there while others are tried, without its holes.
        assert!(!table.put(egret, true, false) && table.put(magpie, false, false));
        assert_eq!(table.shown(), [Some(egret), Some(magpie)]);
        assert_eq!(table.ask(), [egret + 1]);
        table.put(egret + 1, false, true);
        assert_eq!(table.shown(), [Some(egret), Some(magpie)]);
        table.put_all(&[(egret + 1, true)]);
        assert_eq!(table.ask(), [egret + 2]);
        assert_eq!(table.shown(), [Some(egret), Some(magpie)]);
        table.put_all(&[(egret + 2, false)]);
        assert_eq!(table.shown(), [Some(egret + 2), Some(magpie)]);
        let seat = table.seats()[0];
        assert_eq!((seat.id, seat.bird, seat.out), (egret, egret + 2, None));
        assert!(table.ask().is_empty());
    }

    #[test]
    fn joints_come_after_the_cutouts_and_are_used_all_at_once() {
        let mut table = Table::new();
        let birds = [0, 3];
        assert!(table.ask_joints().is_empty(), "nothing is cut out yet");
        // An answer for a bird without a cutout is from a time before this.
        assert!(!table.cast.put_joints(birds[0], true));
        table.put_all(&birds.map(|bird| (bird, false)));
        assert!(table.ask().is_empty());
        let joined = |table: &Table| table.cast.joined(&table.seats());
        assert_eq!((table.ask_joints(), joined(&table)), (birds.into(), [0, 2]));
        assert!(table.cast.put_joints(birds[0], true));
        assert!(!table.cast.put_joints(birds[0], true), "this is not new");
        assert_eq!(
            (table.ask_joints(), joined(&table)),
            (vec![birds[1]], [1, 2])
        );
        assert_eq!(table.cast.joints, 0, "the other one is still to come");
        assert!(!table.cast.is_complete(&table.seats(), true));
        // The detector finds none.
        assert!(table.cast.put_joints(birds[1], false));
        for _ in 0..2 {
            assert!(table.ask_joints().is_empty());
            assert_eq!((table.cast.joints, joined(&table)), (1, [2, 2]));
        }
        assert!(table.cast.is_complete(&table.seats(), true));
    }

    /// Otherwise the work starts anew in every frame if the model cannot be loaded.
    #[test]
    fn a_bird_for_which_the_model_did_not_work_is_cut_out_when_a_person_asks() {
        let [egret, magpie] = [0, 3];
        for wanted in [None, Some(egret)] {
            let mut table = Table::new();
            table.wanted.extend(wanted);
            assert!(table.put(egret, false, true) && table.put(magpie, false, true));
            assert_eq!((table.ask().len(), table.cast.problem()), (2, None));
            table.fail(egret);
            assert_eq!(table.ask(), [magpie], "the other one has no answer yet");
            table.fail(magpie);
            assert!(table.ask().is_empty(), "{wanted:?}");
            assert_eq!(table.cast.problem(), Some("no memory"));
            assert_eq!(table.cast.without_model(&table.seats()), 2);
            assert_eq!(table.shown(), [Some(egret), Some(magpie)]);
            // "Try again"
            table.cast.try_again();
            assert_eq!((table.ask().len(), table.cast.problem()), (2, None));
            // What is known stays if an old answer comes late.
            assert!(table.put(egret, false, false));
            table.fail(egret);
            assert_eq!(table.ask(), [magpie]);
        }
    }

    #[test]
    fn a_species_without_a_whole_bird_is_left_out_until_a_person_wants_it() {
        let mut table = Table::new();
        table.ask();
        table.put_all(&[(0, true), (3, false)]);
        for egret in [1, 2] {
            assert_eq!(table.ask(), [egret]);
            table.put_all(&[(egret, true)]);
        }
        assert!(table.ask().is_empty());
        let egret = table.seats()[0];
        assert_eq!((egret.bird, egret.shown), (0, None));
        assert_eq!(egret.out, Some("Partly hidden"));
        assert!(table.cast.is_empty_for(&egret, 2) && !table.cast.is_empty_for(&egret, 3));
        // Its picture was not kept, so it is made again.
        table.wanted.insert(0);
        assert_eq!(table.ask(), [0]);
        table.put_all(&[(0, true)]);
        let egret = table.seats()[0];
        assert_eq!((egret.shown, egret.out), (Some(0), None));
        assert!(table.ask().is_empty());
    }

    #[test]
    fn a_bird_that_a_person_adds_does_not_replace_the_one_in_its_seat() {
        let mut table = Table::new();
        table.ask();
        table.put_all(&[(0, true), (3, false)]);
        table.ask();
        table.put_all(&[(1, false)]);
        let mut collage = Collages {
            cast: table.cast,
            ..Collages::default()
        };
        let birds = |collage: &Collages| {
            let seats = collage.seats();
            Vec::from_iter(seats.iter().map(|seat| seat.bird))
        };
        assert_eq!((collage.list(), birds(&collage)), (&[0, 3][..], vec![1, 3]));
        collage.put_in(vec![0]);
        assert_eq!(birds(&collage), [1, 3, 0]);
        collage.undo();
        // Nor does one that comes for another bird.
        collage.held = Some(3);
        collage.swap(collage.cast.item(0));
        assert_eq!(birds(&collage), [1, 0]);
    }

    #[test]
    fn several_photos_of_a_bird_that_was_left_out_can_be_added_at_once() {
        let mut table = Table::new();
        for birds in [&[0, 3][..], &[1], &[2]] {
            table.ask();
            table.put_all(&Vec::from_iter(
                birds.iter().map(|bird| (*bird, *bird != 3)),
            ));
        }
        table.ask();
        let mut collage = Collages {
            cast: table.cast,
            ..Collages::default()
        };
        assert!(collage.seats()[0].out.is_some());
        collage.put_in(vec![0, 1]);
        assert_eq!(collage.list(), [0, 3, 1]);
    }

    #[test]
    fn if_no_bird_is_whole_the_best_ones_are_shown() {
        let mut table = Table::new();
        for birds in [&[0, 3][..], &[1, 4], &[2]] {
            assert_eq!(table.ask(), birds);
            table.put_all(&Vec::from_iter(birds.iter().map(|bird| (*bird, true))));
        }
        assert_eq!(table.ask(), [0, 3]);
        table.put_all(&[(0, true), (3, true)]);
        assert_eq!(table.shown(), [Some(0), Some(3)]);
        assert!(table.ask().is_empty());
    }

    #[test]
    fn a_bird_stays_until_the_one_that_comes_for_it_has_a_picture() {
        let mut table = Table::new();
        table.ask();
        table.put_all(&[(0, false), (3, false)]);
        table.cast.offered = vec![1, 3];
        table.wanted.insert(1);
        table.cast.swap(0, 1);
        assert_eq!(table.shown(), [Some(0), Some(3)]);
        assert_eq!(table.ask(), [1]);
        table.put_all(&[(1, true)]);
        assert_eq!(table.shown(), [Some(1), Some(3)]);
    }

    #[test]
    fn birds_keep_their_seats_when_photos_are_added() {
        let mut table = Table::new();
        table.ask();
        table.put_all(&[(0, false), (3, false)]);
        let before = table.cast.item(3);
        // A photo has come before the others, and the one of the first egret is gone.
        let first = table.cast.item(0);
        let place = |item: Item| {
            let photo = item.photo + 1;
            (item != first).then_some(Item { photo, ..item })
        };
        let gone = table.cast.move_to(place);
        assert_eq!(gone, BTreeSet::from([0]));
        assert_eq!(table.cast.offered, [3]);
        assert_eq!(table.shown(), [Some(3)]);
        assert_eq!(table.cast.item(3).photo, before.photo + 1);
        let choice = &mut Choice {
            seats: Some(vec![0, 3]),
            wanted: BTreeSet::from([0, 3]),
            stars: vec![0],
            ..Choice::default()
        };
        choice.drop(&gone);
        let left = Choice {
            seats: Some(vec![3]),
            wanted: BTreeSet::from([3]),
            ..Choice::default()
        };
        assert_eq!(*choice, left);
    }

    #[test]
    fn birds_that_are_not_whole_come_after_the_others() {
        let mut collection = day();
        let best = |collection: &Collection| {
            let items = [0, 1, 2].map(|photo| Item::bird(photo, 0)).to_vec();
            Vec::from_iter(best_first(collection, items).iter().map(|item| item.photo))
        };
        let before = best(&collection);
        let mut record = collection.photos[before[0]].record.clone();
        let bird = &mut record.birds.as_mut().unwrap()[0];
        bird.body.bbox.x1 = 0.0;
        collection.note(before[0], record);
        collection.refresh();
        assert!(is_at_edge(&collection, Item::bird(before[0], 0)));
        assert_eq!(best(&collection), [before[1], before[2], before[0]]);
    }
}
