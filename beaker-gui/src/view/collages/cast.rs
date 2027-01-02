//! Which birds are in the collage. Each bird gets a number, which it keeps as long as the photos are open, so that it
//! stays the same bird while others are found, cut out or chosen.
//!
//! Beaker only chooses whole birds. Only the cutout shows whether something is missing, and making one takes a while, so it
//! tries the best bird of a species or series first, and then the next ones. Until one of them is whole, the round piece of
//! the first one stays in its seat, so that nothing else moves. Whether a seat stays empty because none of them is whole is only
//! decided when all birds are there (`Cast::judge`): as long as more come, nobody leaves the picture.
//!
//! Several shots of a series show the same birds, but the birds in one photo are all different. So with few species, the best
//! photo of a series gives all its birds that are good enough.
//!
//! While photos are being analyzed, each bird joins the others with the best photo of its series, and keeps it. A better photo
//! of the same species that comes later is no reason to change the collage, but Shuffle takes it. The other birds of a photo
//! join when everything is analyzed, because only then it is certain that there are few species.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use beaker::collage::{About, Bird, Decoration, Flaw};
use beaker::sort::{gather, Sort};
use beaker::species::Rank;
use image::{Rgba, RgbaImage};

use crate::collage::cutouts::{Cut, Cutout, NoCutout};
use crate::collage::Source;
use crate::collection::{merit, Collection, Item, Photo, Query, Shown};
use crate::view::Cx;
use crate::wait::Part;

use super::sort_like;

/// More birds than this would be too small to look at.
const MOST: usize = 40;
const MOST_ON_PHONE: usize = 24;
/// With fewer species, several birds of each make a better collage.
const FEW: usize = 5;
/// Instead of the position of a photo, for the numbers of decorations.
const DECORATIONS: usize = usize::MAX - 1;
/// How many birds of a species or a series are tried until one is whole.
const TRIES: usize = 4;
/// A bird joins before all photos of its series are analyzed if so many of them are.
const SHOTS: usize = 6;
/// A bird touches the edge of its photo if less than this fraction of the photo is between them.
const EDGE: f32 = 0.005;
/// If the head takes more of a bird's box than this, most of the bird is hidden, for example behind another one. See "Hidden
/// birds in flocks" in evaluation/collage/RESULTS.md.
const HEAD: f32 = 0.25;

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
    /// No bird for it is whole. When all birds are there, beaker leaves it empty if others are whole.
    pub is_flawed: bool,
    /// The bird that has to be cut out next for it.
    pub next: Option<u32>,
    /// Whether another bird or a better picture can still come.
    pub waits: bool,
}

/// The birds that beaker tries for a seat.
struct Tries {
    /// Best first.
    birds: Vec<u32>,
    /// The birds in the photo of the first one that have seats of their own. Other photos of the series show them, too, so as
    /// long as one of them can be whole, only the first bird is tried.
    beside: Vec<u32>,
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
    tries: BTreeMap<u32, Tries>,
    /// In whose place a bird has come. That one is shown until there is a picture of the new one.
    before: BTreeMap<u32, u32>,

    /// The birds that beaker would propose if it looked again, and those that it has proposed.
    next: Vec<Vec<Item>>,
    taken: Vec<Vec<Item>>,
    /// Those in `next` that are not the first bird of their photo.
    more: HashSet<Item>,
    /// For every bird that could be in the collage, its species or its series. See `is_new`.
    groups: HashMap<Item, usize>,
    /// The series of which not all photos are analyzed yet, and how many are.
    unfinished: HashMap<usize, usize>,
    /// Whether there will most likely be few species, so that the other birds of each photo get places early.
    stays_few: bool,
    /// Of what the groups are: of species or of series. `Auto` also stands for series, but the best photo of each gives all its
    /// good birds.
    by: Source,
    /// The best of those that have to be asked for.
    pub new: Vec<Item>,
    /// How many birds there can be.
    most: usize,
    seen: Option<(u64, Query, Source)>,

    /// Goes up when a bird that has come for another one is cut out, and gets its final place there.
    pub fits: u32,
    /// The seats that stay empty because no bird for them is whole.
    empty: BTreeSet<u32>,
    /// The seats in which the best bird is shown as it is, because no bird of the collage is whole.
    as_they_are: BTreeSet<u32>,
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
            Known::Cut(flaw) => flaw.map(Flaw::known),
            Known::Failed(why) => Some(why),
        }
    }

    /// The note below a photo, also before it is cut out.
    pub fn note(
        &self,
        collection: &Collection,
        item: Item,
        beside: &BTreeSet<Item>,
    ) -> Option<&'static str> {
        self.known(item)
            .and_then(|n| self.flaw(n))
            .or_else(|| is_at_edge(collection, item).then_some("At the edge"))
            .or_else(|| {
                let mut others = beside.iter().filter(|other| **other != item);
                let series = |other: &Item| collection.first_of(other.photo);
                let same = others.find(|other| series(other) == series(&item))?;
                match same.photo == item.photo {
                    true => Some("Same photo"),
                    false => Some("Same series"),
                }
            })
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
        let is_gone = |bird: &u32| self.is_rejected(*bird) && !wanted.contains(bird);
        let tries = self.tries.get(&seat);
        let tries = tries.filter(|tries| tries.beside.iter().all(is_gone));
        let others = tries.map_or(&[][..], |tries| &tries.birds[1..]);
        let is_free = |bird: &u32| !(wanted.contains(bird) && seats.contains(bird));
        [seat]
            .into_iter()
            .chain(others.iter().copied().filter(is_free))
    }

    /// Whether it is certain that not all seats have incomplete birds, because one has another or is the choice of a person. Then
    /// those without a whole bird will stay empty.
    fn has_whole(&self, seats: &[u32], wanted: &BTreeSet<u32>) -> bool {
        let known = |bird: u32| &self.members[bird as usize].known;
        let is_whole = |bird| matches!(known(bird), Known::Cut(None) | Known::NoModel(_));
        let has_one = |seat| self.tries(seat, seats, wanted).any(is_whole);
        let mut all = seats.iter();
        all.any(|&seat| wanted.contains(&seat) || has_one(seat))
    }

    /// Whether a seat may have an incomplete bird.
    fn takes_any(&self, seat: u32, wanted: &BTreeSet<u32>) -> bool {
        self.as_they_are.contains(&seat) || wanted.contains(&seat)
    }

    /// Which birds have these seats.
    pub fn seats(&self, seats: &[u32], wanted: &BTreeSet<u32>) -> Vec<Seat> {
        let has_whole = self.has_whole(seats, wanted);
        let mut all = Vec::from_iter(seats.iter().map(|&id| {
            if self.takes_any(id, wanted) {
                self.own_seat(id)
            } else {
                self.seat(id, seats, wanted, has_whole)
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
        seat.out.is_some() && tries.is_some_and(|tries| tries.birds.contains(&bird))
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
            is_flawed: false,
            next,
            waits: next.is_some(),
        }
    }

    /// A seat for which beaker chooses. If no bird is whole there, it has its round piece until beaker has judged all seats.
    fn seat(&self, id: u32, seats: &[u32], wanted: &BTreeSet<u32>, has_whole: bool) -> Seat {
        let tries = Vec::from_iter(self.tries(id, seats, wanted));
        let best = tries.iter().position(|&bird| !self.is_rejected(bird));
        let tried = &tries[..best.map_or(tries.len(), |best| best + 1)];
        let best = best.map(|best| tries[best]);
        let is_unknown = |bird: &u32| self.members[*bird as usize].known == Known::Nothing;
        let next = best.filter(is_unknown);
        let has_picture = |bird: &u32| self.has_picture(*bird);
        let shown = best.filter(|bird| next.is_none() && has_picture(bird));
        let shown = shown.or_else(|| tried.iter().copied().find(has_picture));
        // Other photos of the series are only tried if the birds beside it are not whole, either.
        let beside = self.tries.get(&id).into_iter();
        let mut beside = beside.flat_map(|tries| &tries.beside);
        let can_go_on = beside.any(|bird| seats.contains(bird) && is_unknown(bird));
        let is_flawed = best.is_none() && !can_go_on;
        let is_over = is_flawed && self.empty.contains(&id);
        Seat {
            id,
            bird: shown.or(best).unwrap_or(id),
            shown: shown.filter(|_| !is_over),
            out: self.flaw(id).filter(|_| is_over),
            is_flawed,
            next,
            // If no bird is whole, its cutout is made once more, as it is.
            waits: next.is_some() || best.is_none() && !(is_flawed && has_whole),
        }
    }

    /// How many birds have their final picture, and of how many beaker knows the joints, as far as it finds any.
    pub fn parts(&self, seats: &[Seat]) -> [Part; 2] {
        let there = seats.iter().filter(|seat| seat.out.is_none());
        let is_done = |seat: &&Seat| !seat.waits;
        let is_cut = |seat: &&Seat| seat.shown.is_some_and(|bird| self.is_cut(bird));
        // A round piece of a photo never has joints.
        let jointed = there.clone().filter(|seat| seat.waits || is_cut(seat));
        let knows = |bird: u32| self.members[bird as usize].knows_joints;
        let is_joined = |seat: &&Seat| is_done(seat) && seat.shown.is_some_and(knows);
        [Part::of(there, is_done), Part::of(jointed, is_joined)]
    }

    /// The birds in these seats whose joints beaker has not looked for. The detector only does that for those that are cut out.
    pub fn without_joints(&self, seats: &[u32], wanted: &BTreeSet<u32>) -> Vec<u32> {
        let birds = self.seats(seats, wanted).into_iter();
        let birds = birds.filter_map(|seat| seat.shown);
        let lacks_them = |bird: &u32| !self.members[*bird as usize].knows_joints;
        birds
            .filter(|bird| self.is_cut(*bird) && lacks_them(bird))
            .collect()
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

    /// Notes what beaker would choose now, and what is still to be found out.
    fn propose_from(&mut self, cx: &Cx, source: Source) {
        let collection = cx.collection;
        self.propose(collection, cx.shown, source);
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
        // Each series can bring another species.
        let has_nameless = |photo: &Photo| photo.birds().iter().any(|bird| bird.species.is_none());
        let photos = collection.photos.iter().enumerate();
        let nameless = photos.filter(|(_, photo)| names_come(cx) && has_nameless(photo));
        let mut open = HashSet::<usize>::from_iter(self.unfinished.keys().copied());
        open.extend(nameless.map(|(photo, _)| collection.first_of(photo)));
        self.stays_few = cx.shown.species + open.len() < FEW;
    }

    fn propose(&mut self, collection: &Collection, shown: &Shown, source: Source) {
        let (by, groups) = proposed(collection, shown, source);
        self.by = by;
        let all = groups.iter().enumerate();
        let all = all.flat_map(|(k, items)| items.iter().map(move |item| (*item, k)));
        self.groups = all.collect();
        (self.next, self.more) = chosen(collection, by, groups, self.most);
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

    /// What the birds are: one of each species, one of each series, or `Auto` if a photo gives several.
    pub fn by(&self) -> Source {
        match self.by {
            Source::Auto if self.more.is_empty() => Source::Series,
            by => by,
        }
    }

    /// Whether a bird is another one than those that are there. Two photos of a species or a series count as the same bird, but
    /// two birds in one photo are different ones. `photos` has the photo from which each group has its birds.
    fn is_new(&self, item: Item, group: usize, photos: &HashMap<usize, usize>) -> bool {
        let photo = photos.get(&group);
        photo.is_none_or(|photo| self.by == Source::Auto && *photo == item.photo)
    }

    /// The birds that beaker would propose now, but that are not there. Another photo of one that is there is not new.
    fn missing(&self, cx: &Cx, seats: Option<&[u32]>) -> Vec<Item> {
        let group = |item: Item| match self.by {
            Source::Auto | Source::Series => cx.collection.first_of(item.photo),
            _ => cx.collection.same(item),
        };
        let there = self.offered.iter().chain(seats.into_iter().flatten());
        let there = Vec::from_iter(there.map(|&bird| self.item(bird)));
        let mut photos = HashMap::new();
        for item in &there {
            photos.entry(group(*item)).or_insert(item.photo);
        }
        let first = self.next.iter().map(|tries| tries[0]);
        first
            .filter(|item| !there.contains(item) && self.is_new(*item, group(*item), &photos))
            .collect()
    }

    /// How many birds can still join those that are there: one for each series that is not finished, and those that wait. The other
    /// birds of a photo don't count if there can be many species, because they don't come then.
    pub fn to_come(&self, cx: &Cx) -> usize {
        let mut missing = self.missing(cx, None);
        missing.retain(|item| self.stays_few || !self.more.contains(item));
        let there = self.offered.iter().map(|&seat| self.item(seat));
        let there = there.chain(missing.iter().copied());
        let there = there.map(|item| cx.collection.first_of(item.photo));
        let there = HashSet::<usize>::from_iter(there);
        let others = self.unfinished.keys();
        missing.len() + others.filter(|series| !there.contains(series)).count()
    }

    /// Adds the birds that are missing, and changes nothing else. Those whose series goes on wait for better photos. A bird of a
    /// species that is there already would have to leave again, so if others have names, those without one wait for theirs. For the
    /// same reason, a second bird of a photo waits until all photos are analyzed and all birds have their names.
    fn join(&mut self, cx: &Cx) {
        let has_name = |item: &Item| {
            let birds = cx.collection.photos[item.photo].birds();
            let bird = item.bird.and_then(|bird| birds.get(bird));
            bird.is_some_and(|bird| bird.species.is_some())
        };
        let waits_for_names = names_come(cx) && self.next.iter().any(|tries| has_name(&tries[0]));
        let goes_on = |item: &Item| {
            let analyzed = self.unfinished.get(&cx.collection.first_of(item.photo));
            analyzed.is_some_and(|count| *count < SHOTS)
        };
        let is_certain = self.unfinished.is_empty() && !names_come(cx);
        let mut new = self.missing(cx, None);
        new.retain(|item| !goes_on(item) && (!waits_for_names || has_name(item)));
        new.retain(|item| is_certain || !self.more.contains(item));
        new.order_by_key(|item| self.more.contains(item));
        new.truncate(self.most.saturating_sub(self.offered.len()));
        for item in new {
            let tries = self.next.iter().find(|tries| tries[0] == item).cloned();
            let seat = self.seat_for(tries.unwrap_or(vec![item]));
            self.offered.push(seat);
        }
    }

    /// The same collage with the birds that are missing. Of two photos of a bird, the one that is `special` stays, or else the
    /// one that beaker would choose now. All others stay as they are. Only if there is no room for the first birds of other
    /// groups, they come in place of the second birds of a photo.
    pub fn completed(&mut self, seats: &[u32], special: &[u32]) -> Vec<u32> {
        /// Who stays or comes first if there is not enough room.
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
        enum Claim {
            Has,
            First,
            Second,
            /// Beaker would not choose this one of the birds of a photo any more.
            Last,
        }
        let next = self.next.clone();
        let chosen = HashSet::<Item>::from_iter(next.iter().map(|tries| tries[0]));
        let is_chosen = |cast: &Self, seat: u32| chosen.contains(&cast.item(seat));
        let mut before = seats.to_vec();
        before.order_by_key(|seat| (!special.contains(seat), !is_chosen(self, *seat)));
        let mut photos = HashMap::new();
        let mut all = Vec::new();
        for seat in before {
            let item = self.item(seat);
            let Some(&group) = self.groups.get(&item) else {
                continue;
            };
            let claim = match self.is_new(item, group, &photos) {
                _ if special.contains(&seat) || !photos.contains_key(&group) => Claim::Has,
                false => continue,
                true if is_chosen(self, seat) => Claim::Second,
                true => Claim::Last,
            };
            photos.entry(group).or_insert(item.photo);
            all.push((claim, seat));
        }
        let room = self.most.max(all.len());
        let there = HashSet::<Item>::from_iter(all.iter().map(|(_, seat)| self.item(*seat)));
        for tries in next {
            let item = tries[0];
            let group = self.groups.get(&item);
            let is_new = group.is_some_and(|group| self.is_new(item, *group, &photos));
            if is_new && !there.contains(&item) {
                let claim = match self.more.contains(&item) {
                    true => Claim::Second,
                    false => Claim::First,
                };
                all.push((claim, self.seat_for(tries)));
            }
        }
        all.order_by_key(|(claim, _)| *claim);
        all.truncate(room);
        let mut all = Vec::from_iter(all.into_iter().map(|(_, seat)| seat));
        sort_like(&mut all, seats);
        all
    }

    /// Gives a seat to each species or series that beaker would choose now, with its best photo.
    pub fn best(&mut self) -> Vec<u32> {
        let next = self.next.clone().into_iter();
        next.map(|tries| self.seat_for(tries)).collect()
    }

    /// The seat of the first of these birds. The others are tried if it is not whole.
    fn seat_for(&mut self, tries: Vec<Item>) -> u32 {
        let first = tries[0];
        let others = self.next.iter().map(|tries| tries[0]);
        let others = others.filter(|other| other.photo == first.photo && *other != first);
        let beside = match self.by {
            Source::Auto => others.collect(),
            _ => Vec::new(),
        };
        let [birds, beside] = [tries, beside].map(|items| {
            let numbers = items.into_iter().map(|item| self.number(item));
            Vec::from_iter(numbers)
        });
        let (seat, tries) = (birds[0], Tries { birds, beside });
        self.tries.insert(seat, tries);
        seat
    }

    /// A bird comes in the place of another one.
    pub fn swap(&mut self, before: u32, bird: u32) {
        self.before.insert(bird, before);
    }

    /// Decides which of these seats stay empty, once all of their birds are known and no more come. This is the only place where a
    /// cutout can make a bird leave the collage. So whoever looks at it sees it change once and not with every cutout, and the order
    /// in which the cutouts come decides nothing. If no bird is whole, all are shown as they are, and have to be cut out once more.
    pub fn judge(&mut self, seats: &[u32], wanted: &BTreeSet<u32>) {
        let is_out = |&seat: &u32| {
            let mut tries = self.tries(seat, seats, wanted);
            !wanted.contains(&seat) && tries.all(|bird| self.is_rejected(bird))
        };
        let out = BTreeSet::from_iter(seats.iter().copied().filter(is_out));
        let has_others = out.len() < seats.len();
        for (all, is_it) in [
            (&mut self.empty, has_others),
            (&mut self.as_they_are, !has_others),
        ] {
            all.retain(|seat| !seats.contains(seat));
            all.extend(out.iter().filter(|_| is_it));
        }
    }

    /// The birds that `Shuffle` would take and that are not in the collage, because nobody should have to wait for them then.
    pub fn ask_ahead(
        &mut self,
        collection: &Collection,
        wanted: &BTreeSet<u32>,
        with_joints: bool,
    ) -> Vec<Cut> {
        let best = self.best();
        self.ask(collection, &best, wanted, with_joints)
    }

    /// The birds that have to be cut out for these seats.
    pub fn ask(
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
        let birds = self.without_joints(seats, wanted).into_iter();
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
            is_rest: false,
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
        self.empty.retain(is_there);
        self.as_they_are.retain(is_there);
        self.tries.retain(|seat, tries| {
            tries.birds.retain(is_there);
            tries.beside.retain(is_there);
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
        let is_near = |other: Item| self.by == Source::Species || first(other) == first(item);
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

/// Whether some birds have no names yet, but will get them.
fn names_come(cx: &Cx) -> bool {
    cx.status.unnamed > 0 && cx.status.nameless.is_none()
}

/// How many birds beaker puts into a collage.
pub fn most(cx: &Cx) -> usize {
    if cx.frame.is_desk() {
        MOST
    } else {
        MOST_ON_PHONE
    }
}

/// The groups from which beaker chooses birds, and of what they are: of species or of series. With `Auto`, they are series from
/// which it takes more than one bird.
fn proposed(collection: &Collection, shown: &Shown, source: Source) -> (Source, Vec<Vec<Item>>) {
    match source {
        Source::Nobody => (Source::Species, Vec::new()),
        Source::Auto if shown.species >= FEW => (Source::Species, species(collection, shown)),
        Source::Species => (Source::Species, species(collection, shown)),
        Source::Auto | Source::Series => (source, series(collection, shown)),
    }
}

/// The birds that beaker would choose, each with those that it would try next, and those of them that are not the first bird of
/// their photo.
///
/// If there are too many, each species comes first, then the best bird of each group, then the second one of each photo, and
/// so on.
fn chosen(
    collection: &Collection,
    by: Source,
    groups: Vec<Vec<Item>>,
    most: usize,
) -> (Vec<Vec<Item>>, HashSet<Item>) {
    // With the place of a bird among those of its photo.
    let mut all = Vec::<(usize, Vec<Item>)>::new();
    for items in groups {
        let items = best_first(collection, items);
        let good = items.iter().copied();
        let good = good.filter(|item| by == Source::Auto && is_good(collection, *item));
        let mut birds = Vec::from_iter(good);
        let Some(&best) = birds.first().or(items.first()) else {
            continue;
        };
        birds.retain(|bird| bird.photo == best.photo);
        let is_left = |item: &Item| *item != best && !birds.contains(item);
        let others = items.iter().copied().filter(is_left).take(TRIES - 1);
        let tries = [best].into_iter().chain(others).collect();
        all.push((0, tries));
        let more = birds.iter().enumerate().skip(1);
        all.extend(more.map(|(place, bird)| (place, vec![*bird])));
    }
    if by != Source::Species {
        all.order_by(|a, b| a.1.cmp(&b.1));
    }
    if all.len() > most {
        let places = all.iter().map(|(place, tries)| (tries[0], *place));
        let places = HashMap::<Item, usize>::from_iter(places);
        let has_name = |item: &Item| collection.name(*item).0 == Rank::Species;
        let birds = all.iter().map(|(_, tries)| tries[0]).collect();
        let mut ranked = best_first(collection, birds);
        ranked.order_by_key(|item| (places[item], !has_name(item)));
        let mut species = HashSet::new();
        let firsts = ranked.iter().copied().filter(|item| has_name(item));
        let firsts = firsts.filter(|item| species.insert(collection.same(*item)));
        let firsts = HashSet::<Item>::from_iter(firsts);
        ranked.order_by_key(|item| !firsts.contains(item));
        ranked.truncate(most);
        all.retain(|(_, tries)| ranked.contains(&tries[0]));
    }
    let more = all.iter().filter(|(place, _)| *place > 0);
    let more = more.map(|(_, tries)| tries[0]).collect();
    (all.into_iter().map(|(_, tries)| tries).collect(), more)
}

/// The birds of each species, and those of each series whose species is not certain. If a species is known in another shot
/// of the series, they most likely are the same bird, which is in the collage already.
fn species(collection: &Collection, shown: &Shown) -> Vec<Vec<Item>> {
    let first = |item: &Item| collection.first_of(item.photo);
    let (species, unsure) = shown.kinds.split_at(shown.species);
    let named = species.iter().flat_map(|kind| &kind.items).map(first);
    let named = HashSet::<usize>::from_iter(named);
    let unsure = unsure
        .iter()
        .filter(|kind| !named.contains(&first(&kind.best)));
    let all = species.iter().chain(unsure);
    all.map(|kind| kind.items.clone()).collect()
}

fn series(collection: &Collection, shown: &Shown) -> Vec<Vec<Item>> {
    let mut groups = BTreeMap::<usize, Vec<Item>>::new();
    for item in shown.kinds.iter().flat_map(|kind| &kind.items) {
        let group = groups.entry(collection.first_of(item.photo));
        group.or_default().push(*item);
    }
    groups.into_values().collect()
}

/// Whether beaker takes this bird beside a better one in the same photo, as far as the photo shows it.
fn is_good(collection: &Collection, item: Item) -> bool {
    let birds = collection.photos[item.photo].birds();
    let bird = item.bird.and_then(|bird| birds.get(bird));
    let Some((bird, head)) = bird.and_then(|bird| Some((bird, bird.head.as_ref()?))) else {
        return false;
    };
    let is_hidden = head.bbox.area() > HEAD * bird.body.bbox.area();
    let is_rejected = collection.decision(item.photo) == Some(false);
    !(is_hidden || is_rejected || bird.is_doubtful() || is_at_edge(collection, item))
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
    use crate::collection::tests::{bird, day, record, sources, EGRET, HERON, MAGPIE};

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
            let ask = |cast: &Cast| cast.ask(&self.collection, &seats, &self.wanted, false);
            let mut cuts = ask(&self.cast);
            if cuts.is_empty() {
                self.cast.judge(&seats, &self.wanted);
                cuts = ask(&self.cast);
            }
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

    /// A bird in a made-up photo.
    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Sight {
        Good,
        NoHead,
        AtEdge,
        /// Beaker isn't sure that this is a bird.
        Doubtful,
        /// Hardly more than the head can be seen.
        Hidden,
    }

    /// For each photo its series and its birds, with their species and how blurred they are.
    type Made = Vec<(usize, Vec<(Option<usize>, f32, Sight)>)>;

    const SPECIES: [(&str, &str); 3] = [EGRET, MAGPIE, HERON];

    /// Opens made-up photos, which are analyzed in this order.
    fn opened(photos: &Made, order: &[usize]) -> Collection {
        let source = |k: usize| beaker::photo::Source {
            path: format!("/birds/{k}.jpg").into(),
            ..sources().remove(0)
        };
        let all = Vec::from_iter((0..photos.len()).map(source));
        let mut collection = Collection::new(all.clone());
        for &photo in order {
            let (series, birds) = &photos[photo];
            let birds = birds.iter().map(|&(species, blur, sight)| {
                let mut bird = bird(species.map(|k| SPECIES[k]), blur, 0.0);
                match sight {
                    Sight::Good => {}
                    Sight::NoHead => bird.head = None,
                    Sight::AtEdge => bird.body.bbox.x1 = 0.0,
                    Sight::Doubtful => bird.body.confidence = 0.1,
                    Sight::Hidden => bird.body.bbox = bird.head.as_ref().unwrap().bbox,
                }
                bird
            });
            let day = (2026, 1 + *series as u32 / 28, 1 + *series as u32 % 28);
            let record = record(&all[photo], day, 0, birds.collect());
            collection.note(photo, record);
        }
        collection.refresh();
        collection
    }

    /// What beaker proposes for these photos, with room for so many birds.
    fn proposal(collection: &Collection, source: Source, most: usize) -> Cast {
        let mut cast = Cast {
            most,
            ..Cast::default()
        };
        look_again(&mut cast, collection, source);
        cast
    }

    fn look_again(cast: &mut Cast, collection: &Collection, source: Source) {
        let shown = collection.shown(&Query::default());
        cast.propose(collection, &shown, source);
    }

    fn birds_of(cast: &Cast, seats: &[u32]) -> BTreeSet<Item> {
        seats.iter().map(|seat| cast.item(*seat)).collect()
    }

    /// Some made-up photos of few species, which are others for each seed.
    fn some_photos(seed: u64) -> (Made, impl FnMut(usize) -> usize) {
        let mut state = seed * 0x9E37_79B9 + 1;
        let mut random = move |count: usize| {
            state = state.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(11);
            (state >> 33) as usize % count
        };
        let count = 1 + random(12);
        let photos = (0..count).map(|_| {
            let birds = [1, 1, 2, 3, 15][random(5)];
            let birds = (0..birds).map(|_| {
                let species = Some(random(4)).filter(|species| *species < SPECIES.len());
                let sights = [Sight::NoHead, Sight::AtEdge, Sight::Doubtful, Sight::Hidden];
                let sight = sights.get(random(10)).copied();
                let blur = 1.0 + random(1000) as f32 / 20.0;
                (species, blur, sight.unwrap_or(Sight::Good))
            });
            let birds = birds.collect();
            (random(count), birds)
        });
        (photos.collect(), random)
    }

    #[test]
    fn the_birds_do_not_depend_on_which_photo_was_analyzed_first() {
        for seed in 0..50 {
            let (photos, mut random) = some_photos(seed);
            let in_order = Vec::from_iter(0..photos.len());
            let mut mixed = in_order.clone();
            (0..photos.len()).for_each(|k| mixed.swap(k, random(k + 1)));
            for source in [Source::Auto, Source::Species, Source::Series] {
                let [a, b] = [&in_order, &mixed].map(|order| {
                    let cast = proposal(&opened(&photos, order), source, 8);
                    (cast.next, cast.more)
                });
                assert!(a == b, "{photos:?} {mixed:?}");
            }
        }
    }

    #[test]
    fn a_photo_gives_all_its_good_birds() {
        for seed in 0..50 {
            let (photos, _) = some_photos(seed);
            let collection = opened(&photos, &Vec::from_iter(0..photos.len()));
            let cast = proposal(&collection, Source::Auto, usize::MAX);
            let chosen = BTreeSet::from_iter(cast.next.iter().map(|tries| tries[0]));
            for photo in 0..photos.len() {
                let series = collection.first_of(photo);
                let is_its = |item: &&Item| collection.first_of(item.photo) == series;
                let its = Vec::from_iter(chosen.iter().filter(is_its));
                assert!(its.iter().all(|item| item.photo == its[0].photo));
                let sight = |item: &Item| photos[item.photo].1[item.bird.unwrap()].2;
                let all = (0..photos[its[0].photo].1.len()).map(|k| Item::bird(its[0].photo, k));
                let good = BTreeSet::from_iter(all.filter(|item| sight(item) == Sight::Good));
                match good.is_empty() {
                    true => assert_eq!(its.len(), 1, "a series has at least one bird"),
                    false => assert!(good.iter().eq(its), "{photos:?}"),
                }
            }
        }
    }

    #[test]
    fn with_little_room_each_species_and_each_photo_comes_before_a_second_bird() {
        for seed in 0..50 {
            let (photos, _) = some_photos(seed);
            let collection = opened(&photos, &Vec::from_iter(0..photos.len()));
            let birds = |most: usize| {
                let next = proposal(&collection, Source::Auto, most).next;
                BTreeSet::from_iter(next.iter().map(|tries| tries[0]))
            };
            let all = birds(usize::MAX);
            let species = |item: &Item| {
                let (rank, name) = collection.name(*item);
                let name = name.filter(|_| rank == Rank::Species);
                name.map(|name| name.scientific.clone())
            };
            let series = |item: &Item| collection.first_of(item.photo);
            let count = |items: &BTreeSet<Item>| {
                let species = BTreeSet::from_iter(items.iter().filter_map(species));
                let series = BTreeSet::from_iter(items.iter().map(series));
                (species.len(), series.len())
            };
            for most in 1..all.len() {
                let some = birds(most);
                assert!(some.len() == most && some.is_subset(&all));
                let (now, possible) = (count(&some), count(&all));
                assert_eq!(now.0, most.min(possible.0), "{photos:?}");
                if now.1 == possible.1 {
                    continue;
                }
                // A series without a bird comes before a second bird of another one, unless that is the only one of its species.
                let is_only = |item: &Item| {
                    let own = species(item);
                    own.is_some() && some.iter().filter(|other| species(other) == own).count() == 1
                };
                let mut seen = BTreeSet::new();
                let others = some.iter().filter(|item| !is_only(item));
                assert!(others.map(series).all(|own| seen.insert(own)), "{photos:?}");
            }
        }
    }

    /// Photos are added to a collage that a flock has filled.
    #[test]
    fn birds_that_are_there_stay_unless_others_have_no_room() {
        let flock = Vec::from_iter((0..12).map(|k| (Some(0), 5.0 + k as f32, Sight::Good)));
        let one = |series: usize| (series, vec![(Some(1), 20.0, Sight::Good)]);
        for most in [8, 14, 40] {
            let photos: Made = vec![(0, flock.clone()), one(1), one(2), one(3)];
            let mut cast = proposal(&opened(&photos, &[0]), Source::Auto, most);
            cast.offered = cast.best();
            let before = cast.offered.clone();
            look_again(&mut cast, &opened(&photos, &[0, 1, 2, 3]), Source::Auto);
            let after = cast.completed(&before, &[]);
            assert_eq!(after.len(), most.min(12 + 3));
            let photos = birds_of(&cast, &after).into_iter().map(|item| item.photo);
            assert_eq!(BTreeSet::from_iter(photos).len(), 4, "each photo has one");
            let stayed = after.iter().filter(|seat| before.contains(seat)).count();
            assert_eq!(stayed, after.len() - 3);
            assert_eq!(cast.completed(&after, &[]), after, "nothing is missing");
        }
    }

    /// The other photos of a series show the same birds again.
    #[test]
    fn another_photo_is_tried_only_if_no_bird_of_the_best_one_is_whole() {
        for is_torn in [false, true] {
            let pair = |blur: f32| vec![(None, blur, Sight::Good), (None, blur + 1.0, Sight::Good)];
            let collection = opened(&vec![(0, pair(5.0)), (0, pair(30.0))], &[0, 1]);
            let mut cast = proposal(&collection, Source::Auto, 40);
            cast.offered = cast.best();
            let mut table = Table {
                collection,
                cast,
                wanted: BTreeSet::new(),
            };
            let pair = table.cast.offered.clone();
            assert_eq!(table.ask(), pair);
            table.put_all(&[(pair[0], true)]);
            assert_eq!(table.ask(), [pair[1]], "the other one may be whole");
            table.put_all(&[(pair[1], is_torn)]);
            let next = Vec::from_iter(table.ask().into_iter().map(|bird| table.cast.item(bird)));
            let photos = Vec::from_iter(next.iter().map(|item| item.photo));
            assert_eq!(photos, if is_torn { vec![1] } else { vec![] });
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
        let joined = |table: &Table| {
            let [birds, bones] = table.cast.parts(&table.seats());
            assert_eq!(birds.left(), 0);
            [bones.done, bones.all]
        };
        assert_eq!((table.ask_joints(), joined(&table)), (birds.into(), [0, 2]));
        assert!(table.cast.put_joints(birds[0], true));
        assert!(!table.cast.put_joints(birds[0], true), "this is not new");
        assert_eq!(
            (table.ask_joints(), joined(&table)),
            (vec![birds[1]], [1, 2])
        );
        assert_eq!(table.cast.joints, 0, "the other one is still to come");
        // The detector finds none.
        assert!(table.cast.put_joints(birds[1], false));
        for _ in 0..2 {
            assert!(table.ask_joints().is_empty());
            assert_eq!((table.cast.joints, joined(&table)), (1, [2, 2]));
        }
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
