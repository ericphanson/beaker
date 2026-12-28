//! Which birds are in the collage. Each bird gets a number, which it keeps as long as the photos are open, so that it
//! stays the same bird while others are found, cut out or chosen.

use std::cmp::Ordering;
use std::sync::Arc;

use beaker::collage::{About, Bird};
use beaker::models::Role;
use image::{Rgba, RgbaImage};

use crate::collage::cutouts::{Cut, Cutout};
use crate::collection::{merit, Collection, Item, Query};
use crate::view::Cx;
use crate::work;

/// More birds than this would be too small to look at.
const MOST: usize = 40;
const MOST_ON_PHONE: usize = 24;
/// With fewer species, several photos of each make a better collage.
const FEW: usize = 5;

/// Where the birds come from.
#[derive(Debug, Clone, PartialEq)]
pub enum Source {
    /// The best bird of each species.
    Species,
    /// The best bird of each series of photos.
    Photos,
    Chosen(Vec<Item>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Wanted,
    /// A round piece of the photo.
    Round,
    Cut,
    Failed,
}

struct Member {
    item: Item,
    state: State,
}

/// Whether this device can cut out birds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cutting {
    Ready,
    /// After a download of this many bytes.
    Missing(u64),
    Impossible,
}

impl Cutting {
    pub fn now() -> Self {
        if work::unavailable(Role::Cutout).is_some() {
            Self::Impossible
        } else {
            work::missing(Role::Cutout).map_or(Self::Ready, Self::Missing)
        }
    }
}

#[derive(Default)]
pub struct Cast {
    /// By their numbers.
    members: Vec<Member>,
    /// Small copies of the birds, also by their numbers.
    pub birds: Vec<Bird>,
    pub source: Option<Source>,
    /// The birds of the collage.
    pub now: Vec<u32>,
    /// Those that would be there if beaker looked again.
    pub next: Vec<Item>,
    seen: Option<(u64, Query, Option<Source>)>,
    /// Goes up when the birds should be arranged anew, although only their cutouts are other ones.
    pub round: u32,
    /// Whether `round` goes up when the last bird is cut out.
    has_better: bool,
    pub has_asked: bool,
    /// Why birds could not be cut out.
    pub problem: Option<String>,
}

impl Cast {
    pub fn item(&self, number: u32) -> Item {
        self.members[number as usize].item
    }

    /// The birds that have a picture.
    pub fn ready(&self) -> Vec<u32> {
        let alone = self.alone();
        let is_ready = |number: &u32| {
            let state = self.members[*number as usize].state;
            matches!(state, State::Round | State::Cut) && !alone.contains(number)
        };
        self.now.iter().copied().filter(is_ready).collect()
    }

    /// The few that would stay round while the others are cut out, because the model is not there.
    pub fn alone(&self) -> Vec<u32> {
        let [cut, all] = self.cut();
        if Cutting::now() == Cutting::Ready || self.is_waiting() || 3 * cut < 2 * all {
            return Vec::new();
        }
        let is_round = |number: &u32| self.members[*number as usize].state == State::Round;
        self.now.iter().copied().filter(is_round).collect()
    }

    /// How many birds are cut out, and how many could be.
    pub fn cut(&self) -> [usize; 2] {
        let state = |state: State| {
            let is_so = |number: &&u32| self.members[**number as usize].state == state;
            self.now.iter().filter(is_so).count()
        };
        let cut = state(State::Cut);
        [cut, cut + state(State::Round) + state(State::Wanted)]
    }

    pub fn is_waiting(&self) -> bool {
        let is_wanted = |number: &u32| self.members[*number as usize].state == State::Wanted;
        self.now.iter().any(is_wanted)
    }

    /// Looks which birds there are. While photos are being analyzed, new birds join in groups, and once a person has
    /// changed the collage (`is_own`), they wait until they are asked for.
    pub fn look(&mut self, cx: &Cx, is_own: bool) {
        let now = (
            cx.collection.version(),
            cx.query.clone(),
            self.source.clone(),
        );
        if self.seen.as_ref() != Some(&now) {
            self.next = wanted(cx, self.source.as_ref());
            self.seen = Some(now);
        }
        let is_known = |item: &Item| self.now.iter().any(|&number| self.item(number) == *item);
        let new = self.next.iter().filter(|item| !is_known(item)).count();
        let is_same = new == 0 && self.next.len() == self.now.len();
        let is_growing = 2 * self.next.len() >= 3 * self.now.len();
        let is_time = self.now.is_empty() || !is_own && (is_growing || !cx.status.is_working());
        if !is_same && is_time {
            self.take(self.next.clone());
        }
    }

    /// How many birds wait to be asked for.
    pub fn new_birds(&self) -> usize {
        let is_known = |item: &&Item| self.now.iter().any(|&number| self.item(number) == **item);
        self.next.len() - self.next.iter().filter(is_known).count()
    }

    /// Makes the collage from these birds.
    pub fn take(&mut self, items: Vec<Item>) {
        let numbers = items.into_iter().map(|item| {
            let known = self.members.iter().position(|member| member.item == item);
            let number = known.unwrap_or_else(|| {
                let state = State::Wanted;
                self.members.push(Member { item, state });
                self.members.len() - 1
            });
            number as u32
        });
        self.now = numbers.collect();
        (self.has_asked, self.has_better) = (false, false);
    }

    pub fn choose(&mut self, source: Option<Source>) {
        if self.source != source {
            (self.source, self.seen) = (source, None);
            self.now.clear();
        }
    }

    /// What is left to cut out. Those that are round already come last.
    pub fn cuts(&self, collection: &Collection) -> Vec<Cut> {
        let is_possible = Cutting::now() != Cutting::Impossible;
        let left = self.now.iter().filter_map(|&number| {
            let Member { item, state } = &self.members[number as usize];
            let is_left = match state {
                State::Wanted => true,
                State::Round => is_possible,
                State::Cut | State::Failed => false,
            };
            let photo = &collection.photos[item.photo];
            let index = item.bird.filter(|_| is_left)?;
            Some(Cut {
                number,
                path: photo.source.path.clone(),
                index,
                bird: photo.birds().get(index)?.clone(),
            })
        });
        left.collect()
    }

    /// Takes a picture of a bird. Returns whether it is better than the one before.
    pub fn put(&mut self, number: u32, cutout: &Result<Box<Cutout>, String>) -> bool {
        let Some(member) = self.members.get_mut(number as usize) else {
            return false;
        };
        let bird = cutout.as_ref().ok().and_then(|cutout| cutout.small());
        let (Ok(cutout), Some(bird)) = (cutout, bird) else {
            if member.state == State::Wanted {
                member.state = State::Failed;
            }
            return false;
        };
        let state = if cutout.is_round {
            State::Round
        } else {
            State::Cut
        };
        if member.state == state || member.state == State::Cut {
            return false;
        }
        self.has_better |= member.state == State::Round;
        member.state = state;
        while self.birds.len() <= number as usize {
            self.birds.push(nobody());
        }
        self.birds[number as usize] = bird;
        true
    }

    /// No more cutouts come.
    pub fn end(&mut self, result: Result<(), String>) {
        self.problem = result.err();
        if std::mem::take(&mut self.has_better) {
            self.round += 1;
        }
    }

    /// The pictures are gone, and have to be made again.
    pub fn forget(&mut self) {
        for member in &mut self.members {
            member.state = State::Wanted;
        }
        self.has_asked = false;
    }
}

/// Holds the number of a bird that has no picture yet.
fn nobody() -> Bird {
    let pixels = RgbaImage::from_pixel(8, 8, Rgba([0, 0, 0, 255]));
    let mut bird = Bird::new(pixels, About::default()).expect("it has pixels");
    bird.pixels = Arc::new(RgbaImage::new(1, 1));
    bird
}

fn wanted(cx: &Cx, source: Option<&Source>) -> Vec<Item> {
    let collection = cx.collection;
    let with_bird = |item: Item| {
        let bird = item
            .bird
            .or_else(|| collection.photos[item.photo].best_bird())?;
        Some(Item::bird(item.photo, bird))
    };
    let mut items = match source {
        Some(Source::Chosen(items)) => items.iter().copied().filter_map(with_bird).collect(),
        Some(Source::Species) => species(cx),
        Some(Source::Photos) => photos(cx),
        None => match species(cx) {
            few if few.len() < FEW => photos(cx),
            species => species,
        },
    };
    items.dedup();
    let most = if cx.frame.is_desk() {
        MOST
    } else {
        MOST_ON_PHONE
    };
    if items.len() > most {
        let mut best = items.clone();
        best.sort_by(|a, b| worth(collection, *b, *a));
        best.truncate(most);
        items.retain(|item| best.contains(item));
    }
    items
}

/// Compares two birds. The better one is greater.
fn worth(collection: &Collection, a: Item, b: Item) -> Ordering {
    let merit = |item: Item| {
        let bird = item.bird?;
        let photo = collection.photos.get(item.photo)?;
        Some(merit(
            collection.stars(item.photo),
            photo.birds().get(bird)?,
        ))
    };
    merit(a).partial_cmp(&merit(b)).unwrap_or(Ordering::Equal)
}

fn species(cx: &Cx) -> Vec<Item> {
    let named = cx.shown.kinds.iter().filter(|kind| kind.name.is_some());
    Vec::from_iter(
        named
            .map(|kind| kind.best)
            .filter(|item| item.bird.is_some()),
    )
}

fn photos(cx: &Cx) -> Vec<Item> {
    let collection = cx.collection;
    let best = |photos: &[usize]| {
        let shown = photos
            .iter()
            .filter(|photo| cx.shown.photos.contains(photo));
        let items = shown.filter_map(|&photo| {
            let bird = collection.photos[photo].best_bird()?;
            Some(Item::bird(photo, bird))
        });
        items.max_by(|a, b| worth(collection, *a, *b))
    };
    let mut in_series = vec![false; collection.photos.len()];
    let series = collection.series();
    for &photo in series.iter().flatten() {
        in_series[photo] = true;
    }
    let alone = cx.shown.photos.iter().filter(|&&photo| !in_series[photo]);
    let alone = alone.filter_map(|&photo| best(&[photo]));
    let mut items = Vec::from_iter(series.iter().filter_map(|photos| best(photos)).chain(alone));
    items.sort();
    items
}
