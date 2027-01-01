//! What a view shows: a function of the collection, the filter, the level and the sorting.

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, HashMap, HashSet};

use beaker::sort::Sort;
use beaker::species::{Family, Name, Rank};
use chrono::{Datelike, NaiveDateTime};
use serde::{Deserialize, Serialize};

use super::filter::{along, Clause, Filter, Sieve, Yours, HABITATS};
use super::{merit, Collection, Item, KindInfo, Photo};

/// Everything, or only some of the birds.
#[derive(Debug, Clone, Default, PartialEq)]
pub enum Within {
    #[default]
    Everything,
    /// By the scientific name.
    Family(String),
    /// The birds for which `Collection::same` returns this.
    Kind(usize),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum KindOrder {
    #[default]
    Family,
    Name,
    Newest,
    Most,
}

impl KindOrder {
    pub const ALL: [KindOrder; 4] = [
        KindOrder::Family,
        KindOrder::Name,
        KindOrder::Newest,
        KindOrder::Most,
    ];

    pub fn title(self) -> &'static str {
        match self {
            KindOrder::Family => "Family",
            KindOrder::Name => "Name",
            KindOrder::Newest => "Newest first",
            KindOrder::Most => "Number of photos",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PhotoOrder {
    #[default]
    Date,
    Oldest,
    Sharpness,
    Quality,
    File,
}

impl PhotoOrder {
    pub const ALL: [PhotoOrder; 5] = [
        PhotoOrder::Date,
        PhotoOrder::Oldest,
        PhotoOrder::Sharpness,
        PhotoOrder::Quality,
        PhotoOrder::File,
    ];

    pub fn title(self) -> &'static str {
        match self {
            PhotoOrder::Date => "Newest first",
            PhotoOrder::Oldest => "Oldest first",
            PhotoOrder::Sharpness => "Sharpness",
            PhotoOrder::Quality => "Technical quality",
            PhotoOrder::File => "File name",
        }
    }
}

/// What to show.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Query {
    pub filter: Filter,
    pub within: Within,
    pub kinds: KindOrder,
    pub photos: PhotoOrder,
}

/// All birds of a species, or those of a series whose species is not certain. See `Collection::same`.
#[derive(Debug, Clone)]
pub struct Kind {
    /// What `Collection::same` returns for its birds.
    pub id: usize,
    /// The name of the best bird. In a series, others can have a different one.
    pub rank: Rank,
    pub name: Option<Name>,
    /// Whether beaker has tried to identify the best bird, or the owner has named it.
    pub is_identified: bool,
    title: String,
    /// The birds that pass the filter.
    pub items: Vec<Item>,
    /// The one to show in the list of species.
    pub best: Item,
    /// How many photos pass the filter, and how many there are.
    pub photos: usize,
    pub all_photos: usize,
    /// When the last of all its photos was taken.
    pub last: Option<NaiveDateTime>,
}

impl Kind {
    /// The scientific name.
    pub fn key(&self) -> &str {
        self.name.as_ref().map_or("", |name| &name.scientific)
    }

    pub fn title(&self) -> &str {
        &self.title
    }

    pub fn is_species(&self) -> bool {
        self.rank == Rank::Species
    }

    pub fn family(&self) -> Option<&'static Family> {
        self.name.as_ref().and_then(Name::family)
    }
}

/// Neighbors in a list that belong together, such as the species of a family. The index at the right edge and the
/// headings in the list are made from these.
#[derive(Debug, Clone, PartialEq)]
pub struct Group {
    pub title: String,
    /// Shorter, for the index.
    pub short: String,
    /// Groups with the same `parent` are the first to be merged when the index has too little room. Families have
    /// their order here.
    pub parent: String,
    pub start: usize,
    pub len: usize,
}

/// How many birds are left for each choice in the filter column. Each part counts the birds that pass all other parts
/// of the filter.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Facets {
    /// In the order of `NameClass::ALL`.
    pub names: [usize; 4],
    /// Heads from sharp to blurred, in steps of `100 / DETAIL_STEPS` on the line of `along`.
    pub detail: [usize; DETAIL_STEPS],
    /// Birds by the direction in which they look. The first step is centered on 0 degrees, and so on clockwise.
    pub looks: [usize; LOOKS_STEPS],
    /// Birds by year and month.
    pub when: BTreeMap<i32, [usize; 12]>,
    /// In the order of `Doing::ALL`.
    pub doing: [usize; 6],
    /// Birds by the habitat of their photo, in the order of `HABITATS`.
    pub habitat: [usize; 7],
    /// In the order of `Yours::ALL`.
    pub yours: [usize; 4],
}

pub const DETAIL_STEPS: usize = 20;
pub const LOOKS_STEPS: usize = 20;

#[derive(Debug, Clone, Default)]
pub struct Shown {
    /// Species first, then birds of which only the genus or family is certain, then those without a name.
    pub kinds: Vec<Kind>,
    /// How many of `kinds` are species.
    pub species: usize,
    pub kind_groups: Vec<Group>,
    pub photos: Vec<usize>,
    pub photo_groups: Vec<Group>,
    /// How many birds are in `photos` and pass the filter.
    pub birds: usize,
    pub facets: Facets,
}

impl Collection {
    /// Works out what to show. For thousands of photos this takes a few milliseconds, so `App` keeps the result until
    /// the collection or the query changes.
    pub fn shown(&self, query: &Query) -> Shown {
        let sieve = Sieve::new(&query.filter);
        let mut kinds: HashMap<usize, Kind> = HashMap::new();
        let mut counted = HashSet::new();
        let (mut photos, mut birds, mut facets) = (Vec::new(), 0, Facets::default());
        // Looking up a family takes too long to do it for each bird.
        let is_shown = |kind: &KindInfo| match &query.within {
            Within::Family(family) => kind.is_of(family),
            _ => true,
        };
        let is_shown = Vec::from_iter(self.kinds.iter().map(is_shown));
        let is_within = |item: Item, kind: usize| match query.within {
            Within::Kind(own) => self.same(item) == own,
            _ => is_shown[kind],
        };
        for (item, mark, fails) in self.sift(&sieve) {
            let photo = &self.photos[item.photo];
            let Some((mark, bird)) = mark.zip(item.bird) else {
                if fails == 0 && query.within == Within::Everything {
                    photos.push(item.photo);
                }
                continue;
            };
            if !is_within(item, mark.kind) {
                continue;
            }
            facets.count(fails, mark, photo.record.taken);
            let habitat = photo.record.habitat;
            if let Some(habitat) = habitat.filter(|_| fails & !Clause::Habitat.bit() == 0) {
                let place = HABITATS.iter().position(|one| *one == habitat.name);
                facets.habitat[place.expect("all are listed")] += 1;
            }
            if fails & !Clause::Yours.bit() == 0 {
                for (yours, count) in Yours::ALL.into_iter().zip(&mut facets.yours) {
                    *count += usize::from(self.is_yours(item.photo, yours));
                }
            }
            let bird = &photo.birds()[bird];
            let id = self.same(item);
            let kind = kinds.entry(id).or_insert_with(|| Kind {
                id,
                rank: Rank::Bird,
                name: None,
                is_identified: false,
                title: String::new(),
                items: Vec::new(),
                best: item,
                photos: 0,
                all_photos: 0,
                last: None,
            });
            // Birds of one kind in the same photo follow each other, but birds of other kinds can be in between.
            let taken = photo.record.taken;
            kind.all_photos += usize::from(counted.insert((id, item.photo)));
            kind.last = [kind.last, taken].into_iter().flatten().max();
            if fails != 0 {
                continue;
            }
            let is_new = kind
                .items
                .last()
                .is_none_or(|last| last.photo != item.photo);
            kind.photos += usize::from(is_new);
            let merit = |item: Item, bird| merit(self.stars(item.photo), bird);
            let old = &self.photos[kind.best.photo].birds()[kind.best.bird.unwrap_or(0)];
            let order = merit(item, bird).partial_cmp(&merit(kind.best, old));
            if kind.items.is_empty() || order == Some(Ordering::Greater) {
                kind.best = item;
            }
            kind.items.push(item);
            birds += 1;
            if photos.last() != Some(&item.photo) {
                photos.push(item.photo);
            }
        }
        let mut kinds = Vec::from_iter(kinds.into_values().filter(|kind| !kind.items.is_empty()));
        for kind in &mut kinds {
            let (rank, name) = self.name(kind.best);
            (kind.rank, kind.name) = (rank, name.cloned());
            (kind.is_identified, kind.title) =
                (self.is_identified(kind.best), self.title_of(kind.best));
        }
        sort_kinds(&mut kinds, query.kinds);
        let dates = self.dates();
        self.sort_photos(&mut photos, query.photos, &dates);
        Shown {
            species: kinds.iter().filter(|kind| kind.is_species()).count(),
            kind_groups: group(&kinds, |kind| kind_group(kind, query.kinds)),
            photo_groups: self.photo_groups(&photos, query.photos, &dates),
            kinds,
            photos,
            birds,
            facets,
        }
    }

    /// The bird that is in the focus when one of the photos is opened: the one of the species whose photos are shown, or
    /// the best one.
    pub fn focus(&self, shown: &Shown, query: &Query, photo: usize) -> Item {
        let kind = shown.kinds.first();
        let kind = kind.filter(|_| matches!(query.within, Within::Kind(_)));
        let own = kind.and_then(|kind| kind.items.iter().find(|item| item.photo == photo));
        // `shown` can be older than the birds.
        let birds = self.photos[photo].birds().len();
        let own = own.filter(|item| item.bird.is_some_and(|bird| bird < birds));
        own.copied().unwrap_or(Item {
            photo,
            bird: self.photos[photo].best_bird(),
        })
    }

    /// When each photo was taken. One that has not been read yet is where its file is among the others, so that it does
    /// not go somewhere else as soon as its date is known.
    fn dates(&self) -> Vec<Option<NaiveDateTime>> {
        let mut last = None;
        let date = |photo: &super::Photo| {
            if photo.record.width.is_some() {
                last = photo.record.taken;
            }
            photo.record.taken.or(last)
        };
        self.photos.iter().map(date).collect()
    }

    fn sort_photos(
        &self,
        photos: &mut [usize],
        order: PhotoOrder,
        dates: &[Option<NaiveDateTime>],
    ) {
        let taken = |photo: usize| dates[photo];
        // A head that is too small to judge can have as much detail as another. The groups are by verdict.
        let by_sharpness = |&a: &usize, &b: &usize| {
            let [a, b] = [a, b].map(|photo| {
                let judged = self.photos[photo].judged();
                let detail = judged.and_then(|judged| judged.sharpness.detail);
                let verdict = judged.map(|judged| judged.verdict);
                ((verdict.is_none(), verdict), detail.unwrap_or(0.0))
            });
            a.0.cmp(&b.0).then(b.1.total_cmp(&a.1))
        };
        match order {
            // Photos without a date come last either way.
            PhotoOrder::Date => photos.order_by_key(|&photo| Reverse(taken(photo))),
            PhotoOrder::Oldest => {
                photos.order_by_key(|&photo| (taken(photo).is_none(), taken(photo)))
            }
            PhotoOrder::Sharpness => photos.order_by(by_sharpness),
            PhotoOrder::Quality => {
                let quality = |photo: usize| self.photos[photo].record.quality.unwrap_or(-1.0);
                photos.order_by(|&a, &b| quality(b).total_cmp(&quality(a)));
            }
            PhotoOrder::File => {
                let names = Vec::from_iter(self.photos.iter().map(Photo::file_name));
                photos.order_by_key(|&photo| &names[photo]);
            }
        }
    }

    /// Days, if there are several photos of most of them, or else months or years.
    fn photo_groups(
        &self,
        photos: &[usize],
        order: PhotoOrder,
        dates: &[Option<NaiveDateTime>],
    ) -> Vec<Group> {
        if !matches!(order, PhotoOrder::Date | PhotoOrder::Oldest) {
            return group(photos, |&photo| self.photo_group(photo, order));
        }
        let by = |format: &str| {
            group(photos, |&photo| match dates[photo] {
                Some(taken) => {
                    let year = taken.year().to_string();
                    let short = match format {
                        "%Y" => year.clone(),
                        _ => taken.format("%b %Y").to_string(),
                    };
                    [taken.format(format).to_string(), short, year]
                }
                None => ["No date", "No date", ""].map(String::from),
            })
        };
        let formats = ["%B %-d, %Y", "%B %Y"].into_iter().map(by);
        let has_several = |groups: &Vec<Group>| 2 * photos.len() >= 5 * groups.len();
        formats.into_iter().find(has_several).unwrap_or(by("%Y"))
    }

    fn photo_group(&self, photo: usize, order: PhotoOrder) -> [String; 3] {
        let one = &self.photos[photo];
        let same = |title: String| [title.clone(), title, String::new()];
        match order {
            PhotoOrder::Date | PhotoOrder::Oldest => same(String::new()),
            PhotoOrder::Sharpness => {
                let verdict = one.judged().map(|judged| judged.verdict.to_string());
                let mut title = verdict.or(one.word()).unwrap_or_default();
                if let Some(first) = title.get_mut(..1) {
                    first.make_ascii_uppercase();
                }
                same(title)
            }
            PhotoOrder::Quality => same(match one.record.quality {
                Some(quality) => {
                    format!("{} and up", (quality / 10.0).floor().clamp(0.0, 9.0) * 10.0)
                }
                None => "No score".into(),
            }),
            PhotoOrder::File => same(first_letter(&one.file_name())),
        }
    }
}

impl Facets {
    fn count(&mut self, fails: u8, mark: &super::Mark, taken: Option<NaiveDateTime>) {
        let passes_but_for = |clause: Clause| fails & !clause.bit() == 0;
        if passes_but_for(Clause::Names) {
            self.names[mark.class as usize] += 1;
        }
        if passes_but_for(Clause::Doing) {
            self.doing[mark.doing as usize] += 1;
        }
        if let Some(detail) = mark.detail.filter(|_| passes_but_for(Clause::Detail)) {
            let step = (along(detail) / 100.0 * DETAIL_STEPS as f32) as usize;
            self.detail[step.min(DETAIL_STEPS - 1)] += 1;
        }
        if let Some(angle) = mark.looks.filter(|_| passes_but_for(Clause::Looks)) {
            let step = (angle.rem_euclid(360.0) / 360.0 * LOOKS_STEPS as f32).round() as usize;
            self.looks[step % LOOKS_STEPS] += 1;
        }
        if let Some(taken) = taken.filter(|_| passes_but_for(Clause::When)) {
            self.when.entry(taken.year()).or_default()[taken.month0() as usize] += 1;
        }
    }
}

fn sort_kinds(kinds: &mut [Kind], order: KindOrder) {
    let position = |kind: &Kind| kind.name.as_ref().map_or(usize::MAX, Name::position);
    let rank = |kind: &Kind| match kind.rank {
        Rank::Species => 0,
        Rank::Genus | Rank::Family => 1,
        Rank::Bird if kind.is_identified => 2,
        Rank::Bird => 3,
    };
    kinds.order_by(|a, b| {
        let by_order = match order {
            KindOrder::Family => position(a).cmp(&position(b)),
            KindOrder::Name => Ordering::Equal,
            KindOrder::Newest => b.last.cmp(&a.last),
            KindOrder::Most => b.photos.cmp(&a.photos),
        };
        let by_name = || a.title().cmp(b.title()).then(a.id.cmp(&b.id));
        rank(a).cmp(&rank(b)).then(by_order).then_with(by_name)
    });
}

fn first_letter(text: &str) -> String {
    capitalized(text).chars().take(1).collect()
}

/// Title, short title and parent of the group in which a kind is.
fn kind_group(kind: &Kind, order: KindOrder) -> [String; 3] {
    let same = |title: String| [title.clone(), title, String::new()];
    if !kind.is_identified {
        return ["Not identified", "Not identified", "~"].map(String::from);
    }
    if !kind.is_species() {
        return ["Not sure of the species", "Not sure", "~"].map(String::from);
    }
    match order {
        KindOrder::Family => match kind.family() {
            Some(family) => {
                let title = family_title(family);
                [title.clone(), short(&title), family.order.into()]
            }
            None => ["Other birds", "Others", ""].map(String::from),
        },
        KindOrder::Name => same(first_letter(kind.title())),
        KindOrder::Newest => same(match kind.last {
            Some(last) => last.year().to_string(),
            None => "No date".into(),
        }),
        KindOrder::Most => same(match kind.photos {
            100.. => "100 and more".into(),
            30.. => "30 to 99".into(),
            10.. => "10 to 29".into(),
            3.. => "3 to 9".into(),
            photos => beaker::count(photos, "photo"),
        }),
    }
}

/// What to call birds in a list. A genus or a family stands for a bird of which the species is not certain.
pub fn title_of(rank: Rank, name: Option<&Name>, is_identified: bool) -> String {
    let Some(name) = name else {
        return match is_identified {
            true => "Unknown bird".into(),
            false => "Not named yet".into(),
        };
    };
    let english = name.english.clone();
    if rank == Rank::Species {
        return english.unwrap_or(name.scientific.clone());
    }
    let family = || name.family().map(family_title);
    let many = english.filter(|_| rank == Rank::Genus).or_else(family);
    match many {
        Some(many) => format!("{}, species unsure", singular(&short(&many))),
        None => format!("{}, species unsure", name.scientific),
    }
}

/// `Thrush` for `Thrushes`
fn singular(many: &str) -> String {
    // The first that fits counts.
    const ENDINGS: [(&str, &str); 17] = [
        ("Cinclodes", "Cinclodes"),
        ("Melidectes", "Melidectes"),
        ("Piprites", "Piprites"),
        ("Sirystes", "Sirystes"),
        ("Xenops", "Xenops"),
        ("eese", "oose"),
        ("mice", "mouse"),
        ("pies", "pie"),
        ("kies", "kie"),
        ("illies", "illie"),
        ("ies", "y"),
        ("ouses", "ouse"),
        ("ches", "ch"),
        ("shes", "sh"),
        ("ses", "s"),
        ("zes", "z"),
        ("s", ""),
    ];
    let one = |(many_end, one_end)| Some(format!("{}{one_end}", many.strip_suffix(many_end)?));
    ENDINGS
        .into_iter()
        .find_map(one)
        .unwrap_or_else(|| many.into())
}

/// The English name of a family in sentence case: `Tits, chickadees, and titmice`, but `Old World flycatchers`.
pub fn family_title(family: &Family) -> String {
    const PROPER: [&str; 8] = [
        "New", "Old", "World", "Zealand", "African", "Grauer's", "Rican", "Papuan",
    ];
    let words = family
        .english
        .split(' ')
        .map(|word| match PROPER.contains(&word) {
            true => word.to_string(),
            false => word.to_lowercase(),
        });
    capitalized(&Vec::from_iter(words).join(" "))
}

/// A short name for the index: the first bird in the name of the family, without what comes before it if that is long.
/// `Tits` for `Long-tailed tits and bushtits`
pub fn short(title: &str) -> String {
    const LONGEST: usize = 13;
    let first = title.split(',').next().unwrap_or(title);
    let first = first.split(" and ").next().unwrap_or(first);
    // `New World and African parrots` starts with a region, and `Squirrel and Black-bellied Cuckoos` with half a name.
    let is_half = !first.ends_with('s') || first.ends_with("'s") || first.ends_with("ous");
    let is_name = !is_half || !title.contains(" and ") || title.ends_with("llies");
    let mut first = match is_name {
        true => first,
        false => title.rsplit(' ').next().unwrap_or(title),
    };
    if first.len() > LONGEST {
        let regions = ["New World ", "Old World ", "New Zealand "];
        let bare = regions.iter().find_map(|region| first.strip_prefix(region));
        first = bare.unwrap_or(first);
    }
    while let Some((_, rest)) = first.split_once(' ').filter(|_| first.len() > LONGEST) {
        first = rest;
    }
    capitalized(first)
}

fn capitalized(text: &str) -> String {
    let mut letters = text.chars();
    let first = letters.next().into_iter().flat_map(char::to_uppercase);
    first.chain(letters).collect()
}

fn group<T>(list: &[T], group: impl Fn(&T) -> [String; 3]) -> Vec<Group> {
    let mut groups: Vec<Group> = Vec::new();
    for (start, one) in list.iter().enumerate() {
        let [title, short, parent] = group(one);
        match groups.last_mut() {
            Some(last) if last.title == title => last.len += 1,
            _ => groups.push(Group {
                title,
                short,
                parent,
                start,
                len: 1,
            }),
        }
    }
    groups
}

/// Merges neighbors until at most `most` groups are left: first those with the same short name, which are the days of a
/// month, and then always the two that are smallest together, and those with the same parent before others. A merged
/// group is called after its largest part.
pub fn merged(groups: &[Group], most: usize) -> Vec<Group> {
    if groups.len() <= most {
        return groups.to_vec();
    }
    // The size of the part that gave each group its name goes with it.
    let same = groups.chunk_by(|a, b| a.short == b.short);
    let mut groups = Vec::from_iter(same.map(|same| {
        let len = same.iter().map(|group| group.len).sum();
        let group = Group {
            len,
            ..same[0].clone()
        };
        (group, len)
    }));
    while groups.len() > most.max(1) {
        let cost = |pair: &[(Group, usize)]| {
            let (a, b) = (&pair[0].0, &pair[1].0);
            (a.parent != b.parent, a.len + b.len)
        };
        let costs = groups.windows(2).map(cost).enumerate();
        let Some((k, _)) = costs.min_by_key(|&(_, cost)| cost) else {
            break;
        };
        let (next, next_part) = groups.remove(k + 1);
        let (group, part) = &mut groups[k];
        group.len += next.len;
        if next_part > *part {
            (group.title, group.short) = (next.title, next.short);
            (group.parent, *part) = (next.parent, next_part);
        }
    }
    groups.into_iter().map(|(group, _)| group).collect()
}
