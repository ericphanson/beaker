//! Everything that is open: photos, the birds in them, and what the owner decided. This is plain data without egui,
//! threads or files. Views read it, `App` changes it, and `shown` works out what a view shows.

mod filter;
mod shown;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

use beaker::detector::{best, Bird, Class, Worth};
use beaker::geometry::{BBox, PixelRect};
use beaker::photo::{Glance, Source};
use beaker::record::Record;
pub use beaker::series::Rules;
use beaker::series::{rank, Place, Shot};
use beaker::species::{words, Family, Name, Rank};

pub use filter::{direction, Clause, Doing, Filter, NameClass, When, Yours, HABITATS, MONTHS};
pub use shown::{
    family_title, merged, short, title_of, Group, Kind, KindOrder, PhotoOrder, Query, Shown, Within,
};

/// A bird in a photo, or a photo without birds. This is what is selected and what actions work on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Item {
    pub photo: usize,
    pub bird: Option<usize>,
}

impl Item {
    pub fn bird(photo: usize, bird: usize) -> Self {
        Self {
            photo,
            bird: Some(bird),
        }
    }
}

/// One photo and what beaker knows about it. Photos are referred to by their index in `Collection::photos`.
pub struct Photo {
    pub source: Source,
    /// Its `birds` are `None` until the photo has been analyzed, and `width` is `None` until it has been read.
    pub record: Record,
    /// Why it could not be read or analyzed.
    pub problem: Option<String>,
    /// The stars in the XMP file, if the owner gave them.
    pub saved_stars: Option<u8>,
    shot: Shot,
    /// One for each bird.
    marks: Vec<Mark>,
    /// The folder and the file name as `words`, for the search.
    words: String,
}

/// What filters need to know about a bird, worked out once.
struct Mark {
    kind: usize,
    class: NameClass,
    blur: Option<f32>,
    looks: Option<f32>,
    doing: Doing,
}

impl Photo {
    fn new(source: Source) -> Self {
        let path = source.path.to_string_lossy();
        let parts = Vec::from_iter(path.rsplit(['/', '\\']).take(4));
        Self {
            record: Record::new(&source),
            problem: None,
            saved_stars: None,
            shot: Shot::new(&source.path, None, None, &[]),
            marks: Vec::new(),
            words: words(&parts.join(" ")).join(" "),
            source,
        }
    }

    pub fn birds(&self) -> &[Bird] {
        self.record.birds()
    }

    pub fn size(&self) -> Option<[u32; 2]> {
        Some([self.record.width?, self.record.height?])
    }

    pub fn is_analyzed(&self) -> bool {
        self.record.birds.is_some()
    }

    /// The name of the file. File names can contain line breaks and other control characters.
    pub fn file_name(&self) -> String {
        let name = self.source.path.file_name().unwrap_or_default();
        name.to_string_lossy().replace(char::is_control, "?")
    }

    /// The bird by which `beaker cull` ranks the photo.
    pub fn best_bird(&self) -> Option<usize> {
        let best = best(self.birds())?;
        self.birds().iter().position(|bird| bird == best)
    }

    /// `head sharp`, `no birds`, and so on.
    pub fn verdict(&self) -> String {
        match best(self.birds()).and_then(|bird| bird.sharpness) {
            Some(judged) => judged.verdict.to_string(),
            None if self.is_analyzed() => "no birds".into(),
            None => String::new(),
        }
    }
}

/// What to do with one photo when saving.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fate {
    pub photo: usize,
    /// Copy it, if copies are made.
    pub keep: bool,
    /// The stars for its XMP file. `None` removes those that beaker wrote.
    pub stars: Option<u8>,
    /// Whether the owner gave them, not beaker.
    pub is_decided: bool,
}

/// What the owner decided and no XMP file says yet. It is written to the diary after every change; see `kept::Diary`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Own {
    /// Stars from 1 to 5, or `None` for a photo whose choice is left to beaker again. Photos with 3 or more are kept,
    /// the others are rejected. Photos that are not in the map have the stars of their XMP files, if any.
    pub stars: BTreeMap<usize, Option<u8>>,
    /// Names that replace beaker's.
    pub names: BTreeMap<Item, Name>,
}

/// One change by the owner. `None` leaves the choice or the name to beaker.
#[derive(Debug, Clone, Default)]
pub struct Edit {
    pub stars: Vec<(usize, Option<u8>)>,
    pub names: Vec<(Item, Option<Name>)>,
}

impl Edit {
    pub fn photos(&self) -> Vec<usize> {
        let photos = self.stars.iter().map(|(photo, _)| *photo);
        photos
            .chain(self.names.iter().map(|(item, _)| item.photo))
            .collect()
    }
}

#[derive(Default)]
pub struct Collection {
    pub photos: Vec<Photo>,
    pub selection: BTreeSet<Item>,
    own: Own,
    undo: Vec<Edit>,
    redo: Vec<Edit>,
    rules: Rules,
    /// Best shot first, series in the order of the photos. Photos that have not been read yet are in none.
    series: Vec<Vec<usize>>,
    places: HashMap<usize, Place>,
    /// For each photo, the first one of its series. A photo that is in none stands for itself.
    firsts: Vec<usize>,
    kinds: Vec<KindInfo>,
    kind_by_name: HashMap<String, usize>,
    /// Changes whenever something changes that `shown` depends on.
    version: u64,
    are_series_old: bool,
}

/// What the birds of one kind have in common.
struct KindInfo {
    rank: Rank,
    name: Option<Name>,
    /// Names of the species, its family and its order as `words`, for the search.
    words: String,
}

impl KindInfo {
    fn key(&self) -> &str {
        self.name.as_ref().map_or("", |name| &name.scientific)
    }

    fn is_of(&self, family: &str) -> bool {
        let own = self.name.as_ref().and_then(Name::family);
        own.is_some_and(|own| own.scientific == family)
    }
}

impl Collection {
    pub fn new(sources: Vec<Source>) -> Self {
        Self {
            photos: sources.into_iter().map(Photo::new).collect(),
            ..Self::default()
        }
    }

    pub fn version(&self) -> u64 {
        self.version
    }

    fn change(&mut self) {
        self.version += 1;
        self.are_series_old = true;
    }

    /// Replaces what is known about a photo.
    pub fn note(&mut self, photo: usize, record: Record) {
        let one = &mut self.photos[photo];
        one.shot = Shot::new(
            &one.source.path,
            record.taken,
            record.focal_mm,
            record.birds(),
        );
        one.record = record;
        one.problem = None;
        self.mark(photo);
        self.change();
    }

    /// Notes sizes and times, so that the photos have their places before they are read.
    pub fn note_glances(&mut self, all: Vec<(usize, Glance)>) {
        for (photo, Glance { size, taken }) in all {
            let one = &mut self.photos[photo];
            if one.record.width.is_none() {
                let [width, height] = [0, 1].map(|side| size.map(|size| size[side]));
                (one.record.width, one.record.height) = (width, height);
                one.record.taken = one.record.taken.or(taken);
                one.shot = Shot::new(&one.source.path, one.record.taken, None, &[]);
            }
        }
        self.change();
    }

    pub fn note_problem(&mut self, photo: usize, problem: String) {
        self.photos[photo].problem = Some(problem);
        self.change();
    }

    /// Notes what the diary says about unsaved stars and corrected names. This is not a change that can be undone.
    pub fn note_own(&mut self, own: Own) {
        let photos = Vec::from_iter(own.names.keys().map(|item| item.photo));
        for (photo, stars) in own.stars {
            self.put_stars(photo, stars);
        }
        self.own.names.extend(own.names);
        photos.into_iter().for_each(|photo| self.mark(photo));
        self.change();
    }

    /// Notes the stars that are in XMP files now.
    pub fn note_saved_stars(&mut self, stars: &[(usize, Option<u8>)]) {
        for &(photo, stars) in stars {
            self.photos[photo].saved_stars = stars;
            if self.own.stars.get(&photo) == Some(&stars) {
                self.own.stars.remove(&photo);
            }
        }
        self.change();
    }

    /// Notes the stars that were just written into XMP files. Whatever the owner has changed meanwhile stays.
    pub fn note_written_stars(&mut self, stars: &[(usize, Option<u8>)]) {
        for &(photo, stars) in stars {
            let now = self.stars(photo);
            self.photos[photo].saved_stars = stars;
            self.put_stars(photo, now);
        }
        self.change();
    }

    /// Forgets the stars that are not in an XMP file.
    pub fn forget_stars(&mut self, photo: usize) {
        if self.own.stars.remove(&photo).is_some() {
            self.change();
        }
    }

    /// Works out `marks` after a change of the birds or their names.
    fn mark(&mut self, photo: usize) {
        let mut marks = Vec::new();
        for k in 0..self.photos[photo].birds().len() {
            let (rank, name) = self.name(Item::bird(photo, k));
            let name = name.cloned();
            let bird = &self.photos[photo].birds()[k];
            let class = match rank {
                _ if bird.is_doubtful() => NameClass::Doubtful,
                Rank::Species => NameClass::Species,
                Rank::Genus | Rank::Family => NameClass::Group,
                Rank::Bird => NameClass::Unnamed,
            };
            let judged = bird.sharpness.filter(|judged| judged.part == Class::Head);
            marks.push(Mark {
                class,
                blur: judged.map(|judged| judged.sharpness.blur),
                looks: bird.head.and_then(|head| head.angle_degrees),
                doing: Doing::of(bird.body.pose.map(|pose| pose.name)),
                kind: self.kind(rank, name),
            });
        }
        self.photos[photo].marks = marks;
    }

    fn kind(&mut self, rank: Rank, name: Option<Name>) -> usize {
        let key = name.as_ref().map_or("", |name| &name.scientific);
        if let Some(&kind) = self.kind_by_name.get(key) {
            return kind;
        }
        let family = name.as_ref().and_then(Name::family);
        let family = family.map(|family| [family.scientific, family.english, family.order]);
        let own = name
            .iter()
            .flat_map(|name| [Some(&*name.scientific), name.english.as_deref()]);
        let all = own.flatten().chain(family.into_iter().flatten());
        let words = all.flat_map(words);
        self.kind_by_name.insert(key.into(), self.kinds.len());
        self.kinds.push(KindInfo {
            rank,
            words: Vec::from_iter(words).join(" "),
            name,
        });
        self.kinds.len() - 1
    }

    /// The name of a bird: the owner's if there is one, otherwise beaker's.
    pub fn name(&self, item: Item) -> (Rank, Option<&Name>) {
        if let Some(name) = self.own.names.get(&item) {
            return (Rank::Species, Some(name));
        }
        let bird = item
            .bird
            .and_then(|k| self.photos[item.photo].birds().get(k));
        match bird.and_then(|bird| bird.species.as_ref()) {
            Some(answer) => (answer.rank, answer.name.as_ref()),
            None => (Rank::Bird, None),
        }
    }

    pub fn own(&self) -> &Own {
        &self.own
    }

    /// Applies a change by the owner, which can be undone. Returns whether anything changed.
    pub fn edit(&mut self, edit: Edit) -> bool {
        let before = self.own.clone();
        let undo = self.put(edit);
        if self.own == before {
            return false;
        }
        self.undo.push(undo);
        self.redo.clear();
        true
    }

    /// Takes back the last change. Returns the photos that it was about.
    pub fn undo(&mut self) -> Option<Vec<usize>> {
        let edit = self.undo.pop()?;
        let redo = self.put(edit);
        let photos = redo.photos();
        self.redo.push(redo);
        Some(photos)
    }

    pub fn redo(&mut self) -> Option<Vec<usize>> {
        let edit = self.redo.pop()?;
        let undo = self.put(edit);
        let photos = undo.photos();
        self.undo.push(undo);
        Some(photos)
    }

    fn put_stars(&mut self, photo: usize, stars: Option<u8>) {
        if self.photos[photo].saved_stars == stars {
            self.own.stars.remove(&photo);
        } else {
            self.own.stars.insert(photo, stars);
        }
    }

    /// Applies `edit` and returns the edit that takes it back.
    fn put(&mut self, edit: Edit) -> Edit {
        let mut back = Edit::default();
        for (photo, stars) in edit.stars {
            back.stars.push((photo, self.stars(photo)));
            self.put_stars(photo, stars);
        }
        for (item, name) in edit.names {
            let before = match name {
                Some(name) => self.own.names.insert(item, name),
                None => self.own.names.remove(&item),
            };
            back.names.push((item, before));
            self.mark(item.photo);
        }
        // The same photo can be in it twice.
        back.stars.reverse();
        back.names.reverse();
        self.change();
        back
    }

    /// The owner's stars.
    pub fn stars(&self, photo: usize) -> Option<u8> {
        let saved = self.photos[photo].saved_stars;
        self.own.stars.get(&photo).copied().unwrap_or(saved)
    }

    /// Whether the owner decided to keep a photo (`true`) or rejected it (`false`).
    pub fn decision(&self, photo: usize) -> Option<bool> {
        self.stars(photo).map(|stars| stars >= 3)
    }

    /// Whether the model has said what any of the birds is doing. Older results do not have this.
    pub fn has_poses(&self) -> bool {
        let mut marks = self.photos.iter().flat_map(|photo| &photo.marks);
        marks.any(|mark| mark.doing != Doing::Unclear)
    }

    pub fn has_habitats(&self) -> bool {
        self.photos
            .iter()
            .any(|photo| photo.record.habitat.is_some())
    }

    /// How many photos have stars that are not in their XMP files yet.
    #[cfg(test)]
    pub fn unsaved_stars(&self) -> usize {
        self.own.stars.len()
    }

    pub fn set_rules(&mut self, rules: Rules) {
        if self.rules != rules {
            self.rules = rules;
            self.change();
        }
    }

    /// Groups the shots into series again if anything changed. This takes a few milliseconds for thousands of
    /// photos, so it is called once per frame and not after every change.
    pub fn refresh(&mut self) {
        if !std::mem::take(&mut self.are_series_old) {
            return;
        }
        let read = |(_, photo): &(usize, &Photo)| photo.record.width.is_some();
        let (read, shots): (Vec<usize>, Vec<&Shot>) = (self.photos.iter().enumerate())
            .filter(read)
            .map(|(i, photo)| (i, &photo.shot))
            .unzip();
        let ranked = rank(&shots, &self.rules);
        let places = ranked.iter().flatten();
        self.places = places.map(|&(k, place)| (read[k], place)).collect();
        let series = ranked
            .iter()
            .map(|series| series.iter().map(|&(k, _)| read[k]).collect());
        self.series = series.collect();
        self.firsts = (0..self.photos.len()).collect();
        for series in &self.series {
            let first = series.iter().copied().min().unwrap_or_default();
            series.iter().for_each(|&photo| self.firsts[photo] = first);
        }
    }

    pub fn series(&self) -> &[Vec<usize>] {
        &self.series
    }

    /// Where a photo is in its series, and whether beaker proposes to keep it.
    pub fn place(&self, photo: usize) -> Option<&Place> {
        self.places.get(&photo)
    }

    /// Whether a photo is kept, by the owner's decision or else by beaker's proposal.
    pub fn keeps(&self, photo: usize) -> bool {
        let proposed = || self.place(photo).is_some_and(|place| place.keep);
        self.decision(photo).unwrap_or_else(proposed)
    }

    /// What to do with a photo when it is saved, or `None` if neither beaker nor the owner has judged it. Without a
    /// bird, a photo gets no stars unless the owner gave it some.
    pub fn fate(&self, photo: usize) -> Option<Fate> {
        let own = self.stars(photo);
        let one = &self.photos[photo];
        (own.is_some() || one.is_analyzed()).then(|| Fate {
            photo,
            keep: self.keeps(photo),
            stars: own.or_else(|| self.place(photo)?.stars(one.birds())),
            is_decided: own.is_some(),
        })
    }

    /// The series in which a photo is, best shot first.
    pub fn series_of(&self, photo: usize) -> Option<&Vec<usize>> {
        self.series.iter().find(|series| series.contains(&photo))
    }

    /// The first photo of the series in which a photo is.
    pub fn first_of(&self, photo: usize) -> usize {
        self.firsts.get(photo).copied().unwrap_or(photo)
    }

    /// A number for the birds that count as the same: all birds of a species, and otherwise those of a series. That two
    /// birds are both gulls, or that beaker knows neither of them, does not make them the same species. The number stays
    /// the same as long as the photos are open.
    pub fn same(&self, item: Item) -> usize {
        let marks = &self.photos[item.photo].marks;
        match item.bird.and_then(|bird| marks.get(bird)) {
            Some(mark) if self.kinds[mark.kind].rank == Rank::Species => 2 * mark.kind,
            _ => 2 * self.first_of(item.photo) + 1,
        }
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    /// Where to look closely at a bird.
    pub fn sight(&self, item: Item) -> Option<Sight> {
        let one = &self.photos[item.photo];
        let (size, bird) = (one.size()?, one.birds().get(item.bird?)?);
        let body = bird.body.bbox;
        Some(match &bird.head {
            Some(head) => Sight {
                size,
                body,
                eye: eye(bird).unwrap_or(head.bbox.center()),
                head: head.bbox.area().sqrt(),
                has_head: true,
            },
            None => Sight {
                size,
                body,
                eye: (body.center().0, body.y1 + 0.25 * body.height()),
                head: 0.3 * body.area().sqrt(),
                has_head: false,
            },
        })
    }

    /// The bird in a shot of a series that is most like the one by which the best shot is judged.
    pub fn best_bird_of_series(&self, photo: usize) -> Option<usize> {
        let first = self.series_of(photo).map_or(photo, |series| series[0]);
        let (from, to) = (&self.photos[first], &self.photos[photo]);
        let model = from.birds()[from.best_bird()?].body.bbox;
        let (small, large) = (from.size()?, to.size()?);
        let scale = [0, 1].map(|k| large[k] as f32 / small[k] as f32);
        let (x, y) = model.center();
        let (x, y) = (x * scale[0], y * scale[1]);
        let area = model.area() * scale[0] * scale[1];
        // Among gulls around a pelican, the size says more than the place.
        let unlike = |&k: &usize| {
            let bbox = to.birds()[k].body.bbox;
            let at = bbox.center();
            let far = (at.0 - x).hypot(at.1 - y) / area.sqrt();
            far + (bbox.area() / area).ln().abs()
        };
        let all = 0..to.birds().len();
        all.min_by(|a, b| unlike(a).total_cmp(&unlike(b)))
    }

    /// Where to look closely at a shot of a series: at the same bird in all of them, namely the one by which the best shot
    /// is judged. If its head was not found, or not even the bird, this is the place where the best shot has it. `None`
    /// if there is no bird in the best shot either.
    ///
    /// Tried on series made from 120 public-domain photos with known shifts: 2 of 343 shots are more than 200 pixels
    /// off. With the head by which each shot itself is judged, it was 37. Not tried on real series.
    pub fn sight_in_series(&self, photo: usize) -> Option<Sight> {
        let size = self.photos[photo].size()?;
        let own = self.best_bird_of_series(photo);
        let first = self.series_of(photo)?[0];
        let model = Item::bird(first, self.photos[first].best_bird()?);
        let model = self.sight(model)?;
        let scale = [0, 1].map(|k| size[k] as f32 / model.size[k] as f32);
        let here = |(x, y): (f32, f32)| (x * scale[0], y * scale[1]);
        let head = model.head * (scale[0] * scale[1]).sqrt();
        let Some(own) = own.and_then(|k| self.sight(Item::bird(photo, k))) else {
            let ([x1, y1], [x2, y2]) = (
                [model.body.x1, model.body.y1],
                [model.body.x2, model.body.y2],
            );
            let ((x1, y1), (x2, y2)) = (here((x1, y1)), here((x2, y2)));
            return Some(Sight {
                size,
                body: BBox { x1, y1, x2, y2 },
                eye: here(model.eye),
                head,
                has_head: false,
            });
        };
        if own.has_head && model.has_head {
            // Heads that turn have boxes of other sizes, but the bird is as far away as before.
            let is_near = (0.7..1.4).contains(&(own.head / head));
            let head = if is_near { head } else { own.head };
            return Some(Sight { head, ..own });
        }
        let (from, to) = (model.body, own.body);
        let x = (model.eye.0 - from.x1) / from.width().max(1.0);
        let y = (model.eye.1 - from.y1) / from.height().max(1.0);
        let eye = (to.x1 + x * to.width(), to.y1 + y * to.height());
        Some(Sight { eye, head, ..own })
    }

    /// Photos that still have to be analyzed.
    pub fn unanalyzed(&self) -> Vec<usize> {
        let is_open = |photo: &Photo| !photo.is_analyzed() && photo.problem.is_none();
        let photos = self.photos.iter().enumerate();
        photos
            .filter(|(_, photo)| is_open(photo))
            .map(|(i, _)| i)
            .collect()
    }

    /// Forgets why photos failed, so that they are analyzed again. Returns these photos.
    pub fn forget_problems(&mut self) -> Vec<usize> {
        let failed = Vec::from_iter(self.failed().map(|(photo, _)| photo));
        for &photo in &failed {
            self.photos[photo].problem = None;
        }
        self.change();
        failed
    }

    pub fn failed(&self) -> impl Iterator<Item = (usize, &str)> {
        let photos = self.photos.iter().enumerate();
        photos.filter_map(|(i, photo)| Some((i, photo.problem.as_deref()?)))
    }

    /// The birds of a photo, or the photo itself if there are none.
    pub fn items(&self, photo: usize) -> Vec<Item> {
        match self.photos[photo].birds().len() {
            0 => vec![Item { photo, bird: None }],
            birds => (0..birds).map(|bird| Item::bird(photo, bird)).collect(),
        }
    }

    fn info(&self, key: &str) -> Option<&Name> {
        self.kinds[*self.kind_by_name.get(key)?].name.as_ref()
    }

    /// What a kind is called that is somewhere in the collection, by the scientific name.
    pub fn title(&self, key: &str) -> Option<String> {
        let kind = &self.kinds[*self.kind_by_name.get(key)?];
        Some(title_of(kind.rank, kind.name.as_ref(), true))
    }

    /// What a bird is called.
    pub fn title_of(&self, item: Item) -> String {
        let (rank, name) = self.name(item);
        title_of(rank, name, self.is_identified(item))
    }

    /// Whether beaker has tried to identify a bird, or the owner has named it.
    pub fn is_identified(&self, item: Item) -> bool {
        let birds = self.photos[item.photo].birds();
        let bird = item.bird.and_then(|bird| birds.get(bird));
        self.name(item).1.is_some() || bird.is_some_and(|bird| bird.species.is_some())
    }

    /// How many photos show a bird that may be of this species, though beaker is not sure, and what they are called.
    pub fn candidates(&self, key: &str) -> BTreeMap<String, usize> {
        let mut kinds = BTreeMap::new();
        for (photo, one) in self.photos.iter().enumerate() {
            let may_be = |k: &usize| {
                let answer = one.birds()[*k].species.as_ref();
                let guesses = answer.iter().flat_map(|answer| &answer.guesses);
                let mut likely = guesses.filter(|guess| guess.probability >= 0.03);
                let (rank, _) = self.name(Item::bird(photo, *k));
                rank != Rank::Species && likely.any(|guess| guess.scientific == key)
            };
            if let Some(k) = (0..one.birds().len()).find(may_be) {
                let (_, name) = self.name(Item::bird(photo, k));
                let name = name.map_or(String::new(), |name| name.scientific.clone());
                *kinds.entry(name).or_default() += 1;
            }
        }
        kinds
    }

    /// Whether there are birds with this scientific name, or without a name for "".
    pub fn has_kind(&self, key: &str) -> bool {
        self.has(|kind| kind.key() == key)
    }

    pub fn has_family(&self, key: &str) -> bool {
        self.has(|kind| kind.is_of(key))
    }

    fn has(&self, is_it: impl Fn(&KindInfo) -> bool) -> bool {
        let mut marks = self.photos.iter().flat_map(|photo| &photo.marks);
        marks.any(|mark| is_it(&self.kinds[mark.kind]))
    }

    /// Whether there were birds of this species or family, although all may have other names by now.
    pub fn had(&self, key: &str) -> bool {
        let is_it = |kind: &KindInfo| kind.key() == key || kind.is_of(key);
        self.kinds.iter().any(is_it)
    }

    pub fn family(&self, key: &str) -> Option<&'static Family> {
        self.info(key)?.family()
    }

    pub fn is_selected(&self, photo: usize) -> bool {
        let first = Item { photo, bird: None };
        let mut later = self.selection.range(first..);
        later.next().is_some_and(|item| item.photo == photo)
    }

    /// How many photos are selected.
    pub fn selected_photos(&self) -> usize {
        photos_of(self.selection.iter().copied()).len()
    }
}

/// Where a bird is in a photo, in the pixels of the photo.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sight {
    /// That of the photo.
    pub size: [u32; 2],
    pub body: BBox,
    /// The eye, or the middle of the head.
    pub eye: (f32, f32),
    /// The side of a square as large as the head.
    pub head: f32,
    /// Whether the head was found, or only guessed from the rest.
    pub has_head: bool,
}

fn eye(bird: &Bird) -> Option<(f32, f32)> {
    let eyes = bird.eyes.iter();
    let eye = eyes.max_by(|a, b| a.confidence.total_cmp(&b.confidence))?;
    Some(eye.bbox.center())
}

/// The photos of some birds, each once.
pub fn photos_of(items: impl IntoIterator<Item = Item>) -> Vec<usize> {
    let mut photos = Vec::from_iter(items.into_iter().map(|item| item.photo));
    let mut seen = BTreeSet::new();
    photos.retain(|photo| seen.insert(*photo));
    photos
}

/// Width by height of the tiles of species, and how far down in them the eyes are.
pub const TILE: f32 = 150.0 / 164.0;
pub const EYE: f32 = 0.36;
/// No tile shows less of a photo than this many pixels from side to side.
const LEAST: f32 = 320.0;

/// The part of a photo that shows a bird on a tile. The shape is always `TILE`, and the eye is `EYE` of the way
/// down, unless the bird is so close to the edge of the photo that this is not possible.
pub fn portrait(size: [u32; 2], bird: &Bird) -> PixelRect {
    let [width, height] = size.map(|side| side as f32);
    let body = bird.body.bbox;
    let (head_x, head_y, head) = match &bird.head {
        Some(head) => {
            let (x, y) = head.bbox.center();
            let eye = bird.eyes.first().map(|eye| eye.bbox.center().1);
            (x, eye.unwrap_or(y), head.bbox.area().sqrt())
        }
        None => {
            let side = body.width().max(body.height());
            (body.center().0, body.y1 + 0.42 * body.height(), 0.2 * side)
        }
    };
    // As much as the whole bird needs, but not so much that the head gets tiny.
    let needed = (1.14 * body.width() / TILE)
        .max(1.06 * (body.y2 - head_y) / (1.0 - EYE))
        .max(1.12 * (head_y - body.y1) / EYE);
    let mut tall = needed
        .min(9.0 * head)
        .max(2.2 * head)
        .min(height)
        .min(width / TILE);
    // Closer, if that keeps the eye on the line.
    let fits = (head_y / EYE).min((height - head_y) / (1.0 - EYE));
    if fits >= 2.0 * head {
        tall = tall.min(fits);
    }
    // A small bird is shown with what is around it, not enlarged until it is blurred.
    let least = (LEAST / TILE).min(fits.max(tall));
    let tall = tall.max(least).min(height).min(width / TILE);
    let wide = tall * TILE;
    // The head has more room on the side to which it looks.
    let looks = bird.head.and_then(|head| head.angle_degrees);
    let looks = looks.map_or(0.0, |angle| angle.to_radians().cos());
    let [left, right] = [looks, -looks].map(|away| 0.26 - 0.14 * away.max(0.0));
    let middle = body.center().0;
    let middle = middle.clamp(head_x - left * wide, head_x + right * wide);
    let place =
        |start: f32, side: f32, all: f32| start.clamp(0.0, (all - side).max(0.0)).round() as u32;
    let (x, y) = (
        place(middle - wide / 2.0, wide, width),
        place(head_y - EYE * tall, tall, height),
    );
    PixelRect {
        x,
        y,
        width: (wide.round() as u32).clamp(1, size[0].saturating_sub(x).max(1)),
        height: (tall.round() as u32).clamp(1, size[1].saturating_sub(y).max(1)),
    }
}

/// Photos in a grid are between these shapes, width by height. More extreme ones are cropped to them.
pub const SHAPES: [f32; 2] = [0.5, 2.5];

/// A part of a photo with this shape (width by height) around a bird, or its head, which takes up about `share` of it.
/// Where the photo is too narrow for all of the bird, its head is in the picture.
pub fn around(size: [u32; 2], bird: &Bird, is_head: bool, shape: f32, share: f32) -> PixelRect {
    around_at_least(LEAST, size, bird, is_head, shape, share)
}

/// The same, but at least `least` pixels wide if the photo is.
pub fn around_at_least(
    least: f32,
    size: [u32; 2],
    bird: &Bird,
    is_head: bool,
    shape: f32,
    share: f32,
) -> PixelRect {
    let head = bird.head.as_ref().unwrap_or(&bird.body).bbox;
    let bbox = if is_head { head } else { bird.body.bbox };
    let [wide, high] = size.map(|side| side as f32);
    let own = (bbox.x2 - bbox.x1).max((bbox.y2 - bbox.y1) * shape) / share;
    let width = own.max(least).min(wide).min(high * shape);
    let width = width.max(shape.max(1.0));
    let height = width / shape;
    let place = |[from, to]: [f32; 2], [head_from, head_to]: [f32; 2], side: f32, all: f32| {
        let middle = if to - from > side {
            let head = (head_from + head_to) / 2.0;
            head.clamp(from + 0.45 * side, to - 0.45 * side)
        } else {
            (from + to) / 2.0
        };
        (middle - side / 2.0).clamp(0.0, (all - side).max(0.0)) as u32
    };
    PixelRect {
        x: place([bbox.x1, bbox.x2], [head.x1, head.x2], width, wide),
        y: place([bbox.y1, bbox.y2], [head.y1, head.y2], height, high),
        width: (width as u32).clamp(1, size[0]),
        height: (height as u32).clamp(1, size[1]),
    }
}

/// The shape of a photo in a grid, and the part of it to show if that is not all.
pub fn grid_shape(size: Option<[u32; 2]>) -> (f32, Option<PixelRect>) {
    // Most photos have this shape. The grid changes once the size is known.
    let [width, height] = size.unwrap_or([3, 2]);
    let shape = width as f32 / height.max(1) as f32;
    let fitting = shape.clamp(SHAPES[0], SHAPES[1]);
    if fitting == shape {
        return (shape, None);
    }
    let wide = (height as f32 * fitting).round().min(width as f32) as u32;
    let tall = (width as f32 / fitting).round().min(height as f32) as u32;
    let part = PixelRect {
        x: (width - wide) / 2,
        y: (height - tall) / 2,
        width: wide,
        height: tall,
    };
    (fitting, Some(part))
}

/// Decides which photo of a species is shown for it in the list: the one with the most stars from the owner, then one
/// that is certainly a bird, then the one that `beaker cull` would rank first. Without the owner's stars, a photo is
/// between those with 2 stars, which are rejected, and those with 3.
pub fn merit(stars: Option<u8>, bird: &Bird) -> (u8, bool, Option<Worth>) {
    let stars = stars.map_or(5, |stars| 2 * stars);
    (stars, !bird.is_doubtful(), bird.worth())
}

/// A name for what was opened: `2026 July` or `2026 July and 2 more`. Files with lines of beaker count only alone.
pub fn title(paths: &[impl AsRef<Path>]) -> String {
    let mut paths = Vec::from_iter(paths.iter().map(AsRef::as_ref));
    let is_photos = |path: &Path| {
        path.extension()
            .is_none_or(|extension| extension != "jsonl")
    };
    if paths.iter().any(|path| is_photos(path)) {
        paths.retain(|path| is_photos(path));
    }
    let Some(first) = paths.first() else {
        return String::new();
    };
    let name = first
        .file_name()
        .unwrap_or(first.as_os_str())
        .to_string_lossy();
    let name = name.replace(char::is_control, "?");
    match paths.len() {
        1 => name,
        n => format!("{name} and {} more", n - 1),
    }
}

#[cfg(test)]
pub mod tests;
