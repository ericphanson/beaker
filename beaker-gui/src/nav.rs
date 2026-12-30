//! Where one is: a place, how far one went into it, and what is open over it. The address in a browser says the same,
//! so that the back button, the back gesture and a reload work. `docs/window.md` has the grammar and the rules for the
//! history.

use crate::collection::{Collection, Item, Within};

#[cfg(target_arch = "wasm32")]
use crate::web::History;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Place {
    #[default]
    Species,
    Photos,
    Series,
    Collages,
}

impl Place {
    pub const ALL: [Place; 4] = [
        Place::Species,
        Place::Photos,
        Place::Series,
        Place::Collages,
    ];

    pub fn title(self) -> &'static str {
        match self {
            Place::Species => "Species",
            Place::Photos => "Photos",
            Place::Series => "Series",
            Place::Collages => "Collages",
        }
    }

    fn word(self) -> &'static str {
        match self {
            Place::Species => "species",
            Place::Photos => "photos",
            Place::Series => "series",
            Place::Collages => "collages",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Step {
    /// By the scientific name.
    Family(String),
    /// A species, or a genus or family for birds that are not named more closely, by the scientific name. "" for birds
    /// without a name.
    Kind(String),
    /// The page of a photo, with one of its birds in the focus.
    Photo(Item),
    /// A series, by its first photo, and the shot that is in front.
    Series(usize, usize),
    /// Where the birds of the collage are chosen.
    Birds,
    /// The end of all series.
    End,
}

/// The drawer with the filters, or a sheet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Over {
    Filter,
    Menu,
    Models,
    Work,
    Find,
    Name,
    View,
    Rules,
    Save,
    /// Saves the collage.
    Collage,
    Settings,
    How,
    Licenses,
}

impl Over {
    const ALL: [(Over, &'static str); 13] = [
        (Over::Filter, "filter"),
        (Over::Menu, "menu"),
        (Over::Models, "models"),
        (Over::Work, "work"),
        (Over::Find, "find"),
        (Over::Name, "name"),
        (Over::View, "view"),
        (Over::Rules, "rules"),
        (Over::Save, "save"),
        (Over::Collage, "collage"),
        (Over::Settings, "settings"),
        (Over::How, "how"),
        (Over::Licenses, "licenses"),
    ];
}

/// How one came to an entry of the history.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Via {
    /// By going closer, so the entry before is where one came from.
    In,
    /// By a tab or a link, so the entry before can be anywhere.
    Tab,
}

/// The entries of the history, outside of browsers.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub struct History(Vec<(String, Via)>);

#[cfg(not(target_arch = "wasm32"))]
impl Default for History {
    fn default() -> Self {
        Self(vec![("#species".into(), Via::Tab)])
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl History {
    pub fn here(&self) -> (String, Via) {
        self.0.last().cloned().expect("there is always an entry")
    }

    pub fn push(&mut self, address: &str, via: Via) {
        self.0.push((address.into(), via));
    }

    pub fn replace(&mut self, address: &str, via: Via) {
        self.0.pop();
        self.push(address, via);
    }

    pub fn back(&mut self) {
        if self.0.len() > 1 {
            self.0.pop();
        }
    }
}

/// Every place remembers how far one went into it.
#[derive(Debug, Default)]
pub struct Nav {
    pub place: Place,
    pub over: Option<Over>,
    steps: [Vec<Step>; 4],
    history: History,
    /// The address that `history` had when this was last the same.
    known: String,
}

impl Nav {
    pub fn steps(&self) -> &[Step] {
        &self.steps[self.place as usize]
    }

    fn steps_mut(&mut self) -> &mut Vec<Step> {
        &mut self.steps[self.place as usize]
    }

    fn push(&mut self, via: Via) {
        self.known = self.address();
        self.history.push(&self.known, via);
    }

    fn replace(&mut self, via: Via) {
        self.known = self.address();
        self.history.replace(&self.known, via);
    }

    /// Goes to a place as it was left, or to its first level if one is there already. Returns false if one was already
    /// there, too.
    pub fn go(&mut self, place: Place) -> bool {
        if self.place == place {
            if self.over.is_some() {
                self.up();
                return true;
            }
            if self.steps().is_empty() {
                return false;
            }
            self.steps_mut().clear();
        }
        self.over = None;
        self.place = place;
        self.push(Via::Tab);
        true
    }

    /// Goes closer. From a sheet or a step of the same kind this replaces the entry in the history, so that the way
    /// back leads out of it at once.
    pub fn enter(&mut self, step: Step) {
        let was_over = self.over.take().is_some_and(|over| over != Over::Filter);
        let steps = self.steps_mut();
        let is_same = |last: &Step| std::mem::discriminant(last) == std::mem::discriminant(&step);
        let is_beside = steps.last().is_some_and(is_same);
        if is_beside {
            steps.pop();
        }
        steps.push(step);
        if is_beside || was_over {
            let (_, via) = self.history.here();
            self.replace(via);
        } else {
            self.push(Via::In);
        }
    }

    /// Opens the filters or a sheet, in place of what is open.
    pub fn open(&mut self, over: Over) {
        if self.over == Some(over) {
            return;
        }
        if self.over.replace(over).is_some() {
            let (_, via) = self.history.here();
            self.replace(via);
        } else {
            self.push(Via::In);
        }
    }

    /// Closes the filters or a sheet.
    pub fn close(&mut self) {
        if self.over.is_some() {
            self.up();
        }
    }

    /// Goes up a level. Returns whether there was one.
    pub fn up(&mut self) -> bool {
        if self.over.is_none() && self.steps().is_empty() {
            return false;
        }
        let (_, via) = self.history.here();
        if via == Via::In {
            // In a browser, `follow` hears of it later.
            self.history.back();
            return true;
        }
        if self.over.take().is_none() {
            self.steps_mut().pop();
        }
        self.replace(Via::Tab);
        true
    }

    /// Goes to the first `steps` steps of the path, or to one step of another kind beside them.
    pub fn back_to(&mut self, steps: usize, step: Option<Step>) {
        let mut path = self.steps().to_vec();
        path.truncate(steps);
        path.extend(step);
        self.visit(self.place, path);
    }

    /// Goes to a path in a place. From a sheet this replaces the entry in the history, so that the way back leads to
    /// where the sheet was opened.
    pub fn visit(&mut self, place: Place, path: Vec<Step>) {
        let is_here = place == self.place && path == self.steps();
        let is_sheet = self.over.is_some_and(|over| over != Over::Filter);
        if is_here {
            return self.close();
        }
        (self.place, self.over) = (place, None);
        *self.steps_mut() = path;
        if is_sheet {
            let (_, via) = self.history.here();
            self.replace(via);
        } else {
            self.push(Via::Tab);
        }
    }

    /// Closes the pages of photos in all places until the photos are known again. The one that was open stays in the
    /// history, so `follow` opens it again.
    pub fn hide_photos(&mut self) {
        for steps in &mut self.steps {
            steps.retain(|step| matches!(step, Step::Family(_) | Step::Kind(_)));
        }
        self.known = self.address();
    }

    /// Goes back from the page of a photo, because the photos have other numbers now.
    pub fn leave_photos(&mut self) {
        self.hide_photos();
        let (address, _) = self.history.here();
        // A sheet can have been closed since then.
        self.over.take_if(|_| !address.contains('!'));
        if address != self.address() {
            self.replace(Via::Tab);
        }
    }

    /// Goes to where the history is, if the back button was used. Returns whether that is somewhere else.
    pub fn follow(&mut self, collection: &Collection) -> bool {
        let (address, via) = self.history.here();
        if address == self.known {
            return false;
        }
        self.read(&address, collection);
        // Nobody goes back to a species whose birds have other names by now, but one step further.
        let (path, _) = address.split_once('!').unwrap_or((&address, ""));
        let last = path
            .rsplit_once('/')
            .map(|(_, last)| step(last, collection));
        if via == Via::In && last == Some(None) {
            self.history.back();
        }
        self.known = address;
        true
    }

    /// Forgets the pages of species without birds in the places that are not open.
    pub fn forget_empty(&mut self, collection: &Collection) {
        let is_there = |step: &Step| match step {
            Step::Kind(key) => collection.has_kind(key),
            Step::Family(key) => collection.has_family(key),
            _ => true,
        };
        for (place, steps) in Place::ALL.into_iter().zip(&mut self.steps) {
            if place != self.place {
                steps.retain(is_there);
            }
        }
    }

    /// Begins at the first level, and forgets where one was in all places.
    pub fn restart(&mut self, place: Place) {
        self.steps = Default::default();
        (self.place, self.over) = (place, None);
        self.replace(Via::Tab);
    }

    pub fn address(&self) -> String {
        let name = |name: &str| name.replace(' ', "_");
        let mut address = format!("#{}", self.place.word());
        for step in self.steps() {
            address += &match step {
                Step::Family(family) => format!("/f-{}", name(family)),
                Step::Kind(kind) => format!("/s-{}", name(kind)),
                Step::Photo(Item {
                    photo,
                    bird: Some(bird),
                }) => format!("/p-{photo}.{bird}"),
                Step::Photo(Item { photo, bird: None }) => format!("/p-{photo}"),
                Step::Series(first, shot) if first == shot => format!("/b-{first}"),
                Step::Series(first, shot) => format!("/b-{first}.{shot}"),
                Step::Birds => "/birds".into(),
                Step::End => "/end".into(),
            };
        }
        let is_open = |(over, _): &&(Over, _)| Some(*over) == self.over;
        if let Some((_, word)) = Over::ALL.iter().find(is_open) {
            address += &format!("!{word}");
        }
        address
    }

    /// Goes to an address. Steps that do not exist, or no longer, are left out.
    pub fn read(&mut self, address: &str, collection: &Collection) {
        let address = address.trim_start_matches('#');
        let (path, over) = address.split_once('!').unwrap_or((address, ""));
        let mut parts = path.split('/');
        let first = parts.next().unwrap_or_default();
        self.place = Place::ALL
            .into_iter()
            .find(|place| place.word() == first)
            .unwrap_or_default();
        *self.steps_mut() = parts.filter_map(|part| step(part, collection)).collect();
        self.over = Over::ALL
            .iter()
            .find(|(_, word)| *word == over)
            .map(|(over, _)| *over);
    }

    pub fn within(&self) -> Within {
        let within = |step: &Step| match step {
            Step::Family(family) => Some(Within::Family(family.clone())),
            Step::Kind(kind) => Some(Within::Kind(kind.clone())),
            _ => None,
        };
        self.steps()
            .iter()
            .rev()
            .find_map(within)
            .unwrap_or_default()
    }

    /// The photo whose page is open.
    pub fn photo(&self) -> Option<Item> {
        match self.steps().last()? {
            Step::Photo(item) => Some(*item),
            _ => None,
        }
    }
}

/// Reads one step of an address, if there is such a thing in the collection.
fn step(part: &str, collection: &Collection) -> Option<Step> {
    let numbers = |text: &str| -> Option<(usize, Option<usize>)> {
        let (first, second) = match text.split_once('.') {
            Some((first, second)) => (first, Some(second.parse().ok()?)),
            None => (text, None),
        };
        Some((first.parse().ok()?, second))
    };
    let photos = &collection.photos;
    let (kind, rest) = part.split_once('-').unwrap_or((part, ""));
    let name = rest.replace('_', " ");
    match kind {
        "f" => collection.has_family(&name).then_some(Step::Family(name)),
        "s" => collection.has_kind(&name).then_some(Step::Kind(name)),
        "p" => {
            let (photo, bird) = numbers(rest)?;
            let birds = photos.get(photo)?.birds().len();
            let bird = bird.filter(|&bird| bird < birds);
            Some(Step::Photo(Item { photo, bird }))
        }
        "b" => {
            let (first, shot) = numbers(rest)?;
            let shot = shot.unwrap_or(first);
            (first.max(shot) < photos.len()).then_some(Step::Series(first, shot))
        }
        "birds" => Some(Step::Birds),
        "end" => Some(Step::End),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collection::tests::{bird, record, sources, EGRET, HERON};

    fn collection() -> Collection {
        let mut collection = Collection::new(sources());
        for (photo, name) in [(0, EGRET), (1, HERON)] {
            let birds = vec![bird(Some(name), 10.0, 0.0), bird(None, 10.0, 0.0)];
            let record = record(&sources()[photo], (2026, 5, 1), 0, birds);
            collection.note(photo, record);
        }
        collection.refresh();
        collection
    }

    fn kind(name: &str) -> Step {
        Step::Kind(name.into())
    }

    /// What the back button does. In a browser it happens outside of the program.
    fn browser_back(nav: &mut Nav) -> String {
        nav.history.back();
        nav.follow(&collection());
        nav.address()
    }

    fn up(nav: &mut Nav) -> String {
        nav.up();
        nav.follow(&collection());
        nav.address()
    }

    #[test]
    fn addresses_are_read_as_they_are_written() {
        let collection = collection();
        for address in [
            "#species",
            "#species/f-Ardeidae/s-Ardea_alba/p-1.1!name",
            "#species/s-",
            "#photos/p-3",
            "#photos!filter",
            "#series/b-1.2",
            "#series/end!save",
            "#collages/birds",
        ] {
            let mut nav = Nav::default();
            nav.read(address, &collection);
            assert_eq!(nav.address(), address);
        }
        // What does not exist is left out.
        for (address, read) in [
            ("", "#species"),
            ("#zoo/f-Zoo!zoo", "#species"),
            ("#species/s-Pica_pica/p-1.7", "#species/p-1"),
            ("#photos/p-1000", "#photos"),
            ("#series/b-x", "#series"),
        ] {
            let mut nav = Nav::default();
            nav.read(address, &collection);
            assert_eq!(nav.address(), read);
        }
    }

    #[test]
    fn going_closer_and_back() {
        let mut nav = Nav::default();
        nav.enter(kind("Ardea alba"));
        nav.enter(Step::Photo(Item::bird(0, 0)));
        // The neighbor replaces the photo.
        nav.enter(Step::Photo(Item::bird(1, 0)));
        assert_eq!(nav.within(), Within::Kind("Ardea alba".into()));
        assert_eq!(browser_back(&mut nav), "#species/s-Ardea_alba");
        assert_eq!(up(&mut nav), "#species");
        assert!(!nav.up());
    }

    #[test]
    fn sheets_and_filters_close_with_back() {
        let mut nav = Nav::default();
        nav.open(Over::Filter);
        assert_eq!(browser_back(&mut nav), "#species");
        nav.open(Over::Menu);
        // From sheet to sheet.
        nav.open(Over::Settings);
        assert_eq!(nav.address(), "#species!settings");
        assert_eq!(browser_back(&mut nav), "#species");
        // And from a sheet to a species.
        nav.open(Over::Find);
        nav.enter(kind("Ardea alba"));
        assert_eq!(browser_back(&mut nav), "#species");
        // The filters stay behind the page of a species.
        nav.open(Over::Filter);
        nav.enter(kind("Ardea alba"));
        assert_eq!(nav.address(), "#species/s-Ardea_alba");
        assert_eq!(browser_back(&mut nav), "#species!filter");
        nav.close();
        nav.follow(&collection());
        assert_eq!(nav.address(), "#species");
    }

    #[test]
    fn tabs_open_a_place_as_it_was_left() {
        let mut nav = Nav::default();
        nav.enter(kind("Ardea alba"));
        nav.go(Place::Series);
        assert_eq!((nav.within(), nav.photo()), (Within::Everything, None));
        nav.go(Place::Species);
        assert_eq!(nav.address(), "#species/s-Ardea_alba");
        // The button leads up, and the phone's own button to the place before.
        assert_eq!(up(&mut nav), "#species");
        assert_eq!(browser_back(&mut nav), "#series");
        nav.go(Place::Species);
        // The open tab leads to the first level, and there it does nothing.
        nav.enter(kind("Ardea alba"));
        assert!(nav.go(Place::Species));
        assert_eq!(nav.address(), "#species");
        assert!(!nav.go(Place::Species));
        assert_eq!(browser_back(&mut nav), "#species/s-Ardea_alba");
    }

    #[test]
    fn a_species_without_birds_does_not_stay_in_the_history() {
        let mut nav = Nav::default();
        nav.enter(kind("Pica pica"));
        nav.enter(Step::Photo(Item::bird(0, 0)));
        assert_eq!(browser_back(&mut nav), "#species");
        // Otherwise, the next "Back" would do nothing.
        assert_eq!(nav.history.here().0, "#species");
    }

    #[test]
    fn a_link_leads_up_and_not_out() {
        let mut nav = Nav {
            history: History(vec![("#species/s-Ardea_alba/p-0.0".into(), Via::Tab)]),
            ..Nav::default()
        };
        assert!(nav.follow(&collection()));
        assert_eq!(nav.photo(), Some(Item::bird(0, 0)));
        assert_eq!(up(&mut nav), "#species/s-Ardea_alba");
        assert_eq!(up(&mut nav), "#species");
    }
}
