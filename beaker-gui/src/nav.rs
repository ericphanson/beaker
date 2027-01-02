//! Where one is: a place, how far one went into it, and what is open over it. The address in a browser says the same,
//! so that the back button, the back gesture and a reload work. `docs/development/gui.md` has the grammar and the rules
//! for the history.

use crate::collection::{Collection, Item, Query, Within};
use crate::view::collages::library::{Shelf, What};

#[cfg(target_arch = "wasm32")]
use crate::web::History;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Place {
    #[default]
    Species,
    Photos,
    Series,
    Collages,
    Games,
}

impl Place {
    pub const ALL: [Place; 5] = [
        Place::Species,
        Place::Photos,
        Place::Series,
        Place::Collages,
        Place::Games,
    ];

    pub fn title(self) -> &'static str {
        match self {
            Place::Species => "Species",
            Place::Photos => "Photos",
            Place::Series => "Series",
            Place::Collages => "Collages",
            Place::Games => "Games",
        }
    }

    fn word(self) -> &'static str {
        match self {
            Place::Species => "species",
            Place::Photos => "photos",
            Place::Series => "series",
            Place::Collages => "collages",
            Place::Games => "games",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Step {
    /// The species of a family, by the scientific name.
    Family(String),
    /// A photo with one of its birds in the focus, among all photos.
    Photo(Item),
    /// The same among the photos of that species, or of the series if the species is not certain.
    OfKind(Item),
    /// A series, by its first photo, and the shot that is in front.
    Series(usize, usize),
    /// Where the birds of the collage are chosen.
    Birds,
    /// All backgrounds or all decorations of collages, or all backgrounds of scenes.
    Library(Shelf),
    /// Where the photo behind a scene is chosen.
    Background,
    /// Where people say what of that photo has places for birds.
    Places,
    /// The end of all series.
    End,
}

impl Step {
    /// The photo that is open on the page.
    pub fn photo(&self) -> Option<Item> {
        match self {
            Step::Photo(item) | Step::OfKind(item) => Some(*item),
            _ => None,
        }
    }
}

/// The filters, a sheet or a full-screen game.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Over {
    Filter,
    Tree,
    Menu,
    Models,
    Work,
    Find,
    Name,
    View,
    Rules,
    Save,
    /// Saves a collage or scene.
    Collage,
    /// The page with its credits.
    Credits,
    Settings,
    How,
    Licenses,
    /// Where a background or a decoration comes from.
    About(What),
}

impl Over {
    const SHEETS_AND_FILTER: [(Over, &'static str); 14] = [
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
        (Over::Credits, "credits"),
        (Over::Settings, "settings"),
        (Over::How, "how"),
        (Over::Licenses, "licenses"),
    ];
}

/// The game covers the whole screen, but has its own address under Games.
const TREE: &str = "#games/tree";

/// What is before the name of a picture in an address.
const ABOUT: &str = "about-";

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
    steps: [Vec<Step>; Place::ALL.len()],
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
        let is_same = |last: &Step| {
            let is_photo = last.photo().is_some() && step.photo().is_some();
            is_photo || std::mem::discriminant(last) == std::mem::discriminant(&step)
        };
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

    /// Opens the filters, a sheet or a game in place of what is open.
    pub fn open(&mut self, over: Over) {
        if self.over == Some(over) {
            return;
        }
        if over == Over::Tree {
            self.place = Place::Games;
            self.steps_mut().clear();
        }
        if self.over.replace(over).is_some() {
            let (_, via) = self.history.here();
            self.replace(via);
        } else {
            self.push(Via::In);
        }
    }

    /// Closes the filters, the sheet or the game.
    pub fn close(&mut self) {
        if self.over.is_some() {
            self.up();
        }
    }

    /// Goes to another bird on the page of a photo.
    pub fn choose(&mut self, item: Item) {
        self.enter(match self.steps().last() {
            Some(Step::OfKind(_)) => Step::OfKind(item),
            _ => Step::Photo(item),
        });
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
            steps.retain(|step| matches!(step, Step::Family(_)));
        }
        self.known = self.address();
    }

    /// Goes back from the page of a photo, because the photos have other numbers now.
    pub fn leave_photos(&mut self) {
        self.hide_photos();
        let (address, _) = self.history.here();
        // A sheet can have been closed since then.
        self.over
            .take_if(|_| !address.contains('!') && address != TREE);
        if address != self.address() {
            self.replace(Via::Tab);
        }
    }

    /// Whether `follow` finds every step of the address. It does not find species and birds before the photos are known.
    pub fn is_clear(&self, collection: &Collection) -> bool {
        let (address, _) = self.history.here();
        let mut there = Self::default();
        there.read(&address, collection);
        there.over == Some(Over::Tree) || there.address() == address
    }

    /// Goes to where the history is, if the back button was used. Returns whether that is somewhere else.
    pub fn follow(&mut self, collection: &Collection) -> bool {
        let (address, via) = self.history.here();
        if address == self.known {
            self.find_bird(&address, collection);
            return false;
        }
        self.read(&address, collection);
        self.known = address;
        if self.over == Some(Over::Tree) {
            // Update old links in place. The game has no photo or family to look up.
            if self.known != TREE {
                self.replace(via);
            }
            return true;
        }
        // Nobody goes back to a family whose birds have other names by now, but one step further.
        let (path, _) = self.known.split_once('!').unwrap_or((&self.known, ""));
        let last = path
            .rsplit_once('/')
            .map(|(_, last)| step(last, collection));
        if via == Via::In && last == Some(None) {
            self.history.back();
        }
        true
    }

    /// A page can be open before its photo has been analyzed, and another analysis can find other birds. Then this puts the
    /// bird of the address into the focus, or else the best one.
    fn find_bird(&mut self, address: &str, collection: &Collection) {
        let Some(Step::Photo(item) | Step::OfKind(item)) = self.steps_mut().last_mut() else {
            return;
        };
        let Some(photo) = collection.photos.get(item.photo) else {
            return;
        };
        if item.bird.is_some_and(|bird| bird < photo.birds().len()) {
            return;
        }
        let (path, _) = address.split_once('!').unwrap_or((address, ""));
        let last = path
            .rsplit('/')
            .next()
            .and_then(|last| step(last, collection));
        let named = last.and_then(|step| step.photo());
        let named = named.filter(|named| named.photo == item.photo);
        item.bird = named.and_then(|named| named.bird).or(photo.best_bird());
    }

    /// Forgets the pages of families without birds in the places that are not open.
    pub fn forget_empty(&mut self, collection: &Collection) {
        let is_there = |step: &Step| match step {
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
        if self.over == Some(Over::Tree) {
            return TREE.into();
        }
        let bird = |bird: Option<usize>| bird.map_or(String::new(), |bird| format!(".{bird}"));
        let mut address = format!("#{}", self.place.word());
        for step in self.steps() {
            address += &match step {
                Step::Family(family) => format!("/f-{}", family.replace(' ', "_")),
                Step::Photo(item) => format!("/p-{}{}", item.photo, bird(item.bird)),
                Step::OfKind(item) => format!("/s-{}{}", item.photo, bird(item.bird)),
                Step::Series(first, shot) if first == shot => format!("/b-{first}"),
                Step::Series(first, shot) => format!("/b-{first}.{shot}"),
                Step::Birds => "/birds".into(),
                Step::Library(shelf) => format!("/{}", shelf.word()),
                Step::Background => "/background".into(),
                Step::Places => "/places".into(),
                Step::End => "/end".into(),
            };
        }
        let is_open = |(over, _): &&(Over, _)| Some(*over) == self.over;
        if let Some((_, word)) = Over::SHEETS_AND_FILTER.iter().find(is_open) {
            address += &format!("!{word}");
        }
        if let Some(Over::About(what)) = self.over {
            address += &format!("!{ABOUT}{}", what.name());
        }
        address
    }

    /// Goes to an address. Steps that do not exist, or no longer, are left out.
    pub fn read(&mut self, address: &str, collection: &Collection) {
        if matches!(address, TREE | "#collages!tree" | "#games!tree") {
            self.place = Place::Games;
            self.steps_mut().clear();
            self.over = Some(Over::Tree);
            return;
        }
        let address = address.trim_start_matches('#');
        let (path, over) = address.split_once('!').unwrap_or((address, ""));
        let mut parts = path.split('/');
        let first = parts.next().unwrap_or_default();
        self.place = Place::ALL
            .into_iter()
            .find(|place| place.word() == first)
            .unwrap_or_default();
        let mut steps = if self.place == Place::Games {
            Vec::new()
        } else {
            Vec::from_iter(parts.filter_map(|part| step(part, collection)))
        };
        // A species had a page of its own once, and its photos were one step further: `#species/s-Ardea_alba/p-12.0`.
        if let [.., Step::OfKind(best), Step::Photo(item)] = &mut steps[..] {
            *best = *item;
            steps.pop();
        }
        *self.steps_mut() = steps;
        self.over = Over::SHEETS_AND_FILTER
            .iter()
            .find(|(_, word)| *word == over)
            .map(|(over, _)| *over);
        if let Some(name) = over.strip_prefix(ABOUT) {
            self.over = What::of_name(name).map(Over::About);
        }
    }

    pub fn within(&self, collection: &Collection) -> Within {
        let within = |step: &Step| match step {
            Step::Family(family) => Some(Within::Family(family.clone())),
            Step::OfKind(item) => Some(Within::Kind(collection.same(*item))),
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
        self.steps().last()?.photo()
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
    let item = |text: &str| {
        let (photo, bird) = numbers(text)?;
        let birds = photos.get(photo)?.birds().len();
        let bird = bird.filter(|&bird| bird < birds);
        Some(Item { photo, bird })
    };
    let (kind, rest) = part.split_once('-').unwrap_or((part, ""));
    let name = rest.replace('_', " ");
    match kind {
        "f" => collection.has_family(&name).then_some(Step::Family(name)),
        "p" => item(rest).map(Step::Photo),
        "s" => match item(rest) {
            Some(item) => Some(Step::OfKind(item)),
            // An address from when a species had a page of its own.
            None => {
                let mut kinds = collection.shown(&Query::default()).kinds.into_iter();
                let kind = kinds.find(|kind| kind.key() == name)?;
                Some(Step::OfKind(kind.best))
            }
        },
        "b" => {
            let (first, shot) = numbers(rest)?;
            let shot = shot.unwrap_or(first);
            (first.max(shot) < photos.len()).then_some(Step::Series(first, shot))
        }
        "birds" => Some(Step::Birds),
        "backgrounds" => Some(Step::Library(Shelf::Backgrounds)),
        "decorations" => Some(Step::Library(Shelf::Decorations)),
        "scenes" => Some(Step::Library(Shelf::Scenes)),
        "background" => Some(Step::Background),
        "places" => Some(Step::Places),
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

    fn family() -> Step {
        Step::Family("Ardeidae".into())
    }

    fn egret() -> Step {
        Step::OfKind(Item::bird(0, 0))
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
            "#species/f-Ardeidae/s-1.1!name",
            "#photos/p-3",
            "#photos!filter",
            "#series/b-1.2",
            "#series/end!save",
            "#games",
            "#games/tree",
            "#games!settings",
            "#collages/birds",
            "#collages/backgrounds",
            "#collages/decorations!about-sea",
            "#collages/scenes",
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
            ("#species/s-1000.0", "#species"),
            // These are from when a species had a page of its own.
            ("#species/s-Ardea_alba", "#species/s-0.0"),
            (
                "#species/f-Ardeidae/s-Ardea_alba/p-1.1",
                "#species/f-Ardeidae/s-1.1",
            ),
            ("#photos/p-1000", "#photos"),
            ("#series/b-x", "#series"),
            ("#games/p-0", "#games"),
        ] {
            let mut nav = Nav::default();
            nav.read(address, &collection);
            assert_eq!(nav.address(), read);
        }
    }

    #[test]
    fn game_links_work_without_photos_and_close_to_games() {
        let empty = Collection::new(Vec::new());
        for address in ["#games/tree", "#games!tree", "#collages!tree"] {
            let mut nav = Nav {
                history: History(vec![(address.into(), Via::Tab)]),
                ..Nav::default()
            };
            assert!(nav.is_clear(&empty));
            assert!(nav.follow(&empty));
            assert_eq!(nav.place, Place::Games);
            assert_eq!(nav.over, Some(Over::Tree));
            assert_eq!(nav.history.here(), ("#games/tree".into(), Via::Tab));
            nav.leave_photos();
            assert!(nav.up());
            assert_eq!(nav.address(), "#games");
            assert!(!nav.up());
        }
    }

    #[test]
    fn the_game_returns_to_the_page_that_opened_it() {
        let mut nav = Nav::default();
        nav.open(Over::Tree);
        assert_eq!(nav.place, Place::Games);
        assert_eq!(up(&mut nav), "#species");

        nav.go(Place::Collages);
        nav.enter(Step::Birds);
        nav.go(Place::Games);
        nav.open(Over::Tree);
        assert_eq!(nav.address(), "#games/tree");
        assert_eq!(up(&mut nav), "#games");
        assert_eq!(browser_back(&mut nav), "#collages/birds");
    }

    #[test]
    fn reloading_a_game_keeps_the_way_back_to_the_start_page() {
        let empty = Collection::new(Vec::new());
        let mut nav = Nav::default();
        nav.open(Over::Tree);
        let mut reloaded = Nav {
            history: nav.history,
            ..Nav::default()
        };
        assert!(reloaded.follow(&empty));
        assert_eq!(reloaded.history.here().0, "#games/tree");
        reloaded.close();
        assert!(reloaded.follow(&empty));
        assert_eq!(reloaded.address(), "#species");
    }

    #[test]
    fn going_closer_and_back() {
        let mut nav = Nav::default();
        nav.enter(family());
        nav.enter(egret());
        let egrets = Within::Kind(collection().same(Item::bird(0, 0)));
        assert_eq!(nav.within(&collection()), egrets);
        // The neighbor replaces the photo.
        nav.choose(Item::bird(1, 0));
        assert_eq!(nav.address(), "#species/f-Ardeidae/s-1.0");
        assert_eq!(browser_back(&mut nav), "#species/f-Ardeidae");
        let herons = Within::Family("Ardeidae".into());
        assert_eq!(nav.within(&collection()), herons);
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
        nav.enter(egret());
        assert_eq!(browser_back(&mut nav), "#species");
        // The filters stay behind a photo.
        nav.open(Over::Filter);
        nav.enter(egret());
        assert_eq!(nav.address(), "#species/s-0.0");
        assert_eq!(browser_back(&mut nav), "#species!filter");
        nav.close();
        nav.follow(&collection());
        assert_eq!(nav.address(), "#species");
    }

    #[test]
    fn tabs_open_a_place_as_it_was_left() {
        let mut nav = Nav::default();
        nav.enter(egret());
        nav.go(Place::Series);
        assert_eq!(nav.within(&collection()), Within::Everything);
        assert_eq!(nav.photo(), None);
        nav.go(Place::Species);
        assert_eq!(nav.address(), "#species/s-0.0");
        // The button leads up, and the phone's own button to the place before.
        assert_eq!(up(&mut nav), "#species");
        assert_eq!(browser_back(&mut nav), "#series");
        nav.go(Place::Species);
        // The open tab leads to the first level, and there it does nothing.
        nav.enter(egret());
        assert!(nav.go(Place::Species));
        assert_eq!(nav.address(), "#species");
        assert!(!nav.go(Place::Species));
        assert_eq!(browser_back(&mut nav), "#species/s-0.0");
    }

    #[test]
    fn sheets_and_photos_close_before_the_birds_are_known() {
        let unknown = Collection::new(sources());
        let at = |address: &str| Nav {
            history: History(vec![(address.into(), Via::Tab)]),
            ..Nav::default()
        };
        for address in ["#photos!work", "#photos/p-0", "#collages", "#series/b-0.1"] {
            assert!(at(address).is_clear(&unknown), "{address}");
        }
        for address in ["#species/s-0.0", "#photos/p-0.1"] {
            assert!(!at(address).is_clear(&unknown), "{address}");
            assert!(at(address).is_clear(&collection()), "{address}");
        }
    }

    #[test]
    fn a_family_without_birds_does_not_stay_in_the_history() {
        let mut nav = Nav::default();
        nav.enter(Step::Family("Corvidae".into()));
        nav.enter(egret());
        assert_eq!(browser_back(&mut nav), "#species");
        // Otherwise, the next "Back" would do nothing.
        assert_eq!(nav.history.here().0, "#species");
    }

    #[test]
    fn a_link_leads_up_and_not_out() {
        let mut nav = Nav {
            history: History(vec![("#species/f-Ardeidae/s-0.0".into(), Via::Tab)]),
            ..Nav::default()
        };
        assert!(nav.follow(&collection()));
        assert_eq!(nav.photo(), Some(Item::bird(0, 0)));
        assert_eq!(up(&mut nav), "#species/f-Ardeidae");
        assert_eq!(up(&mut nav), "#species");
    }
}
