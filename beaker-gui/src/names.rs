//! The names of all species that beaker knows, to correct a name with one of them. `assets/species.txt` has the first two
//! columns of the list in the species model, whose README says where they come from.

use std::sync::OnceLock;

use beaker::sort::Sort;
use beaker::species::{words, Name};

struct Species {
    name: Name,
    /// The English name, then the scientific one, as `words`.
    words: Vec<String>,
    /// The position in the sequence of field guides.
    position: usize,
}

/// Gives the library the families and traits of birds, if the files with them are here. The program of the website's page is
/// smaller without them.
pub fn take_families() -> bool {
    #[cfg(not(feature = "tables"))]
    if !has_families() {
        let [families, traits] = ["families", "traits"].map(list);
        let (Some(families), Some(traits)) = (families, traits) else {
            return false;
        };
        beaker::species::set_tables(families, traits);
        ARE_HERE.get_or_init(|| ());
    }
    true
}

#[cfg(not(feature = "tables"))]
static ARE_HERE: OnceLock<()> = OnceLock::new();

/// Whether the library has the families and traits.
pub fn has_families() -> bool {
    #[cfg(not(feature = "tables"))]
    return ARE_HERE.get().is_some();
    #[cfg(feature = "tables")]
    true
}

/// Whether it takes too long to wait for the families and traits, or they could not be loaded. They can still come.
pub fn are_families_late() -> bool {
    #[cfg(not(feature = "tables"))]
    return ["families", "traits"]
        .into_iter()
        .any(crate::web::is_missing);
    #[cfg(feature = "tables")]
    false
}

#[cfg(target_arch = "wasm32")]
fn list(name: &str) -> Option<String> {
    Some(String::from_utf8(crate::web::list(name)?).expect("the list is text"))
}

/// Nothing if the website has not loaded the list yet.
fn all() -> Option<&'static [Species]> {
    static SPECIES: OnceLock<Vec<Species>> = OnceLock::new();
    if SPECIES.get().is_none() {
        #[cfg(not(target_arch = "wasm32"))]
        let text = include_str!("../assets/species.txt");
        #[cfg(target_arch = "wasm32")]
        let text = &list("species").filter(|_| take_families())?;
        SPECIES.get_or_init(|| read(text));
    }
    SPECIES.get().map(Vec::as_slice)
}

/// Whether `search` and `relatives` can find anything.
pub fn are_here() -> bool {
    all().is_some()
}

fn read(text: &str) -> Vec<Species> {
    let lines = text.lines().filter_map(|line| line.split_once('\t'));
    let mut all = Vec::from_iter(lines.map(|(scientific, english)| {
        let english = Some(english).filter(|english| !english.is_empty());
        let name = Name {
            scientific: scientific.into(),
            english: english.map(String::from),
            probability: 1.0,
        };
        let mut all = words(english.unwrap_or_default());
        all.extend(words(scientific));
        Species {
            position: name.position(),
            words: all,
            name,
        }
    }));
    all.order_by_key(|species| species.position);
    all
}

/// The species whose names have words that begin with those of `text`, best matches first.
pub fn search(text: &str, most: usize) -> Vec<&'static Name> {
    let wanted = words(text);
    if wanted.is_empty() {
        return Vec::new();
    }
    let fits = |species: &&Species| {
        let has = |word: &String| species.words.iter().any(|own| own.starts_with(word));
        wanted.iter().all(has)
    };
    // `robin` finds the American Robin before the Robin Accentor, because a name ends with what the bird is.
    let rank = |species: &&Species| {
        let english = species
            .name
            .english
            .as_deref()
            .map_or(0, |name| words(name).len());
        let own = &species.words[..english];
        let last = wanted.last().zip(own.last());
        let is_whole = own.len() == wanted.len();
        let is_kind = last.is_some_and(|(word, own)| own.starts_with(word));
        let begins = own.first().is_some_and(|own| own.starts_with(&wanted[0]));
        (!(is_whole && is_kind), !begins, !is_kind)
    };
    let mut found = Vec::from_iter(all().unwrap_or_default().iter().filter(fits));
    found.order_by_key(rank);
    found
        .into_iter()
        .take(most)
        .map(|species| &species.name)
        .collect()
}

/// The other species of a genus.
pub fn relatives(scientific: &str) -> Vec<&'static Name> {
    let genus = scientific.split(' ').next().unwrap_or_default();
    let is_near = |species: &&Species| {
        let own = species.name.scientific.split(' ').next();
        own == Some(genus) && species.name.scientific != scientific
    };
    let near = all().unwrap_or_default().iter().filter(is_near);
    near.map(|species| &species.name).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_species_has_a_family() {
        let all = all().unwrap();
        assert_eq!(all.len(), 7306);
        assert!(all.iter().all(|species| species.name.family().is_some()));
    }

    #[test]
    fn names_are_found_by_the_beginnings_of_their_words() {
        let first = |text: &str| search(text, 5)[0].english.clone().unwrap();
        assert_eq!(first("killd"), "Killdeer");
        assert_eq!(first("afr oyst"), "African Oystercatcher");
        assert_eq!(first("haematopus moq"), "African Oystercatcher");
        assert!(search("xyzzy", 5).is_empty() && search(" ", 5).is_empty());
        assert!(relatives("Haematopus moquini").len() > 5);
    }
}
