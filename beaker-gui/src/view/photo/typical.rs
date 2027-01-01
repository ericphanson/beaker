//! What is typical of the species of a bird. It comes from a table, and not from the photo.

use beaker::species::Rank;
use beaker::traits::{self, Flight, Gait, Life, Traits};

use crate::collection::{Collection, Item};

pub fn of(collection: &Collection, item: Item) -> Option<Traits> {
    traits::of(&collection.name(item).1?.scientific)
}

/// Whose habits these are.
pub fn title(collection: &Collection, item: Item) -> &'static str {
    match collection.name(item) {
        (_, None) | (Rank::Bird, _) => "What is typical of it",
        (Rank::Species, _) => "Typical of the species",
        (Rank::Genus, _) => "Typical of the genus",
        (Rank::Family, _) => "Typical of the family",
    }
}

pub fn weight(traits: &Traits) -> String {
    match traits.mass {
        mass @ ..1000.0 => format!("{mass:.0} g"),
        mass => format!("{:.1} kg", mass / 1000.0),
    }
}

/// One fact in each line, the most useful ones first.
pub fn lines(traits: &Traits) -> Vec<&'static str> {
    let life = match traits.life {
        Life::Swimmer => Some("Lives on the water"),
        Life::Diver => Some("Swims and dives"),
        Life::Wader => Some("Wades in shallow water"),
        Life::Ground => Some("Lives on the ground"),
        Life::Percher => Some("Lives on branches and other perches"),
        Life::Flyer => Some("Spends most of its time in the air"),
        Life::Mixed => None,
    };
    let gait = match traits.gait {
        Gait::Walks => "On foot: walks",
        Gait::Runs => "On foot: runs",
        Gait::Hops => "On foot: hops",
        Gait::Climbs => "On foot: climbs",
        Gait::Barely => "On foot: hardly walks",
    };
    let flight = match traits.flight {
        Flight::Flaps => "In flight: beats its wings all the time",
        Flight::Bounds => "In flight: closes its wings between short rows of beats",
        Flight::Glides => "In flight: beats its wings and glides in turns",
        Flight::Soars => "In flight: soars",
        Flight::Hovers => "In flight: can stay in one place",
        Flight::Never => "Can't fly",
    };
    let company = match traits.is_social() {
        true => "Often seen in company",
        false => "Mostly seen alone",
    };
    let night = traits.is_nocturnal.then_some("Active at night");
    let lines = life.into_iter().chain([gait, flight, company]).chain(night);
    lines.collect()
}
