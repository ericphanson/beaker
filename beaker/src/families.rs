//! The families of birds, and the taxonomic sequence, in which field guides list them. `families.txt` follows
//! AviList v2025 and is written by `tools/families.py`; `models/species/training/README.md` describes it.

use std::collections::HashMap;
use std::sync::OnceLock;

use serde::Serialize;

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize)]
pub struct Family {
    /// `Paridae`
    pub scientific: &'static str,
    /// `Tits, Chickadees, and Titmice`
    pub english: &'static str,
    /// `Passeriformes`
    pub order: &'static str,
}

struct Table {
    families: Vec<Family>,
    /// For the two words of a species, and for a family or genus and "": the index of the family, and the
    /// position in the sequence.
    entries: HashMap<(&'static str, &'static str), (usize, usize)>,
}

static TABLE: OnceLock<Table> = OnceLock::new();

/// `None` in a program without the feature `tables`, until it calls `set`.
fn table() -> Option<&'static Table> {
    #[cfg(feature = "tables")]
    set(include_str!("families.txt"));
    TABLE.get()
}

pub(crate) fn set(text: &'static str) {
    TABLE.get_or_init(|| Table::new(text));
}

impl Table {
    /// An order has a line of its own, followed by its families, each with a tab before the English name. A
    /// family is followed by its genera, each with its species on the same line.
    fn new(text: &'static str) -> Self {
        let (mut families, mut entries) = (Vec::new(), HashMap::new());
        let mut order = "";
        for line in text.lines() {
            let mut add = |name, families: &[Family]| {
                let position = entries.len();
                // The species of a few genera are not all in one place. The genus is where the first ones are.
                let entry = (families.len() - 1, position);
                entries.entry(name).or_insert(entry);
            };
            if let Some((scientific, english)) = line.split_once('\t') {
                families.push(Family {
                    scientific,
                    english,
                    order,
                });
                add((scientific, ""), &families);
            } else if let Some((genus, species)) = line.split_once(' ') {
                add((genus, ""), &families);
                for species in species.split(' ') {
                    add((genus, species), &families);
                }
            } else {
                order = line;
            }
        }
        Self { families, entries }
    }
}

/// The family of a species, genus or family, and the position in the sequence. A species that is not in the table
/// is treated like its genus.
pub(crate) fn find(scientific: &str) -> Option<(&'static Family, usize)> {
    let mut words = scientific.split(' ');
    let first = words.next()?;
    let table = table()?;
    let entry = |second| table.entries.get(&(first, second));
    let entry = words.next().and_then(entry).or_else(|| entry(""));
    entry.map(|&(family, position)| (&table.families[family], position))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn the_table_has_every_species_in_a_family_and_an_order() {
        let table = table().unwrap();
        let is_species = |(name, _): &&((&str, &str), _)| !name.1.is_empty();
        let entries = Vec::from_iter(table.entries.iter().map(|(name, entry)| (*name, *entry)));
        assert_eq!(entries.iter().filter(is_species).count(), 7306);
        assert_eq!(table.families.len(), 237);
        let positions = HashSet::<usize>::from_iter(entries.iter().map(|(_, entry)| entry.1));
        assert_eq!(positions.len(), entries.len());

        let mut orders = Vec::from_iter(table.families.iter().map(|family| family.order));
        orders.dedup();
        let different = HashSet::<&str>::from_iter(orders.iter().copied());
        assert_eq!(different.len(), orders.len(), "an order is in two places");
        for family in &table.families {
            assert!(family.scientific.ends_with("idae"), "{family:?}");
            assert!(family.order.ends_with("iformes"), "{family:?}");
            assert!(!family.english.is_empty(), "{family:?}");
        }
    }

    #[test]
    fn a_name_that_is_not_in_the_table_is_treated_like_its_genus() {
        let magpies = find("Pica").unwrap();
        assert_eq!(magpies.0.english, "Crows, Jays, and Magpies");
        assert_eq!(find("Pica imaginaria"), Some(magpies));
        assert_eq!(find("Pica pica melanotos"), find("Pica pica"));
        assert_ne!(find("Pica pica"), Some(magpies));
        for unknown in ["", " ", "pica", "Magpie", "Passeriformes", "Avis ruber"] {
            assert_eq!(find(unknown), None, "{unknown}");
        }
    }
}
