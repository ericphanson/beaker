//! The size of each species, how it lives and how it moves, so that a swan can be drawn larger than a wren, and a
//! sandpiper runs while a sparrow hops. `traits.txt` is written by `models/species/training/traits.py`, and the README beside
//! it describes the sources and how accurate they are.

use std::sync::OnceLock;

pub use beaker_collage::traits::{Flight, Gait, Life, Traits};

use crate::families;

/// The lines of the table: mass, wing, company, life, gait, flight, and whether it is nocturnal. Each has a character
/// for every entry of `families.txt`, in the same order.
static TABLE: OnceLock<Vec<&[u8]>> = OnceLock::new();

/// `None` in a program without the feature `tables`, until it calls `set`.
fn table() -> Option<&'static [&'static [u8]]> {
    #[cfg(feature = "tables")]
    set(include_str!("traits.txt"));
    TABLE.get().map(Vec::as_slice)
}

pub(crate) fn set(text: &'static str) {
    TABLE.get_or_init(|| Vec::from_iter(text.lines().map(str::as_bytes)));
}

/// The traits of a species, genus or family by its scientific name. A species that isn't in the table gets those of its
/// genus.
pub fn of(scientific: &str) -> Option<Traits> {
    let (_, position) = families::find(scientific)?;
    let table = table()?;
    let letter = |line: usize| table[line][position];
    let level = |line| f32::from(letter(line) - b'!');
    Some(Traits {
        mass: libm::powf(1.2, level(0)),
        wing: 20.0 * libm::powf(1.07, level(1)),
        company: (level(2) / 10.0) * (level(2) / 10.0),
        life: match letter(3) {
            b's' => Life::Swimmer,
            b'd' => Life::Diver,
            b'w' => Life::Wader,
            b'g' => Life::Ground,
            b'p' => Life::Percher,
            b'f' => Life::Flyer,
            _ => Life::Mixed,
        },
        gait: match letter(4) {
            b'w' => Gait::Walks,
            b'r' => Gait::Runs,
            b'h' => Gait::Hops,
            b'c' => Gait::Climbs,
            _ => Gait::Barely,
        },
        flight: match letter(5) {
            b'f' => Flight::Flaps,
            b'b' => Flight::Bounds,
            b'g' => Flight::Glides,
            b's' => Flight::Soars,
            b'h' => Flight::Hovers,
            _ => Flight::Never,
        },
        is_nocturnal: letter(6) == b'n',
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn the_table_has_the_same_names_as_that_of_the_families() {
        let mut names = HashSet::new();
        for line in include_str!("families.txt").lines() {
            if let Some((family, _)) = line.split_once('\t') {
                names.insert((family, ""));
            } else if let Some((genus, species)) = line.split_once(' ') {
                names.insert((genus, ""));
                names.extend(species.split(' ').map(|species| (genus, species)));
            }
        }
        let table = table().unwrap();
        assert_eq!(table.len(), 7);
        for line in table.iter() {
            assert_eq!(
                line.len(),
                names.len(),
                "run models/species/training/traits.py make"
            );
        }
        let letters = ["sdwgpfm", "wrhcb", "fbgshn", "nd"];
        for (line, letters) in table[3..].iter().zip(letters) {
            assert!(line
                .iter()
                .all(|letter| letters.as_bytes().contains(letter)));
        }
    }

    #[test]
    fn well_known_birds_have_the_right_traits() {
        use Flight::*;
        use Gait::*;
        use Life::*;
        // With the mass in grams and the wingspan in centimeters from field guides
        let birds = [
            ("Struthio camelus", 110_000.0, None, Ground, Runs, Never),
            ("Aptenodytes forsteri", 30_000.0, None, Diver, Walks, Never),
            ("Cygnus olor", 10_500.0, Some(223.0), Swimmer, Walks, Flaps),
            (
                "Anas platyrhynchos",
                1_000.0,
                Some(90.0),
                Swimmer,
                Walks,
                Flaps,
            ),
            ("Gavia immer", 4_500.0, Some(137.0), Diver, Barely, Flaps),
            (
                "Phalacrocorax carbo",
                2_500.0,
                Some(140.0),
                Diver,
                Walks,
                Flaps,
            ),
            ("Ardea cinerea", 1_500.0, Some(170.0), Wader, Walks, Flaps),
            (
                "Phoenicopterus roseus",
                3_000.0,
                Some(155.0),
                Wader,
                Walks,
                Flaps,
            ),
            (
                "Larus argentatus",
                1_100.0,
                Some(140.0),
                Mixed,
                Walks,
                Glides,
            ),
            ("Sterna paradisaea", 105.0, Some(76.0), Flyer, Walks, Flaps),
            ("Calidris alba", 57.0, Some(38.0), Ground, Runs, Flaps),
            (
                "Haliaeetus leucocephalus",
                4_700.0,
                Some(204.0),
                Mixed,
                Walks,
                Soars,
            ),
            ("Falco peregrinus", 800.0, Some(103.0), Flyer, Hops, Flaps),
            ("Columba livia", 320.0, Some(67.0), Ground, Walks, Flaps),
            ("Bubo bubo", 2_700.0, Some(170.0), Percher, Hops, Flaps),
            ("Apus apus", 40.0, Some(44.0), Flyer, Barely, Glides),
            ("Alcedo atthis", 33.0, Some(25.0), Percher, Barely, Flaps),
            (
                "Dendrocopos major",
                82.0,
                Some(41.0),
                Percher,
                Climbs,
                Bounds,
            ),
            ("Corvus corax", 1_100.0, Some(130.0), Ground, Walks, Flaps),
            ("Hirundo rustica", 19.0, Some(33.0), Flyer, Barely, Glides),
            ("Passer domesticus", 28.0, Some(24.0), Ground, Hops, Bounds),
            ("Alauda arvensis", 38.0, Some(33.0), Ground, Walks, Bounds),
            ("Nannus troglodytes", 9.5, Some(15.0), Percher, Hops, Bounds),
        ];
        for (name, mass, wingspan, life, gait, flight) in birds {
            let bird = of(name).unwrap();
            let is_near = |ours: f32, theirs: f32| (ours / theirs - 1.0).abs() < 0.3;
            assert!(is_near(bird.mass, mass), "{name}: {bird:?}");
            assert!(
                wingspan.is_none_or(|span| is_near(bird.wingspan(), span)),
                "{name}: {}",
                bird.wingspan()
            );
            assert_eq!(
                (bird.life, bird.gait, bird.flight),
                (life, gait, flight),
                "{name}"
            );
        }
        assert!(of("Tyto alba").unwrap().is_nocturnal && !of("Apus apus").unwrap().is_nocturnal);
        assert!(["Anser anser", "Sturnus vulgaris", "Grus grus"]
            .iter()
            .all(|name| of(name).unwrap().is_social()));
        assert!(!["Erithacus rubecula", "Buteo buteo", "Cuculus canorus"]
            .iter()
            .any(|name| of(name).unwrap().is_social()));
    }

    #[test]
    fn a_name_that_is_not_in_the_table_is_treated_like_its_genus() {
        assert_eq!(of("Cygnus imaginarius"), of("Cygnus"));
        assert_eq!(of("Anatidae").unwrap().life, Life::Swimmer);
        assert_eq!(of("Avis rubra"), None);
    }

    #[test]
    fn flying_birds_are_larger_than_standing_ones() {
        let (swan, wren) = (
            of("Cygnus olor").unwrap(),
            of("Nannus troglodytes").unwrap(),
        );
        assert!((9.0..12.0).contains(&(swan.size(false) / wren.size(false))));
        assert!(swan.size(true) > swan.size(false) && swan.length() > 100.0);
    }

    #[test]
    fn json_has_plain_words() {
        let swift = serde_json::to_value(of("Apus apus").unwrap()).unwrap();
        assert_eq!(swift["life"], "flyer");
        assert_eq!(swift["gait"], "barely");
    }
}
