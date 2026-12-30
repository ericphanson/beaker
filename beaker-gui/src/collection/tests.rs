use std::time::{Duration, Instant};

use beaker::detector::{Class, Found, Judged};
use beaker::geometry::BBox;
use beaker::sharpness::Sharpness;
use beaker::species::Answer;
use chrono::NaiveDate;

use super::filter::Clause;
use super::*;

pub const EGRET: (&str, &str) = ("Ardea alba", "Great Egret");
pub const MAGPIE: (&str, &str) = ("Pica pica", "Eurasian Magpie");
pub const HERON: (&str, &str) = ("Ardea cinerea", "Gray Heron");

fn found(x: f32, y: f32, side: f32) -> Found {
    Found {
        bbox: BBox::new(x, y, x + side, y + side),
        confidence: 0.9,
        angle_degrees: None,
        pose: None,
    }
}

pub fn name((scientific, english): (&str, &str), probability: f32) -> Name {
    Name {
        scientific: scientific.into(),
        english: Some(english.into()),
        probability,
    }
}

/// A bird of 100 pixels whose head has this blur and looks in this direction. It is sharp up to a blur of 20, and
/// blurred from 88 on.
pub fn bird(species: Option<(&str, &str)>, blur: f32, looks: f32) -> Bird {
    let sharpness = Sharpness {
        blur,
        resolved: 200.0 - blur,
        pixels: 200,
        detail: Some((100.0 - blur) / 4.0),
    };
    Bird {
        body: found(280.0, 180.0, 100.0),
        head: Some(Found {
            angle_degrees: Some(looks),
            ..found(300.0, 200.0, 40.0)
        }),
        eyes: vec![found(318.0, 215.0, 4.0)],
        sharpness: Some(Judged::new(Class::Head, sharpness)),
        species: Some(match species {
            Some(species) => Answer {
                rank: Rank::Species,
                name: Some(name(species, 0.95)),
                guesses: vec![name(species, 0.95), name(HERON, 0.03)],
            },
            None => Answer {
                rank: Rank::Bird,
                name: None,
                guesses: vec![name(HERON, 0.3)],
            },
        }),
        ..Bird::default()
    }
}

/// What beaker knows after the analysis of a photo of 600 x 400 pixels.
pub fn record(source: &Source, day: (i32, u32, u32), second: u32, birds: Vec<Bird>) -> Record {
    let date = NaiveDate::from_ymd_opt(day.0, day.1, day.2).unwrap();
    Record {
        width: Some(600),
        height: Some(400),
        taken: date.and_hms_opt(6, second / 60, second % 60),
        birds: Some(birds),
        ..Record::new(source)
    }
}

pub fn sources() -> Vec<Source> {
    let source = |i| Source {
        path: format!("/birds/marsh/{i}.jpg").into(),
        relative: format!("{i}.jpg").into(),
    };
    (0..7).map(source).collect()
}

/// Two series of a day in 2023, the first with two birds in a photo, a photo from 2026, one without a bird, and one that
/// cannot be read.
pub fn day() -> Collection {
    let mut collection = Collection::new(sources());
    let day = (2023, 5, 1);
    let mut other = bird(None, 90.0, 90.0);
    other.body = found(20.0, 180.0, 100.0);
    let photos = [
        (day, 0, vec![bird(Some(EGRET), 40.0, 0.0)]),
        (day, 1, vec![bird(Some(EGRET), 60.0, 180.0)]),
        (day, 2, vec![bird(Some(EGRET), 5.0, 180.0), other]),
        (day, 60, vec![bird(Some(MAGPIE), 50.0, 10.0)]),
        ((2026, 7, 9), 0, vec![bird(Some(MAGPIE), 30.0, 350.0)]),
        ((2026, 7, 9), 90, vec![]),
    ];
    for (i, (day, second, birds)) in photos.into_iter().enumerate() {
        let record = record(&collection.photos[i].source, day, second, birds);
        collection.note(i, record);
    }
    collection.note_problem(6, "it is cut short".into());
    collection.refresh();
    collection
}

fn kinds(shown: &Shown) -> Vec<(&str, usize)> {
    shown
        .kinds
        .iter()
        .map(|kind| (kind.title(), kind.photos))
        .collect()
}

fn with(filter: Filter) -> Query {
    Query {
        filter,
        ..Query::default()
    }
}

#[test]
fn species_are_in_taxonomic_order_and_birds_without_a_name_come_last() {
    let shown = day().shown(&Query::default());
    assert_eq!(
        kinds(&shown),
        [
            ("Great Egret", 3),
            ("Eurasian Magpie", 2),
            ("Unknown bird", 1)
        ]
    );
    assert_eq!((shown.species, shown.birds, shown.photos.len()), (2, 6, 7));
    let groups = shown.kind_groups.iter().map(|group| group.short.as_str());
    assert_eq!(Vec::from_iter(groups), ["Herons", "Crows", "Not sure"]);
    let years = shown
        .photo_groups
        .iter()
        .map(|group| (group.title.as_str(), group.start, group.len));
    assert_eq!(
        Vec::from_iter(years),
        [("July 9, 2026", 0, 3), ("May 1, 2023", 3, 4)]
    );
    let egret = &shown.kinds[0];
    assert_eq!(egret.best, Item::bird(2, 0));
}

#[test]
fn the_owners_stars_decide_which_photo_is_the_best() {
    let mut collection = day();
    let rate = |collection: &mut Collection, photo, stars| {
        collection.edit(Edit {
            stars: vec![(photo, Some(stars))],
            ..Edit::default()
        });
        collection.shown(&Query::default()).kinds[0].best.photo
    };
    assert_eq!(rate(&mut collection, 1, 4), 1);
    assert_eq!(rate(&mut collection, 1, 2), 2);
    assert_eq!(rate(&mut collection, 2, 1), 0);
}

#[test]
fn filters_are_combined_and_each_can_be_removed() {
    let collection = day();
    let filter = Filter {
        text: "heron eg".into(),
        detail: Some(12.0),
        looks: Some([150.0, 210.0]),
        ..Filter::default()
    };
    // `heron` is in the name of the family.
    let shown = collection.shown(&with(filter.clone()));
    assert_eq!(shown.photos, [2]);
    let texts = filter.clauses().into_iter().map(|(_, text)| text);
    assert_eq!(
        Vec::from_iter(texts),
        [
            "“heron eg”",
            "heads with a detail of 12 or more",
            "looking left"
        ]
    );
    let shown = collection.shown(&with(filter.without(Clause::Looks)));
    assert_eq!(shown.photos.len(), 2);
    let all = filter
        .without(Clause::Looks)
        .without(Clause::Detail)
        .without(Clause::Text);
    assert!(all.is_empty());
}

#[test]
fn the_filter_and_the_groups_say_the_same_as_beaker_about_sharpness() {
    let mut collection = day();
    let mut small = bird(Some(MAGPIE), 50.0, 0.0);
    let sharpness = small.sharpness.unwrap().sharpness;
    let sharpness = Sharpness {
        pixels: 20,
        ..sharpness
    };
    small.sharpness = Some(Judged::new(Class::Head, sharpness));
    for (photo, bird) in [(1, bird(Some(EGRET), 90.0, 0.0)), (3, small)] {
        let mut record = collection.photos[photo].record.clone();
        record.birds = Some(vec![bird]);
        collection.note(photo, record);
    }
    collection.refresh();
    let shown = collection.shown(&Query {
        photos: PhotoOrder::Sharpness,
        ..Query::default()
    });
    let groups = shown.photo_groups.iter();
    let groups = groups.map(|group| {
        (
            group.title.as_str(),
            &shown.photos[group.start..][..group.len],
        )
    });
    let expected: [(&str, &[usize]); 6] = [
        ("Sharp", &[2]),
        ("Uncertain", &[4, 0]),
        ("Blurred", &[1]),
        ("Too small to judge", &[3]),
        ("No bird", &[5]),
        ("", &[6]),
    ];
    assert_eq!(Vec::from_iter(groups), expected);

    let photos = |detail| {
        let filter = Filter {
            detail: Some(detail),
            ..Filter::default()
        };
        let text = filter.clauses()[0].1.clone();
        let mut photos = collection.shown(&with(filter)).photos;
        photos.sort_unstable();
        (text, photos)
    };
    let [sharp, blurred] = beaker::sharpness::LIMITS;
    assert_eq!(photos(sharp), ("only sharp heads".into(), vec![2]));
    let rest = vec![0, 2, 3, 4];
    assert_eq!(photos(blurred), ("no blurred heads".into(), rest));
}

#[test]
fn the_search_also_finds_folders_and_files() {
    let collection = day();
    let photos = |text: &str| {
        let text = text.into();
        collection
            .shown(&with(Filter {
                text,
                ..Filter::default()
            }))
            .photos
    };
    assert_eq!(photos("MARSH 5"), [5]);
    assert_eq!(photos("passeri"), [4, 3]);
    assert!(photos("arsh").is_empty());
}

#[test]
fn what_is_neither_sharp_nor_blurred_is_in_the_middle_of_the_line() {
    let [sharp, blurred] = beaker::sharpness::LIMITS.map(along);
    assert!((sharp + blurred - 100.0).abs() < 0.1, "{sharp} {blurred}");
    assert!((10.0..20.0).contains(&sharp), "{sharp}");
    assert_eq!([0.0, 2.0, 30.0, 99.0].map(along), [100.0, 100.0, 0.0, 0.0]);
    for detail in [2.5, 9.0, 29.0] {
        assert!((detail_at(along(detail)) - detail).abs() < 0.01);
    }
}

#[test]
fn counts_ignore_their_own_part_of_the_filter() {
    let collection = day();
    let facets = collection.shown(&Query::default()).facets;
    let filter = Filter {
        without: vec![NameClass::Species],
        ..Filter::default()
    };
    let filtered = collection.shown(&with(filter)).facets;
    assert_eq!(facets.names, [5, 0, 1, 0]);
    assert_eq!(filtered.names, facets.names);
    assert_eq!(facets.detail.iter().sum::<usize>(), 6);
    assert_eq!(filtered.detail.iter().sum::<usize>(), 1);
    // 350, 0 and 10 degrees are all about right.
    assert_eq!((facets.looks[0], facets.looks[1]), (1, 1));
    assert_eq!(facets.when[&2023][4], 5);
}

#[test]
fn a_family_and_a_kind_have_only_their_own_birds() {
    let collection = day();
    let within = |within| {
        collection.shown(&Query {
            within,
            ..Query::default()
        })
    };
    let shown = within(Within::Family("Corvidae".into()));
    assert_eq!(
        (kinds(&shown), shown.photos.len()),
        (vec![("Eurasian Magpie", 2)], 2)
    );
    // The egret, and the bird without a name beside it.
    let same = |photo, bird| Within::Kind(collection.same(Item::bird(photo, bird)));
    assert_eq!(within(same(0, 0)).photos, [2, 1, 0]);
    assert_eq!(within(same(2, 1)).photos, [2]);
}

/// The photos of `day`, with these birds in them.
fn with_birds(birds: [&[Option<(&str, &str)>]; 6]) -> Collection {
    let mut collection = day();
    for (photo, birds) in birds.into_iter().enumerate() {
        let mut record = collection.photos[photo].record.clone();
        let birds = birds.iter().map(|species| bird(*species, 10.0, 0.0));
        record.birds = Some(birds.collect());
        collection.note(photo, record);
    }
    collection.refresh();
    collection
}

#[test]
fn birds_without_a_species_are_the_same_only_in_a_series() {
    // The first three photos are a series.
    let mut collection = with_birds([
        &[Some(EGRET)],
        &[None],
        &[None, None],
        &[None],
        &[Some(EGRET)],
        &[None],
    ]);
    let shown = collection.shown(&Query::default());
    let unknown = ("Unknown bird", 1);
    let expected = [("Great Egret", 2), ("Unknown bird", 2), unknown, unknown];
    assert_eq!((kinds(&shown), shown.species), (expected.to_vec(), 1));
    let items = shown.kinds.iter().map(|kind| kind.items.len());
    assert_eq!(Vec::from_iter(items), [2, 3, 1, 1]);
    // Nor are two birds the same because both are of one genus.
    for photo in [3, 5] {
        let mut record = collection.photos[photo].record.clone();
        record.birds.as_mut().unwrap()[0].species = Some(Answer {
            rank: Rank::Genus,
            name: Some(name(("Larus", "Gulls"), 0.98)),
            guesses: Vec::new(),
        });
        collection.note(photo, record);
    }
    let shown = collection.shown(&Query::default());
    let gull = ("Gull, species unsure", 1);
    let expected = [("Great Egret", 2), gull, gull, ("Unknown bird", 2)];
    assert_eq!((kinds(&shown), shown.species), (expected.to_vec(), 1));
    let groups = shown.kind_groups.iter();
    let groups = Vec::from_iter(groups.map(|group| (group.title.as_str(), group.len)));
    assert_eq!(
        groups,
        [
            ("Herons, egrets, and bitterns", 1),
            ("Not sure of the species", 3)
        ]
    );
}

#[test]
fn a_corrected_name_moves_the_bird_and_can_be_undone() {
    let mut collection = day();
    let edit = Edit {
        names: vec![(Item::bird(2, 1), Some(name(HERON, 1.0)))],
        ..Edit::default()
    };
    assert!(collection.edit(edit.clone()));
    assert!(!collection.edit(edit));
    let shown = collection.shown(&Query::default());
    assert_eq!(
        kinds(&shown),
        [
            ("Great Egret", 3),
            ("Gray Heron", 1),
            ("Eurasian Magpie", 2)
        ]
    );
    assert_eq!(
        (collection.undo(), collection.undo()),
        (Some(vec![2]), None)
    );
    assert_eq!(kinds(&collection.shown(&Query::default())).len(), 3);
    assert_eq!(collection.redo(), Some(vec![2]));
    assert_eq!(collection.shown(&Query::default()).species, 3);
}

#[test]
fn the_owner_decides_before_beaker() {
    let mut collection = day();
    let kept =
        |collection: &Collection| Vec::from_iter((0..7).filter(|&photo| collection.keeps(photo)));
    assert_eq!(collection.series()[..2], [vec![2, 0, 1], vec![3]]);
    assert_eq!(kept(&collection), [2, 3, 4]);
    collection.edit(Edit {
        stars: vec![(1, Some(5)), (2, Some(1))],
        ..Edit::default()
    });
    assert_eq!(kept(&collection), [1, 3, 4]);
    assert_eq!(collection.unsaved_stars(), 2);
    collection.note_saved_stars(&[(1, Some(5)), (2, Some(1))]);
    assert_eq!(collection.unsaved_stars(), 0);
    // Leaving a photo to beaker also counts against the stars in the file.
    collection.edit(Edit {
        stars: vec![(1, None)],
        ..Edit::default()
    });
    assert_eq!(kept(&collection), [3, 4]);
    assert_eq!(collection.unsaved_stars(), 1);
    // Undoing a change that was saved meanwhile is a new change.
    collection.undo();
    collection.undo();
    assert_eq!((collection.stars(1), collection.stars(2)), (None, None));
    assert_eq!(collection.unsaved_stars(), 2);
}

#[test]
fn a_portrait_has_the_eye_on_the_line_and_stays_inside_the_photo() {
    let egret = bird(Some(EGRET), 10.0, 0.0);
    let part = portrait([600, 400], &egret);
    let eye = (217.0 - part.y as f32) / part.height as f32;
    assert!((eye - EYE).abs() < 0.02, "{part:?}");
    assert!(
        (part.width as f32 / part.height as f32 - TILE).abs() < 0.02,
        "{part:?}"
    );
    for size in [[600, 400], [390, 290], [2000, 3000]] {
        let part = portrait(size, &egret);
        assert!(
            part.x + part.width <= size[0] && part.y + part.height <= size[1],
            "{part:?}"
        );
    }
}

#[test]
fn groups_are_merged_until_the_index_has_room() {
    let group = |short: &str, parent: &str, start, len| Group {
        title: short.into(),
        short: short.into(),
        parent: parent.into(),
        start,
        len,
    };
    let groups = [
        group("Ducks", "a", 0, 10),
        group("Herons", "b", 10, 5),
        group("Storks", "b", 15, 2),
        group("Hawks", "c", 17, 1),
    ];
    assert_eq!(merged(&groups, 4), groups);
    let three = merged(&groups, 3);
    // Herons and storks have the same order, so they are merged before the smaller hawks.
    assert_eq!((three[1].short.as_str(), three[1].len), ("Herons", 7));
    assert_eq!(merged(&groups, 1).len(), 1);
    assert_eq!(merged(&[], 5), []);
}

/// Thousands of photos of all species that beaker knows.
pub fn many(photos: usize) -> Collection {
    let source = |i| Source {
        path: format!("/birds/{}/IMG_{i}.jpg", i / 500).into(),
        relative: format!("IMG_{i}.jpg").into(),
    };
    let mut collection = Collection::new((0..photos).map(source).collect());
    let genera = [
        "Ardea", "Pica", "Parus", "Alcedo", "Anas", "Larus", "Falco", "Strix",
    ];
    for i in 0..photos {
        let species = format!("{} no{}", genera[i % 8], i % 300);
        let bird = bird(
            Some((&species, &species)),
            (i * 7 % 100) as f32,
            (i * 37 % 360) as f32,
        );
        let day = (
            2016 + (i / 300) as i32,
            1 + (i % 12) as u32,
            1 + (i % 28) as u32,
        );
        let record = record(
            &collection.photos[i].source,
            day,
            i as u32 % 3600,
            vec![bird],
        );
        collection.note(i, record);
    }
    collection.refresh();
    collection
}

#[test]
fn thousands_of_photos_are_filtered_between_two_frames() {
    let collection = many(3000);
    let filter = Filter {
        text: "ard".into(),
        detail: Some(10.0),
        ..Filter::default()
    };
    for query in [Query::default(), with(filter)] {
        let start = Instant::now();
        let shown = collection.shown(&query);
        let time = start.elapsed();
        println!("{} of 3000 photos in {time:?}", shown.photos.len());
        // Without optimization it takes ten times as long.
        let most = if cfg!(debug_assertions) { 200 } else { 5 };
        assert!(time < Duration::from_millis(most), "{time:?}");
    }
}

#[test]
fn families_have_names_in_sentence_case_and_short_ones_for_the_index() {
    let names = |scientific: &str| {
        let name = Name {
            scientific: scientific.into(),
            english: None,
            probability: 1.0,
        };
        let title = family_title(name.family().unwrap());
        let short = short(&title);
        [title, short]
    };
    assert_eq!(
        names("Aegithalidae"),
        ["Long-tailed tits and bushtits", "Tits"]
    );
    assert_eq!(names("Cathartidae"), ["New World vultures", "Vultures"]);
    let parrots = ["New World and African parrots", "Parrots"];
    assert_eq!(names("Psittacidae"), parrots);
    assert_eq!(names("Tytonidae"), ["Barn owls", "Barn owls"]);
}

#[test]
fn a_bird_of_a_known_genus_has_its_name_in_the_singular() {
    let title = |english: &str| {
        let title = title_of(Rank::Genus, Some(&name(("Genus", english), 0.99)), true);
        title.strip_suffix(", species unsure").unwrap().to_string()
    };
    for (english, one) in [
        ("True Magpies", "True Magpie"),
        ("Dovekies", "Dovekie"),
        ("Capercaillies", "Capercaillie"),
        ("Typical Boobies", "Booby"),
        ("Sacred Ibises and Allies", "Sacred Ibis"),
        ("Grey Geese", "Grey Goose"),
        ("Titmice", "Titmouse"),
        ("Black Grouses", "Black Grouse"),
        ("Turtle-Doves and Collared-Doves", "Turtle-Dove"),
        ("Sooty Albatrosses", "Albatross"),
        ("Asian Thrushes", "Thrush"),
        ("Rosy-Finches and Asian Mountain-Finches", "Rosy-Finch"),
        ("Topazes", "Topaz"),
        ("Squirrel and Black-bellied Cuckoos", "Cuckoo"),
        ("Anna's and Costa's Hummingbirds", "Hummingbird"),
        ("Rufous, Allen's, and Allied Hummingbirds", "Hummingbird"),
        ("Melodious and Scrub Blackbirds", "Blackbird"),
        ("Grey Waxbill and allies", "Grey Waxbill"),
        ("Peafowl", "Peafowl"),
        ("Typical Xenops", "Xenops"),
    ] {
        assert_eq!(title(english), one);
    }
}

#[test]
fn birds_that_nobody_tried_to_identify_are_not_called_uncertain() {
    let title = |answer: Option<Answer>| {
        let mut collection = day();
        for photo in 0..collection.photos.len() {
            let mut record = collection.photos[photo].record.clone();
            for bird in record.birds.iter_mut().flatten() {
                bird.species = answer.clone();
            }
            collection.note(photo, record);
        }
        let shown = collection.shown(&Query::default());
        shown.kind_groups[0].title.clone()
    };
    let unsure = Answer {
        rank: Rank::Bird,
        name: None,
        guesses: Vec::new(),
    };
    assert_eq!(title(None), "Not identified");
    assert_eq!(title(Some(unsure)), "Not sure of the species");
}
