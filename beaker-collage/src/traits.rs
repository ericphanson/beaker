//! The size of a species, how it lives, moves and feeds, so that a swan can be drawn larger than a wren, and a sandpiper
//! runs while a sparrow hops. `beaker::traits::of` has the table with all species.

use serde::{Deserialize, Serialize};

use crate::bird::Bird;
use crate::dial::Sizes;
use crate::geometry::median;
use crate::pose::Pose;

/// What is typical of a species, or of the species in a genus or family.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Traits {
    /// The mass in grams, as the mean of both sexes.
    pub mass: f32,
    /// The length of the folded wing in millimeters, from the bend to the tip.
    pub wing: f32,
    /// The fraction of the photos of this species with more than one bird, from 0 to 1.
    pub company: f32,
    pub life: Life,
    pub gait: Gait,
    pub flight: Flight,
    pub is_nocturnal: bool,
    /// `None` if the source doesn't have the species, which also applies to the following fields.
    pub diet: Option<Diet>,
    pub foraging: Option<Foraging>,
    pub habitat: Option<Habitat>,
    pub migration: Option<Migration>,
}

/// What a species eats, as percentages of its food. They add up to 100, apart from rounding, but they are only estimates
/// that were made from the descriptions in handbooks, mostly in steps of 10.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Diet {
    /// Insects, worms, snails, crabs, squid and others, on land and in water.
    pub invertebrates: u8,
    pub fish: u8,
    /// Mammals, birds, reptiles and amphibians.
    pub meat: u8,
    /// Dead animals, and also garbage and what is thrown overboard from fishing boats.
    pub carrion: u8,
    /// Also grain and nuts.
    pub seeds: u8,
    pub fruit: u8,
    /// Also pollen and the sap of trees.
    pub nectar: u8,
    /// Leaves, grass, buds, roots, water plants and others.
    pub plants: u8,
}

/// What birds can find to eat in a place.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Offer {
    Seeds,
    Fruit,
    Nectar,
    Insects,
    Suet,
}

impl Offer {
    pub const ALL: [Self; 5] = [
        Self::Seeds,
        Self::Fruit,
        Self::Nectar,
        Self::Insects,
        Self::Suet,
    ];

    /// Its name in a sentence.
    pub fn name(self) -> &'static str {
        match self {
            Self::Seeds => "seeds",
            Self::Fruit => "fruit",
            Self::Nectar => "nectar",
            Self::Insects => "insects",
            Self::Suet => "suet",
        }
    }
}

impl Diet {
    /// How much of the food is of this kind, from 0 to 1. Nobody finds suet outside of a feeder, where it attracts birds that eat
    /// insects or dead animals otherwise.
    pub fn part(&self, offer: Offer) -> f32 {
        let part = match offer {
            Offer::Seeds => self.seeds,
            Offer::Fruit => self.fruit,
            Offer::Nectar => self.nectar,
            Offer::Insects => self.invertebrates,
            Offer::Suet => self.invertebrates + self.carrion,
        };
        f32::from(part) / 100.0
    }
}

/// Where a species looks for food, as percentages like those of [`Diet`]. Birds that catch insects in flight are counted
/// at the height where they do that, and only as `air` if they are higher than all plants and buildings: this is how swifts
/// hunt, but swallows hunt closer to the ground.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Foraging {
    /// At the surface of water or below it.
    pub water: u8,
    pub ground: u8,
    /// In bushes and trees, up to a height of 2 m.
    pub understory: u8,
    /// In trees and high bushes, from a height of 2 m to the canopy.
    pub midstory: u8,
    /// In the tops of the trees or just above them.
    pub canopy: u8,
    pub air: u8,
}

/// The habitat where a species mainly lives. Many also live in others: a Eurasian Blackbird comes to gardens, but its
/// habitat is the forest. [`pose::Habitat`](crate::pose::Habitat) is what the surroundings in a photo look like.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Habitat {
    Desert,
    /// Cliffs, mountaintops and other places with hardly any plants.
    Rock,
    Grassland,
    /// Low bushes, also in savannas and along coasts.
    Shrubland,
    /// Lower or more open than a forest, also the edges of forests, mangroves, and parks with tall trees.
    Woodland,
    Forest,
    /// Towns, gardens and fields.
    HumanModified,
    /// Lakes, marshes, swamps and reedbeds.
    Wetland,
    River,
    /// Beaches, mudflats, estuaries, lagoons and salt marshes.
    Coast,
    Sea,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Migration {
    /// Stays in the same area all year.
    Sedentary,
    /// A minority migrates far, or most birds move a short distance, for example down from the mountains.
    Partial,
    /// Most birds migrate far.
    Migratory,
}

/// Where a species spends most of its time, and finds its food.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Life {
    /// On the water, such as swans and dabbling ducks.
    Swimmer,
    /// On and under the water, such as grebes and cormorants.
    Diver,
    /// In shallow water, such as herons and flamingos.
    Wader,
    /// On the ground, such as larks and plovers.
    Ground,
    /// Above the ground, on a branch or another perch, such as tits and woodpeckers.
    Percher,
    /// In the air, such as swallows and terns.
    Flyer,
    /// More than one of these, such as large gulls and many thrushes.
    Mixed,
}

/// How a species moves on the ground.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Gait {
    Walks,
    /// Often in short dashes, such as plovers.
    Runs,
    Hops,
    /// On trunks and rocks, such as woodpeckers and nuthatches.
    Climbs,
    /// Its legs are hardly suited to it, such as those of swifts, hummingbirds and loons.
    Barely,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Flight {
    /// Beats its wings all the time, such as ducks.
    Flaps,
    /// Closes its wings between bursts of wing beats, such as finches and woodpeckers.
    Bounds,
    /// Beats and glides in turns, such as gulls and swallows.
    Glides,
    /// Stays in the air for a long time without beating its wings, such as eagles and albatrosses.
    Soars,
    /// Can stay in one place, such as hummingbirds.
    Hovers,
    /// Can't fly.
    Never,
}

impl Traits {
    /// The length from the tip of the bill to the tip of the tail in centimeters, estimated from the mass. For 95% of
    /// the species, it is within 30%. Herons, flamingos and other birds with long necks or tails are longer.
    pub fn length(&self) -> f32 {
        5.3 * libm::powf(self.mass, 0.34)
    }

    /// The wingspan in centimeters, estimated from the mass and the length of the wing. For 95% of the species, it is
    /// within 17%.
    pub fn wingspan(&self) -> f32 {
        0.55 * libm::powf(self.wing, 0.793) * libm::powf(self.mass, 0.105)
    }

    /// The size to the eye in centimeters, which is 1 unit of a `Bird` in a collage. The true sizes of a swan and a
    /// wren differ by a factor of ten, so pictures with both look better if birds are drawn in proportion to the square
    /// root of this size.
    pub fn size(&self, is_flying: bool) -> f32 {
        if is_flying {
            0.34 * self.wingspan()
        } else {
            2.7 * libm::cbrtf(self.mass)
        }
    }

    /// Whether the species is usually seen in flocks, which is correct for 84% of the species of Europe.
    pub fn is_social(&self) -> bool {
        self.company > 0.13
    }
}

/// How many times as large to the eye a bird and the [others](crate::About::others) in its picture are as the bird alone.
/// The median was 1.5 for 56 pairs, 1.9 for 10 groups of three, and 2.9 for 2 groups of six.
pub fn together(others: usize) -> f32 {
    libm::powf(1.0 + others as f32, 0.6)
}

/// How large to draw these birds compared with the usual one of them. Birds without a name are as large as that one.
pub(crate) fn drawn_sizes(birds: &[&Bird], sizes: Sizes) -> Vec<f32> {
    // With natural sizes, a wren can still be seen beside an eagle.
    let [least, most] = match sizes {
        Sizes::True => [0.05, 20.0],
        _ => [0.45, 2.2],
    };
    let size = |bird: &&Bird| {
        let traits = bird.about.names.as_ref()?.traits?;
        Some(traits.size(bird.about.pose == Some(Pose::Flying)) * together(bird.about.others))
    };
    let usual = median(birds.iter().filter_map(size)).unwrap_or(1.0);
    let drawn = |bird| size(bird).map_or(1.0, |size| sizes.times(size / usual).clamp(least, most));
    birds.iter().map(drawn).collect()
}
