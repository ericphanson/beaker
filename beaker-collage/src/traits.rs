//! The size of a species, how it lives and how it moves, so that a swan can be drawn larger than a wren, and a sandpiper
//! runs while a sparrow hops. `beaker::traits::of` has the table with all species.

use serde::{Deserialize, Serialize};

use crate::bird::Bird;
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

/// How large to draw these birds compared with each other, so that an eagle is larger than a wren, but the wren can still be
/// seen. Birds without a name are as large as the usual one.
pub(crate) fn drawn_sizes(birds: &[&Bird]) -> Vec<f32> {
    let size = |bird: &&Bird| {
        let traits = bird.about.names.as_ref()?.traits?;
        Some(traits.size(bird.about.pose == Some(Pose::Flying)) * together(bird.about.others))
    };
    let usual = median(birds.iter().filter_map(size)).unwrap_or(1.0);
    let drawn = |bird| size(bird).map_or(1.0, |size| libm::sqrtf(size / usual).clamp(0.45, 2.2));
    birds.iter().map(drawn).collect()
}
