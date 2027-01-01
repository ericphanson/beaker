//! What a bird is doing in its photo, and the habitat there, as the detector predicts them.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::bird::About;

/// Whether a bird is flying, or else where it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Pose {
    Flying,
    /// Swimming or standing in water.
    InWater,
    OnGround,
    /// On a branch, a reed or another plant.
    InVegetation,
    /// On something made by people, such as a wire, a post, a roof or a feeder.
    OnStructure,
}

/// Completes a phrase such as `2 birds in vegetation`.
impl fmt::Display for Pose {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Pose::Flying => "flying",
            Pose::InWater => "in water",
            Pose::OnGround => "on the ground",
            Pose::InVegetation => "in vegetation",
            Pose::OnStructure => "on a structure",
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Habitat {
    /// The sea, a lake or a river.
    OpenWater,
    /// A marsh, a reedbed or flooded trees.
    Wetland,
    /// Sand, mud or rocks at the edge of the water.
    Shore,
    Forest,
    /// Scrub, grassland, farmland or desert.
    OpenLand,
    RockOrSnow,
    /// Streets and buildings, and also gardens, parks and feeders.
    TownOrGarden,
}

impl Habitat {
    pub const ALL: [Self; 7] = [
        Self::OpenWater,
        Self::Wetland,
        Self::Shore,
        Self::Forest,
        Self::OpenLand,
        Self::RockOrSnow,
        Self::TownOrGarden,
    ];

    /// The habitat of a bird, or what its pose tells about it.
    pub(crate) fn of(about: &About) -> Option<Self> {
        let of_pose = |pose: Pose| match pose {
            Pose::InWater => Some(Self::OpenWater),
            Pose::OnGround => Some(Self::OpenLand),
            Pose::InVegetation => Some(Self::Forest),
            Pose::OnStructure => Some(Self::TownOrGarden),
            Pose::Flying => None,
        };
        about.habitat.or_else(|| of_pose(about.pose?))
    }
}

impl fmt::Display for Habitat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Habitat::OpenWater => "open water",
            Habitat::Wetland => "wetland",
            Habitat::Shore => "shore",
            Habitat::Forest => "forest",
            Habitat::OpenLand => "open land",
            Habitat::RockOrSnow => "rock or snow",
            Habitat::TownOrGarden => "town or garden",
        })
    }
}
