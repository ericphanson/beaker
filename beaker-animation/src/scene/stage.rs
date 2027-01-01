//! Where the sky, the water and the ground are in a picture: in those that come with beaker, or in somebody's own photo.

use std::fmt;

use beaker_collage::credit;
use beaker_collage::geometry::{Point, Rect};
use beaker_collage::image::RgbaImage;
use beaker_collage::perch::Kind;
use beaker_collage::pose::Habitat;
use beaker_collage::traits::Traits;
use beaker_collage::{Bird, Perch, Scenery};
use serde::{Deserialize, Serialize};

use super::Light;
use crate::reason::{capitalized, number, Reason, Source};

/// A picture in which birds can move. Heights are fractions of the height of the upright picture from the top, and widths are
/// fractions of its width.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stage {
    /// Which of the pictures of beaker it is. `None` is another photo.
    #[serde(skip)]
    pub scenery: Option<Scenery>,
    /// Its width divided by its height. A file may leave it to the program that opens the picture.
    #[serde(default, skip_serializing_if = "is_unknown")]
    pub ratio: f32,
    /// Where the sky ends: 0 if there is none, and 1 if there is nothing else.
    pub sky: f32,
    /// The far and the near edge of the water on which birds can swim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub water: Option<[f32; 2]>,
    /// The same for the ground on which they can stand.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ground: Option<[f32; 2]>,
    /// The left and the right end of the water and of the ground.
    #[serde(default = "whole")]
    pub across: [f32; 2],
    /// The height of the camera's eyes, which can be above the picture. Birds that are farther below it are nearer and larger.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub horizon: Option<f32>,
    /// How high the camera was above the water or the ground, in meters. With it, beaker knows how long a meter is at each height
    /// in the picture, and birds are as large as they would be there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eye: Option<f32>,
    /// How birds look in the light there. `None` is that of their photos.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub light: Option<Light>,
    /// The habitats that it looks like, the most similar one first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub habitats: Vec<Habitat>,
    /// Where birds can sit, such as on a fence. Without any, those that sit are on wires in the sky, which beaker draws.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub perches: Vec<Perch>,
    /// The left, top, right and bottom edge of each bird that is in the photo. They stay where they are.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub birds: Vec<[f32; 4]>,
    /// What is typical of the species of each of them, in the same order, so that the others get a suitable size. Empty if nobody
    /// knows their species.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub traits: Vec<Option<Traits>>,
    /// Something behind which birds can stand.
    #[serde(skip)]
    pub cover: Option<Cover>,
}

/// Something in a picture that hides the feet of birds behind it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cover {
    /// The height of its upper edge, at even distances from the left to the right edge of the picture.
    pub ridge: &'static [f32],
    /// The left and the right end of the place for the birds.
    pub across: [f32; 2],
    /// The height at which the feet of large birds are.
    pub feet: f32,
}

/// Where the grass in the dunes is dense, measured in the picture.
const GRASS: Cover = Cover {
    ridge: &[
        0.628, 0.625, 0.659, 0.662, 0.650, 0.658, 0.644, 0.653, 0.638, 0.645, 0.646, 0.642, 0.642,
        0.652, 0.671, 0.655, 0.645, 0.650, 0.641, 0.632, 0.639,
    ],
    across: [0.05, 0.97],
    feet: 0.70,
};

/// Where birds can sit in a picture of beaker, measured in the picture. See [`Perch`].
struct Seats {
    scenery: Scenery,
    name: &'static str,
    kind: Kind,
    stands: Option<f32>,
    meter: Option<[f32; 2]>,
    holds: Option<f32>,
    line: &'static [[f32; 2]],
}

const BRIDGE: Seats = Seats {
    scenery: Scenery::River,
    name: "bridge",
    kind: Kind::Bridge,
    stands: Some(0.68),
    meter: None,
    holds: None,
    line: &[
        [0.04, 0.485],
        [0.13, 0.476],
        [0.32, 0.470],
        [0.53, 0.464],
        [0.70, 0.457],
        [0.85, 0.459],
        [0.98, 0.468],
    ],
};
const BOUGH: Seats = Seats {
    scenery: Scenery::Park,
    name: "big bough",
    kind: Kind::Bough,
    stands: None,
    meter: Some([0.118; 2]),
    holds: None,
    line: &[
        [0.442, 0.262],
        [0.496, 0.274],
        [0.529, 0.262],
        [0.562, 0.248],
        [0.595, 0.235],
        [0.620, 0.229],
        [0.645, 0.230],
        [0.674, 0.235],
        [0.690, 0.242],
        [0.711, 0.257],
        [0.728, 0.274],
        [0.744, 0.290],
    ],
};
const PERCHES: &[Seats] = &[
    BRIDGE,
    BOUGH,
    Seats {
        name: "right bough",
        meter: Some([0.120; 2]),
        line: &[
            [0.781, 0.300],
            [0.847, 0.290],
            [0.868, 0.286],
            [0.910, 0.287],
            [0.943, 0.306],
        ],
        ..BOUGH
    },
    Seats {
        name: "low bough",
        meter: Some([0.117; 2]),
        line: &[
            [0.578, 0.422],
            [0.595, 0.412],
            [0.653, 0.419],
            [0.682, 0.394],
            [0.723, 0.359],
            [0.765, 0.328],
        ],
        ..BOUGH
    },
    // The ridge comes toward the camera.
    Seats {
        scenery: Scenery::Farm,
        name: "ridge",
        kind: Kind::Roof,
        stands: None,
        meter: Some([0.0096, 0.0213]),
        holds: None,
        line: &[
            [0.384, 0.415],
            [0.424, 0.410],
            [0.496, 0.401],
            [0.546, 0.394],
            [0.595, 0.386],
            [0.645, 0.378],
            [0.694, 0.371],
            [0.744, 0.364],
            [0.794, 0.358],
            [0.843, 0.351],
            [0.893, 0.343],
            [0.942, 0.335],
            [1.000, 0.325],
        ],
    },
    // A thin twig of a willow, near the camera.
    Seats {
        scenery: Scenery::Common,
        name: "twig",
        kind: Kind::Bough,
        stands: None,
        meter: Some([0.45; 2]),
        holds: Some(40.0),
        line: &[
            [0.194, 0.190],
            [0.218, 0.185],
            [0.246, 0.172],
            [0.278, 0.161],
            [0.300, 0.157],
            [0.332, 0.148],
            [0.358, 0.138],
        ],
    },
    // A bare bough in the mist, in front of treetops far below.
    Seats {
        scenery: Scenery::Forest,
        name: "bare bough",
        kind: Kind::Bough,
        stands: None,
        meter: Some([0.157; 2]),
        holds: None,
        line: &[
            [0.757, 0.776],
            [0.768, 0.787],
            [0.783, 0.788],
            [0.804, 0.807],
            [0.822, 0.830],
            [0.839, 0.853],
            [0.865, 0.879],
        ],
    },
    // An arching twig of a maple, near the camera.
    Seats {
        scenery: Scenery::Glade,
        name: "twig",
        kind: Kind::Bough,
        stands: None,
        meter: Some([0.355; 2]),
        holds: Some(120.0),
        line: &[
            [0.335, 0.252],
            [0.360, 0.245],
            [0.390, 0.235],
            [0.405, 0.233],
            [0.449, 0.224],
            [0.477, 0.219],
            [0.498, 0.216],
            [0.507, 0.212],
            [0.552, 0.222],
            [0.585, 0.244],
            [0.610, 0.277],
        ],
    },
    Seats {
        scenery: Scenery::Glade,
        name: "high twig",
        kind: Kind::Bough,
        stands: None,
        meter: Some([0.355; 2]),
        holds: Some(60.0),
        line: &[
            [0.675, 0.149],
            [0.700, 0.151],
            [0.725, 0.160],
            [0.750, 0.178],
            [0.775, 0.203],
        ],
    },
    Seats {
        scenery: Scenery::Benches,
        name: "bench",
        kind: Kind::Bench,
        stands: None,
        meter: Some([0.071; 2]),
        holds: None,
        line: &[[0.791, 0.748], [0.860, 0.749]],
    },
    // It goes on to the right, but there is no room for heads.
    Seats {
        scenery: Scenery::Benches,
        name: "bough",
        kind: Kind::Bough,
        stands: None,
        meter: Some([0.12; 2]),
        holds: None,
        line: &[
            [0.315, 0.184],
            [0.337, 0.199],
            [0.357, 0.205],
            [0.385, 0.178],
            [0.420, 0.139],
            [0.449, 0.122],
        ],
    },
    Seats {
        scenery: Scenery::Tower,
        name: "parapet",
        kind: Kind::Wall,
        stands: None,
        meter: Some([0.032; 2]),
        holds: None,
        line: &[[0.131, 0.321], [0.278, 0.356]],
    },
    Seats {
        scenery: Scenery::Tower,
        name: "flagpole",
        kind: Kind::Post,
        stands: None,
        meter: Some([0.031; 2]),
        holds: None,
        line: &[[0.184, 0.072]],
    },
    Seats {
        scenery: Scenery::Tower,
        name: "roof",
        kind: Kind::Roof,
        stands: None,
        meter: Some([0.034; 2]),
        holds: None,
        line: &[[0.124, 0.743], [0.436, 0.789]],
    },
    Seats {
        scenery: Scenery::Window,
        name: "left ledge",
        kind: Kind::Wall,
        stands: None,
        meter: Some([0.446; 2]),
        holds: None,
        line: &[[0.042, 0.658], [0.215, 0.658]],
    },
    Seats {
        scenery: Scenery::Window,
        name: "right ledge",
        kind: Kind::Wall,
        stands: None,
        meter: Some([0.446; 2]),
        holds: None,
        line: &[[0.855, 0.658], [1.000, 0.658]],
    },
    // The top of the near post. Nobody sits on the bench far behind it, where birds would be too small beside these.
    Seats {
        scenery: Scenery::Railing,
        name: "knob",
        kind: Kind::Post,
        stands: None,
        meter: Some([0.61; 2]),
        holds: None,
        line: &[[0.774, 0.764]],
    },
    // Up to the post, it would be too close to the lower edge of the picture.
    Seats {
        scenery: Scenery::Railing,
        name: "railing",
        kind: Kind::Railing,
        stands: None,
        meter: Some([0.45, 0.59]),
        holds: None,
        line: &[
            [0.132, 0.901],
            [0.377, 0.926],
            [0.528, 0.941],
            [0.608, 0.949],
        ],
    },
    Seats {
        scenery: Scenery::Harbor,
        name: "leftmost post",
        kind: Kind::Post,
        stands: None,
        meter: Some([0.17; 2]),
        holds: None,
        line: &[[0.0625, 0.646]],
    },
    Seats {
        scenery: Scenery::Harbor,
        name: "left post",
        kind: Kind::Post,
        stands: None,
        meter: Some([0.17; 2]),
        holds: None,
        line: &[[0.222, 0.63]],
    },
    Seats {
        scenery: Scenery::Harbor,
        name: "thin post",
        kind: Kind::Post,
        stands: None,
        meter: Some([0.17; 2]),
        holds: Some(600.0),
        line: &[[0.355, 0.7155]],
    },
    Seats {
        scenery: Scenery::Harbor,
        name: "tall post",
        kind: Kind::Post,
        stands: None,
        meter: Some([0.17; 2]),
        holds: None,
        line: &[[0.584, 0.574]],
    },
    Seats {
        scenery: Scenery::Harbor,
        name: "middle post",
        kind: Kind::Post,
        stands: None,
        meter: Some([0.17; 2]),
        holds: None,
        line: &[[0.633, 0.6535]],
    },
    Seats {
        scenery: Scenery::Harbor,
        name: "right post",
        kind: Kind::Post,
        stands: None,
        meter: Some([0.17; 2]),
        holds: None,
        line: &[[0.811, 0.65]],
    },
    Seats {
        scenery: Scenery::Desert,
        name: "raised branch",
        kind: Kind::Bough,
        stands: None,
        meter: Some([0.14; 2]),
        holds: None,
        line: &[[0.699, 0.748], [0.712, 0.756], [0.726, 0.771]],
    },
    Seats {
        scenery: Scenery::Desert,
        name: "fallen branch",
        kind: Kind::Bough,
        stands: None,
        meter: Some([0.14; 2]),
        holds: None,
        line: &[
            [0.866, 0.847],
            [0.89, 0.841],
            [0.935, 0.841],
            [0.954, 0.848],
        ],
    },
    Seats {
        scenery: Scenery::Sunrise,
        name: "near chimney",
        kind: Kind::Roof,
        stands: None,
        meter: Some([0.056; 2]),
        holds: None,
        line: &[[0.104, 0.527], [0.143, 0.527]],
    },
    Seats {
        scenery: Scenery::Sunrise,
        name: "dark chimney",
        kind: Kind::Roof,
        stands: None,
        meter: Some([0.05; 2]),
        holds: None,
        line: &[[0.338, 0.493], [0.351, 0.49], [0.365, 0.501]],
    },
    Seats {
        scenery: Scenery::Sunrise,
        name: "left ridge",
        kind: Kind::Roof,
        stands: None,
        meter: Some([0.05; 2]),
        holds: None,
        line: &[[0.155, 0.562], [0.2, 0.567], [0.25, 0.566], [0.319, 0.562]],
    },
    Seats {
        scenery: Scenery::Sunrise,
        name: "low chimney",
        kind: Kind::Roof,
        stands: None,
        meter: Some([0.042; 2]),
        holds: None,
        line: &[[0.527, 0.601], [0.56, 0.601]],
    },
    Seats {
        scenery: Scenery::Sunrise,
        name: "tall chimney",
        kind: Kind::Post,
        stands: None,
        meter: Some([0.042; 2]),
        holds: None,
        line: &[[0.645, 0.503]],
    },
    Seats {
        scenery: Scenery::Sunrise,
        name: "right ridge",
        kind: Kind::Roof,
        stands: None,
        meter: Some([0.05; 2]),
        holds: None,
        line: &[[0.84, 0.548], [0.92, 0.545], [0.99, 0.541]],
    },
];

/// What is known about a photo of a place. `docs/scenes.md` says how it was measured.
struct Place {
    scenery: Scenery,
    /// See [`Stage::eye`]. `None` if nobody can stand or swim in the picture.
    eye: Option<f32>,
    /// See [`Stage::across`].
    across: [f32; 2],
    light: Light,
}

const WHOLE: [f32; 2] = whole();
const PLACES: &[Place] = &[
    Place {
        scenery: Scenery::Park,
        eye: Some(1.6),
        across: WHOLE,
        light: Light {
            gain: 0.97,
            haze: 0.02,
            air: [150, 160, 150],
        },
    },
    Place {
        scenery: Scenery::Farm,
        eye: Some(1.6),
        across: WHOLE,
        light: Light {
            gain: 0.66,
            haze: 0.08,
            air: [200, 145, 90],
        },
    },
    Place {
        scenery: Scenery::Common,
        eye: Some(1.6),
        across: WHOLE,
        light: Light {
            gain: 0.60,
            haze: 0.06,
            air: [165, 165, 135],
        },
    },
    Place {
        scenery: Scenery::Marsh,
        eye: Some(5.3),
        across: WHOLE,
        light: Light {
            gain: 1.0,
            haze: 0.02,
            air: [165, 190, 220],
        },
    },
    Place {
        scenery: Scenery::Forest,
        eye: None,
        across: WHOLE,
        light: Light {
            gain: 0.8,
            haze: 0.12,
            air: [170, 195, 190],
        },
    },
    Place {
        scenery: Scenery::Glade,
        eye: Some(1.3),
        across: WHOLE,
        light: Light {
            gain: 0.9,
            haze: 0.0,
            air: [200, 205, 200],
        },
    },
    Place {
        scenery: Scenery::Benches,
        eye: Some(1.42),
        across: [0.42, 1.0],
        light: Light {
            gain: 0.72,
            haze: 0.03,
            air: [150, 165, 190],
        },
    },
    Place {
        scenery: Scenery::Tower,
        eye: None,
        across: WHOLE,
        light: Light {
            gain: 0.6,
            haze: 0.03,
            air: [160, 175, 205],
        },
    },
    Place {
        scenery: Scenery::Window,
        eye: None,
        across: WHOLE,
        light: Light {
            gain: 0.85,
            haze: 0.03,
            air: [200, 160, 100],
        },
    },
    Place {
        scenery: Scenery::Railing,
        eye: None,
        across: WHOLE,
        light: Light {
            gain: 0.62,
            haze: 0.02,
            air: [150, 160, 185],
        },
    },
    Place {
        scenery: Scenery::Harbor,
        eye: None,
        across: WHOLE,
        light: Light {
            gain: 0.7,
            haze: 0.04,
            air: [235, 200, 180],
        },
    },
    Place {
        scenery: Scenery::Ice,
        eye: Some(1.5),
        across: [0.0, 0.68],
        light: Light {
            gain: 0.78,
            haze: 0.03,
            air: [190, 195, 195],
        },
    },
    Place {
        scenery: Scenery::Desert,
        eye: Some(1.05),
        across: WHOLE,
        light: Light {
            gain: 0.88,
            haze: 0.0,
            air: [200, 200, 200],
        },
    },
    Place {
        scenery: Scenery::Sunrise,
        eye: None,
        across: WHOLE,
        light: Light {
            gain: 0.7,
            haze: 0.04,
            air: [110, 130, 180],
        },
    },
];

const fn whole() -> [f32; 2] {
    [0.0, 1.0]
}

fn is_unknown(ratio: &f32) -> bool {
    *ratio == 0.0
}

use Habitat::{Forest, OpenLand, OpenWater, RockOrSnow, Shore, TownOrGarden, Wetland};

/// A picture of beaker: its ratio, the end of the sky, the horizon, the water, the ground and the habitats.
type Known = (
    Scenery,
    f32,
    f32,
    Option<f32>,
    Option<[f32; 2]>,
    Option<[f32; 2]>,
    &'static [Habitat],
);

/// The first one of several that suit equally well is used most.
#[rustfmt::skip]
const STAGES: &[Known] = &[
    (Scenery::Sea,       1.265, 0.80, Some(0.79), Some([0.815, 0.93]), Some([0.94, 1.0]), &[Shore, OpenWater]),
    (Scenery::Dusk,      1.400, 0.62, Some(0.60), Some([0.66, 1.0]),   None,              &[OpenWater, Wetland, Shore]),
    (Scenery::Sunset,    1.499, 0.72, Some(0.71), Some([0.74, 1.0]),   None,              &[OpenWater]),
    (Scenery::River,     1.512, 0.50, Some(0.50), Some([0.78, 1.0]),   None,              &[Wetland, TownOrGarden, OpenWater]),
    (Scenery::Waves,     1.550, 0.40, Some(0.20), Some([0.44, 0.84]),  Some([0.88, 1.0]), &[Shore, Wetland]),
    (Scenery::Night,     1.775, 0.32, Some(0.30), Some([0.36, 0.84]),  None,              &[OpenWater]),
    (Scenery::Dunes,     0.941, 0.66, Some(0.55), None,                Some([0.78, 1.0]), &[Shore, OpenLand]),
    (Scenery::Mountains, 1.595, 0.55, Some(0.45), None,                Some([0.72, 1.0]), &[RockOrSnow, OpenLand]),
    (Scenery::Woods,     0.861, 0.72, Some(0.66), None,                Some([0.88, 1.0]), &[Forest, TownOrGarden]),
    (Scenery::Grasses,   1.536, 1.00, None,       None,                None,              &[Wetland, OpenLand]),
    (Scenery::Sky,       1.604, 1.00, None,       None,                None,              &[OpenLand, Shore, OpenWater]),
    (Scenery::Clouds,    1.440, 0.82, None,       None,                None,              &[OpenLand, OpenWater]),
    (Scenery::Park,      1.333, 0.00, Some(0.50), None,                Some([0.68, 1.0]), &[TownOrGarden, Forest]),
    (Scenery::Farm,      1.333, 0.46, Some(0.473), None,               Some([0.78, 1.0]), &[OpenLand, TownOrGarden]),
    (Scenery::Common,    1.333, 0.49, Some(0.50), None,                Some([0.70, 0.97]), &[OpenLand, TownOrGarden]),
    (Scenery::Marsh,     1.345, 0.36, Some(0.363), Some([0.505, 0.575]), Some([0.885, 0.955]), &[Wetland, OpenLand]),
    (Scenery::Forest,    1.335, 0.40, Some(0.40), None,                None,              &[Forest]),
    (Scenery::Glade,     1.500, 0.00, Some(0.33), None,                Some([0.56, 0.95]), &[Forest, TownOrGarden]),
    (Scenery::Benches,   1.297, 0.45, Some(0.694), None,               Some([0.74, 0.99]), &[TownOrGarden, OpenLand]),
    (Scenery::Tower,     1.248, 0.46, Some(1.415), None,               None,              &[TownOrGarden, RockOrSnow]),
    (Scenery::Window,    1.303, 0.00, None,        None,               None,              &[TownOrGarden, RockOrSnow]),
    (Scenery::Harbor,    0.854, 0.58, Some(0.715), None,               None,              &[OpenWater, Shore, TownOrGarden]),
    (Scenery::Ice,       1.500, 0.44, Some(0.455), None,               Some([0.76, 0.97]), &[Wetland, OpenWater, RockOrSnow]),
    (Scenery::Desert,    1.493, 0.62, Some(0.655), None,               Some([0.865, 0.985]), &[OpenLand]),
    (Scenery::Sunrise,   1.444, 0.45, Some(0.50), None,                None,              &[TownOrGarden]),
    (Scenery::Railing,   1.268, 0.52, Some(0.85), None,                None,              &[TownOrGarden, OpenLand]),
];

impl From<&Known> for Stage {
    fn from(known: &Known) -> Self {
        let (scenery, ratio, sky, horizon, water, ground, habitats) = *known;
        let place = PLACES.iter().find(|place| place.scenery == scenery);
        Self {
            scenery: Some(scenery),
            ratio,
            sky,
            water,
            ground,
            across: place.map_or(WHOLE, |place| place.across),
            horizon,
            eye: place.and_then(|place| place.eye),
            light: place.map(|place| place.light),
            habitats: habitats.to_vec(),
            perches: {
                let its = PERCHES.iter().filter(|seats| seats.scenery == scenery);
                let perch = |seats: &Seats| Perch {
                    name: Some(seats.name.into()),
                    kind: seats.kind,
                    line: seats.line.iter().map(|[x, y]| Point::new(*x, *y)).collect(),
                    stands: seats.stands,
                    meter: seats.meter,
                    holds: seats.holds,
                    is_drawn: false,
                };
                its.map(perch).collect()
            },
            birds: Vec::new(),
            traits: Vec::new(),
            cover: (scenery == Scenery::Dunes).then_some(GRASS),
        }
    }
}

/// What birds sit on in a picture with these places, for a sentence.
///
/// # Panics
///
/// If there is none.
pub fn name_of(perches: &[Perch]) -> &str {
    match perches {
        [only] => only.called(),
        _ => perches[0].kind.name(),
    }
}

/// What a scene needs.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Needs {
    /// How many birds swim or stand in the water.
    pub water: usize,
    /// How many birds are on the ground, and how many of them have hidden feet.
    pub ground: usize,
    pub hidden: usize,
    /// How many birds sit on something.
    pub perched: usize,
    /// The true size to the eye of the bird in the middle, in centimeters, without those in the air.
    pub size: f32,
}

/// Where a bird from this habitat is, for a sentence.
fn place(habitat: Habitat) -> &'static str {
    match habitat {
        Habitat::OpenWater => "on open water",
        Habitat::Wetland => "in a wetland",
        Habitat::Shore => "at the shore",
        Habitat::Forest => "in a forest",
        Habitat::OpenLand => "in open land",
        Habitat::RockOrSnow => "on rock or snow",
        Habitat::TownOrGarden => "in a town or garden",
    }
}

impl fmt::Display for Needs {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let count = |count: usize| match count {
            1 => "1 bird".to_string(),
            _ => format!("{count} birds"),
        };
        match (self.water, self.ground) {
            (0, 0) => write!(f, "No birds in the water or on the ground"),
            (0, ground) => write!(f, "{} on the ground", count(ground)),
            (water, 0) => write!(f, "{} in the water", count(water)),
            (water, ground) => write!(f, "{} in the water, {ground} on the ground", count(water)),
        }
    }
}

impl Stage {
    /// Whether this point of the picture is above the horizon, where there can't be any ground or water.
    pub(super) fn is_above(&self, at: Point) -> bool {
        self.horizon.is_some_and(|horizon| at.y <= horizon)
    }

    /// What is at this point of the picture: `water`, `ground`, or neither.
    pub(super) fn surface(&self, at: Point) -> Option<&'static str> {
        if !(self.across[0]..=self.across[1]).contains(&at.x) {
            return None;
        }
        let zones = [("water", self.water), ("ground", self.ground)];
        let zones = zones.into_iter().filter_map(|(name, zone)| {
            let [far, near] = zone.filter(|[far, _]| *far <= at.y)?;
            // Below all of them, it is still the nearest one. Where there are both, one begins in front of the other.
            let is_inside = at.y <= near;
            Some((is_inside, if is_inside { far } else { near }, name))
        });
        let first = zones.max_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        first.map(|(.., name)| name)
    }

    /// The pictures in which birds can move, in the order of [`Scenery::ALL`]. The others are only for collages.
    pub fn sceneries() -> impl Iterator<Item = Scenery> {
        let is_known = |scenery: &Scenery| STAGES.iter().any(|(one, ..)| one == scenery);
        Scenery::ALL.iter().copied().filter(is_known)
    }

    /// # Panics
    ///
    /// If the picture isn't one of [`Stage::sceneries`].
    pub fn of(scenery: Scenery) -> Self {
        let mut stages = STAGES.iter().filter(|(one, ..)| *one == scenery);
        stages
            .next()
            .expect("birds can move in this picture")
            .into()
    }

    /// Whether plants from old prints look good in front of it. In front of a photo, only somebody who chooses a plant gets it.
    pub fn suits_plants(&self) -> bool {
        let kind = self.scenery.map(|scenery| scenery.origin().kind);
        kind.is_some_and(|kind| kind != credit::Kind::Photo)
    }

    /// Only what a person can correct, for a file that describes a photo. Beaker finds the rest itself.
    pub fn outline(&self) -> Self {
        Self {
            ratio: 0.0,
            habitats: Vec::new(),
            birds: Vec::new(),
            traits: Vec::new(),
            ..self.clone()
        }
    }

    /// What is wrong in a description that somebody has written, or `None` if beaker can use it.
    pub fn mistake(&self) -> Option<String> {
        let sides = [
            Some([0.0, self.sky]),
            self.water,
            self.ground,
            Some(self.across),
        ];
        let is_part = |[first, last]: [f32; 2]| 0.0 <= first && first <= last && last <= 1.0;
        if !sides.into_iter().flatten().all(is_part) {
            let why = "heights and widths are fractions from 0 to 1, and the far edge of the water or of the ground comes \
                       before the near one";
            return Some(why.into());
        }
        let names = self.perches.iter().filter_map(|perch| perch.name.as_ref());
        let names = Vec::from_iter(names);
        names.iter().enumerate().find_map(|(k, name)| {
            let is_taken = ["ground", "water"].contains(&name.as_str());
            if is_taken {
                return Some(format!(
                    "a perch cannot be called \"{name}\", because that is a part of the picture"
                ));
            }
            let is_twice = names[..k].contains(name);
            is_twice.then(|| {
                format!("two perches are called \"{name}\", so give one of them another name")
            })
        })
    }

    /// Adds the birds in the picture of the stage, which were cut out of it. Returns the cutouts in the order of
    /// [`Stage::birds`], for [`Reel::new`](super::Reel::new). Where the stage already has the box of a bird, it gets the box of
    /// the cutout that is there.
    pub fn with_own(mut self, birds: &[Bird]) -> (Self, Vec<Option<RgbaImage>>) {
        /// Two boxes are of the same bird if they share this part of the larger one.
        const SAME: f32 = 0.4;
        let area = |[left, top, right, bottom]: [f32; 4]| {
            (right - left).max(0.0) * (bottom - top).max(0.0)
        };
        let shared = |a: [f32; 4], b: [f32; 4]| {
            area([
                a[0].max(b[0]),
                a[1].max(b[1]),
                a[2].min(b[2]),
                a[3].min(b[3]),
            ])
        };
        let mut cutouts = vec![None; self.birds.len()];
        self.traits.resize(self.birds.len(), None);
        for bird in birds {
            let Some(part) = bird.about.part else {
                continue;
            };
            // Its place is in widths of the photo.
            let [top, bottom] = [part.top, part.bottom].map(|y| y * self.ratio);
            let cut = [part.left, top, part.right, bottom];
            let is_it = |own: &[f32; 4]| shared(*own, cut) > SAME * area(*own).max(area(cut));
            let known = self.birds.iter().position(is_it);
            let number = known.unwrap_or_else(|| {
                self.birds.push(cut);
                self.traits.push(None);
                cutouts.push(None);
                cutouts.len() - 1
            });
            self.birds[number] = cut;
            let names = bird.about.names.as_ref();
            self.traits[number] = names.and_then(|names| names.traits);
            cutouts[number] = Some(RgbaImage::clone(&bird.pixels));
        }
        (self, cutouts)
    }

    fn has(&self, needs: Needs) -> bool {
        (self.water.is_some() || needs.water == 0) && (self.ground.is_some() || needs.ground == 0)
    }

    /// How well this picture suits so many birds from a habitat.
    fn suits(&self, &(habitat, count): &(Habitat, usize)) -> f32 {
        let place = self.habitats.iter().position(|one| *one == habitat);
        place.map_or(0.0, |place| count as f32 / (1.0 + 0.4 * place as f32))
    }

    /// The stage that suits the birds best. `habitats` counts the birds from each habitat.
    pub fn choose(needs: Needs, habitats: &[(Habitat, usize)]) -> Self {
        /// So many birds can sit on one thing and aren't very small.
        const MANY: usize = 7;
        let only_sky = needs.water == 0 && needs.ground == 0;
        let score = |stage: &Stage| {
            let suits = habitats.iter().map(|one| stage.suits(one)).sum::<f32>();
            // Birds in the air have more room if there is nothing else, and water without swimmers looks empty.
            let is_empty = stage.water.is_some() && needs.water == 0
                || stage.ground.is_some() && needs.ground == 0;
            // Birds with hidden feet need something to stand behind.
            let hides = stage.cover.map_or(0.0, |_| needs.hidden as f32);
            let has_air = !only_sky || stage.sky >= 0.8;
            // Birds that sit look more at home on something that is in the picture than on a wire, but there can be several wires.
            let sits = (1..=MANY * stage.perches.len()).contains(&needs.perched);
            suits
                + hides
                + match (sits, is_empty, has_air) {
                    (true, ..) => 0.3,
                    (_, _, false) => -1e3,
                    (_, true, _) => -0.6,
                    _ => 0.0,
                }
        };
        let (mut stage, mut most) = (Self::from(&STAGES[0]), f32::MIN);
        // Photos of places are only used if somebody chooses them, as in collages.
        let has_light = |scenery| PLACES.iter().any(|place| place.scenery == scenery);
        let ours = STAGES.iter().filter(|(one, ..)| !has_light(*one));
        for one in ours.map(Self::from).filter(|one| one.has(needs)) {
            let score = score(&one);
            if score > most {
                (stage, most) = (one, score);
            }
        }
        stage
    }

    /// Why beaker has chosen this stage for so many birds.
    pub fn why(&self, needs: Needs, habitats: &[(Habitat, usize)], all: usize) -> Reason {
        let suits = habitats.iter().filter(|one| self.suits(one) > 0.0);
        let habitat = suits.max_by(|a, b| self.suits(a).total_cmp(&self.suits(b)));
        let known = match habitat {
            Some((habitat, 1)) => format!("Habitat of one bird: {habitat}"),
            Some((habitat, count)) => format!("Habitat of {count} birds: {habitat}"),
            None => needs.to_string(),
        };
        let name = self.scenery.map_or("sky", Scenery::name);
        let them = if all == 1 { "the bird" } else { "the birds" };
        let so = format!("{} behind {them}", capitalized(name));
        let who = |count: usize| match (all, count) {
            (1, _) => "it is".to_string(),
            (_, 1) => "one of them is".into(),
            _ if count == all => "they are".into(),
            _ => format!("{} of them are", number(count)),
        };
        let photos = if all == 1 { "photo" } else { "photos" };
        let because = match habitat {
            Some((habitat, count)) => {
                format!("{} {} in your {photos}", who(*count), place(*habitat))
            }
            None if needs.water > 0 => {
                format!("{} in the water in your {photos}", who(needs.water))
            }
            None if needs.ground > 0 => format!("{} on the ground", who(needs.ground)),
            None if needs.perched > 0 && !self.perches.is_empty() => {
                format!("there is a {} to sit on", name_of(&self.perches))
            }
            None => "that suits birds in the air and on wires".into(),
        };
        if needs.hidden == 0 || self.cover.is_none() {
            return Reason::new(known, Source::Photo, so).because(&because);
        }
        let why = Reason::new(format!("{known}, hidden feet"), Source::Photo, so);
        let whose = if all == 1 { "its" } else { "some" };
        let feet = format!("the grass hides that {whose} feet can't be seen");
        why.because(&because).and(&feet)
    }

    /// Whether anybody could see a bird of this size, in centimeters, on something that is as far away as this perch.
    pub fn shows(&self, size: f32, perch: &Perch, canvas: f32) -> bool {
        /// As a part of the shorter side of the canvas, before it is made larger.
        const SEEN: f32 = 0.0045;
        perch.meter.is_none_or(|[left, right]| {
            let meter = (left + right) / 2.0 * canvas.max(1.0);
            size / 100.0 * meter > SEEN
        })
    }

    /// How much of the height a canvas can show so that the birds are still large enough to be seen, if the scale of the place is
    /// known where they are.
    fn enough(&self, needs: Needs, canvas: f32) -> Option<f32> {
        /// The size to the eye of the bird in the middle, as a part of the shorter side of the canvas.
        const SEEN: f32 = 0.045;
        let (wider, higher) = (canvas.max(1.0), (1.0 / canvas).max(1.0));
        let size = needs.size / 100.0;
        // One meter on a perch is a part of the width, and on the ground a part of the height.
        let perch = |perch: &Perch| {
            let [left, right] = perch.meter?;
            let wide = size * (left + right) / 2.0 * wider / SEEN;
            Some(wide * self.ratio / canvas)
        };
        let zone = |[far, near]: [f32; 2]| {
            let below = far + 0.6 * (near - far) - self.horizon?;
            Some(size * below / self.eye? * higher / SEEN)
        };
        let perches = self.perches.iter().filter(|_| needs.perched > 0);
        let water = self.water.filter(|_| needs.water > 0);
        let ground = self.ground.filter(|_| needs.ground > 0);
        let all = perches
            .map(perch)
            .chain(water.map(zone))
            .chain(ground.map(zone));
        let all = all.collect::<Option<Vec<f32>>>()?;
        all.into_iter().reduce(f32::min)
    }

    /// The part of the picture that a canvas with this ratio of its width to its height shows, in fractions of the picture. A
    /// picture of beaker is enlarged if birds swim or walk, so that there is enough room for them. As much as possible of
    /// somebody's own photo is shown.
    pub fn part(&self, needs: Needs, canvas: f32) -> Rect {
        /// The water and the ground cover at least this much of the canvas, unless the picture would become too coarse.
        const SURFACE: f32 = 0.42;
        const LEAST: f32 = 0.55;
        /// Birds sit at least this far below the upper edge of the canvas, as a part of its height, and usually this far.
        const ABOVE: f32 = 0.34;
        const HEADS: f32 = 0.17;
        const SEATS: f32 = 0.55;
        /// What they sit on covers at most this much of the width.
        const ACROSS: f32 = 0.85;
        /// A smaller part than this would hardly show where the birds are.
        const WHERE: f32 = 0.78;
        /// The same for a place whose scale is known, where birds can be small, for tall and for wide pictures. Phones are so small
        /// that half of a photo is still sharp there.
        const PLACE: [f32; 2] = [0.5, 0.7];
        /// The middle of interest is at least this far from the edge, or this part of what a narrow canvas shows, and this part of
        /// what they sit on has to stay visible for it.
        const ASIDE: f32 = 0.1;
        const ASIDE_NARROW: f32 = 0.2;
        const MOSTLY: f32 = 0.75;
        /// So much beside a perch belongs to it.
        const MARGIN: f32 = 0.05;
        /// This much of the picture can be seen below the lower end of what they sit on.
        const BELOW: f32 = 0.03;
        let sits = self.perches.iter().filter(|_| needs.perched > 0);
        let wanted = self.enough(needs, canvas);
        let least = match self.scenery {
            _ if wanted.is_some() => PLACE[usize::from(canvas >= 1.0)],
            Some(_) if sits.clone().next().is_some() => WHERE,
            Some(_) => LEAST,
            None => 1.0,
        };
        let most = (self.ratio / canvas).min(1.0);
        // In such a place, as much as possible is shown if the birds are large enough to be seen.
        let least = wanted.map_or(least, |wanted| (wanted / most).clamp(least, 1.0));
        let used = [
            self.water.filter(|_| needs.water > 0),
            self.ground.filter(|_| needs.ground > 0),
        ];
        let used = used.into_iter().flatten();
        let bands = used.reduce(|a, b| [a[0].min(b[0]), a[1].max(b[1])]);
        // Birds on a fence need room for their heads, and it should be visible on what it stands.
        let points = Vec::from_iter(sits.clone().flat_map(|perch| &perch.line));
        let top = points.iter().map(|at| at.y).reduce(f32::min);
        let ends = points.iter().map(|at| at.x);
        let ends = ends.clone().reduce(f32::min).zip(ends.reduce(f32::max));
        let spans = Vec::from_iter(sits.clone().filter_map(|perch| {
            let (from, to) = (perch.line.first()?.x, perch.line.last()?.x);
            Some([from, to])
        }));
        let stands = sits.filter_map(|perch| perch.stands);
        let stands = stands.fold(0.0, f32::max).min(1.0 - BELOW) + BELOW;
        let focus = self.scenery.map(|scenery| scenery.origin().focus);
        let (high, bottom) = match (bands, top) {
            (Some([far, near]), top) => {
                let sun = focus.filter(|_| wanted.is_some());
                let sun = sun.map_or(0.0, |[_, y]| (near - y) / (1.0 - ASIDE));
                let above = top.map_or(0.0, |top| (near - top) / (1.0 - ABOVE));
                let high = ((near - far) / SURFACE)
                    .max(least * most)
                    .max(above)
                    .max(sun)
                    .min(most);
                // The heads of those that sit are more important than the lower end of the ground.
                let most = top.map_or(1.0, |top| top + (1.0 - HEADS) * high);
                (high, near.min(most).max(high))
            }
            (None, Some(top)) => {
                let wide = ends.map_or(1.0, |(left, right)| (right - left) / ACROSS);
                let high = wide * self.ratio / canvas;
                let high = high.max((stands - top) / (1.0 - ABOVE));
                let high = high.clamp(least * most, most);
                let bottom = (top + (1.0 - SEATS) * high).max(stands).min(1.0);
                (high, bottom.max(high))
            }
            // The sky, with a narrow strip of what is below it.
            (None, None) => (most, (self.sky + 0.12).min(1.0).max(most)),
        };
        // Rounding can make it a little larger than 1.
        let wide = (high * canvas / self.ratio).min(1.0);
        let focus = focus.map(|[x, _]| x);
        let x = match (focus, ends) {
            (_, Some((left, right))) => (left + right) / 2.0,
            (Some(focus), _) => focus,
            (None, _) => (self.across[0] + self.across[1]) / 2.0,
        };
        let left = (x - wide / 2.0).clamp(0.0, 1.0 - wide);
        // How much of what they sit on is visible if the canvas begins here. One whole ledge is better than two halves.
        let seen_with = |margin: f32, left: f32| -> f32 {
            let perches = spans.iter().map(|[from, to]| {
                let visible = (to + margin).min(left + wide) - (from - margin).max(left);
                visible.max(0.0).powi(2)
            });
            perches.sum::<f32>().sqrt()
        };
        let seen = |left: f32| seen_with(MARGIN, left);
        // In the middle between two ledges, neither may be visible.
        let sides = spans
            .iter()
            .flat_map(|[from, to]| [from - MARGIN, to + MARGIN - wide]);
        let sides = sides.map(|left| left.clamp(0.0, 1.0 - wide));
        let best = sides.max_by(|a, b| {
            let near = |x: &f32| -(x - left).abs();
            let order = seen(*a).total_cmp(&seen(*b));
            order.then(near(a).total_cmp(&near(b)))
        });
        let left = match best {
            Some(best) if seen(left) < MOSTLY * seen(best) => best,
            _ => left,
        };
        let left = match focus {
            // The sun above a roof should be in the picture as well, as far as there is room for both.
            Some(focus) if wanted.is_some() && ends.is_some() => {
                let aside = ASIDE.min(ASIDE_NARROW * wide);
                let nearest = left.clamp((focus + aside - wide).max(0.0), (focus - aside).max(0.0));
                let nearest = nearest.min(1.0 - wide);
                let has_both = |at: &f32| {
                    let sun = (focus - at).min(at + wide - focus);
                    sun > 0.5 * aside
                        && seen(*at) > MOSTLY * seen(left)
                        && seen_with(0.0, *at) >= MOSTLY * seen_with(0.0, left)
                };
                let mut steps = (0..10).map(|k| nearest + (left - nearest) * k as f32 / 10.0);
                steps.find(has_both).unwrap_or(left)
            }
            _ => left,
        };
        Rect {
            left,
            top: bottom - high,
            right: left + wide,
            bottom,
        }
    }

    /// The smallest part of the picture that a canvas with this ratio can show and that has all of `part` in it, or the middle of
    /// it if it is too wide or too high for the canvas.
    pub fn framed(&self, part: Rect, canvas: f32) -> Rect {
        let size = part.size();
        let most = (self.ratio / canvas).min(1.0);
        let high = size.y.max(size.x * self.ratio / canvas).min(most);
        // Rounding can make it a little larger than 1.
        let wide = (high * canvas / self.ratio).min(1.0);
        let middle = part.center();
        let left = (middle.x - wide / 2.0).clamp(0.0, 1.0 - wide);
        let top = (middle.y - high / 2.0).clamp(0.0, 1.0 - high);
        Rect {
            left,
            top,
            right: left + wide,
            bottom: top + high,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_stage_has_room() {
        // Birds that are in the painting would hang still in the air.
        assert!(Stage::sceneries().all(|scenery| scenery != Scenery::Jungle));
        let mut cramped = Vec::new();
        for scenery in Stage::sceneries() {
            let stage = Stage::of(scenery);
            let picture = image::load_from_memory(scenery.file()).unwrap();
            let ratio = picture.width() as f32 / picture.height() as f32;
            assert!((stage.ratio - ratio).abs() < 0.001, "{scenery:?}: {ratio}");
            assert_eq!(stage.mistake(), None, "{scenery:?}");
            assert!(
                stage.perches.iter().all(|perch| perch.name.is_some()),
                "{scenery:?}"
            );
            for [far, near] in [stage.water, stage.ground].into_iter().flatten() {
                assert!(stage.sky <= far && far < near && near <= 1.0, "{scenery:?}");
                assert!(stage.horizon.unwrap() < far, "{scenery:?}");
            }
            for perch in &stage.perches {
                // Small birds on a distant post need less room for their heads.
                let least = if stage.light.is_some() { 0.07 } else { 0.12 };
                let is_in = |at: &Point| (0.0..=1.0).contains(&at.x) && at.y > least;
                assert!(perch.line.iter().all(is_in), "{scenery:?}");
                let lowest = perch.line.iter().map(|at| at.y).fold(0.0, f32::max);
                let is_measured = perch.meter.is_some() && stage.light.is_some();
                let is_above = perch.stands.is_some_and(|stands| stands > lowest);
                assert!(is_above || is_measured, "{scenery:?}");
                assert!(perch.line.is_sorted_by(|a, b| a.x < b.x), "{scenery:?}");
            }
            // Birds on a distant bench would be dots beside those on a near railing.
            let meters = stage.perches.iter().filter_map(|perch| perch.meter);
            let meters = Vec::from_iter(meters.map(|[left, right]| (left + right) / 2.0));
            let [least, most] = [f32::min, f32::max].map(|f| meters.iter().copied().reduce(f));
            let is_even = least
                .zip(most)
                .is_none_or(|(least, most)| most < 3.0 * least);
            assert!(is_even, "{scenery:?}: {meters:?}");
            for canvas in [0.5, 0.8, 1.0, 1.5, 2.2] {
                let perched = Needs {
                    perched: 3,
                    ..Needs::default()
                };
                let all = Needs {
                    water: stage.water.iter().len(),
                    ground: stage.ground.iter().len(),
                    ..perched
                };
                let some = Needs { perched: 0, ..all };
                for needs in [all, some, perched, Needs::default()] {
                    let part = stage.part(needs, canvas);
                    assert!(part.left >= 0.0 && part.right <= 1.0001, "{part:?}");
                    assert!(part.top >= -0.0001 && part.bottom <= 1.0001, "{part:?}");
                    let ratio = part.size().x * stage.ratio / part.size().y;
                    assert!((ratio - canvas).abs() < 0.01, "{part:?}");
                    // There is room for the heads of the birds that sit, and something is below them.
                    let is_low = |at: &Point| {
                        let down = (at.y - part.top) / part.size().y;
                        (0.12..0.95).contains(&down)
                    };
                    // And not only a small piece of a ledge is visible at the side.
                    let wide = |perch: &Perch| {
                        let (from, to) = (perch.line[0].x, perch.line[perch.line.len() - 1].x);
                        let seen = to.min(part.right) - from.max(part.left);
                        seen >= 0.7 * (to - from).min(part.size().x)
                    };
                    let has_room = |perch: &Perch| perch.line.iter().all(is_low) && wide(perch);
                    let is_fine = needs.perched == 0
                        || stage.perches.is_empty()
                        || stage.perches.iter().any(has_room);
                    if !is_fine {
                        cramped.push(format!("{scenery:?}, {canvas}: {part:?}"));
                    }
                }
            }
        }
        assert!(cramped.is_empty(), "{}", cramped.join("\n"));
    }

    #[test]
    fn a_description_with_a_mistake_is_refused() {
        let read = |perches: &str| -> serde_json::Result<Stage> {
            serde_json::from_str(&format!(r#"{{"sky":0.5,{perches}}}"#))
        };
        let perches = |names: [&str; 2]| {
            let names = names.map(|name| format!(r#"{{{name}"kind":"roof","line":[[0.1,0.4]]}}"#));
            read(&format!(r#""perches":[{}]"#, names.join(",")))
                .unwrap()
                .mistake()
        };
        assert_eq!(perches(["", ""]), None);
        assert_eq!(perches([r#""name":"ridge","#, r#""name":"gable","#]), None);
        let twice = perches([r#""name":"ridge","#; 2]).unwrap();
        assert!(
            twice.contains("two perches are called \"ridge\""),
            "{twice}"
        );
        let taken = perches(["", r#""name":"water","#]).unwrap();
        assert!(taken.contains("cannot be called \"water\""), "{taken}");

        for (wrong, field) in [
            (r#""perchs":[]"#, "perchs"),
            (r#""light":{"gain":1,"hase":0}"#, "hase"),
            (
                r#""perches":[{"kind":"roof","line":[],"nme":"ridge"}]"#,
                "nme",
            ),
        ] {
            let problem = read(wrong).unwrap_err().to_string();
            assert!(
                problem.contains(&format!("unknown field `{field}`")),
                "{problem}"
            );
        }
    }

    #[test]
    fn every_picture_fits_every_canvas() {
        // Rounding made some pictures a little too narrow for the canvas.
        let sides = || (100..2000).step_by(20).map(|side| side as f32);
        let sizes = Vec::from_iter(sides().flat_map(|wide| sides().map(move |high| wide / high)));
        let photos = [
            [1080, 1350],
            [3072, 4080],
            [4032, 3024],
            [3840, 2160],
            [4000, 6000],
            [5184, 3456],
        ];
        let photo = |[wide, high]: [i32; 2]| Stage {
            scenery: None,
            ratio: wide as f32 / high as f32,
            ..Stage::of(Scenery::Sea)
        };
        let own = Stage::sceneries().map(Stage::of);
        for stage in own.chain(photos.map(photo)) {
            for canvas in &sizes {
                for water in [0, 1] {
                    let needs = Needs {
                        water,
                        ..Needs::default()
                    };
                    let part = stage.part(needs, *canvas);
                    let is_in = part.left >= 0.0 && part.right <= 1.0 && part.left < part.right;
                    assert!(is_in, "{canvas}: {part:?}");
                }
            }
        }
    }

    #[test]
    fn the_habitat_chooses_the_stage() {
        let needs = |water, ground| Needs {
            water,
            ground,
            ..Needs::default()
        };
        let choose = |needs, habitat| {
            let stage = Stage::choose(needs, &[(habitat, 3)]);
            let why = stage.why(needs, &[(habitat, 3)], 5);
            assert_eq!(why.known, format!("Habitat of 3 birds: {habitat}"));
            assert!(why.text.unwrap().contains("because three of them are "));
            stage.scenery.unwrap()
        };
        assert_eq!(choose(needs(2, 1), Shore), Scenery::Sea);
        assert_eq!(choose(needs(3, 0), Wetland), Scenery::River);
        assert_eq!(choose(needs(0, 3), Forest), Scenery::Woods);
        assert_eq!(choose(needs(0, 0), OpenLand), Scenery::Sky);
        // Something to sit on is welcome, but not as important.
        let perched = Needs {
            perched: 3,
            ..Needs::default()
        };
        assert!(!Stage::choose(perched, &[]).perches.is_empty());
        assert_eq!(choose(perched, OpenLand), Scenery::Sky);
        // Nothing has to be known.
        let stage = Stage::choose(needs(2, 0), &[]);
        assert_eq!(stage.scenery, Some(Scenery::Dusk));
        let why = stage.why(needs(2, 0), &[], 2).text.unwrap();
        assert!(why.ends_with("because they are in the water in your photos."));
        assert!(Stage::choose(needs(0, 2), &[]).ground.is_some());
    }

    #[test]
    fn a_photo_can_be_a_stage() {
        let text = r#"{
            "ratio": 1.3333, "sky": 0.0, "water": [0.31, 0.615], "ground": null, "across": [0.1, 0.8], "horizon": -0.3,
            "habitats": ["wetland"], "birds": [[0.63, 0.35, 0.75, 0.57]]
        }"#;
        let stage: Stage = serde_json::from_str(text).unwrap();
        assert_eq!((stage.scenery, stage.horizon), (None, Some(-0.3)));
        assert_eq!(stage.birds, [[0.63, 0.35, 0.75, 0.57]]);
        let needs = Needs {
            water: 1,
            ..Needs::default()
        };
        // All of it is visible if the canvas has the same shape, and most of the water otherwise.
        assert!((stage.part(needs, stage.ratio).size().x - 1.0).abs() < 1e-3);
        let part = stage.part(needs, 0.6);
        assert!((part.top, part.bottom) == (0.0, 1.0) && part.left > 0.2 && part.right < 0.7);

        let only_sky = r#"{"ratio": 1.4, "sky": 1.0, "water": null, "ground": null}"#;
        let stage: Stage = serde_json::from_str(only_sky).unwrap();
        assert_eq!((stage.across, stage.horizon), ([0.0, 1.0], None));
    }
}
