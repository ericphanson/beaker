//! Where the sky, the water and the ground are in a picture: in those that come with beaker, or in somebody's own photo.

use beaker_collage::geometry::Rect;
use beaker_collage::pose::Habitat;
use beaker_collage::traits::Traits;
use beaker_collage::Scenery;
use serde::{Deserialize, Serialize};

use crate::reason::{Reason, Source};

/// A picture in which birds can move. Heights are fractions of the height of the upright picture from the top, and widths are
/// fractions of its width.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Stage {
    /// Which of the pictures of beaker it is. `None` is another photo.
    #[serde(skip)]
    pub scenery: Option<Scenery>,
    /// Its width divided by its height.
    pub ratio: f32,
    /// Where the sky ends: 0 if there is none, and 1 if there is nothing else.
    pub sky: f32,
    /// The far and the near edge of the water on which birds can swim.
    pub water: Option<[f32; 2]>,
    /// The same for the ground on which they can stand.
    pub ground: Option<[f32; 2]>,
    /// The left and the right end of the water and of the ground.
    #[serde(default = "whole")]
    pub across: [f32; 2],
    /// The height of the camera's eyes, which can be above the picture. Birds that are farther below it are nearer and larger.
    #[serde(default)]
    pub horizon: Option<f32>,
    /// The habitats that it looks like, the most similar one first.
    #[serde(default)]
    pub habitats: Vec<Habitat>,
    /// The left, top, right and bottom edge of each bird that is in the photo. They stay where they are.
    #[serde(default)]
    pub birds: Vec<[f32; 4]>,
    /// What is typical of the species of each of them, in the same order, so that the others get a suitable size. Empty if nobody
    /// knows their species.
    #[serde(default)]
    pub traits: Vec<Option<Traits>>,
    /// Something behind which birds can stand: its left and right end, and the height at which their feet are.
    #[serde(skip)]
    pub cover: Option<[f32; 3]>,
}

const fn whole() -> [f32; 2] {
    [0.0, 1.0]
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
];

impl From<&Known> for Stage {
    fn from(known: &Known) -> Self {
        let (scenery, ratio, sky, horizon, water, ground, habitats) = *known;
        Self {
            scenery: Some(scenery),
            ratio,
            sky,
            water,
            ground,
            across: whole(),
            horizon,
            habitats: habitats.to_vec(),
            birds: Vec::new(),
            traits: Vec::new(),
            cover: match scenery {
                // The grass on the ridge.
                Scenery::Dunes => Some([0.05, 0.97, 0.70]),
                _ => None,
            },
        }
    }
}

/// What a scene needs.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Needs {
    pub water: bool,
    pub ground: bool,
    /// Birds fly in it or sit on a wire.
    pub sky: bool,
}

impl Stage {
    pub fn of(scenery: Scenery) -> Self {
        let mut stages = STAGES.iter().filter(|(one, ..)| *one == scenery);
        stages.next().expect("every picture has a stage").into()
    }

    fn has(&self, needs: Needs) -> bool {
        self.water.is_some() >= needs.water && self.ground.is_some() >= needs.ground
    }

    /// The stage that suits the birds best, and why. `habitats` counts the birds from each habitat.
    pub fn choose(needs: Needs, habitats: &[(Habitat, usize)]) -> (Self, Reason) {
        let only_sky = !needs.water && !needs.ground;
        let score = |stage: &Stage| {
            let points = |(habitat, count): &(Habitat, usize)| {
                let place = stage.habitats.iter().position(|one| one == habitat);
                place.map_or(0.0, |place| *count as f32 / (1.0 + 0.4 * place as f32))
            };
            let suits = habitats.iter().map(points);
            let most = suits
                .clone()
                .enumerate()
                .filter(|(_, points)| *points > 0.0);
            let most = most.max_by(|(_, a), (_, b)| a.total_cmp(b));
            let suits = suits.sum::<f32>();
            // Birds in the air have more room if there is nothing else, and water without swimmers looks empty.
            let is_empty =
                stage.water.is_some() != needs.water || stage.ground.is_some() != needs.ground;
            let score = suits
                - if is_empty { 0.6 } else { 0.0 }
                - if only_sky && stage.sky < 0.8 {
                    1e3
                } else {
                    0.0
                };
            (score, most.map(|(k, _)| habitats[k]))
        };
        let (mut habitat, mut stage, mut most) = (None, Self::from(&STAGES[0]), f32::MIN);
        for one in STAGES.iter().map(Self::from).filter(|one| one.has(needs)) {
            let (score, suits) = score(&one);
            if score > most {
                (habitat, stage, most) = (suits, one, score);
            }
        }
        let known = match habitat {
            Some((habitat, 1)) => format!("Habitat of one bird: {habitat}"),
            Some((habitat, count)) => format!("Habitat of {count} birds: {habitat}"),
            None => "What the birds do in their photos".into(),
        };
        let name = stage.scenery.map_or("the first one", Scenery::name);
        let why = Reason::new(known, Source::Photo, format!("The picture is {name}"));
        (stage, why)
    }

    /// The part of the picture that a canvas with this ratio of its width to its height shows, in fractions of the picture. A
    /// picture of beaker is enlarged if birds swim or walk, so that there is enough room for them. As much as possible of
    /// somebody's own photo is shown.
    pub fn part(&self, needs: Needs, canvas: f32) -> Rect {
        /// The water and the ground cover at least this much of the canvas, unless the picture would become too coarse.
        const SURFACE: f32 = 0.42;
        const LEAST: f32 = 0.55;
        let least = if self.scenery.is_some() { LEAST } else { 1.0 };
        let most = (self.ratio / canvas).min(1.0);
        let used = [
            self.water.filter(|_| needs.water),
            self.ground.filter(|_| needs.ground),
        ];
        let used = used.into_iter().flatten();
        let ends = used.reduce(|a, b| [a[0].min(b[0]), a[1].max(b[1])]);
        let (high, bottom) = match ends {
            Some([far, near]) => {
                let high = ((near - far) / SURFACE).max(least * most).min(most);
                (high, near.max(high))
            }
            // The sky, with a narrow strip of what is below it.
            None => (most, (self.sky + 0.12).min(1.0).max(most)),
        };
        let wide = high * canvas / self.ratio;
        let x = match self.scenery {
            Some(scenery) => scenery.origin().focus[0],
            None => (self.across[0] + self.across[1]) / 2.0,
        };
        let left = (x - wide / 2.0).clamp(0.0, 1.0 - wide);
        Rect {
            left,
            top: bottom - high,
            right: left + wide,
            bottom,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_picture_has_a_stage_with_room() {
        for &scenery in Scenery::ALL {
            let stage = Stage::of(scenery);
            let picture = image::load_from_memory(scenery.file()).unwrap();
            let ratio = picture.width() as f32 / picture.height() as f32;
            assert!((stage.ratio - ratio).abs() < 0.001, "{scenery:?}: {ratio}");
            for [far, near] in [stage.water, stage.ground].into_iter().flatten() {
                assert!(stage.sky <= far && far < near && near <= 1.0, "{scenery:?}");
                assert!(stage.horizon.unwrap() < far, "{scenery:?}");
            }
            for canvas in [0.5, 0.8, 1.0, 1.5, 2.2] {
                let needs = Needs {
                    water: stage.water.is_some(),
                    ground: stage.ground.is_some(),
                    sky: true,
                };
                for needs in [needs, Needs::default()] {
                    let part = stage.part(needs, canvas);
                    assert!(part.left >= 0.0 && part.right <= 1.0001, "{part:?}");
                    assert!(part.top >= -0.0001 && part.bottom <= 1.0001, "{part:?}");
                    let ratio = part.size().x * stage.ratio / part.size().y;
                    assert!((ratio - canvas).abs() < 0.01, "{part:?}");
                }
            }
        }
    }

    #[test]
    fn the_habitat_chooses_the_stage() {
        let needs = |water, ground| Needs {
            water,
            ground,
            sky: true,
        };
        let choose = |needs, habitat| {
            let (stage, why) = Stage::choose(needs, &[(habitat, 3)]);
            assert!(why
                .known
                .contains(&format!("Habitat of 3 birds: {habitat}")));
            stage.scenery.unwrap()
        };
        assert_eq!(choose(needs(true, true), Shore), Scenery::Sea);
        assert_eq!(choose(needs(true, false), Wetland), Scenery::River);
        assert_eq!(choose(needs(false, true), Forest), Scenery::Woods);
        assert_eq!(choose(needs(false, false), OpenLand), Scenery::Sky);
        // Nothing has to be known.
        let (stage, why) = Stage::choose(needs(true, false), &[]);
        assert_eq!(stage.scenery, Some(Scenery::Dusk));
        assert!(!why.known.contains("Habitat"));
        assert!(Stage::choose(needs(false, true), &[]).0.ground.is_some());
    }

    #[test]
    fn a_photo_can_be_a_stage() {
        let text = r#"{
            "ratio": 1.3333, "sky": 0.0, "water": [0.31, 0.615], "ground": null, "across": [0.1, 0.8], "horizon": -0.3,
            "habitats": ["wetland"], "birds": [[0.63, 0.35, 0.75, 0.57]], "name": "reeds"
        }"#;
        let stage: Stage = serde_json::from_str(text).unwrap();
        assert_eq!((stage.scenery, stage.horizon), (None, Some(-0.3)));
        assert_eq!(stage.birds, [[0.63, 0.35, 0.75, 0.57]]);
        let needs = Needs {
            water: true,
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
