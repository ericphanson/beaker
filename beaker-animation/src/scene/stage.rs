//! Where the sky, the water and the ground are in the pictures that come with beaker.

use beaker_collage::geometry::Rect;
use beaker_collage::pose::Habitat;
use beaker_collage::Scenery;

/// A picture in which birds can move. Heights are fractions of the height of the picture, from the top.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stage {
    pub scenery: Scenery,
    /// Its width divided by its height.
    pub ratio: f32,
    /// Where the sky ends. A picture without a horizon is all sky.
    pub sky: f32,
    /// The far and the near edge of the water on which birds can swim.
    pub water: Option<[f32; 2]>,
    /// The same for the ground on which they can walk.
    pub ground: Option<[f32; 2]>,
    /// Something behind which birds can stand: its left and right end, and the height at which their feet are.
    pub cover: Option<[f32; 3]>,
    /// The habitats that it looks like, the most similar one first.
    habitats: &'static [Habitat],
}

use Habitat::{Forest, OpenLand, OpenWater, RockOrSnow, Shore, TownOrGarden, Wetland};

/// The first one of several that suit equally well is used most.
#[rustfmt::skip]
const STAGES: &[Stage] = &[
    stage(Scenery::Sea,       1.265, 0.80, Some([0.815, 0.93]), Some([0.94, 1.0]), &[Shore, OpenWater]),
    stage(Scenery::Dusk,      1.400, 0.62, Some([0.66, 1.0]),   None,              &[OpenWater, Wetland, Shore]),
    stage(Scenery::Sunset,    1.499, 0.72, Some([0.74, 1.0]),   None,              &[OpenWater]),
    stage(Scenery::River,     1.512, 0.50, Some([0.78, 1.0]),   None,              &[Wetland, TownOrGarden, OpenWater]),
    stage(Scenery::Waves,     1.550, 0.40, Some([0.44, 0.84]),  Some([0.88, 1.0]), &[Shore, Wetland]),
    stage(Scenery::Night,     1.775, 0.32, Some([0.36, 0.84]),  None,              &[OpenWater]),
    stage(Scenery::Dunes,     0.941, 0.66, None,                Some([0.78, 1.0]), &[Shore, OpenLand]),
    stage(Scenery::Mountains, 1.595, 0.55, None,                Some([0.72, 1.0]), &[RockOrSnow, OpenLand]),
    stage(Scenery::Woods,     0.861, 0.72, None,                Some([0.88, 1.0]), &[Forest, TownOrGarden]),
    stage(Scenery::Grasses,   1.536, 1.00, None,                None,              &[Wetland, OpenLand]),
    stage(Scenery::Sky,       1.604, 1.00, None,                None,              &[OpenLand, Shore, OpenWater]),
    stage(Scenery::Clouds,    1.440, 0.82, None,                None,              &[OpenLand, OpenWater]),
];

const fn stage(
    scenery: Scenery,
    ratio: f32,
    sky: f32,
    water: Option<[f32; 2]>,
    ground: Option<[f32; 2]>,
    habitats: &'static [Habitat],
) -> Stage {
    Stage {
        scenery,
        ratio,
        sky,
        water,
        ground,
        cover: match scenery {
            // The grass on the ridge.
            Scenery::Dunes => Some([0.05, 0.97, 0.70]),
            _ => None,
        },
        habitats,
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
        let mut stages = STAGES.iter().filter(|stage| stage.scenery == scenery);
        *stages.next().expect("every picture has a stage")
    }

    fn has(&self, needs: Needs) -> bool {
        self.water.is_some() >= needs.water && self.ground.is_some() >= needs.ground
    }

    /// The stage that suits the birds best. `habitats` counts the birds from each habitat.
    pub fn choose(needs: Needs, habitats: &[(Habitat, usize)]) -> Self {
        let only_sky = !needs.water && !needs.ground;
        let score = |stage: &Stage| {
            let points = |(habitat, count): &(Habitat, usize)| {
                let place = stage.habitats.iter().position(|one| one == habitat);
                place.map_or(0.0, |place| *count as f32 / (1.0 + 0.4 * place as f32))
            };
            let suits = habitats.iter().map(points).sum::<f32>();
            // Birds in the air have more room if there is nothing else, and water without swimmers looks empty.
            let is_empty =
                stage.water.is_some() != needs.water || stage.ground.is_some() != needs.ground;
            suits
                - if is_empty { 0.6 } else { 0.0 }
                - if only_sky && stage.sky < 0.8 {
                    1e3
                } else {
                    0.0
                }
        };
        let mut best = None;
        for stage in STAGES.iter().filter(|stage| stage.has(needs)) {
            let score = score(stage);
            if best.is_none_or(|(most, _)| score > most) {
                best = Some((score, *stage));
            }
        }
        best.map_or(STAGES[0], |(_, stage)| stage)
    }

    /// The part of the picture that a canvas with this ratio of its width to its height shows, in fractions of the
    /// picture. If birds swim or walk, there is enough room for them.
    pub fn part(&self, needs: Needs, canvas: f32) -> Rect {
        /// The water and the ground cover at least this much of the canvas, unless the picture would become too coarse.
        const SURFACE: f32 = 0.42;
        const LEAST: f32 = 0.55;
        let most = (self.ratio / canvas).min(1.0);
        let used = [
            self.water.filter(|_| needs.water),
            self.ground.filter(|_| needs.ground),
        ];
        let used = used.into_iter().flatten();
        let ends = used.reduce(|a, b| [a[0].min(b[0]), a[1].max(b[1])]);
        let (high, bottom) = match ends {
            Some([far, near]) => {
                let high = ((near - far) / SURFACE).max(LEAST * most).min(most);
                (high, near.max(high))
            }
            // The sky, with a narrow strip of what is below it.
            None => (most, (self.sky + 0.12).min(1.0).max(most)),
        };
        let wide = high * canvas / self.ratio;
        let [x, _] = self.scenery.origin().focus;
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
        let choose = |needs, habitat| Stage::choose(needs, &[(habitat, 3)]).scenery;
        assert_eq!(choose(needs(true, true), Shore), Scenery::Sea);
        assert_eq!(choose(needs(true, false), Wetland), Scenery::River);
        assert_eq!(choose(needs(false, true), Forest), Scenery::Woods);
        assert_eq!(choose(needs(false, false), OpenLand), Scenery::Sky);
        assert_eq!(
            Stage::choose(needs(true, false), &[]).scenery,
            Scenery::Dusk
        );
        // Nothing has to be known.
        assert!(Stage::choose(needs(false, true), &[]).ground.is_some());
    }
}
