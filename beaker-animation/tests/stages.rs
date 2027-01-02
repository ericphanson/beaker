//! The stages in photos are those of `models/detector/training/stages/stages.py`, where the rules were tested.
//!
//! `stages.png` has no photos, but what the model saw in 40 x 40 cells of each of these photos on iNaturalist
//! (`https://www.inaturalist.org/photos/NUMBER`): 13336179 by Lera Miles, 236323205 by María Zeta, 249506478 by Anne Parker,
//! 563452467 by Cole Wolf, 589675833 by Jason Alexander and 744338954 by Brad McLeod, all CC BY, and 29466701 and 47060851, both
//! CC0.

use beaker_animation::scene::{Stage, CELLS};
use serde::Deserialize;

#[derive(Deserialize)]
struct Expected {
    sky: f32,
    water: Option<[f32; 2]>,
    ground: Option<[f32; 2]>,
    across: [f32; 2],
    horizon: Option<f32>,
    birds: Vec<[f32; 4]>,
}

/// What the model saw in some photos, and what the original finds in it (`models/detector/training/stages/examples.py`).
#[test]
fn the_bands_of_photos_are_those_of_the_original() {
    let all: Vec<Expected> = serde_json::from_str(include_str!("stages.json")).unwrap();
    let cells = image::load_from_memory(include_bytes!("stages.png")).unwrap();
    let cells = cells.into_luma8();
    for (k, expected) in all.into_iter().enumerate() {
        let odds = |kind: usize, cell: usize| {
            let (row, column) = (cell / CELLS, cell % CELLS);
            let [x, y] = [kind * CELLS + column, k * CELLS + row].map(|at| at as u32);
            let logit = (f32::from(cells.get_pixel(x, y)[0]) - 128.0) / 16.0;
            libm::expf(logit)
        };
        let chance = |k: usize| {
            let (kind, cell) = (k / CELLS.pow(2), k % CELLS.pow(2));
            odds(kind, cell) / (0..4).map(|kind| odds(kind, cell)).sum::<f32>()
        };
        let chances = Vec::from_iter((0..4 * CELLS.pow(2)).map(chance));
        let stage = Stage::of_photo(&chances, 1.5, expected.birds);
        let edges = |band: Option<[f32; 2]>| band.map(|band| band.map(f64::from));
        assert_eq!(edges(stage.water), edges(expected.water), "water of {k}");
        assert_eq!(edges(stage.ground), edges(expected.ground), "ground of {k}");
        assert_eq!((stage.sky, stage.across), (expected.sky, expected.across));
        let [horizon, right] = [stage.horizon, expected.horizon].map(|at| at.unwrap_or(9.0));
        assert!((horizon - right).abs() < 1e-5, "{horizon} is not {right}");
    }
}
