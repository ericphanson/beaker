//! Where the sky, the water and the ground are in the examples. They were found in the folder of the examples with
//! `cargo run --profile fast -p beaker --example stages -- --birds *.webp |
//! jq -c 'map({(.name): del(.name, .birds, .ratio)}) | add | walk(if type == "number" then . * 1e5 | round / 1e5 else . end)'`.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use beaker::animation::scene::Stage;

use crate::work::cuts::Survey;

pub fn of(survey: &Survey) -> Option<Stage> {
    static ALL: LazyLock<BTreeMap<String, Stage>> = LazyLock::new(|| {
        let text = include_str!("../../examples/stages.json");
        serde_json::from_str(text).expect("the file is part of beaker")
    });
    let stage = ALL.get(survey.path.file_stem()?.to_str()?)?.clone();
    Some(Stage {
        ratio: survey.ratio,
        birds: survey.birds.clone(),
        ..stage
    })
}
