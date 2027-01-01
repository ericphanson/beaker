//! `beaker pictures`

use std::process::ExitCode;

use anyhow::Result;
use beaker::animation::scene::Stage;
use beaker::collage::pose::Habitat;
use beaker::collage::{Credit, Decoration, Scenery};
use serde::Serialize;

use super::print_all;
use crate::cli::Pictures;

/// A picture in the output of `--json`.
#[derive(Serialize)]
struct Told {
    #[serde(flatten)]
    credit: Credit,
    group: &'static str,
    /// Of the birds that it suits.
    habitats: Vec<Habitat>,
    /// Where birds can move in it.
    #[serde(skip_serializing_if = "Option::is_none")]
    stage: Option<Stage>,
}

pub fn run(args: &Pictures) -> Result<ExitCode> {
    let backgrounds = Scenery::ALL.iter().map(|scenery| {
        let origin = scenery.origin();
        Told {
            credit: scenery.credit(),
            group: origin.group.name(),
            habitats: [origin.habitats, origin.suits].concat(),
            stage: origin.stage.is_some().then(|| Stage::of(*scenery)),
        }
    });
    let decorations = Decoration::ALL.iter().map(|decoration| {
        let origin = decoration.origin();
        Told {
            credit: decoration.credit(),
            group: origin.group.name(),
            habitats: origin.habitats.to_vec(),
            stage: None,
        }
    });
    let lines = backgrounds.chain(decorations).map(|told| {
        if args.json {
            return serde_json::to_string(&told);
        }
        let Told { credit, .. } = &told;
        let (role, name) = (credit.role.name(), &credit.name);
        let source = credit.source.as_deref().unwrap_or_default();
        Ok(format!("{role}  {name:<12} {credit}  {source}"))
    });
    print_all(&lines.collect::<Result<Vec<_>, _>>()?.join("\n"))
}
