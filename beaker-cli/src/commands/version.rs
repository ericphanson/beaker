//! `beaker version`

use std::process::ExitCode;

use anyhow::Result;
use beaker::models::{known, Choice};

use super::print_all;

pub fn run() -> Result<ExitCode> {
    let mut lines = vec![format!("beaker {}", env!("CARGO_PKG_VERSION"))];
    lines.extend(known().iter().map(|model| {
        let choice = Choice::from_env(model.role);
        let path = choice.path.map(|path| path.display().to_string());
        let name = path.or(choice.url).unwrap_or(model.name.into());
        format!("{:<8} {name}", model.role.name())
    }));
    lines.dedup(); // A custom cutout model replaces both of beaker's.
    lines.push(env!("CARGO_PKG_REPOSITORY").into());
    // Environment variables that change which models are used.
    for (name, value) in std::env::vars_os() {
        let name = name.to_string_lossy();
        if name.starts_with("BEAKER_") || name == "ONNX_MODEL_CACHE_DIR" {
            lines.push(format!("{name}={}", value.to_string_lossy()));
        }
    }
    print_all(&lines.join("\n"))
}
