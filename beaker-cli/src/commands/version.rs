//! `beaker version`

use std::process::ExitCode;

use anyhow::Result;
use beaker::models::known;

use super::print_all;

pub fn run() -> Result<ExitCode> {
    let mut lines = vec![format!("beaker {}", env!("CARGO_PKG_VERSION"))];
    let models = known().iter();
    lines.extend(models.map(|model| format!("{:<8} {}", model.role.name(), model.name)));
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
