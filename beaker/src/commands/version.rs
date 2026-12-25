//! `beaker version`

use std::process::ExitCode;

use anyhow::Result;

use crate::models::known;

pub fn run() -> Result<ExitCode> {
    println!("beaker {}", env!("CARGO_PKG_VERSION"));
    for model in known() {
        println!("{:<8} {}", model.role.name(), model.name);
    }
    println!("{}", env!("CARGO_PKG_REPOSITORY"));
    // What else decides which models run.
    for (name, value) in std::env::vars_os() {
        let name = name.to_string_lossy();
        if name.starts_with("BEAKER_") || name == "ONNX_MODEL_CACHE_DIR" {
            println!("{name}={}", value.to_string_lossy());
        }
    }
    Ok(ExitCode::SUCCESS)
}
