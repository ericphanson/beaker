//! `beaker version`

use std::process::ExitCode;

use anyhow::Result;

use crate::models::{known, ENVIRONMENT};

pub fn run() -> Result<ExitCode> {
    println!("beaker {}", env!("CARGO_PKG_VERSION"));
    for model in known() {
        println!("{:<8} {}", model.role.name(), model.name);
    }
    println!("{}", env!("CARGO_PKG_REPOSITORY"));
    for name in ENVIRONMENT {
        if let Some(value) = std::env::var_os(name) {
            println!("{name}={}", value.to_string_lossy());
        }
    }
    Ok(ExitCode::SUCCESS)
}
