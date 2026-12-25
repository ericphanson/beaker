//! `beaker models`

use std::process::ExitCode;

use anyhow::Result;

use crate::cli::Models;
use crate::models::{cache_dir, is_here, known, locate, Choice};

pub fn run(args: &Models) -> Result<ExitCode> {
    for model in known() {
        if args.download && !is_here(model) {
            locate(model.role, &Choice::default())?;
        }
        println!(
            "{:<8} {:<34} {:>4} MB  {}",
            model.role.name(),
            model.name,
            model.bytes.div_ceil(1_000_000),
            if is_here(model) {
                "downloaded"
            } else {
                "not downloaded yet"
            }
        );
    }
    println!("folder   {}", cache_dir()?.display());
    Ok(ExitCode::SUCCESS)
}
