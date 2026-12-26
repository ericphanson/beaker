//! `beaker models`

use std::fmt::Write as _;
use std::process::ExitCode;

use anyhow::Result;

use super::print_all;
use crate::cli::Models;
use crate::models::{cache_dir, fetch, is_here, known, others};

pub fn run(args: &Models) -> Result<ExitCode> {
    let mut text = String::new();
    for model in known() {
        if args.download {
            fetch(model)?;
        }
        let state = if is_here(model) {
            "downloaded"
        } else {
            "not downloaded yet"
        };
        let megabytes = model.bytes as f64 / 1e6;
        let role = model.role.name();
        writeln!(
            text,
            "{role:<8} {:<34} {megabytes:>4.0} MB  {state}",
            model.name
        )?;
    }
    write!(text, "folder   {}", cache_dir()?.display())?;
    for (name, bytes) in others()? {
        let megabytes = bytes as f64 / 1e6;
        write!(
            text,
            "\nother    {name}, {megabytes:.0} MB, from an older beaker or --model-url"
        )?;
    }
    print_all(&text)
}
