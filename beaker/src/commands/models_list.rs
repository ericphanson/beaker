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
        if args.download && model.is_published() {
            fetch(model)?;
        }
        let state = if !model.is_published() {
            "not published yet"
        } else if is_here(model) {
            "downloaded"
        } else {
            "not downloaded yet"
        };
        let megabytes = model.bytes.div_ceil(1_000_000);
        let role = model.role.name();
        writeln!(
            text,
            "{role:<8} {:<34} {megabytes:>4} MB  {state}",
            model.name
        )?;
    }
    write!(text, "folder   {}", cache_dir()?.display())?;
    for (name, bytes) in others()? {
        let megabytes = bytes.div_ceil(1_000_000);
        write!(
            text,
            "\nother    {name}, {megabytes} MB, from an older beaker or --model-url"
        )?;
    }
    print_all(&text)
}
