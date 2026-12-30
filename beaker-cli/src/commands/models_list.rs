//! `beaker models`

use std::fmt::Write as _;
use std::process::ExitCode;

use anyhow::Result;
use beaker::models::{fetch, is_here, known, others, Choice, Role, ANY_SUBJECT};

use super::print_all;
use crate::cli::Models;
use crate::progress;

pub fn run(args: &Models) -> Result<ExitCode> {
    // All models are stored in the same directory.
    let choice = Choice::from_env(Role::Detect);
    let folder = choice.folder()?;
    let mut text = String::new();
    for model in known() {
        if args.download {
            fetch(model, &Choice::from_env(model.role), &progress::watch())?;
        }
        let state = if is_here(model, &choice) {
            "downloaded"
        } else {
            "not downloaded yet"
        };
        let use_for = match model.name == ANY_SUBJECT.name {
            true => ", for cutout --any-subject",
            false => "",
        };
        let megabytes = model.bytes as f64 / 1e6;
        let role = model.role.name();
        writeln!(
            text,
            "{role:<8} {:<34} {megabytes:>4.0} MB  {state}{use_for}",
            model.name
        )?;
    }
    write!(text, "cache    {}", folder.display())?;
    for (name, bytes) in others(&folder)? {
        let megabytes = bytes as f64 / 1e6;
        write!(
            text,
            "\nunused   {name}, {megabytes:.0} MB (from an older version of beaker or --model-url, can be deleted)"
        )?;
    }
    print_all(&text)
}
