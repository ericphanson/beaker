use std::io::Write;
use std::process::ExitCode;

use beaker::cli::Cli;
use beaker::commands;
use beaker::progress;
use clap::Parser;
use env_logger::WriteStyle;
use log::{Level, LevelFilter};

fn main() -> ExitCode {
    let cli = Cli::parse();
    start_log(&cli);
    let done = commands::run(&cli);
    progress::end();
    match done {
        Ok(code) => code,
        Err(error) => {
            log::error!("{error:#}");
            ExitCode::FAILURE
        }
    }
}

/// Messages go to standard error, above the line of progress. `RUST_LOG` decides unless `-v` or `-q`
/// is given.
fn start_log(cli: &Cli) {
    if cli.general.verbosity.log_level_filter() < LevelFilter::Warn {
        progress::hide();
    }
    let mut builder = env_logger::Builder::new();
    match std::env::var("RUST_LOG") {
        Ok(filter) if !cli.general.verbosity.is_present() => builder.parse_filters(&filter),
        _ => builder.filter_level(cli.general.verbosity.log_level_filter()),
    };
    if cli.general.no_color {
        builder.write_style(WriteStyle::Never);
    }
    let logger = builder
        .format(|out, record| {
            let text = record.args();
            let name = match record.level() {
                Level::Error => "error: ",
                Level::Warn => "warning: ",
                _ => "",
            };
            let style = out.default_level_style(record.level());
            progress::wipe(&mut std::io::stderr())?;
            writeln!(out, "{style}{name}{style:#}{text}")
        })
        .build();
    let level = logger.filter();
    if indicatif_log_bridge::LogWrapper::new(progress::global_mp(), logger)
        .try_init()
        .is_ok()
    {
        log::set_max_level(level);
    }
}
