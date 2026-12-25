use std::process::ExitCode;

use beaker::cli::Cli;
use beaker::color_utils;
use beaker::commands;
use beaker::progress::global_mp;
use clap::Parser;

fn main() -> ExitCode {
    let cli = Cli::parse();
    color_utils::init_color_config(cli.common.no_color);
    start_log(&cli);
    match commands::run(&cli) {
        Ok(code) => code,
        Err(error) => {
            log::error!("{error:#}");
            ExitCode::FAILURE
        }
    }
}

/// Messages go to standard error, above the progress bar. `RUST_LOG` decides unless `-v` or `-q` is
/// given.
fn start_log(cli: &Cli) {
    let mut builder = env_logger::Builder::new();
    match std::env::var("RUST_LOG") {
        Ok(filter) if !cli.common.verbosity.is_present() => builder.parse_filters(&filter),
        _ => builder.filter_level(cli.common.verbosity.log_level_filter()),
    };
    let logger = builder
        .format(|out, record| {
            use std::io::Write;
            let text = record.args();
            match record.level() {
                log::Level::Error => {
                    writeln!(out, "{} {text}", color_utils::colors::error_level("error:"))
                }
                log::Level::Warn => writeln!(
                    out,
                    "{} {text}",
                    color_utils::colors::warning_level("warning:")
                ),
                _ => writeln!(out, "{text}"),
            }
        })
        .build();
    let level = logger.filter();
    if indicatif_log_bridge::LogWrapper::new((*global_mp()).clone(), logger)
        .try_init()
        .is_ok()
    {
        log::set_max_level(level);
    }
}
