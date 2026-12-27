use std::io::Write;
use std::process::ExitCode;
use std::{env, io};

use beaker_cli::cli::{self, Cli};
use beaker_cli::{commands, progress};
use env_logger::WriteStyle;
use log::{Level, LevelFilter};

fn main() -> ExitCode {
    let cli = cli::parse(env::args_os().collect(), is_fed()).unwrap_or_else(|error| error.exit());
    start_log(&cli);
    let done = commands::run(&cli).map_err(|error| error.downcast::<clap::Error>());
    progress::end();
    match done {
        Ok(code) => code,
        Err(Ok(error)) => error.exit(),
        Err(Err(error)) => {
            log::error!("{}", commands::explain(&error));
            ExitCode::FAILURE
        }
    }
}

/// Whether something was put into standard input: not the keyboard, and not nothing, as in a job that
/// runs by itself.
#[cfg(unix)]
fn is_fed() -> bool {
    use std::os::fd::AsFd;
    use std::os::unix::fs::FileTypeExt;
    let input = io::stdin().as_fd().try_clone_to_owned();
    let input = input.and_then(|input| std::fs::File::from(input).metadata());
    input.is_ok_and(|input| {
        let kind = input.file_type();
        kind.is_fifo() || kind.is_socket() || kind.is_file()
    })
}

#[cfg(not(unix))]
fn is_fed() -> bool {
    !io::IsTerminal::is_terminal(&io::stdin())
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
            progress::wipe(&mut io::stderr())?;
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
