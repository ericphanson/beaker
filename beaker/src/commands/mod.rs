//! One file per command, and the loop they share.

use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::AtomicBool;

use anyhow::{bail, Context, Result};
use serde::Serialize;

use crate::cli::{Cli, Command, Common, ModelArgs};
use crate::models::{self, Role};
use crate::outputs::Outputs;
use crate::photo::{self, Photo, Source};
use crate::pipeline::{self, Workers};
use crate::progress;
use crate::report::{count, save_section, Failure, Findings, Report, Run};
use crate::session::Model;

pub mod cutout;
pub mod detect;
pub mod models_list;
pub mod quality;
pub mod version;

pub fn run(cli: &Cli) -> Result<ExitCode> {
    if let Some(threads) = cli.common.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads.into())
            .build_global()
            .context("cannot limit the number of threads")?;
    }
    match &cli.command {
        Command::Detect(args) => detect::run(args, &cli.common),
        Command::Cutout(args) => cutout::run(args, &cli.common),
        Command::Quality(args) => quality::run(args, &cli.common),
        Command::Cull(_) => bail!("not built yet"),
        Command::Models(args) => models_list::run(args),
        Command::Version => version::run(),
    }
}

pub fn open(role: Role, args: &ModelArgs, common: &Common) -> Result<Model> {
    Model::open(&models::locate(role, &args.choice())?, common.session())
}

/// The photos of a run, and where their results go.
pub struct Job<'a> {
    /// The command's name, which is also its section in the TOML files.
    pub name: &'static str,
    pub common: &'a Common,
    pub sources: Vec<Source>,
    pub outputs: Outputs,
    failures: Vec<Failure>,
}

impl<'a> Job<'a> {
    pub fn new(name: &'static str, photos: &[String], common: &'a Common) -> Result<Self> {
        let output_dir = common.output_dir.as_deref();
        let found = photo::find(photos, common.recursive, output_dir);
        if found.own_outputs > 0 {
            log::warn!(
                "Left out {} that beaker made; name a file to use it anyway",
                count(found.own_outputs, "image")
            );
        }
        let failures: Vec<Failure> = found
            .problems
            .into_iter()
            .map(|(photo, error)| Failure {
                photo,
                error: format!("{error:#}"),
            })
            .collect();
        Ok(Self {
            name,
            common,
            outputs: Outputs::new(&found.photos, output_dir),
            sources: found.photos,
            failures,
        })
    }

    /// Reads every photo, gives it to `infer` one at a time and then to `write`, and reports.
    /// `write` runs on several threads and returns the findings and the files it saved.
    pub fn run<B: Send, F: Findings>(
        self,
        models: Vec<crate::session::ModelRun>,
        mut infer: impl FnMut(&Photo) -> Result<B>,
        write: impl Fn(&Saver, &Photo, B) -> Result<F> + Sync,
    ) -> Result<ExitCode> {
        let run = Run::new(models);
        let total = self.sources.len() + self.failures.len();
        let mut failed = self.failures.len();
        for failure in &self.failures {
            self.tell_failure(failure)?;
        }
        let bar = (self.sources.len() > 1 && std::io::stderr().is_terminal())
            .then(|| progress::photos(self.sources.len()));
        let mut broken_pipe = None;
        let cancel = AtomicBool::new(false);
        pipeline::run(
            &self.sources,
            workers(self.common.threads),
            &cancel,
            |source| photo::read(&source.path),
            |_, photo| infer(&photo).map(|answer| (photo, answer)),
            |source, (photo, answer)| {
                let saver = Saver {
                    source,
                    outputs: &self.outputs,
                };
                let findings = write(&saver, &photo, answer)?;
                let folder = saver.path("", "x").parent().map(Path::to_path_buf);
                let report = Report {
                    photo: source.path.clone(),
                    width: photo.pixels.width(),
                    height: photo.pixels.height(),
                    taken: photo.taken,
                    folder,
                    findings,
                };
                if self.common.metadata {
                    save_section(&saver.path("", "beaker.toml"), self.name, &report, &run)?;
                }
                Ok(report)
            },
            |_, source, result| {
                let told = match result {
                    Ok(report) => self.tell(&report),
                    Err(error) => {
                        failed += 1;
                        self.tell_failure(&Failure {
                            photo: source.path.display().to_string(),
                            error: format!("{error:#}"),
                        })
                    }
                };
                if let Err(error) = told {
                    cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                    broken_pipe.get_or_insert(error);
                }
                if let Some(bar) = &bar {
                    bar.inc(1);
                }
            },
        );
        if let Some(bar) = bar {
            bar.finish_and_clear();
        }
        match broken_pipe {
            // The reader, such as `head`, has seen enough.
            Some(error) if error.kind() == std::io::ErrorKind::BrokenPipe => {
                return Ok(ExitCode::SUCCESS)
            }
            Some(error) => return Err(error).context("cannot write to standard output"),
            None => {}
        }
        if failed > 0 {
            log::warn!("{failed} of {} failed", count(total, "photo"));
        }
        let bad = failed > 0 && (failed == total || !self.common.permissive);
        Ok(ExitCode::from(u8::from(bad)))
    }

    fn tell<F: Findings>(&self, report: &Report<F>) -> std::io::Result<()> {
        if self.common.json {
            print_json(report)
        } else if self.common.verbosity.is_silent() {
            Ok(())
        } else {
            print(&format!(
                "{}: {}",
                report.photo.display(),
                report.findings.line()
            ))
        }
    }

    fn tell_failure(&self, failure: &Failure) -> std::io::Result<()> {
        log::error!("{}: {}", failure.photo, failure.error);
        if self.common.json {
            print_json(failure)?;
        }
        Ok(())
    }
}

/// Names the files made from one photo.
pub struct Saver<'a> {
    source: &'a Source,
    outputs: &'a Outputs,
}

impl Saver<'_> {
    pub fn path(&self, suffix: &str, extension: &str) -> PathBuf {
        self.outputs.path(self.source, suffix, extension)
    }
}

/// The name under which a saved file appears in the results.
pub fn name_of(path: &Path) -> String {
    path.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

/// Prints one line above the progress bar. Flushed, so that a reader sees each photo as it is done.
fn print(line: &str) -> std::io::Result<()> {
    progress::global_mp().suspend(|| {
        let mut out = std::io::stdout().lock();
        writeln!(out, "{line}")?;
        out.flush()
    })
}

fn print_json(value: &impl Serialize) -> std::io::Result<()> {
    print(&serde_json::to_string(value)?)
}

fn workers(threads: Option<u16>) -> Workers {
    let threads = threads.map_or_else(
        || std::thread::available_parallelism().map_or(1, usize::from),
        usize::from,
    );
    let each = (threads / 3).clamp(1, 4);
    Workers {
        readers: each,
        writers: each,
    }
}
