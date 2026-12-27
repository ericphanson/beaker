//! One file per command, and the loop they share.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use chrono::NaiveDateTime;
use serde::Serialize;

use crate::cli::{cores, Cli, Command, General, ModelArgs, Photos};
use crate::models::{self, Role};
use crate::outputs::{check_is_there, Outputs};
use crate::photo::{self, Found, Photo, Source, Why};
use crate::pipeline::{self, Workers};
use crate::progress;
use crate::report::{count, save_section, Failure, Findings, Report, Run};
use crate::session::{Model, ModelRun};
use crate::watch::Watch;

pub mod collage;
pub mod cull;
pub mod cutout;
pub mod detect;
pub mod identify;
pub mod models_list;
pub mod quality;
pub mod version;

pub fn run(cli: &Cli) -> Result<ExitCode> {
    if let Some(threads) = cli.general.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()
            .context("cannot limit the number of threads")?;
    }
    match &cli.command {
        Command::Detect(args) => detect::run(args, &cli.general),
        Command::Cutout(args) => cutout::run(args, &cli.general),
        Command::Quality(args) => quality::run(args, &cli.general),
        Command::Cull(args) => cull::run(args, &cli.general),
        Command::Collage(args) => collage::run(args, &cli.general),
        Command::Identify(args) => identify::run(args, &cli.general),
        Command::Models(args) => models_list::run(args),
        Command::Version => version::run(),
    }
}

pub fn open(role: Role, args: &ModelArgs, general: &General) -> Result<Model> {
    let watch = progress::watch();
    let file = models::locate(role, &args.choice(role), &watch)?;
    Model::open(&file, general.session(), &watch)
}

/// The photos of a run, and where their results go.
pub struct Job<'a> {
    /// The command's name, which is also its section in the TOML files.
    pub name: &'static str,
    pub photos: &'a Photos,
    general: &'a General,
    pub sources: Vec<Source>,
    pub outputs: Outputs,
    /// Whether the run saves files. Then it goes on when nobody reads what it prints any more.
    pub saves: bool,
    failures: Vec<Failure>,
}

impl<'a> Job<'a> {
    pub fn new(name: &'static str, photos: &'a Photos, general: &'a General) -> Result<Self> {
        Self::with(find(photos)?, name, photos, general)
    }

    /// Tells which photos are missing, before any model is opened.
    pub fn with(
        found: Found,
        name: &'static str,
        photos: &'a Photos,
        general: &'a General,
    ) -> Result<Self> {
        if let Some(text) = left_out(&found.left_out) {
            log::warn!("{text}");
        }
        let failures: Vec<Failure> = found
            .problems
            .into_iter()
            .map(|(photo, error)| Failure {
                photo,
                error: format!("{error:#}"),
            })
            .collect();
        let job = Self {
            name,
            photos,
            general,
            outputs: Outputs::new(&found.photos, photos.output_dir.as_deref()),
            sources: found.photos,
            saves: photos.metadata,
            failures,
        };
        for failure in &job.failures {
            // If standard output is closed, the first photo will meet that too.
            let _ = job.tell_failure(failure);
        }
        ensure!(!job.sources.is_empty(), "there is no photo to handle");
        Ok(job)
    }

    /// Runs a command that says all about a photo as soon as it is done. `write` runs on several
    /// threads and returns the findings and the names of the files it saved.
    pub fn run<B: Send, F: Findings + 'static>(
        self,
        models: Vec<ModelRun>,
        infer: impl FnMut(&Photo) -> Result<B>,
        write: impl Fn(&Saver, &Photo, B) -> Result<F> + Sync,
    ) -> Result<ExitCode> {
        let run = Run::new(models);
        let mut failed = 0;
        let told = self.each(
            infer,
            |saver, photo, answer| {
                let report = saver.report(photo, write(saver, photo, answer)?);
                self.record(saver, &report, &run)?;
                Ok(report)
            },
            |source, result| match result {
                Ok(report) => self.tell(&report),
                Err(error) => {
                    failed += 1;
                    self.tell_failure(&Failure::new(source, &error))
                }
            },
        );
        self.finish(told, failed)
    }

    /// Reads every photo, gives it to `infer` one at a time and then to `write`, and hands the
    /// results to `done` in the order of the photos, until that fails.
    pub fn each<B: Send, C: Send + 'static>(
        &self,
        mut infer: impl FnMut(&Photo) -> Result<B>,
        write: impl Fn(&Saver, &Photo, B) -> Result<C> + Sync,
        mut done: impl FnMut(&Source, Result<C>) -> io::Result<()>,
    ) -> io::Result<()> {
        let mut stopped = Ok(());
        let stop = AtomicBool::new(false);
        let watch = Watch {
            stop: &stop,
            ..progress::watch()
        };
        progress::begin(self.sources.len());
        pipeline::run(
            self.sources.clone().into_iter(),
            workers(self.general.threads),
            &watch,
            |source| timed(source, "read", || photo::read(&source.path)),
            |source, photo| {
                let answer = timed(source, "looked at", || infer(&photo))?;
                Ok((photo, answer))
            },
            |source, (photo, answer)| {
                let saver = self.saver(source, photo.taken);
                timed(source, "finished", || write(&saver, &photo, answer))
            },
            |_, source, result| {
                if stopped.is_ok() {
                    stopped = done(&source, result);
                    stop.store(stopped.is_err(), Ordering::Relaxed);
                }
            },
        );
        progress::end();
        stopped
    }

    /// The exit code, once all is told and `failed` of the photos could not be handled.
    pub fn finish(&self, told: io::Result<()>, failed: usize) -> Result<ExitCode> {
        match told {
            Ok(()) => {}
            // The reader, such as `head`, has seen enough.
            Err(error) if error.kind() == io::ErrorKind::BrokenPipe => {}
            Err(error) => return Err(error).context("cannot write to standard output"),
        }
        let total = self.sources.len() + self.failures.len();
        let failed = failed + self.failures.len();
        if failed > 0 {
            log::warn!("{failed} of {} failed", count(total, "photo"));
        }
        let bad = failed > 0 && (failed == total || !self.photos.permissive);
        Ok(ExitCode::from(u8::from(bad)))
    }

    pub fn saver<'b>(&'b self, source: &'b Source, taken: Option<NaiveDateTime>) -> Saver<'b> {
        Saver {
            source,
            taken,
            outputs: &self.outputs,
        }
    }

    /// Writes the photo's TOML file, if asked for.
    pub fn record<F: Findings>(&self, saver: &Saver, report: &Report<F>, run: &Run) -> Result<()> {
        if self.photos.metadata {
            if self.photos.output_dir.is_none() {
                check_is_there(&saver.source.path)?;
            }
            let path = saver.path("", "beaker.toml");
            save_section(&path, &saver.source.path, self.name, report, run)?;
        }
        Ok(())
    }

    pub fn tell<F: Findings>(&self, report: &Report<F>) -> io::Result<()> {
        self.or_go_on(if self.photos.json {
            print_json(report)
        } else if self.general.verbosity.is_silent() {
            Ok(())
        } else {
            // A name can have a line break.
            let line = format!("{}: {}", report.photo, report.findings.line());
            print(&line.replace(char::is_control, "?"))
        })
    }

    pub fn tell_failure(&self, failure: &Failure) -> io::Result<()> {
        log::error!("{}: {}", failure.photo, failure.error);
        if self.photos.json {
            return self.or_go_on(print_json(failure));
        }
        Ok(())
    }

    /// A reader that has seen enough, such as `head`, ends only a run that is for the reader alone.
    fn or_go_on(&self, told: io::Result<()>) -> io::Result<()> {
        match told {
            Err(error) if self.saves && error.kind() == io::ErrorKind::BrokenPipe => Ok(()),
            told => told,
        }
    }
}

pub fn find(photos: &Photos) -> Result<Found> {
    let output_dir = photos.output_dir.as_deref();
    let start = Instant::now();
    let found = photo::find(
        &photos.photos,
        photos.recursive,
        output_dir,
        &progress::watch(),
    )?;
    let number = count(found.photos.len(), "photo");
    log::info!("Found {number} in {:.2} s", start.elapsed().as_secs_f64());
    Ok(found)
}

/// Takes a step with a photo, and tells how long it took.
fn timed<T>(source: &Source, step: &str, take: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let result = take();
    let seconds = start.elapsed().as_secs_f64();
    log::info!("{}: {step} in {seconds:.2} s", source.path.display());
    result
}

fn check_xmp(xmp: bool, photos: &Photos) -> Result<()> {
    ensure!(
        !xmp || photos.output_dir.is_none(),
        "--xmp writes beside each photo, because photo programs look nowhere else; leave out \
         --output-dir"
    );
    Ok(())
}

/// Which files a run leaves out, and what to do about it.
pub fn left_out(files: &BTreeMap<PathBuf, Why>) -> Option<String> {
    let unreadable = files.iter().filter(|(_, why)| **why == Why::Unreadable);
    let kinds: BTreeSet<String> = unreadable
        .filter_map(|(path, _)| Some(path.extension()?.to_string_lossy().to_uppercase()))
        .collect();
    let kinds: Vec<String> = kinds.into_iter().collect();
    let kinds = format!("{} file", kinds.join("/"));
    let parts: Vec<String> = [
        (
            Why::Made,
            "image",
            "that beaker made (to use one, name it without photos)",
        ),
        (Why::InResults, "image", "in the folder for results"),
        (
            Why::Unreadable,
            &kinds,
            "that beaker cannot read (export them as JPEG)",
        ),
        (Why::Twin, "file", "beside a JPEG of the same name"),
    ]
    .into_iter()
    .filter_map(|(reason, noun, which)| {
        let number = files.values().filter(|&&why| why == reason).count();
        (number > 0).then(|| format!("{} {which}", count(number, noun)))
    })
    .collect();
    (!parts.is_empty()).then(|| format!("Left out {}", parts.join(", ")))
}

/// Names the files made from one photo.
pub struct Saver<'a> {
    pub source: &'a Source,
    taken: Option<NaiveDateTime>,
    pub outputs: &'a Outputs,
}

impl Saver<'_> {
    pub fn path(&self, suffix: &str, extension: &str) -> PathBuf {
        self.outputs
            .path(self.source, self.taken, suffix, extension)
    }

    pub fn report<F>(&self, photo: &Photo, findings: F) -> Report<F> {
        Report {
            photo: self.source.path.to_string_lossy().into_owned(),
            width: photo.pixels.width(),
            height: photo.pixels.height(),
            taken: photo.taken,
            folder: self
                .outputs
                .folder(self.source)
                .to_string_lossy()
                .into_owned(),
            findings,
        }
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
fn print(line: &str) -> io::Result<()> {
    progress::suspend(|| {
        let mut out = io::stdout().lock();
        progress::wipe(&mut out)?;
        writeln!(out, "{line}")?;
        out.flush()
    })
}

/// Prints all that a command has to say.
fn print_all(text: &str) -> Result<ExitCode> {
    match print(text) {
        // The reader, such as `head`, has seen enough.
        Err(error) if error.kind() == io::ErrorKind::BrokenPipe => {}
        told => told.context("cannot write to standard output")?,
    }
    Ok(ExitCode::SUCCESS)
}

fn print_json(value: &impl Serialize) -> io::Result<()> {
    print(&serde_json::to_string(value)?)
}

pub fn workers(threads: Option<usize>) -> Workers {
    let each = (threads.unwrap_or_else(cores) / 3).clamp(1, 4);
    Workers {
        readers: each,
        writers: each,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use std::fs;

    #[test]
    fn no_folder_is_made_anew_for_a_photo_that_was_moved() {
        let folder = tempfile::tempdir().unwrap();
        let [day, moved] = ["day", "moved"].map(|name| folder.path().join(name));
        fs::create_dir(&day).unwrap();
        fs::write(day.join("a.jpg"), "").unwrap();
        let cli = Cli::parse_from(["beaker", "cull", "--metadata", day.to_str().unwrap()]);
        let Command::Cull(args) = &cli.command else {
            unreachable!()
        };
        let job = Job::new("cull", &args.photos, &cli.general).unwrap();
        let report = Report {
            photo: "a.jpg".into(),
            width: 4,
            height: 3,
            taken: None,
            folder: String::new(),
            findings: cull::Place {
                series: 1,
                rank: 1,
                of: 1,
                keep: false,
                lacks_detail: false,
                birds: 0,
                sharpness: None,
            },
        };
        let record = || {
            let saver = job.saver(&job.sources[0], None);
            job.record(&saver, &report, &Run::new(vec![]))
        };
        record().unwrap();
        fs::rename(&day, &moved).unwrap();
        let error = record().unwrap_err().to_string();
        assert!(error.contains("a.jpg is no longer there"), "{error}");
        assert!(!day.exists() && moved.join("a.beaker.toml").exists());
    }
}
