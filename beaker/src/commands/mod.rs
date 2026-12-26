//! One file per command, and the loop they share.

use std::cell::Cell;
use std::io::{self, IsTerminal, Write};
use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{ensure, Context, Error, Result};

use crate::cli::{Cli, Command, General, ModelArgs, Photos};
use crate::count;
use crate::models::{self, Role};
use crate::outputs::Outputs;
use crate::photo::{self, left_out, Found, Photo, Source};
use crate::pipeline::{self, Workers};
use crate::progress;
use crate::record::Record;
use crate::session::Model;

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
    Model::open(&models::locate(role, &args.choice())?, general.session())
}

/// The photos of a run, and where their results go.
pub struct Job<'a> {
    photos: &'a Photos,
    general: &'a General,
    items: Vec<Item>,
    pub outputs: Outputs,
    /// Whether the run saves files. Then it goes on when nobody reads what it prints any more.
    pub saves: bool,
    /// Photos and arguments, and how many of them failed.
    total: usize,
    failed: Cell<usize>,
}

struct Item {
    source: Source,
    record: Record,
}

impl pipeline::Item for Item {
    fn memory(&self) -> f64 {
        self.source.memory()
    }
}

impl<'a> Job<'a> {
    pub fn new(photos: &'a Photos, general: &'a General) -> Result<Self> {
        Self::with(find(photos), photos, general)
    }

    /// Tells which photos are missing, before any model is opened.
    pub fn with(found: Found, photos: &'a Photos, general: &'a General) -> Result<Self> {
        ensure!(
            !photos.json || !photos.output_dir.as_ref().is_some_and(|folder| folder.to_str().is_none()),
            "the name of the --output-dir is not Unicode, so --json cannot print it; choose another"
        );
        if let Some(text) = left_out(&found.left_out) {
            log::warn!("{text}");
        }
        let item = |source: Source| Item {
            record: Record::new(&source),
            source,
        };
        let job = Self {
            photos,
            general,
            outputs: Outputs::new(&found.photos, photos.output_dir.as_deref()),
            total: found.photos.len() + found.problems.len(),
            items: found.photos.into_iter().map(item).collect(),
            saves: false,
            failed: Cell::new(0),
        };
        for (photo, error) in found.problems {
            let record = Record {
                photo,
                ..Record::default()
            };
            // If standard output is closed, the first photo will meet that too.
            let _ = job.fail(&record, &error);
        }
        ensure!(!job.items.is_empty(), "there is no photo to handle");
        Ok(job)
    }

    /// Runs a command that says all about a photo as soon as it is done. `line` says it to a person,
    /// without the photo's name.
    pub fn run<B: Send>(
        &self,
        infer: impl FnMut(&Photo, &mut Record) -> Result<B>,
        write: impl Fn(&Source, &Photo, &mut Record, B) -> Result<()> + Sync,
        line: impl Fn(&Record) -> String,
    ) -> Result<ExitCode> {
        let told = self.each(infer, write, |_, record, ()| {
            self.tell(&record, &line(&record))
        });
        self.finish(told)
    }

    /// Reads every photo, gives it to `infer` one at a time and then to `write`, which runs on several
    /// threads, and hands the results to `done` in the order of the photos, until that fails. `infer`
    /// and `write` add what they find out to the photo's record.
    pub fn each<B: Send, C: Send>(
        &self,
        mut infer: impl FnMut(&Photo, &mut Record) -> Result<B>,
        write: impl Fn(&Source, &Photo, &mut Record, B) -> Result<C> + Sync,
        mut done: impl FnMut(&Source, Record, C) -> io::Result<()>,
    ) -> io::Result<()> {
        let bar = (self.items.len() > 1 && io::stderr().is_terminal())
            .then(|| progress::photos(self.items.len()));
        let mut stopped = Ok(());
        let cancel = AtomicBool::new(false);
        let json = self.photos.json;
        pipeline::run(
            &self.items,
            Workers::new(self.general.threads),
            &cancel,
            |item| {
                ensure!(
                    !json || item.source.path.to_str().is_some(),
                    "its path is not Unicode, which --json cannot print; rename it"
                );
                photo::read(&item.source.path)
            },
            |item, photo| {
                let mut record = item.record.clone();
                record.note(&photo);
                let seen = infer(&photo, &mut record)?;
                Ok((photo, record, seen))
            },
            |item, (photo, mut record, seen)| {
                let made = write(&item.source, &photo, &mut record, seen)?;
                Ok((record, made))
            },
            |_, item, result| {
                if stopped.is_ok() {
                    stopped = match result {
                        Ok((record, made)) => done(&item.source, record, made),
                        Err(error) => self.fail(&item.record, &error),
                    };
                    cancel.store(stopped.is_err(), Ordering::Relaxed);
                }
                if let Some(bar) = &bar {
                    bar.inc(1);
                }
            },
        );
        if let Some(bar) = bar {
            bar.finish_and_clear();
        }
        stopped
    }

    /// The exit code, once all is told.
    pub fn finish(&self, told: io::Result<()>) -> Result<ExitCode> {
        match told {
            Ok(()) => {}
            // The reader, such as `head`, has seen enough.
            Err(error) if error.kind() == io::ErrorKind::BrokenPipe => {}
            Err(error) => return Err(error).context("cannot write to standard output"),
        }
        let failed = self.failed.get();
        if failed > 0 {
            log::warn!("{failed} of {} failed", count(self.total, "photo"));
        }
        let bad = failed > 0 && (failed == self.total || !self.photos.permissive);
        Ok(ExitCode::from(u8::from(bad)))
    }

    /// Prints what is known about a photo, or `line` for a person.
    pub fn tell(&self, record: &Record, line: &str) -> io::Result<()> {
        if self.photos.json {
            return self.print(&record.line());
        }
        if self.general.verbosity.is_silent() {
            return Ok(());
        }
        // A name can have a line break.
        let line = format!("{}: {line}", record.photo);
        self.print(&(line.replace(char::is_control, "?") + "\n"))
    }

    /// Tells what went wrong with a photo.
    pub fn fail(&self, record: &Record, error: &Error) -> io::Result<()> {
        self.failed.set(self.failed.get() + 1);
        log::error!("{}: {error:#}", record.photo);
        if self.photos.json {
            return self.print(&record.failed(error).line());
        }
        Ok(())
    }

    /// A reader that has seen enough, such as `head`, ends only a run that is for the reader alone.
    fn print(&self, text: &str) -> io::Result<()> {
        match print(text) {
            Err(error) if self.saves && error.kind() == io::ErrorKind::BrokenPipe => Ok(()),
            told => told,
        }
    }
}

pub fn find(photos: &Photos) -> Found {
    let output_dir = photos.output_dir.as_deref();
    photo::find(&photos.photos, photos.recursive, output_dir)
}

fn check_xmp(xmp: bool, photos: &Photos) -> Result<()> {
    ensure!(
        !xmp || photos.output_dir.is_none(),
        "--xmp writes beside each photo, because photo programs look nowhere else; leave out \
         --output-dir"
    );
    Ok(())
}

/// A file as it is named in what is printed.
fn name_of(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

/// Prints whole lines above the progress bar. Flushed, so that a reader sees each photo as it is done.
fn print(lines: &str) -> io::Result<()> {
    progress::global_mp().suspend(|| {
        let mut out = io::stdout().lock();
        out.write_all(lines.as_bytes())?;
        out.flush()
    })
}

/// Prints all that a command has to say.
fn print_all(text: &str) -> Result<ExitCode> {
    match print(&format!("{text}\n")) {
        // The reader, such as `head`, has seen enough.
        Err(error) if error.kind() == io::ErrorKind::BrokenPipe => {}
        told => told.context("cannot write to standard output")?,
    }
    Ok(ExitCode::SUCCESS)
}
