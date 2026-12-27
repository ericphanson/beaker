//! One file per command, and the loop they share.

use std::cell::Cell;
use std::io::{self, Write};
use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::{ensure, Context, Error, Result};
use clap::error::ErrorKind;

use crate::cli::{Cli, Command, General, ModelArgs, Photos, Search};
use crate::count;
use crate::detector::{self, Detector};
use crate::models::{self, Role};
use crate::outputs::Outputs;
use crate::photo::{self, left_out, name_of, Found, Photo, Source};
use crate::pipeline::{self, Workers};
use crate::progress;
use crate::record::Record;
use crate::session::Model;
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
    let done = match &cli.command {
        Command::Detect(args) => detect::run(args, &cli.general),
        Command::Cutout(args) => cutout::run(args, &cli.general),
        Command::Quality(args) => quality::run(args, &cli.general),
        Command::Cull(args) => cull::run(args, &cli.general),
        Command::Collage(args) => collage::run(args, &cli.general),
        Command::Identify(args) => identify::run(args, &cli.general),
        Command::Models(args) => models_list::run(args),
        Command::Version => version::run(),
    };
    match done {
        // The command before this one in a pipe found none.
        Err(error) if error.downcast_ref() == Some(&NO_PHOTOS) => {
            log::warn!("{NO_PHOTOS}");
            let is_promised = matches!(cli.command, Command::Collage(_));
            Ok(ExitCode::from(u8::from(is_promised)))
        }
        done => done,
    }
}

const NO_PHOTOS: &str = "no photos came in";

pub fn open(role: Role, args: &ModelArgs, general: &General) -> Result<Model> {
    let watch = progress::watch();
    let file = models::locate(role, &args.choice(role), &watch)?;
    Model::open(&file, general.session(), &watch)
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
    /// How many had failed before they came here.
    failed_earlier: usize,
}

#[derive(Clone)]
struct Item {
    source: Source,
    record: Record,
    /// Whether the command needs more than the record.
    opens: bool,
}

impl pipeline::Item for Item {
    fn memory(&self) -> Result<f64> {
        if self.opens {
            self.source.memory()
        } else {
            Ok(0.0)
        }
    }
}

impl<'a> Job<'a> {
    /// Tells which photos are missing, before any model is opened. `plan` clears what the command finds
    /// out anew from the record of a photo, and says whether it must open the photo for that.
    pub fn new(
        mut found: Found,
        photos: &'a Photos,
        general: &'a General,
        plan: impl Fn(&mut Record) -> bool,
    ) -> Result<Self> {
        if found.photos.is_empty() && found.problems.is_empty() && found.left_out.is_empty() {
            return Err(Error::msg(NO_PHOTOS));
        }
        ensure!(
            !photos.json || !photos.output_dir.as_ref().is_some_and(|folder| folder.to_str().is_none()),
            "the name of the --output-dir is not Unicode, so --json cannot print it; choose another"
        );
        if let Some(text) = left_out(&found.left_out) {
            log::warn!("{text}");
        }
        let item = |source: Source| {
            let known = found.known.remove(&source.path);
            let mut record = known.unwrap_or_else(|| Record::new(&source));
            Item {
                opens: plan(&mut record) && record.error.is_none(),
                record,
                source,
            }
        };
        let mut job = Self {
            photos,
            general,
            outputs: Outputs::new(&found.photos, photos.output_dir.as_deref()),
            total: found.photos.len() + found.problems.len(),
            items: found.photos.into_iter().map(item).collect(),
            saves: false,
            failed: Cell::new(0),
            failed_earlier: 0,
        };
        let failed = |item: &&Item| item.record.error.is_some();
        job.failed_earlier = job.items.iter().filter(failed).count();
        for (photo, error) in found.problems {
            let known = found.known.remove(Path::new(&photo));
            let mut record = known.unwrap_or_else(|| Record {
                photo,
                ..Record::default()
            });
            plan(&mut record);
            // If standard output is closed, the first photo will meet that too.
            let _ = match &record.error {
                Some(earlier) => {
                    job.failed_earlier += 1;
                    job.pass_on(&record, earlier)
                }
                None => job.fail(&record, &error),
            };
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

    /// Reads every photo that must be opened, gives it to `infer` one at a time and then to `write`,
    /// which runs on several threads. Hands all to `done` in the order of the photos, until that fails.
    /// `infer` and `write` add what they find out to the photo's record.
    pub fn each<B: Send, C: Send + Default + 'static>(
        &self,
        mut infer: impl FnMut(&Photo, &mut Record) -> Result<B>,
        write: impl Fn(&Source, &Photo, &mut Record, B) -> Result<C> + Sync,
        mut done: impl FnMut(&Source, Record, C) -> io::Result<()>,
    ) -> io::Result<()> {
        let mut stopped = Ok(());
        let stop = AtomicBool::new(false);
        let watch = Watch {
            stop: &stop,
            ..progress::watch()
        };
        let json = self.photos.json;
        progress::begin(self.items.len());
        pipeline::run(
            self.items.clone().into_iter(),
            Workers::new(self.general.threads),
            &watch,
            |item| {
                let path = &item.source.path;
                ensure!(
                    !json || path.to_str().is_some(),
                    "its path is not Unicode, which --json cannot print; rename it"
                );
                if !item.opens {
                    return Ok(None);
                }
                let photo = timed(&item.source, "read", || photo::read(path))?;
                item.record.check(&photo)?;
                Ok(Some(photo))
            },
            |item, photo| {
                let mut record = item.record.clone();
                let Some(photo) = photo else {
                    return Ok((record, None));
                };
                record.note(&photo);
                let seen = timed(&item.source, "looked at", || infer(&photo, &mut record))?;
                Ok((record, Some((photo, seen))))
            },
            |item, (mut record, seen)| {
                let made = match seen {
                    Some((photo, seen)) => timed(&item.source, "finished", || {
                        write(&item.source, &photo, &mut record, seen)
                    })?,
                    None => C::default(),
                };
                Ok((record, made))
            },
            |_, item, result| {
                if stopped.is_ok() {
                    stopped = match (result, &item.record.error) {
                        (Err(error), _) => self.fail(&item.record, &error),
                        (Ok((record, _)), Some(error)) => self.pass_on(&record, error),
                        (Ok((record, made)), None) => done(&item.source, record, made),
                    };
                    stop.store(stopped.is_err(), Ordering::Relaxed);
                }
            },
        );
        progress::end();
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
        let failed = failed + self.failed_earlier;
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

    /// Tells what went wrong with a photo before it came here.
    fn pass_on(&self, record: &Record, error: &str) -> io::Result<()> {
        self.tell(record, &format!("failed earlier: {error}"))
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

/// Finds birds in the photos of which no line says where they are.
pub struct Finder {
    /// `None` if there is no such photo.
    detector: Option<Detector>,
    options: detector::Options,
}

impl Finder {
    pub fn new(job: &Job, model: &ModelArgs, search: &Search) -> Result<Self> {
        let is_known = |item: &Item| item.record.birds.is_some();
        if job.items.iter().any(is_known) {
            let options = [
                search.small_birds.then(|| "--small-birds".to_string()),
                search
                    .confidence
                    .map(|share| format!("--confidence {share}")),
                (model.model_path.as_ref()).map(|path| format!("--model-path {}", path.display())),
                model
                    .model_url
                    .as_ref()
                    .map(|url| format!("--model-url {url}")),
            ];
            let option = options.into_iter().flatten().next();
            let text = format!(
                "the lines say already where the birds are. To search again: beaker detect {} --json \
                 photos/ > birds.jsonl",
                option.as_deref().unwrap_or_default()
            );
            check_usage(option.is_none(), &text)?;
        }
        let is_needed = job.items.iter().any(|item| item.opens && !is_known(item));
        let detector = is_needed.then(|| Detector::new(open(Role::Detect, model, job.general)?));
        Ok(Self {
            detector: detector.transpose()?,
            options: search.options(0),
        })
    }

    pub fn find(&mut self, photo: &Photo, record: &mut Record) -> Result<()> {
        if let (None, Some(detector)) = (&record.birds, &mut self.detector) {
            record.birds = Some(detector.find(photo, self.options)?);
        }
        Ok(())
    }
}

/// Fails with `text`, and as clap does for a wrong command line, if this is one.
fn check_usage(is_right: bool, text: &str) -> Result<()> {
    if is_right {
        return Ok(());
    }
    Err(clap::Error::raw(ErrorKind::ArgumentConflict, format!("{text}\n")).into())
}

pub fn find(photos: &Photos) -> Result<Found> {
    let output_dir = photos.output_dir.as_deref();
    let start = Instant::now();
    let found = photo::find(
        &photos.photos,
        photos.recursive,
        output_dir,
        Some(Box::new(io::stdin())),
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
    log::info!("{}: {step} in {seconds:.2} s", name_of(&source.path));
    result
}

fn check_xmp(xmp: bool, photos: &Photos) -> Result<()> {
    check_usage(
        !xmp || photos.output_dir.is_none(),
        "--xmp writes beside each photo, because photo programs look nowhere else; leave out \
         --output-dir",
    )
}

/// Prints whole lines above the line of progress. Flushed, so that a reader sees each photo as it is
/// done.
fn print(lines: &str) -> io::Result<()> {
    progress::suspend(|| {
        let mut out = io::stdout().lock();
        progress::wipe(&mut out)?;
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
