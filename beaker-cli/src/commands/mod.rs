//! One file per command, and the loop they share.

use std::io::{self, IsTerminal, Write};
use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::{anyhow, ensure, Context, Error, Result};
use beaker::count;
use beaker::detector::{self, Detector};
use beaker::mark::{may_replace, Origin};
use beaker::models::{self, Role};
use beaker::outputs::{self, create_folder, encode, Outputs};
use beaker::photo::{
    self, left_out, name_of, parent, real, Found, Photo, Source, INPUT, ONLY_FOLDERS,
};
use beaker::pipeline::{self, workers};
use beaker::record::{Record, CHANGED};
use beaker::session::{Device, Model};
use beaker::watch::Watch;
use clap::error::ErrorKind;
use image::DynamicImage;

use crate::cli::{Cli, Command, General, ModelArgs, Output, Photos, Search, Target};
use crate::progress;

pub mod boxes;
pub mod collage;
pub mod crop;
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
        Command::Crop(args) => crop::run(args, &cli.general),
        Command::Boxes(args) => boxes::run(args, &cli.general),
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
            Ok(ExitCode::SUCCESS)
        }
        done => done,
    }
}

const NO_PHOTOS: &str = "no photos came in";

/// What went wrong and, if that is a matter of an option or a command, which one helps. The library knows
/// none.
pub fn explain(error: &Error) -> String {
    let advice = match (error.downcast_ref(), error.downcast_ref()) {
        (Some(Device::Coreml | Device::Cuda), _) => "; --device cpu always works",
        (_, Some(&ONLY_FOLDERS)) => "; --recursive also looks in the folders inside it",
        (_, Some(&CHANGED)) => "; run beaker detect again",
        _ => "",
    };
    format!("{error:#}{advice}")
}

pub fn open(role: Role, args: &ModelArgs, general: &General) -> Result<Model> {
    let watch = progress::watch();
    let file = models::locate(role, &args.choice(role), &watch)?;
    Model::open(&file, general.session(), &watch)
}

/// The photos of a run, and where their results go.
pub struct Job<'a> {
    photos: &'a Photos,
    general: &'a General,
    /// Where pictures go, if not beside the photos.
    output: Option<&'a Target>,
    items: Vec<Item>,
    /// The photo from standard input.
    input: Option<Vec<u8>>,
    pub outputs: Outputs,
    /// Whether the run saves files. Then it goes on when nobody reads what it prints any more.
    pub saves: bool,
    has_saved: AtomicBool,
    /// Photos and arguments, and how many of them failed.
    total: usize,
    failed: AtomicUsize,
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
        output: Option<&'a Target>,
        plan: impl Fn(&mut Record) -> bool,
    ) -> Result<Self> {
        if let Some(output) = output {
            check_output(output, &found, photos.json)?;
        }
        if found.photos.is_empty() && found.problems.is_empty() && found.left_out.is_empty() {
            let is_promised = output.is_some_and(Target::is_single);
            ensure!(!is_promised, "{NO_PHOTOS}, so there is no picture");
            return Err(Error::msg(NO_PHOTOS));
        }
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
            output,
            input: found.input,
            outputs: Outputs::new(&found.photos, folder_of(output)),
            total: found.photos.len() + found.problems.len(),
            items: found.photos.into_iter().map(item).collect(),
            saves: false,
            has_saved: AtomicBool::new(false),
            failed: AtomicUsize::new(0),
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
        match output {
            Some(Target::Folder(folder)) => create_folder(folder)?,
            Some(Target::File(file)) => create_folder(parent(file))?,
            _ => {}
        }
        Ok(job)
    }

    /// Whether lines say where birds are.
    fn knows_birds(&self) -> bool {
        self.items.iter().any(|item| item.record.birds.is_some())
    }

    /// Finds the photos for a command that makes pictures of each.
    pub fn of_pictures(
        to: &'a Output,
        photos: &'a Photos,
        general: &'a General,
        plan: impl Fn(&mut Record) -> bool,
    ) -> Result<Self> {
        let output = to.output.as_ref();
        let found = find(photos, folder_of(output))?;
        let all = found.photos.len() + found.problems.len();
        let is_single = output.is_some_and(Target::is_single);
        let text = format!("-o names one picture, but there are {all} photos: name a folder");
        check_usage(!is_single || all < 2, &text)?;
        let text = "a photo from standard input has no folder: say where to save with -o";
        check_usage(output.is_some() || found.input.is_none(), text)?;
        let mut job = Self::new(found, photos, general, output, plan)?;
        job.saves = true;
        Ok(job)
    }

    /// Runs a command that says all about a photo as soon as it is done. `line` says it to a person,
    /// without the photo's name, also why there is not the picture that `-o` names.
    pub fn run(
        &self,
        handle: impl Fn(&Source, &Photo, &mut Record) -> Result<()> + Sync,
        line: impl Fn(&Record) -> String,
    ) -> Result<ExitCode> {
        let is_promised = self.output.is_some_and(Target::is_single);
        let told = self.each(handle, |_, record, ()| {
            if is_promised && !self.has_saved.load(Ordering::Relaxed) {
                return self.fail(&record, &Error::msg(line(&record)));
            }
            self.tell(&record, &line(&record))
        });
        self.finish(told)
    }

    /// Fails before anything is saved if there are more `pictures` of a photo than `-o` has room for.
    pub fn check_room(&self, pictures: usize, noun: &str) -> Result<()> {
        ensure!(
            pictures < 2 || !self.output.is_some_and(Target::is_single),
            "{}: name a folder with -o",
            count(pictures, noun)
        );
        Ok(())
    }

    /// Saves a picture of a photo: where `-o` says, or under the photo's name and `suffix` beside it.
    /// Returns what to call it.
    pub fn save(
        &self,
        source: &Source,
        photo: &Photo,
        suffix: &str,
        extension: &str,
        picture: &DynamicImage,
    ) -> Result<String> {
        self.has_saved.store(true, Ordering::Relaxed);
        if let Some(output) = self.output.filter(|output| output.is_single()) {
            return save_as(output, picture, extension, Some(photo));
        }
        let path = self.outputs.path(source, photo.taken, suffix, extension);
        let origin = Origin::new(Some(&path), &source.path, photo.taken);
        self.outputs.create_subfolder(source)?;
        let saved = outputs::save(&path, picture, Some(photo), |path| origin.may_write(path));
        saved.map_err(|error| {
            use io::ErrorKind::{PermissionDenied, ReadOnlyFilesystem};
            let cause = error.root_cause().downcast_ref().map(io::Error::kind);
            match (cause, self.output) {
                (Some(PermissionDenied | ReadOnlyFilesystem), None) => {
                    anyhow!("{error:#}; save it elsewhere with -o")
                }
                _ => error,
            }
        })?;
        Ok(name_of(&path))
    }

    /// Reads every photo that must be opened and gives it to `handle`, several at once. That adds what it
    /// finds out to the photo's record. Hands all to `done` in the order of the photos, until that fails.
    pub fn each<C: Send + Default + 'static>(
        &self,
        handle: impl Fn(&Source, &Photo, &mut Record) -> Result<C> + Sync,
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
            workers(self.general.threads),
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
                let photo = timed(&item.source, "read", || match &self.input {
                    Some(bytes) if path == Path::new(INPUT) => photo::decode(bytes, path),
                    _ => photo::read(path),
                })?;
                item.record.check(&photo)?;
                Ok(Some(photo))
            },
            |item, photo| {
                let mut record = item.record.clone();
                let Some(photo) = photo else {
                    return Ok((record, C::default()));
                };
                record.note(&photo);
                let made = timed(&item.source, "finished", || {
                    handle(&item.source, &photo, &mut record)
                })?;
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
        let failed = self.failed.load(Ordering::Relaxed);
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
        self.failed.fetch_add(1, Ordering::Relaxed);
        let error = explain(error);
        log::error!("{}: {error}", record.photo);
        if self.photos.json {
            return self.print(&record.failed(error).line());
        }
        Ok(())
    }

    /// Prints where the picture does not go. A reader that has seen enough, such as `head`, ends only a
    /// run that is for the reader alone.
    fn print(&self, text: &str) -> io::Result<()> {
        let printed = match self.output {
            Some(Target::StandardOutput) => print_to(io::stderr(), text),
            _ => print(text),
        };
        match printed {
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
        if job.knows_birds() {
            let options = [
                search.small_birds.then(|| "--small-birds".to_string()),
                search.close_ups.then(|| "--close-ups".to_string()),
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
        let is_needed = |item: &Item| item.opens && item.record.birds.is_none();
        let is_needed = job.items.iter().any(is_needed);
        let detector = is_needed.then(|| Detector::new(open(Role::Detect, model, job.general)?));
        Ok(Self {
            detector: detector.transpose()?,
            options: search.options(),
        })
    }

    pub fn find(&self, photo: &Photo, record: &mut Record) -> Result<()> {
        if let (None, Some(detector)) = (&record.birds, &self.detector) {
            record.birds = Some(detector.find(photo, self.options)?);
        }
        Ok(())
    }
}

/// Fails with `text` if the command line is wrong.
fn check_usage(is_right: bool, text: &str) -> Result<()> {
    if is_right {
        return Ok(());
    }
    Err(usage_error(text))
}

/// Ends the run as clap does.
fn usage_error(text: &str) -> Error {
    clap::Error::raw(ErrorKind::ArgumentConflict, format!("{text}\n")).into()
}

/// Finds the photos. What is in `folder` for results is left out.
pub fn find(photos: &Photos, folder: Option<&Path>) -> Result<Found> {
    let start = Instant::now();
    let found = photo::find(
        &photos.photos,
        photos.recursive,
        folder,
        Some(Box::new(io::stdin())),
        &progress::watch(),
    )?;
    let number = count(found.photos.len(), "photo");
    log::info!("Found {number} in {:.2} s", start.elapsed().as_secs_f64());
    Ok(found)
}

fn folder_of(output: Option<&Target>) -> Option<&Path> {
    match output {
        Some(Target::Folder(folder)) => Some(folder),
        _ => None,
    }
}

/// Fails if a command cannot save to `output`, or would replace something there that is not beaker's.
fn check_output(output: &Target, found: &Found, json: bool) -> Result<()> {
    let path = match output {
        Target::Folder(path) | Target::File(path) => path,
        Target::StandardOutput => {
            check_usage(
                !json,
                "-o - and --json both need standard output: name a file",
            )?;
            let text = "a terminal cannot show the picture: add > FILE, or name the file with -o";
            return check_usage(!io::stdout().is_terminal(), text);
        }
    };
    let name = path.display();
    ensure!(
        !json || path.to_str().is_some(),
        "{name} is not Unicode, so --json cannot print it; choose another name with -o"
    );
    if let Target::File(path) = output {
        let is_photo = |photo: &Source| real(&photo.path) == real(path);
        ensure!(
            !found.photos.iter().any(is_photo),
            "{name} is also one of the photos; choose another name with -o"
        );
        ensure!(
            may_replace(path),
            "{name} exists and is read-only or not as beaker made it; choose another name with -o"
        );
    }
    Ok(())
}

/// Saves the one picture for which `output` has room, there as PNG or JPEG by `extension` if it is not a
/// file. Returns what to call it.
fn save_as(
    output: &Target,
    picture: &DynamicImage,
    extension: &str,
    photo: Option<&Photo>,
) -> Result<String> {
    if let Target::File(path) = output {
        outputs::save(path, picture, photo, may_replace)?;
        return Ok(name_of(path));
    }
    let bytes = encode(picture, extension, photo, None)?;
    progress::suspend(|| {
        let mut out = io::stdout().lock();
        out.write_all(&bytes)?;
        out.flush()
    })
    .context("cannot write to standard output")?;
    Ok("to standard output".to_string())
}

/// Takes a step with a photo, and tells how long it took.
fn timed<T>(source: &Source, step: &str, take: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let result = take();
    let seconds = start.elapsed().as_secs_f64();
    log::info!("{}: {step} in {seconds:.2} s", name_of(&source.path));
    result
}

/// For what goes beside each photo, or needs its file.
fn check_input(is_needed: bool, found: &Found) -> Result<()> {
    let text = "a photo from standard input has no file: save it first";
    check_usage(!is_needed || found.input.is_none(), text)
}

fn print(lines: &str) -> io::Result<()> {
    print_to(io::stdout(), lines)
}

/// Prints whole lines above the line of progress. Flushed, so that a reader sees each photo as it is
/// done.
fn print_to(mut out: impl Write + IsTerminal, lines: &str) -> io::Result<()> {
    progress::suspend(|| {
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
