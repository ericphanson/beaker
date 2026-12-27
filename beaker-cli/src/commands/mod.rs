//! One file per command, and the loop they share.

use std::fmt::{self, Display, Formatter};
use std::io::{self, IsTerminal, Read as _, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::sync_channel;
use std::sync::{Mutex, OnceLock, PoisonError};
use std::thread;
use std::time::Instant;

use anyhow::{anyhow, bail, ensure, Context, Error, Result};
use beaker::count;
use beaker::detector::{self, Detector};
use beaker::mark::{may_replace, Origin};
use beaker::models::{self, Role};
use beaker::outputs::{self, create_folder, encode, Folders, Outputs};
use beaker::photo::{
    self, left_out, name_of, parent, real, Found, Input, Photo, Source, INPUT, ONLY_FOLDERS,
};
use beaker::pipeline::{self, workers};
use beaker::record::{Record, CHANGED, MISSING};
use beaker::session::{Device, Failed, Model};
use beaker::watch::Watch;
use clap::error::ErrorKind;
use image::DynamicImage;
use log::Level;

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

/// So many lines are read ahead. Their number, and so the time left, shows when the last one was read.
const AHEAD: usize = 1000;

/// What went wrong and, if that is a matter of an option or a command, which one helps. The library knows
/// none.
pub fn explain(error: &Error) -> String {
    let device = error.downcast_ref().map(|failed: &Failed| failed.device);
    let advice = match (device, error.downcast_ref()) {
        (Some(device), _) if device != Device::Cpu => "; --device cpu always works",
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
    /// `None` once they are under way.
    items: Mutex<Option<Items>>,
    /// The photo from standard input.
    input: Option<Vec<u8>>,
    /// Whether lines came, perhaps beside photos.
    pub has_lines: bool,
    /// Whether birds must be looked for, as far as that is known before the first photo.
    needs_detector: bool,
    outputs: Outputs,
    /// Whether the run saves files. Then it goes on when nobody reads what it prints any more.
    pub saves: bool,
    saved: AtomicUsize,
    /// Photos and arguments, if their number is known.
    all: Option<usize>,
    /// Those that were handled, and how many of them failed.
    done: AtomicUsize,
    failed: AtomicUsize,
    /// How many had failed before they came here.
    failed_earlier: AtomicUsize,
}

type Items = Box<dyn Iterator<Item = Item> + Send>;

pub struct Item {
    pub source: Source,
    record: Record,
    /// Whether the command needs more than the record.
    opens: bool,
    /// Why there is no photo.
    problem: Option<String>,
    /// Where the files of a photo go that came in a line of its own.
    folder: Option<PathBuf>,
    outputs: OnceLock<Outputs>,
}

impl Item {
    /// `plan` clears what the command finds out anew from the record of a photo, and says whether it must
    /// open the photo for that.
    fn new(
        mut record: Record,
        problem: Option<String>,
        plan: impl Fn(&mut Record) -> bool,
    ) -> Self {
        let opens = plan(&mut record) && record.error.is_none() && problem.is_none();
        Self {
            source: record.source(),
            record,
            opens,
            problem,
            folder: None,
            outputs: OnceLock::new(),
        }
    }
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
    /// Finds the photos, which `prepare` may look at, or takes lines as they come. `plan` is that of
    /// `Item::new`.
    pub fn new(
        photos: &'a Photos,
        general: &'a General,
        output: Option<&'a Target>,
        prepare: impl FnOnce(&mut Found) -> Result<()>,
        plan: impl Fn(&mut Record) -> bool + Send + 'static,
    ) -> Result<Self> {
        let mut input = standard_input();
        // Whether there is one photo for one picture shows only when all lines are here.
        if !output.is_some_and(Target::is_single) {
            let lines = photo::lines(&photos.photos, &mut input, &progress::watch())?;
            if let Some(lines) = lines {
                return Self::of_lines(lines, photos, general, output, plan);
            }
        }
        let mut found = find(photos, folder_of(output), input)?;
        prepare(&mut found)?;
        Self::of_found(found, photos, general, output, plan)
    }

    fn of_lines(
        lines: photo::Lines,
        photos: &'a Photos,
        general: &'a General,
        output: Option<&'a Target>,
        plan: impl Fn(&mut Record) -> bool + Send + 'static,
    ) -> Result<Self> {
        check_output(output, &[], photos.json)?;
        let folder = folder_of(output);
        let mut folders = Folders::new(folder);
        let all = lines.count;
        let (sender, ahead) = sync_channel(AHEAD);
        thread::spawn(move || {
            let mut photos = 0;
            for line in lines {
                if sender.send(line).is_err() {
                    return; // The run is over.
                }
                photos += 1;
            }
            progress::all(photos);
        });
        let mut items = ahead
            .into_iter()
            .map(move |line| {
                let (record, problem) = match line {
                    Ok(record) => {
                        let problem = record.problem();
                        (record, problem)
                    }
                    Err((name, problem)) => (named(name), Some(format!("{problem:#}"))),
                };
                let item = Item::new(record, problem, &plan);
                let is_there = item.problem.is_none();
                Item {
                    folder: is_there.then(|| folders.next(&item.source)),
                    ..item
                }
            })
            .peekable();
        if items.peek().is_none() {
            return Err(Error::msg(NO_PHOTOS));
        }
        let outputs = Outputs::new(&[], folder);
        let job = Self::begin(Box::new(items), all, photos, general, output, outputs)?;
        Ok(Self {
            has_lines: true,
            ..job
        })
    }

    pub fn of_found(
        mut found: Found,
        photos: &'a Photos,
        general: &'a General,
        output: Option<&'a Target>,
        plan: impl Fn(&mut Record) -> bool,
    ) -> Result<Self> {
        check_output(output, &found.photos, photos.json)?;
        if found.photos.is_empty() && found.problems.is_empty() && found.left_out.is_empty() {
            let is_promised = output.is_some_and(Target::is_single);
            ensure!(!is_promised, "{NO_PHOTOS}, so there is no picture");
            return Err(Error::msg(NO_PHOTOS));
        }
        if let Some(text) = left_out(&found.left_out) {
            log::warn!("{text}");
        }
        let has_lines = !found.known.is_empty();
        let outputs = Outputs::new(&found.photos, folder_of(output));
        let mut items = Vec::new();
        for (name, problem) in found.problems {
            let known = found.known.remove(Path::new(&name));
            let record = known.unwrap_or_else(|| named(name));
            items.push(Item::new(record, Some(explain(&problem)), &plan));
        }
        for source in found.photos {
            let known = found.known.remove(&source.path);
            let record = known.unwrap_or_else(|| Record::new(&source));
            items.push(Item {
                // A record cannot spell every name.
                source,
                ..Item::new(record, None, &plan)
            });
        }
        let is_searched = |item: &Item| item.opens && item.record.birds.is_none();
        let needs_detector = items.iter().any(is_searched);
        let all = Some(items.len());
        let items = Box::new(items.into_iter());
        let job = Self::begin(items, all, photos, general, output, outputs)?;
        Ok(Self {
            input: found.input,
            has_lines,
            needs_detector,
            ..job
        })
    }

    /// Tells which photos are missing, if they come first, before any model is opened.
    fn begin(
        items: Items,
        all: Option<usize>,
        photos: &'a Photos,
        general: &'a General,
        output: Option<&'a Target>,
        outputs: Outputs,
    ) -> Result<Self> {
        let job = Self {
            photos,
            general,
            output,
            items: Mutex::default(),
            input: None,
            has_lines: false,
            needs_detector: false,
            outputs,
            saves: false,
            saved: AtomicUsize::new(0),
            all,
            done: AtomicUsize::new(0),
            failed: AtomicUsize::new(0),
            failed_earlier: AtomicUsize::new(0),
        };
        let mut items = items.peekable();
        let mut missing = 0;
        while let Some(item) = items.next_if(|item| item.problem.is_some()) {
            job.done.fetch_add(1, Ordering::Relaxed);
            let is_missing = item.problem.as_deref() == Some(MISSING);
            missing += usize::from(is_missing && item.record.error.is_none());
            if job.tell_problem(&item).is_err() {
                break; // The next one will meet that too, and `each` knows what to do.
            }
        }
        if items.peek().is_none() {
            ensure!(
                missing < 2,
                "none of these {} is here; run beaker in the folder where the lines were made",
                count(missing, "photo")
            );
            bail!("there is no photo to handle");
        }
        match output {
            Some(Target::Folder(folder)) => create_folder(folder)?,
            Some(Target::File(file)) => create_folder(parent(file))?,
            _ => {}
        }
        Ok(Self {
            items: Mutex::new(Some(Box::new(items))),
            ..job
        })
    }

    /// Finds the photos for a command that makes pictures of each.
    pub fn of_pictures(
        to: &'a Output,
        photos: &'a Photos,
        general: &'a General,
        plan: impl Fn(&mut Record) -> bool + Send + 'static,
    ) -> Result<Self> {
        let output = to.output.as_ref();
        let check = |found: &mut Found| {
            let all = found.photos.len() + found.problems.len();
            let is_single = output.is_some_and(Target::is_single);
            let text = format!("-o names one picture, but there are {all} photos: name a folder");
            check_usage(!is_single || all < 2, &text)?;
            let text = "a photo from standard input has no folder: say where to save with -o";
            check_usage(output.is_some() || found.input.is_none(), text)
        };
        let mut job = Self::new(photos, general, output, check, plan)?;
        job.saves = true;
        Ok(job)
    }

    /// Runs a command that says all about a photo as soon as it is done. `line` says it to a person,
    /// without the photo's name, also why there is not the picture that `-o` names.
    pub fn run(
        &self,
        handle: impl Fn(&Item, &Photo, &mut Record) -> Result<()> + Sync,
        line: impl Fn(&Record) -> String,
    ) -> Result<ExitCode> {
        let is_promised = self.output.is_some_and(Target::is_single);
        let told = self.each(handle, |_, record, ()| {
            if is_promised && self.saved.load(Ordering::Relaxed) == 0 {
                return self.fail(&record, &Error::msg(line(&record)));
            }
            self.tell(&record, &line(&record))
        });
        let saved = count(self.saved.load(Ordering::Relaxed), "picture");
        let place = folder_of(self.output).map(|folder| format!(" in {}", folder.display()));
        let end = format!("saved {saved}{}", place.unwrap_or_default());
        self.finish(told, self.saves.then_some(end))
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
        item: &Item,
        photo: &Photo,
        suffix: &str,
        extension: &str,
        picture: &DynamicImage,
    ) -> Result<String> {
        if let Some(output) = self.output.filter(|output| output.is_single()) {
            let name = save_as(output, picture, extension, Some(photo))?;
            self.saved.fetch_add(1, Ordering::Relaxed);
            return Ok(name);
        }
        let (source, outputs) = (&item.source, self.outputs(item));
        let path = outputs.path(source, photo.taken, suffix, extension);
        let origin = Origin::new(Some(&path), &source.path, photo.taken);
        outputs.create_subfolder(source)?;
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
        self.saved.fetch_add(1, Ordering::Relaxed);
        Ok(name_of(&path))
    }

    /// Where the files of a photo go.
    pub fn outputs<'b>(&'b self, item: &'b Item) -> &'b Outputs {
        let Some(folder) = &item.folder else {
            return &self.outputs;
        };
        let of_next = || self.outputs.of_next(&item.source, folder.clone());
        item.outputs.get_or_init(of_next)
    }

    /// Reads every photo that must be opened and gives it to `handle`, several at once. That adds what it
    /// finds out to the photo's record. Hands all to `done` in the order of the photos, until that fails.
    pub fn each<C: Send + Default + 'static>(
        &self,
        handle: impl Fn(&Item, &Photo, &mut Record) -> Result<C> + Sync,
        mut done: impl FnMut(&Source, Record, C) -> Result<()>,
    ) -> Result<()> {
        let mut stopped = Ok(());
        let stop = AtomicBool::new(false);
        let watch = Watch {
            stop: &stop,
            ..progress::watch()
        };
        let json = self.photos.json;
        let items = self.items.lock();
        let items = items.unwrap_or_else(PoisonError::into_inner).take();
        progress::begin(self.done.load(Ordering::Relaxed));
        if let Some(all) = self.all {
            progress::all(all);
        }
        pipeline::run(
            items.into_iter().flatten(),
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
                    handle(item, &photo, &mut record)
                })?;
                Ok((record, made))
            },
            |_, item, result| {
                if stopped.is_err() {
                    return;
                }
                self.done.fetch_add(1, Ordering::Relaxed);
                stopped = match result {
                    Err(error) if error.is::<NoDetector>() => Err(error),
                    _ if item.problem.is_some() || item.record.error.is_some() => {
                        self.tell_problem(&item)
                    }
                    Err(error) => self.fail(&item.record, &error),
                    Ok((record, made)) => done(&item.source, record, made),
                };
                stop.store(stopped.is_err(), Ordering::Relaxed);
            },
        );
        progress::end();
        stopped
    }

    /// Says `end` if there were several photos, not all of them failed, and all is told. Returns the exit code.
    pub fn finish(&self, told: Result<()>, end: Option<String>) -> Result<ExitCode> {
        let done = self.done.load(Ordering::Relaxed);
        let failed = self.failed.load(Ordering::Relaxed);
        let all_failed = failed + self.failed_earlier.load(Ordering::Relaxed);
        let is_worth_it = done > 1 && all_failed < done && log::log_enabled!(Level::Warn);
        match told {
            Ok(()) => {
                if let Some(end) = end.filter(|_| is_worth_it) {
                    let _ = print_to(io::stderr(), &(end + "\n"));
                }
            }
            Err(error) if is_closed(&error) => {}
            Err(error) => return Err(error),
        }
        let all = self.all.unwrap_or(done);
        if failed > 0 {
            log::warn!("{failed} of {} failed", count(all, "photo"));
        }
        let bad = all_failed > 0 && (all_failed == all || !self.photos.permissive);
        Ok(ExitCode::from(u8::from(bad)))
    }

    /// Prints what is known about a photo, or `line` for a person.
    pub fn tell(&self, record: &Record, line: &str) -> Result<()> {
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

    /// Tells why there is no photo, or what went wrong with it before it came here.
    fn tell_problem(&self, item: &Item) -> Result<()> {
        let record = &item.record;
        if let Some(error) = &record.error {
            self.failed_earlier.fetch_add(1, Ordering::Relaxed);
            return self.tell(record, &format!("failed earlier: {error}"));
        }
        let problem = item.problem.clone().unwrap_or_default();
        self.fail(record, &Error::msg(problem))
    }

    /// Tells what went wrong with a photo.
    pub fn fail(&self, record: &Record, error: &Error) -> Result<()> {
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
    fn print(&self, text: &str) -> Result<()> {
        let printed = match self.output {
            Some(Target::StandardOutput) => print_to(io::stderr(), text),
            _ => print(text),
        };
        match printed {
            Err(error) if self.saves && is_closed(&error) => Ok(()),
            told => told,
        }
    }
}

/// What is known about something that is no photo.
fn named(name: String) -> Record {
    Record {
        photo: name,
        ..Record::default()
    }
}

/// Finds birds in the photos of which no line says where they are.
pub struct Finder<'a> {
    /// Opened for the first photo that needs it.
    detector: OnceLock<Result<Detector, NoDetector>>,
    is_needed: bool,
    model: ModelArgs,
    general: &'a General,
    options: detector::Options,
}

/// Why no photo can be searched, which ends the run.
#[derive(Debug, Clone)]
struct NoDetector(String);

impl Display for NoDetector {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl<'a> Finder<'a> {
    pub fn new(job: &Job<'a>, model: &ModelArgs, search: &Search) -> Result<Self> {
        let finder = Self::unopened(job, model, search)?;
        finder.open()?;
        Ok(finder)
    }

    /// Checks the options. Commands with another model open that one between this and `open`,
    /// because it takes longer to get ready, which may go on in the background.
    pub fn unopened(job: &Job<'a>, model: &ModelArgs, search: &Search) -> Result<Self> {
        if job.has_lines {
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
            let name = option.as_deref().unwrap_or_default();
            let text = format!(
                "{name} does not go with lines, which can say already where the birds are. To search with \
                 it: beaker detect {name} --json photos/ > birds.jsonl"
            );
            check_usage(option.is_none(), &text)?;
        }
        Ok(Self {
            detector: OnceLock::new(),
            is_needed: job.needs_detector,
            model: model.clone(),
            general: job.general,
            options: search.options(),
        })
    }

    /// Opens the detector if a photo needs it.
    pub fn open(&self) -> Result<()> {
        if self.is_needed {
            self.detector()?;
        }
        Ok(())
    }

    fn detector(&self) -> Result<&Detector> {
        let detector = self.detector.get_or_init(|| {
            let model = open(Role::Detect, &self.model, self.general);
            let detector = model.and_then(Detector::new);
            detector.map_err(|error| NoDetector(explain(&error)))
        });
        detector.as_ref().map_err(|why| Error::msg(why.clone()))
    }

    pub fn find(&self, photo: &Photo, record: &mut Record) -> Result<()> {
        if record.birds.is_none() {
            record.birds = Some(self.detector()?.find(photo, self.options)?);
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

/// Of a file, only what it holds now: the run may add its answers to it.
pub fn standard_input() -> Option<Input> {
    let size = rest_of_input().unwrap_or(u64::MAX);
    Some(Box::new(io::stdin().take(size)))
}

/// How much is left to read of a file in standard input.
#[cfg(unix)]
fn rest_of_input() -> Option<u64> {
    use std::io::Seek as _;
    use std::os::fd::AsFd as _;
    let mut file = std::fs::File::from(io::stdin().as_fd().try_clone_to_owned().ok()?);
    let size = file.metadata().ok().filter(|file| file.is_file())?.len();
    size.checked_sub(file.stream_position().ok()?)
}

/// Elsewhere a pipe may pass for an empty file.
#[cfg(not(unix))]
fn rest_of_input() -> Option<u64> {
    None
}

/// Finds the photos. What is in `folder` for results is left out.
pub fn find(photos: &Photos, folder: Option<&Path>, input: Option<Input>) -> Result<Found> {
    let start = Instant::now();
    let found = photo::find(
        &photos.photos,
        photos.recursive,
        folder,
        input,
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
fn check_output(output: Option<&Target>, photos: &[Source], json: bool) -> Result<()> {
    let path = match output {
        None => return Ok(()),
        Some(Target::Folder(path) | Target::File(path)) => path,
        Some(Target::StandardOutput) => {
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
    if let Some(Target::File(path)) = output {
        let is_photo = |photo: &Source| real(&photo.path) == real(path);
        ensure!(
            !photos.iter().any(is_photo),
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

/// Whether the reader of standard output, such as `head`, has seen enough.
fn is_closed(error: &Error) -> bool {
    let error = error.downcast_ref::<io::Error>();
    error.is_some_and(|error| error.kind() == io::ErrorKind::BrokenPipe)
}

fn print(lines: &str) -> Result<()> {
    print_to(io::stdout(), lines)
}

/// Prints whole lines above the line of progress. Flushed, so that a reader sees each photo as it is
/// done.
fn print_to(mut out: impl Write + IsTerminal, lines: &str) -> Result<()> {
    progress::suspend(|| {
        progress::wipe(&mut out)?;
        out.write_all(lines.as_bytes())?;
        out.flush()
    })
    .context("cannot write to standard output")
}

/// Prints all that a command has to say.
fn print_all(text: &str) -> Result<ExitCode> {
    match print(&format!("{text}\n")) {
        Err(error) if is_closed(&error) => {}
        told => told?,
    }
    Ok(ExitCode::SUCCESS)
}
