//! The work on threads.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::mpsc::{channel, Receiver};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::thread;

use anyhow::{anyhow, bail, ensure, Result};
use beaker::detector::{self, Detector};
use beaker::models::{self, Choice, Role};
use beaker::outputs::{self, Outputs};
use beaker::photo::{self, Found, Photo, Place, Source};
use beaker::pipeline::{self, workers};
use beaker::quality::Scorer;
use beaker::record::Record;
use beaker::session::{self, Model};
use beaker::species::Namer;
use beaker::watch::{Event, Watch};
use beaker::{count, sidecar};
use egui::ColorImage;

use super::{
    keep_copy, tile_from_copy, tile_from_photo, Full, Handle, Known, News, Options, Post, Queue,
    Saved, Stop, Target, Want, LEVELS, SCREEN,
};
use crate::collection::{merit, portrait, Fate};
use crate::kept::{id, Diary, Entry, Kept, Line, MOST_BYTES};
use crate::view::Pick;

/// Pictures for tiles that are made at the same time, beside the photos that are being analyzed.
const TILE_MAKERS: usize = 4;

fn start(work: impl FnOnce(&Stop) + Send + 'static) -> Handle {
    let stop = Stop::default();
    let handle = Handle(stop.clone());
    thread::spawn(move || work(&stop));
    handle
}

/// How many bytes have to be downloaded before a model can be used.
/// The models that this can run.
pub const ROLES: [Role; 2] = [Role::Detect, Role::Identify];
/// Models are downloaded without asking, because the first screen says so.
pub const ASKS: bool = false;
pub const HAS_EXAMPLES: bool = false;
/// Opening photos replaces those that are open.
pub const ADDS: bool = false;

pub fn can_pick_folders() -> bool {
    true
}

pub fn missing(role: Role) -> Option<u64> {
    models::missing(role, &Choice::from_env(role))
}

/// Describes the model that would be used, for `Line`.
fn model_name(role: Role) -> String {
    let choice = Choice::from_env(role);
    match (choice.path, choice.url) {
        (Some(path), _) => id(&path),
        (None, Some(url)) => format!("{url} {:?}", choice.md5),
        (None, None) => models::default_model(role).md5.into(),
    }
}

/// `found_by`, `named_by` and `scored_by` for the present options. The number in front changes when beaker itself
/// computes something else from the same model.
pub fn made_by(options: &Options) -> [String; 3] {
    let Options {
        confidence,
        small_birds,
        close_ups,
        sure,
        near,
        anywhere,
        ..
    } = options;
    let [detect, identify, quality] = [Role::Detect, Role::Identify, Role::Quality].map(model_name);
    [
        format!("2 {detect} {confidence:?} {small_birds} {close_ups}"),
        format!("1 {identify} {sure} {near:?} {anywhere}"),
        format!("1 {quality}"),
    ]
}

/// Finds the photos in `paths`, tells what is known about them from before, and analyzes the others.
pub fn open(
    paths: Vec<PathBuf>,
    options: Options,
    kept: Arc<Kept>,
    diary: Arc<Diary>,
    post: Post,
) -> Handle {
    working(post, move |post, watch| {
        let found = Arc::new(find(&paths, watch)?);
        post.send(News::Found(found.clone()));
        let lines = lines(&found, &options, &kept);
        let outputs = Outputs::new(&found.photos, None);
        let is_done = |i: &usize| lines[*i].is_complete(&options);
        let (done, open): (Vec<usize>, Vec<usize>) = (0..lines.len()).partition(is_done);
        let stars = found
            .photos
            .iter()
            .map(|photo| sidecar::decided_stars(photo, &outputs));
        post.send(News::Known(Known {
            records: done.iter().map(|&i| (i, lines[i].record.clone())).collect(),
            stars: stars
                .enumerate()
                .filter(|(_, stars)| stars.is_some())
                .collect(),
            diary: diary.entries(),
        }));
        let jobs = open
            .into_iter()
            .map(|index| Job::new(index, &found, lines[index].clone()));
        analyze_all(Vec::from_iter(jobs), &options, &kept, post, watch)
    })
}

/// The photos in `paths` and in all folders below them. Of a shot that is there as a JPEG and as a RAW file, the RAW
/// file is left out.
fn find(paths: &[PathBuf], watch: &Watch) -> Result<Found> {
    let mut found = photo::find(paths, true, None, None, watch)?;
    found.keep_shots(None);
    Ok(found)
}

/// Analyzes some of the photos, after a stop or a failure or because the options changed.
pub fn analyze(
    found: Arc<Found>,
    photos: Vec<usize>,
    options: Options,
    kept: Arc<Kept>,
    post: Post,
) -> Handle {
    working(post, move |post, watch| {
        let mut lines = lines(&found, &options, &kept);
        let jobs = photos
            .into_iter()
            .map(|index| Job::new(index, &found, std::mem::take(&mut lines[index])));
        analyze_all(Vec::from_iter(jobs), &options, &kept, post, watch)
    })
}

/// Tells what `work` is doing and how it ends.
fn working(post: Post, work: impl FnOnce(&Post, &Watch) -> Result<()> + Send + 'static) -> Handle {
    start(move |stop| {
        let watch = Watch {
            tell: &|event| {
                // The window hears about photos by other news.
                if !matches!(event, Event::Photo { .. }) {
                    post.send(News::Doing(event));
                }
            },
            stop,
        };
        let result = work(&post, &watch).map_err(|error| format!("{error:#}"));
        post.send(News::Ended(result));
    })
}

/// What is known about each photo: from the records that were opened, or else from the cache.
fn lines(found: &Found, options: &Options, kept: &Kept) -> Vec<Line> {
    let mut cache = kept.records(&found.photos);
    let [found_by, named_by, scored_by] = made_by(options);
    let line = |photo: &Source| {
        let id = id(&photo.path);
        let new = Record::new(photo);
        if let Some(record) = found.known.get(&photo.path) {
            // What somebody opened counts, however it was made.
            let is_named = record.birds().iter().any(|bird| bird.species.is_some());
            return Line {
                id,
                found_by: found_by.clone(),
                named_by: if is_named {
                    named_by.clone()
                } else {
                    String::new()
                },
                scored_by: scored_by.clone(),
                record: record.clone(),
            };
        }
        let mut line = cache.remove(&id).unwrap_or(Line {
            id,
            record: new.clone(),
            ..Line::default()
        });
        (line.record.photo, line.record.relative) = (new.photo, new.relative);
        if line.found_by != found_by {
            line.record.forget_birds();
            line.found_by = found_by.clone();
            line.named_by.clear();
        }
        if line.named_by != named_by {
            line.named_by.clear();
        }
        if line.scored_by != scored_by {
            line.record.quality = None;
            line.scored_by = scored_by.clone();
        }
        line
    };
    found.photos.iter().map(line).collect()
}

impl Line {
    fn needs_names(&self, options: &Options) -> bool {
        options.names && self.named_by.is_empty() && self.record.may_have_birds()
    }

    fn is_complete(&self, options: &Options) -> bool {
        let is_scored = self.record.quality.is_some() || !options.quality;
        self.record.birds.is_some() && !self.needs_names(options) && is_scored
    }
}

/// A photo to analyze.
struct Job {
    index: usize,
    source: Source,
    line: Line,
}

impl Job {
    fn new(index: usize, found: &Found, line: Line) -> Self {
        Self {
            index,
            source: found.photos[index].clone(),
            line,
        }
    }
}

impl pipeline::Item for Job {
    fn memory(&self) -> Result<f64> {
        self.source.memory()
    }
}

/// A model that is opened, and downloaded, by the first thread that needs it, while others read photos.
struct Lazy<T>(OnceLock<Result<T, String>>);

impl<T> Lazy<T> {
    fn get(&self, open: impl FnOnce() -> Result<T>) -> Result<&T> {
        let model = self
            .0
            .get_or_init(|| open().map_err(|error| format!("{error:#}")));
        model.as_ref().map_err(|error| anyhow!("{error}"))
    }
}

fn analyze_all(
    jobs: Vec<Job>,
    options: &Options,
    kept: &Kept,
    post: &Post,
    watch: &Watch,
) -> Result<()> {
    let session = session::Options {
        device: options.device,
        threads: options.threads,
    };
    let open = |role: Role| {
        let file = models::locate(role, &Choice::from_env(role), watch)?;
        Model::open(&file, session, watch)
    };
    let (detector, namer, scorer) = (
        Lazy(OnceLock::new()),
        Lazy(OnceLock::new()),
        Lazy(OnceLock::new()),
    );
    let open_detector = || {
        let detector = open(Role::Detect).and_then(Detector::new);
        // Without a detector there is no reason to read the other photos.
        detector.inspect_err(|_| watch.stop.store(true, Ordering::Relaxed))
    };
    let open_namer = || {
        let namer = open(Role::Identify).and_then(|model| Namer::new(model, &options.sure));
        namer.inspect_err(|error| {
            if !watch.is_stopped() {
                post.send(News::Nameless(format!("{error:#}")));
            }
        })
    };
    let open_scorer = || open(Role::Quality).and_then(Scorer::new);
    let [_, named_by, _] = made_by(options);
    let named_by = &named_by;
    // The merit of the best bird so far of each species. When a better one comes, its portrait is kept, because that is
    // what the life list shows, and the photo is in memory now.
    let best = Mutex::new(HashMap::new());

    let analyze = |job: &Job, photo: &Photo, record: &mut Record| -> Result<Line> {
        watch.check()?;
        let mut line = job.line.clone();
        if record.birds.is_none() {
            let search = detector::Options {
                confidence: options.confidence,
                tiles: options.small_birds,
                close_ups: options.close_ups,
            };
            record.set_detections(detector.get(open_detector)?.find(photo, search)?);
        }
        if line.needs_names(options) && record.may_have_birds() {
            watch.check()?;
            if let Ok(namer) = namer.get(open_namer) {
                let near = options
                    .near
                    .and_then(|[latitude, longitude]| Place::new(latitude, longitude));
                let birds = record.birds.as_deref_mut().unwrap_or_default();
                let place = namer.name(photo, record.taken, birds, near, options.anywhere)?;
                record.place = Some(place);
                line.named_by = named_by.clone();
            }
        }
        if options.quality && record.quality.is_none() {
            watch.check()?;
            record.quality = Some(scorer.get(open_scorer)?.score(&photo.pixels)?);
        }
        for bird in record.birds() {
            let name = bird
                .species
                .as_ref()
                .and_then(|answer| answer.name.as_ref());
            let Some(name) = name else {
                continue;
            };
            let merit = merit(None, bird);
            let mut best = best.lock().unwrap_or_else(PoisonError::into_inner);
            if best.get(&name.scientific).is_none_or(|old| merit > *old) {
                best.insert(name.scientific.clone(), merit);
                drop(best);
                let part = portrait(photo.pixels.dimensions().into(), bird);
                keep_copy(&line.id, Some(part), LEVELS[0], kept, &photo.pixels);
            }
        }
        line.record = record.clone();
        kept.keep_record(&job.source.path, &line);
        Ok(line)
    };

    thread::scope(|scope| {
        if jobs.iter().any(|job| job.line.needs_names(options)) {
            // Both downloads begin at once.
            scope.spawn(|| namer.get(open_namer).is_ok());
        }
        pipeline::run(
            jobs.into_iter(),
            workers(options.threads),
            watch,
            |job| {
                let photo = photo::read(&job.source.path)?;
                let mut record = job.line.record.clone();
                record.check(&photo)?;
                record.note(&photo);
                keep_copy(&job.line.id, None, LEVELS[0], kept, &photo.pixels);
                let seen = Record {
                    birds: None,
                    ..record.clone()
                };
                post.send(News::Read(job.index, seen));
                Ok((photo, record))
            },
            |job, (photo, mut record)| analyze(job, &photo, &mut record).map(|line| line.record),
            |_, job, result| {
                // After a stop, a failure need not be the photo's fault.
                if result.is_ok() || !watch.is_stopped() {
                    // Its name stands above the reason.
                    let own = format!("cannot read {}: ", job.source.path.display());
                    let result = result.map_err(|error| format!("{error:#}").replacen(&own, "", 1));
                    post.send(News::Analyzed(job.index, result));
                }
            },
        );
    });
    match detector.0.into_inner() {
        Some(Err(error)) => bail!(error),
        _ => Ok(()),
    }
}

/// Makes the pictures that are in the queue until it is closed.
pub fn make_tiles(queue: Arc<Queue>, kept: Arc<Kept>, post: Post) {
    for _ in 0..TILE_MAKERS {
        let (queue, kept, post) = (queue.clone(), kept.clone(), post.clone());
        thread::spawn(move || {
            while let Some((want, path)) = next(&queue) {
                let tile = tile(want, &path, &kept).map_err(|error| format!("{error:#}"));
                post.send(News::Tile(want, tile));
                queue.done(want);
            }
        });
    }
    // Once per start is enough, and other work goes first.
    thread::spawn(move || kept.shrink(MOST_BYTES));
}

/// Waits for the next picture to make. Returns `None` once the queue is closed.
fn next(queue: &Queue) -> Option<(Want, PathBuf)> {
    let mut list = queue.list();
    loop {
        if list.is_closed {
            return None;
        }
        if let Some(next) = Queue::try_next(&mut list) {
            return Some(next);
        }
        list = queue
            .more
            .wait(list)
            .unwrap_or_else(PoisonError::into_inner);
    }
}

fn tile(want: Want, path: &Path, kept: &Kept) -> Result<ColorImage> {
    let id = id(path);
    if let Some(tile) = tile_from_copy(want, &id, kept) {
        return Ok(tile);
    }
    let photo = photo::read(path)?;
    tile_from_photo(want, &id, kept, &photo.pixels)
}

/// Opens the system's dialog for files on another thread, because it blocks.
pub fn ask(ctx: &egui::Context, pick: Pick, start: Option<PathBuf>) -> Receiver<Vec<PathBuf>> {
    let (answer, dialog) = channel();
    let ctx = ctx.clone();
    thread::spawn(move || {
        let mut files = rfd::FileDialog::new();
        if let Some(start) = start {
            files = files.set_directory(start);
        }
        let chosen = match pick {
            Pick::Folder => files.pick_folders(),
            Pick::Files => files.pick_files(),
            Pick::Target => files.pick_folder().map(|folder| vec![folder]),
        };
        let _ = answer.send(chosen.unwrap_or_default());
        ctx.request_repaint();
    });
    dialog
}

/// Decodes one photo.
pub fn read(i: usize, path: PathBuf, post: Post) {
    thread::spawn(move || {
        let monitor = post.ctx.input(|input| {
            let points = input.viewport().monitor_size?;
            Some(points * input.pixels_per_point)
        });
        let full = photo::read(&path).map(|photo| {
            let (width, height) = photo.pixels.dimensions();
            let size = egui::vec2(width as f32, height as f32);
            // A picture much larger than its place on the screen loses pixels when it is drawn, which looks like
            // detail that is not there. So this one fits the monitor.
            let side = monitor.map_or(SCREEN, |monitor| {
                (size * (monitor / size).min_elem()).max_elem().round() as u32
            });
            let screen = post.picture(&photo.pixels, side.min(SCREEN));
            Arc::new(Full { photo, screen })
        });
        post.send(News::Full(i, full.map_err(|error| format!("{error:#}"))));
    });
}

/// Writes what the owner decided into the diary.
pub fn keep(diary: Arc<Diary>, entries: Vec<Entry>, post: Post) {
    diary.add(entries);
    thread::spawn(move || {
        if let Err(error) = diary.write() {
            post.send(News::Trouble(format!("cannot save your changes: {error}")));
        }
    });
}

/// Writes stars to XMP files or copies photos, as `beaker cull --xmp` and `beaker cull -o` do.
pub fn save(photos: Vec<Source>, fates: Vec<Fate>, target: Target, post: Post) -> Handle {
    start(move |stop| {
        let watch = Watch {
            tell: &|event| post.send(News::Saving(event)),
            stop,
        };
        let saved = save_all(&photos, fates, &target, &watch);
        post.send(News::Saved(saved.map_err(|error| format!("{error:#}"))));
    })
}

fn save_all(
    photos: &[Source],
    mut fates: Vec<Fate>,
    target: &Target,
    watch: &Watch,
) -> Result<Saved> {
    let outputs = match target {
        Target::Stars => Outputs::new(photos, None),
        Target::Folder(folder) => {
            // If the folder is among those that were opened, the copies of an earlier time are among the photos.
            let there = photo::take_results(&mut photos.to_vec(), folder);
            fates.retain(|fate| !there.contains(&photos[fate.photo]));
            ensure!(
                !fates.is_empty(),
                "the photos are already in {}; choose another folder",
                folder.display()
            );
            outputs::create_folder(folder)?;
            outputs::copies(photos, folder)?
        }
    };
    let (mut saved, mut others, mut errors, mut written) = (0, 0, Vec::new(), Vec::new());
    let mut is_stopped = false;
    for (done, fate) in fates.iter().enumerate() {
        let all = fates.len();
        watch.tell(Event::Saving { done, all });
        is_stopped = watch.is_stopped();
        if is_stopped {
            break;
        }
        let photo = &photos[fate.photo];
        let rate = || {
            sidecar::update(photo, &outputs, |sidecar| {
                sidecar.stars = fate.stars;
                sidecar.is_decided = fate.is_decided;
            })
        };
        let result = match target {
            Target::Stars if fate.stars.is_some() => Some(rate()),
            Target::Stars => {
                // Removes the stars that beaker wrote at an earlier time.
                let rated = rate();
                others += usize::from(rated.is_ok());
                rated.err().map(Err)
            }
            Target::Folder(_) if fate.keep => Some(outputs::copy_shot(photo, &outputs)),
            Target::Folder(_) => {
                others += usize::from(outputs::has_copy(photo, &outputs));
                None
            }
        };
        match result {
            Some(Err(error)) => errors.push(format!("{error:#}")),
            result => {
                saved += usize::from(result.is_some());
                written.push(fate.photo);
            }
        }
    }
    let (saved, others_count) = (count(saved, "photo"), count(others, "photo"));
    let mut text = match target {
        Target::Stars if others == 0 => format!("Saved the star ratings of {saved}."),
        Target::Stars => {
            format!("Saved the star ratings of {saved}. {others_count} without a bird got none.")
        }
        Target::Folder(to) if others == 0 => format!("Copied {saved} to {}.", to.display()),
        Target::Folder(to) => {
            format!(
                "Copied {saved} to {}. It also has {others_count} that you no longer keep.",
                to.display()
            )
        }
    };
    if is_stopped {
        text.insert_str(0, "Stopped. ");
    }
    Ok(Saved {
        text,
        errors,
        written: match target {
            Target::Stars => written,
            Target::Folder(_) => Vec::new(),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::RgbImage;
    use std::fs;
    use std::sync::atomic::AtomicBool;
    use std::sync::mpsc::channel;

    /// For news that nobody hears.
    fn post() -> Post {
        Post {
            news: channel().0,
            ctx: egui::Context::default(),
        }
    }

    #[test]
    fn copies_replace_no_file_and_do_not_go_among_the_photos() {
        let (day, best) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let photos = ["a.jpg", "b.jpg", "c.jpg"].map(|name| {
            let path = day.path().join(name);
            fs::write(&path, name).unwrap();
            Source {
                path,
                relative: name.into(),
            }
        });
        fs::write(best.path().join("b.jpg"), "another").unwrap();
        let fates = [(0, true), (1, true), (2, false)].map(|(photo, keep)| Fate {
            photo,
            keep,
            is_decided: false,
            stars: None,
        });
        let copy = |to: &tempfile::TempDir| {
            save_all(
                &photos,
                fates.to_vec(),
                &Target::Folder(to.path().into()),
                &Watch::default(),
            )
        };
        assert_eq!(copy(&best).unwrap().errors.len(), 1);
        let text = |name: &str| fs::read_to_string(best.path().join(name)).unwrap();
        assert_eq!(
            (text("a.jpg"), text("b.jpg")),
            ("a.jpg".into(), "another".into())
        );
        assert_eq!(fs::read_dir(best.path()).unwrap().count(), 2);

        let (stop, empty) = (AtomicBool::new(true), tempfile::tempdir().unwrap());
        let stopped = Watch {
            stop: &stop,
            ..Watch::default()
        };
        let to = Target::Folder(empty.path().into());
        let saved = save_all(&photos, fates.to_vec(), &to, &stopped).unwrap();
        assert!(saved.text.starts_with("Stopped. "));
        assert_eq!(fs::read_dir(empty.path()).unwrap().count(), 0);

        let refused = copy(&day).err().unwrap().to_string();
        assert!(refused.contains("the photos are already in"), "{refused}");
        assert_eq!(fs::read_dir(day.path()).unwrap().count(), 3);
    }

    #[test]
    fn a_folder_of_photos_that_beaker_cannot_read_is_not_empty() {
        let folder = tempfile::tempdir().unwrap();
        let problem = || {
            let found = find(&[folder.path().into()], &Watch::default()).unwrap();
            found.problems[0].1.to_string()
        };
        assert_eq!(problem(), "no photos in this directory");
        fs::write(folder.path().join("a.heic"), "").unwrap();
        assert_eq!(
            problem(),
            "no photos to process, because beaker skipped all the files it found"
        );
    }

    #[test]
    fn folders_are_searched_together_with_those_inside_them() {
        let root = tempfile::tempdir().unwrap();
        for photo in ["a/100/1.jpg", "b/2.jpg", "b/old/3.jpg", "c/no.txt"] {
            let photo = root.path().join(photo);
            fs::create_dir_all(photo.parent().unwrap()).unwrap();
            fs::write(photo, "").unwrap();
        }
        let folders = ["a", "b", "c"].map(|folder| root.path().join(folder));
        let found = find(&folders, &Watch::default()).unwrap();
        let names = Vec::from_iter(found.photos.iter().map(|photo| &photo.relative));
        assert_eq!(names, ["100/1.jpg", "2.jpg", "old/3.jpg"].map(Path::new));
        let (folder, problem) = &found.problems[0];
        assert!(folder.ends_with("c"));
        assert_eq!(problem.to_string(), "no photos in this directory");
    }

    #[test]
    fn copies_among_the_photos_are_not_copied_again() {
        let day = tempfile::tempdir().unwrap();
        let [card, best] = ["card", "best"].map(|name| day.path().join(name));
        fs::create_dir(&card).unwrap();
        fs::write(card.join("a.jpg"), "a").unwrap();
        let copy = |to: &Path| {
            let photos = find(&[day.path().into()], &Watch::default());
            let photos = photos.unwrap().photos;
            let fates = (0..photos.len()).map(|photo| Fate {
                photo,
                keep: true,
                is_decided: false,
                stars: None,
            });
            save_all(
                &photos,
                fates.collect(),
                &Target::Folder(to.into()),
                &Watch::default(),
            )
        };
        // There would be nothing to do, and the choice would count as saved.
        assert!(copy(&card).is_err());
        for _ in 0..3 {
            let saved = copy(&best).unwrap();
            assert!(
                saved.text.starts_with("Copied 1 photo to "),
                "{}",
                saved.text
            );
            assert_eq!(fs::read_dir(&best).unwrap().count(), 1);
        }
    }

    #[test]
    fn a_picture_is_no_larger_than_the_graphics_card_takes() {
        let (post, photo) = (post(), RgbImage::new(5000, 10));
        for (most, side) in [(2048, 2048), (16384, SCREEN)] {
            let card = egui::RawInput {
                max_texture_side: Some(most),
                ..Default::default()
            };
            post.ctx.run_ui(card, |_| {}).textures_delta.clear();
            assert_eq!(post.picture(&photo, SCREEN).resolution()[0], side as usize);
        }
    }

    #[test]
    fn a_whole_photo_is_read_no_larger_than_the_monitor_shows_it() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("upright.png");
        RgbImage::new(400, 600).save(&path).unwrap();
        let (news, heard) = channel();
        let post = Post { news, ..post() };
        let mut input = egui::RawInput::default();
        let viewport = input.viewports.get_mut(&input.viewport_id).unwrap();
        viewport.monitor_size = Some(egui::vec2(300.0, 200.0));
        post.ctx.run_ui(input, |_| {}).textures_delta.clear();
        read(0, path, post);
        let Ok(News::Full(_, Ok(full))) = heard.recv() else {
            panic!("it cannot be read");
        };
        assert_eq!(full.screen.resolution(), [133, 200]);
    }

    #[test]
    fn only_decisions_are_read_back_and_none_is_written_without_its_photo() {
        let folder = tempfile::tempdir().unwrap();
        let day = folder.path().join("day");
        fs::create_dir(&day).unwrap();
        let photos = ["a.jpg", "b.jpg"].map(|name| Source {
            path: day.join(name),
            relative: name.into(),
        });
        let fates = [(0, 1, true), (1, 5, false)].map(|(photo, stars, is_decided)| Fate {
            photo,
            keep: stars == 5,
            is_decided,
            stars: Some(stars),
        });
        for photo in &photos {
            fs::write(&photo.path, "").unwrap();
        }
        let save = || save_all(&photos, fates.to_vec(), &Target::Stars, &Watch::default()).unwrap();
        assert!(save().errors.is_empty());
        let outputs = Outputs::new(&photos, None);
        let read = |photo| sidecar::decided_stars(photo, &outputs);
        assert_eq!(photos.each_ref().map(read), [Some(1), None]);

        // Stars that cannot be taken back.
        fs::remove_file(&photos[1].path).unwrap();
        let birdless = [Fate {
            stars: None,
            ..fates[1]
        }];
        let saved = save_all(
            &photos,
            birdless.to_vec(),
            &Target::Stars,
            &Watch::default(),
        )
        .unwrap();
        assert_eq!(saved.text, "Saved the star ratings of 0 photos.");
        assert_eq!(saved.errors.len(), 1);

        fs::rename(&day, folder.path().join("moved")).unwrap();
        assert_eq!(save().errors.len(), 2);
        assert!(!day.exists());
    }
}
