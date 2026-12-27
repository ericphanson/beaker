//! What takes time, on threads of its own. Each tells the window its `News`, and those that go on by
//! themselves stop when the window drops their `Handle`.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, Sender, SyncSender};
use std::sync::{Arc, OnceLock};
use std::thread;

use anyhow::{bail, ensure, Error, Result};
use beaker::detector::{self, Detector};
use beaker::models::{self, Choice, Role};
use beaker::outputs::{self, Outputs};
use beaker::photo::{self, Found, Photo, Source};
use beaker::pipeline::{self, workers};
use beaker::record::Record;
use beaker::series::Shot;
use beaker::session::{self, Model};
use beaker::species::{self, Namer};
use beaker::watch::{Event, Watch};
use beaker::{count, overlay, sidecar};
use egui::{ColorImage, TextureHandle, TextureOptions};
use image::RgbImage;

use crate::choice::{Fate, Seen};

/// Longest sides of the small picture kept of each photo, and at most of the one shown when all of a
/// photo is in view.
const THUMBNAIL: u32 = 256;
const SCREEN: u32 = 4096;

pub enum News {
    /// What beaker does before and while it judges the photos.
    Doing(Event),
    Found(Arc<Found>),
    /// A photo that was read, and is judged next.
    Read(usize, Seen, TextureHandle),
    Judged(usize, Result<Seen, String>),
    /// This run judged all its photos, or this is why it cannot go on.
    Ended(Stop, Result<(), String>),
    Full(usize, Result<Arc<Full>, String>),
    /// What beaker does before it can name birds.
    Naming(Event),
    /// The names of the birds in a photo.
    Named(usize, String),
    /// No bird can be named.
    Nameless(String),
    /// How many photos are saved.
    Saving(Event),
    Saved(Result<Saved, String>),
}

/// A photo with all its pixels.
pub struct Full {
    pub photo: Photo,
    /// The whole photo, small enough for a graphics card.
    pub screen: TextureHandle,
}

pub struct Saved {
    pub text: String,
    pub errors: Vec<String>,
    pub is_stopped: bool,
}

/// Brings news to the window and wakes it.
#[derive(Clone)]
pub struct Post {
    pub news: Sender<News>,
    pub ctx: egui::Context,
}

impl Post {
    fn send(&self, news: News) {
        // Nobody listens once other photos are open.
        let _ = self.news.send(news);
        self.ctx.request_repaint();
    }

    /// Hands a picture to the graphics card, no larger than the card takes.
    fn picture(&self, pixels: &RgbImage, longest_side: u32) -> TextureHandle {
        let most = self.ctx.input(|input| input.max_texture_side);
        let small = overlay::shrunk(pixels, longest_side.min(most as u32));
        let size = [small.width() as usize, small.height() as usize];
        let image = ColorImage::from_rgb(size, small.as_raw());
        self.ctx
            .load_texture("photo", image, TextureOptions::LINEAR)
    }
}

/// What went wrong, without advice about the command line.
pub fn tell(error: &Error) -> String {
    let text = format!("{error:#}");
    let parts = text.split_inclusive([';', '\n']).enumerate();
    // What went wrong comes first, and may name a folder like "1 May -- Texel".
    let parts = parts.filter(|(k, part)| *k == 0 || !part.contains(" --"));
    let parts: String = parts.map(|(_, part)| part).collect();
    parts.trim_end_matches([';', '\n']).to_string()
}

/// Tells a thread to stop.
pub type Stop = Arc<AtomicBool>;

/// Work that goes on until it is done, or until this is dropped.
pub struct Handle(pub Stop);

impl Drop for Handle {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

fn start(work: impl FnOnce(&Stop) + Send + 'static) -> Handle {
    let stop = Stop::default();
    let handle = Handle(stop.clone());
    thread::spawn(move || work(&stop));
    handle
}

fn open(role: Role, watch: &Watch) -> Result<Model> {
    let file = models::locate(role, &Choice::from_env(role), watch)?;
    Model::open(&file, session::Options::default(), watch)
}

/// How many bytes beaker has to download before it can use its model.
pub fn missing(role: Role) -> Option<u64> {
    models::missing(role, &Choice::from_env(role))
}

/// Finds the photos in `paths` and judges them, as `beaker cull` does.
pub fn find_and_judge(paths: Vec<PathBuf>, post: Post) -> Handle {
    judging(post, move |post, watch| {
        let found = Arc::new(find(&paths, watch)?);
        post.send(News::Found(found.clone()));
        judge_all(&found, 0..found.photos.len(), post, watch)
    })
}

/// Judges some of the photos.
pub fn judge(found: Arc<Found>, photos: Vec<usize>, post: Post) -> Handle {
    judging(post, move |post, watch| {
        judge_all(&found, photos, post, watch)
    })
}

/// Tells what `work` does, and how it ends.
fn judging(post: Post, work: impl FnOnce(&Post, &Watch) -> Result<()> + Send + 'static) -> Handle {
    start(move |stop| {
        let watch = Watch {
            // Opening a model goes on for a while after the stop, when the next run may have begun.
            tell: &|event| {
                if !stop.load(Ordering::Relaxed) {
                    post.send(News::Doing(event));
                }
            },
            stop,
        };
        let result = work(&post, &watch).map_err(|error| tell(&error));
        post.send(News::Ended(stop.clone(), result));
    })
}

/// The photos in `paths`. Cameras put photos in folders inside a folder, so one without photos of its
/// own stands for those inside it.
fn find(paths: &[PathBuf], watch: &Watch) -> Result<Found> {
    let mut found = photo::find(paths, false, None, None, watch)?;
    let is_folder = |(path, _): &mut (String, Error)| Path::new(path).is_dir();
    let empty = Vec::from_iter(found.problems.extract_if(.., is_folder));
    if !empty.is_empty() {
        let inside = |path: &Path| path.join("**");
        let is_empty = |path: &Path| empty.iter().any(|(empty, _)| Path::new(empty) == path);
        // One search for all, which finds each photo only once.
        let paths = paths.iter().map(|path| match is_empty(path) {
            true => inside(path),
            false => path.clone(),
        });
        found = photo::find(&Vec::from_iter(paths), false, None, None, watch)?;
        // The user knows the folder, not the pattern.
        for (path, problem) in empty {
            let inside = inside(Path::new(&path));
            let known = found
                .problems
                .iter_mut()
                .find(|(path, _)| Path::new(path) == inside);
            if let Some(known) = known {
                *known = (path, problem);
            }
        }
    }
    found.keep_shots(None);
    Ok(found)
}

/// A photo to judge.
struct Job {
    index: usize,
    source: Source,
    /// What a line among the opened files says about it.
    record: Record,
}

impl pipeline::Item for Job {
    fn memory(&self) -> Result<f64> {
        self.source.memory()
    }
}

fn judge_all(
    found: &Found,
    photos: impl IntoIterator<Item = usize>,
    post: &Post,
    watch: &Watch,
) -> Result<()> {
    let jobs = photos.into_iter().map(|index| {
        let source = found.photos[index].clone();
        let known = found.known.get(&source.path).cloned();
        Job {
            index,
            record: known.unwrap_or_else(|| Record::new(&source)),
            source,
        }
    });
    let mut jobs = Vec::from_iter(jobs);
    // Those with known birds need not wait for the detector, which may take minutes to download.
    jobs.sort_by_key(|job| job.record.birds.is_none());
    let outputs = Outputs::new(&found.photos, None);
    let detector = OnceLock::new();
    let look = |photo: &Photo| {
        // Meanwhile others are read and shown.
        let detector = detector.get_or_init(|| {
            let detector = open(Role::Detect, watch).and_then(Detector::new);
            if detector.is_err() {
                watch.stop.store(true, Ordering::Relaxed);
            }
            detector
        });
        match detector {
            Ok(detector) => detector.find(photo, detector::Options::default()),
            Err(_) => bail!("there is no detector"),
        }
    };
    pipeline::run(
        jobs.into_iter(),
        workers(None),
        watch,
        |job| {
            let photo = photo::read(&job.source.path)?;
            let mut record = job.record.clone();
            record.check(&photo)?;
            record.note(&photo);
            let seen = Seen {
                shot: Shot::new(&job.source.path, record.taken, record.focal_mm, &[]),
                birds: None,
                size: photo.pixels.dimensions().into(),
                stars: sidecar::decided_stars(&job.source, &outputs),
            };
            let thumbnail = post.picture(&photo.pixels, THUMBNAIL);
            post.send(News::Read(job.index, seen.clone(), thumbnail));
            Ok((photo, seen, record.birds))
        },
        |job, (photo, seen, birds)| {
            let birds = birds.map_or_else(|| look(&photo), Ok)?;
            let Shot {
                taken, focal_mm, ..
            } = seen.shot;
            Ok(Seen {
                shot: Shot::new(&job.source.path, taken, focal_mm, &birds),
                birds: Some(birds),
                ..seen
            })
        },
        |_, job, result| {
            // After a stop, it need not be the photo's fault.
            if result.is_ok() || !watch.is_stopped() {
                let result = result.map_err(|error| tell(&error));
                post.send(News::Judged(job.index, result));
            }
        },
    );
    match detector.into_inner() {
        Some(Err(error)) => Err(error),
        _ => Ok(()),
    }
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
            // The graphics card skips pixels of a picture much larger than its place, which feigns
            // detail. So this one fits the monitor in both directions.
            let side = monitor.map_or(SCREEN, |monitor| {
                (size * (monitor / size).min_elem()).max_elem().round() as u32
            });
            let screen = post.picture(&photo.pixels, side.min(SCREEN));
            Arc::new(Full { photo, screen })
        });
        post.send(News::Full(i, full.map_err(|error| tell(&error))));
    });
}

/// A photo whose birds are to be named.
pub type Unnamed = (usize, Arc<Full>, Seen);

/// Names the birds of each photo it is sent. Only one can wait, because each holds all its pixels.
pub fn name(post: Post) -> (SyncSender<Unnamed>, Handle) {
    let (jobs, photos) = sync_channel::<Unnamed>(1);
    let handle = start(move |stop| {
        let watch = Watch {
            tell: &|event| post.send(News::Naming(event)),
            stop,
        };
        let model = open(Role::Identify, &watch);
        let namer = match model.and_then(|model| Namer::new(model, species::SURE)) {
            Ok(namer) => namer,
            Err(_) if stop.load(Ordering::Relaxed) => return,
            Err(error) => return post.send(News::Nameless(tell(&error))),
        };
        for (i, full, seen) in photos {
            let mut birds = seen.birds.unwrap_or_default();
            let names = namer.name(&full.photo, seen.shot.taken, &mut birds, None, false);
            let text = names.map_or_else(|error| tell(&error), |_| species::line(&birds));
            post.send(News::Named(i, text));
        }
    });
    (jobs, handle)
}

/// Where the choice goes.
pub enum Target {
    Stars,
    Folder(PathBuf),
}

/// Writes down what `beaker cull --xmp` or `--copy-to` would.
pub fn save(photos: Vec<Source>, fates: Vec<Fate>, target: Target, post: Post) -> Handle {
    start(move |stop| {
        let watch = Watch {
            tell: &|event| post.send(News::Saving(event)),
            stop,
        };
        let saved = save_all(&photos, fates, &target, &watch);
        post.send(News::Saved(saved.map_err(|error| tell(&error))));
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
            // If the folder is among what was opened, so are the copies made earlier.
            let there = photo::take_results(&mut photos.to_vec(), folder);
            fates.retain(|fate| !there.contains(&photos[fate.photo]));
            ensure!(
                !fates.is_empty(),
                "the photos are in {} already; copy them to another folder",
                folder.display()
            );
            outputs::copies(photos, folder)?
        }
    };
    let (mut saved, mut others, mut errors) = (0, 0, Vec::new());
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
                // Takes back stars from an earlier time.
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
            Some(Err(error)) => errors.push(tell(&error)),
            result => saved += usize::from(result.is_some()),
        }
    }
    let (saved, others_count) = (count(saved, "photo"), count(others, "photo"));
    let mut text = match target {
        Target::Stars if others == 0 => format!("Wrote the stars of {saved}."),
        Target::Stars => {
            format!("Wrote the stars of {saved}. {others_count} without a bird got none.")
        }
        Target::Folder(to) if others == 0 => format!("{} has {saved} to keep.", to.display()),
        Target::Folder(to) => {
            format!(
                "{} has {saved} to keep, and {others_count} not to keep.",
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
        is_stopped,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::mpsc::channel;

    /// For news that nobody hears.
    fn post() -> Post {
        Post {
            news: channel().0,
            ctx: egui::Context::default(),
        }
    }

    #[test]
    fn errors_do_not_speak_of_the_command_line() {
        for (error, told) in [
            ("no; use --this, or --that", "no"),
            ("a: b\nGo on, or --go.", "a: b"),
            ("a--b; c", "a--b; c"),
            ("a -- b/c.xmp: d; use --this", "a -- b/c.xmp: d"),
        ] {
            assert_eq!(tell(&anyhow::anyhow!(error)), told);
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
        assert!(saved.is_stopped && saved.text.starts_with("Stopped. "));
        assert_eq!(fs::read_dir(empty.path()).unwrap().count(), 0);

        let refused = copy(&day).err().unwrap().to_string();
        assert!(refused.contains("copy them to another folder"), "{refused}");
        assert_eq!(fs::read_dir(day.path()).unwrap().count(), 3);
    }

    #[test]
    fn each_folder_is_searched_as_if_it_were_opened_alone() {
        let root = tempfile::tempdir().unwrap();
        for photo in ["a/100/1.jpg", "b/2.jpg", "b/old/3.jpg", "c/no.txt"] {
            let photo = root.path().join(photo);
            fs::create_dir_all(photo.parent().unwrap()).unwrap();
            fs::write(photo, "").unwrap();
        }
        let folders = ["a", "b", "c"].map(|folder| root.path().join(folder));
        let found = find(&folders, &Watch::default()).unwrap();
        let names = Vec::from_iter(found.photos.iter().map(|photo| &photo.relative));
        assert_eq!(names, [Path::new("100/1.jpg"), Path::new("2.jpg")]);
        let (folder, problem) = &found.problems[0];
        assert!(folder.ends_with("c"));
        assert_eq!(tell(problem), "no photos in this folder");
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
                saved.text.ends_with("has 1 photo to keep."),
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
            let _ = post.ctx.run(card, |_| {});
            assert_eq!(post.picture(&photo, SCREEN).size()[0], side as usize);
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
        let _ = post.ctx.run(input, |_| {});
        read(0, path, post);
        let Ok(News::Full(_, Ok(full))) = heard.recv() else {
            panic!("it cannot be read");
        };
        assert_eq!(full.screen.size(), [133, 200]);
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
        assert_eq!(saved.text, "Wrote the stars of 0 photos.");
        assert_eq!(saved.errors.len(), 1);

        fs::rename(&day, folder.path().join("moved")).unwrap();
        assert_eq!(save().errors.len(), 2);
        assert!(!day.exists());
    }
}
