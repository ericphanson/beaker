//! Saves files natively, with the same names and the same care for other files as the command.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use std::thread;

use anyhow::{ensure, Context, Result};
use beaker::count;
use beaker::cutout::Cutter;
use beaker::mark::Origin;
use beaker::models::{self, Choice, Role};
use beaker::outputs::{self, Outputs};
use beaker::photo;
use beaker::session::{self, Model};
use beaker::sidecar;
use beaker::watch::{Event, Watch};

use super::super::{Job, News, Options, Post, Saved};
use super::{start, Handle};
use crate::save::{Called, Part, Plan, Shot, What};

/// Photos that are open at the same time.
const WORKERS: usize = 4;

/// Writes XMP files next to the photos, and everything else into the folder.
pub fn save(mut job: Job, folder: Option<PathBuf>, post: Post) -> Handle {
    let hands = post.hands.clone();
    start(&*hands, "file", move |stop| {
        let watch = Watch {
            tell: &|event| post.send(News::Saving(event)),
            stop,
        };
        let saved = save_all(&mut job, folder.as_deref(), &watch);
        post.send(News::Saved(saved.map_err(|error| format!("{error:#}"))));
    })
}

fn save_all(job: &mut Job, folder: Option<&Path>, watch: &Watch) -> Result<Saved> {
    if let (What::Photos, Some(folder)) = (job.plan.what, folder) {
        // If the folder is among those that were opened, the copies of an earlier time are among the photos.
        let there = photo::take_results(&mut job.photos.clone(), folder);
        job.shots.retain(|shot| !there.contains(&shot.source()));
        ensure!(
            !job.shots.is_empty(),
            "the photos are already in {}; choose another folder",
            folder.display()
        );
    }
    Saver::new(job, folder, watch)?.save()
}

struct Saver<'a> {
    job: &'a Job,
    folder: Option<&'a Path>,
    outputs: Outputs,
    /// For each of the shots.
    names: Vec<Vec<String>>,
    cutter: Option<Cutter>,
    watch: &'a Watch<'a>,
}

impl<'a> Saver<'a> {
    fn new(job: &'a Job, folder: Option<&'a Path>, watch: &'a Watch<'a>) -> Result<Self> {
        if let Some(folder) = folder {
            outputs::create_folder(folder)?;
        }
        let Plan { what, called, .. } = job.plan;
        let outputs = match folder {
            Some(folder) if what == What::Photos && called == Called::AsBefore => {
                outputs::copies(&job.photos, folder)?
            }
            _ => Outputs::new(&job.photos, folder),
        };
        let cutter = job.plan.role().map(|role| open(role, &job.options, watch));
        Ok(Self {
            job,
            folder,
            outputs,
            names: job.plan.names(&job.shots),
            cutter: cutter.transpose()?,
            watch,
        })
    }

    fn save(&self) -> Result<Saved> {
        let (plan, shots) = (&self.job.plan, &self.job.shots);
        let to = self.folder.map(|folder| folder.display().to_string());
        let to = to.map(|to| format!(" to {to}")).unwrap_or_default();
        if let Some((name, bytes)) = plan.sum(shots) {
            let folder = self.folder.unwrap_or(Path::new(""));
            let path = free(folder, &name, |path| !path.exists());
            outputs::save_bytes(&path, &bytes, |path| !path.exists())?;
            return Ok(Saved {
                text: format!("Saved {}.", path.display()),
                ..Saved::default()
            });
        }
        let next = AtomicUsize::new(0);
        let results = Mutex::new(Vec::new());
        let all = shots.len();
        let work = || loop {
            let k = next.fetch_add(1, Ordering::Relaxed);
            let Some(shot) = shots.get(k).filter(|_| !self.watch.is_stopped()) else {
                return;
            };
            let error = self.save_one(k, shot).err();
            let mut results = results.lock().unwrap_or_else(PoisonError::into_inner);
            results.push((k, error.map(|error| format!("{error:#}"))));
            let done = results.len();
            self.watch.tell(Event::Saving { done, all });
        };
        self.watch.tell(Event::Saving { done: 0, all });
        thread::scope(|scope| {
            for _ in 0..if plan.what.is_picture() { WORKERS } else { 1 } {
                scope.spawn(work);
            }
        });
        let mut results = results.into_inner().unwrap_or_else(PoisonError::into_inner);
        results.sort_unstable();
        let is_stopped = results.len() < all;
        let (written, errors): (Vec<_>, Vec<_>) =
            results.into_iter().partition(|(_, error)| error.is_none());
        let written = Vec::from_iter(written.into_iter().map(|(k, _)| shots[k].clone()));
        let what = plan.count(&written);
        let start = if is_stopped { "Stopped. " } else { "" };
        let mut text = format!("{start}Saved {what}{to}.");
        let others = self.others();
        if others > 0 {
            let others = count(others, "photo");
            text += &format!(" It also has {others} from before that you no longer keep.");
        }
        let has_stars = plan.what == What::Ratings && plan.stars;
        // Only stars of the owner's are read back.
        let decided = |shot: &Shot| shot.stars.filter(|_| shot.is_decided);
        let written = written.iter().map(|shot| (shot.photo, decided(shot)));
        Ok(Saved {
            text,
            errors: errors.into_iter().filter_map(|(_, error)| error).collect(),
            written: written.filter(|_| has_stars).collect(),
        })
    }

    /// The copies in the folder that would not be made now.
    fn others(&self) -> usize {
        let Plan {
            what, called, part, ..
        } = self.job.plan;
        if what != What::Photos || called != Called::AsBefore || part != Part::Best {
            return 0;
        }
        let paths = self.job.shots.iter().map(|shot| &shot.path);
        let saved = HashSet::<&PathBuf>::from_iter(paths);
        let others = self.job.photos.iter();
        let others = others.filter(|photo| !saved.contains(&photo.path));
        others
            .filter(|photo| outputs::has_copy(photo, &self.outputs))
            .count()
    }

    fn save_one(&self, k: usize, shot: &Shot) -> Result<()> {
        let (plan, source) = (&self.job.plan, shot.source());
        match (plan.what, self.folder) {
            (What::Ratings, _) => {
                return sidecar::update(&source, &self.outputs, |file| shot.fill(plan, file));
            }
            (What::Photos, None) => return Ok(()),
            (What::Photos, Some(_)) if plan.called == Called::AsBefore => {
                return outputs::copy_shot(&source, &self.outputs);
            }
            (What::Photos, Some(folder)) => {
                // Without the numbers of this save, because the copy can be there from an earlier one.
                let names = plan.names(std::slice::from_ref(shot));
                let to = free(folder, &names[0][0], |to| {
                    !to.exists() || outputs::is_copy(&source.path, to).unwrap_or(false)
                });
                fs::create_dir_all(photo::parent(&to))?;
                return outputs::copy_shot_as(&source, &to);
            }
            _ => {}
        }
        let photo = photo::read(&shot.path)?;
        shot.record.check(&photo)?;
        let mask = self.cutter.as_ref();
        let mask = mask.map(|cutter| cutter.mask(&photo, Some(&shot.boxes())));
        let pictures = plan.pictures(shot, &photo, mask.transpose()?);
        let pictures = pictures.with_context(|| shot.path.display().to_string())?;
        for (((end, extension), picture), name) in pictures.into_iter().zip(&self.names[k]) {
            let origin = |path: &Path| Origin::new(Some(path), &shot.path, photo.taken);
            let path = match (plan.called, self.folder) {
                (Called::BySpecies | Called::InFolders, Some(folder)) => {
                    let path = folder.join(name);
                    fs::create_dir_all(photo::parent(&path))?;
                    free(folder, name, |path| origin(path).may_write(path))
                }
                _ => {
                    self.outputs.create_subfolder(&source)?;
                    self.outputs.path(&source, photo.taken, &end, extension)
                }
            };
            let may_write = |path: &Path| origin(path).may_write(path);
            outputs::save(&path, &picture, Some(&photo), may_write)?;
        }
        Ok(())
    }
}

/// The first path in `folder` that may be written: `name`, or the same with a number.
fn free(folder: &Path, name: &str, may_write: impl Fn(&Path) -> bool) -> PathBuf {
    let (stem, extension) = name.rsplit_once('.').unwrap_or((name, ""));
    let others = (2..).map(|k| format!("{stem}-{k}.{extension}"));
    let names = std::iter::once(name.to_string()).chain(others);
    let mut paths = names.map(|name| folder.join(name));
    paths.find(|path| may_write(path)).unwrap_or_default()
}

fn open(role: Role, options: &Options, watch: &Watch) -> Result<Cutter> {
    let session = session::Options {
        device: options.device,
        threads: options.threads,
    };
    let file = models::locate(role, &Choice::from_env(role), watch)?;
    Cutter::new(Model::open(&file, session, watch)?)
}

#[cfg(test)]
mod tests {
    use beaker::photo::Source;
    use image::RgbImage;

    use super::*;
    use crate::collection::tests::{bird, record, MAGPIE};
    use crate::collection::{Collection, Edit};

    /// The photos `a.png`, `b.png` and so on with a bird in each, with these stars.
    fn job(folder: &Path, stars: &[Option<u8>], plan: Plan) -> Job {
        fs::create_dir_all(folder).unwrap();
        let photos = Vec::from_iter((0..stars.len()).map(|k| {
            let name = format!("{}.png", char::from(b'a' + k as u8));
            let path = folder.join(&name);
            if !path.exists() {
                let gray = image::Rgb([90 + k as u8; 3]);
                RgbImage::from_pixel(600, 400, gray).save(&path).unwrap();
            }
            Source {
                path,
                relative: name.into(),
            }
        }));
        let mut collection = Collection::new(photos.clone());
        for (k, photo) in photos.iter().enumerate() {
            let day = (2026, 7, 1 + k as u32);
            let birds = vec![bird(Some(MAGPIE), 5.0, 0.0)];
            collection.note(k, record(photo, day, 0, birds));
        }
        let own = stars.iter().enumerate();
        collection.edit(Edit {
            stars: own.map(|(photo, stars)| (photo, *stars)).collect(),
            ..Edit::default()
        });
        collection.refresh();
        let items = (0..photos.len()).flat_map(|photo| collection.items(photo));
        Job {
            shots: crate::save::shots(&collection, &Vec::from_iter(items), &plan),
            plan,
            options: Options::default(),
            photos,
        }
    }

    fn run(job: &mut Job, folder: Option<&Path>) -> Saved {
        save_all(job, folder, &Watch::default()).unwrap()
    }

    fn files(folder: &Path) -> Vec<String> {
        let files = fs::read_dir(folder).unwrap().flatten();
        let names = files.map(|file| file.file_name().to_string_lossy().into_owned());
        let mut names = Vec::from_iter(names);
        names.sort();
        names
    }

    #[test]
    fn only_the_best_are_copied_and_no_file_is_replaced() {
        let folder = tempfile::tempdir().unwrap();
        let (day, best) = (folder.path().join("day"), folder.path().join("best"));
        let plan = Plan {
            part: Part::Best,
            ..Plan::default()
        };
        fs::create_dir(&best).unwrap();
        fs::write(best.join("a.png"), "mine").unwrap();
        let stars = [Some(5), Some(5), Some(1)];
        let saved = run(&mut job(&day, &stars, plan.clone()), Some(&best));
        assert!(
            saved.text.starts_with("Saved 1 photo to "),
            "{}",
            saved.text
        );
        assert!(saved.errors[0].contains("a.png"), "{:?}", saved.errors);
        assert_eq!(fs::read_to_string(best.join("a.png")).unwrap(), "mine");
        assert_eq!(files(&best), ["a.png", "b.png"]);

        let stars = [None, Some(1), Some(1)];
        fs::remove_file(best.join("a.png")).unwrap();
        let saved = run(&mut job(&day, &stars, plan), Some(&best));
        let others = "It also has 1 photo from before that you no longer keep.";
        assert!(saved.text.ends_with(others), "{}", saved.text);
        assert!(save_all(
            &mut job(&day, &[Some(5)], Plan::default()),
            Some(&day),
            &Watch::default()
        )
        .is_err());
    }

    #[test]
    fn crops_can_be_called_after_their_species() {
        let folder = tempfile::tempdir().unwrap();
        let (day, to) = (folder.path().join("day"), folder.path().join("to"));
        let mut plan = Plan {
            what: What::Birds,
            ..Plan::default()
        };
        assert!(run(&mut job(&day, &[None, None], plan.clone()), Some(&to))
            .errors
            .is_empty());
        let first = files(&to);
        assert_eq!(first, ["a_crop-bird.jpg", "b_crop-bird.jpg"]);
        // The same files are replaced, and others get another name.
        plan.called = Called::InFolders;
        for _ in 0..2 {
            run(&mut job(&day, &[None], plan.clone()), Some(&to));
        }
        assert_eq!(files(&to.join("Eurasian Magpie")), ["a_crop-bird.jpg"]);
        fs::write(to.join("Eurasian Magpie/a_crop-bird.jpg"), "mine").unwrap();
        run(&mut job(&day, &[None], plan), Some(&to));
        assert_eq!(
            files(&to.join("Eurasian Magpie")),
            ["a_crop-bird-2.jpg", "a_crop-bird.jpg"]
        );
        let mut names = Plan {
            what: What::Names,
            ..Plan::default()
        };
        for is_text in [false, false, true] {
            names.is_text = is_text;
            run(&mut job(&day, &[None], names.clone()), Some(&to));
        }
        let texts = files(&to)
            .into_iter()
            .filter(|file| file.starts_with("names"));
        assert_eq!(
            Vec::from_iter(texts),
            ["names-2.csv", "names.csv", "names.txt"]
        );
    }

    #[test]
    fn only_decisions_are_read_back_and_none_is_written_without_its_photo() {
        let folder = tempfile::tempdir().unwrap();
        let day = folder.path().join("day");
        let plan = Plan {
            what: What::Ratings,
            ..Plan::default()
        };
        let mut job = job(&day, &[Some(1), None], plan);
        assert_eq!(run(&mut job, None).written, [(0, Some(1)), (1, None)]);
        let outputs = Outputs::new(&job.photos, None);
        let read = |photo: &Source| sidecar::decided_stars(photo, &outputs);
        assert_eq!(Vec::from_iter(job.photos.iter().map(read)), [Some(1), None]);
        let xmp = fs::read_to_string(day.join("b.xmp")).unwrap();
        assert!(
            xmp.contains("Rating=\"5\"") && xmp.contains("Magpie"),
            "{xmp}"
        );
        fs::remove_file(&job.photos[1].path).unwrap();
        fs::remove_file(day.join("b.xmp")).unwrap();
        assert_eq!(run(&mut job, None).errors.len(), 1);
    }

    #[test]
    fn a_copy_from_before_keeps_its_name() {
        let folder = tempfile::tempdir().unwrap();
        let to = folder.path().join("to");
        let plan = Plan {
            called: Called::BySpecies,
            ..Plan::default()
        };
        let days = ["day1", "day2"].map(|day| {
            let day = folder.path().join(day);
            job(&day, &[None], plan.clone());
            day
        });
        let other = RgbImage::from_pixel(600, 400, image::Rgb([7; 3]));
        other.save(days[0].join("a.png")).unwrap();
        for day in [&days[1], &days[0], &days[1], &days[0]] {
            let saved = run(&mut job(day, &[None], plan.clone()), Some(&to));
            assert!(saved.errors.is_empty(), "{:?}", saved.errors);
        }
        let names = ["Eurasian Magpie a-2.png", "Eurasian Magpie a.png"];
        assert_eq!(files(&to), names);
        let first = fs::read(to.join(names[1])).unwrap();
        assert_eq!(first, fs::read(days[1].join("a.png")).unwrap());
    }
}
