//! What takes time, on threads of its own. Each tells the window its `News`, and those that go on by
//! themselves stop when the window no longer listens.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, Sender, SyncSender};
use std::sync::Arc;
use std::{slice, thread};

use anyhow::{ensure, Error, Result};
use beaker::detector::{self, Bird, Detector};
use beaker::models::{self, Choice, Role};
use beaker::outputs::{self, Outputs};
use beaker::photo::{self, Found, Photo, Source};
use beaker::pipeline::{self, Workers};
use beaker::series::Shot;
use beaker::session::{self, Model};
use beaker::species::{self, Namer};
use beaker::watch::Watch;
use beaker::{count, overlay, sidecar};
use egui::{ColorImage, TextureHandle, TextureOptions};
use image::RgbImage;

use crate::choice::{Fate, Seen};

/// Longest sides of the small picture kept of each photo, and at most of the one shown when all of a
/// photo is in view.
const THUMBNAIL: u32 = 256;
const SCREEN: u32 = 4096;

pub enum News {
    Found(Found),
    Judged(usize, Result<(Seen, TextureHandle), String>),
    /// All photos are judged.
    Done,
    /// No photo can be judged.
    Stopped(String),
    Read(usize, Result<Arc<Full>, String>),
    /// The names of the birds in a photo.
    Named(usize, String),
    /// No bird can be named.
    Nameless(String),
    /// The share of the photos that is saved.
    Saving(f32),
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
}

/// Brings news to the window and wakes it.
#[derive(Clone)]
pub struct Post {
    pub news: Sender<News>,
    pub ctx: egui::Context,
}

impl Post {
    /// `false` when nobody listens any more.
    fn send(&self, news: News) -> bool {
        let is_heard = self.news.send(news).is_ok();
        self.ctx.request_repaint();
        is_heard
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

fn open(role: Role) -> Result<Model> {
    let watch = Watch::default();
    let file = models::locate(role, &Choice::from_env(role), &watch)?;
    Model::open(&file, session::Options::default(), &watch)
}

/// How many bytes of a model are here, and how many it has, if it is not here yet.
pub fn missing(role: Role) -> Option<(u64, u64)> {
    models::missing(role, &Choice::from_env(role))
}

/// Finds the photos in `paths` and judges them, as `beaker cull` does.
pub fn judge(paths: Vec<PathBuf>, post: Post) {
    thread::spawn(move || {
        if let Err(error) = judge_all(&paths, &post) {
            post.send(News::Stopped(tell(&error)));
        }
    });
}

/// The photos in `paths`. Cameras put photos in folders inside a folder, so one without photos of its
/// own stands for those inside it.
fn find(paths: &[PathBuf]) -> Result<Found> {
    let watch = Watch::default();
    let mut found = photo::find(paths, false, None, None, &watch)?;
    if !found.problems.is_empty() {
        let leads_nowhere = |path: &PathBuf, recursive| {
            let found = photo::find(slice::from_ref(path), recursive, None, None, &watch);
            found.is_ok_and(|found| found.photos.is_empty())
        };
        // One search for all, which finds each photo only once.
        let paths = paths.iter().map(|path| {
            if leads_nowhere(path, false) && !leads_nowhere(path, true) {
                path.join("**")
            } else {
                path.clone()
            }
        });
        found = photo::find(&Vec::from_iter(paths), false, None, None, &watch)?;
    }
    found.keep_shots(None);
    Ok(found)
}

fn judge_all(paths: &[PathBuf], post: &Post) -> Result<()> {
    let found = find(paths)?;
    let photos = found.photos.clone();
    if !post.send(News::Found(found)) || photos.is_empty() {
        return Ok(());
    }
    let mut detector = Detector::new(open(Role::Detect)?)?;
    let outputs = Outputs::new(&photos, None);
    let stop = AtomicBool::new(false);
    let watch = Watch {
        stop: &stop,
        ..Watch::default()
    };
    pipeline::run(
        photos.into_iter(),
        Workers::new(None),
        &watch,
        |source| photo::read(&source.path),
        |_, photo| {
            let birds = detector.find(&photo, detector::Options::default())?;
            Ok((photo, birds))
        },
        |source, (photo, birds)| {
            let seen = Seen {
                shot: Shot::new(&source.path, photo.taken, photo.focal_mm, &birds),
                birds,
                size: photo.pixels.dimensions().into(),
                stars: sidecar::decided_stars(source, &outputs),
            };
            Ok((seen, post.picture(&photo.pixels, THUMBNAIL)))
        },
        |i, _, result| {
            let news = News::Judged(i, result.map_err(|error| tell(&error)));
            if !post.send(news) {
                stop.store(true, Ordering::Relaxed);
            }
        },
    );
    post.send(News::Done);
    Ok(())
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
        post.send(News::Read(i, full.map_err(|error| tell(&error))));
    });
}

/// A photo whose birds are to be named.
pub type Unnamed = (usize, Arc<Full>, Vec<Bird>);

/// Names the birds of each photo it is sent. Only one can wait, because each holds all its pixels.
pub fn name(post: Post) -> SyncSender<Unnamed> {
    let (jobs, photos) = sync_channel::<Unnamed>(1);
    thread::spawn(move || {
        let namer = open(Role::Identify).and_then(|model| Namer::new(model, species::SURE));
        let mut namer = match namer {
            Ok(namer) => namer,
            Err(error) => {
                post.send(News::Nameless(tell(&error)));
                return;
            }
        };
        for (i, full, mut birds) in photos {
            let names = namer.name(&full.photo, full.photo.taken, &mut birds, None, false);
            let text = names.map_or_else(|error| tell(&error), |_| species::line(&birds));
            post.send(News::Named(i, text));
        }
    });
    jobs
}

/// Where the choice goes.
pub enum Target {
    Stars,
    Folder(PathBuf),
}

/// Writes down what `beaker cull --xmp` or `--copy-to` would.
pub fn save(photos: Vec<Source>, fates: Vec<Fate>, target: Target, post: Post) {
    thread::spawn(move || {
        let saved = save_all(&photos, fates, &target, &post);
        post.send(News::Saved(saved.map_err(|error| tell(&error))));
    });
}

fn save_all(
    photos: &[Source],
    mut fates: Vec<Fate>,
    target: &Target,
    post: &Post,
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
    for (k, fate) in fates.iter().enumerate() {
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
        post.send(News::Saving((k + 1) as f32 / fates.len() as f32));
    }
    let (saved, others_count) = (count(saved, "photo"), count(others, "photo"));
    let text = match target {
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
    Ok(Saved { text, errors })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::Path;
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
                &post(),
            )
        };
        assert_eq!(copy(&best).unwrap().errors.len(), 1);
        let text = |name: &str| fs::read_to_string(best.path().join(name)).unwrap();
        assert_eq!(
            (text("a.jpg"), text("b.jpg")),
            ("a.jpg".into(), "another".into())
        );
        assert_eq!(fs::read_dir(best.path()).unwrap().count(), 2);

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
        let found = find(&["a", "b", "c"].map(|folder| root.path().join(folder))).unwrap();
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
            let photos = find(&[day.path().into()]).unwrap().photos;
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
                &post(),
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
        let Ok(News::Read(_, Ok(full))) = heard.recv() else {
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
        let save = || save_all(&photos, fates.to_vec(), &Target::Stars, &post()).unwrap();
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
        let saved = save_all(&photos, birdless.to_vec(), &Target::Stars, &post()).unwrap();
        assert_eq!(saved.text, "Wrote the stars of 0 photos.");
        assert_eq!(saved.errors.len(), 1);

        fs::rename(&day, folder.path().join("moved")).unwrap();
        assert_eq!(save().errors.len(), 2);
        assert!(!day.exists());
    }
}
