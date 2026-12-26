//! What takes time, on threads of its own. Each tells the window its `News`, and those that go on by
//! themselves stop when the window no longer listens.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Sender};
use std::sync::Arc;
use std::thread;

use anyhow::{Error, Result};
use beaker::commands::{cull, identify, workers};
use beaker::detector::{self, Bird, Detector};
use beaker::models::{self, Role};
use beaker::outputs::Outputs;
use beaker::photo::{self, Found, Photo, Source};
use beaker::report::{count, Findings};
use beaker::session::{self, Model};
use beaker::species::Namer;
use beaker::{overlay, pipeline, sidecar};
use egui::{ColorImage, TextureHandle, TextureOptions};
use image::RgbImage;

use crate::choice::{Fate, Seen};

/// Longest sides of the small picture kept of each photo, and of the one shown when all of a photo is
/// in view.
const THUMBNAIL: u32 = 256;
const SCREEN: u32 = 2560;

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

    fn picture(&self, pixels: &RgbImage, longest_side: u32) -> TextureHandle {
        let small = overlay::shrunk(pixels, longest_side);
        let size = [small.width() as usize, small.height() as usize];
        let image = ColorImage::from_rgb(size, small.as_raw());
        self.ctx
            .load_texture("photo", image, TextureOptions::LINEAR)
    }
}

/// What went wrong, without advice about the command line.
fn tell(error: &Error) -> String {
    let text = format!("{error:#}");
    let parts = text.split_inclusive([';', '\n']);
    let parts: String = parts.filter(|part| !part.contains(" --")).collect();
    parts.trim_end_matches([';', '\n']).to_string()
}

fn open(role: Role) -> Result<Model> {
    let file = models::locate(role, &models::Choice::default())?;
    Model::open(&file, session::Options::default())
}

/// Finds the photos in `paths` and judges them, as `beaker cull` does.
pub fn judge(paths: Vec<PathBuf>, post: Post) {
    thread::spawn(move || {
        if let Err(error) = judge_all(&paths, &post) {
            post.send(News::Stopped(tell(&error)));
        }
    });
}

fn judge_all(paths: &[PathBuf], post: &Post) -> Result<()> {
    let mut found = photo::find(paths, false, None);
    if found.photos.is_empty() {
        // Cameras put photos in folders inside a folder.
        found = photo::find(paths, true, None);
    }
    found.keep_shots(None);
    let photos = found.photos.clone();
    if !post.send(News::Found(found)) || photos.is_empty() {
        return Ok(());
    }
    let mut detector = Detector::new(open(Role::Detect)?)?;
    let outputs = Outputs::new(&photos, None);
    let cancel = AtomicBool::new(false);
    pipeline::run(
        &photos,
        workers(None),
        &cancel,
        |source| photo::read(&source.path),
        |_, photo| {
            let birds = detector.find(&photo.pixels, detector::Options::default())?;
            Ok((photo, birds))
        },
        |source, (photo, birds)| {
            let seen = Seen {
                look: cull::look(&photo, source, &birds, false)?,
                birds,
                size: photo.pixels.dimensions().into(),
                stars: sidecar::decided_stars(source, &outputs),
            };
            Ok((seen, post.picture(&photo.pixels, THUMBNAIL)))
        },
        |i, _, result| {
            let news = News::Judged(i, result.map_err(|error| tell(&error)));
            if !post.send(news) {
                cancel.store(true, Ordering::Relaxed);
            }
        },
    );
    post.send(News::Done);
    Ok(())
}

/// Decodes one photo.
pub fn read(i: usize, path: PathBuf, post: Post) {
    thread::spawn(move || {
        let full = photo::read(&path).map(|photo| {
            let screen = post.picture(&photo.pixels, SCREEN);
            Arc::new(Full { photo, screen })
        });
        post.send(News::Read(i, full.map_err(|error| tell(&error))));
    });
}

/// Names the birds of each photo it is sent.
pub fn name(post: Post) -> Sender<(usize, Arc<Full>, Vec<Bird>)> {
    let (jobs, photos) = channel::<(usize, Arc<Full>, Vec<Bird>)>();
    thread::spawn(move || {
        let namer = open(Role::Identify).and_then(|model| Namer::new(model, identify::SURE));
        let mut namer = match namer {
            Ok(namer) => namer,
            Err(error) => {
                post.send(News::Nameless(tell(&error)));
                return;
            }
        };
        for (i, full, birds) in photos {
            let names = identify::name(&mut namer, &full.photo, birds, None, false);
            let text = names.map_or_else(|error| tell(&error), |names| names.line());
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
        let saved = save_all(&photos, &fates, &target, &post);
        post.send(News::Saved(saved.map_err(|error| tell(&error))));
    });
}

fn save_all(photos: &[Source], fates: &[Fate], target: &Target, post: &Post) -> Result<Saved> {
    let outputs = match target {
        Target::Stars => Outputs::new(photos, None),
        Target::Folder(folder) => cull::copies(photos, folder)?,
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
            Target::Folder(_) if fate.keep => Some(cull::copy_shot(photo, &outputs)),
            Target::Folder(_) => {
                others += usize::from(cull::has_copy(photo, &outputs));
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

    #[test]
    fn errors_do_not_speak_of_the_command_line() {
        for (error, told) in [
            ("no; use --this, or --that", "no"),
            ("a: b\nGo on, or --go.", "a: b"),
            ("a--b; c", "a--b; c"),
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
        let post = Post {
            news: channel().0,
            ctx: egui::Context::default(),
        };
        let copy = |to: &tempfile::TempDir| {
            save_all(&photos, &fates, &Target::Folder(to.path().into()), &post)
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
        let post = Post {
            news: channel().0,
            ctx: egui::Context::default(),
        };
        let save = || save_all(&photos, &fates, &Target::Stars, &post).unwrap();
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
        let saved = save_all(&photos, &birdless, &Target::Stars, &post).unwrap();
        assert_eq!(saved.text, "Wrote the stars of 0 photos.");
        assert_eq!(saved.errors.len(), 1);

        fs::rename(&day, folder.path().join("moved")).unwrap();
        assert_eq!(save().errors.len(), 2);
        assert!(!day.exists());
    }
}
