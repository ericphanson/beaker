//! The window: what is open, and how to open something else.

use std::path::PathBuf;
use std::sync::mpsc::Receiver;

use beaker::models::Role;
use beaker::watch::megabytes;
use egui::{Event, Key, Modifiers, RichText, ViewportCommand};

use crate::choice::Choice;
use crate::photos::{answer, ask, quiet, Photos};
use crate::recent::{title, Recent};
use crate::style::{GROUND, PANEL, TEXT};
use crate::work::missing;

#[derive(Default)]
pub struct App {
    photos: Option<Photos>,
    recent: Recent,
    dialog: Option<Receiver<Vec<PathBuf>>>,
    /// What waits until all is saved, or for an answer about what is not.
    leaving: Option<Leaving>,
}

enum Leaving {
    Close,
    Open(Vec<PathBuf>),
}

impl App {
    pub fn new(ctx: &egui::Context, paths: Vec<PathBuf>, recent: Recent) -> Self {
        crate::style::apply(ctx);
        // In the options for the window, X11 takes no notice of it.
        ctx.send_viewport_cmd(ViewportCommand::Maximized(true));
        let mut app = Self {
            recent,
            ..Self::default()
        };
        app.open(paths, ctx);
        app
    }

    fn open(&mut self, paths: Vec<PathBuf>, ctx: &egui::Context) {
        if paths.is_empty() {
            return;
        }
        let absolute = |path: &PathBuf| std::path::absolute(path).unwrap_or(path.clone());
        // The list is a convenience, and no reason to keep someone from their photos.
        let _ = self.recent.add(paths.iter().map(absolute).collect());
        self.photos = Some(Photos::open(paths, ctx));
    }

    fn is_saving(&self) -> bool {
        self.photos.as_ref().is_some_and(Photos::is_saving)
    }

    /// Whether something would be lost. Who closes the window without a decision has only looked. But
    /// something else can be dropped on it by mistake, when beaker has judged photos for an hour.
    fn loses(&self, leaving: &Leaving) -> bool {
        let is_closed = matches!(leaving, Leaving::Close);
        let is_lost = |choice: &Choice| choice.is_unsaved() && (choice.has_decided() || !is_closed);
        let photos = self.photos.as_ref();
        self.is_saving() || photos.is_some_and(|photos| is_lost(&photos.choice))
    }

    /// The ways to open something, as buttons.
    fn ways_to_open(&mut self, ui: &mut egui::Ui) {
        let folder = ui.button("Open a folder…").clicked();
        let photos = ui.button("Open photos…").clicked();
        if folder {
            self.ask(ui.ctx(), |dialog| dialog.pick_folders());
        } else if photos {
            self.ask(ui.ctx(), |dialog| dialog.pick_files());
        }
    }

    fn ask(&mut self, ctx: &egui::Context, pick: fn(rfd::FileDialog) -> Option<Vec<PathBuf>>) {
        if self.dialog.is_none() {
            self.dialog = Some(ask(ctx, move |dialog| pick(dialog).unwrap_or_default()));
        }
    }

    fn menu(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("menu").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.menu_button("Open", |ui| {
                    self.ways_to_open(ui);
                    if self.dialog.is_some() {
                        ui.close_menu();
                    }
                });
                if let Some(photos) = &mut self.photos {
                    photos.menu(ui);
                }
            });
        });
    }

    fn welcome(&mut self, ctx: &egui::Context) {
        let ground = egui::Frame::none().fill(GROUND).inner_margin(40.0);
        let ground = egui::CentralPanel::default().frame(ground);
        let mut chosen = Vec::new();
        let show = |ui: &mut egui::Ui| {
            ui.set_max_width(700.0);
            ui.add_space(ui.available_height() * 0.15);
            ui.label(RichText::new("Pick the best of your bird photos").size(26.0));
            ui.label("Beaker proposes the shot of each series that shows most of the bird's head. You decide.");
            ui.add_space(16.0);
            self.ways_to_open(ui);
            if can_drop() {
                quiet(ui, "or drop them here");
            }
            if let Some(size) = missing(Role::Detect) {
                let size = megabytes(size);
                quiet(
                    ui,
                    format!("Beaker will first download a model of {size} MB that finds birds."),
                );
            }
            if !self.recent.items().is_empty() {
                ui.add_space(24.0);
                quiet(ui, "Opened last");
            }
            for paths in self.recent.items() {
                let button = egui::Button::new(title(paths)).truncate().frame(false);
                if ui.add(button).clicked() {
                    chosen = paths.clone();
                }
            }
        };
        ground.show(ctx, |ui| ui.vertical_centered(show));
        self.open(chosen, ctx);
    }

    fn show(&mut self, ctx: &egui::Context) {
        // A key held down goes on through the photos, but decides and presses buttons only once.
        let arrows = [
            Key::ArrowLeft,
            Key::ArrowRight,
            Key::ArrowUp,
            Key::ArrowDown,
        ];
        ctx.input_mut(|input| {
            input.events.retain(|event| match event {
                Event::Key { key, repeat, .. } => !repeat || arrows.contains(key),
                _ => true,
            })
        });
        let dropped = ctx.input(|input| input.raw.dropped_files.clone());
        let dropped = dropped.into_iter().filter_map(|file| file.path);
        for paths in [
            dropped.collect(),
            answer(&mut self.dialog).unwrap_or_default(),
        ] {
            if !paths.is_empty() {
                self.leaving = Some(Leaving::Open(paths));
            }
        }
        if ctx.input_mut(|input| input.consume_key(Modifiers::COMMAND, Key::O)) {
            self.ask(ctx, |dialog| dialog.pick_folders());
        }
        if ctx.input_mut(|input| input.consume_key(Modifiers::COMMAND, Key::Q)) {
            ctx.send_viewport_cmd(ViewportCommand::Close);
        }
        if ctx.input(|input| input.viewport().close_requested()) && self.loses(&Leaving::Close) {
            ctx.send_viewport_cmd(ViewportCommand::CancelClose);
            self.leaving = Some(Leaving::Close);
        }

        self.menu(ctx);
        match &mut self.photos {
            Some(photos) => photos.show(ctx, self.leaving.is_some()),
            None => self.welcome(ctx),
        }
        self.leave(ctx);
        if ctx.input(|input| !input.raw.hovered_files.is_empty()) {
            let layer = egui::LayerId::new(egui::Order::Foreground, "drop".into());
            let painter = ctx.layer_painter(layer);
            let screen = ctx.screen_rect();
            painter.rect_filled(screen, 0.0, PANEL.gamma_multiply(0.9));
            let font = egui::FontId::proportional(26.0);
            let middle = egui::Align2::CENTER_CENTER;
            painter.text(screen.center(), middle, "Let go to open", font, TEXT);
        }
    }

    /// Closes the window or opens other photos, but asks first if something would be lost.
    fn leave(&mut self, ctx: &egui::Context) {
        let Some(leaving) = &self.leaving else {
            return;
        };
        let mut goes = (!self.loses(leaving)).then_some(true);
        if goes.is_none() {
            let (title, text) = if self.is_saving() {
                (
                    "Beaker is still saving",
                    "It goes on as soon as that is done.",
                )
            } else {
                let ways = "Save writes it as stars, or copies the photos to keep.";
                ("The choice is not saved", ways)
            };
            let window = egui::Modal::new("leave".into()).show(ctx, |ui| {
                ui.set_width(420.0);
                ui.label(RichText::new(title).size(20.0));
                ui.label(text);
                ui.horizontal(|ui| {
                    if ui.button("Go back").clicked() {
                        goes = Some(false);
                    }
                    let forget = match leaving {
                        Leaving::Close => "Close without saving",
                        Leaving::Open(_) => "Open the others without saving",
                    };
                    if ui.button(forget).clicked() {
                        goes = Some(true);
                    }
                });
            });
            if window.should_close() {
                goes = Some(false);
            }
        }
        match (goes, self.leaving.take_if(|_| goes.is_some())) {
            (Some(true), Some(Leaving::Close)) => {
                self.photos = None;
                ctx.send_viewport_cmd(ViewportCommand::Close);
            }
            (Some(true), Some(Leaving::Open(paths))) => self.open(paths, ctx),
            _ => {}
        }
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.show(ctx);
    }

    /// The usual way out takes ONNX Runtime apart while a thread may still load a model with it, which
    /// crashes.
    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        // SAFETY: it ends the process, and nothing runs after it.
        unsafe { libc::_exit(0) }
    }
}

/// The window toolkit cannot take files on Wayland.
fn can_drop() -> bool {
    std::env::var_os("WAYLAND_DISPLAY").is_none()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::choice::tests::{seen, sources};
    use crate::photos::tests::{judge, judged, send};
    use crate::work::{News, Saved};
    use egui_kittest::{kittest::Queryable, Harness};
    use std::fs;
    use std::path::Path;
    use std::time::Duration;

    /// The window, with the photos of `choice::tests` in `folder`. Their files hold no picture.
    fn window(folder: &Path) -> Harness<'static, App> {
        let mut photos = sources();
        for photo in &mut photos {
            photo.path = folder.join(&photo.relative);
            fs::write(&photo.path, photo.relative.to_str().unwrap()).unwrap();
        }
        let mut photos = Some(photos);
        let show = move |ctx: &egui::Context, app: &mut App| {
            if let Some(photos) = photos.take() {
                crate::style::apply(ctx);
                app.photos = Some(judged(photos, ctx));
            }
            app.show(ctx);
        };
        let size = egui::vec2(1280.0, 800.0);
        Harness::builder()
            .with_size(size)
            .build_state(show, App::default())
    }

    fn press(window: &mut Harness<App>, keys: &[Key]) {
        for &key in keys {
            window.press_key(key);
            window.run();
        }
    }

    fn click(window: &mut Harness<App>, label: &str) {
        window.get_by_label(label).click();
        window.run();
    }

    fn drop_files(window: &mut Harness<App>) {
        let file = egui::DroppedFile {
            path: Some("elsewhere".into()),
            ..Default::default()
        };
        window.input_mut().dropped_files.push(file);
        window.step();
        window.input_mut().dropped_files.clear();
        window.run();
    }

    fn wait_for(window: &mut Harness<App>, label: &str) {
        for _ in 0..100 {
            window.run();
            if window.query_by_label_contains(label).is_some() {
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        panic!("{label} did not appear");
    }

    #[test]
    fn keys_lead_through_the_photos_and_decide() {
        let folder = tempfile::tempdir().unwrap();
        let mut window = window(folder.path());
        let mut goes = |keys: &[Key], place: &str| {
            press(&mut window, keys);
            window.get_by_label_contains(place);
        };
        goes(&[], "Series 1 of 3, shot 1 of 3, most detail first");
        goes(
            &[Key::ArrowRight],
            "Series 1 of 3, shot 2 of 3, most detail first",
        );
        goes(&[Key::K], "Only the 3 kept");
        goes(
            &[Key::ArrowDown],
            "Series 2 of 3, shot 1 of 2, most detail first",
        );
        goes(&[Key::X], "Only the 2 kept");
        goes(&[Key::U], "Only the 3 kept");
        goes(&[Key::V, Key::ArrowLeft], "Kept photo 2 of 3");
        click(&mut window, "1 failed…");
        window.get_by_label_contains("6.jpg: it is cut short");
        // Behind the list, keys do nothing.
        press(&mut window, &[Key::ArrowLeft]);
        click(&mut window, "Close");
        window.get_by_label_contains("Kept photo 2 of 3");
    }

    #[test]
    fn a_key_held_down_goes_on_but_decides_only_once() {
        let folder = tempfile::tempdir().unwrap();
        let mut window = window(folder.path());
        window.run();
        let hold = |window: &mut Harness<App>, key: Key, place: &str| {
            for _ in 0..2 {
                let held = Event::Key {
                    key,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: Modifiers::NONE,
                };
                window.input_mut().events.push(held);
                window.step();
            }
            window.run();
            window.get_by_label_contains(place);
        };
        hold(&mut window, Key::ArrowRight, "Series 1 of 3, shot 3 of 3");
        hold(&mut window, Key::K, "Only the 3 kept");
        hold(&mut window, Key::V, "Kept photo 2 of 3");
        hold(&mut window, Key::X, "Only the 2 kept");
        window.get_by_label("Reject").focus();
        window.run();
        hold(&mut window, Key::Space, "Only the 1 kept");
    }

    #[test]
    fn decisions_are_about_the_photo_that_was_on_the_screen() {
        let folder = tempfile::tempdir().unwrap();
        let by_key = |window: &mut Harness<App>| window.press_key(Key::X);
        let by_click = |window: &mut Harness<App>| window.get_by_label("Reject").click();
        for reject in [by_key, by_click] {
            for (frames, shown, other) in [(0, 2, 6), (1, 6, 2)] {
                let mut window = window(folder.path());
                window.run();
                // A better shot of the same series, which takes the place of the one shown.
                let photos = window.state().photos.as_ref().unwrap();
                judge(photos, 6, Ok(seen(3, Some(5.0))));
                (0..frames).for_each(|_| window.step());
                window.get_by_label_contains(&format!("{shown}.jpg"));
                reject(&mut window);
                window.run();
                let choice = &window.state().photos.as_ref().unwrap().choice;
                let decisions = [shown, other].map(|i| choice.decision(i));
                assert_eq!(decisions, [Some(false), None]);
            }
        }
    }

    #[test]
    fn nothing_is_written_without_a_click_and_the_photos_never() {
        let folder = tempfile::tempdir().unwrap();
        let mut window = window(folder.path());
        press(&mut window, &[Key::X]);
        let files = || fs::read_dir(folder.path()).unwrap().count();
        click(&mut window, "Save…");
        assert_eq!(files(), 7);
        click(&mut window, "Write stars");
        wait_for(
            &mut window,
            "Wrote the stars of 5 photos. 1 photo without a bird got none.",
        );
        assert_eq!(files(), 12);
        let text = |name: &str| fs::read_to_string(folder.path().join(name)).unwrap();
        for (photo, stars) in [(0, 1), (2, 1), (4, 5)] {
            assert!(text(&format!("{photo}.xmp")).contains(&format!("\"{stars}\"")));
            assert_eq!(text(&format!("{photo}.jpg")), format!("{photo}.jpg"));
        }
        let choice = &window.state().photos.as_ref().unwrap().choice;
        assert!(choice.has_decided() && !choice.is_unsaved());
    }

    #[test]
    fn decisions_are_not_lost_by_opening_something_else() {
        let folder = tempfile::tempdir().unwrap();
        let mut window = window(folder.path());
        window.run();
        // Those of beaker count too: it may have worked on them for an hour.
        drop_files(&mut window);
        click(&mut window, "Go back");
        assert!(!window.state().loses(&Leaving::Close));
        press(&mut window, &[Key::X]);
        assert!(window.state().loses(&Leaving::Close));
        window.get_by_label_contains("Series 1 of 3, shot 1 of 3");
        drop_files(&mut window);
        click(&mut window, "Open the others without saving");
        wait_for(&mut window, "There are no photos to show");
    }

    #[test]
    fn a_save_ends_before_something_else_opens() {
        let folder = tempfile::tempdir().unwrap();
        let mut window = window(folder.path());
        window.run();
        let hear = |window: &mut Harness<App>, news| {
            send(window.state().photos.as_ref().unwrap(), news);
            window.run();
        };
        let saving = beaker::watch::Event::Saving { done: 1, all: 2 };
        let saved = |errors: &[&str]| {
            let errors = errors.iter().map(|error| error.to_string()).collect();
            News::Saved(Ok(Saved {
                text: String::new(),
                errors,
                is_stopped: false,
            }))
        };
        hear(&mut window, News::Saving(saving));
        drop_files(&mut window);
        window.get_by_label("Beaker is still saving");
        // What went wrong is not lost.
        hear(&mut window, saved(&["the disk is full"]));
        window.get_by_label("The choice is not saved");
        window.get_by_label("the disk is full");
        hear(&mut window, News::Saving(saving));
        hear(&mut window, saved(&[]));
        wait_for(&mut window, "There are no photos to show");
    }
}
