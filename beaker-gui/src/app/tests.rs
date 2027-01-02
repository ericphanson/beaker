mod animation;
mod bench;
mod library;
mod scene;
mod series;
mod tap;
mod visit;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::net::TcpListener;
use std::path::Path;
use std::sync::mpsc::channel;
use std::sync::Once;
use std::time::{Duration, Instant};

use beaker::collage::dial::Dial;
use beaker::collage::pattern::kaleidoscope::{Kaleidoscope, Way};
use beaker::collage::{Decoration, Scenery};
use beaker::models::Role;
use beaker::photo::Glance;
use beaker::record::Record;
use beaker::scene::Habitat;
use beaker::watch::Event as Doing;
use egui_kittest::kittest::{NodeT, Queryable};
use egui_kittest::Harness;

use super::*;
use crate::collage::cutouts::{Cut, Cutout, NoCutout};
use crate::collage::{Kind, Paper};
use crate::collection::tests::{bird, record, sources, EGRET, HERON, MAGPIE};
use crate::collection::{Item, Photo};
use crate::outline::{Outlines, Traced};
use crate::parts::Part;
use crate::widgets::{button, touch};

mod steady;

type Gui<'a> = Harness<'a, App>;

fn gui(size: [f32; 2], paths: Vec<PathBuf>, folders: Folders) -> Gui<'static> {
    gui_at(4.0, size, paths, folders)
}

/// With so many frames in a second.
fn gui_at(frames: f32, size: [f32; 2], paths: Vec<PathBuf>, folders: Folders) -> Gui<'static> {
    let builder = Harness::builder().with_size(size).with_max_steps(20);
    let builder = builder.with_step_dt(1.0 / frames);
    // Names of folders for tests can have letters that the fonts of beaker lack.
    let mut gui = builder
        .allow_missing_glyphs()
        .build_eframe(|cc| App::with(&cc.egui_ctx, paths, folders, Arc::new(bench::bench())));
    step(&mut gui);
    gui
}

/// A few frames. The work in the background asks for frames all the time, so there is no end to wait for.
fn step(gui: &mut Gui) {
    gui.run_steps(3);
}

fn send(gui: &mut Gui, news: impl IntoIterator<Item = News>) {
    for news in news {
        gui.state().post.send(news);
    }
    step(gui);
}

/// What beaker finds in the photos of `sources`: three egrets in 2023, two magpies in 2023 and 2026, no bird, and a
/// photo that cannot be read.
fn answers() -> Vec<Result<Record, String>> {
    let sources = sources();
    let day = (2023, 5, 1);
    let photos = [
        (day, 0, vec![bird(Some(EGRET), 40.0, 0.0)]),
        (day, 1, vec![bird(Some(EGRET), 60.0, 180.0)]),
        (day, 2, vec![bird(Some(EGRET), 5.0, 180.0)]),
        (day, 60, vec![bird(Some(MAGPIE), 50.0, 10.0)]),
        ((2026, 7, 9), 0, vec![bird(Some(MAGPIE), 30.0, 350.0)]),
        ((2026, 7, 9), 90, vec![]),
    ];
    let good = photos
        .into_iter()
        .zip(&sources)
        .map(|((day, second, birds), source)| Ok(record(source, day, second, birds)));
    good.chain([Err("it is cut short".into())]).collect()
}

/// The GUI with the photos of `sources`, before anything is known about them.
fn opened(size: [f32; 2]) -> Gui<'static> {
    let mut gui = gui(size, Vec::new(), Folders::default());
    let app = gui.state_mut();
    app.paths = vec!["/birds/marsh".into()];
    app.status.begin();
    let found = Found {
        photos: sources(),
        ..Found::default()
    };
    let known = News::Known(Known::default());
    send(&mut gui, [News::Found(Arc::new(found)), known]);
    gui
}

/// The GUI after the photos of `sources` are analyzed.
fn analyzed() -> Gui<'static> {
    analyzed_at([1280.0, 800.0])
}

const PHONE: [f32; 2] = [390.0, 844.0];

fn analyzed_at(size: [f32; 2]) -> Gui<'static> {
    let mut gui = opened(size);
    let answers = answers().into_iter().enumerate();
    let news = answers.map(|(photo, answer)| News::Analyzed(photo, answer));
    send(&mut gui, news.chain([News::Ended(Ok(()))]));
    gui
}

fn click(gui: &mut Gui, label: &str) {
    gui.get_by_label(label).click();
    step(gui);
}

/// Whether the page offers to save what it shows.
fn can_save(gui: &Gui) -> bool {
    gui.query_by_label("Save").is_some()
}

/// Turns the wheel of a mouse, which stays where it is.
fn wheel(gui: &mut Gui, by: f32) {
    gui.event(Event::MouseWheel {
        unit: egui::MouseWheelUnit::Point,
        source: egui::MouseWheelSource::Wheel,
        delta: egui::vec2(0.0, by),
        phase: egui::TouchPhase::Move,
        modifiers: Modifiers::NONE,
    });
    gui.step();
}

/// Clicks the first of several nodes with this in their label.
fn click_first(gui: &mut Gui, label: &str) {
    let node = gui.get_all_by_label_contains(label).next();
    node.unwrap_or_else(|| panic!("nothing has the label {label}"))
        .click();
    step(gui);
}

/// The same for something that can be further along in a row that a phone scrolls.
fn choose_in_row(gui: &mut Gui, label: &str) {
    let node = gui.get_all_by_label_contains(label).next();
    node.unwrap_or_else(|| panic!("nothing has the label {label}"))
        .click_accesskit();
    step(gui);
}

fn press(gui: &mut Gui, key: Key) {
    gui.key_press(key);
    step(gui);
}

fn command(gui: &mut Gui, key: Key) {
    gui.key_press_modifiers(Modifiers::COMMAND, key);
    step(gui);
}

fn type_text(gui: &mut Gui, text: &str) {
    gui.event(Event::Text(text.into()));
    step(gui);
}

fn sees(gui: &Gui, label: &str) -> bool {
    gui.query_all_by_label_contains(label).next().is_some()
}

#[track_caller]
fn assert_sees(gui: &Gui, labels: &[&str]) {
    for label in labels {
        assert!(sees(gui, label), "{label:?} is not there: {}", all(gui));
    }
}

fn all(gui: &Gui) -> String {
    let nodes = gui.root().children_recursive();
    let labels = nodes.filter_map(|node| node.accesskit_node().label());
    Vec::from_iter(labels).join(" | ")
}

/// The work that no test of this kind looks at.
const ASIDE: &str = "previews";

/// Does work and frames in turns until this is true. Nobody waits for time to pass.
#[track_caller]
fn work_until(gui: &mut Gui, is_there: impl Fn(&Gui) -> bool) {
    let bench = bench::bench();
    for _ in 0..3000 {
        let is_first = |name: &str| name != ASIDE;
        for _ in 0..20 {
            // The small pictures come last.
            if bench.step(is_first).is_none() && bench.step(|_| true).is_none() {
                break;
            }
        }
        gui.step();
        if is_there(gui) {
            return;
        }
    }
    panic!("still open: {:?}, {}", bench.open(), all(gui));
}

#[track_caller]
fn wait_until(gui: &mut Gui, is_there: impl Fn(&Gui) -> bool) {
    if !is_there(gui) {
        work_until(gui, is_there);
    }
    // What has just appeared can still move, and a click would miss it.
    step(gui);
}

#[track_caller]
fn wait_for(gui: &mut Gui, label: &str) {
    wait_until(gui, |gui| sees(gui, label));
}

fn wait_for_end(gui: &mut Gui) {
    wait_until(gui, |gui| {
        gui.state().work.is_none() && gui.state().saving.is_none()
    });
    step(gui);
}

/// Between the list of species and a photo there is nothing.
#[test]
fn a_species_opens_its_best_photo_and_the_others_are_beside_it() {
    for size in [PHONE, [1280.0, 800.0]] {
        let mut gui = analyzed_at(size);
        let tiles = ["Great Egret, Herons, 3 photos", "Eurasian Magpie, Crows"];
        assert_sees(&gui, &["2 species in 7 photos", tiles[0], tiles[1]]);
        let places = |gui: &Gui| tiles.map(|tile| gui.get_by_label_contains(tile).rect());
        let before = places(&gui);
        click_first(&mut gui, "Great Egret");
        let photo = |gui: &Gui| gui.state().nav.photo();
        assert_eq!(photo(&gui), Some(Item::bird(2, 0)));
        assert_sees(&gui, &["1 of 3", "Photo 1 of 3", "Photo 3 of 3"]);
        // The next ones, until there is no other.
        press(&mut gui, Key::ArrowRight);
        click(&mut gui, "Photo 3 of 3");
        assert_eq!(photo(&gui), Some(Item::bird(0, 0)));
        press(&mut gui, Key::ArrowRight);
        assert_eq!(photo(&gui), Some(Item::bird(0, 0)));
        press(&mut gui, Key::Escape);
        assert_eq!(gui.state().nav.address(), "#species");
        gui.run_steps(20);
        assert_eq!(places(&gui), before);
        // The next species on the list, and the one before it.
        click_first(&mut gui, "Great Egret");
        press(&mut gui, Key::CloseBracket);
        assert_eq!(photo(&gui), Some(Item::bird(4, 0)));
        press(&mut gui, Key::OpenBracket);
        assert_eq!(photo(&gui), Some(Item::bird(2, 0)));
        // The name leads to the family.
        gui.state_mut().open.view = Some(0);
        step(&mut gui);
        assert_sees(&gui, &["Ardea alba"]);
        click(&mut gui, "Herons");
        assert_eq!(gui.state().nav.address(), "#species/f-Ardeidae");
    }
}

/// Whoever goes on tapping at the last photo does not want to zoom.
#[test]
fn a_touch_on_or_beside_a_button_does_not_reach_the_photo() {
    for size in [PHONE, [1280.0, 800.0]] {
        let mut gui = analyzed_at(size);
        click_first(&mut gui, "Great Egret");
        click(&mut gui, "Photo 3 of 3");
        gui.run_steps(20);
        assert_eq!(step_of(&gui), Some("Photo"));
        let touch = |gui: &mut Gui, at: egui::Pos2| {
            for is_down in [true, false] {
                gui.event(Event::PointerButton {
                    pos: at,
                    button: egui::PointerButton::Primary,
                    pressed: is_down,
                    modifiers: Modifiers::NONE,
                });
                gui.step();
            }
            gui.run_steps(20);
        };
        let last = gui.get_by_label("Next photo").rect();
        let before = gui.get_by_label("Previous photo").rect();
        let choice = gui.get_by_role_and_label(egui::Role::RadioButton, "Eye");
        let choice = choice.rect();
        for at in [
            last.center(),
            last.center_bottom() + egui::vec2(0.0, 5.0),
            last.left_center().lerp(before.right_center(), 0.5),
            choice.center_top() - egui::vec2(0.0, 5.0),
        ] {
            touch(&mut gui, at);
            assert_eq!(step_of(&gui), Some("Photo"), "{at}");
            assert_eq!(gui.state().nav.photo(), Some(Item::bird(0, 0)));
        }
        // Everywhere else it goes closer.
        touch(&mut gui, last.center_top() - egui::vec2(0.0, 40.0));
        assert_ne!(step_of(&gui), Some("Photo"));
    }
}

#[test]
fn everything_can_be_done_with_the_keyboard() {
    let mut gui = analyzed();
    press(&mut gui, Key::ArrowRight);
    press(&mut gui, Key::ArrowRight);
    press(&mut gui, Key::Space);
    assert_sees(&gui, &["1 selected"]);
    press(&mut gui, Key::Enter);
    assert_eq!(gui.state().nav.photo(), Some(Item::bird(4, 0)));
    press(&mut gui, Key::Escape);
    press(&mut gui, Key::Escape);
    // The search has the keyboard after a slash, and does not get the slash.
    gui.key_press(Key::Slash);
    gui.event(Event::Text("/".into()));
    step(&mut gui);
    type_text(&mut gui, "egr");
    assert_sees(&gui, &["Find by name", "Show all with “egr”"]);
    assert!(!sees(&gui, "Pica pica"));
    click(&mut gui, "Show all with “egr”");
    assert_eq!(gui.state().filter.text, "egr");
    assert_eq!(gui.state().shown.kinds.len(), 1);
    command(&mut gui, Key::Num2);
    assert_eq!(gui.state().nav.place, Place::Photos);
    assert_sees(&gui, &["3 photos"]);
}

#[test]
fn a_species_is_found_by_its_name() {
    let mut gui = analyzed();
    press(&mut gui, Key::Slash);
    type_text(&mut gui, "pica");
    press(&mut gui, Key::Enter);
    // One found: Enter opens it.
    assert_eq!(gui.state().nav.address(), "#species/s-4.0");
    assert!(gui.state().filter.is_empty());
}

#[test]
fn filters_are_words_that_can_be_taken_away() {
    let mut gui = analyzed();
    press(&mut gui, Key::F);
    assert_sees(&gui, &["Name", "Sharpness", "Facing", "Choice", "When"]);
    let filter = Filter {
        text: "magpie".into(),
        detail: Some(15.0),
        ..Filter::default()
    };
    let ctx = gui.ctx.clone();
    gui.state_mut().apply(Action::Filter(filter), &ctx);
    step(&mut gui);
    assert_eq!(gui.state().shown.photos, [4]);
    click(&mut gui, "Remove all filters");
    assert!(gui.state().filter.is_empty());
    assert_eq!(gui.state().shown.photos.len(), 7);
}

#[test]
fn arrow_keys_go_on_from_the_tile_that_has_the_focus() {
    let mut gui = analyzed();
    let focused = |gui: &Gui| {
        let tiles = gui.query_all_by_role(egui::accesskit::Role::ListBoxOption);
        Vec::from_iter(tiles.map(|tile| tile.accesskit_node().is_focused()))
    };
    let tiles = gui.query_all_by_role(egui::accesskit::Role::ListBoxOption);
    tiles.into_iter().next().unwrap().focus();
    step(&mut gui);
    assert!(focused(&gui)[0]);
    press(&mut gui, Key::ArrowRight);
    assert!(focused(&gui)[1]);
}

#[test]
fn ratings_are_undone_and_redone() {
    let mut gui = analyzed();
    click_first(&mut gui, "Great Egret");
    press(&mut gui, Key::ArrowRight);
    press(&mut gui, Key::K);
    let stars = |gui: &Gui| Vec::from_iter(gui.state().collection.own().stars.clone());
    let rated = stars(&gui);
    assert!(matches!(rated[..], [(0..3, Some(5))]), "{rated:?}");
    command(&mut gui, Key::Z);
    assert_eq!(stars(&gui), []);
    gui.key_press_modifiers(Modifiers::COMMAND | Modifiers::SHIFT, Key::Z);
    step(&mut gui);
    assert_eq!(stars(&gui), rated);
}

#[test]
fn nothing_moves_under_a_click() {
    let mut gui = opened([1280.0, 800.0]);
    let first = answers().remove(0);
    let before = gui.state().collection.version();
    gui.state().post.send(News::Analyzed(0, first));
    gui.key_down(Key::ArrowDown);
    gui.step();
    assert_eq!(gui.state().collection.version(), before);
    gui.key_up(Key::ArrowDown);
    step(&mut gui);
    assert_ne!(gui.state().collection.version(), before);
}

#[test]
fn a_photo_that_failed_can_be_read_again() {
    let mut gui = analyzed();
    // At the end of the line
    wait_for(&mut gui, "1 failed");
    click(&mut gui, "1 failed");
    assert_sees(&gui, &["Finished 7 photos", "6.jpg"]);
    click(&mut gui, "Read the failed photos again");
    // There is no such file.
    wait_for_end(&mut gui);
    assert_sees(&gui, &["1 photo could not be read"]);
    let problems = Vec::from_iter(gui.state().collection.failed());
    assert_ne!(problems[0].1, "it is cut short");
}

#[test]
fn each_stage_of_the_work_has_its_name_and_can_be_stopped() {
    let mut gui = opened([1280.0, 800.0]);
    let run = work::Stop::default();
    gui.state_mut().work = Some(Handle(run.clone()));
    let role = Role::Detect;
    let (done, total) = (12_000_000, Some(31_360_052));
    send(
        &mut gui,
        [News::Doing(Doing::Downloading { role, done, total })],
    );
    click(&mut gui, "Models 12 of 31 MB");
    assert_sees(&gui, &["Finding birds in 7 photos", "0 of 7"]);
    let answer = answers().remove(0);
    send(&mut gui, [News::Analyzed(0, answer)]);
    assert_sees(&gui, &["1 of 7", "1 species in 7 photos"]);
    click(&mut gui, "Stop");
    assert!(run.load(std::sync::atomic::Ordering::Relaxed));
    assert_sees(&gui, &["Beaker finishes the photos it has started"]);
    send(&mut gui, [News::Ended(Ok(()))]);
    assert_sees(&gui, &["Stopped", "1 of 7"]);
    click(&mut gui, "Go on");
    // There are no such files.
    wait_for_end(&mut gui);
    assert_sees(&gui, &["6 photos could not be read"]);
}

/// Six photos of two species in a folder, and the lines that say so. No model is needed to open them.
fn photos_with_lines(folder: &Path) -> Vec<PathBuf> {
    let day = folder.join("day");
    fs::create_dir(&day).unwrap();
    let mut lines = String::new();
    for (i, answer) in answers().into_iter().flatten().enumerate() {
        let name = format!("{i}.png");
        let gray = image::Rgb([40 * i as u8; 3]);
        let photo = image::RgbImage::from_pixel(600, 400, gray);
        photo.save(day.join(&name)).unwrap();
        let answer = Record {
            photo: name,
            ..answer
        };
        lines += &(serde_json::to_string(&answer).unwrap() + "\n");
    }
    fs::write(day.join("birds.jsonl"), lines).unwrap();
    vec![day.clone(), day.join("birds.jsonl")]
}

fn folders(folder: &Path) -> Folders {
    let folder = |name: &str| Some(folder.join(name));
    Folders {
        config: folder("config"),
        cache: folder("cache"),
        data: folder("data"),
    }
}

#[test]
fn ratings_are_saved_and_known_when_the_photos_are_opened_again() {
    let folder = tempfile::tempdir().unwrap();
    let paths = photos_with_lines(folder.path());
    let day = paths[0].clone();
    let mut first = gui([1280.0, 800.0], paths.clone(), folders(folder.path()));
    wait_for(&mut first, "2 species in 6 photos");
    wait_for_end(&mut first);
    let ctx = first.ctx.clone();
    let app = first.state_mut();
    app.apply(Action::Rate(vec![0, 3], Some(4)), &ctx);
    app.apply(Action::Rate(vec![1], Some(2)), &ctx);
    let own = |photo| crate::collection::Item::bird(photo, 0);
    let ratings = Plan {
        what: What::Ratings,
        ..Plan::default()
    };
    let save = Action::Save(Box::new(ratings), vec![own(0), own(1), own(3)]);
    app.apply(save, &ctx);
    // While files are written, the GUI stays open.
    assert!(app.saving.is_some());
    wait_for_end(&mut first);
    let saved = first.state().status.saved.as_ref().unwrap();
    assert_eq!(saved.as_ref().unwrap().text, "Saved 3 XMP files.");
    assert_eq!(first.state().collection.unsaved_stars(), 0);
    let xmp = fs::read_to_string(day.join("0.xmp")).unwrap();
    assert!(xmp.contains("Rating"), "{xmp}");
    let ctx = first.ctx.clone();
    let app = first.state_mut();
    app.apply(Action::Rate(vec![2], Some(1)), &ctx);
    app.diary.write().unwrap();

    let mut second = gui([1280.0, 800.0], paths, folders(folder.path()));
    wait_for(&mut second, "2 species in 6 photos");
    wait_for_end(&mut second);
    let app = second.state();
    let stars = Vec::from_iter((0..6).map(|photo| app.collection.stars(photo)));
    assert_eq!(stars[..4], [Some(4), Some(2), Some(1), Some(4)]);
    assert_eq!(app.collection.unsaved_stars(), 1);
    assert_eq!(app.recent.items().len(), 1);
}

#[test]
fn a_closed_gui_ends_only_after_everything_is_saved() {
    let folder = tempfile::tempdir().unwrap();
    let paths = photos_with_lines(folder.path());
    let mut gui = gui([1280.0, 800.0], paths, Folders::default());
    wait_for(&mut gui, "2 species in 6 photos");
    wait_for_end(&mut gui);
    gui.state_mut().saving = Some(saving());
    let id = gui.input().viewport_id;
    let close = |gui: &mut Gui| {
        let viewport = gui.input_mut().viewports.get_mut(&id).unwrap();
        viewport.events.push(egui::ViewportEvent::Close);
        gui.step();
        let commands = &gui.output().viewport_output[&id].commands;
        commands.contains(&ViewportCommand::CancelClose)
    };
    assert!(close(&mut gui));
    gui.input_mut().viewports.get_mut(&id).unwrap().events = Vec::new();
    step(&mut gui);
    assert_sees(&gui, &["Beaker is still saving"]);
    let problem = News::Saved(Err("the disk is full".into()));
    send(&mut gui, [problem]);
    // The reason can be read before the end.
    assert_sees(&gui, &["the disk is full"]);
    assert!(!sees(&gui, "Beaker is still saving"));
    assert!(!close(&mut gui));
}

/// Runs a test alone in a process of its own, because it changes the environment.
fn is_alone(test: &str) -> bool {
    let is_alone = std::env::var_os("BEAKER_TEST").is_some();
    if !is_alone {
        let mut alone = std::process::Command::new(std::env::current_exe().unwrap());
        alone.args(["--exact", test]).env("BEAKER_TEST", test);
        assert!(alone.status().unwrap().success());
    }
    is_alone
}

#[test]
fn photos_can_be_seen_while_a_server_is_silent() {
    if !is_alone("app::tests::photos_can_be_seen_while_a_server_is_silent") {
        return;
    }
    let folder = tempfile::tempdir().unwrap();
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/", server.local_addr().unwrap());
    std::env::set_var("ONNX_MODEL_CACHE_DIR", folder.path().join("models"));
    std::env::set_var("BEAKER_DETECT_MODEL_URL", url.clone() + "detector.onnx");
    std::env::set_var("BEAKER_IDENTIFY_MODEL_URL", url + "names.onnx");
    let paths = photos_with_lines(folder.path());
    for i in 6..12 {
        let photo = image::RgbImage::new(60, 40);
        photo.save(paths[0].join(format!("{i}.png"))).unwrap();
    }
    let mut gui = gui([1280.0, 800.0], paths, Folders::default());
    wait_for(&mut gui, "2 species in 12 photos");
    wait_for(&mut gui, "Loading the models");
    click_first(&mut gui, "Loading the models");
    wait_for(&mut gui, "Model for finding birds");
    assert_sees(&gui, &["6 of 12"]);
    click(&mut gui, "Stop");
    wait_for(&mut gui, "Stopped");
    click(&mut gui, "Go on");
    wait_for(&mut gui, "Model for finding birds");
    drop(server);
    wait_for(&mut gui, "Beaker had to stop");
    assert_sees(&gui, &["cannot download the bird detector"]);
    assert_eq!(gui.state().status.failed, 0);
}

#[test]
fn birds_keep_their_names_until_they_have_others() {
    if !is_alone("app::tests::birds_keep_their_names_until_they_have_others") {
        return;
    }
    let folder = tempfile::tempdir().unwrap();
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/names.onnx", server.local_addr().unwrap());
    std::env::set_var("ONNX_MODEL_CACHE_DIR", folder.path().join("models"));
    std::env::set_var("BEAKER_IDENTIFY_MODEL_URL", url);
    let day = photos_with_lines(folder.path()).swap_remove(0);
    fs::remove_file(day.join("birds.jsonl")).unwrap();
    let folders = folders(folder.path());
    let cache = Kept::new(folders.cache.clone());
    let [found_by, _, scored_by] = work::made_by(&Options::default());
    for (k, record) in answers().into_iter().flatten().enumerate() {
        let photo = day.join(format!("{k}.png"));
        let line = kept::Line {
            id: kept::id(&photo),
            found_by: found_by.clone(),
            named_by: "without a place".into(),
            scored_by: scored_by.clone(),
            record,
        };
        cache.keep_record(&photo, &line);
    }
    let mut gui = gui([1280.0, 800.0], vec![day], folders);
    // One photo has no bird.
    wait_for(&mut gui, "Loading the models");
    assert_sees(&gui, &["2 species in 6 photos", "Great Egret"]);
    click_first(&mut gui, "Loading the models");
    wait_for(&mut gui, "Model for names");
    click(&mut gui, "Stop");
    wait_for(&mut gui, "Stopped");
    click(&mut gui, "Go on");
    wait_for(&mut gui, "Model for names");
}

#[derive(Debug)]
struct Dropped(PathBuf);

impl egui::DroppedFile for Dropped {
    fn path(&self) -> &Path {
        &self.0
    }

    fn bytes(&self) -> Result<Vec<u8>, String> {
        fs::read(&self.0).map_err(|error| error.to_string())
    }
}

#[test]
fn what_is_dropped_is_opened_and_can_be_opened_again() {
    let folder = tempfile::tempdir().unwrap();
    let paths = photos_with_lines(folder.path());
    let mut gui = gui([1280.0, 800.0], Vec::new(), folders(folder.path()));
    assert_sees(&gui, &["Have fun with your bird photos", "Open a folder"]);
    let ctx = gui.ctx.clone();
    for path in paths {
        gui.input_mut().dropped_files.push(Arc::new(Dropped(path)));
    }
    gui.step();
    wait_for(&mut gui, "2 species in 6 photos");
    let empty = folder.path().join("empty");
    fs::create_dir(&empty).unwrap();
    gui.state_mut().apply(Action::Open(vec![empty]), &ctx);
    wait_for(&mut gui, "There are no photos here");
    click_first(&mut gui, "Open something else");
    click_first(&mut gui, "day and 1 more");
    wait_for(&mut gui, "2 species in 6 photos");
}

#[test]
fn another_setting_reads_the_photos_again_and_stays() {
    let folder = tempfile::tempdir().unwrap();
    let mut gui = gui(
        [1280.0, 800.0],
        photos_with_lines(folder.path()),
        folders(folder.path()),
    );
    wait_for(&mut gui, "2 species in 6 photos");
    wait_for_end(&mut gui);
    click(&mut gui, "Settings");
    let mut settings = gui.state().settings.clone();
    settings.rules = crate::sheets::rules::with_limit(settings.rules, Some(12.0));
    settings.size = crate::settings::Size::Large;
    let ctx = gui.ctx.clone();
    gui.state_mut()
        .apply(Action::Set(Box::new(settings.clone())), &ctx);
    assert!(gui.state().work.is_none(), "this needs no photo");
    let kept = Settings::load(Some(folder.path().join("config/settings.json")));
    assert_eq!(kept.rules, settings.rules);
    press(&mut gui, Key::Escape);
    assert_sees(&gui, &["2 species in 6 photos"]);
}

/// Every size from a small phone to a large monitor, with everything open that can be open.
/// The place for collages with the example photos.
fn collages(size: [f32; 2]) -> Gui<'static> {
    collages_at(4.0, size)
}

fn collages_at(frames: f32, size: [f32; 2]) -> Gui<'static> {
    let mut gui = cutting_at(frames, size, cutouts());
    cut_out(&mut gui);
    gui
}

/// The same, but the birds can still be on their way.
fn cutting_at(frames: f32, size: [f32; 2], folders: Folders) -> Gui<'static> {
    let mut gui = gui_at(frames, size, Vec::new(), folders);
    let ctx = gui.ctx.clone();
    gui.state_mut().show_examples();
    gui.step();
    gui.state_mut().apply(Action::Go(Place::Collages), &ctx);
    settle(&mut gui);
    gui
}

/// Birds are only cut out when the test sends their cutouts. Returns where the lists of birds arrive.
fn cut_by_hand(gui: &mut Gui) -> Receiver<Vec<Cut>> {
    let (cutting, lists) = work::Cutting::by_hand();
    gui.state_mut().cutting = Some(cutting);
    lists
}

/// Where beaker finds all birds of the examples already cut out. That takes a while, so it is done once for all tests.
fn cutouts() -> Folders {
    static CUT: Once = Once::new();
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/cutouts-for-tests");
    CUT.call_once(|| {
        let mut gui = gui([390.0, 844.0], Vec::new(), Folders::default());
        gui.state_mut().show_examples();
        gui.step();
        let photos = gui.state().collection.photos.iter();
        let birds = photos.flat_map(|photo| {
            photo
                .birds()
                .iter()
                .enumerate()
                .map(move |bird| (photo, bird))
        });
        let cuts = birds.zip(0..).map(|((photo, (index, bird)), number)| Cut {
            number,
            path: photo.source.path.clone(),
            width: photo.size().unwrap()[0],
            index,
            bird: bird.clone(),
            habitat: photo.record.habitat.map(|habitat| habitat.name),
            // Otherwise the model would cut out all birds again for each test.
            has_round: false,
            has_cutout: false,
            with_joints: false,
        });
        let cuts = Vec::from_iter(cuts);
        let (news, told) = channel();
        let post = Post {
            news,
            ctx: gui.ctx.clone(),
            hands: Arc::new(work::hands::Threads),
        };
        let kept = Kept::new(Some(folder.clone()));
        // Otherwise an animation would need the model for the joints.
        for cut in &cuts {
            let joints = examples::joints(&cut.path, cut.index);
            kept.keep_cutout(
                &work::joints_name(cut),
                &work::joints_file(cut, joints).unwrap(),
            );
        }
        let work = work::Cutting::start(Default::default(), kept.into(), post);
        work.replace(cuts.clone());
        let mut left = cuts;
        while !left.is_empty() {
            if let News::Cut(number, cutout) = told.recv().unwrap() {
                let is_round = cutout.is_ok_and(|cutout| cutout.is_round);
                cutouts::note(&mut left, number, is_round);
            }
        }
    });
    Folders {
        cache: Some(folder),
        ..Folders::default()
    }
}

/// Does the work until the collage is finished.
#[track_caller]
fn settle(gui: &mut Gui) {
    gui.run_steps(3);
    let bench = bench::bench();
    for _ in 0..3000 {
        if gui.state().views.collages.is_done() {
            return gui.run_steps(3);
        }
        while bench.step(|name| name != ASIDE).is_some() {}
        gui.step();
    }
    let state = gui.state().views.collages.state();
    panic!("still open: {:?}, {state}", bench.open());
}

/// Does the work until all birds are cut out and the collage is finished.
#[track_caller]
fn cut_out(gui: &mut Gui) {
    gui.run_steps(3);
    let bench = bench::bench();
    for _ in 0..3000 {
        if !gui.state().views.collages.is_cutting() {
            return settle(gui);
        }
        while bench.step(|name| name != ASIDE).is_some() {}
        gui.step();
    }
    panic!("still open: {:?}", bench.open());
}

#[test]
fn a_collage_is_there_at_once_and_everything_can_be_undone() {
    for size in [[390.0, 844.0], [1280.0, 800.0]] {
        let mut gui = collages(size);
        assert_sees(&gui, &["Side by side", "Shuffle", "Save"]);
        let first = gui.state().views.collages.offer(&gui.state().collection);
        click(&mut gui, "Circle");
        settle(&mut gui);
        assert_sees(&gui, &["Circle: "]);
        click(&mut gui, "Shuffle");
        settle(&mut gui);
        for _ in 0..2 {
            click(&mut gui, "Undo");
            settle(&mut gui);
        }
        assert_sees(&gui, &["Side by side: "]);
        // The file is made when the sheet opens.
        click(&mut gui, "Save");
        let start = std::time::Instant::now();
        let offer = loop {
            gui.step();
            let app = gui.state();
            let offer = app.views.collages.offer(&app.collection);
            assert_eq!(offer.problem, None);
            if offer.file.is_some() {
                break offer;
            }
            assert!(
                start.elapsed().as_secs() < 120,
                "the file does not get done"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        let picture = image::load_from_memory(&offer.file.unwrap()).unwrap();
        assert_eq!(Some([picture.width(), picture.height()]), offer.size);
        assert_eq!(offer.size.is_some(), first.size.is_some());
        assert!(offer.command.starts_with("beaker collage --size"));
    }
}

#[test]
fn a_bird_can_be_taken_out_and_put_back() {
    let mut gui = collages([390.0, 844.0]);
    let ctx = gui.ctx.clone();
    let at = gui.state().views.collages.a_bird();
    touch(&mut gui, egui::TouchPhase::Start, at);
    touch(&mut gui, egui::TouchPhase::End, at);
    assert_sees(&gui, &["Take out", "Flip", "Done"]);
    let before = chosen(&gui).len();
    click(&mut gui, "Take out");
    settle(&mut gui);
    assert_eq!(chosen(&gui).len(), before - 1);
    click(&mut gui, "Birds");
    click_first(&mut gui, "left out: Taken out");
    settle(&mut gui);
    assert_eq!(chosen(&gui).len(), before);
    // Going up only lets go of a bird.
    touch(&mut gui, egui::TouchPhase::Start, at);
    touch(&mut gui, egui::TouchPhase::End, at);
    gui.state_mut().apply(Action::Up, &ctx);
    step(&mut gui);
    assert!(!sees(&gui, "Take out"));
    assert_eq!(gui.state().nav.place, Place::Collages);
}

/// Which birds are too small depends on the others.
#[test]
fn taking_out_one_bird_takes_out_one_bird() {
    let shown = |gui: &Gui| gui.state().views.collages.birds();
    // Without one of the birds that are not large, most others are, and the smallest one would be too small.
    let sizes = [110, 200, 200, 200, 200, 400, 400, 400, 400];
    // Without one of the large ones, there would be room for the small one.
    let filled = [400, 400, 400, 400, 400, 400, 110];
    for (sizes, before, back) in [
        (&sizes[..], 9, "left out: Taken out"),
        (&filled, 6, "left out: Too small"),
    ] {
        let mut gui = collages([390.0, 844.0]);
        gui.state_mut().views.collages.resize(sizes);
        settle(&mut gui);
        assert_eq!(shown(&gui), before);
        gui.state_mut().views.collages.remove(1);
        settle(&mut gui);
        assert_eq!(shown(&gui), before - 1);
        // Every bird can come back, and "Undo" brings back what was there.
        click(&mut gui, "Birds");
        assert_sees(&gui, &[back]);
        click_first(&mut gui, back);
        settle(&mut gui);
        assert_eq!(shown(&gui), before);
        let ctx = gui.ctx.clone();
        for birds in [before - 1, before] {
            gui.state_mut().apply(Action::Undo, &ctx);
            settle(&mut gui);
            assert_eq!(shown(&gui), birds);
        }
    }
}

#[test]
fn a_corrected_name_is_below_the_bird_at_once() {
    let mut gui = collages([1280.0, 800.0]);
    let ctx = gui.ctx.clone();
    gui.state_mut().views.collages.choose_design(Kind::Guide);
    settle(&mut gui);
    let names = |gui: &Gui| gui.state().views.collages.names();
    let before = names(&gui);
    assert!(!before.contains(&"Diomedea exulans".into()));
    let mut birds = Vec::from_iter(gui.state().views.collages.where_birds_are().into_keys());
    birds.retain(|bird| gui.state().collection.name(*bird).1.is_some());
    assert_eq!(before.len(), birds.len());
    let bird = birds[0];
    let name = crate::collection::tests::name(("Diomedea exulans", "Snowy Albatross"), 1.0);
    let name = Action::Name(vec![(bird, Some(name))]);
    gui.state_mut().apply(Action::Show(Over::Collage), &ctx);
    step(&mut gui);
    assert_sees(&gui, &["Copy as a command"]);
    gui.state_mut().apply(name, &ctx);
    settle(&mut gui);
    assert!(names(&gui).contains(&"Diomedea exulans".into()));
    // The command would print the other name.
    assert!(!sees(&gui, "Copy as a command"));
    // Nothing is made again for a design without names.
    gui.state_mut().views.collages.choose_design(Kind::Page);
    settle(&mut gui);
    assert!(names(&gui).is_empty());
}

#[test]
fn true_sizes_follow_the_names_of_the_birds() {
    let mut gui = collages([1280.0, 800.0]);
    let ctx = gui.ctx.clone();
    let there = gui.state().views.collages.where_birds_are();
    let bird = there.into_keys().next().unwrap();
    let size = |gui: &Gui| {
        let collages = &gui.state().views.collages;
        let at = collages.where_birds_are()[&bird];
        let mut poses = collages.poses().into_iter();
        let pose = poses.find(|(other, _)| <[f32; 2]>::from(*other) == at);
        pose.unwrap().1.size
    };
    let sizes = [
        ("Regulus regulus", "Goldcrest"),
        ("Diomedea exulans", "Snowy Albatross"),
    ]
    .map(|name| {
        let name = crate::collection::tests::name(name, 1.0);
        let name = Action::Name(vec![(bird, Some(name))]);
        gui.state_mut().apply(name, &ctx);
        settle(&mut gui);
        let switch = |gui: &mut Gui| {
            gui.get_by_label("True sizes").click_accesskit();
            settle(gui);
        };
        switch(&mut gui);
        rest(&mut gui);
        let found = size(&gui);
        switch(&mut gui);
        found
    });
    // The photo has too few pixels for an albatross of its full size.
    assert!(1.3 * sizes[0] < sizes[1], "{sizes:?}");
}

/// A bird, where it is, how far it is turned, and whether it is mirrored.
type Pose = (usize, egui::Pos2, f32, bool);

/// The birds of the collage, from back to front.
fn birds(gui: &Gui) -> Vec<Pose> {
    let poses = gui.state().views.collages.poses().into_iter();
    let pose =
        |(at, place): (_, beaker::collage::Place)| (place.bird, at, place.turn, place.is_mirrored);
    poses.map(pose).collect()
}

/// How many birds are not where they were. The others can be in front of other ones now.
fn moved(before: &[Pose], now: &[Pose]) -> usize {
    let is_same = |one: &Pose, other: &Pose| {
        let is_near = (one.1 - other.1).length() < 0.5 && (one.2 - other.2).abs() < 0.5;
        (one.0, one.3) == (other.0, other.3) && is_near
    };
    let has_moved = |one: &&Pose| !now.iter().any(|other| is_same(one, other));
    before.iter().filter(has_moved).count()
}

/// Waits until the collage is finished and its birds are still.
fn rest(gui: &mut Gui) {
    settle(gui);
    be_still(gui);
    // A better cutout can have come in the meantime, after which all are arranged anew.
    while !gui.state().views.collages.is_done() {
        settle(gui);
        be_still(gui);
    }
}

/// Also waits for birds that are leaving. They stay where they are, but become smaller until they are gone.
fn be_still(gui: &mut Gui) {
    loop {
        let before = gui.state().views.collages.poses();
        gui.run_steps(5);
        if before == gui.state().views.collages.poses() {
            return;
        }
    }
}

/// Moves a bird by some points with a finger, and checks in each frame that it is under the finger, and that the others
/// do nothing.
fn drag(gui: &mut Gui, at: [f32; 2], by: [f32; 2], is_held: bool) {
    use egui::TouchPhase::{End, Move, Start};
    let first = birds(gui);
    let others = |bird: usize, all: Vec<Pose>| {
        let mut others = Vec::from_iter(all.into_iter().filter(|one| one.0 != bird));
        others.sort_by_key(|one| one.0);
        others
    };
    touch(gui, Start, at);
    if is_held {
        gui.run_steps(60);
        assert_sees(gui, &["Take out"]);
    }
    let mut off = None;
    for k in 1..=20 {
        let part = k as f32 / 20.0;
        let finger = [at[0] + part * by[0], at[1] + part * by[1]];
        touch(gui, Move, finger);
        let now = birds(gui);
        let (bird, pos, ..) = *now.last().unwrap();
        // Up to 6 points, it could still be a touch without a movement.
        if (part * by[0]).hypot(part * by[1]) > 7.0 || is_held {
            let own = pos - egui::Pos2::from(finger);
            let known = *off.get_or_insert(own);
            assert!((own - known).length() < 0.1, "{own:?} instead of {known:?}");
            // It begins to move a little after the finger, and then does not jump to it.
            let start = first.iter().find(|one| one.0 == bird).unwrap().1;
            let late = own - (start - egui::Pos2::from(at));
            assert!(late.length() < 12.0, "it is {late:?} behind the finger");
        }
        assert_eq!(now.len(), first.len());
        let (now, first) = match off {
            Some(_) => (others(bird, now), others(bird, first.clone())),
            None => (now, first.clone()),
        };
        for (now, first) in now.iter().zip(&first) {
            let off = now.1 - first.1;
            let is_same = (now.0, now.3) == (first.0, first.3) && off.length() < 0.1;
            assert!(
                is_same && (now.2 - first.2).abs() < 0.1,
                "{first:?} {off:?} {now:?}"
            );
        }
    }
    let last = birds(gui);
    touch(gui, End, [at[0] + by[0], at[1] + by[1]]);
    for _ in 0..90 {
        gui.step();
        let now = birds(gui);
        assert_eq!(now.len(), last.len());
        for (now, last) in now.iter().zip(&last) {
            assert_eq!((now.0, now.3), (last.0, last.3));
            assert!((now.1 - last.1).length() < 0.1 && (now.2 - last.2).abs() < 0.1);
        }
    }
}

/// So far towards the middle of the collage, at whose edge a bird stops.
fn inward(gui: &Gui, at: [f32; 2], by: [f32; 2]) -> [f32; 2] {
    let middle = gui.state().views.collages.middle_on_screen();
    [0, 1].map(|k| by[k].copysign(middle[k] - at[k]))
}

#[test]
fn a_finger_moves_a_bird_and_nothing_else() {
    use egui::TouchPhase::{End, Start};
    let mut gui = collages_at(60.0, [390.0, 664.0]);
    rest(&mut gui);
    let first = birds(&gui);
    let at = gui.state().views.collages.a_bird();
    let by = inward(&gui, at, [40.0, 100.0]);
    drag(&mut gui, at, by, false);
    let second = birds(&gui);
    // Then it is held. To let go of it takes a touch.
    let at = [at[0] + by[0], at[1] + by[1]];
    let by = inward(&gui, at, [30.0, 20.0]);
    drag(&mut gui, at, by, false);
    // The finger was already moving when the bird began to follow it, so it need not be on the bird any more.
    let at = birds(&gui).last().unwrap().1.into();
    touch(&mut gui, Start, at);
    touch(&mut gui, End, at);
    assert!(!sees(&gui, "Take out"));
    // Each movement is undone alone.
    for before in [second, first] {
        click(&mut gui, "Undo");
        rest(&mut gui);
        assert_eq!(moved(&before, &birds(&gui)), 0);
    }
    let at = gui.state().views.collages.a_bird();
    let by = inward(&gui, at, [0.0, 60.0]);
    drag(&mut gui, at, by, true);
    // Another one that is moved comes to the front.
    let at = [at[0] + by[0], at[1] + by[1]];
    touch(&mut gui, Start, at);
    touch(&mut gui, End, at);
    let front = birds(&gui).last().unwrap().0;
    let at = gui.state().views.collages.a_bird_but(Some(front as u32));
    let by = inward(&gui, at, [20.0, 20.0]);
    drag(&mut gui, at, by, false);
    assert_ne!(birds(&gui).last().unwrap().0, front);
}

/// Touches a bird, so that it is held, and returns it and where its handle is.
fn hold(gui: &mut Gui, but: Option<u32>) -> (usize, egui::Pos2) {
    use egui::TouchPhase::{End, Start};
    let at = gui.state().views.collages.a_bird_but(but);
    touch(gui, Start, at);
    touch(gui, End, at);
    gui.run_steps(4);
    assert_sees(gui, &["Take out", "Turn the bird"]);
    let is_it = |one: &Pose| (one.1 - egui::Pos2::from(at)).length() < 1.0;
    let bird = birds(gui).iter().rfind(|one| is_it(one)).unwrap().0;
    (bird, gui.get_by_label("Turn the bird").rect().center())
}

fn pose(gui: &Gui, bird: usize) -> Pose {
    let all = birds(gui);
    *all.iter().find(|one| one.0 == bird).unwrap()
}

/// Goes around the middle of a bird with a finger or the mouse, by so many degrees.
fn go_around(gui: &mut Gui, middle: egui::Pos2, from: egui::Pos2, degrees: f32, is_mouse: bool) {
    use egui::TouchPhase::{End, Move, Start};
    let at = |part: f32| {
        let away = from - middle;
        let angle = away.angle() + (part * degrees).to_radians();
        middle + egui::Vec2::angled(angle) * away.length()
    };
    match is_mouse {
        true => {
            gui.hover_at(from);
            gui.step();
            gui.drag_at(from);
        }
        false => touch(gui, Start, from.into()),
    }
    gui.step();
    for k in 1..=30 {
        let at = at(k as f32 / 30.0);
        match is_mouse {
            true => gui.hover_at(at),
            false => touch(gui, Move, at.into()),
        }
        gui.step();
    }
    match is_mouse {
        true => gui.drop_at(at(1.0)),
        false => touch(gui, End, at(1.0).into()),
    }
    gui.step();
}

#[test]
fn a_handle_turns_a_bird_and_nothing_else() {
    for (size, is_mouse) in [([390.0, 664.0], false), ([1280.0, 800.0], true)] {
        let mut gui = collages_at(60.0, size);
        rest(&mut gui);
        let first = birds(&gui);
        let (bird, handle) = hold(&mut gui, None);
        let before = pose(&gui, bird);
        go_around(&mut gui, before.1, handle, 50.0, is_mouse);
        // It follows at once, and may have snapped to a right angle.
        let turned = pose(&gui, bird);
        assert!(
            (turned.2 - before.2 - 50.0).abs() < 3.5,
            "{before:?} {turned:?}"
        );
        rest(&mut gui);
        let after = birds(&gui);
        assert_eq!(moved(&first, &after), 1);
        assert_eq!(moved(&[turned], &[pose(&gui, bird)]), 0);
        assert_eq!(turned.3, before.3);
        assert!((turned.1 - before.1).length() < 0.5);
        assert_sees(&gui, &["Take out"]);
        // Flipped, it leans to the other side.
        click(&mut gui, "Flip");
        rest(&mut gui);
        let flipped = pose(&gui, bird);
        assert_eq!(flipped.3, !turned.3);
        assert!((flipped.2 + turned.2).abs() < 0.1, "{flipped:?}");
        click(&mut gui, "Done");
        for before in [&after, &first] {
            click(&mut gui, "Undo");
            rest(&mut gui);
            assert_eq!(moved(before, &birds(&gui)), 0);
        }
    }
}

#[test]
fn a_finger_that_rests_on_the_handle_turns_nothing() {
    use egui::TouchPhase::{End, Move, Start};
    let mut gui = collages_at(60.0, [390.0, 664.0]);
    rest(&mut gui);
    let first = birds(&gui);
    let (bird, handle) = hold(&mut gui, None);
    let before = pose(&gui, bird);
    touch(&mut gui, Start, handle.into());
    gui.run_steps(90);
    assert_eq!(moved(&first, &birds(&gui)), 0);
    touch(&mut gui, End, handle.into());
    rest(&mut gui);
    assert_eq!(birds(&gui), first);
    assert_sees(&gui, &["Take out"]);
    // After a while, it can still begin to turn the bird.
    touch(&mut gui, Start, handle.into());
    gui.run_steps(90);
    let away = handle - before.1;
    let at = before.1 + egui::emath::Rot2::from_angle(1.0) * away;
    for part in [0.3, 0.6, 1.0] {
        touch(&mut gui, Move, (handle + (at - handle) * part).into());
    }
    touch(&mut gui, End, at.into());
    rest(&mut gui);
    assert_eq!(moved(&first, &birds(&gui)), 1);
    assert!((pose(&gui, bird).2 - before.2 - 1_f32.to_degrees()).abs() < 3.5);
    // One step back is enough, so the first touch was none.
    click(&mut gui, "Done");
    click(&mut gui, "Undo");
    rest(&mut gui);
    assert_eq!(moved(&first, &birds(&gui)), 0);
    assert!(gui.state().views.collages.is_new());
}

#[test]
fn a_bird_that_was_turned_does_not_look_at_the_circle() {
    let mut gui = collages_at(60.0, [390.0, 664.0]);
    rest(&mut gui);
    let (bird, handle) = hold(&mut gui, None);
    let before = pose(&gui, bird);
    go_around(&mut gui, before.1, handle, 60.0, false);
    let handle = gui.get_by_label("Turn the bird").rect().center();
    // Close to upright, it is upright.
    let back = pose(&gui, bird).2 - 2.0;
    go_around(&mut gui, before.1, handle, -back, false);
    rest(&mut gui);
    let turned = pose(&gui, bird);
    assert_eq!(turned.2, 0.0, "{back}");
    click(&mut gui, "Flip");
    rest(&mut gui);
    let own = pose(&gui, bird);
    assert_ne!(own.3, turned.3);
    let first = birds(&gui);
    click(&mut gui, "Done");
    click(&mut gui, "Adjust");
    gui.get_by_label("Where I point").click_accesskit();
    rest(&mut gui);
    assert!(moved(&first, &birds(&gui)) > 6);
    assert_eq!(moved(&[own], &[pose(&gui, bird)]), 0);
}

#[test]
fn every_handle_can_be_reached() {
    for size in [[390.0, 664.0], [664.0, 390.0], [1280.0, 800.0]] {
        let mut gui = collages_at(60.0, size);
        rest(&mut gui);
        let canvas = gui.state().views.collages.canvas_on_screen();
        for seat in gui.state().views.collages.chosen() {
            gui.state_mut().views.collages.hold(seat);
            gui.run_steps(3);
            let Some(handle) = gui.query_by_label("Turn the bird") else {
                // It is not in the collage.
                assert!(gui.state().views.collages.is_out(seat), "{seat}");
                continue;
            };
            let handle = handle.rect();
            assert!(canvas.contains(handle.center()), "{size:?} {handle:?}");
            assert!(handle.width() > 43.5 && handle.height() > 43.5);
        }
    }
}

#[test]
fn two_fingers_turn_enlarge_and_move_a_bird() {
    use egui::TouchPhase::{End, Move, Start};
    let mut gui = collages_at(60.0, [390.0, 664.0]);
    rest(&mut gui);
    let first = birds(&gui);
    let (bird, _) = hold(&mut gui, None);
    let before = pose(&gui, bird);
    let size = |gui: &Gui| {
        let poses = gui.state().views.collages.poses().into_iter();
        let mut own = poses.filter(|(_, place)| place.bird == bird);
        own.next().unwrap().1.size
    };
    let large = size(&gui);
    let second = |gui: &mut Gui, phase, at: egui::Pos2| {
        gui.event(Event::Touch {
            device_id: egui::TouchDeviceId(0),
            id: egui::TouchId(1),
            phase,
            pos: at,
            force: None,
        });
        gui.step();
    };
    let by = inward(&gui, before.1.into(), [20.0, 30.0]);
    // They go around each other by 40 degrees and get 1.5 times as far from each other.
    let at = |part: f32, side: f32| {
        let angle = (40.0 * part).to_radians();
        let away = egui::Vec2::angled(angle) * 40.0 * (1.0 + 0.5 * part) * side;
        before.1 + egui::Vec2::from(by) * part + away
    };
    touch(&mut gui, Start, at(0.0, -1.0).into());
    second(&mut gui, Start, at(0.0, 1.0));
    for k in 1..=20 {
        let part = k as f32 / 20.0;
        touch(&mut gui, Move, at(part, -1.0).into());
        second(&mut gui, Move, at(part, 1.0));
    }
    second(&mut gui, End, at(1.0, 1.0));
    touch(&mut gui, End, at(1.0, -1.0).into());
    let after = pose(&gui, bird);
    assert!(
        (after.2 - before.2 - 40.0).abs() < 4.0,
        "{before:?} {after:?}"
    );
    assert!(
        (size(&gui) / large - 1.5).abs() < 0.1,
        "{}",
        size(&gui) / large
    );
    let way = after.1 - before.1 - egui::Vec2::from(by);
    assert!(way.length() < 6.0, "{before:?} {after:?} {by:?}");
    rest(&mut gui);
    let end = pose(&gui, bird);
    assert!((end.1 - after.1).length() < 0.5 && (end.2 - after.2).abs() < 0.5);
    assert!((size(&gui) / large - 1.5).abs() < 0.1);
    assert_sees(&gui, &["Take out"]);
    assert_eq!(moved(&first, &birds(&gui)), 1);
    click(&mut gui, "Done");
    click(&mut gui, "Undo");
    rest(&mut gui);
    assert_eq!(moved(&first, &birds(&gui)), 0);
}

/// The last cutouts can come at any time, also while a person moves a bird.
#[test]
fn better_cutouts_move_no_other_bird() {
    use egui::TouchPhase::{End, Move, Start};
    let mut gui = collages_at(60.0, [390.0, 664.0]);
    rest(&mut gui);
    let first = birds(&gui);
    gui.state_mut().views.collages.cut_anew();
    rest(&mut gui);
    assert_eq!(moved(&first, &birds(&gui)), 0);
    // They have been ordered, but are not on the screen when the finger comes.
    gui.state_mut().views.collages.cut_anew();
    gui.step();
    let at = gui.state().views.collages.a_bird();
    touch(&mut gui, Start, at);
    for k in 1..=30 {
        touch(&mut gui, Move, [at[0], at[1] + 2.0 * k as f32]);
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    touch(&mut gui, End, [at[0], at[1] + 60.0]);
    rest(&mut gui);
    let second = birds(&gui);
    assert_eq!(moved(&first, &second), 1);
    // But to shuffle them is a wish.
    click(&mut gui, "Done");
    click(&mut gui, "Shuffle");
    rest(&mut gui);
    assert!(moved(&second, &birds(&gui)) > 6);
}

/// The last birds can come while a finger is on its way to the handle.
#[test]
fn nothing_moves_away_while_a_bird_is_held() {
    let mut gui = collages_at(60.0, [390.0, 664.0]);
    rest(&mut gui);
    let all = birds(&gui).len();
    gui.state_mut().views.collages.hold_back(4);
    wait_until(&mut gui, |gui| birds(gui).len() == all - 4);
    be_still(&mut gui);
    let first = birds(&gui);
    let (_, handle) = hold(&mut gui, None);
    gui.state_mut().views.collages.hold_back(0);
    rest(&mut gui);
    assert_eq!(moved(&first, &birds(&gui)), 0);
    assert_eq!(birds(&gui).len(), all - 4);
    let now = gui.get_by_label("Turn the bird").rect().center();
    assert!((now - handle).length() < 1.0, "{handle} {now}");
    // They come when the bird is let go.
    click(&mut gui, "Done");
    wait_until(&mut gui, |gui| birds(gui).len() == all);
}

/// Birds that are cut out after a person has moved one would move all the others.
#[test]
fn late_birds_wait_until_they_are_asked_for() {
    for is_selected in [false, true] {
        late_birds_wait(is_selected);
    }
}

fn late_birds_wait(is_selected: bool) {
    use egui::TouchPhase::{End, Start};
    let mut gui = collages_at(60.0, [390.0, 664.0]);
    if is_selected {
        let of = Make::Of(places(&gui).into_keys().collect());
        let ctx = gui.ctx.clone();
        gui.state_mut().apply(Action::Make(of), &ctx);
    }
    rest(&mut gui);
    let all = birds(&gui).len();
    gui.state_mut().views.collages.hold_back(4);
    wait_until(&mut gui, |gui| birds(gui).len() == all - 4);
    be_still(&mut gui);
    let at = gui.state().views.collages.a_bird();
    let by = inward(&gui, at, [40.0, 100.0]);
    drag(&mut gui, at, by, false);
    let before = birds(&gui);
    gui.state_mut().views.collages.hold_back(0);
    rest(&mut gui);
    assert_eq!(birds(&gui).len(), before.len());
    assert_eq!(moved(&before, &birds(&gui)), 0);
    click(&mut gui, "Done");
    // Nothing is said as long as birds are being cut out.
    wait_for(&mut gui, "4 birds not in it yet");
    click(&mut gui, "Add");
    rest(&mut gui);
    assert!(!sees(&gui, "not in it yet"));
    let after = birds(&gui);
    assert_eq!(after.len(), all);
    // The one that was moved is still there, but the new arrangement can turn it a little.
    let own = *before.last().unwrap();
    let now = *after.iter().find(|one| one.0 == own.0).unwrap();
    assert!((now.1 - own.1).length() < 0.5, "{own:?} {now:?}");
    // A bird that is taken out leaves a gap.
    let at = gui.state().views.collages.a_bird_but(Some(own.0 as u32));
    touch(&mut gui, Start, at);
    touch(&mut gui, End, at);
    click(&mut gui, "Take out");
    wait_until(&mut gui, |gui| birds(gui).len() == all - 1);
    rest(&mut gui);
    assert_eq!(moved(&after, &birds(&gui)), 1);
    // Whoever is quick does not wait for the pictures between.
    for is_undo in [true, false, true] {
        match is_undo {
            true => gui.state_mut().views.collages.undo(),
            false => gui.state_mut().views.collages.redo(),
        }
        gui.step();
    }
    rest(&mut gui);
    assert_eq!(birds(&gui).len(), all);
    assert_eq!(moved(&after, &birds(&gui)), 0);
}

/// The last birds come between the touch and the movement of the finger.
#[test]
fn birds_that_come_while_one_is_moved_wait() {
    use egui::TouchPhase::{End, Move, Start};
    let mut gui = collages_at(60.0, [390.0, 664.0]);
    rest(&mut gui);
    let all = birds(&gui).len();
    gui.state_mut().views.collages.hold_back(4);
    wait_until(&mut gui, |gui| birds(gui).len() == all - 4);
    be_still(&mut gui);
    let before = birds(&gui);
    let at = gui.state().views.collages.a_bird();
    touch(&mut gui, Start, at);
    gui.state_mut().views.collages.hold_back(0);
    gui.step();
    // They are arranged before egui knows that this is a drag. On a fast computer, that happens without a pause, too.
    std::thread::sleep(Duration::from_secs(1));
    gui.step();
    for k in 1..=30 {
        touch(&mut gui, Move, [at[0], at[1] + 2.0 * k as f32]);
        std::thread::sleep(Duration::from_millis(20));
    }
    touch(&mut gui, End, [at[0], at[1] + 60.0]);
    rest(&mut gui);
    assert_eq!(birds(&gui).len(), all - 4);
    assert_eq!(moved(&before, &birds(&gui)), 1);
    // To shuffle them moves all, and "Undo" goes back.
    let after = birds(&gui);
    click(&mut gui, "Done");
    click(&mut gui, "Shuffle");
    rest(&mut gui);
    assert_eq!(birds(&gui).len(), all);
    click(&mut gui, "Undo");
    rest(&mut gui);
    assert_eq!(birds(&gui).len(), all - 4);
    assert_eq!(moved(&after, &birds(&gui)), 0);
    // Nothing is said as long as birds are being cut out.
    wait_for(&mut gui, "4 birds not in it yet");
}

/// Other changes to the birds do not move those that a person has arranged, and "Undo" brings back every place.
#[test]
fn undo_goes_back_to_the_places_before() {
    let mut gui = collages_at(60.0, [390.0, 844.0]);
    cut_out(&mut gui);
    rest(&mut gui);
    let at = gui.state().views.collages.a_bird();
    let by = inward(&gui, at, [40.0, 100.0]);
    drag(&mut gui, at, by, false);
    click(&mut gui, "Done");
    let before = birds(&gui);
    // A bird that is put in needs a place, so all are arranged anew.
    let mut all = (0..25).map(|photo| Item::bird(photo, 0));
    let new = all.find(|bird| !places(&gui).contains_key(bird)).unwrap();
    gui.state_mut().views.collages.add(new);
    cut_out(&mut gui);
    rest(&mut gui);
    assert_eq!(birds(&gui).len(), before.len() + 1);
    click(&mut gui, "Undo");
    rest(&mut gui);
    assert_eq!(birds(&gui).len(), before.len());
    assert_eq!(moved(&before, &birds(&gui)), 0);
    // One that comes for another one gets its place, and keeps it when others are moved.
    click(&mut gui, "Birds");
    choose_in_row(&mut gui, "Killdeer");
    click(&mut gui, "Photo 3 of 10 of Killdeer");
    cut_out(&mut gui);
    rest(&mut gui);
    let after = birds(&gui);
    assert_eq!(after.len(), before.len());
    assert_eq!(moved(&before, &after), 1);
    let is_new = |one: &&Pose| !before.iter().any(|old| old.0 == one.0);
    let new = after.iter().find(is_new).unwrap().0;
    let at = gui.state().views.collages.a_bird_but(Some(new as u32));
    let by = inward(&gui, at, [20.0, 20.0]);
    drag(&mut gui, at, by, false);
    rest(&mut gui);
    assert_eq!(moved(&after, &birds(&gui)), 1);
    for _ in 0..2 {
        gui.state_mut().views.collages.undo();
        rest(&mut gui);
    }
    assert_eq!(moved(&before, &birds(&gui)), 0);
}

/// The example photos, of which nothing is known yet but their dates, and what beaker is going to find in them. The page of
/// collages is open.
fn analyzing_at(size: [f32; 2]) -> (Gui<'static>, Vec<Record>) {
    let mut gui = gui_at(60.0, size, Vec::new(), cutouts());
    gui.state_mut().show_examples();
    gui.step();
    let photos = &gui.state().collection.photos;
    let sources = Vec::from_iter(photos.iter().map(|photo| photo.source.clone()));
    let records = Vec::from_iter(photos.iter().map(|photo| photo.record.clone()));
    let ctx = gui.ctx.clone();
    gui.state_mut().status.begin();
    let found = Found {
        photos: sources,
        ..Found::default()
    };
    let news = [News::Found(Arc::new(found)), News::Known(Known::default())];
    send(&mut gui, news);
    gui.state_mut().apply(Action::Go(Place::Collages), &ctx);
    gui.run_steps(5);
    (gui, records)
}

/// On the page of collages and on that of animations, which waits for more.
#[test]
fn one_line_fills_once_until_everything_is_there() {
    for place in [Place::Collages, Place::Animation] {
        let (mut gui, records) = analyzing_at(PHONE);
        let ctx = gui.ctx.clone();
        gui.state_mut().apply(Action::Go(place), &ctx);
        let (mut shares, mut ready) = (Vec::new(), Vec::new());
        // Every single frame counts.
        let mut go_on = |gui: &mut Gui| {
            gui.step();
            shares.push(gui.state().status.wait.share());
            let button = gui.query_by_label("Save");
            ready.push(button.is_some_and(|button| !button.accesskit_node().is_disabled()));
        };
        for photo in 0..25 {
            gui.state().post.send(found_in(&records, photo));
            go_on(&mut gui);
            go_on(&mut gui);
        }
        gui.state().post.send(News::Ended(Ok(())));
        let start = Instant::now();
        let mut rests = 0;
        while rests < 100 {
            assert!(start.elapsed().as_secs() < 120, "{}", all(&gui));
            std::thread::sleep(Duration::from_millis(5));
            go_on(&mut gui);
            rests = if gui.state().status.wait.share().is_some() {
                0
            } else {
                rests + 1
            };
        }
        let end = shares.iter().position(Option::is_none).unwrap();
        assert!(shares[..end].is_sorted(), "{place:?}: {shares:?}");
        assert_eq!(shares[end - 1], Some(1.0));
        assert!(
            shares[end..].iter().all(Option::is_none),
            "{place:?}: {shares:?}"
        );
        ready.dedup();
        assert_eq!(ready, [false, true], "{place:?}");
    }
}

fn found_in(records: &[Record], photo: usize) -> News {
    News::Analyzed(photo, Ok(records[photo].clone()))
}

/// Waits until the birds that beaker has found are in the collage, and nothing moves.
fn wait_for_birds(gui: &mut Gui) -> Vec<Pose> {
    let mut calm = 0;
    while calm < 5 {
        wait_until(gui, |gui| !gui.state().views.collages.is_changing());
        be_still(gui);
        let is_calm = !gui.state().views.collages.is_changing();
        calm = if is_calm { calm + 1 } else { 0 };
    }
    birds(gui)
}

#[test]
fn birds_join_a_collage_during_the_analysis_and_nothing_else_changes() {
    for (size, design) in [
        (PHONE, None),
        (PHONE, Some(Kind::Circle)),
        ([1280.0, 800.0], None),
    ] {
        let (mut gui, records) = analyzing_at(size);
        gui.state_mut().views.collages.set_design(design);
        let look = |gui: &Gui| {
            let row = Kind::ALL.map(|kind| {
                let mut tiles = gui.query_all_by_label(kind.title(20));
                tiles.next().map(|tile| tile.rect())
            });
            assert!(row.iter().flatten().count() > 4);
            (gui.state().views.collages.shown_design(), row)
        };
        // The first bird is there at once.
        send(&mut gui, [found_in(&records, 0)]);
        let mut before = wait_for_birds(&mut gui);
        assert_eq!(before.len(), 1);
        let first = look(&gui);
        assert_eq!(first.0, design.unwrap_or(Kind::Page));
        // Each of the others has a free place.
        for photo in 1..25 {
            send(&mut gui, [found_in(&records, photo)]);
            let now = wait_for_birds(&mut gui);
            assert!(now.len() >= before.len());
            assert_eq!(moved(&before, &now), 0, "photo {photo}, {size:?}");
            assert_eq!(look(&gui), first);
            before = now;
        }
        assert!(before.len() > 15);
        send(&mut gui, [News::Ended(Ok(()))]);
        rest(&mut gui);
        assert_eq!(look(&gui).0, first.0);
        assert_eq!(moved(&before, &birds(&gui)), 0);
        // Whoever shuffles the birds gets the same collage as if they had come together.
        let mut anew = collages_at(60.0, size);
        anew.state_mut().views.collages.set_design(design);
        rest(&mut anew);
        for gui in [&mut gui, &mut anew] {
            click(gui, "Shuffle");
            rest(gui);
        }
        let places = |gui: &Gui| {
            let place = |one: Pose| {
                let [x, y, turn] = [one.1.x, one.1.y, one.2].map(|value| value.round() as i32);
                (y, x, turn, one.3)
            };
            let mut all = Vec::from_iter(birds(gui).into_iter().map(place));
            all.sort();
            all
        };
        assert_eq!(places(&gui).len(), 20);
        assert_eq!(places(&gui), places(&anew));
    }
}

/// Every bird has its place already, so the end of the work is no reason for another arrangement.
#[test]
fn the_last_cutout_moves_no_bird() {
    let (mut gui, records) = analyzing_at([390.0, 664.0]);
    send(&mut gui, (0..25).map(|photo| found_in(&records, photo)));
    let before = wait_for_birds(&mut gui);
    let _ = cut_by_hand(&mut gui);
    gui.state_mut().views.collages.cut_out_last(false);
    send(&mut gui, [News::Ended(Ok(()))]);
    for _ in 0..40 {
        std::thread::sleep(Duration::from_millis(10));
        step(&mut gui);
    }
    assert!(gui.state().views.collages.is_cutting());
    assert_eq!(moved(&before, &birds(&gui)), 0);
    gui.state_mut().views.collages.cut_out_last(true);
    rest(&mut gui);
    assert_eq!(moved(&before, &birds(&gui)), 0);
}

/// Names come after the birds, one by one.
#[test]
fn few_birds_move_while_they_get_their_names() {
    let (mut gui, records) = analyzing_at(PHONE);
    let nameless = |photo: usize| {
        let mut record = records[photo].clone();
        for bird in record.birds.iter_mut().flatten() {
            bird.species = None;
        }
        News::Analyzed(photo, Ok(record))
    };
    // A photo without a bird is analyzed, too, and says nothing about names.
    let empty = Record {
        birds: Some(Vec::new()),
        ..records[0].clone()
    };
    send(&mut gui, [News::Analyzed(0, Ok(empty))]);
    send(&mut gui, (1..5).map(nameless));
    assert!(wait_for_birds(&mut gui).len() > 1);
    send(&mut gui, (5..25).map(nameless));
    let mut before = wait_for_birds(&mut gui);
    let mut moves = 0;
    for photo in 1..25 {
        send(&mut gui, [found_in(&records, photo)]);
        let now = wait_for_birds(&mut gui);
        assert!(now.len() >= before.len());
        moves += usize::from(moved(&before, &now) > 0);
        before = now;
    }
    assert!(moves < 3, "{moves}");
    send(&mut gui, [News::Ended(Ok(()))]);
    rest(&mut gui);
}

/// A person who changes something early sees the same design as before.
#[test]
fn the_design_stays_when_one_of_the_first_birds_is_moved() {
    for count in 1..4 {
        let (mut gui, records) = analyzing_at([390.0, 664.0]);
        send(&mut gui, (0..count).map(|photo| found_in(&records, photo)));
        let before = wait_for_birds(&mut gui);
        assert_eq!(before.len(), count);
        let free = gui.state().views.collages.free_places();
        assert!(free > 10);
        let at = gui.state().views.collages.a_bird();
        let by = inward(&gui, at, [40.0, 100.0]);
        drag(&mut gui, at, by, false);
        let own = wait_for_birds(&mut gui);
        let design = |gui: &Gui| gui.state().views.collages.shown_design();
        assert_eq!(
            (own.len(), moved(&before, &own), design(&gui)),
            (count, 1, Kind::Page)
        );
        // The last bird cannot be taken out, however many are still to come.
        assert_eq!(sees(&gui, "Take out"), count > 1);
        click(&mut gui, "Done");
        // Undone, everything is as before, and other birds come again.
        click(&mut gui, "Undo");
        assert_eq!(moved(&before, &wait_for_birds(&mut gui)), 0);
        assert_eq!(gui.state().views.collages.free_places(), free);
        send(&mut gui, (count..8).map(|photo| found_in(&records, photo)));
        let after = wait_for_birds(&mut gui);
        assert!(after.len() > count);
        assert_eq!(moved(&before, &after), 0);
    }
}

#[test]
fn a_bird_can_be_taken_out_and_come_back_during_the_analysis() {
    let (mut gui, records) = analyzing_at([390.0, 664.0]);
    send(&mut gui, (0..6).map(|photo| found_in(&records, photo)));
    let before = wait_for_birds(&mut gui);
    let at = gui.state().views.collages.a_bird();
    touch(&mut gui, egui::TouchPhase::Start, at);
    touch(&mut gui, egui::TouchPhase::End, at);
    click(&mut gui, "Take out");
    assert_eq!(wait_for_birds(&mut gui).len(), before.len() - 1);
    // Nobody fills other places any more.
    assert_eq!(gui.state().views.collages.free_places(), 0);
    click(&mut gui, "Undo");
    assert_eq!(moved(&before, &wait_for_birds(&mut gui)), 0);
    send(&mut gui, (6..9).map(|photo| found_in(&records, photo)));
    let after = wait_for_birds(&mut gui);
    assert!(after.len() > before.len());
    assert_eq!(moved(&before, &after), 0);
}

#[test]
fn another_photo_of_a_bird_gets_its_place_during_the_analysis() {
    let (mut gui, records) = analyzing_at([390.0, 664.0]);
    send(&mut gui, (0..25).map(|photo| found_in(&records, photo)));
    wait_for_birds(&mut gui);
    let before = places(&gui);
    let mut all = (0..25).map(|photo| Item::bird(photo, 0));
    let new = all.find(|bird| !before.contains_key(bird)).unwrap();
    let old = gui.state_mut().views.collages.hold_other(new);
    let free = gui.state().views.collages.free_places();
    let ctx = gui.ctx.clone();
    let poses = birds(&gui);
    gui.state_mut().apply(Action::Make(Make::Swap(new)), &ctx);
    let now = wait_for_birds(&mut gui);
    assert_eq!(moved(&poses, &now), 1);
    assert_eq!(gui.state().views.collages.free_places(), free);
    let [before, now] = [before[&old], places(&gui)[&new]].map(egui::Pos2::from);
    assert!((now - before).length() < 40.0, "{before} {now}");
}

/// Without free places, a design begins with the birds that are there.
#[test]
fn a_field_guide_begins_with_few_birds() {
    let (mut gui, records) = analyzing_at([390.0, 664.0]);
    gui.state_mut().views.collages.set_design(Some(Kind::Guide));
    send(&mut gui, (0..3).map(|photo| found_in(&records, photo)));
    assert_eq!(wait_for_birds(&mut gui).len(), 3);
}

/// The places that are free are not birds: nobody can touch them, and they are gone once a person moves a bird.
#[test]
fn a_bird_can_be_moved_during_the_analysis() {
    let (mut gui, records) = analyzing_at([390.0, 664.0]);
    send(&mut gui, (0..6).map(|photo| found_in(&records, photo)));
    let before = wait_for_birds(&mut gui);
    let at = gui.state().views.collages.a_bird();
    let by = inward(&gui, at, [40.0, 100.0]);
    drag(&mut gui, at, by, false);
    let own = wait_for_birds(&mut gui);
    assert_eq!(moved(&before, &own), 1);
    send(&mut gui, (6..25).map(|photo| found_in(&records, photo)));
    send(&mut gui, [News::Ended(Ok(()))]);
    rest(&mut gui);
    assert_eq!(birds(&gui).len(), own.len());
    assert_eq!(moved(&own, &birds(&gui)), 0);
    click(&mut gui, "Done");
    wait_for(&mut gui, "not in it yet");
}

/// The file is the picture on the screen, which stays as long as the sheet is open.
#[test]
fn a_collage_that_is_saved_during_the_analysis_stays() {
    let (mut gui, records) = analyzing_at([390.0, 664.0]);
    send(&mut gui, (0..4).map(|photo| found_in(&records, photo)));
    let before = wait_for_birds(&mut gui);
    assert_eq!(before.len(), 4);
    let free = gui.state().views.collages.free_places();
    assert!(free > 0);
    let ctx = gui.ctx.clone();
    gui.state_mut().apply(Action::Show(Over::Collage), &ctx);
    send(&mut gui, (4..8).map(|photo| found_in(&records, photo)));
    assert!(file(&mut gui).file.is_some());
    assert_eq!(birds(&gui), before);
    // The others come when it is closed.
    gui.state_mut().apply(Action::Close, &ctx);
    send(&mut gui, (8..25).map(|photo| found_in(&records, photo)));
    send(&mut gui, [News::Ended(Ok(()))]);
    rest(&mut gui);
    assert_eq!(birds(&gui).len(), 20);
    assert_eq!(moved(&before, &birds(&gui)), 0);
}

#[test]
fn another_design_keeps_growing() {
    let (mut gui, records) = analyzing_at([390.0, 664.0]);
    send(&mut gui, (0..3).map(|photo| found_in(&records, photo)));
    wait_for_birds(&mut gui);
    click(&mut gui, Kind::Circle.title(20));
    let before = wait_for_birds(&mut gui);
    send(&mut gui, (3..7).map(|photo| found_in(&records, photo)));
    let now = wait_for_birds(&mut gui);
    assert!(now.len() > before.len());
    assert_eq!(moved(&before, &now), 0);
    send(&mut gui, (7..25).map(|photo| found_in(&records, photo)));
    send(&mut gui, [News::Ended(Ok(()))]);
    rest(&mut gui);
    assert_eq!(birds(&gui).len(), 20);
    assert_eq!(gui.state().views.collages.shown_design(), Kind::Circle);
    assert!(!sees(&gui, "not in it yet"));
}

/// Without a choice, the color is only chosen for the birds at the end.
#[test]
fn a_chosen_background_stays_during_the_analysis_and_after_it() {
    let sunset = Scenery::Sunset;
    for (name, paper, color) in [
        ("Sunset", Paper::Picture(sunset), sunset.origin().color),
        ("White", Paper::Color([255; 3]), [255; 3]),
    ] {
        for is_early in [true, false] {
            let (mut gui, records) = analyzing_at([390.0, 664.0]);
            if is_early {
                gui.state_mut().views.collages.set_paper(paper);
            }
            send(&mut gui, (0..3).map(|photo| found_in(&records, photo)));
            let mut before = wait_for_birds(&mut gui);
            if !is_early {
                gui.get_by_role_and_label(egui::Role::Tab, "Paper").click();
                step(&mut gui);
                gui.get_by_label(name).click_accesskit();
                step(&mut gui);
                assert_eq!(moved(&before, &wait_for_birds(&mut gui)), 0);
            }
            let is_picture = matches!(paper, Paper::Picture(_));
            let should = Some((Some(color), is_picture));
            let ground = |gui: &Gui| gui.state().views.collages.shown_ground();
            assert_eq!(ground(&gui), should, "{name} {is_early}");
            for photo in 3..10 {
                send(&mut gui, [found_in(&records, photo)]);
                let now = wait_for_birds(&mut gui);
                assert_eq!((ground(&gui), moved(&before, &now)), (should, 0));
                before = now;
            }
            assert!(before.len() > 3 && gui.state().views.collages.free_places() > 0);
            send(&mut gui, (10..25).map(|photo| found_in(&records, photo)));
            send(&mut gui, [News::Ended(Ok(()))]);
            rest(&mut gui);
            assert_eq!(birds(&gui).len(), 20);
            assert_eq!(ground(&gui), should, "{name} {is_early}");
            assert_eq!(gui.state().views.collages.shown_paper(), Some(paper));
        }
    }
}

/// Beaker comes with the dates of the examples, so they do not change places when it analyzes them.
#[test]
fn examples_are_in_order_before_they_are_analyzed() {
    let (mut gui, records) = analyzing_at(PHONE);
    assert!(gui.state().has_examples);
    let dates = |gui: &Gui| {
        let photos = gui.state().collection.photos.iter();
        Vec::from_iter(photos.map(|photo| (photo.record.taken, photo.size())))
    };
    let before = dates(&gui);
    assert!(before
        .iter()
        .all(|(taken, size)| taken.is_some() && size.is_some()));
    send(&mut gui, (0..25).map(|photo| found_in(&records, photo)));
    assert_eq!(dates(&gui), before);
}

/// While all birds are cut out again, the picture stays.
#[test]
fn a_collage_that_breaks_once_stays() {
    let mut gui = collages_at(60.0, [390.0, 664.0]);
    rest(&mut gui);
    let before = birds(&gui).len();
    gui.state_mut().views.collages.break_down();
    let start = Instant::now();
    gui.run_steps(3);
    while !gui.state().views.collages.is_done() {
        assert!(start.elapsed() < Duration::from_secs(120));
        assert_eq!(birds(&gui).len(), before);
        std::thread::sleep(Duration::from_millis(10));
        gui.step();
    }
    assert_eq!(birds(&gui).len(), before);
}

/// It does not wait for the end of the analysis.
#[test]
fn a_collage_that_breaks_during_the_analysis_goes_on() {
    let (mut gui, records) = analyzing_at([390.0, 664.0]);
    send(&mut gui, (0..5).map(|photo| found_in(&records, photo)));
    let before = wait_for_birds(&mut gui).len();
    gui.state_mut().views.collages.break_down();
    assert_eq!(wait_for_birds(&mut gui).len(), before);
    send(&mut gui, (5..8).map(|photo| found_in(&records, photo)));
    assert!(wait_for_birds(&mut gui).len() > before);
}

#[test]
fn birds_look_only_at_the_circle() {
    use egui::TouchPhase::{End, Move, Start};
    let mut gui = collages_at(60.0, [390.0, 664.0]);
    rest(&mut gui);
    let first = birds(&gui);
    // They have glided to their places, so their turn is not exactly 0.
    let is_upright = |one: &Pose| one.2.abs() < 0.01 && !one.3;
    assert!(first.iter().all(is_upright), "{first:?}");
    // Neither a finger nor a mouse beside the birds changes anything.
    let gap = gui.state().views.collages.a_gap();
    let other = [390.0 - gap[0], 300.0];
    touch(&mut gui, Start, gap);
    touch(&mut gui, Move, other);
    gui.run_steps(30);
    assert_eq!(birds(&gui), first);
    touch(&mut gui, End, other);
    gui.hover_at(egui::Pos2::from(gap));
    gui.run_steps(30);
    rest(&mut gui);
    assert_eq!(birds(&gui), first);

    click(&mut gui, "Adjust");
    // It is the last one in a row that a phone scrolls.
    gui.get_by_label("Where I point").click_accesskit();
    rest(&mut gui);
    let looking = birds(&gui);
    assert_ne!(looking, first);
    gui.hover_at(egui::Pos2::from(other));
    gui.run_steps(30);
    assert_eq!(birds(&gui), looking);

    // The circle can lie on a bird, which stays where it is.
    let from = gui.state().views.collages.pin_on_screen().unwrap();
    let to = [from[0] - 80.0, from[1] + 40.0];
    touch(&mut gui, Start, from);
    for part in [0.25, 0.5, 0.75, 1.0] {
        let at = [from[0] - 80.0 * part, from[1] + 40.0 * part];
        touch(&mut gui, Move, at);
        gui.step();
    }
    gui.run_steps(60);
    let turned = birds(&gui);
    assert_ne!(turned, looking);
    touch(&mut gui, End, to);
    let pin = gui.state().views.collages.pin_on_screen().unwrap();
    assert!((egui::Pos2::from(pin) - egui::Pos2::from(to)).length() < 1.0);
    rest(&mut gui);
    // The picture is what was seen, with two exceptions. A bird for which both sides are about as good can end on the other
    // one, because it does not turn over all the time while the circle moves. And a bird with the circle on its head only
    // turns to it when the circle is released.
    let end = birds(&gui);
    let is_there = |one: &&Pose| {
        end.iter()
            .any(|other| one.0 == other.0 && (one.1 - other.1).length() < 0.5)
    };
    assert_eq!(turned.iter().filter(is_there).count(), end.len());
    let under = gui.state().views.collages.bird_under_pin();
    let others = Vec::from_iter(turned.iter().copied().filter(|one| Some(one.0) != under));
    assert!(moved(&others, &end) <= 1, "{turned:?}\n{end:?}");
    assert!(!sees(&gui, "Take out"));
    gui.state_mut().views.collages.undo();
    rest(&mut gui);
    assert_eq!(moved(&looking, &birds(&gui)), 0);

    // A touch beside the birds brings it there.
    let gap = gui.state().views.collages.a_gap();
    touch(&mut gui, Start, gap);
    touch(&mut gui, End, gap);
    rest(&mut gui);
    let pin = gui.state().views.collages.pin_on_screen().unwrap();
    assert!((egui::Pos2::from(pin) - egui::Pos2::from(gap)).length() < 1.0);
}

/// Whether something notices a tap with frames at these times. The finger comes in the second one and goes in the last.
fn is_tapped(times: &[f64]) -> bool {
    let (ctx, at) = (egui::Context::default(), egui::pos2(20.0, 20.0));
    let mut is_tapped = false;
    for (k, time) in times.iter().enumerate() {
        let mut input = egui::RawInput {
            time: Some(*time),
            ..Default::default()
        };
        if k == 1 {
            input.events = vec![Event::PointerMoved(at), button(at, true)];
        } else if k + 1 == times.len() {
            input.events = vec![button(at, false)];
        }
        super::keep_tap(&ctx, &input);
        let mut output = ctx.run_ui(input, |ui| {
            let (rect, id) = (ui.max_rect(), ui.scope_id().with("bird"));
            is_tapped |= ui.interact(rect, id, egui::Sense::click()).clicked();
        });
        output.textures_delta.clear();
    }
    is_tapped
}

#[test]
fn a_tap_counts_however_slow_the_frames_are() {
    assert!(is_tapped(&[0.0, 0.1, 0.2]));
    assert!(is_tapped(&[0.0, 0.1, 3.0]));
    assert!(is_tapped(&[0.0, 2.0, 2.1, 5.0]));
    // This finger stays down, and beaker had the time to notice.
    assert!(!is_tapped(&[0.0, 0.1, 0.5, 1.0, 1.1]));
}

#[test]
fn a_finger_that_the_system_takes_away_is_lifted() {
    let pos = egui::pos2(10.0, 20.0);
    let cancel = Event::Touch {
        device_id: egui::TouchDeviceId(0),
        id: egui::TouchId(0),
        phase: egui::TouchPhase::Cancel,
        pos,
        force: None,
    };
    let mut events = vec![Event::PointerMoved(pos), cancel, button(pos, true)];
    super::lift_cancelled(&mut events);
    let is_up = |event: &Event| matches!(event, Event::PointerButton { pressed: false, .. });
    assert_eq!(events.iter().position(is_up), Some(3));
    assert_eq!(events.last(), Some(&button(pos, true)));
    // It is no click.
    let mut gui = opened([390.0, 844.0]);
    let ctx = gui.ctx.clone();
    gui.state_mut().apply(Action::Go(Place::Photos), &ctx);
    step(&mut gui);
    let place = gui.get_all_by_label_contains(".jpg").next().unwrap();
    let at = place.rect().center();
    touch(&mut gui, egui::TouchPhase::Start, at.into());
    let mut events = vec![Event::Touch {
        device_id: egui::TouchDeviceId(0),
        id: egui::TouchId(0),
        phase: egui::TouchPhase::Cancel,
        pos: at,
        force: None,
    }];
    super::lift_cancelled(&mut events);
    events.into_iter().for_each(|event| gui.event(event));
    step(&mut gui);
    assert!(gui.state().nav.photo().is_none());
    assert!(!gui.ctx.input(|input| input.pointer.any_down()));
}

/// The birds in the collage and where they are.
fn places(gui: &Gui) -> BTreeMap<Item, [f32; 2]> {
    gui.state().views.collages.where_birds_are()
}

fn chosen(gui: &Gui) -> Vec<u32> {
    gui.state().views.collages.chosen()
}

#[test]
fn birds_are_chosen_beside_the_collage() {
    for size in [[390.0, 844.0], [844.0, 390.0], [1280.0, 800.0]] {
        let mut gui = collages(size);
        let before = BTreeSet::from_iter(chosen(&gui));
        if !sees(&gui, "Choose birds") {
            click(&mut gui, "Birds");
        }
        click(&mut gui, "Choose birds");
        assert_eq!(gui.state().nav.address(), "#collages/birds");
        // One touch takes a bird out, and another one puts it back.
        let bird = "Killdeer, 1 of 10";
        click_first(&mut gui, bird);
        assert_eq!(chosen(&gui).len(), before.len() - 1, "{size:?}");
        click_first(&mut gui, bird);
        assert_eq!(chosen(&gui).len(), before.len());
        for _ in 0..2 {
            click(&mut gui, "Undo");
        }
        assert!(gui.state().views.collages.is_new());
        // Start from none, with two photos of one species.
        click(&mut gui, "None");
        settle(&mut gui);
        assert!(places(&gui).is_empty());
        assert_sees(&gui, &["No birds yet"]);
        click(&mut gui, "Killdeer, 1 of 10");
        settle(&mut gui);
        assert_sees(&gui, &["Side by side: 1 bird"]);
        click(&mut gui, "Killdeer, 2 of 10");
        settle(&mut gui);
        assert_eq!(places(&gui).len(), 2);
        click(&mut gui, "Done");
        settle(&mut gui);
        assert_eq!(gui.state().nav.address(), "#collages");
        assert_sees(&gui, &["2 birds"]);
        // Back to those that beaker chooses.
        for _ in 0..3 {
            click(&mut gui, "Undo");
        }
        settle(&mut gui);
        assert_eq!(BTreeSet::from_iter(chosen(&gui)), before);
        assert!(gui.state().views.collages.is_new());
    }
}

#[test]
fn the_special_bird_of_a_design_is_chosen_under_adjust() {
    for size in [[390.0, 844.0], [1280.0, 800.0]] {
        let mut gui = collages(size);
        cut_out(&mut gui);
        if size[0] < 500.0 {
            click(&mut gui, "Adjust");
        }
        for (kind, question) in [
            (Kind::Mosaic, "The large one"),
            (Kind::Star, "In the middle"),
            (Kind::Rosette, "Birds"),
            (Kind::Ribbons, "Birds"),
            (Kind::Kaleidoscope, "Bird"),
            (Kind::Page, ""),
        ] {
            gui.state_mut().views.collages.choose_design(kind);
            settle(&mut gui);
            if question.is_empty() {
                assert!(!sees(&gui, "Auto"), "{kind:?}");
                continue;
            }
            assert_sees(&gui, &[question, "Auto"]);
            if size[0] < 500.0 {
                // The row of birds doesn't push the names of the knobs out of sight.
                let knob = gui.query_all_by_role(egui::accesskit::Role::Slider).next();
                let end = gui.get_by_label("Save").rect().top() - 12.0;
                let knob = knob.unwrap().rect();
                assert!(knob.bottom() <= end, "{kind:?}: {knob:?}, {end}");
            }
            let star = |gui: &Gui| gui.state().views.collages.special();
            assert_eq!(star(&gui), []);
            // On a computer, the same birds are also in the list of all.
            let is_chosen = |gui: &Gui| {
                let birds = gui.get_all_by_label_contains("Brown Pelican");
                let toggled = birds.last().unwrap().accesskit_node().toggled();
                toggled == Some(egui::accesskit::Toggled::True)
            };
            assert!(!is_chosen(&gui));
            let birds = gui.get_all_by_label_contains("Brown Pelican");
            birds.last().unwrap().click_accesskit();
            settle(&mut gui);
            assert!(is_chosen(&gui));
            let item = star(&gui)[0];
            let name = gui.state().collection.name(item).1.unwrap();
            assert_eq!(name.english.as_deref(), Some("Brown Pelican"));
            gui.get_by_label("Auto").click_accesskit();
            settle(&mut gui);
            assert_eq!(star(&gui), []);
        }
    }
}

#[test]
fn several_birds_are_chosen_for_a_pattern_one_after_the_other() {
    let chosen = |gui: &Gui| {
        let collection = &gui.state().collection;
        let birds = gui.state().views.collages.special().into_iter();
        let names = birds.map(|bird| collection.name(bird).1.unwrap().english.clone().unwrap());
        Vec::from_iter(names)
    };
    // On a computer, the same birds are also in the list of all.
    let touch = |gui: &mut Gui, name: &str| {
        let birds = gui.get_all_by_label_contains(name);
        birds.last().unwrap().click_accesskit();
        gui.step();
    };
    for size in [[390.0, 844.0], [1280.0, 800.0]] {
        let mut gui = collages(size);
        cut_out(&mut gui);
        if size[0] < 500.0 {
            click(&mut gui, "Adjust");
        }
        let names = [
            "Brown Pelican",
            "Killdeer",
            "Red Kite",
            "Southern Lapwing",
            "Rock Kestrel",
        ];
        for (kind, most, why) in [
            (Kind::Rosette, 3, "At most three birds"),
            (Kind::Puzzle, 4, "At most four birds"),
        ] {
            gui.state_mut().views.collages.choose_design(kind);
            settle(&mut gui);
            for count in 1..=most {
                // Nobody waits for the picture.
                touch(&mut gui, names[count - 1]);
                assert_eq!(chosen(&gui), names[..count]);
            }
            settle(&mut gui);
            assert!(!sees(&gui, why));
            touch(&mut gui, names[most]);
            gui.step();
            assert_sees(&gui, &[why]);
            assert_eq!(chosen(&gui), names[..most]);
            // Another touch takes a bird out, and "Undo" brings it back.
            touch(&mut gui, names[1]);
            assert_eq!(chosen(&gui)[..2], [names[0], names[2]]);
            click(&mut gui, "Undo");
            assert_eq!(chosen(&gui), names[..most]);
            // A design that uses one of them starts with the first, and another one replaces all.
            gui.state_mut()
                .views
                .collages
                .choose_design(Kind::Counterchange);
            settle(&mut gui);
            touch(&mut gui, names[2]);
            assert_eq!(chosen(&gui), [names[2]]);
            touch(&mut gui, names[2]);
            assert!(chosen(&gui).is_empty());
            settle(&mut gui);
        }
    }
}

/// They stay where they are in the list, and nothing sounds as if something was wrong with them.
#[test]
fn birds_that_a_large_bird_does_not_need_are_pale() {
    for size in [[390.0, 844.0], [1280.0, 800.0]] {
        let mut gui = collages(size);
        // All birds of the examples, and only room for about 60. With more room, each of them is of use somewhere.
        let photos = gui.state().collection.photos.iter().enumerate();
        let birds = photos.flat_map(|(photo, one)| {
            let birds = 0..one.birds().len();
            birds.map(move |bird| Item::bird(photo, bird))
        });
        let of = Action::Make(Make::Of(birds.collect()));
        let ctx = gui.ctx.clone();
        gui.state_mut().apply(of, &ctx);
        cut_out(&mut gui);
        if size[0] < 500.0 {
            click(&mut gui, "Birds");
        } else {
            click_first(&mut gui, "Birds");
        }
        let all = chosen(&gui).len();
        let collages = &mut gui.state_mut().views.collages;
        collages.choose_design(Kind::Mosaic);
        collages.set_copies(60.0);
        settle(&mut gui);
        let unused = gui
            .query_all_by_label_contains(", not used in this picture")
            .count();
        assert!(unused > 0 && unused < all, "{unused} of {all}");
        assert_sees(&gui, &[&format!("{} birds", all - unused)]);
        if size[0] > 500.0 {
            assert_sees(&gui, &[&format!("{unused} not used")]);
        }
        assert!(!sees(&gui, "left out"));
        gui.state_mut().views.collages.choose_design(Kind::Page);
        settle(&mut gui);
        assert!(!sees(&gui, "not used"));
    }
}

#[test]
fn a_bird_is_swapped_for_another_photo_of_it() {
    for size in [[390.0, 844.0], [1280.0, 800.0]] {
        let mut gui = collages(size);
        // Once all birds are cut out, they are arranged anew.
        cut_out(&mut gui);
        if size[0] < 500.0 {
            click(&mut gui, "Birds");
        } else {
            click_first(&mut gui, "Birds");
        }
        choose_in_row(&mut gui, "Killdeer");
        assert_sees(&gui, &["Other photos of", "Take out"]);
        let before = places(&gui);
        let third = "Photo 3 of 10 of Killdeer";
        let place = |gui: &Gui| gui.get_by_label(third).rect();
        let row = place(&gui);
        click(&mut gui, third);
        // Until the new bird is cut out, the old one stays.
        cut_out(&mut gui);
        assert_eq!(row, place(&gui), "the photos move under the finger");
        let after = places(&gui);
        assert_eq!(before.len(), after.len());
        let gone = Vec::from_iter(before.keys().filter(|bird| !after.contains_key(bird)));
        assert_eq!(gone.len(), 1);
        for (bird, place) in &after {
            if let Some(old) = before.get(bird) {
                let off = (old[0] - place[0]).hypot(old[1] - place[1]);
                assert!(off < 1.0, "{bird:?} moved by {off}");
            }
        }
        // It is still held, so somebody can go on looking.
        assert_sees(&gui, &["Take out"]);
        gui.state_mut().views.collages.undo();
        settle(&mut gui);
        assert!(places(&gui).keys().eq(before.keys()));
        // It stays when another bird is taken out.
        click(&mut gui, third);
        settle(&mut gui);
        click(&mut gui, "Done");
        // The tab that was open before is open again.
        assert!(sees(&gui, "Choose birds"));
        click_first(&mut gui, "African Oystercatcher");
        click(&mut gui, "Take out");
        settle(&mut gui);
        let last = places(&gui);
        assert_eq!(last.len(), after.len() - 1);
        assert!(last.keys().all(|bird| after.contains_key(bird)));
        let last = chosen(&gui);
        // It is still there after photos were added.
        let app = gui.state_mut();
        let collage = app.collage();
        app.close();
        app.last_collage = collage;
        examples::open(&app.post);
        settle(&mut gui);
        assert_eq!(chosen(&gui), last);
        let sees_all = places(&gui).keys().all(|bird| after.contains_key(bird));
        assert!(sees_all);
    }
}

#[test]
fn a_bird_without_another_photo_says_so() {
    let mut gui = collages([390.0, 844.0]);
    click(&mut gui, "Birds");
    choose_in_row(&mut gui, "Brown Pelican");
    assert_sees(&gui, &["No other photo of: Brown Pelican"]);
}

#[test]
fn a_collage_without_birds_because_of_filters_says_so() {
    let mut gui = gui([390.0, 844.0], Vec::new(), Folders::default());
    let ctx = gui.ctx.clone();
    gui.state_mut().show_examples();
    gui.step();
    let filter = Filter {
        text: "ostrich".into(),
        ..Filter::default()
    };
    let app = gui.state_mut();
    app.apply(Action::Filter(filter), &ctx);
    app.apply(Action::Go(Place::Collages), &ctx);
    settle(&mut gui);
    assert_sees(&gui, &["Nothing matches these filters"]);
    click_first(&mut gui, "Remove all filters");
    settle(&mut gui);
    assert_sees(&gui, &["Side by side"]);
}

#[test]
fn an_example_photo_says_who_took_it() {
    let mut gui = gui_at(4.0, [1280.0, 800.0], Vec::new(), Folders::default());
    gui.state_mut().show_examples();
    gui.step();
    for (photo, example) in examples::list().iter().enumerate().take(3) {
        let ctx = gui.ctx.clone();
        let page = Action::Visit(Place::Photos, Step::Photo(Item::bird(photo, 0)));
        gui.state_mut().apply(page, &ctx);
        step(&mut gui);
        let credit = format!("Photo by {}, CC0 1.0", example.author);
        assert_sees(&gui, &[credit.as_str()]);
    }
}

#[test]
fn birds_that_could_not_be_cut_out_are_tried_again() {
    let mut gui = gui_at(4.0, [390.0, 844.0], Vec::new(), Folders::default());
    let ctx = gui.ctx.clone();
    gui.state_mut().show_examples();
    gui.step();
    gui.state_mut().apply(Action::Go(Place::Collages), &ctx);
    // The model is opened when there is a round piece of the photo for each bird, so it cannot fail before that.
    wait_until(&mut gui, |gui| {
        gui.state().views.collages.has_all_pictures()
    });
    assert!(gui.state().views.collages.is_cutting());
    let _ = cut_by_hand(&mut gui);
    let left = Vec::from_iter(gui.state().cuts.iter().map(|cut| cut.number));
    let problem = || Err(NoCutout::Model("no memory".into()));
    send(
        &mut gui,
        left.iter().map(|bird| News::Cut(*bird, problem())),
    );
    wait_for(&mut gui, "birds could not be cut out");
    assert!(!gui.state().views.collages.is_cutting());
    assert!(gui.state().cuts.is_empty());
    click(&mut gui, "Try again");
    gui.step();
    assert!(!sees(&gui, "could not be cut out"));
    // The worker that was there first may have told of one more bird meanwhile.
    for bird in left {
        let is_asked = gui.state().cuts.iter().any(|cut| cut.number == bird);
        assert!(is_asked || gui.state().views.collages.has_cutout(bird));
    }
}

#[test]
fn a_finger_on_a_knob_changes_the_collage_once() {
    let mut gui = collages([390.0, 844.0]);
    click(&mut gui, "Adjust");
    let knob = gui.get_by_label_contains("Space: ").rect().center();
    let at = |x: f32| [knob.x + x, knob.y];
    touch(&mut gui, egui::TouchPhase::Start, at(0.0));
    for x in [10.0, 25.0, 40.0, 60.0] {
        touch(&mut gui, egui::TouchPhase::Move, at(x));
    }
    assert!(sees(&gui, "Space 2"), "{}", all(&gui));
    touch(&mut gui, egui::TouchPhase::End, at(60.0));
    settle(&mut gui);
    click(&mut gui, "Undo");
    settle(&mut gui);
    assert!(gui.state().views.collages.is_new());
}

/// Around one bird, the small pictures of the birds are above the knobs, and together they are too high for the panel.
#[test]
fn a_finger_that_moves_up_on_a_knob_scrolls_the_panel() {
    use egui::TouchPhase::{End, Move, Start};
    let mut gui = collages([390.0, 660.0]);
    gui.state_mut().views.collages.choose_design(Kind::Star);
    settle(&mut gui);
    click(&mut gui, "Adjust");
    settle(&mut gui);
    let knob = |gui: &Gui| {
        let knobs = gui.get_all_by_role(egui::Role::Slider);
        knobs.map(|knob| knob.rect()).next().expect("it has knobs")
    };
    let (first, label) = (knob(&gui), all(&gui));
    // Up, and back again.
    for by in [-80.0, 80.0] {
        let from = knob(&gui).center();
        let at = |share: f32| (from + egui::vec2(0.2, 1.0) * by * share).into();
        touch(&mut gui, Start, at(0.0));
        for k in 1..=8 {
            touch(&mut gui, Move, at(k as f32 / 8.0));
        }
        touch(&mut gui, End, at(1.0));
        settle(&mut gui);
        let moved = knob(&gui).top() - first.top();
        let most = if by < 0.0 { -20.0 } else { 0.5 };
        assert!(
            moved < most && (by < 0.0 || moved > -0.5),
            "{moved} after {by}"
        );
    }
    assert_eq!(all(&gui), label);
}

/// A flower of the examples, with the knobs and the photo.
fn flower(size: [f32; 2]) -> Gui<'static> {
    let mut gui = collages(size);
    gui.state_mut().views.collages.choose_design(Kind::Flower);
    settle(&mut gui);
    if size[0] < 760.0 {
        click(&mut gui, "Adjust");
        settle(&mut gui);
    }
    gui
}

/// The picture as a file.
fn picture(gui: &mut Gui) -> Vec<u8> {
    click(gui, "Save");
    let bytes = file(gui).file.expect("it is finished");
    press(gui, Key::Escape);
    settle(gui);
    bytes.to_vec()
}

#[test]
fn a_piece_of_the_photo_is_dragged() {
    for size in [PHONE, [1440.0, 900.0]] {
        let mut gui = flower(size);
        let piece = |gui: &Gui| {
            gui.state()
                .views
                .collages
                .piece()
                .expect("there is a piece")
        };
        let (first, before) = (piece(&gui), picture(&mut gui));
        let photo = gui.get_by_label("The piece of the photo that is repeated");
        let photo = photo.rect();
        let at = |x: f32| [photo.center().x + x, photo.center().y];
        touch(&mut gui, egui::TouchPhase::Start, at(0.0));
        for x in [-10.0, -20.0, -30.0] {
            touch(&mut gui, egui::TouchPhase::Move, at(x));
        }
        // It moves with the finger, whatever it was before.
        let on_the_way = piece(&gui);
        let moved = on_the_way.at - first.at;
        assert!(moved.x < -0.01 && moved.y.abs() < 1e-4, "{moved:?}");
        assert_eq!(
            (on_the_way.side, on_the_way.angle),
            (first.side, first.angle)
        );
        touch(&mut gui, egui::TouchPhase::End, at(-30.0));
        settle(&mut gui);
        assert_eq!(piece(&gui), on_the_way);
        assert!(picture(&mut gui) != before);
        // One drag is one step.
        click(&mut gui, "Undo");
        settle(&mut gui);
        assert_eq!(piece(&gui), first);
        assert!(picture(&mut gui) == before);
    }
}

#[test]
fn a_touch_brings_the_piece_and_knobs_shape_it() {
    let mut gui = flower([1440.0, 900.0]);
    let piece = |gui: &Gui| {
        gui.state()
            .views
            .collages
            .piece()
            .expect("there is a piece")
    };
    let first = piece(&gui);
    let photo = gui.get_by_label("The piece of the photo that is repeated");
    photo.click();
    settle(&mut gui);
    let there = piece(&gui);
    assert!(there != first);
    let turn = |gui: &mut Gui, name: &str, key: Key| {
        let knob = gui.get_by(|node| node.label().is_some_and(|label| label.starts_with(name)));
        knob.focus();
        step(gui);
        press(gui, key);
        settle(gui);
    };
    turn(&mut gui, "Piece: ", Key::ArrowUp);
    let larger = piece(&gui);
    assert!(larger.side > there.side && larger.angle == there.angle);
    assert!((larger.middle() - there.middle()).length() < 1e-4);
    turn(&mut gui, "Turn: ", Key::ArrowUp);
    let turned = piece(&gui);
    assert!((turned.angle - larger.angle - 5.0).abs() < 0.01);
    assert!((turned.middle() - there.middle()).length() < 1e-4);
    // The piece is the same on a color, and another flower begins with another piece.
    gui.get_by_label("Black").click_accesskit();
    settle(&mut gui);
    assert_eq!(piece(&gui), turned);
    click(&mut gui, "Shuffle");
    settle(&mut gui);
    let another = piece(&gui);
    assert!(another != turned && another != first);
    gui.get_by_label("Suits the birds").click_accesskit();
    settle(&mut gui);
    assert_eq!(piece(&gui), another);
}

#[test]
fn a_flower_of_another_bird_begins_with_its_own_piece() {
    let mut gui = flower([1440.0, 900.0]);
    let photo = "The piece of the photo that is repeated";
    let mut pieces = Vec::new();
    for bird in ["Killdeer", "Red Kite", "Killdeer"] {
        // The same birds are also below, under Adjust.
        let first = gui.get_all_by_label(bird).next().unwrap();
        first.click_accesskit();
        step(&mut gui);
        click(&mut gui, "Use it");
        settle(&mut gui);
        pieces.push(gui.state().views.collages.piece());
        gui.get_by_label(photo).click();
        settle(&mut gui);
        assert!(gui.state().views.collages.piece() != *pieces.last().unwrap());
    }
    assert!(pieces[0].is_some() && pieces[0] != pieces[1]);
    assert_eq!(pieces[0], pieces[2]);
}

#[test]
fn the_command_of_a_flower_has_its_piece_and_its_photo() {
    let mut gui = flower([1440.0, 900.0]);
    click(&mut gui, "Save");
    let command = file(&mut gui).command;
    assert_eq!(command.matches(".webp").count(), 1, "{command}");
    assert!(command.contains("--layout flower") && command.contains("--piece "));
}

#[test]
fn a_flower_is_cut_from_the_photo_or_from_the_bird_on_a_color() {
    for size in [PHONE, [1440.0, 900.0]] {
        let mut gui = flower(size);
        let go = |gui: &mut Gui, tab: &str| {
            if size[0] < 760.0 {
                click(gui, tab);
                settle(gui);
            }
        };
        let touch = |gui: &mut Gui, label: &str| {
            // On a laptop, the colors are below the picker.
            gui.get_by_label(label).click_accesskit();
            settle(gui);
        };
        let chosen = |gui: &Gui| {
            let is_on = |label: &&str| {
                let node = gui.get_by_label(label);
                let toggled = node.accesskit_node().toggled();
                toggled == Some(egui::accesskit::Toggled::True)
            };
            let papers = ["Its photo", "Suits the birds", "Black"].into_iter();
            Vec::from_iter(papers.filter(is_on))
        };
        // The picture, and the color in the command
        let saved = |gui: &mut Gui| {
            let bytes = picture(gui);
            let command = file(gui).command;
            let color = command.split(" --background ").nth(1);
            let color = color.and_then(|color| color.split(' ').next());
            (bytes, color.map(str::to_string))
        };
        go(&mut gui, "Paper");
        let photo = saved(&mut gui);
        assert_eq!((chosen(&gui), &photo.1), (vec!["Its photo"], &None));
        assert_sees(&gui, &["Photo: the bird"]);
        touch(&mut gui, "Suits the birds");
        let suiting = saved(&mut gui);
        assert_eq!(chosen(&gui), ["Suits the birds"]);
        assert_sees(&gui, &["Cutout: only the bird"]);
        touch(&mut gui, "Black");
        let black = saved(&mut gui);
        assert_eq!(chosen(&gui), ["Black"]);
        assert!(suiting.1.is_some() && black.1.is_some() && suiting.1 != black.1);
        assert!(suiting.0 != photo.0 && suiting.0 != black.0);
        touch(&mut gui, "Its photo");
        assert_eq!(chosen(&gui), ["Its photo"]);
        assert!(saved(&mut gui) == photo);
        for before in ["Black", "Suits the birds", "Its photo"] {
            touch(&mut gui, "Undo");
            assert_eq!(chosen(&gui), [before]);
        }
    }
}

#[test]
fn every_view_fits_every_size() {
    for size in [
        [360.0, 640.0],
        [390.0, 844.0],
        [844.0, 390.0],
        [820.0, 1180.0],
        [1280.0, 800.0],
        [1512.0, 945.0],
        [2560.0, 1440.0],
    ] {
        let mut gui = opened(size);
        let answers = answers().into_iter().enumerate();
        let news = answers.map(|(photo, answer)| News::Analyzed(photo, answer));
        send(&mut gui, news.chain([News::Ended(Ok(()))]));
        let ctx = gui.ctx.clone();
        let is_phone = size[0] < 760.0 || size[1] < 480.0;
        let photo = Item {
            photo: 2,
            bird: Some(0),
        };
        let sheets = [
            Over::Menu,
            Over::Models,
            Over::Work,
            Over::Find,
            Over::View,
            Over::Rules,
            Over::Save,
            Over::Collage,
            Over::Animation,
            Over::Credits,
            Over::Settings,
            Over::How,
            Over::Licenses,
        ];
        let mut steps = vec![
            Vec::new(),
            vec![Action::Selecting(true), Action::Select(vec![photo])],
            vec![Action::Selecting(false), Action::Enter(Step::OfKind(photo))],
            vec![Action::Enter(Step::Photo(photo))],
            vec![Action::Go(Place::Photos)],
            vec![Action::Show(Over::Name)],
            vec![Action::Close, Action::Go(Place::Series)],
            vec![Action::Enter(Step::Series(0, 1))],
            vec![Action::Selecting(true)],
            vec![Action::Done(0, Step::End)],
            vec![Action::Go(Place::Collages)],
            vec![Action::Enter(Step::Birds)],
            vec![Action::Go(Place::Animation)],
            vec![Action::Go(Place::Photos), Action::Show(Over::Filter)],
        ];
        steps.extend(sheets.map(|sheet| vec![Action::Show(sheet)]));
        // The tabs of the filters and of a photo have their own content.
        for (k, actions) in steps.into_iter().enumerate() {
            for action in actions {
                gui.state_mut().apply(action, &ctx);
            }
            gui.run_steps(6);
            check_buttons(&gui, size, is_phone, k);
            for tab in 0..6 {
                gui.state_mut().open = Open {
                    filters: Some(tab),
                    view: Some(tab),
                    collage: Some(tab),
                    animation: Some(tab),
                    bird: Some(tab),
                };
                step(&mut gui);
                check_buttons(&gui, size, is_phone, 100 * k + tab);
            }
            gui.state_mut().open = Open::default();
        }
    }
}

/// No button is outside of the screen, without a name, or on a phone too small for a finger.
fn check_buttons(gui: &Gui, size: [f32; 2], is_phone: bool, k: usize) {
    for node in gui.root().children_recursive() {
        let node = node.accesskit_node();
        let is_button = matches!(node.role(), egui::Role::Button | egui::Role::Tab);
        if !is_button || node.is_hidden() {
            continue;
        }
        let name = node.label().unwrap_or_default();
        assert!(!name.is_empty(), "a button without a name in step {k}");
        let rect = node.bounding_box().unwrap();
        // The shots of a series, the tabs of a drawer and the years can be pushed to the side, and so can everything about
        // a collage.
        if name.contains(".jpg") || name.contains(": ") {
            continue;
        }
        let is_inside = rect.x0 >= -1.0 && rect.x1 <= f64::from(size[0]) + 1.0;
        let is_inside = is_inside || gui.state().is_collage();
        assert!(is_inside, "{name:?} in step {k} is outside {size:?}");
        let is_small = rect.width() < 38.0 || rect.height() < 37.0;
        assert!(
            !(is_phone && is_small),
            "{name:?} in step {k} is only {rect:?} on {size:?}"
        );
    }
}

#[test]
fn a_finger_selects_by_holding_and_sliding() {
    use egui::TouchPhase::{End, Move, Start};
    let mut gui = opened([390.0, 844.0]);
    let answers = answers().into_iter().enumerate();
    let news = answers.map(|(photo, answer)| News::Analyzed(photo, answer));
    send(&mut gui, news.chain([News::Ended(Ok(()))]));
    let ctx = gui.ctx.clone();
    gui.state_mut().apply(Action::Go(Place::Photos), &ctx);
    step(&mut gui);
    let places = gui.get_all_by_label_contains(".jpg");
    let places = places.map(|node| node.rect().center());
    let places = Vec::from_iter(places.map(|center| [center.x, center.y]));
    // A short touch opens the photo.
    touch(&mut gui, Start, places[0]);
    touch(&mut gui, End, places[0]);
    step(&mut gui);
    assert!(gui.state().nav.photo().is_some());
    press(&mut gui, Key::Escape);
    // A long one selects it, and does not open it.
    touch(&mut gui, Start, places[0]);
    gui.run_steps(4);
    touch(&mut gui, End, places[0]);
    step(&mut gui);
    assert!(gui.state().nav.photo().is_none());
    assert_sees(&gui, &["1 ×"]);
    // From then on, sliding over others selects them, too.
    touch(&mut gui, Start, places[1]);
    touch(&mut gui, Move, [places[1][0] + 20.0, places[1][1]]);
    touch(&mut gui, Move, places[2]);
    touch(&mut gui, End, places[2]);
    step(&mut gui);
    assert_eq!(gui.state().collection.selected_photos(), 3);
    click(&mut gui, "Keep");
    assert_sees(&gui, &["3 photos kept", "Undo"]);
    assert!(!gui.state().is_selecting);
    click(&mut gui, "Undo");
    assert!(gui.state().collection.own().stars.is_empty());
}

#[test]
fn a_sheet_goes_away_and_leads_back() {
    let mut gui = analyzed();
    click_first(&mut gui, "Great Egret");
    click(&mut gui, "Settings");
    assert_eq!(gui.state().nav.address(), "#species/s-2.0!settings");
    click(&mut gui, "Done");
    assert_eq!(gui.state().nav.address(), "#species/s-2.0");
    click(&mut gui, "Settings");
    press(&mut gui, Key::Escape);
    assert_eq!(gui.state().nav.address(), "#species/s-2.0");
}

#[test]
fn a_name_that_changes_moves_the_bird() {
    let mut gui = analyzed();
    let item = Item {
        photo: 0,
        bird: Some(0),
    };
    let heron = crate::collection::tests::name(HERON, 1.0);
    let edit = Edit {
        names: vec![(item, Some(heron))],
        ..Edit::default()
    };
    assert!(gui.state_mut().collection.edit(edit));
    step(&mut gui);
    assert_sees(&gui, &["3 species in 7 photos", "Gray Heron"]);
    command(&mut gui, Key::Z);
    assert_sees(&gui, &["2 species in 7 photos"]);
}

/// The JPEG with an EXIF block that says at which minute it was taken.
fn with_minute(jpeg: &[u8], minute: u8) -> Vec<u8> {
    let mut exif = b"Exif\0\0II*\0\x08\0\0\0".to_vec();
    // One entry that leads to the EXIF directory, and one there: DateTimeOriginal, 20 letters.
    exif.extend([1, 0, 0x69, 0x87, 4, 0, 1, 0, 0, 0, 26, 0, 0, 0, 0, 0, 0, 0]);
    exif.extend([1, 0, 0x03, 0x90, 2, 0, 20, 0, 0, 0, 44, 0, 0, 0, 0, 0, 0, 0]);
    exif.extend(format!("2026:05:01 06:{minute:02}:00\0").as_bytes());
    let length = (exif.len() as u16 + 2).to_be_bytes();
    [&jpeg[..2], b"\xff\xe1", &length, &exif, &jpeg[2..]].concat()
}

#[test]
#[ignore = "needs the model that finds birds"]
fn the_gui_saves_what_cull_does() {
    use clap::Parser;
    let folder = tempfile::tempdir().unwrap();
    let at = |name: &str| folder.path().join(name);
    let bird = image::open("../example-2-birds.jpg").unwrap();
    for (i, (blur, minute)) in [(4.0, 0), (0.0, 0), (2.0, 0), (1.0, 9)].iter().enumerate() {
        let mut jpeg = std::io::Cursor::new(Vec::new());
        let shot = if *blur > 0.0 {
            bird.blur(*blur)
        } else {
            bird.clone()
        };
        shot.write_to(&mut jpeg, image::ImageFormat::Jpeg).unwrap();
        for day in ["cull", "gui"] {
            fs::create_dir_all(at(day)).unwrap();
            let photo = with_minute(jpeg.get_ref(), *minute);
            fs::write(at(day).join(format!("{i}.jpg")), photo).unwrap();
        }
    }
    let best = at("best of cull");
    let day = at("cull");
    let [best, day] = [&best, &day].map(|path| path.to_str().unwrap());
    let arguments = ["beaker", "cull", "--xmp", "-o", best, day];
    let cull = beaker_cli::cli::Cli::parse_from(arguments);
    let _ = beaker_cli::commands::run(&cull).unwrap();

    let options = work::Options {
        names: false,
        ..work::Options::default()
    };
    let mut gui = gui([1280.0, 800.0], Vec::new(), Folders::default());
    gui.state_mut().settings.options = options;
    gui.state_mut().open(vec![at("gui")]);
    wait_for_end(&mut gui);
    for (what, part, folder) in [
        (What::Ratings, save::Part::All, None),
        (What::Photos, save::Part::Best, Some("best of gui")),
    ] {
        let plan = Plan {
            what,
            part,
            ..Plan::default()
        };
        let items = (0..4).flat_map(|photo| gui.state().collection.items(photo));
        gui.state_mut().wanted = Some((plan, items.collect()));
        gui.state_mut().save(folder.map(at));
        wait_for_end(&mut gui);
    }
    let files = |folder: &str| {
        let files = fs::read_dir(at(folder)).unwrap().flatten();
        let files = files.map(|file| (file.file_name(), fs::read(file.path()).unwrap()));
        BTreeMap::from_iter(files)
    };
    assert_eq!(files("gui").len(), 8);
    // The last shot is blurred, but the only one of its series.
    assert_eq!(files("best of gui").len(), 2);
    assert!(files("gui") == files("cull"));
    assert!(files("best of gui") == files("best of cull"));
}

#[test]
#[ignore = "needs the model that finds birds"]
fn photos_that_were_analyzed_are_not_read_again() {
    let folder = tempfile::tempdir().unwrap();
    let day = folder.path().join("day");
    fs::create_dir(&day).unwrap();
    let photo = day.join("a.jpg");
    fs::copy("../example-2-birds.jpg", &photo).unwrap();
    let open = || {
        let mut gui = gui([1280.0, 800.0], Vec::new(), folders(folder.path()));
        gui.state_mut().settings.options.names = false;
        gui.state_mut().open(vec![day.clone()]);
        wait_for_end(&mut gui);
        let photo = &gui.state().collection.photos[0];
        assert_eq!(photo.problem, None);
        photo.birds().len()
    };
    assert_eq!(open(), 2);
    // A file of the same size and date that beaker cannot read any more.
    let info = fs::metadata(&photo).unwrap();
    fs::write(&photo, vec![0; info.len() as usize]).unwrap();
    let file = fs::File::options().write(true).open(&photo).unwrap();
    file.set_modified(info.modified().unwrap()).unwrap();
    assert_eq!(open(), 2);
}

/// Prints how long beaker needs for a frame while thousands of photos are scrolled, without the graphics card.
#[test]
fn thousands_of_photos_are_scrolled_smoothly() {
    let mut gui = opened([1440.0, 900.0]);
    let app = gui.state_mut();
    app.collection = crate::collection::tests::many(3000);
    app.status.state = State::Idle;
    step(&mut gui);
    for place in [Place::Species, Place::Photos] {
        let ctx = gui.ctx.clone();
        gui.state_mut().apply(Action::Go(place), &ctx);
        step(&mut gui);
        gui.hover_at(egui::pos2(600.0, 500.0));
        let mut frames = Vec::new();
        for _ in 0..60 {
            let start = Instant::now();
            wheel(&mut gui, -120.0);
            frames.push(start.elapsed());
        }
        // Other tests interrupt some of the frames, but work that grows with the number of photos slows all of them down.
        frames.sort();
        let frame = frames[frames.len() / 4];
        println!("{}: {frame:?} per frame", place.title());
        // Tests are not optimized
        assert!(frame < Duration::from_millis(60), "{frame:?}");
    }
}

/// Going from photo to photo must not take longer the more photos of a species there are.
#[test]
fn a_species_with_thousands_of_photos_is_as_quick_as_others() {
    let mut gui = opened([1440.0, 900.0]);
    let egret = crate::collection::tests::name(EGRET, 1.0);
    let app = gui.state_mut();
    app.collection = crate::collection::tests::many(3000);
    app.status.state = State::Idle;
    let names = (0..3000).map(|photo| (Item::bird(photo, 0), Some(egret.clone())));
    app.collection.edit(Edit {
        names: names.collect(),
        ..Edit::default()
    });
    step(&mut gui);
    click_first(&mut gui, "Great Egret");
    // The list stays the same one, and only what is in sight has a widget.
    let list = |gui: &Gui| gui.state().shown.photos.as_ptr();
    let before = list(&gui);
    let mut frames = Vec::new();
    for _ in 0..20 {
        gui.key_press(Key::ArrowLeft);
        let start = Instant::now();
        gui.step();
        gui.step();
        frames.push(start.elapsed() / 2);
        assert_eq!(list(&gui), before);
        let widgets = |view: &egui::ViewportState| {
            let layers = view.prev_pass.widgets.layers();
            layers.map(|(_, widgets)| widgets.len()).sum::<usize>()
        };
        assert!(gui.ctx.viewport(widgets) < 300);
    }
    frames.sort();
    println!("{:?} per frame", frames[frames.len() / 2]);
    gui.run_steps(20);
    assert_sees(&gui, &["Photo 2980 of 3000"]);
}

/// Nobody sees an empty page until the next touch.
#[test]
fn a_list_that_gets_shorter_shows_its_end_at_once() {
    let mut gui = opened(PHONE);
    let app = gui.state_mut();
    app.collection = crate::collection::tests::many(300);
    app.status.state = State::Idle;
    let ctx = gui.ctx.clone();
    // While the wheel turns, and a while later.
    for (place, frames) in [(Place::Photos, 0), (Place::Photos, 3), (Place::Species, 3)] {
        gui.state_mut().apply(Action::Go(place), &ctx);
        step(&mut gui);
        gui.hover_at(egui::pos2(200.0, 400.0));
        (0..60).for_each(|_| wheel(&mut gui, -400.0));
        gui.run_steps(frames);
        let far = gui.state().scrolled;
        gui.state_mut().filter.text = "Ardea no0".into();
        gui.step();
        let tiles = gui.get_all_by_role(egui::Role::ListBoxOption).count();
        assert!(tiles > 0 && gui.state().scrolled < far, "{}", place.title());
        gui.state_mut().filter = Filter::default();
    }
}

#[test]
fn the_tiles_are_where_the_finger_is_in_every_frame() {
    use egui::TouchPhase::{End, Move, Start};
    let mut gui = opened([390.0, 844.0]);
    let app = gui.state_mut();
    app.collection = crate::collection::tests::many(300);
    app.status.state = State::Idle;
    let ctx = gui.ctx.clone();
    gui.state_mut().apply(Action::Go(Place::Photos), &ctx);
    step(&mut gui);
    let mut y = 700.0;
    touch(&mut gui, Start, [200.0, y]);
    for (k, by) in [30.0, 12.0, 41.0, 0.0, 5.0, -8.0, 60.0]
        .into_iter()
        .enumerate()
    {
        let before = gui.state().scrolled;
        y -= by;
        touch(&mut gui, Move, [200.0, y]);
        let moved = gui.state().scrolled - before;
        // The first movement only says that this is not a click.
        assert!(
            k == 0 || (moved - by).abs() < 0.01,
            "{moved} instead of {by}"
        );
    }
    let left = gui.state().scrolled;
    touch(&mut gui, End, [200.0, y]);
    gui.run_steps(2);
    // The frames of a test are too far apart for momentum, but it must not jump back.
    assert!((gui.state().scrolled - left).abs() < 0.01);
}

#[test]
fn the_buttons_are_there_for_whoever_comes_back_to_a_list() {
    let mut gui = opened(PHONE);
    let app = gui.state_mut();
    app.collection = crate::collection::tests::many(300);
    app.status.state = State::Idle;
    let ctx = gui.ctx.clone();
    gui.state_mut().apply(Action::Go(Place::Photos), &ctx);
    step(&mut gui);
    gui.hover_at(egui::pos2(200.0, 400.0));
    gui.event(Event::MouseWheel {
        unit: egui::MouseWheelUnit::Point,
        source: egui::MouseWheelSource::Wheel,
        delta: egui::vec2(0.0, -900.0),
        phase: egui::TouchPhase::Move,
        modifiers: Modifiers::NONE,
    });
    gui.run_steps(20);
    let scrolled = gui.state().scrolled;
    assert!(scrolled > 400.0, "{scrolled}");
    assert_eq!(gui.state().away.share, 1.0);
    let photo = Action::Enter(Step::Photo(Item::bird(20, 0)));
    gui.state_mut().apply(photo, &ctx);
    gui.run_steps(4);
    press(&mut gui, Key::Escape);
    gui.run_steps(4);
    assert_eq!(gui.state().scrolled, scrolled);
    assert_eq!(gui.state().away.share, 0.0);
}

#[test]
fn a_series_is_decided_in_three_touches() {
    let mut gui = analyzed();
    command(&mut gui, Key::Num3);
    // Four photos are alone.
    assert_sees(&gui, &["1 series", "Great Egret", "4 other photos"]);
    click(&mut gui, "Go through them");
    // The shot that beaker would keep is at the left, and the second best one beside it.
    assert_sees(&gui, &["Shot 3, best, sharp, beaker keeps it"]);
    let last = gui.state().nav.steps().last().cloned();
    assert_eq!(last, Some(Step::Series(0, 0)));
    press(&mut gui, Key::ArrowRight);
    press(&mut gui, Key::K);
    assert_eq!(gui.state().collection.decision(1), Some(true));
    click(&mut gui, "Save the best");
    assert_sees(&gui, &["Save 4 photos"]);
    press(&mut gui, Key::Escape);
    assert_sees(&gui, &["All series are done", "of 3 shots"]);
    // Taking back a decision leads to where it was made.
    command(&mut gui, Key::Z);
    assert_eq!(gui.state().collection.decision(1), None);
    let last = gui.state().nav.steps().last().cloned();
    assert_eq!(last, Some(Step::Series(0, 1)));
    // Only one of them.
    press(&mut gui, Key::O);
    let decisions = [0, 1, 2].map(|photo| gui.state().collection.decision(photo));
    assert_eq!(decisions, [Some(false), Some(true), Some(false)]);
    command(&mut gui, Key::Z);
    let decisions = [0, 1, 2].map(|photo| gui.state().collection.decision(photo));
    assert_eq!(decisions, [None; 3]);
}

#[test]
fn the_rest_of_the_series_can_be_left_to_beaker() {
    let mut gui = analyzed();
    let ctx = gui.ctx.clone();
    let mut settings = gui.state().settings.clone();
    settings.rules.gap = 100.0;
    gui.state_mut().apply(Action::Set(Box::new(settings)), &ctx);
    command(&mut gui, Key::Num3);
    assert_sees(&gui, &["2 series"]);
    assert!(!sees(&gui, "Accept the rest"));
    press(&mut gui, Key::Enter);
    press(&mut gui, Key::X);
    press(&mut gui, Key::Enter);
    // The last one: there is no rest.
    assert_sees(&gui, &["Save the best"]);
    assert!(!sees(&gui, "Accept the rest"));
    press(&mut gui, Key::Escape);
    assert_sees(&gui, &["1 to go"]);
    click(&mut gui, "Accept the rest");
    assert_sees(&gui, &["All series are done"]);
    let decided = (0..7).filter(|photo| gui.state().collection.decision(*photo).is_some());
    assert_eq!(decided.count(), 1);
}

#[test]
fn a_limit_for_the_detail_leaves_out_a_series() {
    let mut gui = analyzed();
    let kept = |gui: &Gui| gui.state().collection.keeps(2);
    assert!(kept(&gui));
    let ctx = gui.ctx.clone();
    let mut settings = gui.state().settings.clone();
    settings.rules.detail = Some(24.0);
    gui.state_mut().apply(Action::Set(Box::new(settings)), &ctx);
    step(&mut gui);
    assert!(!kept(&gui));
}

#[test]
fn beaker_keeps_the_best_shot_or_all_that_are_sharp_enough() {
    let mut gui = analyzed();
    let ctx = gui.ctx.clone();
    let kept = |gui: &Gui| [0, 1, 2].map(|photo| gui.state().collection.keeps(photo));
    assert_eq!(kept(&gui), [false, false, true]);
    gui.state_mut().apply(Action::Show(Over::Rules), &ctx);
    step(&mut gui);
    assert!(!sees(&gui, "Least sharpness"));
    click(&mut gui, "All sharp enough");
    assert_eq!(gui.state().settings.rules.detail, Some(11.5));
    assert_sees(&gui, &["Least sharpness"]);
    assert_eq!(kept(&gui), [true, false, true]);
    click(&mut gui, "The best shot");
    assert_eq!(gui.state().settings.rules, Default::default());
    assert_eq!(kept(&gui), [false, false, true]);
}

#[test]
fn a_series_is_split_by_pose() {
    let mut gui = analyzed();
    let ctx = gui.ctx.clone();
    command(&mut gui, Key::Num3);
    assert_sees(&gui, &["1 series", "3 shots", "4 other photos"]);
    gui.state_mut().apply(Action::Show(Over::Rules), &ctx);
    step(&mut gui);
    click(&mut gui, "Split series by pose");
    assert!(gui.state().settings.rules.by_pose);
    press(&mut gui, Key::Escape);
    // In the first shot, the egret looks the other way.
    assert_sees(&gui, &["1 series", "2 shots", "5 other photos"]);
    let collection = &gui.state().collection;
    assert_eq!(collection.series()[..2], [vec![0], vec![2, 1]]);
    assert!([0, 2].iter().all(|&photo| collection.keeps(photo)));
    let go = Action::Visit(Place::Series, Step::Series(0, 0));
    gui.state_mut().apply(go, &ctx);
    step(&mut gui);
    assert_sees(&gui, &["This photo is in no series", "show another pose"]);
}

#[test]
fn a_name_is_corrected_with_any_species() {
    let mut gui = analyzed();
    let ctx = gui.ctx.clone();
    let item = Item::bird(0, 0);
    let go = Action::Visit(Place::Photos, Step::Photo(item));
    gui.state_mut().apply(go, &ctx);
    step(&mut gui);
    click(&mut gui, "Another name…");
    gui.run_steps(4);
    type_text(&mut gui, "afr oyst");
    assert_sees(&gui, &["African Oystercatcher"]);
    press(&mut gui, Key::Enter);
    let name = gui.state().collection.name(item).1.unwrap().clone();
    assert_eq!(name.scientific, "Haematopus moquini");
    assert_sees(&gui, &["Named African Oystercatcher"]);
    click(&mut gui, "Leave it to beaker");
    let name = gui.state().collection.name(item).1.unwrap();
    assert_eq!(name.scientific, EGRET.0);
}

#[test]
fn a_long_name_uses_the_line_and_leaves_the_buttons_free() {
    let mut gui = analyzed_at(PHONE);
    let ctx = gui.ctx.clone();
    let go = Action::Visit(Place::Photos, Step::Photo(Item::bird(0, 0)));
    gui.state_mut().apply(go, &ctx);
    step(&mut gui);
    let name = "Middendorff's Grasshopper Warbler";
    let own = crate::collection::tests::name(("Helopsaltes ochotensis", name), 1.0);
    let act = Action::Name(vec![(Item::bird(0, 0), Some(own))]);
    gui.state_mut().apply(act, &ctx);
    step(&mut gui);
    for width in [150.0, 200.0, 250.0, 300.0] {
        let font = crate::style::serif(crate::style::TITLE);
        let color = egui::Color32::BLACK;
        let line = crate::widgets::elided(&ctx.debug_painter(), name, font, color, width);
        let used = line.size().x;
        assert!((width - 30.0..=width).contains(&used), "{used} of {width}");
    }
    let message = gui.get_by_label("Undo").rect();
    for below in ["Bird", "Next photo"] {
        let top = gui.get_by_label(below).rect().top();
        assert!(message.bottom() < top, "{below} is covered");
    }
}

#[test]
fn photos_are_shown_until_the_first_bird_has_a_name() {
    let mut gui = opened([390.0, 844.0]);
    assert_sees(&gui, &["7 photos"]);
    let answers = answers().into_iter().enumerate();
    let news = answers.map(|(photo, answer)| News::Analyzed(photo, answer));
    send(&mut gui, news.chain([News::Ended(Ok(()))]));
    assert_sees(&gui, &["2 species"]);
}

#[test]
fn the_opening_is_gone_while_filtering_and_with_own_photos() {
    let folder = tempfile::tempdir().unwrap();
    let mut gui = gui([390.0, 844.0], Vec::new(), folders(folder.path()));
    gui.state_mut().show_examples();
    let headline = "Have fun with your bird photos";
    wait_until(&mut gui, |gui| sees(gui, "16 species"));
    assert_sees(&gui, &[headline, "in 25 example photos"]);
    click(&mut gui, "Find");
    assert!(!sees(&gui, headline));
    click(&mut gui, "Done");
    assert_sees(&gui, &[headline]);
    let gui = analyzed();
    assert_sees(&gui, &["2 species in 7 photos"]);
    assert!(!sees(&gui, headline));
}

#[test]
fn the_opening_fits_above_the_list() {
    let folder = tempfile::tempdir().unwrap();
    let sizes = [
        [320.0, 568.0],
        [390.0, 844.0],
        [430.0, 932.0],
        [568.0, 320.0],
        [844.0, 390.0],
        [760.0, 600.0],
        [900.0, 700.0],
        [1024.0, 768.0],
        [1280.0, 640.0],
        [1280.0, 800.0],
        [1440.0, 900.0],
        [1920.0, 1080.0],
    ];
    for size in sizes {
        let mut gui = gui(size, Vec::new(), folders(folder.path()));
        gui.state_mut().show_examples();
        wait_until(&mut gui, |gui| sees(gui, "16 species"));
        let bottom = gui.get_by_label("Cut out birds").rect().bottom();
        let titles = gui.query_all_by_label_contains("16 species");
        let title = titles
            .map(|title| title.rect().top())
            .fold(f32::MAX, f32::min);
        // The text of a button is smaller than its area.
        assert!(bottom - 8.0 <= title, "{size:?}: {bottom} is below {title}");
    }
}

#[test]
fn the_list_ends_with_its_last_tile() {
    let folder = tempfile::tempdir().unwrap();
    let mut gui = gui([390.0, 844.0], Vec::new(), folders(folder.path()));
    gui.state_mut().show_examples();
    wait_until(&mut gui, |gui| sees(gui, "16 species"));
    gui.hover_at(egui::pos2(200.0, 400.0));
    for _ in 0..60 {
        gui.event(Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            source: egui::MouseWheelSource::Wheel,
            delta: egui::vec2(0.0, -100.0),
            phase: egui::TouchPhase::Move,
            modifiers: Modifiers::NONE,
        });
        gui.step();
    }
    let tiles = gui.get_all_by_role(egui::Role::ListBoxOption);
    let end = tiles.map(|tile| tile.rect().bottom()).fold(0.0, f32::max);
    assert!(end > 600.0, "nothing is below {end}");
}

/// Opens a photo with a bird.
fn open_a_bird(gui: &mut Gui) {
    let photos = &gui.state().collection.photos;
    let with_bird = photos.iter().find(|photo| !photo.birds().is_empty());
    let name = with_bird.unwrap().file_name();
    click_first(gui, &name);
}

#[test]
fn one_button_shows_and_hides_boxes_and_directions() {
    let mut gui = opened([390.0, 844.0]);
    let answers = answers().into_iter().enumerate();
    let news = answers.map(|(photo, answer)| News::Analyzed(photo, answer));
    send(&mut gui, news.chain([News::Ended(Ok(()))]));
    let ctx = gui.ctx.clone();
    gui.state_mut().apply(Action::Go(Place::Photos), &ctx);
    step(&mut gui);
    open_a_bird(&mut gui);
    let chosen = |gui: &Gui| gui.state().settings.boxes;
    assert_eq!(chosen(&gui), None);
    click(&mut gui, "Show marks");
    assert_eq!(chosen(&gui), Some(true));
    click(&mut gui, "Hide marks");
    assert_eq!(chosen(&gui), Some(false));
    // On a computer, a single photo has them until somebody hides them.
    let mut gui = analyzed();
    let ctx = gui.ctx.clone();
    gui.state_mut().apply(Action::Go(Place::Photos), &ctx);
    step(&mut gui);
    open_a_bird(&mut gui);
    assert_sees(&gui, &["Hide marks"]);
    press(&mut gui, Key::B);
    assert_eq!(chosen(&gui), Some(false));
}

/// Opens a photo with an egret that looks to the left, and with a magpie at its right.
fn with_neighbor(size: [f32; 2]) -> Gui<'static> {
    let mut gui = analyzed_at(size);
    let egret = bird(Some(EGRET), 5.0, 197.0);
    let mut magpie = bird(Some(MAGPIE), 60.0, 0.0);
    let bbox = &mut magpie.body.bbox;
    (bbox.x1, bbox.x2) = (bbox.x1 + 150.0, bbox.x2 + 150.0);
    magpie.head = None;
    magpie.body.angle_degrees = Some(0.0);
    magpie.eyes.clear();
    let birds = vec![egret, magpie];
    let record = record(&sources()[2], (2023, 5, 1), 2, birds);
    send(&mut gui, [News::Analyzed(2, Ok(record))]);
    let ctx = gui.ctx.clone();
    let page = Action::Visit(Place::Photos, Step::Photo(Item::bird(2, 0)));
    gui.state_mut().apply(page, &ctx);
    gui.run_steps(20);
    gui
}

fn asked(gui: &Gui) -> Option<(Item, Part)> {
    gui.state().views.photo.asked()
}

/// How close the open photo is.
fn step_of(gui: &Gui) -> Option<&'static str> {
    let is_chosen = |name: &&str| {
        let choice = gui.get_by_role_and_label(egui::Role::RadioButton, name);
        choice.accesskit_node().toggled() == Some(egui::accesskit::Toggled::True)
    };
    ["Photo", "Bird", "Head", "Eye"].into_iter().find(is_chosen)
}

/// The middle of a mark, which has a label for screen readers.
fn mark(gui: &Gui, label: &str) -> egui::Pos2 {
    let marks = gui.get_all_by_role_and_label(egui::Role::Label, label);
    // The sidebar can have the same words, but it is at the right of the photo or below it.
    let places = marks.map(|mark| mark.rect().center());
    places.min_by(|a, b| a.x.total_cmp(&b.x)).unwrap()
}

#[test]
fn the_pointer_asks_what_a_mark_is() {
    let mut gui = with_neighbor([1280.0, 800.0]);
    let (egret, magpie) = (Item::bird(2, 0), Item::bird(2, 1));
    // For screen readers, all of them have their labels.
    assert_sees(&gui, &["Head", "Eye", "Looks left, 17° up"]);
    let head = mark(&gui, "Head");
    let looks = mark(&gui, "Looks left, 17° up");
    let other = mark(&gui, "Eurasian Magpie");
    let point = |gui: &mut Gui, at: egui::Pos2| {
        gui.hover_at(at);
        step(gui);
    };
    assert_eq!(asked(&gui), None);
    point(&mut gui, head + egui::vec2(0.0, 12.0));
    assert_eq!(asked(&gui), Some((egret, Part::Head)));
    point(&mut gui, looks);
    assert_eq!(asked(&gui), Some((egret, Part::Looks)));
    // Not on the arrow in the middle
    point(&mut gui, other + egui::vec2(0.0, 20.0));
    assert_eq!(asked(&gui), Some((magpie, Part::Bird)));
    // On its way across the photo, the pointer asks nothing.
    gui.hover_at(egui::pos2(20.0, 200.0));
    step(&mut gui);
    assert_eq!(asked(&gui), None);
    // Without boxes there are no labels, for nobody.
    point(&mut gui, head);
    press(&mut gui, Key::B);
    assert_eq!(asked(&gui), None);
    assert!(!sees(&gui, "Looks left, 17° up"));
    press(&mut gui, Key::B);
    // The next photo comes under a pointer that rests.
    point(&mut gui, head);
    assert!(asked(&gui).is_some());
    press(&mut gui, Key::ArrowLeft);
    gui.run_steps(20);
    assert_eq!(gui.state().nav.photo(), Some(Item::bird(3, 0)));
    assert_eq!(asked(&gui), None);
    // A click goes closer, as everywhere on the photo.
    press(&mut gui, Key::ArrowRight);
    gui.run_steps(20);
    point(&mut gui, head);
    assert!(asked(&gui).is_some());
    for is_down in [true, false] {
        gui.event(button(head, is_down));
    }
    gui.run_steps(20);
    assert_eq!((step_of(&gui), asked(&gui)), (Some("Head"), None));
}

#[test]
fn a_finger_asks_what_a_mark_is_and_goes_closer_otherwise() {
    use egui::TouchPhase::{End, Start};
    let tap = |gui: &mut Gui, at: egui::Pos2| {
        touch(gui, Start, at.into());
        touch(gui, End, at.into());
        gui.run_steps(20);
    };
    let egret = Item::bird(2, 0);
    for size in [PHONE, [1280.0, 800.0]] {
        let open = || {
            let mut gui = with_neighbor(size);
            if size == PHONE {
                click(&mut gui, "Show marks");
                gui.run_steps(20);
            }
            gui
        };
        let mut gui = open();
        let head = mark(&gui, "Head");
        let looks = mark(&gui, "Looks left, 17° up");
        tap(&mut gui, looks - egui::vec2(8.0, 0.0));
        assert_eq!(asked(&gui), Some((egret, Part::Looks)));
        assert_eq!(step_of(&gui), Some("Photo"));
        // Another mark has its label instead, and the same one does not ask twice.
        tap(&mut gui, head);
        assert_eq!(asked(&gui), Some((egret, Part::Head)));
        assert_eq!(step_of(&gui), Some("Photo"));
        tap(&mut gui, head);
        assert_eq!((step_of(&gui), asked(&gui)), (Some("Head"), None));
        // Beside the marks, a touch goes closer at once, whether there is a label or not.
        for has_label in [false, true] {
            let mut gui = open();
            if has_label {
                tap(&mut gui, head);
                assert!(asked(&gui).is_some());
            }
            tap(&mut gui, head - egui::vec2(0.0, 90.0));
            assert_eq!((step_of(&gui), asked(&gui)), (Some("Head"), None));
        }
        // Another bird is chosen at once, and is in the title then.
        let mut gui = open();
        let other = mark(&gui, "Eurasian Magpie");
        tap(&mut gui, other);
        assert_eq!(gui.state().nav.photo(), Some(Item::bird(2, 1)));
        assert_eq!(asked(&gui), None);
        // The label of a bird goes away when another one is chosen below the photo.
        let mut gui = open();
        tap(&mut gui, looks);
        assert!(asked(&gui).is_some());
        click(&mut gui, "Bird 2: Eurasian Magpie");
        assert_eq!(gui.state().nav.photo(), Some(Item::bird(2, 1)));
        assert_eq!((step_of(&gui), asked(&gui)), (Some("Photo"), None));
        // Without boxes, there is nothing to ask about.
        let mut gui = open();
        click(&mut gui, "Hide marks");
        tap(&mut gui, head);
        assert_eq!((step_of(&gui), asked(&gui)), (Some("Head"), None));
    }
}

#[test]
fn switches_choose_what_is_drawn_on_a_photo() {
    for size in [PHONE, [1280.0, 800.0]] {
        let mut gui = with_neighbor(size);
        if size == PHONE {
            click(&mut gui, "Show marks");
        }
        let looks = "Looks left, 17° up";
        let has = |gui: &Gui, label: &str| {
            let marks = gui.query_all_by_role_and_label(egui::Role::Label, label);
            marks.count() > 0
        };
        assert!(has(&gui, "Eye") && has(&gui, looks));
        let switch = |gui: &mut Gui, label: &str| {
            let button = gui.get_by_role_and_label(egui::Role::Button, label);
            button.click();
            gui.run_steps(5);
        };
        // The small neighbor has no room for a box and an arrow on a phone.
        let neighbor = "Body points right";
        assert_eq!(has(&gui, neighbor), size != PHONE);
        switch(&mut gui, "Boxes");
        assert!(!has(&gui, "Eye") && has(&gui, looks) && has(&gui, neighbor));
        // After the last one, the photo is as it was taken, and all comes back with the next touch.
        switch(&mut gui, "Facing");
        assert_sees(&gui, &["Show marks"]);
        assert!(!has(&gui, looks) && !sees(&gui, "Outline"));
        click(&mut gui, "Show marks");
        assert!(!has(&gui, "Eye") && has(&gui, looks));
    }
}

#[test]
fn a_photo_shows_the_outline_of_its_birds() {
    let mut gui = with_neighbor([1280.0, 800.0]);
    let (file, part, example) = examples::birds().remove(0);
    let joints = examples::joints(file.as_ref(), 0);
    let file = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("examples/cutouts")
        .join(file);
    let file = std::fs::read(file).unwrap();
    click(&mut gui, "Outline");
    let cutout = Cutout::stored(&file, part, 1400, &example).unwrap();
    let traced = Traced::of(&cutout, None, 1400);
    // No bird gets an outline, because the photo is not there. The egret was asked for first, so its answer is there, too,
    // and does not replace the next one.
    let wait_for = |gui: &mut Gui, is_there: fn(&Result<Traced, String>) -> bool, bird| {
        let start = std::time::Instant::now();
        loop {
            let app = gui.state();
            let outlines = &app.views.photo.outlines;
            if (outlines.get(&app.collection, Item::bird(2, bird))).is_some_and(is_there) {
                return;
            }
            assert!(start.elapsed().as_secs() < 20, "nobody answers");
            std::thread::sleep(std::time::Duration::from_millis(10));
            gui.step();
        }
    };
    wait_for(&mut gui, Result::is_err, 1);
    let number = 1 << 31;
    assert!(Outlines::is_own(number) && !Outlines::is_own(number - 1));
    send(&mut gui, [News::Traced(number, Ok(traced))]);
    let app = gui.state();
    let outline = |bird| {
        app.views
            .photo
            .outlines
            .get(&app.collection, Item::bird(2, bird))
    };
    assert!(matches!(outline(0), Some(Ok(traced)) if !traced.lines.is_empty()));
    assert!(!sees(&gui, "Looking for the outline…"));
    // Nobody has looked for the bones before they are asked for.
    let has = |gui: &Gui, label: &str| gui.query_all_by_label_contains(label).count() > 0;
    click(&mut gui, "Bones");
    let has_no_bones = |traced: &Result<Traced, String>| matches!(traced, Ok(traced) if matches!(traced.bones, Some(Err(_))));
    wait_for(&mut gui, has_no_bones, 0);
    assert!(!has(&gui, "Neck, "), "its outline stays, without bones");
    // Somebody can ask for the birds with a problem again.
    let problem =
        "cannot download the model for joints: https://example.org/model.onnx: the server is gone";
    send(&mut gui, [News::Traced(number, Err(problem.into()))]);
    assert!(!has(&gui, "example.org"), "the cause is for the tooltip");
    click(&mut gui, "The bones could not be downloaded. Try again");
    let is_new = |traced: &Result<Traced, String>| {
        let bones = traced
            .as_ref()
            .ok()
            .and_then(|traced| traced.bones.as_ref());
        bones.is_some_and(|bones| matches!(bones, Err(problem) if !problem.contains("example.org")))
    };
    wait_for(&mut gui, is_new, 0);
    gui.step();
    assert!(has(&gui, "Beaker could not find the bones. Try again"));
    let traced = Traced::of(&cutout, Some(joints), 1400);
    // A problem that comes after the bones is from an older attempt.
    let late = News::Traced(number, Err(problem.into()));
    send(&mut gui, [News::Traced(number, Ok(traced)), late]);
    assert!(has(&gui, "Neck, ") && has(&gui, "Beak, "));
}

#[test]
fn a_photo_says_what_is_typical_of_the_species() {
    let gui = with_neighbor([1280.0, 800.0]);
    let expected = [
        "Typical of the species",
        "Wades in shallow water",
        "From a table about all species, not from this photo.",
    ];
    assert_sees(&gui, &expected);
}

/// Files that are being written.
fn saving() -> Saving {
    Saving {
        handle: Some(Handle(work::Stop::default())),
        news: channel().1,
        is_past: false,
    }
}

fn ratings() -> Plan {
    Plan {
        what: What::Ratings,
        ..Plan::default()
    }
}

#[test]
fn a_save_goes_on_while_other_photos_are_opened() {
    let folder = tempfile::tempdir().unwrap();
    let paths = photos_with_lines(folder.path());
    let mut gui = gui([1280.0, 800.0], paths, folders(folder.path()));
    wait_for(&mut gui, "2 species in 6 photos");
    wait_for_end(&mut gui);
    let empty = folder.path().join("empty");
    fs::create_dir(&empty).unwrap();
    let ctx = gui.ctx.clone();
    let app = gui.state_mut();
    let items = Vec::from_iter((0..5).map(|photo| Item::bird(photo, 0)));
    app.apply(Action::Rate(vec![0], Some(4)), &ctx);
    app.apply(Action::Save(Box::new(ratings()), items), &ctx);
    app.apply(Action::Open(vec![empty]), &ctx);
    wait_for_end(&mut gui);
    let saved = gui.state().status.saved.as_ref();
    let saved = saved.expect("the end of the save was heard").as_ref();
    assert_eq!(saved.unwrap().text, "Saved 5 XMP files.");
}

#[test]
fn a_second_save_does_not_end_the_first() {
    let folder = tempfile::tempdir().unwrap();
    let paths = photos_with_lines(folder.path());
    let day = paths[0].clone();
    let mut gui = gui([1280.0, 800.0], paths, folders(folder.path()));
    wait_for(&mut gui, "2 species in 6 photos");
    wait_for_end(&mut gui);
    let ctx = gui.ctx.clone();
    let app = gui.state_mut();
    let items = Vec::from_iter((0..5).map(|photo| Item::bird(photo, 0)));
    app.apply(Action::Save(Box::new(ratings()), items.clone()), &ctx);
    app.apply(Action::Save(Box::new(ratings()), items[..1].to_vec()), &ctx);
    wait_for_end(&mut gui);
    let files = fs::read_dir(day).unwrap().flatten();
    let is_xmp = |file: &fs::DirEntry| file.path().extension().is_some_and(|end| end == "xmp");
    assert_eq!(files.filter(is_xmp).count(), 5);

    // So the sheet does not offer it.
    let app = gui.state_mut();
    app.saving = Some(saving());
    app.status.saving = Some(Default::default());
    app.status.saved_what = Some((ratings(), items));
    app.apply(Action::Show(Over::Save), &ctx);
    step(&mut gui);
    assert_sees(&gui, &["Stop"]);
    assert!(!sees(&gui, "Save 6 photos…"), "{}", all(&gui));
}

#[test]
fn a_rating_that_changes_during_the_save_is_not_lost() {
    let folder = tempfile::tempdir().unwrap();
    let paths = photos_with_lines(folder.path());
    let mut gui = gui([1280.0, 800.0], paths, folders(folder.path()));
    wait_for(&mut gui, "2 species in 6 photos");
    wait_for_end(&mut gui);
    let ctx = gui.ctx.clone();
    let app = gui.state_mut();
    app.apply(Action::Rate(vec![0], Some(5)), &ctx);
    app.apply(Action::Rate(vec![1], Some(5)), &ctx);
    let items = Vec::from_iter((0..3).map(|photo| Item::bird(photo, 0)));
    app.apply(Action::Save(Box::new(ratings()), items), &ctx);
    app.collection.undo();
    app.apply(Action::Rate(vec![0], Some(1)), &ctx);
    wait_for_end(&mut gui);
    let app = gui.state();
    let stars = Vec::from_iter((0..3).map(|photo| app.collection.stars(photo)));
    assert_eq!(stars, [Some(1), None, None]);
    assert_eq!(app.collection.unsaved_stars(), 2);
}

/// A folder is opened again, and its photos have to be analyzed again.
#[test]
fn a_rating_before_the_analysis_keeps_the_names() {
    let mut gui = analyzed();
    let item = Item::bird(0, 0);
    let ctx = gui.ctx.clone();
    let heron = crate::collection::tests::name(HERON, 1.0);
    gui.state_mut()
        .apply(Action::Name(vec![(item, Some(heron))]), &ctx);
    let diary = gui.state().entries.clone();
    let found = Found {
        photos: sources(),
        ..Found::default()
    };
    let known = Known {
        diary,
        ..Known::default()
    };
    let news = [News::Found(Arc::new(found)), News::Known(known)];
    send(&mut gui, news);
    let app = gui.state_mut();
    app.apply(Action::Rate(vec![0], Some(5)), &ctx);
    let answer = answers().swap_remove(0);
    send(&mut gui, [News::Analyzed(0, answer)]);
    let name = gui.state().collection.name(item).1.unwrap();
    assert_eq!(name.scientific, HERON.0);
}

/// Cameras start their numbers again, and all cards have the same path.
#[test]
fn a_new_photo_does_not_inherit_the_rating_of_an_old_one() {
    let mut gui = analyzed();
    let ctx = gui.ctx.clone();
    let app = gui.state_mut();
    app.apply(Action::Rate(vec![0, 1, 2], Some(1)), &ctx);
    let diary = app.entries.clone();
    let taken = app.collection.photos[1].record.taken;
    let found = Found {
        photos: sources(),
        ..Found::default()
    };
    let known = Known {
        diary,
        ..Known::default()
    };
    let glance = |taken| Glance {
        size: Some([600, 400]),
        taken,
    };
    let next_day = taken.map(|taken| taken + chrono::Days::new(1));
    let news = [
        News::Found(Arc::new(found)),
        News::Known(known),
        News::Glanced(vec![(0, glance(next_day)), (1, glance(taken))]),
    ];
    send(&mut gui, news);
    let app = gui.state_mut();
    let stars = Vec::from_iter((0..3).map(|photo| app.collection.stars(photo)));
    // It is not known yet when the third one was taken.
    assert_eq!(stars, [None, Some(1), Some(1)]);
    app.apply(Action::Rate(vec![0], Some(2)), &ctx);
    let answer = answers().swap_remove(1);
    let answer = answer.map(|record| Record {
        taken: next_day,
        ..record
    });
    send(&mut gui, [News::Analyzed(0, answer)]);
    assert_eq!(gui.state().collection.stars(0), Some(2));
}

#[test]
fn birds_can_be_saved_while_they_are_named_again() {
    let mut gui = analyzed();
    let ctx = gui.ctx.clone();
    let app = gui.state_mut();
    app.collection.selection.insert(Item::bird(0, 0));
    app.apply(Action::Show(Over::Save), &ctx);
    step(&mut gui);
    let answer = answers().swap_remove(0).unwrap();
    let seen = Record {
        birds: None,
        ..answer
    };
    send(&mut gui, [News::Read(0, seen)]);
    assert_eq!(gui.state().collection.photos[0].birds().len(), 1);
}

/// The file of the collage, once it is there.
fn file(gui: &mut Gui) -> crate::collage::Offer {
    let start = Instant::now();
    loop {
        gui.step();
        let app = gui.state();
        let offer = app.views.collages.offer(&app.collection);
        if offer.file.is_some() || offer.problem.is_some() {
            return offer;
        }
        assert!(start.elapsed().as_secs() < 120, "there is no file");
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn a_collage_is_saved_with_the_cutouts_that_came_last() {
    let mut gui = collages([390.0, 844.0]);
    click(&mut gui, "Save");
    let before = file(&mut gui).file.unwrap();
    gui.state_mut().views.collages.cut_better();
    settle(&mut gui);
    let after = file(&mut gui).file.unwrap();
    assert!(!Arc::ptr_eq(&before, &after));
}

#[test]
fn a_collage_is_saved_as_what_was_chosen_last() {
    let mut gui = collages([390.0, 844.0]);
    let ctx = gui.ctx.clone();
    let app = gui.state_mut();
    app.apply(Action::Show(Over::Collage), &ctx);
    gui.step();
    let png = Action::Make(Make::File(crate::collage::studio::Kind::Png));
    gui.state_mut().apply(png, &ctx);
    let offer = file(&mut gui);
    assert!(offer.name.ends_with(".png"), "{}", offer.name);
    let format = image::guess_format(&offer.file.unwrap()).unwrap();
    assert_eq!(format, image::ImageFormat::Png);
}

#[test]
fn a_page_with_the_credits_follows_the_collage_and_what_is_typed() {
    let mut gui = collages([1280.0, 800.0]);
    let page = |gui: &mut Gui, title: &str| {
        let start = Instant::now();
        loop {
            gui.step();
            let leaf = gui.state().views.collages.leaf();
            assert_eq!(leaf.problem, None);
            if let Some(file) = leaf.file.clone().filter(|_| leaf.words[0] == title) {
                assert!(file.starts_with(b"%PDF") && leaf.picture.is_some());
                return (file, leaf.title);
            }
            assert!(start.elapsed().as_secs() < 120, "there is no page");
            std::thread::sleep(Duration::from_millis(10));
        }
    };
    click(&mut gui, "Credits");
    let (first, title) = page(&mut gui, "");
    assert!(!title.is_empty());
    // The collage stays as it is meanwhile, but the birds on the page stand on their feet.
    assert!(gui.state().views.collages.knows_feet());
    // Whoever writes no title gets that one.
    click(&mut gui, &title);
    gui.event(Event::Text("Herons".into()));
    let (second, usual) = page(&mut gui, "Herons");
    assert!(!Arc::ptr_eq(&first, &second) && usual == title);
    // A letter that is deleted at once changes nothing, and nobody waits for another page.
    gui.event(Event::Text("!".into()));
    gui.step();
    assert!(gui.state().views.collages.leaf().file.is_none());
    gui.key_press(Key::Backspace);
    assert!(Arc::ptr_eq(&second, &page(&mut gui, "Herons").0));
    // One of the papers of the collage has the same name.
    let white = gui.get_all_by_label("White").last();
    white.unwrap().click_accesskit();
    gui.run_steps(2);
    assert!(gui.state().views.collages.leaf().file.is_none());
    page(&mut gui, "Herons");
    assert!(gui.state().settings.credits.is_white);
    // The words belong to that collage.
    click(&mut gui, "Close");
    let birds = gui.state().views.collages.items()[..1].to_vec();
    let ctx = gui.ctx.clone();
    gui.state_mut().apply(Action::Make(Make::Of(birds)), &ctx);
    settle(&mut gui);
    click(&mut gui, "Credits");
    assert_ne!(page(&mut gui, "").1, title);
}

/// In these, a bird can have several places, and only one of them would move.
#[test]
fn birds_that_are_repeated_cannot_be_moved() {
    for design in [Kind::Word, Kind::Wrapping, Kind::Heart] {
        let mut gui = collages([390.0, 844.0]);
        gui.state_mut().views.collages.choose_design(design);
        settle(&mut gui);
        if design == Kind::Heart {
            let collages = &mut gui.state_mut().views.collages;
            assert_eq!(collages.dial(Dial::Times), 1.0);
            collages.set_dial(Dial::Times, 2.0);
            settle(&mut gui);
        }
        gui.run_steps(100); // Until the birds have arrived
        let at = gui.state().views.collages.a_bird();
        touch(&mut gui, egui::TouchPhase::Start, at);
        touch(&mut gui, egui::TouchPhase::End, at);
        assert_sees(&gui, &["Take out", "Done"]);
        assert!(!sees(&gui, "Flip"), "{design:?}");
        press(&mut gui, Key::Equals);
        touch(&mut gui, egui::TouchPhase::Start, at);
        for x in [20.0, 40.0] {
            touch(&mut gui, egui::TouchPhase::Move, [at[0] + x, at[1]]);
        }
        touch(&mut gui, egui::TouchPhase::End, [at[0] + 40.0, at[1]]);
        assert_eq!(gui.state().views.collages.hands(), 0, "{design:?}");
    }
}

#[test]
fn a_collage_that_breaks_twice_is_not_tried_again() {
    let mut gui = collages([390.0, 844.0]);
    for _ in 0..2 {
        wait_until(&mut gui, |gui| gui.state().views.collages.has_studio());
        gui.state_mut().views.collages.break_down();
        gui.step();
    }
    wait_for(&mut gui, "This does not work");
    assert!(!gui.state().views.collages.has_studio());
    // Another design can work.
    click(&mut gui, "Circle");
    settle(&mut gui);
    assert!(!sees(&gui, "This does not work"));
}

#[test]
fn the_last_bird_cannot_be_taken_out() {
    let mut gui = collages([390.0, 844.0]);
    let ctx = gui.ctx.clone();
    let of = Action::Make(Make::Of(vec![Item::bird(0, 0)]));
    gui.state_mut().apply(of, &ctx);
    gui.state_mut().views.collages.choose_design(Kind::Guide);
    settle(&mut gui);
    let at = gui.state().views.collages.a_bird();
    touch(&mut gui, egui::TouchPhase::Start, at);
    touch(&mut gui, egui::TouchPhase::End, at);
    assert_sees(&gui, &["Done"]);
    assert!(!sees(&gui, "Take out"));
    press(&mut gui, Key::Backspace);
    settle(&mut gui);
    assert_eq!(gui.state().views.collages.birds(), 1);
}

#[test]
fn the_command_of_a_collage_leaves_out_what_was_taken_out() {
    let mut gui = collages([1280.0, 800.0]);
    // Each is alone in its photo.
    let ctx = gui.ctx.clone();
    let of = Action::Make(Make::Of((1..5).map(|photo| Item::bird(photo, 0)).collect()));
    gui.state_mut().apply(of, &ctx);
    settle(&mut gui);
    click(&mut gui, "Save");
    let before = file(&mut gui).command;
    press(&mut gui, Key::Escape);
    // One that is alone in its photo.
    let all = places(&gui);
    let is_alone = |bird: &Item| all.keys().filter(|one| one.photo == bird.photo).count() == 1;
    let at = *all.iter().find(|(bird, _)| is_alone(bird)).unwrap().1;
    gui.event(Event::PointerMoved(at.into()));
    gui.event(button(at.into(), true));
    gui.event(button(at.into(), false));
    step(&mut gui);
    click(&mut gui, "Take out");
    settle(&mut gui);
    click(&mut gui, "Save");
    let after = file(&mut gui).command;
    let photos = |command: &str| command.matches(".webp").count();
    assert_eq!(photos(&after), photos(&before) - 1, "{after}");
}

#[test]
fn a_selection_of_species_becomes_a_collage() {
    let offers = |gui: &Gui| ["Collage", "Reject", "Keep", "Save"].map(|verb| sees(gui, verb));
    let select = |gui: &mut Gui, place| {
        let ctx = gui.ctx.clone();
        gui.state_mut().apply(Action::Go(place), &ctx);
        let all = Action::Select(vec![Item::bird(0, 0), Item::bird(3, 0)]);
        gui.state_mut().apply(all, &ctx);
        step(gui);
    };
    let mut phone = analyzed_at(PHONE);
    // "Collages" is also the name of a place.
    select(&mut phone, Place::Species);
    assert_eq!(offers(&phone), [true, false, false, true]);
    phone.get_by_label("Collage").click();
    step(&mut phone);
    assert_eq!(phone.state().nav.place, Place::Collages);
    select(&mut phone, Place::Photos);
    assert!(phone.query_by_label("Collage").is_none());
    assert_eq!(offers(&phone)[1..], [true; 3]);
    let mut desk = analyzed();
    select(&mut desk, Place::Species);
    desk.get_by_label("Collage");
    assert_eq!(offers(&desk)[1..], [true; 3]);
}

/// A series of an egret, of which beaker knows two shots, and four other photos of unknown birds, one with a flock.
fn unknown_at(size: [f32; 2]) -> Gui<'static> {
    let mut gui = analyzed_at(size);
    let mut answers = Vec::from_iter(answers().into_iter().flatten());
    for (photo, record) in answers.iter_mut().enumerate() {
        let count = [1, 1, 1, 1, 1, 30][photo];
        record.birds = Some(match photo {
            0 | 1 => continue,
            _ => vec![bird(None, 10.0, 0.0); count],
        });
    }
    let news = answers.into_iter().enumerate();
    send(
        &mut gui,
        news.map(|(photo, record)| News::Analyzed(photo, Ok(record))),
    );
    gui
}

#[test]
fn unknown_birds_are_not_one_species() {
    for size in [PHONE, [1280.0, 800.0]] {
        let mut gui = unknown_at(size);
        assert_sees(&gui, &["1 species in 7 photos", "Not sure of the species"]);
        // One tile for each photo, also for a flock.
        let tiles = |gui: &Gui| {
            let tiles = gui.query_all_by_label_contains("Unknown bird, 1 photo");
            tiles.count()
        };
        assert_eq!(tiles(&gui), 4);
        click_first(&mut gui, "Unknown bird");
        let photo = gui.state().nav.photo();
        assert_eq!(photo, Some(Item::bird(2, 0)));
        // Its page says the same as its tile.
        assert!(gui.query_all_by_label("Unknown bird").next().is_some());
        // A collage has each of them once, but not the shot that most likely shows the egret again.
        let ctx = gui.ctx.clone();
        gui.state_mut().apply(Action::Go(Place::Collages), &ctx);
        step(&mut gui);
        gui.state_mut().apply(Action::Enter(Step::Birds), &ctx);
        step(&mut gui);
        click(&mut gui, "One of each species");
        let collage = &gui.state().views.collages;
        let photos = collage.items().into_iter().map(|item| item.photo);
        assert_eq!(Vec::from_iter(photos), [0, 3, 4, 5]);
    }
}

#[test]
fn a_photo_stays_open_when_its_bird_gets_another_name() {
    let rename = |gui: &mut Gui| {
        let ctx = gui.ctx.clone();
        let heron = crate::collection::tests::name(HERON, 1.0);
        let magpies = [Item::bird(3, 0), Item::bird(4, 0)];
        let names = magpies.map(|bird| (bird, Some(heron.clone())));
        gui.state_mut().apply(Action::Name(names.into()), &ctx);
        step(gui);
    };
    for size in [PHONE, [1280.0, 800.0]] {
        let mut gui = analyzed_at(size);
        click_first(&mut gui, "Eurasian Magpie");
        rename(&mut gui);
        assert_sees(&gui, &["Gray Heron", "1 of 2"]);
        press(&mut gui, Key::Escape);
        assert_eq!(gui.state().nav.address(), "#species");
        assert_sees(&gui, &["2 species in 7 photos", "Gray Heron"]);
    }
    // Whoever is on the page of a family while its last bird gets another name hears the truth, also while beaker still
    // works.
    let mut gui = analyzed();
    let ctx = gui.ctx.clone();
    let crows = Action::Enter(Step::Family("Corvidae".into()));
    gui.state_mut().apply(crows, &ctx);
    gui.state_mut().status.state = State::Working;
    rename(&mut gui);
    assert_sees(&gui, &["There is nothing here anymore"]);
    // The tab leads to where one was, unless that is gone.
    command(&mut gui, Key::Num2);
    command(&mut gui, Key::Num1);
    assert_eq!(gui.state().nav.address(), "#species");
}

/// Whoever touches the same place twice must not choose two names.
#[test]
fn guesses_stay_where_they_are() {
    // The last one is too long for a line in the large font of the title.
    let names = [
        EGRET,
        HERON,
        MAGPIE,
        (
            "Stelgidopteryx serripennis",
            "Northern Rough-winged Swallow",
        ),
    ];
    for size in [PHONE, [1280.0, 800.0]] {
        for is_certain in [false, true] {
            let mut gui = opened(size);
            let mut record = answers().remove(0).unwrap();
            let mut unsure = bird(is_certain.then_some(EGRET), 10.0, 0.0);
            let guesses = names.map(|name| crate::collection::tests::name(name, 0.2));
            unsure.species.as_mut().unwrap().guesses = guesses.into();
            record.birds = Some(vec![unsure]);
            send(&mut gui, [News::Analyzed(0, Ok(record))]);
            let ctx = gui.ctx.clone();
            let photo = Action::Enter(Step::OfKind(Item::bird(0, 0)));
            gui.state_mut().apply(photo, &ctx);
            gui.state_mut().open.view = Some(0);
            step(&mut gui);
            let rects =
                |gui: &Gui| names.map(|(_, name)| gui.get_by_label(&format!("{name}, 20%")).rect());
            let before = rects(&gui);
            for (_, name) in names.into_iter().rev() {
                click(&mut gui, &format!("{name}, 20%"));
                assert_eq!(gui.state().collection.title_of(Item::bird(0, 0)), name);
                assert_eq!(rects(&gui), before, "after {name}");
            }
        }
    }
}

#[test]
fn a_flock_opens_with_its_best_bird() {
    let mut gui = opened(PHONE);
    let blurs = [80.0, 60.0, 5.0, 40.0].map(|blur| bird(Some(MAGPIE), blur, 0.0));
    let mut record = answers().remove(0).unwrap();
    record.birds = Some(blurs.into());
    let ctx = gui.ctx.clone();
    gui.state_mut().apply(Action::Go(Place::Photos), &ctx);
    send(&mut gui, [News::Analyzed(0, Ok(record))]);
    click_first(&mut gui, "0.jpg");
    assert_eq!(gui.state().nav.photo(), Some(Item::bird(0, 2)));
}

/// Whoever culls goes from photo to photo, and each decision must not end the list.
#[test]
fn a_list_stays_while_its_photos_are_decided() {
    use crate::collection::Yours;
    let photo = |gui: &Gui| gui.state().nav.photo().map(|item| item.photo);
    for size in [PHONE, [1280.0, 800.0]] {
        let mut gui = analyzed_at(size);
        let ctx = gui.ctx.clone();
        let filter = Filter {
            yours: Some(Yours::Undecided),
            ..Filter::default()
        };
        gui.state_mut().apply(Action::Filter(filter), &ctx);
        gui.state_mut().apply(Action::Go(Place::Photos), &ctx);
        step(&mut gui);
        let all = gui.state().shown.photos.clone();
        click_first(&mut gui, "5.jpg");
        for (k, name) in ["1 of 7", "2 of 7", "3 of 7"].into_iter().enumerate() {
            assert_sees(&gui, &[name]);
            assert_eq!(photo(&gui), Some(all[k]));
            press(&mut gui, Key::K);
            assert_sees(&gui, &[name]);
            press(&mut gui, Key::ArrowRight);
        }
        // Back to one that is decided already, and "Undo" there.
        click(&mut gui, "Previous photo");
        command(&mut gui, Key::Z);
        assert_sees(&gui, &["3 of 7"]);
        press(&mut gui, Key::ArrowLeft);
        assert_eq!(photo(&gui), Some(all[1]));
        press(&mut gui, Key::Escape);
        assert_eq!(gui.state().shown.photos, all[2..]);
        // The next list is a new one.
        gui.state_mut().apply(Action::Go(Place::Species), &ctx);
        step(&mut gui);
        click_first(&mut gui, "Great Egret");
        assert_sees(&gui, &["1 of 3"]);
    }
}

#[test]
fn unknown_shots_are_named_one_after_the_other() {
    for size in [PHONE, [1280.0, 800.0]] {
        let mut gui = analyzed_at(size);
        let mut shots = Vec::from_iter(answers().into_iter().flatten().take(3));
        shots
            .iter_mut()
            .for_each(|shot| shot.birds = Some(vec![bird(None, 10.0, 0.0)]));
        let shots = shots.into_iter().enumerate();
        send(&mut gui, shots.map(|(k, shot)| News::Analyzed(k, Ok(shot))));
        click_first(&mut gui, "Unknown bird");
        let ctx = gui.ctx.clone();
        let magpie = crate::collection::tests::name(MAGPIE, 1.0);
        for place in ["3 of 3", "2 of 3", "1 of 3"] {
            gui.get_by_label(place);
            let own = gui.state().nav.photo().unwrap();
            let names = Action::Name(vec![(own, Some(magpie.clone()))]);
            gui.state_mut().apply(names, &ctx);
            step(&mut gui);
            gui.get_by_label(place);
            assert!(gui.query_all_by_label("Eurasian Magpie").next().is_some());
            press(&mut gui, Key::ArrowLeft);
        }
        press(&mut gui, Key::Escape);
        assert_sees(&gui, &["1 species in 7 photos"]);
        click_first(&mut gui, "Eurasian Magpie");
        assert_sees(&gui, &["Photo 5 of 5"]);
    }
}

/// As after a reload in the middle of the analysis.
#[test]
fn a_photo_that_is_open_before_its_analysis_gets_its_bird() {
    for (place, named, bird, title) in [
        (Place::Species, Some(0), 0, "Great Egret"),
        (Place::Species, Some(1), 1, "Gray Heron"),
        (Place::Photos, Some(1), 1, "Gray Heron"),
        (Place::Photos, None, 0, "Great Egret"),
    ] {
        let mut gui = opened([1280.0, 800.0]);
        let app = gui.state_mut();
        let item = Item {
            photo: 1,
            bird: named,
        };
        let step_to = match place {
            Place::Species => Step::OfKind(item),
            _ => Step::Photo(item),
        };
        app.nav.visit(place, vec![step_to]);
        // A browser only has the address.
        let address = app.nav.address();
        app.nav.read(&format!("{address}!save"), &app.collection);
        step(&mut gui);
        let open = Item {
            photo: 1,
            bird: None,
        };
        assert_eq!(gui.state().nav.photo(), Some(open));
        let mut answers = answers();
        let of_two = answers[1].as_mut().unwrap().birds.as_mut().unwrap();
        of_two.push(self::bird(Some(HERON), 90.0, 0.0));
        let all = answers.into_iter().enumerate();
        send(&mut gui, all.map(|(k, answer)| News::Analyzed(k, answer)));
        assert_eq!(gui.state().nav.photo(), Some(Item::bird(1, bird)));
        gui.state_mut().nav.close();
        step(&mut gui);
        let title = gui.query_all_by_label(title).next();
        assert!(title.is_some() && gui.state().shown.photos.contains(&1));
    }
}

/// Another version of beaker can find fewer birds, also after somebody has rated the photo.
#[test]
fn a_bird_that_is_not_found_again_is_not_open_anymore() {
    let mut gui = unknown_at(PHONE);
    let ctx = gui.ctx.clone();
    let last = Step::OfKind(Item::bird(5, 29));
    gui.state_mut().apply(Action::Enter(last), &ctx);
    step(&mut gui);
    press(&mut gui, Key::K);
    let mut record = answers().remove(5).unwrap();
    record.birds = Some(vec![bird(None, 10.0, 0.0)]);
    send(&mut gui, [News::Analyzed(5, Ok(record))]);
    assert_eq!(gui.state().nav.photo(), Some(Item::bird(5, 0)));
    // In the row below another photo.
    let mut gui = analyzed_at(PHONE);
    click_first(&mut gui, "Great Egret");
    press(&mut gui, Key::K);
    let mut record = answers().remove(1).unwrap();
    record.birds = Some(vec![]);
    send(&mut gui, [News::Analyzed(1, Ok(record))]);
    assert_sees(&gui, &["Photo 3 of 3"]);
}

/// Beaker only knows the genus of the bird in the first photo, and nobody knows where it was taken.
fn unsure() -> News {
    use beaker::species::{Answer, LocationSource, Rank};
    let name = crate::collection::tests::name;
    let mut record = answers().remove(0).unwrap();
    record.birds.as_mut().unwrap()[0].species = Some(Answer {
        rank: Rank::Genus,
        name: Some(name(("Ardea", "Ardea"), 0.98)),
        guesses: vec![name(EGRET, 0.6), name(HERON, 0.38)],
    });
    record.location_source = Some(LocationSource::Unknown);
    News::Analyzed(0, Ok(record))
}

/// As the button does there.
#[test]
fn the_key_for_saving_saves_the_collage_on_its_page() {
    let mut gui = analyzed();
    command(&mut gui, Key::S);
    assert_eq!(gui.state().nav.over, Some(Over::Save));
    let mut gui = collages([1280.0, 800.0]);
    command(&mut gui, Key::S);
    assert_eq!(gui.state().nav.over, Some(Over::Collage));
    // Without birds there is nothing to save.
    let mut gui = opened([1280.0, 800.0]);
    let ctx = gui.ctx.clone();
    gui.state_mut().apply(Action::Go(Place::Collages), &ctx);
    step(&mut gui);
    command(&mut gui, Key::S);
    assert_eq!(gui.state().nav.over, None);
}

#[test]
fn how_sure_beaker_is_of_a_genus_is_not_said() {
    let mut gui = analyzed_at(PHONE);
    send(&mut gui, [unsure()]);
    let ctx = gui.ctx.clone();
    gui.state_mut()
        .apply(Action::Enter(Step::Photo(Item::bird(0, 0))), &ctx);
    step(&mut gui);
    assert_sees(&gui, &["Name: Unsure"]);
    assert!(!sees(&gui, "98%"), "{}", all(&gui));
}

#[test]
fn a_bird_without_a_species_asks_for_the_place() {
    for size in [PHONE, [1280.0, 800.0]] {
        let mut gui = analyzed_at(size);
        let ctx = gui.ctx.clone();
        let link = "Say where it was taken";
        let photo = Action::Visit(Place::Photos, Step::Photo(Item::bird(0, 0)));
        gui.state_mut().apply(photo, &ctx);
        gui.state_mut().open.view = Some(0);
        step(&mut gui);
        assert!(!sees(&gui, link));
        send(&mut gui, [unsure()]);
        click(&mut gui, link);
        gui.run_steps(8);
        assert_eq!(gui.state().nav.over, Some(Over::Settings));
        // In the middle, so that a keyboard does not cover the field.
        let place = gui.get_by_label("Place of photos without one").rect();
        let middle = 0.25 * size[1]..0.75 * size[1];
        assert!(middle.contains(&place.center().y), "{place:?}");
    }
}

#[test]
fn the_page_of_a_photo_opens_at_its_top() {
    let mut gui = analyzed();
    let ctx = gui.ctx.clone();
    let open = |gui: &mut Gui, photo| {
        let page = Action::Visit(Place::Photos, Step::Photo(Item::bird(photo, 0)));
        gui.state_mut().apply(page, &ctx);
        step(gui);
    };
    // The names of the birds are not equally high.
    let top = |gui: &Gui| gui.get_by_label("Another name…").rect().top();
    let is_near = |gui: &Gui, first: f32| (top(gui) - first).abs() < 20.0;
    open(&mut gui, 0);
    let first = top(&gui);
    let scroll = |gui: &mut Gui| {
        gui.hover_at(egui::pos2(1200.0, 600.0));
        for _ in 0..5 {
            gui.event(Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                source: egui::MouseWheelSource::Wheel,
                delta: egui::vec2(0.0, -60.0),
                phase: egui::TouchPhase::Move,
                modifiers: Modifiers::NONE,
            });
            gui.step();
        }
    };
    scroll(&mut gui);
    let scrolled = top(&gui);
    assert!(scrolled < first - 50.0, "it cannot be scrolled");
    // Whoever compares the notes of several photos does not scroll for each of them.
    press(&mut gui, Key::ArrowLeft);
    assert_eq!(gui.state().nav.photo(), Some(Item::bird(1, 0)));
    assert!(is_near(&gui, scrolled), "{} {scrolled}", top(&gui));
    press(&mut gui, Key::Escape);
    open(&mut gui, 1);
    assert!(is_near(&gui, first), "{} {first}", top(&gui));
    // The filters are in the same place.
    gui.state_mut().apply(Action::Home(Place::Photos), &ctx);
    gui.state_mut().apply(Action::Show(Over::Filter), &ctx);
    step(&mut gui);
    gui.hover_at(egui::pos2(100.0, 600.0));
    scroll(&mut gui);
    open(&mut gui, 0);
    assert!(is_near(&gui, first), "{} {first}", top(&gui));
}

/// Says where the photos were taken, so that their birds are named again. Nobody hears what becomes of it, because there
/// are no such files.
fn say_where(gui: &mut Gui) {
    let ctx = gui.ctx.clone();
    let mut settings = gui.state().settings.clone();
    settings.options.near = Some([52.4, 4.9]);
    let app = gui.state_mut();
    app.apply(Action::Set(Box::new(settings)), &ctx);
    (app.post.news, app.news) = channel();
}

#[test]
fn a_photo_stays_open_while_its_birds_are_named_again() {
    let mut records = Vec::from_iter(answers().into_iter().flatten());
    let mut photos = sources();
    for (is_same, address) in [(true, "#species/s-1.0"), (false, "#species")] {
        let mut gui = analyzed_at(PHONE);
        let ctx = gui.ctx.clone();
        for act in [
            Action::Visit(Place::Species, Step::OfKind(Item::bird(1, 0))),
            Action::Show(Over::Settings),
        ] {
            gui.state_mut().apply(act, &ctx);
            step(&mut gui);
        }
        say_where(&mut gui);
        gui.state_mut().apply(Action::Close, &ctx);
        step(&mut gui);
        if !is_same {
            // The folder has lost its first photo in the meantime.
            photos.remove(0);
            records.remove(0);
        }
        let found = Found {
            photos: photos.clone(),
            ..Found::default()
        };
        let known = Known {
            records: records.iter().cloned().enumerate().collect(),
            outdated: (0..records.len()).collect(),
            ..Known::default()
        };
        send(&mut gui, [News::Found(Arc::new(found)), News::Known(known)]);
        assert_eq!(gui.state().nav.address(), address);
    }
}

#[test]
fn a_collage_stays_while_its_birds_are_named_again() {
    let mut gui = collages(PHONE);
    let all = chosen(&gui).len();
    click(&mut gui, "Birds");
    choose_in_row(&mut gui, "Killdeer");
    click(&mut gui, "Take out");
    settle(&mut gui);
    let left = chosen(&gui);
    assert_eq!(left.len(), all - 1);
    gui.state_mut().paths = vec!["/birds/marsh".into()];
    say_where(&mut gui);
    examples::open(&gui.state().post);
    settle(&mut gui);
    assert_eq!(chosen(&gui), left);
    click(&mut gui, "Undo");
    settle(&mut gui);
    assert_eq!(chosen(&gui).len(), all);
}

/// The designs for one bird begin with those that show it once.
#[test]
fn the_designs_for_one_bird_are_in_sight() {
    for size in [PHONE, [1280.0, 800.0]] {
        let mut gui = collages(size);
        let left = |gui: &Gui, kind: Kind, birds| {
            let tile = gui.get_all_by_label(kind.title(birds)).next().unwrap();
            tile.rect().left()
        };
        let first = left(&gui, Kind::Rosette, 2);
        let tile = gui.get_all_by_label(Kind::Rosette.title(2)).next().unwrap();
        gui.hover_at(egui::pos2(300.0, tile.rect().center().y));
        gui.step();
        for _ in 0..5 {
            wheel(&mut gui, -200.0);
        }
        settle(&mut gui);
        assert!(left(&gui, Kind::Rosette, 2) < first - 50.0, "nothing moved");
        let bird = *places(&gui).keys().next().unwrap();
        let ctx = gui.ctx.clone();
        let make = Action::Make(crate::collage::Make::Of(vec![bird]));
        gui.state_mut().apply(make, &ctx);
        settle(&mut gui);
        let shown = [Kind::Rosette, Kind::Guide].map(|kind| left(&gui, kind, 1));
        assert!(0.0 <= shown[0] && shown[0] < shown[1], "{shown:?}");
        assert!(shown[1] < size[0] / 2.0, "{shown:?}");
    }
}

/// Checks every row above the strip that goes on beyond the right side, and returns how many there are.
fn rows_that_go_on(gui: &Gui) -> usize {
    use egui::accesskit::Role::{Button, RadioButton, Slider, Tab};
    let width = gui.ctx.content_rect().width();
    let strip = gui.get_by_label("Save").rect().top();
    let mut rows = BTreeMap::<_, Vec<egui::Rect>>::new();
    for role in [Button, RadioButton, Slider, Tab] {
        let rects = gui.query_all_by_role(role).map(|node| node.rect());
        for rect in rects.filter(|rect| rect.bottom() <= strip) {
            rows.entry((role == Tab, rect.top() as i32))
                .or_default()
                .push(rect);
        }
    }
    let mut count = 0;
    for ((is_tabs, _), things) in rows {
        let end = if is_tabs { width } else { width - 14.0 };
        if things.iter().any(|thing| thing.right() > end + 1.0) {
            let is_cut =
                |thing: &egui::Rect| thing.left() + 12.0 < end && thing.right() - 12.0 > end;
            assert!(things.iter().any(is_cut), "{width}: {things:?}");
            count += 1;
        }
    }
    count
}

#[test]
fn a_row_that_goes_on_is_cut_clearly() {
    let mut gui = collages(PHONE);
    let mut count = 0;
    for design in [
        Kind::Page,
        Kind::Circle,
        Kind::Heart,
        Kind::Guide,
        Kind::Mosaic,
    ] {
        gui.state_mut().views.collages.choose_design(design);
        settle(&mut gui);
        for tab in [
            "Birds", "Adjust", "Title", "Paper", "Print", "Format", "Design",
        ] {
            gui.get_by_role_and_label(egui::Role::Tab, tab).click();
            for width in [360.0, 375.0, 390.0, 393.0, 402.0, 412.0, 430.0, 440.0] {
                gui.set_size(egui::vec2(width, 740.0));
                // Every row appears anew.
                gui.ctx.data_mut(|data| data.clear());
                gui.run_steps(3);
                count += rows_that_go_on(&gui);
            }
        }
    }
    assert!(count > 100, "only {count} rows go on");
}

/// On a computer, the years are in a column that scrolls, too.
#[test]
fn a_wheel_moves_the_years_or_the_column() {
    let mut gui = opened([1280.0, 640.0]);
    let app = gui.state_mut();
    app.collection = crate::collection::tests::many(6000);
    app.status.state = State::Idle;
    app.nav.open(Over::Filter);
    step(&mut gui);
    let place = |gui: &Gui, year: i32| {
        let year = format!("When: {year}");
        gui.get_by_label(&year).rect().center()
    };
    // The column moves until the years are under the pointer, and goes on then.
    let before = place(&gui, 2017);
    let at = egui::pos2(before.x, 520.0);
    gui.hover_at(at);
    step(&mut gui);
    let mut was_there = false;
    for _ in 0..200 {
        wheel(&mut gui, -10.0);
        was_there |= (place(&gui, 2017).y - at.y).abs() < 10.0;
    }
    let after = place(&gui, 2017);
    assert!(was_there && after.y < at.y - 50.0, "{before} {after}");
    assert_eq!(after.x, before.x);
    // Whoever moves the pointer to the years sees the others, and at their end the column moves again.
    gui.run_steps(20);
    gui.hover_at(after);
    step(&mut gui);
    wheel(&mut gui, -50.0);
    gui.run_steps(3);
    let years = place(&gui, 2017);
    assert!(years.x < after.x - 20.0 && years.y == after.y, "{years}");
    for _ in 0..60 {
        wheel(&mut gui, 100.0);
    }
    gui.run_steps(20);
    let end = place(&gui, 2017);
    assert!(end.x == before.x && end.y > after.y, "{end}");
}

/// The chosen option can be seen, and a wheel shows the others.
#[test]
fn a_row_begins_at_what_is_chosen() {
    let mut gui = collages([390.0, 664.0]);
    gui.state_mut().views.collages.choose_design(Kind::Circle);
    settle(&mut gui);
    let left = |gui: &Gui, text| gui.get_by_label(text).rect().left();
    click(&mut gui, "Adjust");
    gui.run_steps(3);
    assert!(left(&gui, "Where I point") > 390.0);
    let row = gui.get_by_label("As in the photo").rect().center();
    gui.hover_at(row);
    gui.step();
    for _ in 0..3 {
        wheel(&mut gui, -200.0);
    }
    gui.run_steps(20);
    assert!(left(&gui, "Where I point") < 300.0);
    click(&mut gui, "Where I point");
    settle(&mut gui);
    for _ in 0..3 {
        wheel(&mut gui, 200.0);
    }
    gui.run_steps(20);
    assert!(left(&gui, "Where I point") > 390.0);
    click(&mut gui, "Birds");
    click(&mut gui, "Adjust");
    gui.run_steps(3);
    assert!(left(&gui, "Where I point") < 300.0);
    // The column of a computer still begins at its top.
    let gui = collages([1280.0, 800.0]);
    let first = gui.get_by_label("Choose birds").rect();
    assert!((57.0..200.0).contains(&first.top()), "{first}");
}

#[test]
fn files_for_a_share_sheet_are_only_prepared() {
    use beaker::watch::Event::Saving;
    let mut gui = analyzed_at(PHONE);
    // Without a photo that failed, which is more important.
    send(&mut gui, [News::Analyzed(6, answers().swap_remove(5))]);
    let ctx = gui.ctx.clone();
    let show = |gui: &mut Gui, act| {
        gui.state_mut().apply(act, &ctx);
        step(gui);
    };
    show(&mut gui, Action::Home(Place::Photos));
    show(&mut gui, Action::Show(Over::Save));
    let app = gui.state_mut();
    let what = (Plan::default(), app.sheets.save.items.clone());
    (app.status.saved_what, app.status.handed) = (Some(what), None);
    send(&mut gui, [News::Saving(Saving { done: 2, all: 7 })]);
    assert_sees(&gui, &["Preparing 2 of 7", "Stop"]);
    show(&mut gui, Action::Close);
    assert_sees(&gui, &["Preparing"]);
    assert!(!sees(&gui, "Saving"), "{}", all(&gui));
    // They are there, but nobody has them yet.
    let saved = Saved {
        text: "7 photos".into(),
        errors: Vec::new(),
        written: Vec::new(),
    };
    send(&mut gui, [News::Saved(Ok(saved))]);
    assert_eq!(gui.state().status.outcome(), None);
    gui.state_mut().status.is_seen = true;
    step(&mut gui);
    assert_sees(&gui, &["Open photos"]);
    assert!(!sees(&gui, "Saved"), "{}", all(&gui));
    show(&mut gui, Action::Show(Over::Save));
    click(&mut gui, "Download 7 photos");
    assert_eq!(gui.state().status.handed, Some("Downloaded"));
    // Whoever has read that in the sheet can go on.
    show(&mut gui, Action::Close);
    assert_sees(&gui, &["Open photos"]);
    gui.state_mut().status.is_seen = false;
    step(&mut gui);
    assert_sees(&gui, &["Saved"]);
    show(&mut gui, Action::Show(Over::Save));
    let status = &mut gui.state_mut().status;
    (status.handed, status.saved) = (None, Some(Err("the disk is full".into())));
    step(&mut gui);
    assert_sees(&gui, &["Not saved", "the disk is full"]);
}

#[test]
fn a_phone_says_in_sight_what_was_saved() {
    for what in [What::Photos, What::Cutouts, What::Ratings] {
        let mut gui = analyzed_at(PHONE);
        let ctx = gui.ctx.clone();
        gui.state_mut().apply(Action::Go(Place::Photos), &ctx);
        gui.state_mut().apply(Action::ShowSave(what), &ctx);
        step(&mut gui);
        let app = gui.state_mut();
        let plan = Plan {
            what,
            ..Plan::default()
        };
        app.status.saved_what = Some((plan, app.sheets.save.items.clone()));
        let saved = Saved {
            text: "Copied 7 files".into(),
            errors: Vec::new(),
            written: Vec::new(),
        };
        app.status.handed = Some("Downloaded");
        let top = |gui: &Gui| gui.get_by_label("Close").rect().top();
        let before = top(&gui);
        send(&mut gui, [News::Saved(Ok(saved))]);
        let text = gui.get_by_label("Copied 7 files").rect();
        let tabs = gui.get_by_label("Collages").rect();
        assert!(text.bottom() < tabs.top() - 10.0, "{what:?}: {text:?}");
        assert_eq!(top(&gui), before);
    }
}

#[test]
fn nothing_moves_under_the_finger_in_the_sheet_for_saving() {
    use beaker::watch::Event::Saving;
    let mut gui = analyzed_at(PHONE);
    let ctx = gui.ctx.clone();
    for act in [Action::Home(Place::Photos), Action::Show(Over::Save)] {
        gui.state_mut().apply(act, &ctx);
        step(&mut gui);
    }
    gui.run_steps(20);
    let places = |gui: &Gui| {
        [
            "Close", "Birds", "Heads", "Cutouts", "Boxes", "Ratings", "Data",
        ]
        .map(|tile| gui.get_by_label(tile).rect())
    };
    let before = places(&gui);
    for tile in ["Ratings", "Data", "Cutouts", "Names", "Boxes"] {
        click(&mut gui, tile);
        gui.run_steps(3);
        assert_eq!(places(&gui), before, "{tile}");
    }
    click(&mut gui, "Cutouts");
    click(&mut gui, "More options");
    let app = gui.state_mut();
    let plan = Plan {
        what: What::Cutouts,
        ..Plan::default()
    };
    (app.status.saved_what, app.status.handed) =
        (Some((plan, app.sheets.save.items.clone())), None);
    send(&mut gui, [News::Saving(Saving { done: 2, all: 7 })]);
    gui.run_steps(3);
    assert_sees(&gui, &["Preparing 2 of 7"]);
    assert_eq!(places(&gui), before);
}

#[test]
fn whoever_keeps_another_shot_can_keep_only_that() {
    // Beaker keeps the last one of the three.
    let visit = |gui: &mut Gui, shot| {
        let ctx = gui.ctx.clone();
        let page = Action::Visit(Place::Series, Step::Series(0, shot));
        gui.state_mut().apply(page, &ctx);
        step(gui);
    };
    let keep_another = |size: [f32; 2]| {
        let mut gui = analyzed_at(size);
        visit(&mut gui, 0);
        let ctx = gui.ctx.clone();
        let keep = Action::Rate(vec![0], Some(5));
        gui.state_mut().apply(keep, &ctx);
        step(&mut gui);
        gui
    };
    let mut gui = keep_another(PHONE);
    assert_sees(&gui, &["2 of 3 kept"]);
    // The film and the buttons over the picture can still be used.
    let message = gui.get_by_label("Only this").rect();
    for below in ["Shot 1 of 3, kept", "Bird"] {
        let top = gui.get_by_label(below).rect().top();
        assert!(message.bottom() < top, "{below} is covered");
    }
    click(&mut gui, "Only this");
    let kept = [0, 1, 2].map(|shot| gui.state().collection.keeps(shot));
    assert_eq!(kept, [true, false, false]);
    // The film below the message was not touched.
    assert_sees(&gui, &["Shot 1, you keep it"]);
    assert!(!sees(&gui, "Only this"));
    // "This" is the shot that is shown.
    let mut gui = keep_another(PHONE);
    visit(&mut gui, 1);
    assert!(!sees(&gui, "Only this"));
    // Beaker's own shot is the only one.
    let mut gui = analyzed_at(PHONE);
    visit(&mut gui, 2);
    click(&mut gui, "Keep");
    assert!(!sees(&gui, "Only this"));
    // A computer has a button for it.
    let gui = keep_another([1280.0, 800.0]);
    assert!(!sees(&gui, "Only this"));
    assert_sees(&gui, &["Keep only this"]);
}

#[test]
fn the_photos_that_are_not_kept_can_be_saved_too() {
    for size in [PHONE, [1280.0, 800.0]] {
        let mut gui = analyzed_at(size);
        let ctx = gui.ctx.clone();
        for act in [
            Action::Visit(Place::Series, Step::End),
            Action::Show(Over::Save),
        ] {
            gui.state_mut().apply(act, &ctx);
            step(&mut gui);
        }
        assert_sees(
            &gui,
            &["Save 3 photos", "All 7", "The best 3", "The other 4"],
        );
        // Stars are for all photos, as long as nobody has chosen some.
        click(&mut gui, "Ratings");
        assert_sees(&gui, &["Save 7 photos", "Write 5 XMP files"]);
        click(&mut gui, "The other 4");
        assert_sees(&gui, &["Save 4 photos", "Write 2 XMP files"]);
        click(&mut gui, "Data");
        assert_sees(&gui, &["Save 4 photos"]);
        // Each row of choices says what it is about.
        click(&mut gui, "Names");
        assert_sees(&gui, &["Which photos", "Format"]);
    }
    // The column of buttons beside a phone on its side is narrow.
    let mut gui = analyzed_at([844.0, 390.0]);
    let ctx = gui.ctx.clone();
    let end = Action::Visit(Place::Series, Step::End);
    gui.state_mut().apply(end, &ctx);
    step(&mut gui);
    let button = gui.get_by_label("Save").rect();
    assert!(button.right() < 844.0, "{button}");
    assert!(button.left() > 700.0, "{button}");
}

#[test]
fn the_end_says_what_happened_to_photos_without_birds() {
    let mut gui = analyzed();
    let ctx = gui.ctx.clone();
    let end = Action::Visit(Place::Series, Step::End);
    gui.state_mut().apply(end, &ctx);
    step(&mut gui);
    assert_sees(&gui, &["1 photo without a bird is not among them."]);
    gui.state_mut().apply(Action::Rate(vec![5], Some(5)), &ctx);
    step(&mut gui);
    assert!(!sees(&gui, "without a bird"), "{}", all(&gui));
}

#[test]
fn names_that_change_are_not_finished() {
    let mut gui = opened(PHONE);
    let records = answers().into_iter().flatten().enumerate();
    let known = Known {
        records: records.collect(),
        outdated: [0, 1].into(),
        ..Known::default()
    };
    let failed = News::Analyzed(6, Err("it is cut short".into()));
    send(&mut gui, [News::Known(known), failed]);
    assert_sees(&gui, &["Names in 5 of 7"]);
    let share = gui.state().status.wait.share();
    send(&mut gui, [News::Analyzed(0, answers().swap_remove(0))]);
    assert_sees(&gui, &["Names in 6 of 7"]);
    assert!(gui.state().status.wait.share() > share);
    // The program for the names can break, and then the rest is still to be done.
    send(&mut gui, [News::Ended(Ok(()))]);
    let ctx = gui.ctx.clone();
    gui.state_mut().apply(Action::Show(Over::Work), &ctx);
    step(&mut gui);
    assert_sees(&gui, &["1 photo not named yet", "Go on"]);
    assert!(!sees(&gui, "Finished"), "{}", all(&gui));
}

/// The command knows neither ratings that are not in XMP files nor corrected names.
#[test]
fn the_command_is_only_offered_if_it_does_the_same() {
    let mut gui = analyzed();
    let ctx = gui.ctx.clone();
    gui.state_mut().apply(Action::Go(Place::Series), &ctx);
    step(&mut gui);
    let offers = |gui: &mut Gui| {
        [What::Photos, What::Ratings, What::Names].map(|what| {
            gui.state_mut().sheets.save.wanted = Some(what);
            gui.state_mut().apply(Action::Show(Over::Save), &ctx);
            step(gui);
            let is_there = sees(gui, "Copy as a command");
            press(gui, Key::Escape);
            is_there
        })
    };
    assert_eq!(offers(&mut gui), [true, true, true]);
    let rate = Action::Rate(vec![0], Some(1));
    gui.state_mut().apply(rate, &ctx);
    assert_eq!(offers(&mut gui), [false, false, true]);
    command(&mut gui, Key::Z);
    let heron = crate::collection::tests::name(HERON, 1.0);
    let name = Action::Name(vec![(Item::bird(0, 0), Some(heron))]);
    gui.state_mut().apply(name, &ctx);
    assert_eq!(offers(&mut gui), [true, false, false]);
    // A phone has no terminal.
    let mut gui = analyzed_at(PHONE);
    let ctx = gui.ctx.clone();
    gui.state_mut().apply(Action::Go(Place::Series), &ctx);
    step(&mut gui);
    gui.state_mut().apply(Action::Show(Over::Save), &ctx);
    step(&mut gui);
    assert_sees(&gui, &["The best 3"]);
    assert!(!sees(&gui, "Copy as a command"));
}

/// Shows or hides the on-screen keyboard of a phone, as `web/page.js` reports it.
fn cover(gui: &mut Gui, height: f32) {
    let bottom = egui::epaint::MarginF32 {
        bottom: height,
        ..Default::default()
    };
    gui.input_mut().safe_area_insets = Some(egui::SafeAreaInsets(bottom));
    step(gui);
}

#[test]
fn a_phone_keeps_its_keyboard_and_its_layout_while_somebody_types() {
    const SCREEN: [f32; 2] = [390.0, 664.0];
    const KEYBOARD: f32 = 334.0;
    let mut gui = collages_at(60.0, SCREEN);
    click(&mut gui, "Title");
    settle(&mut gui);
    let before = places(&gui);
    let field = |gui: &Gui| gui.get_by_label("Add a title").rect();
    let place = field(&gui);
    let [left, right] = [place.left(), place.right()];
    let strip = gui.get_by_label("Shuffle").rect();
    assert!(place.bottom() < strip.top(), "{place} is cut by {strip}");
    click(&mut gui, "Add a title");
    let insets = egui::epaint::MarginF32 {
        bottom: KEYBOARD,
        ..Default::default()
    };
    gui.input_mut().safe_area_insets = Some(egui::SafeAreaInsets(insets));
    gui.step();
    let first = field(&gui);
    assert!(first.bottom() <= SCREEN[1] - KEYBOARD, "{first} at first");
    let mut typed = String::new();
    for letter in "heron".chars() {
        typed.push(letter);
        gui.event(Event::Text(letter.into()));
        for _ in 0..3 {
            gui.step();
            // Without this, eframe takes the focus from its field, and the phone closes the keyboard.
            assert!(gui.output().platform_output.ime.is_some(), "{typed}");
        }
        let edit = field(&gui);
        assert!(edit.left() >= left && edit.right() <= right, "{edit}");
        let edge = SCREEN[1] - KEYBOARD;
        assert!(edit.top() > edge - 60.0 && edit.bottom() <= edge, "{edit}");
    }
    // Above it there is still the collage, which follows when the typing pauses.
    let title = |gui: &Gui| gui.state().views.collages.shown_title().to_string();
    assert_eq!(title(&gui), "");
    gui.run_steps(30);
    settle(&mut gui);
    assert_eq!(title(&gui), "heron");
    assert!(!sees(&gui, "Shuffle"));
    // The check mark above the keyboard closes it. The page has lost the focus then, but egui does not know it.
    gui.input_mut().focused = false;
    cover(&mut gui, 0.0);
    settle(&mut gui);
    assert_sees(&gui, &["Shuffle", "Undo"]);
    assert_eq!(field(&gui), place);
    assert_eq!(places(&gui).len(), before.len());
    gui.input_mut().focused = true;
    click(&mut gui, "Undo");
    settle(&mut gui);
    assert_eq!(title(&gui), "", "all letters are undone at once");
}

#[test]
fn a_drawer_stays_where_it_was_scrolled_to_when_the_keyboard_closes() {
    for (design, tab, hint, by) in [
        (Kind::Guide, "Title", "Add a title", 0.0),
        (Kind::Word, "Adjust", "A word", 0.0),
        (Kind::Word, "Adjust", "A word", -12.0),
    ] {
        let mut gui = collages([390.0, 664.0]);
        gui.state_mut().views.collages.choose_design(design);
        settle(&mut gui);
        click(&mut gui, tab);
        settle(&mut gui);
        let field = |gui: &Gui| gui.get_by_label(hint).rect();
        let top = field(&gui);
        // Beside the rows, which would take the wheel.
        gui.hover_at(egui::pos2(10.0, 480.0));
        gui.step();
        wheel(&mut gui, by);
        gui.run_steps(20);
        let place = field(&gui);
        assert!((place.top() - top.top() - by).abs() < 1.0, "{top} {place}");
        for _ in 0..2 {
            click(&mut gui, hint);
            cover(&mut gui, 334.0);
            gui.run_steps(3);
            assert_ne!(field(&gui), place);
            gui.input_mut().focused = false;
            cover(&mut gui, 0.0);
            gui.run_steps(3);
            assert_eq!(field(&gui), place, "{design:?} {by}");
            gui.input_mut().focused = true;
        }
    }
}

/// All of it is in sight on a phone: the field, the fonts and the first controls.
#[test]
fn a_title_can_have_another_look() {
    for size in [[360.0, 664.0], [1280.0, 800.0]] {
        let mut gui = collages(size);
        let is_desk = size[0] > 1000.0;
        if !is_desk {
            click(&mut gui, "Title");
            // The drawer ends so far above the buttons.
            let edge = gui.get_by_label("Shuffle").rect().top() - 10.0;
            for control in ["Add a title", "Antique", "Large"] {
                let place = gui.get_by_label(control).rect();
                assert!(place.bottom() <= edge, "{control} {place} {edge}");
            }
        }
        assert_eq!(sees(&gui, "Antique"), !is_desk);
        gui.get_by_label("Add a title").focus();
        gui.run_steps(2);
        gui.event(Event::Text("Birds of May".into()));
        gui.run_steps(4);
        let controls = [
            "Script",
            "Large",
            "Bottom left",
            "White",
            "Outline",
            "Capitals",
        ];
        let tops = |gui: &Gui| {
            let top = |label| gui.get_all_by_label(label).next().unwrap().rect().top();
            controls.map(top)
        };
        let before = tops(&gui);
        for control in controls {
            // There is also white paper.
            let mut all = gui.get_all_by_label(control);
            all.next().unwrap().click_accesskit();
            drop(all);
            gui.run_steps(2);
        }
        settle(&mut gui);
        assert_eq!(tops(&gui), before, "the controls stay where they are");
        assert!(!sees(&gui, "No font here has 鳥"));
        for (title, has_unknown) in [("Birds 鳥", true), ("Birds of May", false)] {
            gui.state_mut().views.collages.set_title(title);
            settle(&mut gui);
            assert_eq!(sees(&gui, "No font here has 鳥"), has_unknown);
        }
        let ctx = gui.ctx.clone();
        gui.state_mut().apply(Action::Show(Over::Collage), &ctx);
        let command = file(&mut gui).command;
        let options =
            "--title 'BIRDS OF MAY' --font script --title-size 200 --title-color 255,255,255 \
                       --title-place bottom-left --title-edge outline";
        assert!(command.contains(options), "{command}");
        press(&mut gui, Key::Escape);
        gui.state_mut().views.collages.choose_design(Kind::Rosette);
        settle(&mut gui);
        assert_eq!(gui.state().views.collages.shown_title(), "");
        assert_sees(&gui, &["Patterns have no title"]);
    }
}

#[test]
fn a_word_can_have_another_font() {
    let mut gui = collages(PHONE);
    gui.state_mut().views.collages.choose_design(Kind::Word);
    settle(&mut gui);
    click(&mut gui, "Adjust");
    let letters = |gui: &Gui| gui.state().views.collages.dial(Dial::Letters);
    assert!(sees(&gui, "Poster") && !sees(&gui, "Typewriter"));
    click(&mut gui, "Poster");
    settle(&mut gui);
    assert_eq!(letters(&gui), 1.0);
    click(&mut gui, "Sign");
    settle(&mut gui);
    assert_eq!(letters(&gui), 0.0);
}

#[test]
fn a_knob_shows_how_many_wires_there_are() {
    let mut gui = collages(PHONE);
    gui.state_mut().views.collages.choose_design(Kind::Wires);
    settle(&mut gui);
    gui.run_steps(100); // Until the birds have arrived
    let collages = &gui.state().views.collages;
    let (shown, poses) = (collages.dial(Dial::Wires), collages.poses());
    // Nothing moves if somebody chooses the number that is there.
    for (wires, is_same) in [(shown, true), (shown + 1.0, false)] {
        let collages = &mut gui.state_mut().views.collages;
        collages.set_dial(Dial::Wires, wires);
        settle(&mut gui);
        gui.run_steps(100);
        let collages = &gui.state().views.collages;
        assert_eq!(collages.dial(Dial::Wires), wires);
        let both = collages.poses().into_iter().zip(&poses);
        let far = both.map(|((now, _), (before, _))| now.distance(*before));
        let far = far.fold(0.0, f32::max);
        assert_eq!(far < 1.0, is_same, "{wires} wires, {far}");
    }
}

#[test]
fn a_knob_only_has_values_that_suit_the_birds() {
    let mut gui = collages([1280.0, 800.0]);
    gui.state_mut().views.collages.choose_design(Kind::Guide);
    settle(&mut gui);
    let mut chosen = |rows| {
        let collages = &mut gui.state_mut().views.collages;
        collages.set_dial(Dial::Rows, rows);
        settle(&mut gui);
        gui.run_steps(100); // Until the birds have arrived
        let collages = &gui.state().views.collages;
        let mut found = Vec::from_iter(collages.poses().into_iter().map(|(at, _)| at.y as i32));
        found.sort_unstable();
        (collages.dial(Dial::Rows), found)
    };
    let (most, places) = chosen(16.0);
    assert!((2.0..10.0).contains(&most), "{most}");
    assert_eq!(chosen(most), (most, places.clone()));
    let (least, others) = chosen(1.0);
    assert!(least < most && others != places, "{least} to {most}");
}

#[test]
fn a_picture_can_be_behind_the_birds() {
    for size in [PHONE, [1280.0, 800.0]] {
        let mut gui = collages(size);
        let paper = |gui: &Gui| gui.state().views.collages.shown_paper();
        if size == PHONE {
            gui.get_by_role_and_label(egui::Role::Tab, "Paper").click();
        }
        settle(&mut gui);
        // The panel has a few that suit the birds, and the page has all.
        let all = format!("All {}", Scenery::ALL.len());
        gui.get_by_label(&all).click_accesskit();
        settle(&mut gui);
        let mut tiles = gui.get_all_by_label_contains("Sunset: ");
        tiles.next().unwrap().click_accesskit();
        drop(tiles);
        settle(&mut gui);
        click(&mut gui, "Done");
        settle(&mut gui);
        let sunset = Paper::Picture(Scenery::Sunset);
        assert_eq!(paper(&gui), Some(sunset));
        assert!(!sees(&gui, "did not load"));
        // A flower fills the canvas, and the picture comes back after it.
        gui.state_mut().views.collages.choose_design(Kind::Flower);
        settle(&mut gui);
        assert_eq!(paper(&gui), Some(Paper::Auto));
        assert!(!sees(&gui, "Sunset") && sees(&gui, "Suits the birds"));
        gui.state_mut().views.collages.choose_design(Kind::Circle);
        settle(&mut gui);
        assert_eq!(paper(&gui), Some(sunset));
        click(&mut gui, "Undo");
        click(&mut gui, "Undo");
        click(&mut gui, "Undo");
        settle(&mut gui);
        assert_eq!(paper(&gui), Some(Paper::Auto));
    }
}

#[test]
fn backgrounds_that_suit_the_birds_come_first() {
    for size in [PHONE, [1280.0, 800.0]] {
        let mut gui = collages(size);
        let ctx = gui.ctx.clone();
        if size == PHONE {
            gui.get_by_role_and_label(egui::Role::Tab, "Paper").click();
        }
        settle(&mut gui);
        let first = |gui: &Gui| {
            let all = ["Sky", "Woods", "Sea", "River"].into_iter();
            let all = all.filter_map(|name| Some((name, gui.query_by_label(name)?.rect().min)));
            all.min_by_key(|(_, at)| (at.y as i32, at.x as i32))
                .unwrap()
                .0
        };
        // They are from several habitats, and the sky suits all of them.
        assert_eq!(first(&gui), "Sky");
        let photos = gui.state().collection.photos.iter().enumerate();
        let lives_in_forest = |photo: &Photo| {
            let habitat = photo.record.habitat;
            habitat.is_some_and(|habitat| habitat.name == Habitat::Forest)
        };
        let from_forest = photos.filter(|(_, photo)| lives_in_forest(photo));
        let birds = Vec::from_iter(from_forest.map(|(photo, _)| Item::bird(photo, 0)));
        assert!(birds.len() > 2);
        gui.state_mut().apply(Action::Make(Make::Of(birds)), &ctx);
        cut_out(&mut gui);
        settle(&mut gui);
        assert_eq!(first(&gui), "Woods");
    }
}

#[test]
fn a_few_birds_sit_on_a_branch() {
    for size in [PHONE, [1280.0, 800.0]] {
        let mut gui = collages_at(60.0, size);
        let ctx = gui.ctx.clone();
        gui.state_mut().views.collages.choose_design(Kind::Branch);
        rest(&mut gui);
        let plants = |gui: &Gui| gui.state().views.collages.plants().to_vec();
        assert!((2..=4).contains(&birds(&gui).len()));
        assert!([1, 2].contains(&plants(&gui).len()));
        let paper = gui.state().views.collages.shown_paper();
        assert!(matches!(paper, Some(Paper::Picture(_))), "{paper:?}");

        // The others stay where they are when a bird is taken out.
        let before = birds(&gui);
        let at = gui.state().views.collages.a_bird();
        touch(&mut gui, egui::TouchPhase::Start, at);
        touch(&mut gui, egui::TouchPhase::End, at);
        rest(&mut gui);
        assert_sees(&gui, &["Flip", "Done"]);
        click(&mut gui, "Take out");
        rest(&mut gui);
        assert_eq!(moved(&before, &birds(&gui)), 1, "only that one is gone");
        assert_eq!(birds(&gui).len(), before.len() - 1);
        gui.state_mut().apply(Action::Undo, &ctx);
        rest(&mut gui);
        assert_eq!(moved(&before, &birds(&gui)), 0);

        // Two plants can be chosen.
        if size == PHONE {
            gui.get_by_role_and_label(egui::Role::Tab, "Adjust").click();
            step(&mut gui);
        }
        for (name, all) in [
            ("Alder", &["alder"][..]),
            ("Log", &["alder", "log"]),
            ("Ardisia", &["alder", "ardisia"]),
            ("Alder", &["ardisia"]),
        ] {
            // A plant with the same name under Decor comes after it.
            let mut boxes = gui.get_all_by_role_and_label(egui::Role::CheckBox, name);
            boxes.next().unwrap().click_accesskit();
            drop(boxes);
            rest(&mut gui);
            let plants = plants(&gui);
            let names = Vec::from_iter(plants.iter().map(|plant| plant.name()));
            assert_eq!(names, all);
        }
        gui.state_mut().apply(Action::Show(Over::Collage), &ctx);
        let command = file(&mut gui).command;
        for option in ["--layout branch", "bough=ardisia,second=none"] {
            assert!(command.contains(option), "{command}");
        }
    }
}

/// Chooses a decoration in its panel, or on the page with all of them, or takes it away.
fn decorate(gui: &mut Gui, name: &str) {
    let all = format!("All {}", Decoration::ALL.len());
    if gui.query_by_label(&all).is_none() {
        gui.get_by_role_and_label(egui::Role::Tab, "Decor").click();
        step(gui);
    }
    if let Some(tile) = gui.query_by_role_and_label(egui::Role::CheckBox, name) {
        tile.click_accesskit();
        rest(gui);
        return;
    }
    gui.get_by_label(&all).click_accesskit();
    gui.run_steps(5);
    let is_it = |tile: &egui_kittest::Node<'_>| {
        let label = tile.accesskit_node().label().unwrap_or_default();
        label.split(": ").next() == Some(name)
    };
    let mut tiles = gui.get_all_by_role(egui::Role::CheckBox);
    tiles.find(is_it).unwrap().click_accesskit();
    drop(tiles);
    rest(gui);
    click(gui, "Done");
    rest(gui);
}

#[test]
fn decorations_move_like_birds_and_the_birds_stay() {
    use egui::TouchPhase::{End, Move, Start};
    for size in [PHONE, [1280.0, 800.0]] {
        let mut gui = collages_at(60.0, size);
        rest(&mut gui);
        let (ctx, before) = (gui.ctx.clone(), birds(&gui));
        let count = gui.state().views.collages.birds();
        let there = |gui: &Gui| gui.state().views.collages.decorations();
        for (k, what) in [Decoration::Moon, Decoration::Fern].into_iter().enumerate() {
            decorate(&mut gui, if k == 0 { "Moon" } else { "Fern" });
            assert_eq!(there(&gui).len(), k + 1);
            assert_eq!(birds(&gui).len(), before.len() + k + 1);
            // One from the panel is held at once. One from the page with all of them has to be touched.
            if !sees(&gui, "Take out") {
                let at = gui.state().views.collages.a_point_of_decoration(what);
                touch(&mut gui, Start, at);
                touch(&mut gui, End, at);
                rest(&mut gui);
            }
            assert_sees(&gui, &["Take out", "Flip", "Done"]);
        }
        assert_eq!(moved(&before, &birds(&gui)), 0);
        assert_eq!(gui.state().views.collages.birds(), count);

        // The fern is held. The birds and the moon stay when it is moved.
        let all = birds(&gui);
        let at = gui
            .state()
            .views
            .collages
            .a_point_of_decoration(Decoration::Fern);
        let first = there(&gui)[1].1;
        let by = inward(&gui, at, [30.0, 60.0]);
        let to = |part: f32| [0, 1].map(|k| at[k] + part * by[k]);
        touch(&mut gui, Start, at);
        for k in 1..=20 {
            touch(&mut gui, Move, to(k as f32 / 20.0));
            gui.step();
        }
        touch(&mut gui, End, to(1.0));
        rest(&mut gui);
        assert_eq!(moved(&all, &birds(&gui)), 1);
        let last = there(&gui)[1].1;
        let off = [0, 1].map(|k| last[k] - first[k] - by[k]);
        assert!(off[0].hypot(off[1]) < 12.0, "{off:?}");
        click(&mut gui, "Flip");
        rest(&mut gui);
        assert_eq!(moved(&all, &birds(&gui)), 1);
        for _ in 0..2 {
            gui.state_mut().apply(Action::Undo, &ctx);
        }
        rest(&mut gui);
        assert_eq!(moved(&all, &birds(&gui)), 0);

        // The moon stays where it is without the fern, and the other way round.
        decorate(&mut gui, "Fern");
        assert_eq!(moved(&birds(&gui), &all), 0);
        assert_eq!(there(&gui).len(), 1);
        gui.state_mut().apply(Action::Undo, &ctx);
        rest(&mut gui);
        let moon = gui
            .state()
            .views
            .collages
            .a_point_of_decoration(Decoration::Moon);
        touch(&mut gui, Start, moon);
        touch(&mut gui, End, moon);
        click(&mut gui, "Take out");
        rest(&mut gui);
        assert_eq!(moved(&birds(&gui), &all), 0);
        assert_eq!(there(&gui).len(), 1);
        assert_eq!(gui.state().views.collages.birds(), count);

        // A pattern has none, and they come back after it.
        gui.state_mut().views.collages.choose_design(Kind::Rosette);
        rest(&mut gui);
        assert!(there(&gui).is_empty() && !sees(&gui, "Moon"));
        gui.state_mut().views.collages.choose_design(Kind::Page);
        rest(&mut gui);
        assert_eq!(there(&gui).len(), 1);
        if size != PHONE {
            continue;
        }
        gui.state_mut().apply(Action::Show(Over::Collage), &ctx);
        let offer = file(&mut gui);
        assert!(
            offer.command.contains("--decorations fern"),
            "{}",
            offer.command
        );
    }
}

#[test]
fn beaker_chooses_decorations_and_then_others() {
    for size in [PHONE, [1280.0, 800.0]] {
        let mut gui = collages_at(60.0, size);
        rest(&mut gui);
        decorate(&mut gui, "Moon");
        let (ctx, before) = (gui.ctx.clone(), birds(&gui));
        let there = |gui: &Gui| gui.state().views.collages.decorations();
        let moon = there(&gui);
        let mut sets = vec![];
        for _ in 0..4 {
            gui.get_by_label("Decorate for me").click_accesskit();
            rest(&mut gui);
            let now = there(&gui);
            // The moon is the person's, and nothing that was there moves.
            assert!(now.len() > 1 && now[0] == moon[0], "{now:?}");
            assert_eq!(moved(&before, &birds(&gui)), 0);
            assert!(sets.last() != Some(&now), "{now:?}");
            // The panel shows those that are in the picture.
            let boxes = gui.get_all_by_role(egui::Role::CheckBox);
            let is_on = |node: &egui_kittest::Node<'_>| {
                node.accesskit_node().toggled() == Some(egui::accesskit::Toggled::True)
            };
            assert_eq!(boxes.filter(is_on).count(), now.len());
            sets.push(now);
        }
        while sets.pop().is_some() {
            gui.state_mut().apply(Action::Undo, &ctx);
            rest(&mut gui);
            assert_eq!(there(&gui), *sets.last().unwrap_or(&moon));
        }
        // Shuffle only changes those that beaker chose.
        let touch = |gui: &mut Gui, name: &str| {
            gui.get_by_label(name).click_accesskit();
            rest(gui);
            Vec::from_iter(there(gui).into_iter().map(|(what, _)| what))
        };
        assert_eq!(touch(&mut gui, "Shuffle"), [Decoration::Moon]);
        let chosen = touch(&mut gui, "Decorate for me");
        let others = touch(&mut gui, "Shuffle");
        assert!(others.len() > 1 && others[0] == Decoration::Moon);
        assert!(!others[1..].iter().any(|one| chosen.contains(one)));
        gui.state_mut().apply(Action::Undo, &ctx);
        rest(&mut gui);
        let back = Vec::from_iter(there(&gui).into_iter().map(|(what, _)| what));
        assert_eq!(back, chosen);
    }
}

#[test]
fn decorations_wait_until_the_birds_have_their_places() {
    let (mut gui, records) = analyzing_at([390.0, 664.0]);
    send(&mut gui, (0..4).map(|photo| found_in(&records, photo)));
    let before = wait_for_birds(&mut gui);
    gui.get_by_role_and_label(egui::Role::Tab, "Decor").click();
    step(&mut gui);
    let mut tiles = gui.get_all_by_role(egui::Role::CheckBox);
    tiles.next().unwrap().click_accesskit();
    drop(tiles);
    assert_eq!(moved(&before, &wait_for_birds(&mut gui)), 0);
    let there = |gui: &Gui| gui.state().views.collages.decorations();
    assert!(there(&gui).is_empty());
    assert_sees(&gui, &["The decorations come when"]);
    gui.get_by_label("Decorate for me").click_accesskit();
    send(&mut gui, (4..25).map(|photo| found_in(&records, photo)));
    send(&mut gui, [News::Ended(Ok(()))]);
    rest(&mut gui);
    assert!(there(&gui).len() > 1);
    assert_eq!(gui.state().views.collages.birds(), 20);
    assert!(!sees(&gui, "The decorations come when"));
}

/// The birds come first, then the design with its knobs, and the print with its own.
#[test]
fn the_knobs_are_where_their_choice_is() {
    for size in [[390.0, 664.0], [664.0, 390.0], [1280.0, 800.0]] {
        let mut gui = collages(size);
        let tabs = gui.query_all_by_role(egui::Role::Tab);
        let tabs = Vec::from_iter(tabs.filter_map(|tab| tab.accesskit_node().label()));
        let is_desk = size[0] > 1000.0;
        if !is_desk {
            // After the five places
            let names = [
                "Birds", "Design", "Adjust", "Title", "Paper", "Decor", "Print", "Format",
            ];
            assert_eq!(tabs[5..], names);
            assert_sees(&gui, &["Side by side", "Circle"]);
            open_tab(&mut gui, "Print");
        }
        assert!(!sees(&gui, "Coarse"));
        // On a computer, one has to scroll to it.
        gui.get_by_label("Dots").click_accesskit();
        settle(&mut gui);
        let print = gui.get_by_label("Dots").rect();
        for knob in ["Coarse", "Inks"] {
            let knob = gui.get_by_label_contains(knob).rect();
            let is_in_sight = knob.right() <= size[0] && knob.bottom() <= size[1];
            assert!(is_in_sight || is_desk, "{knob}");
            assert!(knob.intersect(print).is_negative(), "{knob} {print}");
        }
        if !is_desk {
            open_tab(&mut gui, "Adjust");
            assert_sees(&gui, &["Space"]);
            assert!(!sees(&gui, "Coarse"));
        }
    }
}

/// A finger that slides over them turns one, so it could not get to those beyond the edge.
#[test]
fn all_knobs_fit_on_a_phone() {
    let mut gui = collages(PHONE);
    click(&mut gui, "Adjust");
    for (kind, looks, pages) in [
        // Where the birds look can be chosen first, and then how far they turn for that.
        (Kind::Page, None, &[1, 3][..]),
        (Kind::Mosaic, None, &[3]),
        // There is more than fits beside each other, also because a switch is wide.
        (Kind::Star, None, &[2, 2]),
        (Kind::Star, Some("To the middle"), &[3, 2]),
        (Kind::Circle, None, &[2, 2]),
        (Kind::Circle, Some("To the middle"), &[3, 2]),
        (Kind::Guide, None, &[2, 2]),
        (Kind::Wires, None, &[2, 2]),
        (Kind::Branch, None, &[2, 2]),
        (Kind::Puzzle, None, &[4, 2]),
        (Kind::Rosette, None, &[4, 2]),
    ] {
        gui.state_mut().views.collages.choose_design(kind);
        settle(&mut gui);
        if let Some(looks) = looks {
            gui.get_by_label(looks).click_accesskit();
            settle(&mut gui);
            click(&mut gui, "Back");
        }
        for (page, count) in pages.iter().enumerate() {
            if page > 0 {
                click(&mut gui, "More");
            }
            for width in [360.0, 375.0, 390.0, 430.0] {
                gui.set_size(egui::vec2(width, 740.0));
                gui.run_steps(5);
                let knobs = gui.get_all_by_role(egui::Role::Slider);
                let knobs = Vec::from_iter(knobs.map(|knob| knob.rect()));
                assert_eq!(knobs.len(), *count, "{kind:?} {page}");
                for (k, knob) in knobs.iter().enumerate() {
                    assert!(
                        knob.left() > 0.0 && knob.right() < width,
                        "{width} {knobs:?}"
                    );
                    assert!(k == 0 || knob.left() > knobs[k - 1].right());
                }
            }
        }
        assert!(!sees(&gui, "More"), "{kind:?}");
    }
    let paired = |gui: &Gui| gui.state().views.collages.dial(Dial::Facing);
    click(&mut gui, "Bill to bill");
    settle(&mut gui);
    assert_eq!(paired(&gui), 1.0);
    click(&mut gui, "Bill to bill");
    click(&mut gui, "Back");
    assert_eq!(paired(&gui), 0.0);
    assert_sees(&gui, &["Rings: 3"]);
}

/// Switches and the button for more are in a line below the knobs, which begins where the chips below it do.
#[test]
fn knobs_are_in_columns_on_a_computer() {
    let mut gui = collages([1440.0, 900.0]);
    for kind in [
        Kind::Silhouette,
        Kind::Circle,
        Kind::Branch,
        Kind::Puzzle,
        Kind::Rosette,
    ] {
        gui.state_mut().views.collages.choose_design(kind);
        settle(&mut gui);
        if kind == Kind::Circle {
            // It has a knob for how far they turn then.
            gui.get_by_label("To the middle").click_accesskit();
            settle(&mut gui);
        }
        if kind != Kind::Silhouette && sees(&gui, "More") {
            click(&mut gui, "More");
        }
        let all = gui.state().views.collages.knobs().into_iter();
        let (switches, knobs) = all.partition::<Vec<_>, _>(|one| one.is_switch());
        let painter = gui.ctx.layer_painter(egui::LayerId::background());
        let mut found = Vec::new();
        for knob in knobs {
            let title = knob.title(kind);
            let is_it = |node: &egui_kittest::Node<'_>| {
                let label = node.accesskit_node().label().unwrap_or_default();
                label.starts_with(&format!("{title}: "))
            };
            let mut nodes = gui.get_all_by_role(egui::Role::Slider).filter(is_it);
            let Some(rect) = nodes.next().map(|node| node.rect()) else {
                continue; // It is chosen from pictures
            };
            let font = crate::style::sans(crate::style::BODY - 1.0);
            let wide = painter.layout_no_wrap(title.into(), font, egui::Color32::BLACK);
            assert!(wide.size().x <= rect.width(), "{title}: {rect}");
            found.push(rect);
        }
        assert!(found.len() > 1, "{kind:?}");
        for (k, rect) in found.iter().enumerate() {
            let above = found[k % 3];
            assert!(
                (rect.left() - above.left()).abs() < 0.5,
                "{kind:?} {found:?}"
            );
            assert!(k < 3 || rect.top() >= above.bottom(), "{kind:?} {found:?}");
        }
        let low = found.iter().map(|rect| rect.bottom()).fold(0.0, f32::max);
        let switch = switches.first().map(|switch| switch.title(kind));
        if let Some(switch) = switch.or(sees(&gui, "More").then_some("More")) {
            let switch = gui.get_by_label(switch).rect();
            assert!(switch.top() > low, "{kind:?}: {switch}");
            assert!((switch.left() - found[0].left()).abs() < 1.0, "{switch}");
        }
        if kind.pattern().is_none() {
            let chip = gui.get_by_label("As in the photo").rect();
            assert!((chip.left() - found[0].left()).abs() < 1.0, "{chip}");
            let heading = gui.get_by_label("Birds look").rect();
            assert!(heading.top() > low && heading.bottom() < chip.top());
        }
    }
}

/// The symmetry is chosen from pictures of the same piece of the photo.
#[test]
fn a_symmetry_keeps_the_piece() {
    let mut gui = flower([1440.0, 900.0]);
    gui.state_mut()
        .views
        .collages
        .choose_design(Kind::Kaleidoscope);
    settle(&mut gui);
    let piece = |gui: &Gui| {
        gui.state()
            .views
            .collages
            .piece()
            .expect("there is a piece")
    };
    let first = piece(&gui);
    let (name, way) = match first.way {
        Way::P4 => ("Pinwheel", Way::P6),
        _ => ("Windmill", Way::P4),
    };
    for _ in 0..2 {
        // It can be below the edge.
        gui.get_by_label(name).click_accesskit();
        settle(&mut gui);
        assert_eq!(piece(&gui), Kaleidoscope { way, ..first });
        gui.get_by_label(name).click_accesskit();
        settle(&mut gui);
        assert_eq!(piece(&gui), first);
    }
    // A piece that somebody has moved has no other symmetry without that choice, either.
    gui.get_by_label(name).click_accesskit();
    settle(&mut gui);
    gui.get_by_label("The piece of the photo that is repeated")
        .focus();
    step(&mut gui);
    press(&mut gui, Key::ArrowRight);
    settle(&mut gui);
    assert!(piece(&gui).at != first.at && piece(&gui).way == way);
    gui.get_by_label(name).click_accesskit();
    settle(&mut gui);
    assert_eq!(piece(&gui).way, first.way);
}

/// Also if one has to scroll to it.
fn open_tab(gui: &mut Gui, name: &str) {
    gui.get_by_role_and_label(egui::Role::Tab, name)
        .click_accesskit();
    gui.run_steps(8);
}

#[test]
fn a_print_stays_while_its_title_changes() {
    let mut gui = collages([390.0, 664.0]);
    open_tab(&mut gui, "Print");
    click(&mut gui, "Dots");
    settle(&mut gui);
    let has_print = |gui: &Gui| gui.state().views.collages.has_print();
    assert!(has_print(&gui));
    click(&mut gui, "Title");
    click(&mut gui, "Add a title");
    cover(&mut gui, 334.0);
    gui.event(Event::Text("heron".into()));
    for _ in 0..3000 {
        std::thread::sleep(std::time::Duration::from_millis(10));
        gui.step();
        assert!(has_print(&gui), "the photos of the birds came back");
        let collages = &gui.state().views.collages;
        if collages.shown_title() == "heron" && collages.is_done() {
            return;
        }
    }
    panic!("{}", gui.state().views.collages.state());
}

#[test]
fn a_sheet_with_a_text_field_stays_where_it_is_above_a_keyboard() {
    let mut gui = analyzed_at(PHONE);
    let ctx = gui.ctx.clone();
    gui.state_mut().apply(Action::Show(Over::Find), &ctx);
    gui.run_steps(8);
    let field = |gui: &Gui, name: &str| gui.get_by_label(name).rect();
    let name = "A species, a family or a file";
    let before = field(&gui, name);
    click(&mut gui, name);
    cover(&mut gui, 340.0);
    assert_eq!(field(&gui, name), before);
    cover(&mut gui, 0.0);
    // The place of the photos is far down in the settings.
    gui.state_mut().apply(Action::Show(Over::Settings), &ctx);
    gui.run_steps(8);
    let name = "Latitude, longitude";
    click(&mut gui, name);
    cover(&mut gui, 340.0);
    let place = field(&gui, name);
    assert!(
        place.top() > 100.0 && place.bottom() < PHONE[1] - 340.0,
        "{place}"
    );
}
