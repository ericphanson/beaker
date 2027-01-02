//! Runs the beaker binary with the real models on the example photos.

use std::collections::BTreeSet;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::LazyLock;

use beaker::animation::scene::Stage;
use beaker::collage::backdrop::Scenery;
use beaker::models::{default_model, locate, Choice, Role};
use beaker::outputs::Outputs;
use beaker::photo::Source;
use beaker::sidecar;
use beaker::watch::Watch;
use image::GenericImageView;
use serde_json::{json, Value};
use tempfile::TempDir;

/// A temporary directory with copies of the example photos, which is the current directory of the runs.
struct Folder(TempDir);

impl Folder {
    fn new() -> Self {
        Self(tempfile::tempdir().unwrap())
    }

    fn with(photos: &[(&str, &str)]) -> Self {
        let folder = Self::new();
        for (example, name) in photos {
            let to = folder.path(name);
            fs::create_dir_all(to.parent().unwrap()).unwrap();
            fs::copy(Path::new("..").join(example), to).unwrap();
        }
        folder
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.path().join(name)
    }

    fn command(&self, arguments: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_beaker"));
        command
            .args(arguments)
            .args(["--threads", "2"])
            .env_remove("RUST_LOG")
            .current_dir(&self.0);
        command
    }

    fn beaker(&self, arguments: &[&str]) -> Output {
        self.command(arguments).output().unwrap()
    }

    /// Runs beaker with `--json`, checks that it succeeds and that docs/guide/json.md describes each field of a photo, and
    /// returns its output.
    fn json(&self, arguments: &[&str]) -> Vec<Value> {
        let output = self.beaker(&[arguments, &["--json"]].concat());
        assert!(output.status.success(), "{}", errors(&output));
        let lines = lines(&output);
        let mut printed = BTreeSet::new();
        for record in lines.iter().filter(|line| line["photo"].is_string()) {
            fields_of(record, "", &mut printed);
        }
        for field in printed {
            let is_known = is_documented(&field);
            assert!(is_known, "docs/guide/json.md does not say what {field} is");
        }
        lines
    }

    /// Analyzes the photos and saves the records, for tests that make many pictures of the same birds. With them as the input,
    /// beaker only has to cut out the birds, so a run takes about half the time.
    fn analyzed(&self, photos: &[&str]) -> &'static str {
        let found = self.beaker(&[&["detect", "--joints", "--json"], photos].concat());
        let named = fed(self, &["identify", "--json"], &found.stdout);
        assert!(named.status.success(), "{}", errors(&named));
        fs::write(self.path("birds.jsonl"), named.stdout).unwrap();
        "birds.jsonl"
    }

    /// Finds the birds and saves the records, for tests that are about what comes after the detector.
    fn found(&self, photos: &[&str]) -> &'static str {
        let found = self.beaker(&[&["detect", "--json"], photos].concat());
        assert!(found.status.success(), "{}", errors(&found));
        fs::write(self.path("found.jsonl"), found.stdout).unwrap();
        "found.jsonl"
    }

    fn files(&self) -> Vec<String> {
        fn walk(folder: &Path, root: &Path, names: &mut Vec<String>) {
            for entry in fs::read_dir(folder).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    walk(&path, root, names);
                } else {
                    let name = path.strip_prefix(root).unwrap().to_str().unwrap();
                    names.push(name.replace('\\', "/"));
                }
            }
        }
        let mut names = Vec::new();
        walk(self.0.path(), self.0.path(), &mut names);
        names.sort();
        names
    }
}

fn lines(output: &Output) -> Vec<Value> {
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

/// The paths of all fields in `value`, such as `.birds[].bbox.x1`.
fn fields_of(value: &Value, path: &str, all: &mut BTreeSet<String>) {
    match value {
        Value::Object(fields) => {
            for (name, value) in fields {
                fields_of(value, &format!("{path}.{name}"), all);
            }
        }
        Value::Array(items) => {
            for item in items {
                fields_of(item, &format!("{path}[]"), all);
            }
        }
        _ => drop(all.insert(path.to_string())),
    }
}

fn is_documented(field: &str) -> bool {
    static PAGE: LazyLock<String> =
        LazyLock::new(|| fs::read_to_string("../docs/guide/json.md").unwrap());
    // The names in the first column, and what is said about them.
    let rows = PAGE.lines();
    let mut rows = rows.filter_map(|line| line.strip_prefix("| `")?.split_once(" | "));
    rows.any(|(names, about)| {
        names.split(", ").any(|name| {
            let name = format!(".{}", name.trim_matches('`'));
            // A field of a field need only be mentioned.
            field.strip_prefix(&name).is_some_and(|inner| {
                let first = inner.split(['.', '[']).nth(1);
                first.is_none_or(|first| about.contains(&format!("`{first}`")))
            })
        })
    })
}

fn errors(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

const ONE: &str = "example.jpg";

/// A record with a box around the bird that was drawn by hand.
const EYELESS: &str =
    r#"{"photo":"a.jpg","birds":[{"bbox":{"x1":358,"y1":379,"x2":1010,"y2":777}}]}"#;

/// Saves an image that shows the photo with one bird twice, side by side.
fn save_two_birds(to: &Path) {
    let one = image::open(Path::new("..").join(ONE)).unwrap().to_rgb8();
    let mut two = image::RgbImage::new(one.width() * 2, one.height());
    for k in 0..2 {
        image::imageops::replace(&mut two, &one, i64::from(k * one.width()), 0);
    }
    fs::create_dir_all(to.parent().unwrap()).unwrap();
    two.save(to).unwrap();
}

#[test]
fn detect_finds_a_bird_and_its_parts() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    let found = folder.json(&["detect", "a.jpg"]);
    let photo = &found[0];
    let birds = photo["birds"].as_array().unwrap();
    assert_eq!(birds.len(), 1);
    let bird = &birds[0];
    assert!(bird["confidence"].as_f64().unwrap() > 0.6);
    let inside = |inner: &Value, outer: &Value| {
        let n = |v: &Value, key| v["bbox"][key].as_f64().unwrap();
        let (x, y) = (
            (n(inner, "x1") + n(inner, "x2")) / 2.0,
            (n(inner, "y1") + n(inner, "y2")) / 2.0,
        );
        x > n(outer, "x1") && x < n(outer, "x2") && y > n(outer, "y1") && y < n(outer, "y2")
    };
    assert!(inside(&bird["head"], bird));
    assert!(inside(&bird["beak"], bird));
    assert!(inside(&bird["eyes"][0], &bird["head"]));
    assert_eq!(bird["sharpness"]["part"], "head");
    assert_eq!(folder.files(), ["a.jpg"], "detect does not save any files");
}

#[test]
fn detect_finds_joints_on_request() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    let plain = folder.json(&["detect", "a.jpg"]).remove(0);
    assert!(plain["birds"][0].get("joints").is_none());
    let mut found = folder.json(&["detect", "a.jpg", "--joints"]).remove(0);
    let joints = found["birds"][0]["joints"].take();
    let (bill, beak) = (&joints["bill"]["at"], &plain["birds"][0]["beak"]["bbox"]);
    for (side, low, high) in [("x", "x1", "x2"), ("y", "y1", "y2")] {
        let [at, low, high] = [&bill[side], &beak[low], &beak[high]].map(|n| n.as_f64().unwrap());
        assert!((low - 20.0..high + 20.0).contains(&at), "{joints}");
    }
    assert!(joints["legs"][0][2]["sure"].as_f64().unwrap() > 0.5);
    // Everything else stays the same
    let birds = found["birds"][0].as_object_mut().unwrap();
    birds.remove("joints");
    assert_eq!(found["birds"], plain["birds"]);
    // Nothing else shows them.
    let output = folder.beaker(&["detect", "a.jpg", "--joints"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(errors(&output).contains("--json"), "{}", errors(&output));
}

#[test]
fn crops_are_square_and_each_bird_has_its_own() {
    let folder = Folder::new();
    save_two_birds(&folder.path("two.jpg"));
    let output = folder.beaker(&["crop", "two.jpg", "--part=head"]);
    assert!(output.status.success(), "{}", errors(&output));
    let line = String::from_utf8_lossy(&output.stdout).into_owned();
    assert!(line.starts_with("two.jpg: 2 birds"), "{line}");
    assert!(line.ends_with(", saved 2 crops\n"), "{line}");
    folder.json(&["boxes", "two.jpg"]);
    assert_eq!(
        folder.files(),
        [
            "two.jpg",
            "two_boxes.jpg",
            "two_crop-head-01.jpg",
            "two_crop-head-02.jpg"
        ]
    );
    let (width, height) = image::open(folder.path("two_crop-head-01.jpg"))
        .unwrap()
        .dimensions();
    assert_eq!(width, height);
}

#[test]
fn a_broken_photo_does_not_spoil_the_others() {
    let folder = Folder::with(&[(ONE, "a.jpg"), (ONE, "c.jpg")]);
    let whole = fs::read(folder.path("a.jpg")).unwrap();
    fs::write(folder.path("b.jpg"), &whole[..1000]).unwrap();
    for (extra, code) in [(&["--json"][..], 1), (&["--json", "--permissive"][..], 0)] {
        let output = folder.beaker(&[&["detect", ".", "missing.jpg"][..], extra].concat());
        assert_eq!(output.status.code(), Some(code));
        let told = lines(&output);
        let failed: Vec<bool> = told.iter().map(|t| t.get("error").is_some()).collect();
        assert_eq!(failed, [true, false, true, false], "{told:?}");
        assert!(told[1]["birds"][0]["sharpness"]["blur"].is_number());
        assert!(errors(&output).contains("b.jpg"));
    }
    fs::write(folder.path("c.jpg"), "").unwrap();
    let output = folder.beaker(&["detect", "b.jpg", "c.jpg", "--permissive"]);
    assert_eq!(output.status.code(), Some(1), "every photo failed");
    let told = errors(&output);
    assert!(told.ends_with("2 of 2 photos failed\n"), "{told}");
    assert!(!told.contains("0 birds"), "{told}");
}

#[test]
fn a_second_run_does_not_use_the_results_of_the_first() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    save_two_birds(&folder.path("sub/a.jpg"));
    let run = || {
        folder.json(&["crop", ".", "-r", "--part=all"]);
        folder.json(&["boxes", ".", "-r"]);
        folder.files()
    };
    let first = run();
    assert!(
        first.contains(&"sub/a_crop-bird-01.jpg".to_string()),
        "{first:?}"
    );
    assert_eq!(run(), first);
}

#[test]
fn all_photos_are_processed_even_if_stdout_is_closed() {
    let folder = Folder::with(&[(ONE, "a.jpg"), (ONE, "b.jpg"), (ONE, "c.jpg")]);
    let unread = |arguments: &[&str]| {
        let mut command = folder.command(arguments);
        let mut run = command.stdout(Stdio::piped()).spawn().unwrap();
        drop(run.stdout.take());
        run.wait().unwrap().code()
    };
    let keep = ["--keep=3", "--xmp", "--output=best", "--sheet=sheet.html"];
    assert_eq!(unread(&[&["cull", "."], &keep[..]].concat()), Some(0));
    let sheet = fs::read_to_string(folder.path("sheet.html")).unwrap();
    assert_eq!(sheet.matches("<figure>").count(), 3);
    let crop = ["crop", "--part=head", "a.jpg", "b.jpg", "c.jpg", "no.jpg"];
    assert_eq!(unread(&crop), Some(1), "one of the photos does not exist");
    for name in ["a", "b", "c"] {
        for file in ["best/NAME.jpg", "NAME.xmp", "NAME_crop-head.jpg"] {
            assert!(folder.path(&file.replace("NAME", name)).exists(), "{name}");
        }
    }
}

#[test]
fn a_photo_is_never_overwritten() {
    let folder = Folder::with(&[("example-no-bg.png", "bird_cutout.png")]);
    let before = fs::read(folder.path("bird_cutout.png")).unwrap();
    let output = folder.beaker(&["cutout", "bird_cutout.png"]);
    assert!(output.status.success(), "{}", errors(&output));
    assert_eq!(fs::read(folder.path("bird_cutout.png")).unwrap(), before);
    assert_eq!(folder.files().len(), 2);
}

#[test]
fn files_that_beaker_did_not_create_are_kept_with_one_warning() {
    let folder = Folder::with(&[
        (ONE, "a.jpg"),
        (ONE, "b.jpg"),
        ("example-2-birds.jpg", "a_crop-head.jpg"),
        ("example-2-birds.jpg", "b_crop-head.jpg"),
        ("example-no-bg.png", "a_cutout.png"),
    ]);
    let before = folder.files().into_iter().filter(|name| name != "a.jpg");
    let before: Vec<_> = before
        .map(|name| (fs::read(folder.path(&name)).unwrap(), name))
        .collect();
    for command in [
        &["crop", "--part=head", "a.jpg", "b.jpg"][..],
        &["cutout", "a.jpg"],
    ] {
        let output = folder.beaker(command);
        assert!(output.status.success(), "{}", errors(&output));
        let told = errors(&output);
        assert_eq!(told.matches("Not overwriting ").count(), 1, "{told}");
    }
    for (bytes, name) in &before {
        assert!(fs::read(folder.path(name)).unwrap() == *bytes, "{name}");
    }
    let after = folder.files();
    for name in ["a.jpg_crop-head.jpg", "a.jpg_cutout.png"] {
        assert!(after.contains(&name.to_string()), "{after:?}");
    }
    // The next run replaces its own files.
    folder.json(&["crop", "--part=head", "a.jpg", "b.jpg"]);
    assert_eq!(folder.files(), after);
}

#[test]
fn results_that_were_edited_stay() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    let found = folder.found(&["a.jpg"]);
    let make = || {
        folder.json(&["crop", "--part=head", found]);
        folder.beaker(&["cull", "--xmp", found]);
        folder.beaker(&["cull", "--sheet=sheet.html", found]);
        folder.files()
    };
    let first = make();
    assert_eq!(make(), first, "nothing was edited yet");
    // These changes keep the mark of beaker, as some editors do.
    let mut edited = Vec::new();
    for name in first
        .iter()
        .filter(|name| !["a.jpg", found].contains(&name.as_str()))
    {
        let mut bytes = fs::read(folder.path(name)).unwrap();
        let near_the_end = bytes.len() - 40;
        bytes[near_the_end] ^= 1;
        fs::write(folder.path(name), &bytes).unwrap();
        edited.push((name, bytes));
    }
    assert_eq!(edited.len(), 3, "{first:?}");
    let second = make();
    for (name, bytes) in edited {
        assert!(fs::read(folder.path(name)).unwrap() == bytes, "{name}");
    }
    assert!(second.contains(&"a.jpg_crop-head.jpg".to_string()));
}

#[test]
fn photos_with_the_same_name_and_directory_name_keep_their_results_in_an_output_directory() {
    let folder = Folder::with(&[
        (ONE, "card1/100/a.jpg"),
        ("example-2-birds.jpg", "card2/100/a.jpg"),
    ]);
    let run = |day: &str| folder.json(&["boxes", "-o", "out", day]);
    run("card1/100");
    run("card2/100");
    assert_eq!(fs::read_dir(folder.path("out")).unwrap().count(), 2);
    // Another card in the same location, on which the numbering starts again.
    for time in ["2026:05:01 06:00:00", "2026:06:01 06:00:00"] {
        let photo = with_time(&fs::read(Path::new("..").join(ONE)).unwrap(), time);
        fs::write(folder.path("card1/100/a.jpg"), photo).unwrap();
        for _ in 0..2 {
            run("card1/100");
        }
    }
    assert_eq!(fs::read_dir(folder.path("out")).unwrap().count(), 4);
}

#[test]
fn images_created_by_beaker_are_skipped_if_the_shell_expands_a_pattern() {
    let folder = Folder::with(&[(ONE, "photos/a.jpg")]);
    let run = |names: &[String]| {
        let names = names.iter().map(String::as_str);
        let options = ["crop", "--part=head,bird"];
        let output = folder.beaker(&options.into_iter().chain(names).collect::<Vec<_>>());
        assert!(output.status.success(), "{}", errors(&output));
        (folder.files(), errors(&output))
    };
    let (first, told) = run(&folder.files());
    assert_eq!(first.len(), 3);
    assert!(!told.contains("Skipped"), "{told}");
    let (second, told) = run(&first);
    assert_eq!(second, first);
    assert!(
        told.contains("Skipped 2 images created by beaker (to process one, pass it without the original photo)"),
        "{told}"
    );
    // Without the original photo, the crop is processed like any other photo.
    let (third, _) = run(&["photos/a_crop-bird.jpg".to_string()]);
    assert!(third.len() > first.len());
}

#[test]
fn images_created_by_beaker_in_another_directory_are_skipped() {
    let folder = Folder::with(&[(ONE, "photos/a.jpg")]);
    folder.json(&["crop", "--part=head", "-o", "crops", "photos"]);
    assert_eq!(folder.json(&["crop", "--part=head", "-r", "."]).len(), 1);
    let files = [
        "crops/a_crop-head.jpg",
        "photos/a.jpg",
        "photos/a_crop-head.jpg",
    ];
    assert_eq!(folder.files(), files);
}

#[test]
fn photos_that_differ_in_extension_never_share_a_file_even_in_different_runs() {
    let folder = Folder::with(&[(ONE, "a.jpg"), ("example-2-birds.jpg", "a.jpeg")]);
    folder.json(&["crop", "--part=head", "a.jpg"]);
    folder.json(&["cutout", "a.jpeg"]);
    folder.json(&["boxes", "a.jpg", "a.jpeg"]);
    let files = [
        "a.jpeg",
        "a.jpeg_boxes.jpg",
        "a.jpeg_cutout.png",
        "a.jpg",
        "a.jpg_boxes.jpg",
        "a.jpg_crop-head.jpg",
    ];
    assert_eq!(folder.files(), files);
}

#[test]
fn an_output_folder_used_twice_keeps_the_results_of_both_runs() {
    let folder = Folder::with(&[(ONE, "d1/a.jpg"), ("example-2-birds.jpg", "d2/a.jpg")]);
    for day in ["d1", "d2"] {
        let run = ["boxes", "-o", "out", day];
        folder.json(&run);
        folder.json(&run);
    }
    let files = [
        "d1/a.jpg",
        "d2/a.jpg",
        "out/a.jpg_boxes.jpg",
        "out/a_boxes.jpg",
    ];
    assert_eq!(folder.files(), files);
}

#[test]
fn missing_photos_are_reported_before_a_model_is_loaded() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    for command in ["detect", "cutout", "quality", "cull", "identify"] {
        for photos in [&["nope.jpg"][..], &["a.jpg", "nope.jpg"]] {
            let arguments = [&[command, "--json", "--model-path=none.onnx"][..], photos].concat();
            let output = folder.beaker(&arguments);
            assert_eq!(output.status.code(), Some(1));
            let told = errors(&output);
            assert!(told.starts_with("error: nope.jpg: no such file"), "{told}");
            assert_eq!(told.contains("none.onnx"), photos.len() > 1, "{told}");
            assert_eq!(lines(&output)[0]["photo"], "nope.jpg");
        }
    }
}

#[test]
fn unsupported_files_are_reported_once() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    for name in ["b.HEIC", "c.HEIC", "a.HEIC", "d.avif"] {
        fs::write(folder.path(name), "").unwrap();
    }
    let output = folder.beaker(&["quality", "."]);
    assert!(output.status.success());
    let told = errors(&output);
    assert_eq!(told.lines().count(), 1, "{told}");
    assert!(told.contains("Skipped 3 AVIF/HEIC files that beaker cannot read"));
    assert!(told.contains("export them as JPEG"), "{told}");
}

#[test]
fn images_created_from_a_photo_keep_its_metadata() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    let photo = with_time(
        &fs::read(folder.path("a.jpg")).unwrap(),
        "2026:05:01 06:00:00",
    );
    fs::write(folder.path("a.jpg"), photo).unwrap();
    folder.json(&["crop", "--part=head", "a.jpg"]);
    folder.json(&["boxes", "a.jpg"]);
    folder.json(&["cutout", "a.jpg"]);
    folder.json(&["cutout", "--background=white", "a.jpg"]);
    let results = [
        "a_boxes.jpg",
        "a_crop-head.jpg",
        "a_cutout.jpg",
        "a_cutout.png",
    ];
    for name in results {
        let report = &folder.json(&["quality", name])[0];
        assert_eq!(report["taken"], "2026-05-01T06:00:00", "{name}");
    }
    // The images have the same capture time, but are not counted as other shots of the series.
    assert_eq!(folder.json(&["cull", "."]).len(), 1);
}

#[cfg(unix)]
#[test]
fn a_name_with_a_line_break_gives_one_line() {
    let folder = Folder::with(&[(ONE, "a\nb.jpg")]);
    let output = folder.beaker(&["detect", "."]);
    let told = String::from_utf8(output.stdout).unwrap();
    assert!(
        told.starts_with("./a?b.jpg: 1 bird on the ground, head"),
        "{told}"
    );
    assert_eq!(told.lines().count(), 1);
}

/// Such names do not exist on macOS and Windows.
#[cfg(target_os = "linux")]
#[test]
fn names_need_not_be_unicode() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    let folder = Folder::with(&[(ONE, "a.jpg"), (ONE, "c.jpg")]);
    let odd = OsStr::from_bytes(b"b\xff.jpg");
    fs::copy(folder.path("a.jpg"), folder.0.path().join(odd)).unwrap();
    let run = |arguments: &[&OsStr]| {
        let mut command = folder.command(&["crop", "--part=head"]);
        command.args(arguments).output().unwrap()
    };
    let output = run(&[OsStr::new(".")]);
    assert!(output.status.success(), "{}", errors(&output));
    let told = String::from_utf8(output.stdout).unwrap();
    let photos = Vec::from_iter(told.lines().filter_map(|line| line.split(':').next()));
    assert_eq!(photos, ["./a.jpg", "./b\\xff.jpg", "./c.jpg"]);
    assert!(folder.path("b\u{fffd}_crop-head.jpg").exists());

    // The name cannot be written as JSON.
    let output = run(&[OsStr::new("."), OsStr::new("--json")]);
    assert_eq!(output.status.code(), Some(1));
    let failed = lines(&output);
    let failed = Vec::from_iter(failed.iter().filter(|line| line["error"].is_string()));
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0]["photo"], "./b\\xff.jpg");
    assert!(errors(&output).contains("not valid Unicode"));
    assert!(errors(&output).contains("rename the file"));

    let to = OsStr::from_bytes(b"out\xff");
    assert!(run(&["a.jpg".as_ref(), "-o".as_ref(), to]).status.success());
    assert!(folder.0.path().join(to).join("a_crop-head.jpg").exists());
    let output = run(&["a.jpg".as_ref(), "--json".as_ref(), "-o".as_ref(), to]);
    assert!(errors(&output).contains("is not valid Unicode"));
    assert!(output.stdout.is_empty());
}

#[test]
fn results_go_to_the_output_folder_and_keep_subfolders() {
    let folder = Folder::with(&[(ONE, "in/a.jpg"), (ONE, "in/day/a.jpg")]);
    let output = folder.beaker(&["crop", "in", "-r", "-o", "out", "--part=head"]);
    assert!(output.status.success(), "{}", errors(&output));
    assert_eq!(
        folder.files(),
        [
            "in/a.jpg",
            "in/day/a.jpg",
            "out/a_crop-head.jpg",
            "out/day/a_crop-head.jpg"
        ]
    );
}

#[test]
fn only_images_that_were_saved_are_counted() {
    let folder = Folder::with(&[(ONE, "in/a.jpg"), (ONE, "in/day/b.jpg"), (ONE, "out/day")]);
    // "out/day" cannot be created as a directory, because there is a file with this name.
    let told = errors(&folder.beaker(&["crop", "-r", "in", "-o", "out"]));
    assert!(told.contains("Saved 1 image to out\n"), "{told}");
}

#[test]
fn cutout_keeps_the_bird_and_nothing_else() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    let found = folder.json(&["cutout", "a.jpg", "--mask"]);
    assert_eq!(found[0]["birds"].as_array().unwrap().len(), 1);
    assert_eq!(found[0]["cutout"]["mask"], "a_mask.png");
    let cutout = image::open(folder.path("a_cutout.png")).unwrap().to_rgba8();
    assert_eq!(
        cutout.dimensions(),
        image::open(folder.path("a.jpg")).unwrap().dimensions()
    );
    let share = |test: fn(&image::Rgba<u8>) -> bool| {
        cutout.pixels().filter(|p| test(p)).count() as f64 / cutout.pixels().len() as f64
    };
    assert!(share(|p| p[3] == 0) > 0.8);
    assert!(share(|p| p[3] == 255) > 0.03);
    assert_eq!(share(|p| p[3] == 0 && (p[0], p[1], p[2]) != (0, 0, 0)), 0.0);
    let mask = image::open(folder.path("a_mask.png")).unwrap().to_luma8();
    assert_eq!(mask.dimensions(), cutout.dimensions());
    // The magpie stands on grass, which is removed like everything else outside its bounding box.
    let found = folder.json(&["detect", "a.jpg"]);
    let bbox = &found[0]["birds"][0]["bbox"];
    let side = |name: &str| bbox[name].as_f64().unwrap();
    for (x, y, opacity) in mask.enumerate_pixels() {
        let (x, y) = (f64::from(x), f64::from(y));
        if opacity.0[0] >= 128 {
            assert!(
                (side("x1") - 3.0..side("x2") + 3.0).contains(&x),
                "{x}, {y}"
            );
            assert!(
                (side("y1") - 3.0..side("y2") + 3.0).contains(&y),
                "{x}, {y}"
            );
        }
    }
}

#[test]
fn cutout_on_a_color_trimmed_to_the_bird() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    folder.json(&["cutout", "a.jpg", "--background=#ff0000", "--trim"]);
    let trimmed = image::open(folder.path("a_cutout.jpg")).unwrap().to_rgb8();
    let photo = image::open(folder.path("a.jpg")).unwrap();
    assert!(trimmed.width() < photo.width() && trimmed.height() < photo.height());
    let [r, g, b] = trimmed.get_pixel(0, 0).0;
    assert!(r > 240 && g < 15 && b < 15);
}

#[test]
fn quality_scores_a_photo() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    let found = folder.json(&["quality", "a.jpg"]);
    assert!((20.0..100.0).contains(&found[0]["quality"].as_f64().unwrap()));
    assert!((0.0..100.0).contains(&found[0]["sharpness"]["blur"].as_f64().unwrap()));
}

/// On a Mac, ort uses Core ML by default, which compiles the models again in every run.
#[test]
fn the_cpu_is_only_the_cpu() {
    let folder = Folder::with(&[("example.jpg", "a.jpg")]);
    let output = folder.beaker(&["detect", "a.jpg", "--device", "cpu", "-vv"]);
    let log = errors(&output);
    assert!(log.contains("on the CPU"), "{log}");
    assert!(!log.contains("CoreML"), "{log}");
}

#[test]
fn a_wrong_model_is_explained() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    fs::write(folder.path("not.onnx"), "hello").unwrap();
    for (option, expected) in [
        ("--model-path=missing.onnx", "missing.onnx"),
        ("--model-path=not.onnx", "cannot open not.onnx on the CPU: "),
        #[cfg(target_os = "linux")]
        ("--device=coreml", "; try --device cpu"),
    ] {
        let output = folder.beaker(&["detect", "a.jpg", option]);
        assert_eq!(output.status.code(), Some(1));
        assert!(errors(&output).contains(expected), "{}", errors(&output));
    }
}

#[test]
fn the_command_line_wins_over_the_environment() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    let told = |arguments: &[&str]| {
        let mut command = folder.command(arguments);
        command.env("BEAKER_DETECT_MODEL_PATH", "old.onnx");
        errors(&command.output().unwrap())
    };
    let from_env = told(&["detect", "a.jpg"]);
    let old = "BEAKER_DETECT_MODEL_PATH: no such file: old.onnx";
    assert!(from_env.contains(old), "{from_env}");
    let from_command = told(&["detect", "a.jpg", "--model-path=new.onnx"]);
    let new = "--model-path: no such file: new.onnx";
    assert!(from_command.contains(new), "{from_command}");
}

#[test]
fn a_cache_directory_that_cannot_be_created_has_workarounds() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    let mut run = folder.command(&["detect", "a.jpg"]);
    let told = errors(&run.env("ONNX_MODEL_CACHE_DIR", "a.jpg/x").output().unwrap());
    let workarounds = "or set BEAKER_DETECT_MODEL_PATH to a local copy. \
                       Use ONNX_MODEL_CACHE_DIR to change the cache directory.";
    assert!(
        told.contains("cannot create the directory a.jpg/x: ") && told.contains(workarounds),
        "{told}"
    );
}

/// Uses `script` to run beaker in a terminal.
#[cfg(target_os = "linux")]
#[test]
fn a_terminal_shows_progress_unless_quiet_is_set() {
    let folder = Folder::with(&[(ONE, "a.jpg"), (ONE, "b.jpg")]);
    let shown = |arguments: &str| {
        // With job control, as in an interactive shell.
        let command = format!(
            "set -m; {} --threads 2 {arguments}",
            env!("CARGO_BIN_EXE_beaker")
        );
        let mut script = Command::new("script");
        script.args(["-qec", &command, "/dev/null"]);
        let output = script.current_dir(&folder.0).output().unwrap();
        String::from_utf8_lossy(&output.stdout).into_owned()
    };
    for arguments in ["detect .", "detect . | cat"] {
        let all = shown(arguments);
        let steps = ["Looking for photos", "Loading the bird detector", "0 of 2"];
        for text in [&steps[..], &["b.jpg: 1 bird on the ground, head"]].concat() {
            assert!(all.contains(text), "no {text} in {all}");
        }
        let (before, _) = all.split_once("./b.jpg: ").unwrap();
        let has_own_line = before.ends_with('\n') || before.ends_with("\x1b[2K");
        assert!(has_own_line, "{all}");
    }
    // The total is shown once all input has been read, even if no photo is finished yet.
    let lines = r#"{"photo":"a.jpg"}{"photo":"b.jpg"}"#;
    fs::write(folder.path("lines.jsonl"), lines).unwrap();
    let piped = shown("detect --json - < lines.jsonl | cat");
    assert!(piped.contains("░ 0 of 2"), "{piped}");
    let picture = shown("cutout -o - a.jpg");
    assert!(
        picture.contains("cannot write an image to the terminal; redirect stdout to a file"),
        "{picture}"
    );
    let background = shown("detect . > found.txt & wait");
    assert!(!background.contains("Loading"), "{background}");
    let quiet = shown("detect --quiet .");
    assert_eq!(quiet.lines().count(), 2, "{quiet}");
    assert!(quiet.starts_with("./a.jpg: "), "{quiet}");
}

#[test]
fn models_and_version_need_no_photo() {
    let folder = Folder::new();
    for command in ["models", "version"] {
        let output = folder.beaker(&[command]);
        assert!(output.status.success(), "{}", errors(&output));
        let text = String::from_utf8_lossy(&output.stdout).into_owned();
        for role in ["detect", "cutout", "quality", "identify"] {
            assert!(text.contains(role), "{text}");
        }
    }
    let mut run = folder.command(&["version"]);
    let output = run.env("BEAKER_CUTOUT_MODEL_PATH", "mine.onnx").output();
    let text = String::from_utf8(output.unwrap().stdout).unwrap();
    let cutout = Vec::from_iter(text.lines().filter(|line| line.starts_with("cutout")));
    assert_eq!(cutout, ["cutout   mine.onnx"], "{text}");
}

#[test]
fn pictures_lists_where_they_come_from() {
    let folder = Folder::new();
    let text = folder.beaker(&["pictures"]).stdout;
    let text = String::from_utf8(text).unwrap();
    let line = "background  sea          Calm Sea, Gustave Courbet, 1866 · public domain  https://";
    assert!(text.lines().any(|one| one.starts_with(line)), "{text}");
    let line = "decoration  reeds        Yellow-breasted Rail, Robert Havell";
    assert!(text.lines().any(|one| one.starts_with(line)), "{text}");
    let told = folder.json(&["pictures"]);
    assert_eq!(told.len(), text.lines().count());
    for picture in told {
        for field in ["role", "name", "kind", "title", "license", "group"] {
            assert!(picture[field].is_string(), "{picture}");
        }
        // Photos that were taken for beaker come from nowhere else.
        let is_ours = picture["author"] == "Eric P. Hanson";
        assert!(picture["source"].is_string() != is_ours, "{picture}");
        assert!(picture["habitats"].is_array(), "{picture}");
    }
}

#[test]
fn cull_keeps_the_best_shot_and_leaves_the_photos_alone() {
    let folder = Folder::new();
    let photo = fs::read(Path::new("..").join(ONE)).unwrap();
    let pixels = image::load_from_memory(&photo).unwrap();
    // The blurred shot comes first, and has the same capture time as the sharp one.
    let mut blurred = std::io::Cursor::new(Vec::new());
    pixels
        .blur(4.0)
        .write_to(&mut blurred, image::ImageFormat::Jpeg)
        .unwrap();
    fs::write(
        folder.path("1.jpg"),
        with_time(blurred.get_ref(), "2026:05:01 06:00:00"),
    )
    .unwrap();
    let mut plain = std::io::Cursor::new(Vec::new());
    pixels
        .write_to(&mut plain, image::ImageFormat::Jpeg)
        .unwrap();
    for (name, time) in [("2.jpg", "06:00:01"), ("3.jpg", "06:00:04")] {
        let photo = with_time(plain.get_ref(), &format!("2026:05:01 {time}"));
        fs::write(folder.path(name), photo).unwrap();
    }
    let before = fs::read(folder.path("1.jpg")).unwrap();

    let results = ["--xmp", "--output=best", "--sheet=sheet.html"];
    let arguments = [&["cull", "."], &results[..]].concat();
    let found = folder.json(&arguments);
    let summary: Vec<(String, u64, u64, bool)> = found
        .iter()
        .map(|shot| {
            (
                shot["photo"]
                    .as_str()
                    .unwrap()
                    .trim_start_matches("./")
                    .into(),
                shot["cull"]["series"].as_u64().unwrap(),
                shot["cull"]["rank"].as_u64().unwrap(),
                shot["cull"]["keep"].as_bool().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        summary,
        [
            ("2.jpg".into(), 1, 1, true),
            ("1.jpg".into(), 1, 2, false),
            ("3.jpg".into(), 2, 1, true),
        ]
    );
    let files = [
        "1.jpg",
        "1.xmp",
        "2.jpg",
        "2.xmp",
        "3.jpg",
        "3.xmp",
        "best/2.jpg",
        "best/3.jpg",
        "sheet.html",
    ];
    assert_eq!(folder.files(), files);
    assert_eq!(fs::read(folder.path("1.jpg")).unwrap(), before);
    for (file, stars) in [("1.xmp", 1), ("2.xmp", 5), ("3.xmp", 5)] {
        let text = fs::read_to_string(folder.path(file)).unwrap();
        assert!(text.contains(&format!("xmp:Rating=\"{stars}\"")), "{file}");
    }
    let sheet = fs::read_to_string(folder.path("sheet.html")).unwrap();
    assert_eq!(sheet.matches("<figure>").count(), 3);
    // A second run finds the same photos, not the copies.
    assert_eq!(folder.json(&arguments).len(), 3);
    assert_eq!(folder.files(), files);
    // The third shot came 3 s after the second.
    let joined = folder.json(&["cull", ".", "--gap=3"]);
    assert!(
        joined.iter().all(|shot| shot["cull"]["of"] == 3),
        "{joined:?}"
    );
}

#[test]
fn cull_can_split_a_series_by_pose() {
    let folder = Folder::new();
    let photo = fs::read(Path::new("..").join(ONE)).unwrap();
    let right = image::load_from_memory(&photo).unwrap();
    let left = right.fliph();
    // The bird looks to the right, to the left, and to the right again.
    for (i, pixels) in [&right, &left, &right].into_iter().enumerate() {
        let mut photo = std::io::Cursor::new(Vec::new());
        pixels
            .write_to(&mut photo, image::ImageFormat::Jpeg)
            .unwrap();
        let photo = with_time(photo.get_ref(), &format!("2026:05:01 06:00:0{i}"));
        fs::write(folder.path(&format!("{i}.jpg")), photo).unwrap();
    }
    let places = |arguments: &[&str]| {
        let found = folder.json(&[&["cull", "."], arguments].concat());
        let place = |shot: &Value| {
            let photo = shot["photo"].as_str().unwrap();
            let number = |field: &str| shot["cull"][field].as_u64().unwrap();
            let photo = photo.trim_start_matches("./").to_string();
            let place = [number("series"), number("rank"), number("of")];
            (photo, place, shot["cull"]["keep"].as_bool().unwrap())
        };
        Vec::from_iter(found.iter().map(place))
    };
    let together = places(&[]);
    assert!(together.iter().all(|(_, [series, ..], _)| *series == 1));
    assert_eq!(together.iter().filter(|(.., keep)| *keep).count(), 1);
    assert_eq!(
        places(&["--by-pose", "--sheet=sheet.html"]),
        [
            ("0.jpg".into(), [1, 1, 2], true),
            ("2.jpg".into(), [1, 2, 2], false),
            ("1.jpg".into(), [2, 1, 1], true),
        ]
    );
    let sheet = fs::read_to_string(folder.path("sheet.html")).unwrap();
    assert_eq!(sheet.matches("<section>").count(), 2);
}

#[test]
fn cull_can_ask_for_a_minimum_of_detail() {
    let folder = Folder::with(&[(ONE, "a.jpg"), ("example-2-birds.jpg", "b.jpg")]);
    // The heads have details of 8.2 and 10.8.
    let results = "cull . --min-detail=10 --xmp --output=best --sheet=sheet.html";
    let output = folder.beaker(&Vec::from_iter(results.split(' ')));
    let (told, warned) = (
        String::from_utf8(output.stdout.clone()).unwrap(),
        errors(&output),
    );
    assert!(
        told.contains("a.jpg: series 1, 1 of 1, too little detail, head (blur "),
        "{told}"
    );
    assert!(
        told.contains("b.jpg: series 2, 1 of 1, keep, head (blur "),
        "{told}"
    );
    assert!(
        warned.contains("1 of 2 photos to keep, from 2 series"),
        "{warned}"
    );
    let hint =
        "Kept nothing from 1 of 2 series (1 photo), because no head in them reaches --min-detail";
    assert!(warned.contains(hint), "{warned}");
    let files = [
        "a.jpg",
        "a.xmp",
        "b.jpg",
        "b.xmp",
        "best/b.jpg",
        "sheet.html",
    ];
    assert_eq!(folder.files(), files);
    let text = |file| fs::read_to_string(folder.path(file)).unwrap();
    assert!(text("a.xmp").contains("xmp:Rating=\"1\""));
    let sheet = text("sheet.html");
    assert!(sheet.contains("aria-pressed=\"false\"") && sheet.contains("too little detail"));

    // The limit is in the unit that `detect` prints, and the head with the most detail counts.
    for photo in folder.json(&["detect", "a.jpg", "b.jpg"]) {
        let detail = |bird: &Value| bird["sharpness"]["detail"].as_f64().unwrap();
        let birds = photo["birds"].as_array().unwrap();
        let most = birds.iter().map(detail).fold(0.0, f64::max);
        fs::write(folder.path("found.jsonl"), photo.to_string()).unwrap();
        for (limit, out) in [(most.floor(), false), (most.ceil(), true)] {
            let limit = format!("--min-detail={limit}");
            let place = &folder.json(&["cull", "found.jsonl", &limit])[0]["cull"];
            assert_eq!(
                (&place["lacks_detail"], &place["keep"]),
                (&out.into(), &(!out).into())
            );
        }
    }
}

#[test]
fn cull_can_keep_all_shots_with_enough_detail() {
    let folder = Folder::with(&[(ONE, "a.jpg"), (ONE, "b.jpg"), (ONE, "c.jpg")]);
    let found = folder.found(&["."]);
    let kept = |arguments: &[&str]| {
        let all = folder.json(&[&["cull", found], arguments].concat());
        assert!(all.iter().all(|shot| shot["cull"]["of"] == 3));
        all.iter()
            .filter(|shot| shot["cull"]["keep"] == true)
            .count()
    };
    assert_eq!(kept(&[]), 1);
    assert_eq!(kept(&["--keep=all"]), 3);
    assert_eq!(kept(&["--keep=all", "--min-detail=1"]), 3);
    assert_eq!(kept(&["--keep=all", "--min-detail=1000"]), 0);
    for wrong in ["--keep=0", "--keep=some"] {
        assert_eq!(folder.beaker(&["cull", ".", wrong]).status.code(), Some(2));
    }
}

#[test]
fn cull_copies_from_wherever_the_photos_are() {
    let folder = Folder::with(&[
        (ONE, "trip/raw/a.jpg"),
        (ONE, "100/i.jpg"),
        (ONE, "101/i.jpg"),
    ]);
    let other = with_time(
        &fs::read(folder.path("101/i.jpg")).unwrap(),
        "2026:05:01 06:00:00",
    );
    fs::write(folder.path("101/i.jpg"), other).unwrap();
    let photos = folder.files();
    let copies = |arguments: &[&str]| -> Vec<String> {
        for run in 0..2 {
            let told = folder.json(&[&["cull", "--keep=9"], arguments].concat());
            assert!(!told.is_empty(), "run {run} of {arguments:?}");
        }
        let mut files = folder.files();
        files.retain(|file| !photos.contains(file));
        for file in &files {
            fs::remove_file(folder.path(file)).unwrap();
        }
        files
    };
    // The folder for copies holds the photos.
    assert_eq!(copies(&["trip/raw", "--output=trip"]), ["trip/a.jpg"]);
    assert_eq!(copies(&["trip/raw/a.jpg", "--output=."]), ["a.jpg"]);
    // It is among them.
    assert_eq!(
        copies(&["-r", "trip", "--output=trip/best"]),
        ["trip/best/raw/a.jpg"]
    );
    // The numbers start again in the second folder.
    let both = ["best/100/i.jpg", "best/101/i.jpg"];
    assert_eq!(copies(&["100", "101", "--output=best"]), both);
    assert_eq!(copies(&["100/i.jpg", "101/i.jpg", "--output=best"]), both);

    // Nothing to do is an error.
    let refuse = |arguments: &[&str], hint: &str| {
        let output = folder.beaker(&[&["cull"], arguments].concat());
        assert_eq!(output.status.code(), Some(1), "{arguments:?}");
        assert!(errors(&output).contains(hint), "{}", errors(&output));
    };
    refuse(&["100", "--output=100"], "choose another output directory");
    refuse(
        &["100/i.jpg", "--output=100"],
        "choose another output directory",
    );
    refuse(
        &["-r", "trip", "--output=trip/raw"],
        "in the output directory",
    );
}

#[test]
fn cull_leaves_out_what_beaker_made_also_without_its_photo() {
    let folder = Folder::with(&[(ONE, "a.jpg"), (ONE, "b.jpg")]);
    folder.json(&["crop", "."]);
    fs::remove_file(folder.path("b.jpg")).unwrap();
    let output = folder.beaker(&["cull", ".", "--json"]);
    assert_eq!(lines(&output).len(), 1);
    let told = errors(&output);
    assert!(
        told.contains("Skipped 2 images created by beaker"),
        "{told}"
    );
    let output = folder.beaker(&["identify", "--xmp", "."]);
    assert!(
        errors(&output).contains("Skipped 2 images created by beaker"),
        "{}",
        errors(&output)
    );
    // They can be compared among themselves.
    let crops = ["cull", "a_crop-bird.jpg", "b_crop-bird.jpg"];
    assert_eq!(folder.json(&crops).len(), 2);
}

#[test]
fn cull_never_copies_a_copy_and_tells_what_it_leaves_out() {
    let folder = Folder::with(&[(ONE, "day/1.jpg"), ("example-2-birds.jpg", "best/mine.jpg")]);
    let copy = |photos: &[&str]| {
        let output = folder.beaker(&[&["cull", "--json", "--output=best"], photos].concat());
        assert_eq!(lines(&output).len(), 1, "{photos:?}");
        errors(&output)
    };
    copy(&["day"]);
    let files = ["best/1.jpg", "best/mine.jpg", "day/1.jpg"];
    assert_eq!(folder.files(), files);
    // The arguments after the shell has expanded `*/1.jpg`.
    let told = copy(&["best/1.jpg", "day/1.jpg"]);
    assert!(
        told.contains("Skipped 1 image in the output directory"),
        "{told}"
    );
    assert_eq!(folder.files(), files);
    let told = copy(&["-r", "."]);
    assert!(
        told.contains("Skipped 2 images in the output directory"),
        "{told}"
    );
}

#[test]
fn stars_that_cannot_be_saved_do_not_stop_the_copy() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    fs::write(folder.path("a.xmp"), "<x:xmpmeta x:xmptk=\"darktable\"/>").unwrap();
    let output = folder.beaker(&["cull", "--xmp", "--output=best", "a.jpg"]);
    assert_eq!(output.status.code(), Some(1));
    assert!(errors(&output).contains("a.xmp"), "{}", errors(&output));
    assert_eq!(folder.files(), ["a.jpg", "a.xmp", "best/a.jpg"]);
}

#[test]
fn cull_takes_a_raw_file_and_its_jpeg_for_one_shot() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    let raw = [
        b"II*\0\0\0\0\0",
        &fs::read(folder.path("a.jpg")).unwrap()[..],
    ]
    .concat();
    fs::write(folder.path("a.DNG"), raw).unwrap();
    let arguments = [
        "cull",
        "--keep=2",
        "--xmp",
        "--output=best",
        "a.DNG",
        "a.jpg",
    ];
    let told = folder.json(&arguments);
    assert_eq!(told.len(), 1, "{told:?}");
    assert_eq!(told[0]["photo"], "a.jpg");
    let files = ["a.DNG", "a.jpg", "a.xmp", "best/a.DNG", "best/a.jpg"];
    assert_eq!(folder.files(), files);
    // The stars of the RAW file alone go where programs look for them.
    fs::remove_file(folder.path("a.xmp")).unwrap();
    assert_eq!(folder.json(&["cull", "--xmp", "a.DNG"]).len(), 1);
    assert_eq!(folder.files(), files);
}

#[test]
fn cull_tells_about_copies_that_it_would_not_make_now() {
    let folder = Folder::with(&[(ONE, "1.jpg"), (ONE, "2.jpg"), (ONE, "3.jpg")]);
    for (k, name) in ["1.jpg", "2.jpg", "3.jpg"].into_iter().enumerate() {
        let photo = fs::read(folder.path(name)).unwrap();
        let photo = with_time(&photo, &format!("2026:05:01 06:00:0{k}"));
        fs::write(folder.path(name), photo).unwrap();
    }
    folder.json(&["cull", ".", "--keep=3", "--output=best"]);
    let files = folder.files();
    let output = folder.beaker(&["cull", ".", "--output=best"]);
    assert!(output.status.success());
    let told = errors(&output);
    assert!(
        told.contains("best still contains 2 photos from an earlier run"),
        "{told}"
    );
    assert_eq!(folder.files(), files, "nothing is deleted");
}

#[test]
fn a_sheet_replaces_only_a_sheet() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    fs::write(folder.path("index.html"), "<p>mine").unwrap();
    let output = folder.beaker(&["cull", "a.jpg", "--sheet=index.html"]);
    assert_eq!(output.status.code(), Some(1));
    assert!(
        errors(&output).contains("was not created by beaker"),
        "{}",
        errors(&output)
    );
    assert_eq!(fs::read(folder.path("index.html")).unwrap(), b"<p>mine");
    for _ in 0..2 {
        folder.json(&["cull", "a.jpg", "--sheet=sheet.html"]);
    }
    // A folder is made only for the copies.
    let output = folder.beaker(&["cull", "a.jpg", "--sheet=new/sheet.html"]);
    assert_eq!(output.status.code(), Some(1));
    assert!(errors(&output).contains("the directory new does not exist"));
    folder.json(&["cull", "a.jpg", "-o", "new", "--sheet=new/x/sheet.html"]);
    assert!(folder.path("new/x/sheet.html").exists());
}

#[test]
fn identify_names_a_bird_and_does_not_print_the_location() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    let told = |extra: &[&str]| {
        let arguments = ["identify", "a.jpg", "--location", "50.123,8.456"];
        let output = folder.beaker(&[&arguments[..], extra].concat());
        assert!(output.status.success(), "{}", errors(&output));
        String::from_utf8(output.stdout).unwrap()
    };
    let line = told(&[]);
    assert!(
        line.starts_with("a.jpg: Eurasian Magpie (Pica pica) 9"),
        "{line}"
    );
    let line = told(&["--json"]);
    assert!(line.contains("\"location_source\":\"option\""), "{line}");
    assert!(!line.contains("50.1") && !line.contains("8.45"), "{line}");

    let found = folder.json(&["identify", "a.jpg"]);
    assert_eq!(found[0]["location_source"], "unknown");
    let species = &found[0]["birds"][0]["species"];
    assert_eq!(species["family"]["scientific"], "Corvidae");
    let guesses = species["guesses"].as_array().unwrap();
    assert_eq!(guesses.len(), 5);
    assert_eq!(guesses[0]["scientific"], "Pica pica");
}

#[test]
fn identify_prefers_the_location_in_the_photo_unless_told_otherwise() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    let photo = with_place(&fs::read(folder.path("a.jpg")).unwrap());
    fs::write(folder.path("a.jpg"), photo).unwrap();
    for (options, place) in [
        (&["--location=-33,151"][..], "photo"),
        (&["--ignore-location"], "unknown"),
    ] {
        let found = folder.json(&[&["identify", "a.jpg"], options].concat());
        assert_eq!(found[0]["location_source"], place);
    }
}

#[test]
fn identify_can_leave_out_all_other_birds() {
    let folder = Folder::with(&[(ONE, "a.jpg"), ("example-2-birds.jpg", "b.jpg")]);
    let found = folder.found(&["."]);
    let only = |name: &str| {
        let output = folder.beaker(&["identify", "--json", "--xmp", "--only", name, found]);
        assert!(output.status.success(), "{}", errors(&output));
        let photos = lines(&output);
        let names = photos.iter().map(|photo| photo["photo"].clone());
        (Vec::from_iter(names), errors(&output))
    };
    let (photos, told) = only("Osprey,monk parakeet");
    assert_eq!(photos, ["./b.jpg"]);
    let skipped = "Skipped 1 photo in which no bird was identified as Osprey or monk parakeet";
    assert!(told.contains(skipped), "{told}");
    // The bird was only identified to genus, but all species of the genus are magpies.
    assert_eq!(only("magpie").0, ["./a.jpg"]);
    // The family of the monk parakeet has the name New World and African Parrots.
    assert_eq!(only("parrots").0, ["./b.jpg"]);
    // No sidecar is written for a photo that was skipped.
    let (photos, told) = only("osprey");
    assert_eq!(photos.len(), 0);
    assert!(!told.contains("no species identified"), "{told}");
    assert_eq!(folder.files(), ["a.jpg", "b.jpg", "b.xmp", found]);
    let names = fs::read_to_string(folder.path("b.xmp")).unwrap();
    assert!(names.contains("Monk Parakeet"), "{names}");
}

#[test]
fn crop_says_when_eyes_are_missing() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    let output = fed(&folder, &["crop", "--part=eye,beak"], EYELESS.as_bytes());
    assert!(output.status.success(), "{}", errors(&output));
    let line = String::from_utf8_lossy(&output.stdout).into_owned();
    assert_eq!(line, "a.jpg: 1 bird, no eye or beak found\n");
    // The boxes come from JSON, so --close-ups might have been used already.
    assert!(errors(&output).contains("No eyes were found for 1 of 1 bird\n"));
    let small = image::open(folder.path("a.jpg")).unwrap().thumbnail(80, 80);
    small.save(folder.path("small.png")).unwrap();
    let output = folder.beaker(&["crop", "--part=eye", "small.png"]);
    let hint = "No eyes were found for 1 of 1 bird; try --close-ups to find more";
    assert!(errors(&output).contains(hint), "{}", errors(&output));
    let output = folder.beaker(&["crop", "--part=eye", "--close-ups", "a.jpg"]);
    assert!(!errors(&output).contains("--close-ups"));
    assert_eq!(
        folder.files(),
        [".input", "a.jpg", "a_crop-eye.jpg", "small.png"]
    );
}

#[test]
fn stars_and_names_share_a_sidecar_in_either_order() {
    let folder = Folder::with(&[(ONE, "a/a.jpg"), (ONE, "b/b.jpg"), (ONE, "c/c.jpg")]);
    let stars = &["cull", "--xmp"][..];
    let names = &["identify", "--location=50,8", "--xmp"][..];
    for (command, photo) in [(stars, "a"), (names, "a"), (names, "b"), (stars, "b")] {
        folder.json(&[command, &[photo]].concat());
    }
    let read = |name| fs::read_to_string(folder.path(name)).unwrap();
    let text = read("a/a.xmp");
    assert_eq!(text, read("b/b.xmp"));
    for part in ["xmp:Rating=", ">Eurasian Magpie<", ">Pica pica<"] {
        assert!(text.contains(part), "{text}");
    }
    fs::write(folder.path("c/c.xmp"), "theirs").unwrap();
    let output = folder.beaker(&[names, &["c"]].concat());
    assert_eq!(output.status.code(), Some(1));
    assert!(errors(&output).contains("c.xmp was written or edited by another program"));
    assert_eq!(read("c/c.xmp"), "theirs");
}

#[test]
fn stars_go_with_the_bird_but_those_of_the_photographer_stay() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    let read = || fs::read_to_string(folder.path("a.xmp")).unwrap();
    folder.json(&["cull", "--xmp", "a.jpg"]);
    assert!(read().contains("xmp:Rating=\"5\""), "{}", read());
    folder.json(&["cull", "--xmp", "--confidence=1", "a.jpg"]);
    assert!(!read().contains("xmp:Rating"), "{}", read());

    let photo = Source {
        path: folder.path("a.jpg"),
        relative: "a.jpg".into(),
    };
    let outputs = Outputs::new(std::slice::from_ref(&photo), None);
    sidecar::update(&photo, &outputs, |sidecar| {
        sidecar.stars = Some(1);
        sidecar.is_decided = true;
    })
    .unwrap();
    let decided = read();
    let output = folder.beaker(&["cull", "--xmp", "a.jpg"]);
    let told = errors(&output);
    assert!(
        told.contains("ratings that you set in beaker-gui (1 photo)"),
        "{told}"
    );
    assert_eq!(read(), decided);
}

/// The JPEG with an EXIF block that says when it was taken, and that it was at 600 mm.
fn with_time(jpeg: &[u8], time: &str) -> Vec<u8> {
    let mut tiff = b"II*\0\x08\0\0\0".to_vec();
    // One entry that leads to the EXIF directory, and two there: DateTimeOriginal, 20 letters, and
    // FocalLength, two numbers.
    tiff.extend([1, 0, 0x69, 0x87, 4, 0, 1, 0, 0, 0, 26, 0, 0, 0, 0, 0, 0, 0]);
    tiff.extend([2, 0, 0x03, 0x90, 2, 0, 20, 0, 0, 0, 56, 0, 0, 0]);
    tiff.extend([0x0a, 0x92, 5, 0, 1, 0, 0, 0, 76, 0, 0, 0, 0, 0, 0, 0]);
    tiff.extend(time.as_bytes());
    tiff.extend([0, 0x58, 2, 0, 0, 1, 0, 0, 0]);
    with_exif(jpeg, &tiff)
}

/// The JPEG with an EXIF block that says it was taken at 50° N, 8° E.
fn with_place(jpeg: &[u8]) -> Vec<u8> {
    let mut tiff = b"II*\0\x08\0\0\0".to_vec();
    // One entry that leads to the GPS directory, and four there: two letters, two times three numbers.
    tiff.extend([1, 0, 0x25, 0x88, 4, 0, 1, 0, 0, 0, 26, 0, 0, 0, 0, 0, 0, 0]);
    tiff.extend([4, 0, 1, 0, 2, 0, 2, 0, 0, 0, b'N', 0, 0, 0]);
    tiff.extend([2, 0, 5, 0, 3, 0, 0, 0, 80, 0, 0, 0]);
    tiff.extend([3, 0, 2, 0, 2, 0, 0, 0, b'E', 0, 0, 0]);
    tiff.extend([4, 0, 5, 0, 3, 0, 0, 0, 104, 0, 0, 0, 0, 0, 0, 0]);
    for number in [50_u32, 1, 0, 1, 0, 1, 8, 1, 0, 1, 0, 1] {
        tiff.extend(number.to_le_bytes());
    }
    with_exif(jpeg, &tiff)
}

fn with_exif(jpeg: &[u8], tiff: &[u8]) -> Vec<u8> {
    let mut out = jpeg[..2].to_vec();
    out.extend([0xff, 0xe1]);
    out.extend(u16::try_from(tiff.len() + 8).unwrap().to_be_bytes());
    out.extend(b"Exif\0\0");
    out.extend(tiff);
    out.extend(&jpeg[2..]);
    out
}

#[test]
fn a_photo_without_a_bird_is_a_result_not_a_failure() {
    let folder = Folder::new();
    image::RgbImage::from_pixel(400, 300, image::Rgb([90, 120, 160]))
        .save(folder.path("sky.png"))
        .unwrap();
    for command in ["detect", "cutout", "cull"] {
        let found = folder.json(&[command, "."]);
        assert_eq!(found.len(), 1, "{command}");
    }
    assert_eq!(folder.files(), ["sky.png"]);
    // Two of them cannot be compared without their times.
    fs::copy(folder.path("sky.png"), folder.path("sky2.png")).unwrap();
    let told = errors(&folder.beaker(&["cull", "."]));
    assert!(
        told.contains("without a capture time form their own series (2 photos)"),
        "{told}"
    );
}

#[test]
fn collage_takes_photos_and_cutouts_and_can_be_made_again() {
    let folder = Folder::with(&[
        ("example-2-birds.jpg", "a.jpg"),
        ("example-no-bg.png", "ready.png"),
    ]);
    fs::write(folder.path("broken.jpg"), "hello").unwrap();
    let make = |extra: &[&str]| {
        let output = folder.beaker(&[&["collage", "."], extra].concat());
        assert_eq!(output.status.code(), Some(1), "one photo is broken");
        assert!(errors(&output).contains("broken.jpg"));
        (output, image::open(folder.path("collage.png")).unwrap())
    };
    let (output, picture) = make(&["--json"]);
    assert!(!picture.color().has_alpha());
    let told = lines(&output);
    // The two birds of the first photo overlap and share one place.
    let count = |photo: &Value| {
        let [birds, places] = [&photo["birds"], &photo["collage"]["places"]];
        [birds, places].map(|list| list.as_array().map(Vec::len))
    };
    let counts = Vec::from_iter(told.iter().map(count));
    assert_eq!(counts.len(), 3, "{told:?}");
    assert!(counts.contains(&[Some(2), Some(1)]), "{told:?}");
    assert!(counts.contains(&[None, None]), "{told:?}");
    assert_eq!(told[2]["collage"]["file"], "collage.png");
    // Now the first collage lies among the photos.
    let (output, picture) = make(&["--background=transparent", "--size=500x500"]);
    let told = String::from_utf8(output.stdout).unwrap();
    assert!(
        told.ends_with("\n3 birds on 500 x 500 pixels, saved collage.png\n"),
        "{told}"
    );
    let clear = picture.to_rgba8();
    assert_eq!(clear.dimensions(), (500, 500));
    assert_eq!(clear.get_pixel(0, 0).0, [0; 4]);
    // Alone it is a photo, and stays.
    for photo in ["a.jpg", "broken.jpg", "ready.png"] {
        fs::remove_file(folder.path(photo)).unwrap();
    }
    let before = fs::read(folder.path("collage.png")).unwrap();
    let told = folder.beaker(&["collage", "."]);
    assert!(errors(&told).contains("one of the input photos"));
    assert_eq!(fs::read(folder.path("collage.png")).unwrap(), before);
}

#[test]
fn collage_has_layouts_with_names_and_texts() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    let bird = folder.analyzed(&["a.jpg"]);
    let told = folder.json(&["collage", bird, "--layout=plate"]);
    assert!(told[0]["birds"][0]["species"]["scientific"].is_string());
    let told = folder.json(&["collage", "a.jpg", "--layout=plate", "--no-names"]);
    assert_eq!(told[0]["birds"][0]["species"], Value::Null);
    // With few birds, each appears several times in a text or a pattern.
    for layout in [&["--layout=text", "--text=7"][..], &["--layout=repeat"]] {
        let told = folder.json(&[&["collage", bird], layout].concat());
        let places = told[0]["collage"]["places"].as_array().unwrap();
        assert!(places.len() > 1, "{layout:?}: {places:?}");
    }
    for wrong in [&["--layout=text"][..], &["--text=7"], &["--layout=blob"]] {
        let told = folder.beaker(&[&["collage", "a.jpg"], wrong].concat());
        assert_eq!(told.status.code(), Some(2), "{wrong:?}");
    }
}

#[test]
fn collage_has_a_title() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    let bird = folder.analyzed(&["a.jpg"]);
    // One bird is a pattern, unless there is a title.
    let size = "--size=300x200";
    let title = ["--title=Heron", "--font=script", "--title-place=bottom"];
    let color = "--title-color=255,0,255";
    let made = |options: &[&str]| {
        folder.json(&[&["collage", bird, size], options].concat());
        let made = image::open(folder.path("collage.png")).unwrap();
        let (width, height) = (made.width(), made.height());
        let rows = Vec::from_iter(made.into_rgb8().rows().map(|row| {
            let is_title = |pixel: &&image::Rgb<u8>| pixel.0[0] > 200 && pixel.0[1] < 60;
            row.filter(is_title).count()
        }));
        (width, height, rows)
    };
    let plain = made(&["--layout=packed"]);
    let titled = made(&[&title[..], &[color]].concat());
    assert_eq!((plain.0, plain.1), (titled.0, titled.1));
    let above = titled.1 as usize * 3 / 4;
    assert_eq!(titled.2[..above], plain.2[..above]);
    assert!(titled.2[above..].iter().sum::<usize>() > 20, "{titled:?}");
    for (options, text) in [
        (&["--font=script"][..], "--title"),
        (&["--title=Heron", "--font=comic"], "typewriter"),
        (&["--title=Heron", "--title-size=700"], "50 to 300"),
        (&["--title= "], "no letters"),
        (&["--title=鷺"], "鷺"),
        (&["--title=Heron", "--layout=rosette"], "a pattern has no"),
        (&["--title=Heron", "--print=lines", "-o=a.svg"], "use PNG"),
    ] {
        let told = folder.beaker(&[&["collage", "a.jpg"], options].concat());
        assert_eq!(told.status.code(), Some(2), "{options:?}");
        let errors = errors(&told);
        assert!(errors.contains(text), "{options:?}: {errors}");
    }
}

#[test]
fn patterns_can_have_several_chosen_birds() {
    let folder = Folder::with(&[(ONE, "a.jpg"), ("example-no-bg.png", "b.png")]);
    let birds = folder.analyzed(&["a.jpg", "b.png"]);
    let photos = ["collage", birds, "--size=300x200"];
    let (a, b) = ("--main=a.jpg", "--main=b.png");
    let main = |options: &[&str]| {
        let told = folder.json(&[&photos[..], options].concat());
        [0, 1].map(|k| told[k]["collage"]["main"].clone())
    };
    assert_eq!(main(&["--layout=rosette", b, a]), [json!([2]), json!([1])]);
    assert_eq!(main(&["--layout=border", a, b]), [json!([1]), json!([2])]);
    assert_eq!(main(&["--layout=fit", b]), [Value::Null, json!([1])]);
    assert_eq!(main(&["--layout=border"]), [Value::Null, Value::Null]);
    // The order of the birds matters.
    let picture = |options: &[&str]| {
        main(&[&["--layout=border", "--copies=2"], options].concat());
        image::open(folder.path("collage.png")).unwrap()
    };
    assert!(picture(&[a, b]) != picture(&[b, a]));
    for (options, text) in [
        (&["--layout=mosaic", a, b][..], "only 1 bird of --main"),
        (&["--layout=rosette", a, b, a, b], "only 3 birds of --main"),
        (&["--layout=border", "--copies=1", a, b], "room for 1 row,"),
        (&["--layout=rosette", b, b], "than it has birds (1)"),
    ] {
        let told = folder.beaker(&[&photos[..], options].concat());
        assert!(!told.status.success(), "{options:?}");
        let errors = errors(&told);
        assert!(errors.contains(text), "{options:?}: {errors}");
    }
}

/// The output always has the reasons, and with `--explain`, the picture also has them.
#[test]
fn collage_says_why_birds_are_there() {
    let folder = Folder::with(&[(ONE, "a.jpg"), ("example-no-bg.png", "b.png")]);
    let make = |extra: &[&str]| {
        let photos = ["collage", "a.jpg", "b.png", "--size=600x400"];
        let told = folder.json(&[&photos[..], extra].concat());
        (told, fs::read(folder.path("collage.png")).unwrap())
    };
    for layout in [&["--layout=stare", "--main=a.jpg"][..], &["--layout=scene"]] {
        let (told, plain) = make(layout);
        let (same, explained) = make(&[layout, &["--explain"]].concat());
        assert_eq!(told, same);
        assert!(plain != explained, "{layout:?}");
        for photo in &told {
            let its = &photo["collage"];
            let why = match its["places"].get(0) {
                Some(place) => &place["reasons"][0],
                None => &its["left_out"][0],
            };
            assert!(why["known"].is_string() && why["so"].is_string(), "{its}");
            let is_chosen = why["from"] == "person";
            assert_eq!(is_chosen, its.get("main").is_some(), "{its}");
        }
    }
    for wrong in ["--layout=rosette", "--output=collage.svg"] {
        let told = folder.beaker(&["collage", "a.jpg", "--explain", wrong]);
        assert_eq!(told.status.code(), Some(2), "{wrong}");
    }
}

#[test]
fn collage_has_dials_and_a_special_bird() {
    let folder = Folder::with(&[(ONE, "a.jpg"), ("example-no-bg.png", "b.png")]);
    let birds = folder.analyzed(&["a.jpg", "b.png"]);
    // Which of the two are in the pattern
    let shown = |extra: &[&str]| {
        let photos = ["collage", birds, "--size=300x200"];
        let told = folder.json(&[&photos[..], &["--layout=rosette"], extra].concat());
        [0, 1].map(|k| told[k]["collage"].get("left_out").is_none())
    };
    assert_eq!(shown(&[]), [true, true]);
    assert_eq!(shown(&["--main=b.png"]), [false, true]);
    assert_eq!(shown(&["--main=./a.jpg"]), [true, false]);
    let one = shown(&["--adjust=rings=1,lean=20"]);
    assert!(one[0] != one[1], "{one:?}");
    let [wrong, unusable] = [2, 1].map(Some);
    for (options, code, text) in [
        (["--layout=rosette", "--main=c.jpg"], wrong, "no such photo"),
        (["--layout=group", "--main=a.jpg"], wrong, "special bird"),
        (
            ["--layout=rosette", "--adjust=close=5"],
            wrong,
            "only rings, lean, facing",
        ),
        (
            ["--layout=rosette", "--adjust=rings=9"],
            wrong,
            "from 1 to 5",
        ),
        (
            ["--layout=border", "--adjust=frieze=up"],
            wrong,
            "bill-to-bill",
        ),
        (
            ["--layout=ring", "--adjust=rings=2"],
            wrong,
            "only hole, sizes",
        ),
        (
            ["--layout=group", "--adjust=sizes=true"],
            wrong,
            "no effect",
        ),
        (
            ["--layout=stare", "--main=none.jpg"],
            unusable,
            "no bird in the photo of --main",
        ),
    ] {
        if options[1].ends_with("none.jpg") {
            let gray = image::RgbImage::from_pixel(300, 200, image::Rgb([128; 3]));
            gray.save(folder.path("none.jpg")).unwrap();
        }
        let told = folder.beaker(&[&["collage", "."], &options[..]].concat());
        assert_eq!(told.status.code(), code, "{options:?}");
        assert!(
            errors(&told).contains(text),
            "{options:?}: {}",
            errors(&told)
        );
    }
}

#[test]
fn collage_has_patterns_and_prints() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    let bird = folder.analyzed(&["a.jpg"]);
    // One bird gets a pattern by default. A flower comes from the photo itself.
    for (extra, name) in [
        (&[][..], "collage.png"),
        (&["--layout=flower", "--copies=6"], "flower.jpg"),
        (&["--print=spiral", "--inks=orange"], "spiral.svg"),
        (&["--layout=packed", "--print=inks", "--inks=2"], "inks.jpg"),
    ] {
        let command = ["collage", bird, "--size=300x200", "-o", name];
        let told = folder.json(&[&command[..], extra].concat());
        assert_eq!(told[0]["collage"]["file"], name, "{told:?}");
        if name.ends_with(".svg") {
            let made = fs::read_to_string(folder.path(name)).unwrap();
            assert!(
                made.starts_with("<svg") && made.contains("#ff6c2f"),
                "{made:.200}"
            );
            // It may be replaced, because beaker made it.
            folder.json(&[&command[..], extra].concat());
        } else {
            let made = image::open(folder.path(name)).unwrap();
            assert_eq!((made.width(), made.height()), (300, 200));
        }
    }
    let told = folder.beaker(&["collage", bird, "--size=300x200"]);
    let told = String::from_utf8(told.stdout).unwrap();
    assert!(told.contains("1 bird on 300 x 200 pixels"), "{told}");
    for wrong in [
        &["--inks=2"][..],
        &["--print=inks", "--inks=nothing"],
        &["--print=inks", "--background=transparent"],
        &["--layout=tiles", "--background=transparent"],
        &["--layout=ring", "--copies=5"],
        &["--layout=fit", "--gaze=left"],
        &["--print=cyanotype", "--inks=2"],
    ] {
        let told = folder.beaker(&[&["collage", "a.jpg"], wrong].concat());
        assert_eq!(told.status.code(), Some(2), "{wrong:?}");
    }
}

#[test]
fn collage_can_be_an_svg_of_objects() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    let bird = folder.analyzed(&["a.jpg"]);
    for (extra, objects, warns) in [
        (&["--layout=packed", "--title=A & B"][..], 1, false),
        (&["--layout=flower"], 0, true),
        (&["--layout=packed", "--print=inks"], 0, true),
    ] {
        let command = ["collage", bird, "--size=300x200", "-o=c.svg", "--json"];
        // It may be replaced, because beaker made it.
        let told = folder.beaker(&[&command[..], extra].concat());
        assert!(told.status.success(), "{extra:?}: {}", errors(&told));
        assert_eq!(errors(&told).contains("one picture"), warns, "{extra:?}");
        let told = String::from_utf8(told.stdout).unwrap();
        assert!(told.contains(r#""file":"c.svg""#), "{told}");
        let made = fs::read_to_string(folder.path("c.svg")).unwrap();
        assert!(made.starts_with("<svg") && made.ends_with("</svg>\n"));
        assert_eq!(made.matches("(Pica").count(), objects);
        let has_title = made.contains("<title>A &amp; B</title>");
        assert_eq!(has_title, objects > 0, "{extra:?}");
    }
}

#[test]
fn collage_has_a_picture_behind_the_birds() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    let bird = folder.analyzed(&["a.jpg"]);
    let green = image::Rgb([10, 200, 30]);
    let own = image::RgbImage::from_pixel(60, 40, green);
    own.save(folder.path("own.png")).unwrap();
    // In a layout and in a pattern.
    for layout in ["--layout=packed", "--layout=rosette"] {
        // The name of the background, and the color of the corner.
        let make = |background: &str| {
            let options = ["collage", bird, "--size=300x200", layout, background];
            let told = folder.json(&options);
            let made = image::open(folder.path("collage.png")).unwrap();
            assert_eq!(made.color(), image::ColorType::Rgb8);
            let corner = *made.into_rgb8().get_pixel(0, 0);
            (told[0]["collage"]["background"].clone(), corner)
        };
        assert_eq!(make("--background=own.png"), (Value::Null, green));
        let [r, g, b] = make("--background=night").1 .0;
        assert!(r < g && g < b && b < 140, "{r} {g} {b}");
        let fade = make("--background=#0a1e50 to white").1 .0;
        assert!(fade
            .iter()
            .zip([10, 30, 80])
            .all(|(is, top)| is.abs_diff(top) < 4));
        // The one that beaker has chosen can be repeated by its name.
        let (name, chosen) = make("--background=picture");
        assert_eq!(
            make(&format!("--background={}", name.as_str().unwrap())),
            (name, chosen)
        );
    }
    for (wrong, status) in [
        (&["--background=sea", "--print=inks"][..], 2),
        (&["--background=sea", "--layout=escher"], 2),
        (&["--background=picture", "--print=inks"], 2),
        (&["--background=blue to white", "--print=inks"], 2),
        (&["--background=blue to sea"], 2),
        (&["--background=seaside"], 2),
        (&["--background=missing.jpg"], 1),
    ] {
        let told = folder.beaker(&[&["collage", "a.jpg"], wrong].concat());
        assert_eq!(told.status.code(), Some(status), "{wrong:?}");
    }
}

#[test]
fn collage_can_be_a_scene_as_in_an_animation() {
    let folder = Folder::with(&[(ONE, "a.jpg"), ("example-2-birds.jpg", "b.jpg")]);
    let birds = folder.analyzed(&["a.jpg", "b.jpg"]);
    let options = [birds, "--background=sea", "--seed=3"];
    let collage = &["collage", "--layout=scene", "--size=600x400"][..];
    let told = folder.json(&[collage, &options].concat());
    let made = image::open(folder.path("collage.png")).unwrap();
    assert_eq!((made.width(), made.height()), (600, 400));
    assert_eq!(made.color(), image::ColorType::Rgb8);
    let moves = folder.json(&[SHORT, &options[..]].concat());
    for (photo, other) in told.iter().zip(&moves) {
        let (scene, film) = (&photo["collage"], &other["animation"]);
        assert_eq!([&scene["background"], &film["background"]], ["sea", "sea"]);
        // Both have the same birds.
        let [places, birds] = [&scene["places"], &film["birds"]].map(|list| list.as_array());
        assert_eq!(places.unwrap().len(), birds.unwrap().len(), "{scene}");
        for place in places.unwrap() {
            let side = |name: &str| place[name].as_u64().unwrap();
            assert!(side("x") + side("width") <= 600 && side("y") + side("height") <= 400);
        }
    }

    // The size changes nothing else.
    let large = ["collage", "--layout=scene", "--size=1500x1000"];
    let large = folder.json(&[&large, &options[..]].concat());
    let sides = |photo: &Value, times: f64| {
        let places = photo["collage"]["places"].as_array().unwrap();
        let sides = places.iter().flat_map(|place| {
            ["x", "y", "width", "height"].map(|side| place[side].as_f64().unwrap() * times)
        });
        Vec::from_iter(sides)
    };
    for (small, large) in told.iter().zip(&large) {
        let [small, large] = [sides(small, 1.0), sides(large, 0.4)];
        assert_eq!(small.len(), large.len());
        let mut off = small.iter().zip(&large).map(|(a, b)| (a - b).abs());
        assert!(off.all(|off| off < 4.0), "{small:?} {large:?}");
    }

    // Beaker chooses a picture in which birds have places, and the same one can be chosen by its name.
    let make = |options: &[&str]| {
        let all = [collage, &[birds], options].concat();
        let name = folder.json(&all)[0]["collage"]["background"].clone();
        (name, fs::read(folder.path("collage.png")).unwrap())
    };
    let (name, chosen) = make(&[]);
    let option = format!("--background={}", name.as_str().unwrap());
    assert_eq!(make(&[&option]), (name, chosen));

    let page = [
        "--credits=credits.png",
        "-o=scene.svg",
        "--background=dunes",
    ];
    let told = folder.json(&[collage, &[birds], &page].concat());
    assert_eq!(told[0]["collage"]["credits_files"], json!(["credits.png"]));
    assert!(fs::read_to_string(folder.path("scene.svg"))
        .unwrap()
        .contains("<image"));

    for (wrong, why) in [
        (
            &["--background=white"][..],
            "a scene needs a --background with sky, water or ground",
        ),
        (
            &["--background=transparent"],
            "a scene needs a --background",
        ),
        (
            &["--background=snow"],
            "birds have no places in this --background",
        ),
        (
            &["--gaze=in", "--spacing=3"],
            "leave out --gaze and --spacing",
        ),
        (&["--border=2"], "leave out --border"),
        (&["--title=Birds"], "a scene has no --title yet"),
        (&["--print=inks"], "a scene cannot be a print"),
        (&["--decorations=moon"], "birds can't sit on the moon"),
        (&["--adjust=rings=2"], "this --layout has no rings"),
        (
            &["--main=a.jpg"],
            "--main needs a layout with a special bird",
        ),
    ] {
        let told = folder.beaker(&[&["collage", "a.jpg", "--layout=scene"], wrong].concat());
        assert_eq!(told.status.code(), Some(2), "{wrong:?}");
        let told = String::from_utf8_lossy(&told.stderr).into_owned();
        assert!(told.contains(why), "{wrong:?}: {told}");
    }
    // These ask for what a scene has anyway.
    folder.json(&[collage, &[birds, "--border=0", "--shadow=0"]].concat());
}

#[test]
fn collage_has_decorations_that_are_no_birds() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    // A pale color is chosen for the birds, not for the decorations.
    let make = |options: &[&str]| {
        let all = [&["collage", "a.jpg", "--size=600x400"], options].concat();
        let told = folder.json(&all);
        let made = image::open(folder.path("collage.png")).unwrap();
        (told[0]["collage"].clone(), made.into_rgb8())
    };
    let (of_bird, plain) = make(&["--layout=packed"]);
    let (mut told, decorated) = make(&["--decorations=reeds,moon"]);
    // The page with the credits needs the species and the joints of the birds, but the collage stays the same.
    let (mut with_page, same) = make(&["--decorations=reeds,moon", "--credits=page.pdf"]);
    assert!(same == decorated);
    let pages = with_page.as_object_mut().unwrap().remove("credits_files");
    assert_eq!(pages, Some(json!(["page.pdf"])));
    assert_eq!(with_page, told);
    let page = fs::read(folder.path("page.pdf")).unwrap();
    assert!(page.starts_with(b"%PDF-"));
    let mut taken = |field: &str| told.as_object_mut().unwrap().remove(field).unwrap();
    assert_eq!(taken("decorations"), json!(["reeds", "moon"]));
    let credits = taken("credits");
    assert_eq!(credits[0]["title"], "Yellow-breasted Rail");
    assert_eq!(credits[1]["author"], "Lewis M. Rutherfurd");
    assert_eq!(told, of_bird);
    let pairs = plain.pixels().zip(decorated.pixels());
    let changed = pairs.filter(|(a, b)| a != b).count();
    assert!((5_000..90_000).contains(&changed), "{changed}");
    // Those that beaker has chosen can be repeated by their names.
    let (told, suiting) = make(&["--decorations=auto"]);
    let named = told["decorations"].as_array().unwrap().iter();
    let named = Vec::from_iter(named.map(|name| name.as_str().unwrap()));
    let named = format!("--decorations={}", named.join(","));
    assert!(make(&[&named]) == (told, suiting.clone()));
    assert!(suiting != plain && suiting != decorated);
    let words = folder.beaker(&[
        "collage",
        "a.jpg",
        "--decorations=Kite,fern,shells",
        "--print=cyanotype",
    ]);
    let words = String::from_utf8(words.stdout).unwrap();
    assert!(
        words.contains("1 bird, a kite, a fern and shells on"),
        "{words}"
    );
    for wrong in [
        &["--decorations=palm"][..],
        &["--decorations=moon", "--layout=escher"],
        &["--decorations=moon", "--layout=repeat"],
    ] {
        let told = folder.beaker(&[&["collage", "a.jpg"], wrong].concat());
        assert_eq!(told.status.code(), Some(2), "{wrong:?}");
    }
}

#[test]
fn collage_puts_birds_on_a_bough() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    let bird = folder.analyzed(&["a.jpg"]);
    let make = |options: &[&str]| {
        let all = ["collage", bird, "--size=600x400", "--layout=branch"];
        let told = folder.json(&[&all, options].concat());
        let made = image::open(folder.path("collage.png")).unwrap();
        (told[0]["collage"].clone(), made.into_rgb8())
    };
    // The painting and the plant that beaker has chosen can be repeated by their names.
    let (told, made) = make(&[]);
    let background = told["background"].as_str().expect("it has a painted sky");
    let plants = told["decorations"].as_array().unwrap();
    let [plant] = &plants[..] else {
        panic!("one bird has one bough: {plants:?}");
    };
    let background = format!("--background={background}");
    let plant = format!("--adjust=bough={}", plant.as_str().unwrap());
    assert!(make(&[&background, &plant]) == (told, made));
    let (told, _) = make(&["--background=white", "--adjust=bough=alder,second=log"]);
    assert_eq!(told["decorations"], json!(["alder", "log"]));
    assert_eq!(told["background"], Value::Null);
}

#[test]
fn collage_repeats_a_piece_that_is_chosen_by_hand() {
    let folder = Folder::with(&[(ONE, "a.jpg"), (ONE, "b.jpg")]);
    let bird = folder.analyzed(&["a.jpg"]);
    let make = |options: &[&str]| {
        folder.json(&[&["collage", bird, "--size=300x200"], options].concat());
        image::open(folder.path("collage.png")).unwrap()
    };
    // On a plain color, it is the same part of the photo.
    for layout in ["--layout=flower", "--layout=tiles"] {
        for paper in ["--background=auto", "--background=white"] {
            let made = [
                &[][..],
                &["--piece=0.7,0.35,0.2,180"],
                &["--piece=0.7,0.35,0.2,-270"],
            ];
            let made = made.map(|piece| make(&[&[layout, paper], piece].concat()));
            assert!(made[0] != made[1], "{layout} {paper}");
            assert!(made[1] != made[2], "{layout} {paper}");
        }
    }
    let squares = make(&["--layout=tiles", "--piece=0.7,0.35,0.2,180,p4m"]);
    assert!(squares != make(&["--layout=tiles", "--piece=0.7,0.35,0.2,180"]));
    for wrong in [
        &["--piece=0.7,0.35,0.2,180"][..],
        &["--layout=flower", "--piece=0.7,0.35,0.2"],
        &["--layout=flower", "--piece=0.7,0.35,0,180"],
        &["--layout=tiles", "--piece=0.7,0.35,0.2,180,p7"],
        &["--layout=flower", "--piece=0.7,0.35,0.2,180", "b.jpg"],
    ] {
        let told = folder.beaker(&[&["collage", "a.jpg"], wrong].concat());
        assert_eq!(told.status.code(), Some(2), "{wrong:?}");
    }
}

#[test]
fn collage_keeps_the_colors_of_cutouts() {
    let folder = Folder::new();
    // Dark, with a yellow rim that one can see through.
    // It has many pixels, because the birds of a small collage are enlarged.
    let cutout = image::RgbaImage::from_fn(1600, 1600, |x, y| {
        image::Rgba(match (x as f32 - 799.5).hypot(y as f32 - 799.5) {
            distance if distance < 780.0 => [40, 40, 40, 255],
            distance if distance < 800.0 => [250, 220, 0, 120],
            _ => [0; 4],
        })
    });
    cutout.save(folder.path("disc.png")).unwrap();
    let plain = ["--background=transparent", "--border=0", "--shadow=0"];
    let command = ["collage", "disc.png", "--layout=packed"];
    let told = folder.json(&[&command[..], &plain].concat());
    let [left, top] =
        ["x", "y"].map(|side| told[0]["collage"]["places"][0][side].as_u64().unwrap() as u32);
    let collage = image::open(folder.path("collage.png")).unwrap();
    for (x, y, pixel) in cutout.enumerate_pixels().filter(|p| p.2 .0[3] > 0) {
        let made = collage.get_pixel(left + x, top + y);
        let is_near = |(a, b): (&u8, &u8)| a.abs_diff(*b) < 4;
        assert!(
            made.0.iter().zip(&pixel.0).all(is_near),
            "{made:?} {pixel:?}"
        );
    }
}

#[test]
fn collage_never_replaces_a_photo_and_needs_a_bird() {
    let folder = Folder::with(&[(ONE, "a.jpg"), (ONE, "b.jpg")]);
    let before = fs::read(folder.path("b.jpg")).unwrap();
    // The arguments after the shell has expanded `-o *.jpg`.
    for (output, code, hint) in [
        ("b.jpg", 1, "beaker only overwrites its own files"),
        ("c.gif", 2, "name the picture to make"),
        ("folder", 2, "name the picture to make"),
    ] {
        let told = folder.beaker(&["collage", "a.jpg", "-o", output]);
        assert_eq!(told.status.code(), Some(code));
        assert!(errors(&told).contains(hint), "{}", errors(&told));
    }
    assert_eq!(fs::read(folder.path("b.jpg")).unwrap(), before);

    let picture = image::DynamicImage::new_rgb8(400, 300);
    beaker::outputs::save(&folder.path("old.png"), &picture, None, |_| true).unwrap();
    let told = folder.beaker(&["collage", "old.png", "-o", "old.png"]);
    assert_eq!(told.status.code(), Some(1));
    assert!(errors(&told).contains("one of the input photos"));
    fs::remove_file(folder.path("old.png")).unwrap();

    image::RgbImage::from_pixel(400, 300, image::Rgb([90, 120, 160]))
        .save(folder.path("sky.png"))
        .unwrap();
    let told = folder.beaker(&["collage", "--json", "sky.png"]);
    assert_eq!(told.status.code(), Some(1));
    assert!(errors(&told).contains("no birds"), "{}", errors(&told));
    assert_eq!(lines(&told)[0]["collage"], Value::Null, "there is none");
    assert_eq!(folder.files(), ["a.jpg", "b.jpg", "sky.png"]);
}

/// A short and small animation, so that the tests are fast.
const SHORT: &[&str] = &["animate", "--seconds=2", "--size=240x160"];

#[test]
fn animate_makes_a_scene_and_says_why_birds_do_what_they_do() {
    let folder = Folder::with(&[(ONE, "a.jpg"), ("example-2-birds.jpg", "b.jpg")]);
    let make = |photos: &str, options: &[&str]| {
        let told = folder.json(&[SHORT, &[photos], options].concat());
        (told, fs::read(folder.path("animation.gif")).unwrap())
    };
    let birds = folder.analyzed(&["."]);
    let (told, first) = make(birds, &[]);
    assert_eq!(told.len(), 2);
    for photo in &told {
        let its = &photo["animation"];
        assert_eq!(its["file"], "animation.gif");
        assert!(its["background"].is_string(), "{its}");
        assert!(its["reasons"][0]["so"].is_string(), "{its}");
        // All birds are on the ground. Each has a reason for what it does, or for being left out.
        let birds = its["birds"].as_array().unwrap();
        let why = match birds.first() {
            Some(bird) => {
                assert!(bird["verb"].is_string() && bird["name"].is_string());
                assert_eq!(bird["place"], Value::Null);
                &bird["reasons"][0]
            }
            None => &its["left_out"][0],
        };
        assert!(why["known"].is_string() && why["from"].is_string(), "{its}");
    }
    let mut file = gif::DecodeOptions::new().read_info(&first[..]).unwrap();
    assert_eq!((file.width(), file.height()), (240, 160));
    // In hundredths of a second. A frame that is the same as the one before only makes that one longer.
    let mut time = 0;
    while let Some(frame) = file.read_next_frame().unwrap() {
        time += frame.delay;
    }
    assert_eq!((time, file.repeat()), (200, gif::Repeat::Infinite));

    // Now the animation lies among the photos. They give the same one as the records, and other options give another one.
    let (again, second) = make(".", &[]);
    assert_eq!(again, told);
    assert!(
        first == second,
        "the same birds and options give the same file"
    );
    assert_ne!(first, make(birds, &["--explain"]).1);
    assert_ne!(first, make(birds, &["--seed=1"]).1);
    // Without any input, nothing changes. Food can be seen wherever it lies.
    let food = folder.path("food.json");
    let input = format!("--input={}", food.display());
    fs::write(&food, "[]").unwrap();
    assert!(first == make(birds, &[&input]).1);
    fs::write(&food, r#"[[3,{"handful":{"x":0.7,"y":0.8}}]]"#).unwrap();
    assert!(first != make(birds, &[&input]).1);
    let options = ["--plot=rest", "--background=sea", "--no-names"];
    let (told, _) = make(birds, &options);
    assert_eq!(told[0]["animation"]["background"], "sea");
    assert_eq!(told[0]["animation"]["birds"][0]["name"], Value::Null);

    // Two seconds are too short for more to happen.
    let longer = |options: &[&str]| {
        let size = ["animate", "--seconds=4", "--size=240x160", birds];
        let told = folder.json(&[&size, options].concat());
        let film = fs::read(folder.path("animation.gif")).unwrap();
        (told[0]["made_by"]["animate"].clone(), film)
    };
    let (options, lively) = longer(&["--often=10"]);
    assert_eq!(options["often"], 10.0);
    assert_eq!(options["much"], Value::Null, "{options}");
    for (option, name, value) in [
        ("--much=0", "much", 0.0),
        ("--speed=2", "speed", 2.0),
        ("--wind=3", "wind", 3.0),
        ("--often=0", "often", 0.0),
    ] {
        let (options, film) = longer(&["--often=10", option]);
        assert_eq!(options[name], value, "{options}");
        assert!(lively != film, "{option}");
    }

    let one = folder.analyzed(&["a.jpg"]);
    let told = folder.beaker(&[SHORT, &[one, "--no-names", "-o", "-"]].concat());
    assert!(told.stdout.starts_with(b"GIF89a"));
    let told = errors(&told);
    assert!(
        told.contains("1 bird for 2 seconds, saved to stdout"),
        "{told}"
    );
    assert!(
        told.contains("bird: ") && told.contains("(on the ground, ") && told.contains("% sure)"),
        "{told}"
    );
    // For a website
    for (name, begins) in [
        ("birds.js", "/* Animation of 1 bird"),
        ("birds.html", "<!DOCTYPE html>"),
    ] {
        let told = folder.json(&[SHORT, &[one, "-o", name]].concat());
        assert_eq!(told[0]["animation"]["file"], name);
        let text = fs::read_to_string(folder.path(name)).unwrap();
        assert!(
            text.starts_with(begins) && text.contains("Animation of 1 bird: "),
            "{}",
            &text[..300]
        );
    }

    // Two photos from the same moment show the same bird.
    let record = fs::read_to_string(folder.path(one)).unwrap();
    fs::copy(folder.path("a.jpg"), folder.path("c.jpg")).unwrap();
    let both = record.clone() + &record.replace("a.jpg", "c.jpg");
    fs::write(folder.path("both.jsonl"), both).unwrap();
    let told = folder.json(&[SHORT, &["both.jsonl"]].concat());
    let count = |photo: &Value| photo["animation"]["birds"].as_array().unwrap().len();
    assert_eq!((count(&told[0]), count(&told[1])), (1, 0));
    let why = &told[1]["animation"]["left_out"][0]["text"];
    let expected = "Not in the scene, because you have a better photo from the same moment.";
    assert_eq!(why, expected);
}

#[test]
fn animate_lets_people_say_how_a_single_bird_moves() {
    let folder = Folder::with(&[(ONE, "a.jpg"), ("example-2-birds.jpg", "b.jpg")]);
    let birds = folder.analyzed(&["a.jpg", "b.jpg"]);
    let make = |options: &[&str]| {
        let told = folder.json(&[SHORT, &[birds], options].concat());
        (told, fs::read(folder.path("animation.gif")).unwrap())
    };
    for layout in [&[][..], &["--layout=ring"]] {
        let (_, usual) = make(layout);
        let (told, lively) = make(&[layout, &["--often=./a.jpg=10", "--much=a.jpg=1.3"]].concat());
        assert!(usual != lively, "{layout:?}");
        let birds = told[0]["animation"]["birds"].as_array().unwrap();
        assert!(!birds.is_empty());
        for bird in birds {
            assert_eq!(bird["wish"], json!({"often": 10.0, "much": 1.3}));
        }
        // It isn't true of the others.
        for bird in told[1]["animation"]["birds"].as_array().unwrap() {
            assert_eq!(bird["wish"], Value::Null);
        }
        assert_eq!(told[0]["made_by"]["animate"]["often"], Value::Null);
    }
    // If there is only room for one, it is the one of which somebody has said how it moves.
    for (k, option) in ["--much=a.jpg=0.5", "--much=b.jpg=0.5"].iter().enumerate() {
        let (told, _) = make(&["--birds=1", option]);
        let shown = [0, 1].map(|photo| told[photo]["animation"]["birds"] != json!([]));
        assert_eq!(shown, [k == 0, k == 1]);
    }
    // The photo shows it on the ground, where it can choose between three ways.
    let (told, usual) = make(&["--way=a.jpg=stay", "--side=a.jpg=left"]);
    let bird = &told[0]["animation"]["birds"][0];
    assert_eq!(bird["way"], "stay", "{bird}");
    assert_eq!(
        bird["ways"],
        json!(["wander", "walk", "stay", "leave"]),
        "{bird}"
    );
    assert_eq!(bird["wish"]["side"], "left", "{bird}");
    let (_, other) = make(&["--way=a.jpg=stay", "--side=a.jpg=right"]);
    assert!(usual != other);
    let told = folder.beaker(&[SHORT, &[birds, "--way=a.jpg=circle"]].concat());
    assert!(told.status.success());
    let hint = "the bird can only wander or walk or stay or leave";
    assert!(errors(&told).contains(hint), "{}", errors(&told));
    // It can also fly away and come back, and the output says when.
    for layout in [&[][..], &["--layout=ring"]] {
        let leaves = [
            "animate",
            "--seconds=8",
            "--size=240x160",
            "--way=a.jpg=leave",
        ];
        let told = folder.json(&[&leaves[..], &[birds], layout].concat());
        let bird = &told[0]["animation"]["birds"][0];
        assert_eq!(bird["way"], "leave", "{bird}");
        assert_eq!(bird["reasons"][0]["from"], "person", "{bird}");
        let events = bird["events"].as_array().unwrap().iter();
        let texts = Vec::from_iter(events.map(|event| event["text"].as_str().unwrap()));
        assert_eq!(texts, ["Flies away", "Comes back"]);
    }
    for (option, hint) in [
        ("--often=c.jpg=2", "no such photo"),
        ("--much=a.jpg=2", "from 0 to 1.5"),
        ("--often=b.jpg=2", "not one of the PHOTOS"),
        ("--side=b.jpg=left", "not one of the PHOTOS"),
        ("--way=a.jpg=dance", "one of circle, pass"),
        ("--way=walk", "such as osprey.jpg=circle"),
    ] {
        let told = folder.beaker(&["animate", "a.jpg", option]);
        assert_eq!(told.status.code(), Some(2));
        assert!(errors(&told).contains(hint), "{}", errors(&told));
    }
}

#[test]
fn animate_follows_a_plan() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    save_two_birds(&folder.path("b.jpg"));
    fs::create_dir(folder.path("plans")).unwrap();
    let plan = |plan: &Value| fs::write(folder.path("plans/plan.json"), plan.to_string()).unwrap();
    let film = || fs::read(folder.path("animation.gif")).unwrap();
    let size = || {
        let film = film();
        let film = gif::DecodeOptions::new().read_info(&film[..]).unwrap();
        (film.width(), film.height())
    };
    let birds = |told: &Value| told["animation"]["birds"].as_array().unwrap().clone();

    // An empty plan changes nothing.
    let known = folder.analyzed(&["a.jpg", "b.jpg"]);
    let follow = ["animate", "--plan=plans/plan.json", known];
    folder.json(&[SHORT, &[known]].concat());
    let usual = film();
    plan(&json!({}));
    folder.json(&[&follow[..], &SHORT[1..]].concat());
    assert!(film() == usual);

    // It says the same as the options, and the same bird can be there twice. Paths begin where the plan is.
    let two = json!({
        "size": [240, 160], "seconds": 2, "plot": "rest", "much": 0.5,
        "birds": {
            "one": {"photo": "../a.jpg", "side": "left", "often": 2},
            "other": {"photo": "../a.jpg", "side": "right", "way": "stay"},
        }
    });
    plan(&two);
    let told = folder.json(&follow);
    assert_eq!((told.len(), size()), (1, (240, 160)));
    let [one, other] = &birds(&told[0])[..] else {
        panic!("{}", told[0]);
    };
    assert_eq!(
        one["wish"],
        json!({"often": 2.0, "much": 1.0, "side": "left"})
    );
    assert_eq!(
        (&other["wish"]["side"], &other["way"]),
        (&json!("right"), &json!("stay"))
    );
    assert_eq!(told[0]["made_by"]["animate"]["much"], 0.5);

    // The other photo is only used if somebody asks for more birds. An option has priority.
    let told = folder.json(&[&follow[..], &["--size=200x160", "--much=1.5"]].concat());
    assert_eq!((told.len(), size()), (1, (200, 160)));
    assert_eq!(told[0]["made_by"]["animate"]["much"], 1.5);
    let told = folder.json(&[&follow[..], &["--birds=3"]].concat());
    let count = Vec::from_iter(told.iter().map(|photo| birds(photo).len()));
    assert_eq!(count, [2, 1], "{told:?}");

    // From a pipe, paths begin in the current directory.
    let goose = json!({"size": [240, 160], "seconds": 2, "birds": {"bird": {"photo": "a.jpg"}}});
    let input = goose.to_string();
    let told = fed(
        &folder,
        &["animate", "--plan=-", "--json"],
        input.as_bytes(),
    );
    assert!(told.status.success(), "{}", errors(&told));
    assert_eq!(birds(&lines(&told)[0]).len(), 1);

    // What is wrong in the plan itself is found before the photos are searched for birds.
    for (wrong, hint) in [
        (json!({"brids": {}}), "unknown field `brids`"),
        (
            json!({"birds": {"it": {"photo": "../a.jpg", "sied": "left"}}}),
            "unknown field `sied`",
        ),
        (
            json!({"seconds": 1}),
            "seconds: expected a number from 2 to 180",
        ),
        (
            json!({"birds": {"it": {"photo": "../c.jpg"}}}),
            "it: no such photo",
        ),
        (
            json!({"part": [0.5, 0.0, 0.1, 1.0]}),
            "part: expected the left, top, right and bottom edge",
        ),
        (
            json!({"birds": {"it": {"photo": "../a.jpg", "scale": 9}}}),
            "it: expected a number from 0.2 to 5",
        ),
    ] {
        plan(&wrong);
        let told = folder.beaker(&follow);
        assert!(errors(&told).contains(hint), "{}", errors(&told));
        assert!(!told.status.success(), "{wrong}");
    }
    // All mistakes about the birds are reported at once.
    for (wrong, hints) in [
        (
            json!({"birds": {
                "two": {"photo": "../b.jpg"},
                "none": {"photo": "../a.jpg", "bird": [0.0, 0.0]},
            }}),
            &[
                "b.jpg, so say with \"bird\" which one: [0.26, 0.",
                "none: no bird at [0, 0]",
            ][..],
        ),
        (
            json!({"background": "farm", "birds": {
                "away": {"photo": "../a.jpg", "acts": [{"time": 90, "does": "leave"}]},
                "look": {"photo": "../a.jpg", "acts": [{"time": 1, "does": "look"}]},
                "sit": {"photo": "../a.jpg", "on": "bough"},
            }}),
            &[
                "away: there is no second 90 in a film of",
                "look: \"look\" needs \"to\"",
                "sit: nothing in the background is called \"bough\", only \"ridge\", \"ground\"",
            ],
        ),
        (
            json!({"seconds": 2, "birds": {
                "turn": {"photo": "../a.jpg", "way": "circle"},
                "fly": {"photo": "../a.jpg", "flying": "../a.jpg"},
            }}),
            &[
                "turn can't circle: here, the bird can only wander or walk or stay",
                "fly can't leave: it has to sit, stand or swim in the first photo",
            ],
        ),
    ] {
        plan(&wrong);
        let told = folder.beaker(&follow);
        for hint in hints {
            assert!(errors(&told).contains(hint), "{}", errors(&told));
        }
        assert!(!told.status.success(), "{wrong}");
    }
}

#[test]
fn a_scene_comes_back_when_its_files_and_names_have_changed() {
    let folder = Folder::with(&[(ONE, "a.jpg"), (ONE, "z.jpg")]);
    save_two_birds(&folder.path("b.jpg"));
    save_two_birds(&folder.path("c.jpg"));
    let known = folder.analyzed(&["a.jpg", "b.jpg", "c.jpg", "z.jpg"]);
    let film = |birds: Value| {
        let plan = json!({"size": [240, 160], "seconds": 3, "plot": "roam", "birds": birds});
        fs::write(folder.path("plan.json"), plan.to_string()).unwrap();
        let told = folder.json(&["animate", "--plan=plan.json", known]);
        let photos = told.iter().map(|photo| &photo["animation"]["birds"]);
        let birds = photos.flat_map(|birds| birds.as_array().unwrap());
        let seeds = Vec::from_iter(birds.map(|bird| bird["seed"].as_u64().unwrap()));
        (seeds, fs::read(folder.path("animation.gif")).unwrap())
    };
    // The two birds of a photo are in the order of their names.
    let (left, right) = ([0.26, 0.5], [0.74, 0.5]);
    let (seeds, before) = film(json!({
        "crow": {"photo": "a.jpg"},
        "left": {"photo": "b.jpg", "bird": left},
        "right": {"photo": "b.jpg", "bird": right},
    }));
    let [crow, one, two] = seeds[..] else {
        panic!("{seeds:?}");
    };
    // Programs such as jq calculate with them.
    assert!(seeds.iter().all(|seed| *seed <= u32::MAX.into()));
    let (seeds, after) = film(json!({
        "1": {"photo": "c.jpg", "bird": right, "seed": two},
        "2": {"photo": "c.jpg", "bird": left, "seed": one},
        "3": {"photo": "z.jpg", "seed": crow},
    }));
    assert_eq!(seeds, [two, one, crow]);
    assert!(after == before);
    // Otherwise, the new names decide.
    let (seeds, other) = film(json!({
        "1": {"photo": "c.jpg", "bird": right},
        "2": {"photo": "c.jpg", "bird": left},
        "3": {"photo": "z.jpg"},
    }));
    assert!(seeds.iter().all(|seed| ![crow, one, two].contains(seed)));
    assert!(other != before);
}

#[test]
fn a_plan_says_where_the_birds_are() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    let known = folder.analyzed(&["a.jpg"]);
    let follow = ["animate", "--plan=-", "--json", known];
    let animate = |plan: &Value| {
        let told = fed(&folder, &follow, plan.to_string().as_bytes());
        assert!(told.status.success(), "{}", errors(&told));
        lines(&told)[0]["animation"]["birds"].clone()
    };
    let mut plan = json!({
        "size": [240, 320], "seconds": 2, "background": "farm", "part": [0.5, 0.1, 0.9, 0.9],
        "birds": {
            "low": {"photo": "a.jpg", "on": "ground", "at": [0.7, 0.8], "faces": "left"},
            "high": {"photo": "a.jpg", "on": "ridge", "at": 0.7, "scale": 1.5},
        }
    });
    let birds = animate(&plan);
    assert_eq!([&birds[0]["way"], &birds[1]["way"]], ["sit", "stay"]);
    let film = fs::read(folder.path("animation.gif")).unwrap();
    plan["birds"]["low"]["at"] = json!([0.6, 0.8]);
    animate(&plan);
    assert!(film != fs::read(folder.path("animation.gif")).unwrap());

    // Anywhere else, beaker does it as well, and only remarks what may surprise somebody.
    plan["birds"] = json!({
        "sky": {"photo": "a.jpg", "at": [0.7, 0.2], "height": 0.2, "way": "walk"},
        "hill": {"photo": "a.jpg", "on": "ground", "at": [0.6, 0.2]},
        "lake": {"photo": "a.jpg", "on": "water", "at": [0.6, 0.85]},
        "out": {"photo": "a.jpg", "at": [0.1, 0.5]},
    });
    let told = fed(&folder, &follow, plan.to_string().as_bytes());
    let said = errors(&told);
    assert!(told.status.success(), "{said}");
    let birds = &lines(&told)[0]["animation"]["birds"];
    assert_eq!(birds.as_array().unwrap().len(), 4);
    for hint in [
        "sky: \"way\" has no effect",
        "hill: its place is above the horizon",
        "out: its place is outside",
    ] {
        assert!(said.contains(hint), "{said}");
    }
    assert!(!said.contains("lake"), "{said}");
}

#[test]
fn animate_lets_the_birds_of_a_collage_move_in_their_places() {
    let folder = Folder::with(&[("example-2-birds.jpg", "a.jpg"), (ONE, "b.jpg")]);
    let birds = folder.analyzed(&["a.jpg", "b.jpg"]);
    // The second command replaces the page of the first one.
    let layout = [birds, "--layout=ring", "--credits=page.pdf"];
    let moving = folder.json(&[SHORT, &layout].concat());
    let still = folder.json(&[&["collage", "--size=240x160"], &layout[..]].concat());
    for (moving, still) in moving.iter().zip(&still) {
        let birds = moving["animation"]["birds"].as_array().unwrap();
        let places = Vec::from_iter(birds.iter().map(|bird| bird["place"].clone()));
        assert_eq!(still["collage"]["places"], json!(places));
        for made in [&moving["animation"], &still["collage"]] {
            assert_eq!(made["credits_files"], json!(["page.pdf"]));
        }
        assert!(birds[0]["reasons"][0]["known"].is_string(), "{birds:?}");
        assert_eq!(birds[0]["verb"], Value::Null);
    }
    // The plants on which they sit move in the wind.
    let gif = |wind: &str| {
        let wind = format!("--wind={wind}");
        folder.json(&[SHORT, &[birds, "--layout=branch", "-o=branch.gif", &wind]].concat());
        fs::read(folder.path("branch.gif")).unwrap()
    };
    assert!(gif("0") != gif("1"));
    for (background, name) in [("white", false), ("picture", true)] {
        let background = format!("--background={background}");
        let last = [birds, "--layout=text", "--text=7", &background];
        let told = folder.json(&[SHORT, &last].concat());
        assert_eq!(told[0]["animation"]["background"].is_string(), name);
    }
}

#[test]
fn animate_finds_the_water_and_the_ground_in_an_own_photo() {
    let folder = Folder::with(&[(ONE, "a.jpg"), ("example-2-birds.jpg", "grass.jpg")]);
    fs::write(folder.path("lake.webp"), Scenery::Sunset.file()).unwrap();
    let bird = folder.analyzed(&["a.jpg"]);
    let animate = |options: &[&str]| folder.beaker(&[SHORT, &[bird], options].concat());

    let told = animate(&["--background=grass.jpg"]);
    let text = String::from_utf8(told.stdout.clone()).unwrap();
    assert!(
        text.starts_with("In grass.jpg, beaker found ground from "),
        "{text}"
    );
    assert!(text.contains("but no water"), "{text}");
    assert!(text.contains("(on the ground, "), "{text}");

    // The bird stands on the ground, and there is only water.
    let told = animate(&["--background=lake.webp", "--json"]);
    assert_eq!(told.status.code(), Some(1));
    let its = &lines(&told)[0]["animation"];
    assert_eq!(its["left_out"][0]["known"], "No ground marked");
    let mut stage = its["stage"].clone();
    let edges = [&stage["sky"], &stage["water"][0], &stage["water"][1]];
    let known = Stage::of(Scenery::Sunset);
    let [far, near] = known.water.unwrap();
    for (found, known) in edges.into_iter().zip([known.sky, far, near]) {
        let found = found.as_f64().unwrap();
        assert!((found - f64::from(known)).abs() < 0.03, "{stage}");
    }

    // Somebody can correct what beaker has found.
    stage["ground"] = json!([0.9, 1.0]);
    fs::write(folder.path("lake.json"), stage.to_string()).unwrap();
    let told = animate(&["--background=lake.webp", "--stage=lake.json", "--json"]);
    assert!(told.status.success(), "{}", errors(&told));
    let its = &lines(&told)[0]["animation"];
    assert_eq!(its["stage"], stage);
    assert_eq!(its["birds"].as_array().unwrap().len(), 1, "{its}");
}

#[test]
fn animate_says_where_the_plants_in_front_come_from() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    let scene = [folder.analyzed(&["a.jpg"]), "--background=marsh"];
    let credits = |options: &[&str]| {
        let told = folder.json(&[SHORT, &scene, options].concat());
        let its = &told[0]["animation"];
        assert_eq!(its["birds"].as_array().unwrap().len(), 1, "{its}");
        its["credits"].as_array().unwrap().clone()
    };
    let without = credits(&[]);
    let with = credits(&["--decorations=log"]);
    assert_eq!(with[..1], without[..]);
    let plants = Vec::from_iter(with[1..].iter().map(|one| (&one["role"], &one["name"])));
    assert_eq!(plants, [(&json!("decoration"), &json!("log"))]);

    let told = folder.beaker(&[SHORT, &scene, &["--decorations=moon"]].concat());
    assert_eq!(told.status.code(), Some(2));
    assert!(errors(&told).contains("birds can't sit on the moon"));
}

#[test]
fn animate_takes_the_description_of_an_own_photo() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    image::RgbImage::from_fn(600, 400, |_, y| {
        image::Rgb([90, 120, if y < 200 { 220 } else { 90 }])
    })
    .save(folder.path("meadow.png"))
    .unwrap();
    let bird = folder.analyzed(&["a.jpg"]);
    let animate = |options: &[&str]| folder.beaker(&[SHORT, &[bird, "--json"], options].concat());
    let own = "--background=meadow.png";
    fs::create_dir(folder.path("stages")).unwrap();
    for (stage, options, problem) in [
        (
            r#"{"sky":0.5,"ground":[0.7,1.0],"horizon":0.5}"#,
            &[own][..],
            None,
        ),
        (
            r#"{"photo":"../meadow.png","sky":0.5,"ground":[0.7,1.0]}"#,
            &[],
            None,
        ),
        (
            r#"{"sky":0.5,"ground":[0.7,1.0]}"#,
            &[],
            Some("say which photo"),
        ),
        (
            r#"{"sky":0.5,"ground":[700,1000]}"#,
            &[own],
            Some("from 0 to 1"),
        ),
        (
            r#"{"ground":[0.7,1.0]}"#,
            &[own],
            Some("missing field `sky`"),
        ),
        (
            r#"{"sky":0.5,"perchs":[]}"#,
            &[own],
            Some("unknown field `perchs`"),
        ),
        (
            r#"{"sky":0.5,"perches":[{"name":"ground","kind":"wall","line":[[0.1,0.4],[0.9,0.4]]}]}"#,
            &[own],
            Some("cannot be called \"ground\""),
        ),
        // The bird stands on the ground.
        (
            r#"{"sky":1.0}"#,
            &[own],
            Some("no bird has a place in the scene"),
        ),
        (
            r#"{"photo":"../a.jpg","sky":0.5,"ground":[0.7,1.0]}"#,
            &[],
            Some("in the background already"),
        ),
    ] {
        fs::write(folder.path("stages/meadow.json"), stage).unwrap();
        let told = animate(&[&["--stage=stages/meadow.json"], options].concat());
        match problem {
            None => {
                assert!(told.status.success(), "{}", errors(&told));
                let name = lines(&told)[0]["animation"]["background"].to_string();
                assert!(name.ends_with("meadow.png\""), "{name}");
            }
            Some(problem) => {
                assert_eq!(told.status.code(), Some(1), "{stage}");
                assert!(errors(&told).contains(problem), "{}", errors(&told));
            }
        }
        if problem.is_some_and(|problem| problem.contains("no bird has")) {
            // It still says why each bird was left out.
            let its = &lines(&told)[0]["animation"];
            assert_eq!(its["left_out"][0]["known"], "No ground marked");
            assert_eq!((&its["birds"], &its["file"]), (&json!([]), &Value::Null));
            let told = folder.beaker(&[SHORT, &[bird, own, "--stage=stages/meadow.json"]].concat());
            let text = String::from_utf8(told.stdout).unwrap();
            assert_eq!(text.trim(), "a.jpg: left out: no ground marked");
        }
    }
}

#[test]
fn results_in_the_input_need_no_models() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    let birds = folder.analyzed(&["a.jpg"]);
    for command in [SHORT, &["collage"], &["collage", "--layout=scene"]] {
        let made = |photo: &str| {
            let mut run = folder.command(&[command, &[photo]].concat());
            for model in ["DETECT", "IDENTIFY", "JOINTS"] {
                run.env(format!("BEAKER_{model}_MODEL_PATH"), "missing.onnx");
            }
            run.output().unwrap()
        };
        let told = made(birds);
        assert!(told.status.success(), "{command:?}: {}", errors(&told));
        assert!(errors(&made("a.jpg")).contains("missing.onnx"));
    }
}

#[test]
fn animate_ignores_names_in_the_input_if_it_should() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    let birds = folder.analyzed(&["a.jpg"]);
    let animate = |options: &[&str]| {
        let told = folder.json(&[SHORT, options].concat());
        told[0]["animation"].clone()
    };
    assert!(animate(&[birds])["birds"][0]["name"].is_string());
    let nameless = animate(&[birds, "--no-names"]);
    assert_eq!(nameless, animate(&["a.jpg", "--no-names"]));
}

#[test]
fn animate_knows_that_crops_of_a_photo_show_different_birds() {
    let folder = Folder::with(&[("example-2-birds.jpg", "a.jpg")]);
    assert!(folder
        .beaker(&["crop", "a.jpg", "-o", "crops"])
        .status
        .success());
    let told = folder.json(&[SHORT, &["crops"]].concat());
    // The edge of the first crop cuts its bird off, and the second one has both birds. None is left out as another shot of the
    // same bird.
    let [one, both] = [0, 1].map(|k| &told[k]["animation"]);
    assert_eq!(one["left_out"][0]["known"], "Cut off", "{told:?}");
    assert_eq!(both["birds"].as_array().unwrap().len(), 1, "{told:?}");
}

#[test]
fn animate_never_replaces_another_file_and_refuses_options_without_effect() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    fs::write(folder.path("mine.gif"), "GIF89a of somebody else").unwrap();
    for (options, code, hint) in [
        (
            &["-o", "mine.gif"][..],
            1,
            "beaker only overwrites its own files",
        ),
        (&["-o", "a.png"], 2, "end it in .gif"),
        (&["--background=transparent"], 2, "cannot be transparent"),
        (&["--background=white"], 2, "a scene needs a picture"),
        (&["--background=jungle"], 2, "only for collages"),
        (&["--text=7"], 2, "--text needs --layout text"),
        (&["--layout=text"], 2, "--text"),
        (&["--layout=rosette"], 2, "rosette"),
        (&["--layout=ring", "--wind=2"], 2, "--layout branch"),
        (&["--layout=ring", "--plot=rest"], 2, "cannot be used with"),
        (
            &["--stage=a.json", "--background=sky"],
            2,
            "a photo of your own",
        ),
        (&["--size=3000x100"], 2, "at most 2000"),
        (&["--seconds=1"], 2, "2"),
        (&["--seconds=61"], 2, "at most 60 seconds"),
        (&["--often=11"], 2, "from 0 to 10"),
        (&["--speed=0"], 2, "from 0.25 to 2"),
    ] {
        let told = folder.beaker(&[&["animate", "a.jpg"], options].concat());
        assert_eq!(told.status.code(), Some(code), "{options:?}");
        assert!(errors(&told).contains(hint), "{}", errors(&told));
    }
    assert_eq!(folder.files(), ["a.jpg", "mine.gif"]);
}

/// The file of beaker's own model for `role`.
fn own_model(role: Role) -> String {
    let file = locate(role, &Choice::from_env(role), &Watch::default()).unwrap();
    file.path.to_str().unwrap().to_string()
}

#[test]
fn a_model_for_another_job_is_refused() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    for (command, other) in [
        ("quality", Role::Detect),
        ("quality", Role::Cutout),
        ("detect", Role::Quality),
        ("cutout", Role::Detect),
        ("identify", Role::Detect),
        ("identify", Role::Quality),
    ] {
        let output = folder.beaker(&[command, "--model-path", &own_model(other), "a.jpg"]);
        assert!(!output.status.success(), "{command} took {other:?}");
        assert!(output.stdout.is_empty());
    }
}

#[test]
fn records_say_how_their_results_were_computed() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    let own = fs::read(own_model(Role::Quality)).unwrap();
    fs::write(folder.path("renamed.onnx"), &own).unwrap();
    // The same model with one more entry in its metadata
    let entry = b"\x72\x06\x0a\x01x\x12\x01y";
    fs::write(folder.path("mine.onnx"), [&own, &entry[..]].concat()).unwrap();
    let with =
        |model: &str| serde_json::json!({ "version": env!("CARGO_PKG_VERSION"), "model": model });
    let own = |role: Role| with(default_model(role).name);

    let expected = serde_json::json!({ "quality": own(Role::Quality) });
    let renamed = &folder.json(&["quality", "--model-path=renamed.onnx", "a.jpg"])[0];
    assert_eq!(renamed["made_by"], expected, "it is the same model");

    // Each command only changes its own entry.
    let steps: [&[&str]; 6] = [
        &["detect", "--confidence=0.3", "--small-birds", "a.jpg"],
        &["quality", "--model-path=mine.onnx"],
        &["collage", "-o", "collage.png"],
        &[SHORT, &["--no-names"]].concat(),
        &["quality"],
        &["identify", "--accuracy=95"],
    ];
    let (mut all, mut record) = (Vec::new(), Vec::new());
    for step in steps {
        let output = fed(&folder, &[step, &["--json"]].concat(), &record);
        assert!(output.status.success(), "{}", errors(&output));
        all.push(lines(&output)[0]["made_by"].clone());
        record = output.stdout;
    }
    let mut expected = serde_json::json!({ "detect": own(Role::Detect) });
    expected["detect"]["confidence"] = serde_json::json!(0.3);
    expected["detect"]["small_birds"] = serde_json::json!(true);
    assert_eq!(all[0], expected);
    let mine = all[1]["quality"]["model"].as_str().unwrap();
    let md5 = mine.strip_prefix("mine-").unwrap();
    assert!(md5.len() == 32 && !own_model(Role::Quality).contains(md5));
    expected["quality"] = with(mine);
    expected["collage"] = own(Role::Cutout);
    assert_eq!(all[2], expected);
    expected["animate"] = own(Role::Cutout);
    expected["joints"] = own(Role::Joints);
    assert_eq!(all[3], expected);
    expected["quality"] = own(Role::Quality);
    assert_eq!(all[4], expected);
    expected["identify"] = own(Role::Identify);
    expected["identify"]["accuracy"] = json!("95");
    assert_eq!(all[5], expected);
}

/// docs/guide/reference.md has the same layouts, values and defaults for each setting as the help.
#[test]
fn every_setting_of_a_collage_is_documented() {
    let folder = Folder::new();
    let help = String::from_utf8(folder.beaker(&["collage", "--help"]).stdout).unwrap();
    let page = fs::read_to_string("../docs/guide/reference.md")
        .unwrap()
        .replace('`', "");
    let (_, settings) = help.split_once("--adjust").unwrap();
    let settings = settings.lines().skip(1).map(str::trim);
    let settings = settings.take_while(|line| !line.is_empty());
    let mut count = 0;
    for line in settings.filter_map(|line| line.strip_prefix("- ")) {
        let (name, rest) = line.split_once(" (").unwrap();
        let (layouts, rest) = rest.split_once("): ").unwrap();
        let mut rows = page.lines().map(|row| Vec::from_iter(row.split(" | ")));
        let row = rows.find(|row| row[0] == format!("| {name}"));
        let row = row.unwrap_or_else(|| panic!("docs/guide/reference.md does not have {name}"));
        assert_eq!(row[1], layouts, "{name}");
        let (values, usual) = match rest.split_once(" [default: ") {
            Some((values, usual)) => (values, usual.trim_end_matches(']')),
            None => (rest, ""),
        };
        assert!(row[3].starts_with(usual), "{line}: {}", row[3]);
        if row[2].contains(" to ") {
            assert!(
                values.contains(&format!(", {}", row[2])),
                "{line}: {}",
                row[2]
            );
        }
        count += 1;
    }
    assert!(count > 15, "{help}");
}

/// Runs beaker with `input` as stdin.
fn fed(folder: &Folder, arguments: &[&str], input: &[u8]) -> Output {
    fs::write(folder.path(".input"), input).unwrap();
    let input = fs::File::open(folder.path(".input")).unwrap();
    folder.command(arguments).stdin(input).output().unwrap()
}

#[test]
fn photos_and_the_output_of_detect_give_the_same_results() {
    let folder = Folder::with(&[(ONE, "in/one.jpg")]);
    let one = fs::read(folder.path("in/one.jpg")).unwrap();
    let raw = [b"II*\0\0\0\0\0", &one[..]].concat();
    fs::write(folder.path("in/one.DNG"), raw).unwrap();
    fs::write(folder.path("in/broken.jpg"), &one[..1000]).unwrap();
    save_two_birds(&folder.path("in/sub/two.jpg"));
    let two = fs::read(folder.path("in/sub/two.jpg")).unwrap();
    let two = with_time(&two, "2026:05:01 06:00:00");
    fs::write(folder.path("in/sub/two.jpg"), two).unwrap();
    image::RgbImage::from_pixel(400, 300, image::Rgb([90, 120, 160]))
        .save(folder.path("in/sky.png"))
        .unwrap();
    // A picture that beaker made is no photo of its own.
    let crop = folder.beaker(&["crop", "--part=head", "in/one.jpg"]);
    assert!(crop.status.success(), "{}", errors(&crop));
    // Without its photo it is one, but not for `cull` and XMP files, as there are others.
    fs::write(folder.path("alone.jpg"), &one).unwrap();
    let crop = folder.beaker(&["crop", "-o", "in", "alone.jpg"]);
    assert!(crop.status.success(), "{}", errors(&crop));

    // The last one is not there.
    let photos = ["--json", "-r", "in", "other/one.jpg"];
    let birds = folder.beaker(&[&["detect"], &photos[..]].concat());
    // All commands read their input in the same way. `identify` tells about each photo at once, `cull` after all of them and
    // with one line for a RAW file and its JPEG, and `collage` makes one picture of all.
    for (command, photos_told) in [(&["identify"][..], 6), (&["cull"], 5), (&["collage"], 6)] {
        let whole = folder.beaker(&[command, &photos].concat());
        let piped = fed(&folder, &[command, &["--json"]].concat(), &birds.stdout);
        let [whole_told, piped_told] =
            [&whole, &piped].map(|output| String::from_utf8_lossy(&output.stdout));
        assert_eq!(
            whole_told.lines().count(),
            photos_told,
            "{command:?}: {whole_told}"
        );
        assert_eq!(whole_told, piped_told, "{command:?}");
        for output in [whole, piped] {
            assert_eq!(output.status.code(), Some(1), "a photo is broken");
        }
    }
}

#[test]
fn a_single_image_can_be_saved_to_a_file_or_stdout() {
    let folder = Folder::with(&[(ONE, "a.jpg"), ("example-2-birds.jpg", "b.jpg")]);
    let photos = ["a.jpg", "b.jpg"].map(|name| fs::read(folder.path(name)).unwrap());
    let cutout = |arguments: &[&str]| {
        let output = folder.beaker(&[&["cutout"], arguments].concat());
        assert!(output.status.success(), "{}", errors(&output));
        output
    };
    let line = String::from_utf8(cutout(&["-o", "new/bird.png", "a.jpg"]).stdout).unwrap();
    assert_eq!(line, "a.jpg: 1 bird cut out, saved new/bird.png\n");
    let bird = fs::read(folder.path("new/bird.png")).unwrap();
    // Transparent areas remain transparent.
    folder.json(&["crop", "-o", "new/crop.png", "new/bird.png"]);
    let crop = image::open(folder.path("new/crop.png")).unwrap();
    assert_eq!(crop.get_pixel(0, 0).0[3], 0);
    // The file was created by beaker, so it can be replaced.
    cutout(&["-o", "new/bird.png", "b.jpg"]);
    assert_ne!(fs::read(folder.path("new/bird.png")).unwrap(), bird);
    cutout(&["-o", "white.JPG", "--background=white", "a.jpg"]);
    let white = image::open(folder.path("white.JPG")).unwrap();
    assert_eq!(white.get_pixel(0, 0).0, [255; 4]);

    let output = cutout(&["-o", "-", "a.jpg"]);
    let picture = image::load_from_memory(&output.stdout).unwrap();
    assert_eq!(picture, image::load_from_memory(&bird).unwrap());
    let line = "a.jpg: 1 bird cut out, saved to stdout\n";
    assert_eq!(errors(&output), line);
    let output = folder.beaker(&["collage", "-o", "-", "a.jpg", "b.jpg"]);
    assert!(output.status.success(), "{}", errors(&output));
    assert!(output.stdout.starts_with(b"\x89PNG"));

    fs::write(folder.path("mine.png"), "mine").unwrap();
    fs::write(folder.path("eyeless.jsonl"), EYELESS).unwrap();
    let files = folder.files();
    for (arguments, code, hint) in [
        (
            &["cutout", "-o", "a.png", "a.jpg", "b.jpg"][..],
            2,
            "the results of 2 photos to a single file or stdout; use -o with a directory",
        ),
        (
            &["cutout", "-o", "-", "."],
            2,
            "the results of 4 photos to a single file or stdout; use -o with a directory",
        ),
        (
            &["cutout", "-o", "a.png", "--mask", "a.jpg"],
            2,
            "--mask saves a second image",
        ),
        (
            &["cutout", "-o", "a_.jpg", "a.jpg"],
            2,
            "add --background white",
        ),
        (
            &["cutout", "-o", "a.avif", "a.jpg"],
            2,
            "expected a directory, or a file ending in .png or .jpg",
        ),
        (
            &["cutout", "-o", "-", "--json", "a.jpg"],
            2,
            "both write to stdout",
        ),
        (
            &["cull", "-o", "a.webp", "a.jpg"],
            2,
            "expected a directory, because this can be several photos",
        ),
        (
            &["cutout", "-o", "mine.png", "a.jpg"],
            1,
            "mine.png already exists, and beaker only overwrites its own files",
        ),
        (
            &["crop", "-o", "a.jpg", "a.jpg"],
            1,
            "one of the input photos",
        ),
        (
            &["crop", "-o", "b.png", "b.jpg"],
            1,
            "b.jpg: 2 birds cannot be saved to a single file or stdout; use -o with a directory",
        ),
        (
            &["crop", "-o", "-", "--part=head,eye", "a.jpg"],
            1,
            "2 crops cannot be saved to a single file or stdout",
        ),
        (
            &["cutout", "-o", "sky.png", "--json", "sky.bmp"],
            1,
            "sky.bmp: no birds",
        ),
        (
            &["crop", "-o", "eye.jpg", "--part=eye", "eyeless.jsonl"],
            1,
            "a.jpg: 1 bird, no eye found",
        ),
        (
            &["cull", "--model-path=none", "-o", "mine.png/x", "a.jpg"],
            1,
            "error: cannot write to mine.png/x: ",
        ),
    ] {
        let sky = image::RgbImage::from_pixel(400, 300, image::Rgb([90, 120, 160]));
        sky.save(folder.path("sky.bmp")).unwrap();
        let output = folder.beaker(arguments);
        let told = errors(&output);
        assert_eq!(output.status.code(), Some(code), "{arguments:?}: {told}");
        assert!(told.contains(hint), "{arguments:?}: {told}");
        let is_json = output.stdout.is_empty() || arguments.contains(&"--json");
        assert!(is_json, "{arguments:?}");
        fs::remove_file(folder.path("sky.bmp")).unwrap();
        assert_eq!(folder.files(), files, "{arguments:?}");
    }
    assert_eq!(
        photos,
        ["a.jpg", "b.jpg"].map(|name| fs::read(folder.path(name)).unwrap())
    );
}

#[test]
fn a_photo_can_come_from_stdin() {
    let folder = Folder::with(&[(ONE, "a.jpg"), (ONE, "download")]);
    let photo = fs::read(folder.path("a.jpg")).unwrap();
    let found = &folder.json(&["detect", "a.jpg"])[0]["birds"];
    let output = fed(&folder, &["detect", "--json"], &photo);
    assert_eq!(lines(&output)[0]["photo"], "-");
    assert_eq!(lines(&output)[0]["birds"], *found);
    // Files do not need an extension either.
    assert_eq!(folder.json(&["detect", "download"])[0]["birds"], *found);

    let cut = folder.beaker(&["cutout", "-o", "-", "a.jpg"]).stdout;
    let output = fed(&folder, &["cutout", "-o", "-"], &photo);
    let [cut, other] = [cut, output.stdout].map(|cut| image::load_from_memory(&cut).unwrap());
    assert_eq!(cut, other);

    // Beaker does not know whether this is the same photo again.
    for _ in 0..2 {
        let output = fed(&folder, &["crop", "--part=head", "-o", "out", "-"], &photo);
        assert!(output.status.success(), "{}", errors(&output));
    }
    let crops = ["out/photo-2_crop-head.jpg", "out/photo_crop-head.jpg"];
    assert_eq!(
        folder.files(),
        [&[".input", "a.jpg", "download"], &crops[..]].concat()
    );

    for (arguments, input, code, hint) in [
        (
            &["crop"][..],
            &photo[..],
            2,
            "the photo comes from stdin; use -o to choose where to save the result",
        ),
        (
            &["identify", "--xmp"],
            &photo,
            2,
            "the photo cannot come from stdin; save it to a file first",
        ),
        (
            &["cull", "-o", "best"],
            &photo,
            2,
            "the photo cannot come from stdin; save it to a file first",
        ),
        (
            &["cull", "--sheet=sheet.html"],
            &photo,
            2,
            "the photo cannot come from stdin; save it to a file first",
        ),
        (&["detect"], b"GIF89a", 1, "stdin: unsupported file type"),
        (&["detect"], &photo[..1000], 1, "cannot read -: "),
    ] {
        let output = fed(&folder, arguments, input);
        let told = errors(&output);
        assert_eq!(output.status.code(), Some(code), "{arguments:?}: {told}");
        assert!(told.contains(hint), "{arguments:?}: {told}");
    }
}

/// A JSON record of a photo with one bird. Its head is `side` pixels wide and high, with edges `edge` pixels
/// wide. It has no `detail`, like a record that another program made.
fn line_of(photo: &str, taken: &str, side: f32, edge: f32) -> String {
    let (end, resolved) = (10.0 + side, 60.0 / edge);
    format!(
        r#"{{"photo":"{photo}","width":600,"height":400,"taken":"{taken}","birds":[{{"bbox":{{"x1":10.0,"y1":10.0,"x2":390.0,"y2":390.0}},"confidence":0.9,"head":{{"bbox":{{"x1":10.0,"y1":10.0,"x2":{end:?},"y2":{end:?}}},"confidence":0.9}},"sharpness":{{"part":"head","verdict":"sharp","blur":40.0,"resolved":{resolved:?},"pixels":60}},"ring":"K7"}}],"card":2}}
"#
    )
}

#[test]
fn cull_only_needs_json_records() {
    let folder = Folder::new();
    // The files do not have to be photos, since beaker does not open them.
    fs::create_dir(folder.path("day")).unwrap();
    for name in ["a", "b", "c"] {
        fs::write(folder.path(&format!("day/{name}.jpg")), name).unwrap();
    }
    let all = [
        line_of("day/a.jpg", "2026-05-01T06:00:00", 100.0, 1.0),
        // Wider edges, but in a head three times as large
        line_of("day/b.jpg", "2026-05-01T06:00:01", 300.0, 1.5),
        line_of("day/c.jpg", "2026-05-01T06:00:09", 100.0, 2.0),
    ]
    .concat();
    let told = fed(&folder, &["cull", "--json"], all.as_bytes());
    assert!(told.status.success(), "{}", errors(&told));
    let told = lines(&told);
    let of = |told: &[Value]| {
        let of = |shot: &Value| (shot["photo"].clone(), shot["cull"]["of"].clone());
        Vec::from_iter(told.iter().map(of))
    };
    let best_first = ["day/b.jpg", "day/a.jpg", "day/c.jpg"].map(Value::from);
    let expected =
        |of: [u8; 3]| Vec::from_iter(best_first.clone().into_iter().zip(of.map(Value::from)));
    assert_eq!(of(&told), expected([2, 2, 1]));
    assert_eq!(told[0]["card"], 2, "unknown fields are kept");
    assert_eq!(told[0]["birds"][0]["ring"], "K7");
    // The field `cull` is replaced.
    let again = Vec::from_iter(told.iter().map(Value::to_string)).join("\n");
    let again = fed(&folder, &["cull", "--json", "--gap=60"], again.as_bytes());
    assert_eq!(of(&lines(&again)), expected([3, 3, 3]));

    // Lines from elsewhere need not have a `detail`, and then the limit does not apply.
    let kept = |all: &str| {
        let told = fed(
            &folder,
            &["cull", "--json", "--min-detail=9"],
            all.as_bytes(),
        );
        let of = |shot: &Value| {
            (
                shot["cull"]["keep"] == true,
                shot["cull"]["lacks_detail"] == true,
            )
        };
        Vec::from_iter(lines(&told).iter().map(of))
    };
    assert_eq!(kept(&all), [(true, false), (false, false), (true, false)]);
    let mut details = [10.0, 11.5, 5.0].iter();
    let with = |line: &str| {
        let detail = details.next().unwrap();
        line.replace(
            "\"pixels\":60",
            &format!("\"pixels\":60,\"detail\":{detail:?}"),
        ) + "\n"
    };
    let with = String::from_iter(all.lines().map(with));
    assert_eq!(kept(&with), [(true, false), (false, false), (false, true)]);

    // Errors in some records do not affect the others.
    let [a, b, _] = [0, 1, 2].map(|k| all.lines().nth(k).unwrap());
    let odd = format!(
        "{a}\n{}\n{{\"photo\":\"x.jpg\",\"error\":\"it is cut short\"}}\n{b}\n{}",
        b.replace("b.jpg", "gone.jpg"),
        &a[..50]
    );
    let output = fed(&folder, &["cull"], odd.as_bytes());
    let text = String::from_utf8_lossy(&output.stdout).into_owned();
    assert_eq!(output.status.code(), Some(1));
    assert!(
        text.contains("x.jpg: skipped because of an earlier error: it is cut short"),
        "{text}"
    );
    assert_eq!(text.lines().count(), 3, "{text}");
    let told = errors(&output);
    assert!(told.contains("stdin: line 5 is invalid"), "{told}");
    assert!(told.contains("day/gone.jpg: no such file"), "{told}");
    assert!(told.contains("2 of 5 photos failed"), "{told}");
}

#[test]
fn each_record_is_answered_before_the_next_one_arrives() {
    let folder = Folder::with(&[(ONE, "a.jpg"), (ONE, "x/a.jpg")]);
    let command = ["crop", "--json", "--part=bird", "-o", "out"];
    let mut run = folder.command(&command);
    let run = run.stdin(Stdio::piped()).stdout(Stdio::piped());
    let mut run = run.stderr(Stdio::piped()).spawn().unwrap();
    let mut input = run.stdin.take().unwrap();
    let mut output = BufReader::new(run.stdout.take().unwrap());
    let mut ask = |line: &str| -> Value {
        input.write_all(line.as_bytes()).unwrap();
        let mut answer = String::new();
        output.read_line(&mut answer).unwrap();
        serde_json::from_str(&answer).unwrap()
    };
    let crops = |file: &str| serde_json::json!([file]);
    assert_eq!(
        ask(r#"{"photo":"gone.jpg","id":1}"#)["error"],
        "no such file"
    );
    assert_eq!(
        ask(EYELESS)["birds"][0]["crops"],
        crops("out/a_crop-bird.jpg")
    );
    // The detector is only loaded now. The crop goes to a subdirectory, because the photo has the same name.
    let found = ask("\n{\"photo\":\"x/a.jpg\"}\n");
    assert_eq!(found["birds"][0]["crops"], crops("out/x/a_crop-bird.jpg"));
    // The same record can be sent again.
    assert_eq!(
        ask(EYELESS)["birds"][0]["crops"],
        crops("out/a_crop-bird.jpg")
    );
    assert_eq!(ask(r#"{"photo":"gone.jpg","id":2}"#)["id"], 2);
    drop(input);
    let output = run.wait_with_output().unwrap();
    assert_eq!(output.status.code(), Some(1));
    let told = errors(&output);
    assert!(told.contains("Saved 3 images to out\n"), "{told}");
    assert!(told.contains("2 of 5 photos failed"), "{told}");
}

/// If beaker read its own output, it would run until it reaches the limit for the file size.
#[cfg(unix)]
#[test]
fn output_can_be_appended_to_the_input_file() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    let lines = "{\"photo\":\"a.jpg\",\"birds\":[]}\n".repeat(100);
    for input in ["lines.jsonl", "< lines.jsonl"] {
        fs::write(folder.path("lines.jsonl"), &lines).unwrap();
        let beaker = env!("CARGO_BIN_EXE_beaker");
        let command = format!("ulimit -f 100; {beaker} boxes --json {input} >> lines.jsonl");
        let mut run = Command::new("sh");
        let status = run.args(["-c", &command]).current_dir(&folder.0).status();
        assert!(status.unwrap().success(), "{input}");
        let all = fs::read_to_string(folder.path("lines.jsonl")).unwrap();
        assert_eq!(all.lines().count(), 200, "{input}");
    }
}

#[test]
fn a_model_that_cannot_be_opened_ends_the_run_once() {
    let folder = Folder::with(&[(ONE, "a.jpg"), (ONE, "b.jpg")]);
    fs::write(folder.path("not.onnx"), "hello").unwrap();
    let lines =
        r#"{"photo":"a.jpg","birds":[]}{"photo":"a.jpg"}{"photo":"b.jpg"}{"photo":"a.jpg"}"#;
    fs::write(folder.path("lines.jsonl"), lines).unwrap();
    let mut run = folder.command(&["boxes", "--json", "lines.jsonl"]);
    let run = run.env("BEAKER_DETECT_MODEL_PATH", "not.onnx").output();
    let output = run.unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert_eq!(self::lines(&output).len(), 1, "it needs no model");
    let told = errors(&output);
    assert_eq!(told.matches("error: ").count(), 1, "{told}");
    assert!(told.starts_with("error: cannot open not.onnx"), "{told}");
}

#[test]
fn options_are_checked_before_a_model_is_downloaded() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    let line = line_of("a.jpg", "2026-05-01T06:00:00", 100.0, 1.5);
    fs::write(folder.path("birds.jsonl"), line).unwrap();
    for command in ["identify", "cutout"] {
        let mut run = folder.command(&[command, "--small-birds", "birds.jsonl"]);
        let output = run.env("ONNX_MODEL_CACHE_DIR", "a.jpg/x").output().unwrap();
        let told = errors(&output);
        assert_eq!(output.status.code(), Some(2), "{told}");
        assert!(
            told.contains("--small-birds cannot be used with JSON input"),
            "{told}"
        );
    }
}

#[test]
fn errors_in_the_input_are_explained() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    let line = line_of("a.jpg", "2026-05-01T06:00:00", 100.0, 1.5);
    fs::write(folder.path("birds.jsonl"), &line).unwrap();
    fs::write(folder.path("notes.txt"), "Dear diary").unwrap();
    fs::write(folder.path("a.jpg.json"), "{\n\"title\": \"a.jpg\"\n}").unwrap();
    fs::create_dir(folder.path("my photos")).unwrap();
    fs::create_dir_all(folder.path("days/monday")).unwrap();
    let share = r#"{"photo":"a.jpg","birds":[{"bbox":{"x1":0.1,"y1":0.2,"x2":0.8,"y2":0.9}}]}"#;
    fs::write(folder.path("shares.jsonl"), share).unwrap();
    fs::write(folder.path("input.jsonl"), r#"{"photo":"-"}"#).unwrap();
    // This fails even if there is a file named "-".
    fs::copy(folder.path("a.jpg"), folder.path("-")).unwrap();
    let elsewhere = line.replace("a.jpg", "x/a.jpg") + &line.replace("a.jpg", "x/b.jpg");
    fs::write(folder.path("elsewhere.jsonl"), elsewhere).unwrap();
    for (arguments, code, hint) in [
        (
            &["cull", "--small-birds", "birds.jsonl"][..],
            2,
            "beaker detect --small-birds --json photos/ > birds.jsonl",
        ),
        (
            &["identify", "--confidence=0.4", "birds.jsonl"],
            2,
            "--confidence 0.4",
        ),
        (
            &["crop", "--close-ups", "birds.jsonl"],
            2,
            "beaker detect --close-ups --json photos/ > birds.jsonl",
        ),
        (
            &["identify", "--only=osprey,magp", "a.jpg"],
            2,
            "no bird is called \"magp\"; use whole words of",
        ),
        (
            &["cutout", "birds.jsonl"],
            1,
            "600 x 400: the photo has changed since its birds were detected; run beaker detect again",
        ),
        (
            &["cutout", "shares.jsonl"],
            1,
            "the bounding box of bird 1 is empty or outside the photo (1280 x 960 pixels)",
        ),
        (
            &["cull", "notes.txt"],
            1,
            "notes.txt: unsupported file type. Beaker reads JPEG",
        ),
        (
            &["identify", "input.jsonl"],
            1,
            "-: this photo was read from stdin and cannot be read again; save it to a file first",
        ),
        (
            &["cull", "a.jpg.json"],
            1,
            "a.jpg.json: not a JSON record from beaker: the field `photo` is missing",
        ),
        (
            &["cull", "elsewhere.jsonl"],
            1,
            "none of the 2 photos listed in this file were found next to it",
        ),
        (
            &["cull"],
            2,
            "no photos given. To process the current directory, run: beaker cull .",
        ),
        (
            &["detect", "days"],
            1,
            "no photos directly in this directory; use --recursive to include its subdirectories",
        ),
        (
            &["a.jpg"],
            2,
            "'a.jpg' is not a command. To detect the birds in it, run: beaker detect a.jpg",
        ),
        (&["my photos"], 2, "run: beaker detect \"my photos\""),
    ] {
        let output = folder.beaker(arguments);
        let told = errors(&output);
        assert_eq!(output.status.code(), Some(code), "{arguments:?}: {told}");
        assert!(told.contains(hint), "{arguments:?}: {told}");
    }
    for (command, code) in [
        (&["cull"][..], 0),
        (&["cutout", "-o", "out"], 0),
        (&["cutout", "-o", "a.png"], 1),
        (&["collage"], 1),
        (&["animate"], 1),
    ] {
        let output = fed(&folder, command, b"");
        assert_eq!(output.status.code(), Some(code));
        assert!(errors(&output).contains("the input contains no photos"));
    }
    assert!(errors(&fed(&folder, &["cull"], b"a.jpg\n")).contains("stdin: "));
    let gone = br#"{"photo":"x/a.jpg"}{"photo":"x/b.jpg"}"#;
    let told = errors(&fed(&folder, &["boxes"], gone));
    let advice =
        "none of these 2 photos were found. If their paths are relative, run beaker in the directory";
    assert!(told.contains(advice), "{told}");
}

#[test]
fn a_corrected_time_counts_for_names() {
    let folder = Folder::with(&[(ONE, "a.jpg"), (ONE, "b.jpg")]);
    let mut found = folder.json(&["detect", "a.jpg", "b.jpg"]);
    found[0]["taken"] = "2026-01-10T12:00:00".into();
    let input = Vec::from_iter(found.iter().map(Value::to_string)).concat();
    let told = fed(
        &folder,
        &["identify", "--json", "--location=52.37,4.9"],
        input.as_bytes(),
    );
    let told = lines(&told);
    let [january, july] = [0, 1].map(|k| &told[k]["birds"][0]["species"]["guesses"]);
    assert!(january.is_array() && january != july, "{january}");
}

#[test]
fn a_box_by_hand_is_enough() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    let found = folder.json(&["detect", "a.jpg"]);
    let own =
        serde_json::json!({"photo": "a.jpg", "birds": [{"bbox": found[0]["birds"][0]["bbox"]}]});
    let told = lines(&fed(
        &folder,
        &["cutout", "--json"],
        own.to_string().as_bytes(),
    ));
    assert!(
        told[0]["cutout"]["fraction"].as_f64().unwrap() > 0.01,
        "{told:?}"
    );
    assert_eq!(told[0]["width"], found[0]["width"]);
    // `detect` replaces the birds in the input.
    let told = lines(&fed(
        &folder,
        &["detect", "--json"],
        own.to_string().as_bytes(),
    ));
    assert_eq!(told, found);
}
