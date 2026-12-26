//! Runs the real program with the real models on the example photos.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use image::GenericImageView;
use serde_json::Value;
use tempfile::TempDir;

/// A folder with copies of the example photos, in which beaker runs.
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

    fn beaker(&self, arguments: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_beaker"))
            .args(arguments)
            .args(["--threads", "2"])
            .env_remove("RUST_LOG")
            .current_dir(&self.0)
            .output()
            .unwrap()
    }

    /// The JSON objects that a run which must succeed prints.
    fn json(&self, arguments: &[&str]) -> Vec<Value> {
        let output = self.beaker(&[arguments, &["--json"]].concat());
        assert!(output.status.success(), "{}", errors(&output));
        lines(&output)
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

fn errors(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

const ONE: &str = "example.jpg";

/// Saves the photo of one bird twice in one picture.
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
    assert_eq!(folder.files(), ["a.jpg"], "nothing was asked to be saved");
}

#[test]
fn detect_saves_square_crops_and_a_picture_with_boxes() {
    let folder = Folder::new();
    save_two_birds(&folder.path("two.jpg"));
    let output = folder.beaker(&["detect", "two.jpg", "--crop=head", "--boxes"]);
    assert!(output.status.success(), "{}", errors(&output));
    assert_eq!(
        folder.files(),
        [
            "two.jpg",
            "two_boxes.jpg",
            "two_crop-head-1.jpg",
            "two_crop-head-2.jpg"
        ]
    );
    let (width, height) = image::open(folder.path("two_crop-head-1.jpg"))
        .unwrap()
        .dimensions();
    assert_eq!(width, height);
    let line = String::from_utf8_lossy(&output.stdout).into_owned();
    assert!(line.starts_with("two.jpg: 2 birds"), "{line}");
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
    let output = folder.beaker(&["detect", "b.jpg", "--permissive"]);
    assert_eq!(output.status.code(), Some(1), "every photo failed");
}

#[test]
fn a_second_run_does_not_use_the_results_of_the_first() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    save_two_birds(&folder.path("sub/a.jpg"));
    let run = || {
        let output = folder.beaker(&["detect", ".", "-r", "--crop=all", "--boxes", "--metadata"]);
        assert!(output.status.success(), "{}", errors(&output));
        folder.files()
    };
    let first = run();
    assert!(
        first.contains(&"sub/a_crop-bird-1.jpg".to_string()),
        "{first:?}"
    );
    assert_eq!(run(), first);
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
fn results_go_to_the_output_folder_and_keep_subfolders() {
    let folder = Folder::with(&[(ONE, "in/a.jpg"), (ONE, "in/day/a.jpg")]);
    let output = folder.beaker(&["detect", "in", "-r", "-o", "out", "--crop=head"]);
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
fn cutout_keeps_the_bird_and_nothing_else() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    let found = folder.json(&["cutout", "a.jpg", "--mask"]);
    assert_eq!(found[0]["birds"], 1);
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
}

#[test]
fn cutout_on_a_colour_trimmed_to_the_bird() {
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

#[test]
fn metadata_collects_the_commands_in_one_file() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    for command in ["detect", "quality", "cutout"] {
        let output = folder.beaker(&[command, "a.jpg", "--metadata"]);
        assert!(output.status.success(), "{}", errors(&output));
    }
    let text = fs::read_to_string(folder.path("a.beaker.toml")).unwrap();
    let file: toml::Table = text.parse().unwrap();
    let names: Vec<&String> = file.keys().collect();
    assert_eq!(names, ["cutout", "detect", "quality"]);
    let model = &file["detect"]["run"]["models"][0];
    assert_eq!(model["md5"].as_str().unwrap().len(), 32);
}

#[test]
fn a_wrong_model_is_explained() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    fs::write(folder.path("not.onnx"), "hello").unwrap();
    for (path, expected) in [("missing.onnx", "missing.onnx"), ("not.onnx", "not.onnx")] {
        let output = folder.beaker(&["detect", "a.jpg", "--model-path", path]);
        assert_eq!(output.status.code(), Some(1));
        assert!(errors(&output).contains(expected), "{}", errors(&output));
    }
}

#[test]
fn models_and_version_need_no_photo() {
    let folder = Folder::new();
    for command in ["models", "version"] {
        let output = folder.beaker(&[command]);
        assert!(output.status.success(), "{}", errors(&output));
        let text = String::from_utf8_lossy(&output.stdout).into_owned();
        for role in ["detect", "cutout", "quality"] {
            assert!(text.contains(role), "{text}");
        }
    }
}

#[test]
fn cull_keeps_the_sharpest_shot_and_leaves_the_photos_alone() {
    let folder = Folder::new();
    let photo = fs::read(Path::new("..").join(ONE)).unwrap();
    let pixels = image::load_from_memory(&photo).unwrap();
    // The blurred shot comes first and has the time of the sharp one.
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
    for (name, time) in [("2.jpg", "06:00:01"), ("3.jpg", "06:30:00")] {
        let photo = with_time(plain.get_ref(), &format!("2026:05:01 {time}"));
        fs::write(folder.path(name), photo).unwrap();
    }
    let before = fs::read(folder.path("1.jpg")).unwrap();

    let arguments = ["cull", ".", "--xmp", "--copy-to=best", "--sheet=sheet.html"];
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
                shot["series"].as_u64().unwrap(),
                shot["rank"].as_u64().unwrap(),
                shot["keep"].as_bool().unwrap(),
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
    let sheet = fs::read_to_string(folder.path("sheet.html")).unwrap();
    assert_eq!(sheet.matches("<figure>").count(), 3);
    // A second run finds the same photos, not the copies.
    assert_eq!(folder.json(&arguments).len(), 3);
    assert_eq!(folder.files(), files);
}

/// The JPEG with an EXIF block that says when it was taken.
fn with_time(jpeg: &[u8], time: &str) -> Vec<u8> {
    let mut tiff = b"II*\0\x08\0\0\0".to_vec();
    // One entry that leads to the EXIF directory, and one there: DateTimeOriginal, 20 letters.
    tiff.extend([1, 0, 0x69, 0x87, 4, 0, 1, 0, 0, 0, 26, 0, 0, 0, 0, 0, 0, 0]);
    tiff.extend([1, 0, 0x03, 0x90, 2, 0, 20, 0, 0, 0, 44, 0, 0, 0, 0, 0, 0, 0]);
    tiff.extend(time.as_bytes());
    tiff.push(0);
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
}

#[test]
fn collage_takes_photos_and_cutouts_and_can_be_made_again() {
    let folder = Folder::with(&[
        (ONE, "a.jpg"),
        ("example-2-birds.jpg", "b.jpg"),
        ("example-no-bg.png", "ready.png"),
    ]);
    fs::write(folder.path("broken.jpg"), "hello").unwrap();
    let make = |extra: &[&str]| folder.beaker(&[&["collage", ".", "--json"], extra].concat());
    let output = make(&[]);
    assert_eq!(output.status.code(), Some(1), "one photo is broken");
    let found = lines(&output);
    assert_eq!(found.len(), 5);
    assert!(errors(&output).contains("broken.jpg"));
    let birds = |photo: &Value| photo["birds"].as_array().map(Vec::len);
    let photos = || found.iter().filter(|line| line.get("photo").is_some());
    assert_eq!(photos().filter_map(birds).sum::<usize>(), 3);
    let collage = &found[4];
    assert_eq!(collage["collage"], "collage.png");
    assert_eq!(collage["birds"], 3);

    let path = folder.path("collage.png");
    let picture = image::open(&path).unwrap();
    assert_eq!(collage["width"], picture.width());
    assert!(!picture.color().has_alpha());
    let first = fs::read(&path).unwrap();
    assert_eq!(lines(&make(&[])), found, "the collage itself is no photo");
    assert_eq!(fs::read(&path).unwrap(), first);

    let output = make(&["--background=transparent", "--size=500x500"]);
    assert_eq!(lines(&output)[4]["width"], 500);
    let picture = image::open(&path).unwrap().to_rgba8();
    assert_eq!(picture.get_pixel(0, 0).0, [0; 4]);
}

#[test]
fn collage_never_replaces_a_photo_and_needs_a_bird() {
    let folder = Folder::with(&[(ONE, "a.jpg"), (ONE, "b.jpg")]);
    let before = fs::read(folder.path("b.jpg")).unwrap();
    // What the shell makes of `-o *.jpg`.
    for (output, hint) in [
        ("b.jpg", "is not a collage"),
        ("c.gif", ".png or .jpg"),
        ("folder", ".png or .jpg"),
    ] {
        let told = folder.beaker(&["collage", "a.jpg", "-o", output]);
        assert_eq!(told.status.code(), Some(1));
        assert!(errors(&told).contains(hint), "{}", errors(&told));
    }
    assert_eq!(fs::read(folder.path("b.jpg")).unwrap(), before);

    image::RgbImage::from_pixel(400, 300, image::Rgb([90, 120, 160]))
        .save(folder.path("sky.png"))
        .unwrap();
    let told = folder.beaker(&["collage", "sky.png"]);
    assert_eq!(told.status.code(), Some(1));
    assert!(errors(&told).contains("no birds"), "{}", errors(&told));
    assert_eq!(folder.files(), ["a.jpg", "b.jpg", "sky.png"]);
}

#[test]
fn a_model_for_another_job_is_refused() {
    let folder = Folder::with(&[(ONE, "a.jpg")]);
    let list = folder.beaker(&["models", "--download"]).stdout;
    let list = String::from_utf8(list).unwrap();
    let place = list.lines().find_map(|l| l.strip_prefix("folder   "));
    let files = fs::read_dir(place.unwrap()).unwrap();
    let models: Vec<PathBuf> = files.map(|file| file.unwrap().path()).collect();
    let model = |role: &str| {
        let line = list.lines().find(|l| l.starts_with(role)).unwrap();
        let name = line.split_whitespace().nth(1).unwrap();
        let is_it = |p: &&PathBuf| {
            let file = p.file_name().unwrap().to_str().unwrap();
            file.starts_with(name) && file.ends_with(".onnx")
        };
        models.iter().find(is_it).unwrap().to_str().unwrap()
    };
    for (command, other) in [
        ("quality", "detect"),
        ("quality", "cutout"),
        ("detect", "quality"),
        ("cutout", "detect"),
    ] {
        let output = folder.beaker(&[command, "--model-path", model(other), "a.jpg"]);
        assert!(!output.status.success(), "{command} took the {other} model");
        assert!(output.stdout.is_empty());
    }
}
