//! `beaker cull`

use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use image::codecs::jpeg::JpegEncoder;
use image::imageops::crop_imm;
use image::RgbImage;
use serde::Serialize;

use super::detect::{judge, Judged};
use super::{check_xmp, find, open, Job};
use crate::cli::{Cull, General};
use crate::detector::{Bird, Detector};
use crate::geometry::BBox;
use crate::mark::Origin;
use crate::models::Role;
use crate::outputs::{save_bytes, Outputs};
use crate::overlay::shrunk;
use crate::photo::{is_raw, is_unreadable, parent, real, Photo, Source};
use crate::progress;
use crate::report::{count, Failure, Findings, Report, Run};
use crate::series::{better, group, lacks_detail, Shot};
use crate::sidecar::{self, escape};
use crate::watch::Event;

/// How many seconds may lie between the shots of a series, and how many of them to keep, unless told
/// otherwise.
pub const GAP: f64 = 2.0;
pub const KEEP: u16 = 1;

/// Longest sides of the two pictures of each photo on the sheet: all of it, and the bird's head.
const WHOLE_SIDE: u32 = 360;
const HEAD_SIDE: u32 = 480;
/// Space round the head on each side, in lengths of the head.
const HEAD_MARGIN: f32 = 0.3;

const SHEET: &str = include_str!("sheet.html");

/// What one photo shows.
pub struct Look {
    pub shot: Shot,
    pub birds: usize,
    /// The sharpest bird, but with the detail of the head that has most.
    pub best: Option<Judged>,
    /// Of the bird that `best` is about; its body if no head was found.
    pub head: Option<BBox>,
    /// JPEGs of the whole photo and of the head, for the sheet.
    pub pictures: Option<(Vec<u8>, Option<Vec<u8>>)>,
}

/// A photo's place among the shots like it.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Place {
    /// Counts from 1, in the order of the photos.
    pub series: usize,
    /// 1 is the sharpest shot of the series.
    pub rank: usize,
    pub of: usize,
    pub keep: bool,
    /// Whether it is thrown out for that, whatever its rank.
    pub lacks_detail: bool,
    pub birds: usize,
    /// As in `Look::best`
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sharpness: Option<Judged>,
}

pub fn run(args: &Cull, general: &General) -> Result<ExitCode> {
    ensure!(
        args.gap >= 0.0,
        "--gap is a number of seconds, so {} makes no sense",
        args.gap
    );
    check_xmp(args.xmp, &args.photos)?;
    if let Some(sheet) = &args.sheet {
        let is_html = sheet.extension().is_some_and(|e| e == "html" || e == "htm");
        ensure!(is_html, "--sheet makes a web page: end its name in .html");
        ensure!(
            Origin::many().may_write(sheet),
            "{} exists and is not a sheet as beaker made it; choose another name",
            sheet.display()
        );
    }
    let mut found = find(&args.photos)?;
    found.keep_shots(args.copy_to.as_deref());
    let mut job = Job::with(found, "cull", &args.photos, general)?;
    job.saves |= args.xmp || args.copy_to.is_some() || args.sheet.is_some();
    let copies = args.copy_to.as_ref();
    let copies = copies
        .map(|to| self::copies(&job.sources, to))
        .transpose()?;
    let detector = Detector::new(open(Role::Detect, &args.model, general)?)?;
    let run = Run::new(vec![detector.model.run.clone()]);

    let mut failed = 0;
    let mut looks = Vec::new();
    let options = args.search.options(0);
    let told = job.each(
        |saver, photo| {
            let birds = detector.find(&photo.pixels, options)?;
            let look = look(photo, saver.source, &birds, args.sheet.is_some())?;
            Ok(saver.report(photo, look))
        },
        |source, result| match result {
            Ok(report) => {
                looks.push((source.clone(), report));
                Ok(())
            }
            Err(error) => {
                failed += 1;
                job.tell_failure(&Failure::new(source, &error))
            }
        },
    );
    if told.is_err() {
        return job.finish(told, failed);
    }

    let all: Vec<&Look> = looks.iter().map(|(_, report)| &report.findings).collect();
    let timeless = all.iter().filter(|look| look.shot.taken.is_none()).count();
    if timeless > 0 && all.len() > 1 {
        log::warn!(
            "Found no capture time in {}; each such photo is a series of its own",
            count(timeless, "photo")
        );
    }
    let ranked = rank(&all, args.gap, args.keep, args.min_detail);
    let is_out = |series: &&Vec<(usize, Place)>| {
        let has = |what: fn(&Place) -> bool| series.iter().any(|(_, place)| what(place));
        has(|place| place.lacks_detail) && !has(|place| place.keep)
    };
    let out: Vec<_> = ranked.iter().filter(is_out).collect();
    let photos = all.len();
    let mut looks: Vec<_> = looks.into_iter().map(Some).collect();
    let mut sheet = String::new();
    let (mut done, mut kept, mut old_copies, mut decided) = (0, 0, 0, 0);
    let mut told = Ok(());
    for series in &ranked {
        sheet += "<section>";
        for &(i, place) in series {
            let (source, report) = looks[i].take().expect("each photo is in one series");
            let mut pictures = None;
            let report = report.map(|look| {
                pictures = look.pictures;
                place
            });
            kept += usize::from(report.findings.keep);
            if let Some(pictures) = pictures {
                add_card(&mut sheet, &source, &report.findings, &pictures);
            }
            if let Some(copies) = copies.as_ref().filter(|_| !report.findings.keep) {
                old_copies += usize::from(has_copy(&source, copies));
            }
            if args.xmp || copies.is_some() {
                let all = looks.len();
                progress::watch().tell(Event::Saving { done, all });
                done += 1;
            }
            let saved = save(args, &job, &source, copies.as_ref(), &report, &mut decided)
                .and_then(|()| job.record(&job.saver(&source, report.taken), &report, &run));
            // Whether or not the line can be printed, the other photos get their copies and stars.
            told = told.and(match saved {
                Ok(()) => job.tell(&report),
                Err(error) => {
                    failed += 1;
                    job.tell_failure(&Failure::new(&source, &error))
                }
            });
        }
        sheet += "</section>\n";
    }
    let summary = format!(
        "{} to keep of {photos}, from {} series",
        count(kept, "photo"),
        ranked.len()
    );
    if out.is_empty() {
        log::info!("{summary}");
    } else {
        log::warn!(
            "{summary}. In {} of them ({}) no head has enough detail: see --min-detail",
            out.len(),
            count(out.iter().map(|series| series.len()).sum(), "photo")
        );
    }
    if let (Some(folder), true) = (&args.copy_to, old_copies > 0) {
        log::warn!(
            "{} also holds {} of an earlier run that this one would not keep",
            folder.display(),
            count(old_copies, "photo")
        );
    }
    if decided > 0 {
        log::warn!(
            "Left the stars of {} as you decided in beaker-gui",
            count(decided, "photo")
        );
    }
    if let Some(path) = &args.sheet {
        save_sheet(path, &sheet)?;
    }
    job.finish(told, failed)
}

fn save_sheet(path: &Path, series: &str) -> Result<()> {
    let (start, rest) = SHEET.split_once("{{mark}}").expect("the page has a mark");
    let rest = rest.replace("{{series}}", series);
    let origin = Origin::many();
    let mark = origin.mark(format!("{start}{rest}").as_bytes());
    let page = format!("{start}{mark}{rest}");
    save_bytes(path, page.as_bytes(), |path| origin.may_write(path))
}

/// The photos by series, each with its index in `looks`: the sharpest of a series first, and the series
/// in the order of the photos.
pub fn rank(looks: &[&Look], gap: f64, keep: u16, min_detail: u16) -> Vec<Vec<(usize, Place)>> {
    let shots: Vec<Shot> = looks.iter().map(|look| look.shot.clone()).collect();
    let mut ranked = Vec::new();
    for mut series in group(&shots, gap) {
        // Stable, so among equals the earlier shot wins.
        series.sort_by(|&a, &b| {
            let key = |i: usize| looks[i].best.map(|j| (j.part, j.sharpness));
            better(key(a), key(b))
        });
        let mut left = keep;
        let place = |(k, &i): (usize, &usize)| {
            let best = looks[i].best;
            let detail = best.and_then(|best| best.sharpness.detail);
            let lacks_detail = lacks_detail(detail, min_detail);
            // A shot without a head does not move up when those with one are thrown out.
            let has_room = left > 0 && (detail.is_some() || k < keep.into());
            let keep = has_room && best.is_some() && !lacks_detail;
            left -= u16::from(keep);
            let place = Place {
                series: ranked.len() + 1,
                rank: k + 1,
                of: series.len(),
                keep,
                lacks_detail,
                birds: looks[i].birds,
                sharpness: best,
            };
            (i, place)
        };
        ranked.push(series.iter().enumerate().map(place).collect());
    }
    ranked
}

pub fn look(photo: &Photo, source: &Source, birds: &[Bird], with_pictures: bool) -> Result<Look> {
    let best = sharpest(birds, photo);
    let head = best.map(|(bird, _)| bird.head.unwrap_or(bird.body).bbox);
    let pictures = if with_pictures {
        Some((
            jpeg(&shrunk(&photo.pixels, WHOLE_SIDE))?,
            head.and_then(|bbox| {
                let rect = bbox
                    .padded(HEAD_MARGIN)
                    .square_pixels(photo.pixels.width(), photo.pixels.height())?;
                let crop = crop_imm(&photo.pixels, rect.x, rect.y, rect.width, rect.height);
                Some(jpeg(&shrunk(&crop.to_image(), HEAD_SIDE)))
            })
            .transpose()?,
        ))
    } else {
        None
    };
    Ok(Look {
        shot: Shot {
            folder: source.path.parent().unwrap_or(Path::new("")).to_path_buf(),
            taken: photo.taken,
            focal_mm: photo.focal_mm,
        },
        birds: birds.len(),
        best: best.map(|(_, judged)| judged),
        head,
        pictures,
    })
}

fn sharpest<'a>(birds: &'a [Bird], photo: &Photo) -> Option<(&'a Bird, Judged)> {
    let judged = birds
        .iter()
        .filter_map(|bird| Some((bird, judge(bird, photo)?)));
    let judged: Vec<(&Bird, Judged)> = judged.collect();
    let of = |judged: Judged| Some((judged.part, judged.sharpness));
    let (bird, mut best) = *judged.iter().min_by(|a, b| better(of(a.1), of(b.1)))?;
    let details = judged.iter().filter_map(|(_, one)| one.sharpness.detail);
    best.sharpness.detail = details.reduce(f32::max);
    Some((bird, best))
}

/// Counts in `decided` the photos whose stars are the photographer's and stay.
fn save(
    args: &Cull,
    job: &Job,
    source: &Source,
    copies: Option<&Outputs>,
    report: &Report<Place>,
    decided: &mut usize,
) -> Result<()> {
    if let Some(copies) = copies.filter(|_| report.findings.keep) {
        copy_shot(source, copies)?;
    }
    if args.xmp {
        let mut is_decided = false;
        sidecar::update(source, &job.outputs, |sidecar| {
            is_decided |= sidecar.is_decided;
            if !is_decided {
                sidecar.stars = report.findings.stars();
            }
        })?;
        *decided += usize::from(is_decided);
    }
    Ok(())
}

/// Where the copies of the photos go in `folder`.
pub fn copies(sources: &[Source], folder: &Path) -> Result<Outputs> {
    let copies = Outputs::new(sources, Some(folder));
    let mut sources = sources.iter();
    ensure!(
        !sources.any(|source| real(&copy_of(source, &copies)) == real(&source.path)),
        "the photos are in {} already; copy them to another folder",
        folder.display()
    );
    Ok(copies)
}

/// Copies a photo and the RAW files beside it.
pub fn copy_shot(source: &Source, copies: &Outputs) -> Result<()> {
    let to = copy_of(source, copies);
    copy(&source.path, &to)?;
    for raw in raw_twins(&source.path) {
        copy(
            &raw,
            &to.with_file_name(raw.file_name().unwrap_or_default()),
        )?;
    }
    Ok(())
}

pub fn has_copy(source: &Source, copies: &Outputs) -> bool {
    is_copy(&source.path, &copy_of(source, copies)).unwrap_or(false)
}

/// Where a photo's copy goes.
fn copy_of(source: &Source, copies: &Outputs) -> PathBuf {
    copies
        .folder(source)
        .join(source.path.file_name().unwrap_or_default())
}

fn is_copy(from: &Path, to: &Path) -> io::Result<bool> {
    Ok(fs::metadata(from)?.len() == fs::metadata(to)?.len() && fs::read(from)? == fs::read(to)?)
}

/// Copies a file. Does nothing if the copy is there, and fails if something else is.
fn copy(from: &Path, to: &Path) -> Result<()> {
    let is_free = |to: &Path| to.symlink_metadata().is_err();
    if !is_free(to) {
        ensure!(
            is_copy(from, to).unwrap_or(false),
            "{} exists and is another file, so there is no copy",
            to.display()
        );
        return Ok(());
    }
    let bytes = fs::read(from).with_context(|| format!("cannot read {}", from.display()))?;
    save_bytes(to, &bytes, is_free)
}

/// The RAW files that the camera wrote with a JPEG, also those that beaker cannot read.
fn raw_twins(path: &Path) -> Vec<PathBuf> {
    let mut twins: Vec<PathBuf> = fs::read_dir(parent(path))
        .into_iter()
        .flatten()
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|other| is_raw(other) || is_unreadable(other))
        .filter(|other| other.file_stem() == path.file_stem())
        .filter(|other| other.file_name() != path.file_name())
        .collect();
    twins.sort();
    twins
}

fn jpeg(pixels: &RgbImage) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    JpegEncoder::new_with_quality(&mut bytes, 82).encode_image(pixels)?;
    Ok(bytes)
}

fn add_card(
    sheet: &mut String,
    source: &Source,
    place: &Place,
    (whole, head): &(Vec<u8>, Option<Vec<u8>>),
) {
    let picture = |class, jpeg: &[u8]| {
        format!(
            r#"<img class="{class}" alt="" loading="lazy" src="data:image/jpeg;base64,{}">"#,
            STANDARD.encode(jpeg)
        )
    };
    let link = std::path::absolute(&source.path).map_or(String::new(), |path| file_url(&path));
    let name = escape(&source.relative.to_string_lossy());
    let _ = write!(
        sheet,
        r#"<figure><button aria-pressed="{}" aria-label="Keep {name}">{}</button><figcaption><a href="{}" target="_blank">{name}</a><span>{}</span></figcaption>{}</figure>"#,
        place.keep,
        head.as_ref()
            .map_or(String::new(), |head| picture("head", head)),
        escape(&link),
        escape(&place.judgement()),
        picture("whole", whole),
    );
}

fn file_url(path: &Path) -> String {
    // Bytes, because a name need not be Unicode.
    let path = path.as_os_str().as_encoded_bytes();
    let mut url = String::from("file://");
    if !path.starts_with(b"/") {
        url.push('/'); // C:/photos
    }
    for &byte in path {
        if cfg!(windows) && byte == b'\\' {
            url.push('/');
        } else if byte.is_ascii_alphanumeric() || b"/:._~-".contains(&byte) {
            url.push(char::from(byte));
        } else {
            let _ = write!(url, "%{byte:02X}");
        }
    }
    url
}

impl Place {
    /// `None` for a photo without a bird, about which beaker knows nothing.
    pub fn stars(&self) -> Option<u8> {
        self.sharpness?;
        Some(if self.keep { 5 } else { 1 })
    }

    pub fn judgement(&self) -> String {
        match self.sharpness {
            None if self.birds == 0 => "no birds".to_string(),
            None => "nothing to judge".to_string(),
            Some(judged) if self.lacks_detail => format!("too little detail, {judged}"),
            Some(judged) => judged.to_string(),
        }
    }
}

impl Findings for Place {
    fn line(&self) -> String {
        format!(
            "series {}, {} of {}{}, {}",
            self.series,
            self.rank,
            self.of,
            if self.keep { ", keep" } else { "" },
            self.judgement()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn look_with((minute, detail): (u32, f32)) -> Look {
        let day = chrono::NaiveDate::from_ymd_opt(2026, 5, 1).unwrap();
        let judged = Judged {
            part: crate::detector::Class::Head,
            verdict: crate::sharpness::Verdict::Blurred,
            sharpness: crate::sharpness::Sharpness {
                blur: 90.0,
                resolved: 1.0,
                pixels: 300,
                detail: Some(detail),
            },
        };
        Look {
            shot: Shot {
                folder: "day".into(),
                taken: day.and_hms_opt(6, minute, 0),
                focal_mm: None,
            },
            birds: 1,
            best: Some(judged),
            head: None,
            pictures: None,
        }
    }

    /// The places of shots, each with its minute and the detail of its head, by series and rank
    fn places(shots: &[(u32, f32)], keep: u16, min_detail: u16) -> Vec<Place> {
        let looks: Vec<Look> = shots.iter().map(|&shot| look_with(shot)).collect();
        let ranked = rank(&Vec::from_iter(&looks), 2.0, keep, min_detail);
        ranked
            .into_iter()
            .flatten()
            .map(|(_, place)| place)
            .collect()
    }

    #[test]
    fn a_shot_with_too_little_detail_is_never_kept() {
        let keeps = |shots: &[(u32, f32)], keep, min_detail| {
            let places = places(shots, keep, min_detail);
            Vec::from_iter(places.iter().map(|place| place.keep))
        };
        // Two series: the best shot of the first has too little, and both shots of the second.
        let day = [(0, 140.0), (0, 160.0), (0, 150.0), (9, 149.9), (9, 0.0)];
        assert_eq!(keeps(&day, 1, 150), [false, true, false, false, false]);
        assert_eq!(keeps(&day, 9, 150), [false, true, true, false, false]);
        assert_eq!(keeps(&day, 1, 0), [true, false, false, true, false]);
    }

    #[test]
    fn a_single_blurred_shot_gets_one_star_and_the_reason() {
        let [thrown_out, kept] = [150, 0].map(|limit| places(&[(0, 90.4)], 1, limit)[0]);
        assert_eq!((thrown_out.stars(), kept.stars()), (Some(1), Some(5)));
        let reason = "series 1, 1 of 1, too little detail, head blurred (blur 90, detail 90)";
        assert_eq!(thrown_out.line(), reason);
        let line = "series 1, 1 of 1, keep, head blurred (blur 90, detail 90)";
        assert_eq!(kept.line(), line);
    }

    #[test]
    fn a_shot_without_a_head_is_not_thrown_out_and_one_without_a_bird_not_kept() {
        let [mut headless, mut empty] = [(0, 0.0), (9, 0.0)].map(look_with);
        headless.best.as_mut().unwrap().sharpness.detail = None;
        empty.best = None;
        let ranked = rank(&[&headless, &empty], 2.0, 1, 150);
        let [headless, empty] = [ranked[0][0].1, ranked[1][0].1];
        assert!(headless.keep && !empty.keep);
        assert!(!headless.lacks_detail && !empty.lacks_detail);
        assert_eq!((headless.stars(), empty.stars()), (Some(5), None));
    }

    #[test]
    fn a_shot_without_a_head_does_not_take_the_place_of_a_blurred_one() {
        let [blurred, good, mut headless] = [(0, 90.0), (0, 200.0), (0, 0.0)].map(look_with);
        let best = headless.best.as_mut().unwrap();
        best.sharpness.detail = None;
        best.part = crate::detector::Class::Bird;
        let keeps = |looks: &[&Look], keep| {
            let ranked = rank(looks, 2.0, keep, 150);
            Vec::from_iter(ranked[0].iter().map(|(_, place)| place.keep))
        };
        assert_eq!(keeps(&[&blurred, &headless], 1), [false, false]);
        assert_eq!(keeps(&[&blurred, &headless], 2), [false, true]);
        assert_eq!(keeps(&[&good, &headless], 2), [true, true]);
    }

    #[test]
    fn a_sheet_is_known_as_beakers_own() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("sheet.html");
        for series in ["<section>1", "<section>2"] {
            save_sheet(&path, series).unwrap();
            assert!(fs::read_to_string(&path).unwrap().contains(series));
        }
        fs::write(&path, "<section>3").unwrap();
        assert!(save_sheet(&path, "<section>4").is_err());
    }

    #[test]
    fn a_copy_never_replaces_another_photo() {
        let folder = tempfile::tempdir().unwrap();
        let [a, b, to] = ["a", "b", "to/a"].map(|name| folder.path().join(name));
        fs::write(&a, "1").unwrap();
        fs::write(&b, "2").unwrap();
        copy(&a, &to).unwrap();
        copy(&a, &to).unwrap();
        assert!(copy(&b, &to).is_err());
        assert_eq!(fs::read_to_string(&to).unwrap(), "1");
    }

    #[test]
    fn the_raw_file_of_a_jpeg_is_found() {
        let folder = tempfile::tempdir().unwrap();
        for name in ["a.jpg", "a.CR3", "a.PEF", "ab.CR3", "a.xmp"] {
            fs::write(folder.path().join(name), "").unwrap();
        }
        let twins = raw_twins(&folder.path().join("a.jpg"));
        assert_eq!(
            twins,
            ["a.CR3", "a.PEF"].map(|name| folder.path().join(name))
        );
        assert_eq!(raw_twins(&twins[0]), twins[1..]);
    }

    #[cfg(unix)]
    #[test]
    fn links_lead_to_files_of_any_name() {
        use std::os::unix::ffi::OsStrExt;
        let path = Path::new(std::ffi::OsStr::from_bytes(b"/a b/M\xf6nch\\.jpg"));
        assert_eq!(file_url(path), "file:///a%20b/M%F6nch%5C.jpg");
    }

    #[test]
    fn names_cannot_break_the_page() {
        assert_eq!(escape(r#"<b>"&"#), "&lt;b&gt;&quot;&amp;");
    }
}
