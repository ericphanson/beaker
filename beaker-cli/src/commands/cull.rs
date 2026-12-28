//! `beaker cull`

use std::fmt::Write as _;
use std::path::Path;
use std::process::ExitCode;

use anyhow::{ensure, Result};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use beaker::count;
use beaker::detector::{best, Bird};
use beaker::mark::{may_replace, Origin};
use beaker::outputs::{copies, copy_shot, create_folder, has_copy, save_bytes, Outputs};
use beaker::overlay::shrunk;
use beaker::photo::{parent, real, Photo, Source};
use beaker::record::Record;
use beaker::series::{rank, Place, Rules, Shot};
use beaker::sidecar::{self, escape};
use beaker::watch::Event;
use image::codecs::jpeg::JpegEncoder;
use image::RgbImage;

use super::{check_input, check_usage, find, standard_input, Finder, Job};
use crate::cli::{Cull, General};
use crate::progress;

/// The HTML page shows the whole photo and the bird's head, scaled down to these sizes.
const WHOLE_SIDE: u32 = 360;
const HEAD_SIDE: u32 = 480;
/// Margin around the head on each side, as a fraction of its size.
const HEAD_MARGIN: f32 = 0.3;

const SHEET: &str = include_str!("sheet.html");

/// JPEGs of the photo and of the head that it is judged by, for the HTML page.
type Pictures = (Vec<u8>, Option<Vec<u8>>);

pub fn run(args: &Cull, general: &General) -> Result<ExitCode> {
    check_usage(args.gap >= 0.0, "--gap must not be negative")?;
    let is_limit = args.min_detail.is_none_or(|detail| detail >= 0.0);
    check_usage(is_limit, "--min-detail must not be negative")?;
    let output = args.output.as_deref();
    if let Some(sheet) = &args.sheet {
        let is_html = sheet.extension().is_some_and(|e| e == "html" || e == "htm");
        check_usage(is_html, "the file name for --sheet must end in .html")?;
        ensure!(
            may_replace(sheet),
            "{} already exists, but is read-only or was not created by beaker; choose another name for --sheet",
            sheet.display()
        );
        let is_in_output = output.is_some_and(|to| real(sheet).starts_with(real(to)));
        ensure!(
            parent(sheet).is_dir() || is_in_output,
            "cannot save the --sheet, because the directory {} does not exist",
            parent(sheet).display()
        );
    }
    let mut found = find(&args.photos, None, standard_input())?;
    check_input(args.xmp || output.is_some() || args.sheet.is_some(), &found)?;
    found.keep_shots(output);
    let copies = output.map(|to| copies(&found.photos, to)).transpose()?;
    let mut job = Job::of_found(found, &args.photos, general, None, |record| {
        record.cull = None;
        record.birds.is_none() || record.width.is_none() || args.sheet.is_some()
    })?;
    job.saves = args.xmp || copies.is_some() || args.sheet.is_some();
    for folder in output.into_iter().chain(args.sheet.as_deref().map(parent)) {
        create_folder(folder)?;
    }
    let finder = Finder::new(&job, &args.model, &args.search)?;

    let mut seen = Vec::new();
    let told = job.each(
        |_, photo, record| {
            finder.find(photo, record)?;
            let pictures = args.sheet.is_some();
            pictures
                .then(|| pictures_of(photo, record.birds()))
                .transpose()
        },
        |source, record, pictures| {
            seen.push((source.clone(), record, pictures));
            Ok(())
        },
    );
    if told.is_err() {
        return job.finish(told, None);
    }

    let shot = |(source, record, _): &(Source, Record, _)| {
        Shot::new(&source.path, record.taken, record.focal_mm, record.birds())
    };
    let shots = Vec::from_iter(seen.iter().map(shot));
    let timeless = shots.iter().filter(|shot| shot.taken.is_none()).count();
    if timeless > 0 && shots.len() > 1 {
        log::warn!(
            "Photos without a capture time form their own series ({})",
            count(timeless, "photo")
        );
    }
    let rules = Rules {
        gap: args.gap,
        by_pose: args.by_pose,
        keep: args.keep,
        detail: args.min_detail,
    };
    let ranked = rank(&Vec::from_iter(&shots), &rules);
    let mut sheet = String::new();
    let all = seen.len();
    let (mut done, mut kept, mut old_copies, mut decided) = (0, 0, 0, 0);
    let mut told = Ok(());
    for series in &ranked {
        sheet += "<section>";
        for &(i, place) in series {
            let (source, record, pictures) = &mut seen[i];
            record.cull = Some(place);
            let birds = record.birds();
            if let Some(pictures) = pictures.take() {
                let judgement = place.judgement(birds);
                add_card(&mut sheet, source, place.keep, &judgement, &pictures);
            }
            let stars = place.stars(birds);
            if args.xmp || copies.is_some() {
                progress::watch().tell(Event::Saving { done, all });
                done += 1;
            }
            let saved = save(
                args,
                &job.outputs,
                source,
                place.keep,
                stars,
                copies.as_ref(),
            );
            // The other photos are still copied and rated if the output can't be printed.
            told = told.and(match saved {
                Ok(is_decided) => {
                    decided += usize::from(is_decided);
                    job.tell(record, &place.line(birds))
                }
                Err(error) => job.fail(record, &error),
            });
            kept += usize::from(place.keep);
            if let Some(copies) = copies.as_ref().filter(|_| !place.keep) {
                old_copies += usize::from(has_copy(source, copies));
            }
        }
        sheet += "</section>\n";
    }
    let is_rejected = |series: &&Vec<(usize, Place)>| {
        let has = |what: fn(&Place) -> bool| series.iter().any(|(_, place)| what(place));
        has(|place| place.lacks_detail) && !has(|place| place.keep)
    };
    let rejected = Vec::from_iter(ranked.iter().filter(is_rejected));
    if !rejected.is_empty() {
        log::warn!(
            "Kept nothing from {} of {} series ({}), because no head in them reaches --min-detail",
            rejected.len(),
            ranked.len(),
            count(rejected.iter().map(|series| series.len()).sum(), "photo")
        );
    }
    if let (Some(folder), true) = (output, old_copies > 0) {
        log::warn!(
            "{} still contains {} from an earlier run that would not be kept now",
            folder.display(),
            count(old_copies, "photo")
        );
    }
    if decided > 0 {
        log::warn!(
            "Did not change the ratings that you set in beaker-gui ({})",
            count(decided, "photo")
        );
    }
    if let Some(path) = &args.sheet {
        save_sheet(path, &sheet)?;
    }
    let end = format!(
        "{kept} of {} to keep, from {} series",
        count(all, "photo"),
        ranked.len()
    );
    job.finish(told, Some(end))
}

fn save_sheet(path: &Path, series: &str) -> Result<()> {
    let (start, rest) = SHEET
        .split_once("{{mark}}")
        .expect("the template contains {{mark}}");
    let rest = rest.replace("{{series}}", series);
    let mark = Origin::many().mark(format!("{start}{rest}").as_bytes());
    let page = format!("{start}{mark}{rest}");
    save_bytes(path, page.as_bytes(), may_replace)
}

/// Copies the photo if we `keep` it, and saves its `stars`. Returns true if the user already rated the photo in
/// beaker-gui, in which case the rating is not changed.
fn save(
    args: &Cull,
    outputs: &Outputs,
    source: &Source,
    keep: bool,
    stars: Option<u8>,
    copies: Option<&Outputs>,
) -> Result<bool> {
    if let Some(copies) = copies.filter(|_| keep) {
        copy_shot(source, copies)?;
    }
    let mut is_decided = false;
    if args.xmp {
        sidecar::update(source, outputs, |sidecar| {
            is_decided |= sidecar.is_decided;
            if !is_decided {
                sidecar.stars = stars;
            }
        })?;
    }
    Ok(is_decided)
}

fn pictures_of(photo: &Photo, birds: &[Bird]) -> Result<Pictures> {
    let head = best(birds).and_then(|bird| {
        let bbox = bird.head.unwrap_or(bird.body).bbox;
        let crop = photo.crop(bbox, HEAD_MARGIN, false)?.into_rgb8();
        Some(jpeg(&shrunk(&crop, HEAD_SIDE)))
    });
    Ok((jpeg(&shrunk(&photo.pixels, WHOLE_SIDE))?, head.transpose()?))
}

fn jpeg(pixels: &RgbImage) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    JpegEncoder::new_with_quality(&mut bytes, 82).encode_image(pixels)?;
    Ok(bytes)
}

fn add_card(
    sheet: &mut String,
    source: &Source,
    keep: bool,
    judgement: &str,
    (whole, head): &Pictures,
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
        keep,
        head.as_ref()
            .map_or(String::new(), |head| picture("head", head)),
        escape(&link),
        escape(judgement),
        picture("whole", whole),
    );
}

fn file_url(path: &Path) -> String {
    // File names are not always valid Unicode.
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn only_pages_created_by_beaker_are_overwritten() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("sheet.html");
        for series in ["<section>1", "<section>2"] {
            save_sheet(&path, series).unwrap();
            assert!(fs::read_to_string(&path).unwrap().contains(series));
        }
        fs::write(&path, "<section>3").unwrap();
        assert!(save_sheet(&path, "<section>4").is_err());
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
