//! `beaker cull`

use std::fmt::Write as _;
use std::path::Path;
use std::process::ExitCode;

use anyhow::{ensure, Result};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use image::codecs::jpeg::JpegEncoder;
use image::imageops::crop_imm;
use image::RgbImage;

use super::{check_input, check_usage, find, Finder, Job};
use crate::cli::{Cull, General};
use crate::count;
use crate::detector::Bird;
use crate::mark::{may_replace, Origin};
use crate::outputs::{copies, copy_shot, create_folder, has_copy, save_bytes, Outputs};
use crate::overlay::shrunk;
use crate::photo::{parent, real, Source};
use crate::progress;
use crate::record::Record;
use crate::series::{rank, sharpest, Place, Shot};
use crate::sidecar::{self, escape};
use crate::watch::Event;

/// Longest sides of the two pictures of each photo on the sheet: all of it, and the bird's head.
const WHOLE_SIDE: u32 = 360;
const HEAD_SIDE: u32 = 480;
/// Space round the head on each side, in lengths of the head.
const HEAD_MARGIN: f32 = 0.3;

const SHEET: &str = include_str!("sheet.html");

/// JPEGs of a photo and of the head it is judged by, for the sheet.
type Pictures = (Vec<u8>, Option<Vec<u8>>);

pub fn run(args: &Cull, general: &General) -> Result<ExitCode> {
    check_usage(args.gap >= 0.0, "--gap is a number of seconds from 0")?;
    let output = args.output.as_deref();
    if let Some(sheet) = &args.sheet {
        let is_html = sheet.extension().is_some_and(|e| e == "html" || e == "htm");
        check_usage(is_html, "--sheet makes a web page: end its name in .html")?;
        ensure!(
            may_replace(sheet),
            "{} exists and is read-only or not a sheet as beaker made it; choose another name",
            sheet.display()
        );
        let is_in_output = output.is_some_and(|to| real(sheet).starts_with(real(to)));
        ensure!(
            parent(sheet).is_dir() || is_in_output,
            "there is no folder {}, where the --sheet is to go",
            parent(sheet).display()
        );
    }
    let mut found = find(&args.photos, None)?;
    check_input(args.xmp || output.is_some() || args.sheet.is_some(), &found)?;
    found.keep_shots(output);
    let copies = output.map(|to| copies(&found.photos, to)).transpose()?;
    let mut job = Job::new(found, &args.photos, general, None, |record| {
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
                .then(|| pictures_of(&photo.pixels, record.birds()))
                .transpose()
        },
        |source, record, pictures| {
            seen.push((source.clone(), record, pictures));
            Ok(())
        },
    );
    if told.is_err() {
        return job.finish(told);
    }

    let shot = |(source, record, _): &(Source, Record, _)| {
        Shot::new(&source.path, record.taken, record.focal_mm, record.birds())
    };
    let shots = Vec::from_iter(seen.iter().map(shot));
    let timeless = shots.iter().filter(|shot| shot.taken.is_none()).count();
    if timeless > 0 && shots.len() > 1 {
        log::warn!(
            "Found no capture time in {}; each such photo is a series of its own",
            count(timeless, "photo")
        );
    }
    let ranked = rank(
        &Vec::from_iter(&shots),
        args.gap,
        args.keep,
        args.min_detail,
    );
    let is_out = |series: &&Vec<(usize, Place)>| {
        let has = |what: fn(&Place) -> bool| series.iter().any(|(_, place)| what(place));
        has(|place| place.lacks_detail) && !has(|place| place.keep)
    };
    let out = Vec::from_iter(ranked.iter().filter(is_out));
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
            // Whether or not the line can be printed, the other photos get their copies and stars.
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
    let summary = format!(
        "{} to keep of {all}, from {} series",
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
    if let (Some(folder), true) = (output, old_copies > 0) {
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
    job.finish(told)
}

fn save_sheet(path: &Path, series: &str) -> Result<()> {
    let (start, rest) = SHEET.split_once("{{mark}}").expect("the page has a mark");
    let rest = rest.replace("{{series}}", series);
    let mark = Origin::many().mark(format!("{start}{rest}").as_bytes());
    let page = format!("{start}{mark}{rest}");
    save_bytes(path, page.as_bytes(), may_replace)
}

/// Copies the photo if it is to `keep`, and writes down its `stars`. Tells whether those that it has are
/// the photographer's, which stay.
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

fn pictures_of(pixels: &RgbImage, birds: &[Bird]) -> Result<Pictures> {
    let head = sharpest(birds).and_then(|bird| {
        let bbox = bird.head.unwrap_or(bird.body).bbox;
        let bbox = bbox.padded(HEAD_MARGIN);
        let rect = bbox.square_pixels(pixels.width(), pixels.height())?;
        let crop = crop_imm(pixels, rect.x, rect.y, rect.width, rect.height);
        Some(jpeg(&shrunk(&crop.to_image(), HEAD_SIDE)))
    });
    Ok((jpeg(&shrunk(pixels, WHOLE_SIDE))?, head.transpose()?))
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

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
