//! `beaker cull`

use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use image::codecs::jpeg::JpegEncoder;
use image::imageops::{crop_imm, resize, thumbnail, FilterType};
use image::RgbImage;
use serde::Serialize;

use super::detect::{judge, Judged};
use super::{find, open, Job};
use crate::cli::{Cull, General};
use crate::detector::{Bird, Detector};
use crate::mark::Origin;
use crate::models::Role;
use crate::outputs::{save_bytes, Outputs};
use crate::photo::{is_raw, is_unreadable, parent, real, Photo, Source};
use crate::report::{count, Failure, Findings, Report, Run};
use crate::series::{better, group, Shot};

/// Longest sides of the two pictures of each photo on the sheet: all of it, and the bird's head.
const WHOLE_SIDE: u32 = 360;
const HEAD_SIDE: u32 = 480;
/// Space round the head on each side, in lengths of the head.
const HEAD_MARGIN: f32 = 0.3;

const SHEET: &str = include_str!("sheet.html");

/// What one photo shows.
struct Look {
    shot: Shot,
    birds: usize,
    best: Option<Judged>,
    /// JPEGs of the whole photo and of the head, for the sheet.
    pictures: Option<(Vec<u8>, Option<Vec<u8>>)>,
}

/// A photo's place among the shots like it.
#[derive(Debug, Serialize)]
struct Place {
    /// Counts from 1, in the order of the photos.
    series: usize,
    /// 1 is the best shot of the series.
    rank: usize,
    of: usize,
    keep: bool,
    birds: usize,
    /// Of the sharpest bird.
    #[serde(skip_serializing_if = "Option::is_none")]
    sharpness: Option<Judged>,
}

pub fn run(args: &Cull, general: &General) -> Result<ExitCode> {
    ensure!(
        args.gap >= 0.0,
        "--gap is a number of seconds, so {} makes no sense",
        args.gap
    );
    if let Some(sheet) = &args.sheet {
        let is_html = sheet.extension().is_some_and(|e| e == "html" || e == "htm");
        ensure!(is_html, "--sheet makes a web page: end its name in .html");
        ensure!(
            Origin::many().may_write(sheet),
            "{} exists and is not a sheet as beaker made it; choose another name",
            sheet.display()
        );
    }
    let mut found = find(&args.photos);
    found.keep_shots(args.copy_to.as_deref());
    let job = Job::with(found, "cull", &args.photos, general)?;
    let copies = (args.copy_to.as_deref()).map(|to| (to, Outputs::new(&job.sources, Some(to))));
    if let Some((folder, copies)) = &copies {
        let mut sources = job.sources.iter();
        ensure!(
            !sources.any(|source| real(&copy_of(source, copies)) == real(&source.path)),
            "the photos are in {} already; copy them to another folder",
            folder.display()
        );
    }
    let mut detector = Detector::new(open(Role::Detect, &args.model, general)?)?;
    let run = Run::new(vec![detector.model.run.clone()]);

    let mut failed = 0;
    let mut looks = Vec::new();
    let options = args.search.options(0);
    let told = job.each(
        |photo| detector.find(&photo.pixels, options),
        |saver, photo, birds| {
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

    let shots: Vec<Shot> = looks.iter().map(|(_, r)| r.findings.shot.clone()).collect();
    let mut looks: Vec<_> = looks.into_iter().map(Some).collect();
    let mut sheet = String::new();
    let (mut series_count, mut kept, mut old_copies) = (0, 0, 0);
    let told = (|| {
        for mut series in group(&shots, args.gap) {
            series_count += 1;
            let of = series.len();
            let mut series: Vec<_> = series.drain(..).filter_map(|i| looks[i].take()).collect();
            // Stable, so among equals the earlier shot wins.
            series.sort_by(|(_, a), (_, b)| {
                let key = |look: &Look| look.best.map(|j| (j.part, j.sharpness));
                better(key(&a.findings), key(&b.findings))
            });
            sheet += "<section>";
            for (k, (source, report)) in series.into_iter().enumerate() {
                let mut pictures = None;
                let report = report.map(|look| {
                    pictures = look.pictures;
                    Place {
                        series: series_count,
                        rank: k + 1,
                        of,
                        keep: k < args.keep.into() && look.best.is_some(),
                        birds: look.birds,
                        sharpness: look.best,
                    }
                });
                kept += usize::from(report.findings.keep);
                if let Some(pictures) = pictures {
                    add_card(&mut sheet, &source, &report.findings, &pictures);
                }
                let copy_of = copies.as_ref().map(|(_, copies)| copy_of(&source, copies));
                if let Some(copy) = copy_of.as_ref().filter(|_| !report.findings.keep) {
                    old_copies += usize::from(is_copy(&source.path, copy).unwrap_or(false));
                }
                match save(args, &job, &source, copy_of, &report)
                    .and_then(|()| job.record(&job.saver(&source, report.taken), &report, &run))
                {
                    Ok(()) => job.tell(&report)?,
                    Err(error) => {
                        failed += 1;
                        job.tell_failure(&Failure::new(&source, &error))?;
                    }
                }
            }
            sheet += "</section>\n";
        }
        io::Result::Ok(())
    })();
    log::info!(
        "{} to keep, from {} series",
        count(kept, "photo"),
        series_count
    );
    if let (Some(folder), true) = (&args.copy_to, old_copies > 0) {
        log::warn!(
            "{} also holds {} of an earlier run that this one would not keep",
            folder.display(),
            count(old_copies, "photo")
        );
    }
    if let Some(path) = &args.sheet {
        save_sheet(path, &sheet)?;
    }
    job.finish(told, failed)
}

fn save_sheet(path: &Path, series: &str) -> Result<()> {
    let (start, rest) = SHEET.split_once("{{mark}}\n").expect("the page has a mark");
    let rest = rest.replace("{{series}}", series);
    let origin = Origin::many();
    let page = format!("{start}{}{rest}", origin.mark(rest.as_bytes()));
    save_bytes(path, page.as_bytes(), |path| origin.may_write(path))
}

fn look(photo: &Photo, source: &Source, birds: &[Bird], with_pictures: bool) -> Result<Look> {
    let best = sharpest(birds, photo);
    let pictures = if with_pictures {
        let head = best.map(|(bird, _)| bird.head.unwrap_or(bird.body).bbox);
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
            portrait: photo.pixels.height() > photo.pixels.width(),
        },
        birds: birds.len(),
        best: best.map(|(_, judged)| judged),
        pictures,
    })
}

fn sharpest<'a>(birds: &'a [Bird], photo: &Photo) -> Option<(&'a Bird, Judged)> {
    birds
        .iter()
        .filter_map(|bird| Some((bird, judge(bird, photo)?)))
        .min_by(|(_, a), (_, b)| better(Some((a.part, a.sharpness)), Some((b.part, b.sharpness))))
}

fn save(
    args: &Cull,
    job: &Job,
    source: &Source,
    copy_to: Option<PathBuf>,
    report: &Report<Place>,
) -> Result<()> {
    if let Some(to) = copy_to.filter(|_| report.findings.keep) {
        copy(&source.path, &to)?;
        for raw in raw_twins(&source.path) {
            copy(
                &raw,
                &to.with_file_name(raw.file_name().unwrap_or_default()),
            )?;
        }
    }
    if let Some(stars) = report.findings.stars().filter(|_| args.xmp) {
        save_stars(&job.outputs.sidecar(source), stars)?;
    }
    Ok(())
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

/// Saves the stars where no other program has saved anything.
fn save_stars(path: &Path, stars: u8) -> Result<()> {
    let is_ours = |path: &Path| match fs::read_to_string(path) {
        Ok(text) => (1..=5).any(|stars| text == xmp(stars)),
        Err(error) => error.kind() == io::ErrorKind::NotFound,
    };
    ensure!(
        is_ours(path),
        "{} has edits by another program, so the stars were not saved",
        path.display()
    );
    save_bytes(path, xmp(stars).as_bytes(), is_ours)
}

fn xmp(stars: u8) -> String {
    format!(
        r#"<?xpacket begin="{}" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="beaker">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="{stars}"/>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>
"#,
        '\u{feff}'
    )
}

fn shrunk(pixels: &RgbImage, longest_side: u32) -> RgbImage {
    let (width, height) = pixels.dimensions();
    let share = f64::from(longest_side) / f64::from(width.max(height));
    if share >= 1.0 {
        return pixels.clone();
    }
    let to = |side: u32| ((f64::from(side) * share).round() as u32).max(1);
    let (width, height) = (to(width), to(height));
    // `thumbnail` is fast but uneven at small ratios.
    if share < 0.25 {
        thumbnail(pixels, width, height)
    } else {
        resize(pixels, width, height, FilterType::Triangle)
    }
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

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

impl Place {
    /// `None` for a photo without a bird, about which beaker knows nothing.
    fn stars(&self) -> Option<u8> {
        self.sharpness?;
        Some(if self.keep { 5 } else { 1 })
    }

    fn judgement(&self) -> String {
        match self.sharpness {
            None if self.birds == 0 => "no birds".to_string(),
            None => "nothing to judge".to_string(),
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

    #[test]
    fn stars_tell_what_to_keep_not_how_sharp_it_is() {
        let blurred = Judged {
            part: crate::detector::Class::Head,
            verdict: crate::sharpness::Verdict::Blurred,
            sharpness: crate::sharpness::Sharpness {
                blur: 90.0,
                resolved: 1.0,
                pixels: 300,
            },
        };
        let place = |keep, sharpness| Place {
            series: 1,
            rank: 1,
            of: 2,
            keep,
            birds: 1,
            sharpness,
        };
        assert_eq!(place(true, Some(blurred)).stars(), Some(5));
        assert_eq!(place(false, Some(blurred)).stars(), Some(1));
        assert_eq!(place(false, None).stars(), None);
    }

    #[test]
    fn stars_do_not_replace_another_programs_edits() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("a.xmp");
        save_stars(&path, 5).unwrap();
        save_stars(&path, 1).unwrap();
        assert!(fs::read_to_string(&path)
            .unwrap()
            .contains("xmp:Rating=\"1\""));
        for edited in [
            "<x:xmpmeta x:xmptk=\"darktable\"/>",
            &xmp(5).replace("/>", " xmp:Label=\"Red\"/>"),
        ] {
            fs::write(&path, edited).unwrap();
            assert!(save_stars(&path, 5).is_err());
            assert_eq!(fs::read_to_string(&path).unwrap(), edited);
        }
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
