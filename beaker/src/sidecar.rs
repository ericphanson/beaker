//! XMP sidecar files, from which photo programs read star ratings and keywords.

use std::fmt::Write as _;
use std::path::Path;
use std::{fs, io};

use anyhow::{ensure, Context, Result};

use crate::outputs::{save_bytes, Outputs};
use crate::photo::Source;

/// The name of the program that wrote a sidecar. It shows whether beaker or the photographer chose the stars.
const PROPOSED: &str = "beaker";
const DECIDED: &str = "beaker, stars by the photographer";

/// The contents of a sidecar file written by beaker.
#[derive(Debug, Default, PartialEq)]
pub struct Sidecar {
    pub stars: Option<u8>,
    /// Whether the photographer chose the stars in the GUI, as opposed to a suggestion by beaker.
    pub is_decided: bool,
    pub keywords: Vec<String>,
}

/// The stars that the photographer chose earlier.
pub fn decided_stars(photo: &Source, outputs: &Outputs) -> Option<u8> {
    let (_, sidecar) = load(photo, outputs, &outputs.sidecar(photo)).ok()?;
    sidecar.filter(|sidecar| sidecar.is_decided)?.stars
}

/// Updates the sidecar of a photo. A sidecar that was written or edited by another program is never changed. It is an
/// error if there is something to write in that case.
pub fn update(
    photo: &Source,
    outputs: &Outputs,
    mut change: impl FnMut(&mut Sidecar),
) -> Result<()> {
    let path = outputs.sidecar(photo);
    change_one(photo, outputs, &path, &mut change)?;
    // Otherwise the next `load` would use an outdated decision from that file.
    let long = outputs.long_sidecar(photo);
    let long = long.filter(|long| *long != path && read(long).is_some());
    long.map_or(Ok(()), |long| change_one(photo, outputs, &long, change))
}

fn change_one(
    photo: &Source,
    outputs: &Outputs,
    path: &Path,
    change: impl FnOnce(&mut Sidecar),
) -> Result<()> {
    let (old, sidecar) = load(photo, outputs, path)?;
    let is_anothers = sidecar.is_none();
    let mut sidecar = sidecar.unwrap_or_default();
    let was_silent = sidecar == Sidecar::default();
    change(&mut sidecar);
    let is_silent = sidecar == Sidecar::default();
    let text = sidecar.text();
    if (was_silent && is_silent) || old.as_ref() == Some(&text) {
        return Ok(());
    }
    ensure!(
        !is_anothers,
        "{} was written or edited by another program, so it was not changed",
        path.display()
    );
    let is_read_only = fs::metadata(path).is_ok_and(|file| file.permissions().readonly());
    ensure!(
        !is_read_only,
        "{} is read-only, so it was not changed",
        path.display()
    );
    ensure!(
        photo.path.exists(),
        "{} no longer exists, so no sidecar was written for it",
        photo.path.display()
    );
    let is_as_read = |path: &Path| fs::read_to_string(path).ok() == old;
    save_bytes(path, text.as_bytes(), is_as_read)
}

/// The text of a photo's sidecar at `path`, if it exists, and its parsed contents, which are `None` if another program
/// has written or edited it.
///
/// The sidecar of `a.jpg` is `a.xmp`, but if there is also an `a.tif`, it is `a.jpg.xmp`. An earlier decision may
/// therefore be in the other file. If `a.jpg.xmp` exists, its decision is used, and otherwise the one in `a.xmp`.
fn load(
    photo: &Source,
    outputs: &Outputs,
    path: &Path,
) -> Result<(Option<String>, Option<Sidecar>)> {
    let (text, mut sidecar) = match fs::read_to_string(path) {
        Ok(text) => {
            let sidecar = Sidecar::read(&text);
            (Some(text), sidecar)
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => (None, Some(Sidecar::default())),
        // Beaker only writes UTF-8, so another program has written this file.
        Err(error) if error.kind() == io::ErrorKind::InvalidData => (None, None),
        Err(error) => return Err(error).with_context(|| format!("cannot read {}", path.display())),
    };
    let long = outputs.long_sidecar(photo);
    let short = text.is_none().then(|| photo.path.with_extension("xmp"));
    let mut others = [long, short].into_iter().flatten();
    let decision = others.find_map(|other| read(&other).filter(|other| other.is_decided));
    if let (Some(sidecar), Some(decision)) = (&mut sidecar, decision) {
        sidecar.stars = decision.stars;
        sidecar.is_decided = true;
    }
    Ok((text, sidecar))
}

/// `None` if the file does not exist, or if another program has written or edited it.
fn read(path: &Path) -> Option<Sidecar> {
    Sidecar::read(&fs::read_to_string(path).ok()?)
}

impl Sidecar {
    /// `None` if this is not exactly what beaker would write.
    fn read(text: &str) -> Option<Self> {
        let after = |start| text.split(start).skip(1);
        let until = |rest: &str, end| rest.split(end).next().unwrap_or_default().to_string();
        let sidecar = Self {
            stars: after("xmp:Rating=\"").find_map(|rest| until(rest, "\"").parse().ok()),
            is_decided: after("x:xmptk=\"").any(|rest| until(rest, "\"") == DECIDED),
            keywords: after("<rdf:li>")
                .map(|rest| unescape(&until(rest, "</rdf:li>")))
                .collect(),
        };
        Some(sidecar).filter(|sidecar| sidecar.text() == text)
    }

    /// The contents of the file.
    pub fn text(&self) -> String {
        let tool = if self.is_decided { DECIDED } else { PROPOSED };
        let mut about = String::new();
        if let Some(stars) = self.stars {
            let _ = write!(
                about,
                r#" xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="{stars}""#
            );
        }
        if self.keywords.is_empty() {
            about += "/>";
        } else {
            about +=
                " xmlns:dc=\"http://purl.org/dc/elements/1.1/\">\n   <dc:subject>\n    <rdf:Bag>\n";
            for keyword in &self.keywords {
                let _ = writeln!(about, "     <rdf:li>{}</rdf:li>", escape(keyword));
            }
            about += "    </rdf:Bag>\n   </dc:subject>\n  </rdf:Description>";
        }
        format!(
            r#"<?xpacket begin="{}" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="{tool}">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""{about}
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>
"#,
            '\u{feff}'
        )
    }
}

/// Escapes text for XML and HTML.
pub fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn unescape(text: &str) -> String {
    text.replace("&quot;", "\"")
        .replace("&gt;", ">")
        .replace("&lt;", "<")
        .replace("&amp;", "&")
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    const NAMES: [&str; 2] = ["Ross's Goose", "<Anser> & \"rossii\" &lt;"];

    fn rate(stars: u8) -> impl FnMut(&mut Sidecar) {
        move |sidecar| sidecar.stars = Some(stars)
    }

    fn decide(stars: u8) -> impl FnMut(&mut Sidecar) {
        move |sidecar| {
            sidecar.stars = Some(stars);
            sidecar.is_decided = true;
        }
    }

    fn name(names: &[&str]) -> impl FnMut(&mut Sidecar) {
        let names: Vec<String> = names.iter().map(|name| name.to_string()).collect();
        move |sidecar| sidecar.keywords = names.clone()
    }

    /// Creates a photo in a directory, and the outputs that determine the name of its sidecar.
    fn photo(folder: &TempDir, name: &str) -> (Source, Outputs) {
        let path = folder.path().join(name);
        fs::write(&path, "").unwrap();
        let photo = Source {
            path,
            relative: name.into(),
        };
        let outputs = Outputs::new(std::slice::from_ref(&photo), None);
        (photo, outputs)
    }

    #[test]
    fn stars_and_keywords_survive_each_other_in_either_order() {
        let folder = tempfile::tempdir().unwrap();
        let [(a, to_a), (b, to_b)] = ["a.jpg", "b.jpg"].map(|name| photo(&folder, name));
        update(&a, &to_a, rate(1)).unwrap();
        update(&a, &to_a, name(&NAMES)).unwrap();
        update(&a, &to_a, rate(5)).unwrap();
        update(&b, &to_b, name(&["Magpie"])).unwrap();
        update(&b, &to_b, rate(5)).unwrap();
        update(&b, &to_b, name(&NAMES)).unwrap();
        let read = |name| fs::read_to_string(folder.path().join(name)).unwrap();
        let text = read("a.xmp");
        assert_eq!(text, read("b.xmp"));
        assert!(text.contains("xmp:Rating=\"5\""), "{text}");
        assert!(text.contains("<rdf:li>Ross's Goose</rdf:li>"), "{text}");
        assert_eq!(Sidecar::read(&text).unwrap().keywords, NAMES);
    }

    #[test]
    fn decisions_are_told_from_proposals_and_outlive_names_and_a_photo_of_the_same_name() {
        let folder = tempfile::tempdir().unwrap();
        let (a, outputs) = photo(&folder, "a.jpg");
        assert_eq!(decided_stars(&a, &outputs), None);
        update(&a, &outputs, rate(1)).unwrap();
        assert_eq!(decided_stars(&a, &outputs), None);
        update(&a, &outputs, decide(1)).unwrap();
        update(&a, &outputs, name(&NAMES)).unwrap();
        assert_eq!(decided_stars(&a, &outputs), Some(1));

        let (tif, to_tif) = photo(&folder, "a.tif");
        let outputs = Outputs::new(std::slice::from_ref(&a), None);
        assert!(outputs.sidecar(&a).ends_with("a.jpg.xmp"));
        assert_eq!(decided_stars(&a, &outputs), Some(1));
        update(&a, &outputs, decide(5)).unwrap();
        assert_eq!(decided_stars(&a, &outputs), Some(5));
        // The two photos can show different birds, so keywords are not taken over.
        update(&tif, &to_tif, rate(1)).unwrap();
        assert!(read(&to_tif.sidecar(&tif)).unwrap().keywords.is_empty());

        fs::remove_file(&tif.path).unwrap();
        let alone = Outputs::new(std::slice::from_ref(&a), None);
        assert!(alone.sidecar(&a).ends_with("a.xmp"));
        assert_eq!(decided_stars(&a, &alone), Some(5));
        update(&a, &alone, decide(1)).unwrap();
        for outputs in [&alone, &outputs] {
            assert_eq!(decided_stars(&a, outputs), Some(1));
        }
        assert_eq!(read(&alone.sidecar(&a)).unwrap().keywords, NAMES);
    }

    #[test]
    fn a_photo_named_after_another_has_stars_of_its_own() {
        let folder = tempfile::tempdir().unwrap();
        let (copy, to_copy) = photo(&folder, "a.jpg.png");
        let (a, outputs) = photo(&folder, "a.jpg");
        assert!(to_copy.sidecar(&copy).ends_with("a.jpg.xmp"));
        update(&copy, &to_copy, decide(5)).unwrap();
        update(&a, &outputs, decide(1)).unwrap();
        assert_eq!(decided_stars(&copy, &to_copy), Some(5));
        assert_eq!(decided_stars(&a, &outputs), Some(1));
    }

    #[test]
    fn another_programs_edits_are_never_replaced() {
        let folder = tempfile::tempdir().unwrap();
        let (a, outputs) = photo(&folder, "a.jpg");
        update(&a, &outputs, decide(5)).unwrap();
        let path = outputs.sidecar(&a);
        let ours = fs::read_to_string(&path).unwrap();
        for theirs in [
            b"<x:xmpmeta x:xmptk=\"darktable\"/>".to_vec(),
            b"\xff\xfe<\0x\0".to_vec(),
            // Edited by hand, or by a program that keeps beaker's name in the file.
            ours.replace("xmp:Rating", "xmp:Label=\"Red\" xmp:Rating")
                .into_bytes(),
            Vec::new(),
        ] {
            fs::write(&path, &theirs).unwrap();
            let error = update(&a, &outputs, rate(1)).unwrap_err().to_string();
            assert!(error.contains("edited by another program"), "{error}");
            assert!(update(&a, &outputs, name(&NAMES)).is_err());
            // This is not an error if there is nothing to write.
            update(&a, &outputs, name(&[])).unwrap();
            assert_eq!(fs::read(&path).unwrap(), theirs);
            assert_eq!(decided_stars(&a, &outputs), None);
        }
    }

    #[test]
    fn a_read_only_sidecar_stays() {
        let folder = tempfile::tempdir().unwrap();
        let (a, outputs) = photo(&folder, "a.jpg");
        update(&a, &outputs, rate(5)).unwrap();
        let path = outputs.sidecar(&a);
        let mut permissions = fs::metadata(&path).unwrap().permissions();
        permissions.set_readonly(true);
        fs::set_permissions(&path, permissions).unwrap();
        update(&a, &outputs, rate(5)).unwrap();
        let error = update(&a, &outputs, rate(1)).unwrap_err().to_string();
        assert!(error.contains("a.xmp is read-only"), "{error}");
        assert!(fs::read_to_string(&path).unwrap().contains("\"5\""));
    }

    #[test]
    fn there_is_no_sidecar_without_its_photo() {
        let folder = tempfile::tempdir().unwrap();
        let day = folder.path().join("day");
        let photo = Source {
            path: day.join("a.jpg"),
            relative: "a.jpg".into(),
        };
        let outputs = Outputs::new(std::slice::from_ref(&photo), None);
        let error = update(&photo, &outputs, rate(5)).unwrap_err().to_string();
        assert!(error.contains("a.jpg no longer exists"), "{error}");
        assert!(!day.exists());
    }

    #[test]
    fn there_is_no_sidecar_without_anything_to_say() {
        let folder = tempfile::tempdir().unwrap();
        let (a, outputs) = photo(&folder, "a.jpg");
        let path = outputs.sidecar(&a);
        update(&a, &outputs, name(&[])).unwrap();
        assert!(!path.exists());
        // But old names are removed.
        update(&a, &outputs, name(&NAMES)).unwrap();
        let (tif, to_tif) = photo(&folder, "a.tif");
        update(&tif, &to_tif, name(&[])).unwrap();
        assert!(!to_tif.sidecar(&tif).exists());
        update(&a, &outputs, name(&[])).unwrap();
        assert!(!fs::read_to_string(&path).unwrap().contains("Ross"));
    }
}
