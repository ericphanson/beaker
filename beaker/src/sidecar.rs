//! XMP files beside photos, where photo programs look for stars and keywords.

use std::fmt::Write as _;
use std::path::Path;
use std::{fs, io};

use anyhow::{ensure, Context, Result};

use crate::outputs::{save_bytes, Outputs};
use crate::photo::Source;

/// What a sidecar gives as the program that wrote it, by whose the stars are.
const PROPOSED: &str = "beaker";
const DECIDED: &str = "beaker, stars by the photographer";

/// What beaker says about a photo.
#[derive(Debug, Default, PartialEq)]
pub struct Sidecar {
    pub stars: Option<u8>,
    /// Whether the stars are what the photographer decided in the window, not what beaker proposes.
    pub is_decided: bool,
    pub keywords: Vec<String>,
}

/// The stars that the photographer decided on at an earlier time.
pub fn decided_stars(photo: &Source, outputs: &Outputs) -> Option<u8> {
    let (_, sidecar) = load(photo, &outputs.sidecar(photo)).ok()?;
    sidecar.filter(|sidecar| sidecar.is_decided)?.stars
}

/// Changes what a photo's sidecar says. One that beaker cannot have written like this is left alone,
/// and is an error if there is something to say.
pub fn update(photo: &Source, outputs: &Outputs, change: impl FnOnce(&mut Sidecar)) -> Result<()> {
    let path = &outputs.sidecar(photo);
    let (old, sidecar) = load(photo, path)?;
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
        "{} has edits by another program, so nothing was saved in it",
        path.display()
    );
    let is_read_only = fs::metadata(path).is_ok_and(|file| file.permissions().readonly());
    ensure!(
        !is_read_only,
        "{} is read-only, so nothing was saved in it",
        path.display()
    );
    // Its folder may have been moved since the photo was read, and would be made anew.
    ensure!(
        photo.path.exists(),
        "{} is no longer there, so nothing was saved beside it",
        photo.path.display()
    );
    let is_as_read = |path: &Path| fs::read_to_string(path).ok() == old;
    save_bytes(path, text.as_bytes(), is_as_read)
}

/// The text of a photo's sidecar at `path`, if there is one, and what beaker says there: `None` if
/// another program wrote it.
fn load(photo: &Source, path: &Path) -> Result<(Option<String>, Option<Sidecar>)> {
    match fs::read_to_string(path) {
        Ok(text) => {
            let sidecar = Sidecar::read(&text);
            Ok((Some(text), sidecar))
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            // The file of `a.jpg` was `a.xmp` until `a.tif` came beside it.
            let before = fs::read_to_string(photo.path.with_extension("xmp"));
            let before = before.ok().and_then(|text| Sidecar::read(&text));
            Ok((None, Some(before.unwrap_or_default())))
        }
        Err(error) => Err(error).with_context(|| format!("cannot read {}", path.display())),
    }
}

impl Sidecar {
    /// `None` if beaker cannot have written this.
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

    fn text(&self) -> String {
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

/// Text as it stands in XML and HTML.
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

    fn rate(stars: u8) -> impl FnOnce(&mut Sidecar) {
        move |sidecar| sidecar.stars = Some(stars)
    }

    fn decide(stars: u8) -> impl FnOnce(&mut Sidecar) {
        move |sidecar| {
            sidecar.stars = Some(stars);
            sidecar.is_decided = true;
        }
    }

    fn name(names: &[&str]) -> impl FnOnce(&mut Sidecar) {
        let names = names.iter().map(|name| name.to_string()).collect();
        move |sidecar| sidecar.keywords = names
    }

    /// A photo in a folder, and where its sidecar goes.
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

        photo(&folder, "a.tif");
        let outputs = Outputs::new(std::slice::from_ref(&a), None);
        assert!(outputs.sidecar(&a).ends_with("a.jpg.xmp"));
        assert_eq!(decided_stars(&a, &outputs), Some(1));
        update(&a, &outputs, name(&[])).unwrap();
        assert!(outputs.sidecar(&a).exists());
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
            "<x:xmpmeta x:xmptk=\"darktable\"/>".to_string(),
            // By hand, or by a program that leaves beaker's name in the file.
            ours.replace("xmp:Rating", "xmp:Label=\"Red\" xmp:Rating"),
            String::new(),
        ] {
            fs::write(&path, &theirs).unwrap();
            assert!(update(&a, &outputs, rate(1)).is_err());
            assert!(update(&a, &outputs, name(&NAMES)).is_err());
            // Without anything to save, nothing went wrong.
            update(&a, &outputs, name(&[])).unwrap();
            assert_eq!(fs::read_to_string(&path).unwrap(), theirs);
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
        assert!(error.contains("a.jpg is no longer there"), "{error}");
        assert!(!day.exists());
    }

    #[test]
    fn there_is_no_sidecar_without_anything_to_say() {
        let folder = tempfile::tempdir().unwrap();
        let (a, outputs) = photo(&folder, "a.jpg");
        let path = outputs.sidecar(&a);
        update(&a, &outputs, name(&[])).unwrap();
        assert!(!path.exists());
        // But old names go.
        update(&a, &outputs, name(&NAMES)).unwrap();
        update(&a, &outputs, name(&[])).unwrap();
        assert!(!fs::read_to_string(&path).unwrap().contains("Ross"));
    }
}
