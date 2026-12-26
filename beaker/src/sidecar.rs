//! XMP files beside photos, where photo programs look for stars and keywords.

use std::fmt::Write as _;
use std::path::Path;
use std::{fs, io};

use anyhow::{bail, Context, Result};

use crate::outputs::save_bytes;

/// What beaker says about a photo.
#[derive(Debug, Default, PartialEq)]
pub struct Sidecar {
    pub stars: Option<u8>,
    pub keywords: Vec<String>,
}

/// The stars in a sidecar, if beaker can have written it.
pub fn stars(path: &Path) -> Option<u8> {
    let text = fs::read_to_string(path).ok()?;
    let sidecar = Sidecar::read(&text);
    sidecar.stars.filter(|_| sidecar.text() == text)
}

/// Changes what a sidecar says. One that beaker cannot have written like this is left alone, and is an
/// error.
pub fn update(path: &Path, change: impl FnOnce(&mut Sidecar)) -> Result<()> {
    let old = match fs::read_to_string(path) {
        Ok(text) => Some(text),
        Err(error) if error.kind() == io::ErrorKind::NotFound => None,
        Err(error) => return Err(error).with_context(|| format!("cannot read {}", path.display())),
    };
    let mut sidecar = old.as_deref().map(Sidecar::read).unwrap_or_default();
    if old.as_ref().is_some_and(|old| *old != sidecar.text()) {
        bail!(
            "{} has edits by another program, so nothing was saved in it",
            path.display()
        );
    }
    change(&mut sidecar);
    if old.is_none() && sidecar == Sidecar::default() {
        return Ok(());
    }
    let is_as_read = |path: &Path| fs::read_to_string(path).ok() == old;
    save_bytes(path, sidecar.text().as_bytes(), is_as_read)
}

impl Sidecar {
    /// Understands only what `text` writes.
    fn read(text: &str) -> Self {
        let after = |start| text.split(start).skip(1);
        let until = |rest: &str, end| rest.split(end).next().unwrap_or_default().to_string();
        Self {
            stars: after("xmp:Rating=\"").find_map(|rest| until(rest, "\"").parse().ok()),
            keywords: after("<rdf:li>")
                .map(|rest| unescape(&until(rest, "</rdf:li>")))
                .collect(),
        }
    }

    fn text(&self) -> String {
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
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="beaker">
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

    const NAMES: [&str; 2] = ["Ross's Goose", "<Anser> & \"rossii\" &lt;"];

    fn rate(stars: u8) -> impl FnOnce(&mut Sidecar) {
        move |sidecar| sidecar.stars = Some(stars)
    }

    fn name(names: &[&str]) -> impl FnOnce(&mut Sidecar) {
        let names = names.iter().map(|name| name.to_string()).collect();
        move |sidecar| sidecar.keywords = names
    }

    #[test]
    fn stars_and_keywords_survive_each_other_in_either_order() {
        let folder = tempfile::tempdir().unwrap();
        let [a, b] = ["a.xmp", "b.xmp"].map(|name| folder.path().join(name));
        update(&a, rate(1)).unwrap();
        update(&a, name(&NAMES)).unwrap();
        update(&a, rate(5)).unwrap();
        update(&b, name(&["Magpie"])).unwrap();
        update(&b, rate(5)).unwrap();
        update(&b, name(&NAMES)).unwrap();
        let text = fs::read_to_string(&a).unwrap();
        assert_eq!(text, fs::read_to_string(&b).unwrap());
        assert!(text.contains("xmp:Rating=\"5\""), "{text}");
        assert!(text.contains("<rdf:li>Ross's Goose</rdf:li>"), "{text}");
        assert_eq!(Sidecar::read(&text).keywords, NAMES);
    }

    #[test]
    fn another_programs_edits_are_never_replaced() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("a.xmp");
        assert_eq!(stars(&path), None);
        update(&path, rate(5)).unwrap();
        assert_eq!(stars(&path), Some(5));
        let ours = fs::read_to_string(&path).unwrap();
        for theirs in [
            "<x:xmpmeta x:xmptk=\"darktable\"/>".to_string(),
            // By hand, or by a program that leaves beaker's name in the file.
            ours.replace("xmp:Rating", "xmp:Label=\"Red\" xmp:Rating"),
            String::new(),
        ] {
            fs::write(&path, &theirs).unwrap();
            assert!(update(&path, rate(1)).is_err());
            assert!(update(&path, name(&NAMES)).is_err());
            assert_eq!(fs::read_to_string(&path).unwrap(), theirs);
            assert_eq!(stars(&path), None);
        }
    }

    #[test]
    fn there_is_no_sidecar_without_anything_to_say() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("a.xmp");
        update(&path, name(&[])).unwrap();
        assert!(!path.exists());
        // But old names go.
        update(&path, name(&NAMES)).unwrap();
        update(&path, name(&[])).unwrap();
        assert!(!fs::read_to_string(&path).unwrap().contains("Ross"));
    }
}
