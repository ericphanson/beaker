//! What is written about each photo: a line of text, a JSON object, or a section of a TOML file.

use std::ffi::OsString;
use std::path::Path;

use anyhow::{Context, Result};
use chrono::{DateTime, NaiveDateTime, SecondsFormat, Utc};
use serde::Serialize;

use crate::mark::Origin;
use crate::outputs::save_bytes;
use crate::photo::Source;
use crate::session::ModelRun;

/// What a command found out about one photo.
pub trait Findings: Serialize + Send {
    /// One line for a person, without the photo's name.
    fn line(&self) -> String;
}

/// One photo's results.
#[derive(Debug, Clone, Serialize)]
pub struct Report<F> {
    pub photo: String,
    pub width: u32,
    pub height: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub taken: Option<NaiveDateTime>,
    /// Folder that holds the files named below.
    pub folder: String,
    #[serde(flatten)]
    pub findings: F,
}

impl<F> Report<F> {
    pub fn map<G>(self, f: impl FnOnce(F) -> G) -> Report<G> {
        Report {
            photo: self.photo,
            width: self.width,
            height: self.height,
            taken: self.taken,
            folder: self.folder,
            findings: f(self.findings),
        }
    }
}

/// A photo that failed.
#[derive(Debug, Clone, Serialize)]
pub struct Failure {
    pub photo: String,
    pub error: String,
}

impl Failure {
    pub fn new(source: &Source, error: &anyhow::Error) -> Self {
        Self {
            photo: source.path.display().to_string(),
            error: format!("{error:#}"),
        }
    }
}

/// How the results came about.
#[derive(Debug, Clone, Serialize)]
pub struct Run {
    pub beaker: &'static str,
    pub time: String,
    pub command: Vec<String>,
    pub models: Vec<ModelRun>,
}

impl Run {
    pub fn new(models: Vec<ModelRun>) -> Self {
        let now: DateTime<Utc> = Utc::now();
        Self {
            beaker: env!("CARGO_PKG_VERSION"),
            time: now.to_rfc3339_opts(SecondsFormat::Secs, true),
            command: without_place(std::env::args_os()),
            models,
        }
    }
}

/// The command line without the place that follows `--near`, which could be the user's home.
fn without_place(arguments: impl Iterator<Item = OsString>) -> Vec<String> {
    let mut is_place = false;
    let hide = |argument: OsString| {
        let text = argument.to_string_lossy().into_owned();
        if std::mem::replace(&mut is_place, text == "--near") {
            "...".to_string()
        } else if text.starts_with("--near=") {
            "--near=...".to_string()
        } else {
            text
        }
    };
    arguments.map(hide).collect()
}

/// Replaces one command's section in a photo's TOML file and keeps the other commands' sections.
pub fn save_section<F: Serialize>(
    path: &Path,
    photo: &Path,
    command: &str,
    report: &Report<F>,
    run: &Run,
) -> Result<()> {
    let old = match std::fs::read_to_string(path) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        text => Some(text.with_context(|| format!("cannot read {}", path.display()))?),
    };
    let mut file: toml::Table = (old.as_deref().unwrap_or_default().parse())
        .with_context(|| format!("{} is not valid TOML; delete it to go on", path.display()))?;
    let mut section = toml::Table::try_from(report).context("cannot write the results as TOML")?;
    section.insert("run".to_string(), toml::Value::try_from(run)?);
    file.insert(command.to_string(), section.into());
    let text = toml::to_string_pretty(&file)?;
    let mark = Origin::new(path, photo, report.taken).mark(format!("# {text}").as_bytes());
    // Another command may have added its section meanwhile.
    let is_as_read = |path: &Path| std::fs::read_to_string(path).ok() == old;
    save_bytes(path, format!("# {mark}{text}").as_bytes(), is_as_read)
}

/// `1 bird`, `2 birds`.
pub fn count(n: usize, noun: &str) -> String {
    format!("{n} {noun}{}", if n == 1 { "" } else { "s" })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mark::made_from;

    #[derive(Serialize)]
    struct Birds {
        birds: Vec<u32>,
    }

    #[test]
    fn a_section_replaces_its_own_and_keeps_the_others() {
        let folder = tempfile::tempdir().unwrap();
        let photo = folder.path().join("a.jpg");
        let path = folder.path().join("a.beaker.toml");
        std::fs::write(
            &path,
            "[cutout]\nmask = \"a_mask.png\"\n[detect]\nold = 1\n",
        )
        .unwrap();
        let report = Report {
            photo: "a.jpg".into(),
            width: 4,
            height: 3,
            taken: None,
            folder: String::new(),
            findings: Birds { birds: vec![7] },
        };
        save_section(&path, &photo, "detect", &report, &Run::new(vec![])).unwrap();
        assert!(made_from(&path).unwrap().ends_with("/a.jpg"));
        assert!(Origin::new(&path, &photo, None).may_write(&path));
        let file: toml::Table = std::fs::read_to_string(&path).unwrap().parse().unwrap();
        assert_eq!(file["cutout"]["mask"].as_str(), Some("a_mask.png"));
        assert_eq!(file["detect"]["birds"][0].as_integer(), Some(7));
        assert!(file["detect"].get("old").is_none());
        assert_eq!(
            file["detect"]["run"]["beaker"].as_str(),
            Some(env!("CARGO_PKG_VERSION"))
        );
    }

    #[test]
    fn the_recorded_command_does_not_tell_the_place() {
        let told = |line: &str| without_place(line.split(' ').map(OsString::from)).join(" ");
        assert_eq!(
            told("identify --near 52.1,4.3 a.jpg"),
            "identify --near ... a.jpg"
        );
        assert_eq!(
            told("identify --near=52.1,4.3 -r a"),
            "identify --near=... -r a"
        );
    }

    #[test]
    fn a_broken_file_is_left_alone() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("a.beaker.toml");
        std::fs::write(&path, "[[[").unwrap();
        let report = Report {
            photo: "a.jpg".into(),
            width: 4,
            height: 3,
            taken: None,
            folder: String::new(),
            findings: Birds { birds: vec![] },
        };
        let photo = folder.path().join("a.jpg");
        let error = save_section(&path, &photo, "detect", &report, &Run::new(vec![])).unwrap_err();
        assert!(error.to_string().contains("not valid TOML"));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "[[[");
    }
}
