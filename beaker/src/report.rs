//! What is written about each photo: a line of text, or a JSON object.

use chrono::NaiveDateTime;
use serde::Serialize;

use crate::photo::Source;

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

/// `1 bird`, `2 birds`.
pub fn count(n: usize, noun: &str) -> String {
    format!("{n} {noun}{}", if n == 1 { "" } else { "s" })
}
