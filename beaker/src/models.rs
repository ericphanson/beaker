//! Selecting, downloading and verifying the model files.

use std::fs::{self, File, OpenOptions, TryLockError};
use std::io;
#[cfg(not(target_arch = "wasm32"))]
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, UNIX_EPOCH};

use anyhow::{anyhow, bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};

use crate::watch::{Event, Watch, WAKE};

/// The models that beaker can download. The first one of each role is the default. They are the same everywhere.
const KNOWN: &[Known] = &[
    Known {
        role: Role::Detect,
        name: "bird-orientation-detector-v3.1.0",
        url: "https://github.com/ericphanson/beaker/releases/download/bird-orientation-detector-v3.1.0/bird-orientation-detector-v3.1.0.onnx",
        md5: "d1cc7b1bdc85e076bbac56bada442759",
        sha256: "e0f4f34a09e5bb49550cd69fc65de35a1fd0901ace54a311c9030130c8eaaf60",
        bytes: 13_040_110,
    },
    Known {
        role: Role::Cutout,
        name: "bird-cutout-768",
        url: "https://github.com/ericphanson/beaker/releases/download/beaker-cutout-model-v4.1/bird-cutout-768.onnx",
        md5: "c74b8d111ff21e5fd80c66b67936755f",
        sha256: "4945aa8227361896f5946c9d07ad3726546fb64e32a0fbd3e69a301ea610c7ed",
        bytes: 2_763_094,
    },
    #[cfg(not(target_arch = "wasm32"))]
    ANY_SUBJECT,
    Known {
        role: Role::Quality,
        name: "quality-model-v2.1",
        url: "https://github.com/ericphanson/beaker/releases/download/quality-model-v2.1/quality-model-v2.1.onnx",
        md5: "c2f516ccc48d99a57268e27171f98bbc",
        sha256: "3ac099d9ee4f5e78b0cdb6060eefe187f525294eaae4ea7fdb5c30b6af5569bc",
        bytes: 2_084_630,
    },
    Known {
        role: Role::Identify,
        name: "bird-species-model-v2.1.0",
        url: "https://github.com/ericphanson/beaker/releases/download/bird-species-model-v2.1.0/bird-species-model-v2.1.0.onnx",
        md5: "ff3d7dc1103528082126334e176916fe",
        sha256: "e6dc4d5394db4a8c0ecd1b89752a287ebb6c77c408edf9c3119b73d0c2000671",
        bytes: 21_104_861,
    },
    // The add-ons for the detector, see `Role::base`
    Known {
        role: Role::Joints,
        name: "bird-joints-v1.0.0",
        url: "https://github.com/ericphanson/beaker/releases/download/bird-joints-v1.0.0/bird-joints-v1.0.0.onnx",
        md5: "40895d18a479f0c3c54ad0e719a55d47",
        sha256: "cd3d4f63f81922426fe2c44444dd464fced891e5836aa1256be1ec93f1c46450",
        bytes: 785_399,
    },
    Known {
        role: Role::Surfaces,
        name: "stage-surfaces-v1.0.0",
        url: "https://github.com/ericphanson/beaker/releases/download/stage-surfaces-v1.0.0/stage-surfaces-v1.0.0.onnx",
        md5: "ac9149157988536a699a72161e10aaf1",
        sha256: "689851377d4ade7996e8866d67fc8340bafc2957f14575b8c7e00289b52225c2",
        bytes: 344_338,
    },
];

/// The cutout model for subjects that are not birds. The default one was trained on birds alone.
#[cfg(not(target_arch = "wasm32"))]
pub const ANY_SUBJECT: Known = Known {
    role: Role::Cutout,
    name: "birefnet-lite-768-8-bit",
    url: "https://github.com/ericphanson/beaker/releases/download/beaker-cutout-model-v3/birefnet-lite-768-8-bit.onnx",
    md5: "466128ea8a8ad1c282b6338b65ef0d05",
    sha256: "ef6e3428b0bfba40b3b1fa02ba041df02a6934669c951cd086d02042e7226a36",
    bytes: 46_401_051,
};

#[cfg(all(test, target_os = "macos"))]
pub(crate) fn is_known(md5: &str) -> bool {
    KNOWN.iter().any(|known| known.md5 == md5)
}

/// What a model is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Role {
    Detect,
    Cutout,
    Quality,
    Identify,
    Joints,
    Surfaces,
}

impl Role {
    /// The model that an add-on extends. An add-on is a small file with a head that reads the inner maps of this model, and only works
    /// with exactly this one. `tools/add_on.py` makes it.
    pub fn base(self) -> Option<Role> {
        matches!(self, Role::Joints | Role::Surfaces).then_some(Role::Detect)
    }

    pub fn name(self) -> &'static str {
        match self {
            Role::Detect => "detect",
            Role::Cutout => "cutout",
            Role::Quality => "quality",
            Role::Identify => "identify",
            Role::Joints => "joints",
            Role::Surfaces => "surfaces",
        }
    }

    /// The name of the model in messages.
    pub fn title(self) -> &'static str {
        match self {
            Role::Detect => "the bird detector",
            Role::Cutout => "the cutout model",
            Role::Quality => "the quality model",
            Role::Identify => "the species model",
            Role::Joints => "the model for joints",
            Role::Surfaces => "the model for water and ground",
        }
    }
}

/// A model that beaker can download.
#[derive(Debug, Clone, Copy)]
pub struct Known {
    pub role: Role,
    pub name: &'static str,
    pub url: &'static str,
    pub md5: &'static str,
    /// For browsers, which can compute this checksum but not MD5.
    pub sha256: &'static str,
    pub bytes: u64,
}

/// Which model to use, and where to store downloads. The default is beaker's own model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Choice {
    /// Path of a local model file. If it is `None`, the model is downloaded.
    pub path: Option<PathBuf>,
    pub url: Option<String>,
    pub md5: Option<String>,
    /// Directory for downloaded models. The default is `onnx-models` in the user's cache directory.
    pub cache: Option<PathBuf>,
    /// Directory with models that came with this program. Beaker's own models are only downloaded if they aren't there.
    pub bundled: Option<PathBuf>,
    /// The names of `path`, `url`, `md5` and `cache` in error messages, such as the names of the command-line options.
    pub names: [String; 4],
}

impl Default for Choice {
    fn default() -> Self {
        Self {
            path: None,
            url: None,
            md5: None,
            cache: None,
            bundled: None,
            names: ["path", "url", "md5", "cache"].map(|field| format!("Choice::{field}")),
        }
    }
}

impl Choice {
    /// Reads the environment variables `BEAKER_<ROLE>_MODEL_PATH`, `_URL` and `_CHECKSUM`, and
    /// `ONNX_MODEL_CACHE_DIR`. This is the only place in the library that reads them. It also finds the models that came
    /// with this program, in a directory `models` beside it.
    pub fn from_env(role: Role) -> Self {
        let variable = |name: &str| std::env::var_os(name).filter(|value| !value.is_empty());
        let role = role.name().to_uppercase();
        let [path, url, md5] =
            ["PATH", "URL", "CHECKSUM"].map(|what| format!("BEAKER_{role}_MODEL_{what}"));
        let names = [path, url, md5, "ONNX_MODEL_CACHE_DIR".into()];
        let text = |name| variable(name).map(|value| value.to_string_lossy().into_owned());
        Self {
            path: variable(&names[0]).map(PathBuf::from),
            url: text(&names[1]),
            md5: text(&names[2]),
            cache: variable(&names[3]).map(|folder| with_home(folder.into())),
            bundled: std::env::current_exe()
                .ok()
                .and_then(|program| models_of(&program)),
            names,
        }
    }

    /// Whether this is beaker's own model.
    pub fn is_default(&self) -> bool {
        self.path.is_none() && self.url.is_none() && self.md5.is_none()
    }

    /// The directory for downloaded models.
    pub fn folder(&self) -> Result<PathBuf> {
        match &self.cache {
            Some(folder) => Ok(folder.clone()),
            None => Ok(dirs::cache_dir()
                .with_context(|| {
                    format!(
                        "cannot determine the cache directory of this user; set it with {}",
                        self.names[3]
                    )
                })?
                .join("onnx-models")),
        }
    }

    fn source(&self, role: Role) -> Result<Source> {
        let [path_name, url_name, md5_name, _] = &self.names;
        match (&self.path, &self.url, &self.md5) {
            (None, None, None) => Ok(Source::Known(default_model(role))),
            (Some(_), Some(_), _) => {
                bail!("{path_name} and {url_name} cannot be used together")
            }
            (_, None, Some(_)) => {
                bail!("{md5_name} is only used to verify a download, so it requires {url_name}")
            }
            (Some(path), None, None) => {
                ensure!(
                    path.is_file(),
                    "{path_name}: no such file: {}",
                    path.display()
                );
                Ok(Source::File(path.clone()))
            }
            (None, Some(url), md5) => {
                ensure!(
                    url.starts_with("https://") || url.starts_with("http://"),
                    "{url_name}: {url} is not an http(s) URL. For a local file, use {path_name}"
                );
                let md5 = md5.as_ref().map(|md5| md5.trim().to_ascii_lowercase());
                if let Some(md5) = &md5 {
                    ensure!(
                        md5.len() == 32 && md5.chars().all(|c| c.is_ascii_hexdigit()),
                        "{md5_name}: {md5:?} is not an MD5 checksum (32 hexadecimal digits)"
                    );
                }
                Ok(Source::Web(Remote::new(role, url, md5, &self.folder()?)))
            }
        }
    }
}

enum Source {
    Known(&'static Known),
    File(PathBuf),
    Web(Remote),
}

/// A local model file that has been verified.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelFile {
    pub role: Role,
    pub path: PathBuf,
    /// The name of a model from [`known`], or the file name without its extension for other models.
    pub name: String,
    pub md5: String,
}

/// All models that beaker can download.
pub fn known() -> &'static [Known] {
    KNOWN
}

/// The default model for `role`.
pub fn default_model(role: Role) -> &'static Known {
    KNOWN
        .iter()
        .find(|known| known.role == role)
        .expect("every role has a model")
}

/// Identifies the model that made a result: the name of a model from [`known`], even if the file has another name, or the
/// file name and the checksum of any other model.
pub fn id(name: &str, md5: &str) -> String {
    match KNOWN.iter().find(|known| known.md5 == md5) {
        Some(known) => known.name.into(),
        None => format!("{name}-{md5}"),
    }
}

/// Returns the model file for `role`, downloading it first if it didn't come with this program and is not in the cache.
///
/// A file that was downloaded without a checksum is reused, even if the file at the URL has changed since.
pub fn locate(role: Role, choice: &Choice, watch: &Watch) -> Result<ModelFile> {
    match choice.source(role)? {
        Source::Known(known) => fetch(known, choice, watch),
        Source::File(path) => Ok(ModelFile {
            role,
            name: path
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .into(),
            md5: md5_of(&path).with_context(|| format!("cannot read {}", path.display()))?,
            path,
        }),
        Source::Web(remote) => remote.get(choice, watch),
    }
}

/// Returns the file of a known model, downloading it first if it is in neither of the directories of `choice`.
pub fn fetch(known: &Known, choice: &Choice, watch: &Watch) -> Result<ModelFile> {
    let bundled = choice.bundled.as_ref();
    if let Some(path) = bundled.and_then(|folder| whole(known, folder)) {
        // Not remembered in a file beside it, because that would break the signature of a Mac app.
        let md5 = md5_of(&path).with_context(|| format!("cannot read {}", path.display()))?;
        if md5 == known.md5 {
            let (role, name) = (known.role, known.name.into());
            return Ok(ModelFile {
                role,
                path,
                name,
                md5,
            });
        }
        log::warn!("{} is corrupt", path.display());
    }
    Remote::known(known, &choice.folder()?).get(choice, watch)
}

/// The directory `models` beside a program, or among the resources of a Mac app.
fn models_of(program: &Path) -> Option<PathBuf> {
    let folder = program.parent()?;
    let models = match folder.ends_with("Contents/MacOS") {
        true => folder.with_file_name("Resources").join("models"),
        false => folder.join("models"),
    };
    models.is_dir().then_some(models)
}

/// The file of a known model in `folder`, if all of it is there. Only the file size is compared.
fn whole(known: &Known, folder: &Path) -> Option<PathBuf> {
    let path = Remote::known(known, folder).path;
    let is_whole = fs::metadata(&path).is_ok_and(|file| file.len() == known.bytes);
    is_whole.then_some(path)
}

/// Model files in `folder` that are not used by default, with their sizes.
pub fn others(folder: &Path) -> Result<Vec<(String, u64)>> {
    let used = KNOWN.iter().map(|known| Remote::known(known, folder).path);
    let used: Vec<PathBuf> = used.collect();
    let mut others = Vec::new();
    for entry in fs::read_dir(folder).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.extension().is_some_and(|e| e == "onnx") && !used.contains(&path) {
            let name = entry.file_name().to_string_lossy().into_owned();
            others.push((name, entry.metadata()?.len()));
        }
    }
    others.sort();
    Ok(others)
}

/// Whether a known model can be used without a download. Only the file size is compared.
pub fn is_here(known: &Known, choice: &Choice) -> bool {
    let folders = [choice.bundled.clone(), choice.folder().ok()];
    let mut folders = folders.into_iter().flatten();
    folders.any(|folder| whole(known, &folder).is_some())
}

/// The size in bytes of the model for `role`, if it still has to be downloaded. `None` if a custom model is
/// configured.
pub fn missing(role: Role, choice: &Choice) -> Option<u64> {
    let known = default_model(role);
    (choice.is_default() && !is_here(known, choice)).then_some(known.bytes)
}

/// Expands a leading `~`, since shells do not do this inside quotes.
fn with_home(path: PathBuf) -> PathBuf {
    match (path.strip_prefix("~"), dirs::home_dir()) {
        (Ok(rest), Some(home)) => home.join(rest),
        _ => path,
    }
}

/// A model to download, and its path in the cache.
struct Remote {
    role: Role,
    name: String,
    url: String,
    md5: Option<String>,
    path: PathBuf,
}

impl Remote {
    fn known(known: &Known, cache: &Path) -> Self {
        Self {
            role: known.role,
            name: known.name.to_string(),
            url: known.url.to_string(),
            md5: Some(known.md5.to_string()),
            path: cache.join(format!("{}-{}.onnx", known.name, known.md5)),
        }
    }

    /// A custom model. The file name includes a hash of the URL and the checksum, because many URLs end in the same
    /// `model.onnx`.
    fn new(role: Role, url: &str, md5: Option<String>, cache: &Path) -> Self {
        let name = url_stem(url);
        let key = md5::compute(format!("{url} {}", md5.as_deref().unwrap_or_default()));
        Self {
            role,
            path: cache.join(format!("{name}-{key:x}.onnx")),
            name,
            url: url.to_string(),
            md5,
        }
    }

    /// Uses the names from `choice` in error messages.
    fn get(&self, choice: &Choice, watch: &Watch) -> Result<ModelFile> {
        if let Some(file) = self.cached()? {
            return Ok(file);
        }
        let file = self.download(watch);
        watch.check()?;
        let [path_name, _, _, cache_name] = &choice.names;
        file.map_err(|error| {
            anyhow!(
                "cannot download {}: {error:#}\n\
                 To continue without the download, save {} as {}, or set {path_name} to a local copy. \
                 Use {cache_name} to change the cache directory.",
                self.role.title(),
                self.url,
                self.path.display(),
            )
        })
    }

    /// The file from the cache, if it exists and has the expected checksum.
    fn cached(&self) -> Result<Option<ModelFile>> {
        if !self.path.is_file() {
            return Ok(None);
        }
        let md5 = remembered_md5(&self.path)
            .with_context(|| format!("cannot read {}", self.path.display()))?;
        let right = self.md5.as_ref().is_none_or(|expected| *expected == md5);
        Ok(right.then(|| ModelFile {
            role: self.role,
            path: self.path.clone(),
            name: self.name.clone(),
            md5,
        }))
    }

    fn download(&self, watch: &Watch) -> Result<ModelFile> {
        let folder = self.path.parent().unwrap_or(Path::new("."));
        fs::create_dir_all(folder)
            .with_context(|| format!("cannot create the directory {}", folder.display()))?;

        // Held until the end of this function, so that two processes do not download the same file.
        let lock_path = beside(&self.path, "lock");
        let lock = OpenOptions::new()
            .create(true)
            .read(true) // Windows cannot lock a file that is only open for appending.
            .append(true)
            .open(&lock_path)
            .with_context(|| format!("cannot write to {}", lock_path.display()))?;
        loop {
            match lock.try_lock() {
                Ok(()) => break,
                Err(TryLockError::WouldBlock) => {
                    watch.tell(Event::Waiting { role: self.role });
                    watch.check()?;
                    thread::sleep(WAKE);
                }
                // Some network drives do not support locks.
                Err(TryLockError::Error(error)) => {
                    log::warn!("Cannot lock the model cache, downloading without a lock: {error}");
                    break;
                }
            }
        }
        if let Some(file) = self.cached()? {
            return Ok(file);
        }
        if self.path.exists() {
            log::warn!(
                "{} is corrupt and will be downloaded again",
                self.path.display()
            );
        }

        let part = beside(&self.path, "part");
        // An earlier download may have been stopped after the last byte.
        let right = |md5: &str| md5_of(&part).is_ok_and(|have| have == md5);
        if !self.md5.as_deref().is_some_and(right) {
            self.transfer(&part, watch)?;
        }
        if let Some(expected) = &self.md5 {
            let md5 = md5_of(&part)?;
            if md5 != *expected {
                fs::remove_file(&part)?;
                bail!(
                    "the downloaded file has the wrong checksum ({md5} instead of {expected}) and was deleted. \
                     If this happens again, the file at this URL has probably changed"
                );
            }
        }
        fs::rename(&part, &self.path)
            .with_context(|| format!("cannot write to {}", self.path.display()))?;
        self.cached()?
            .context("the file was modified after the download")
    }

    /// Downloads to `part`, and resumes the download if the connection breaks.
    fn transfer(&self, part: &Path, watch: &Watch) -> Result<()> {
        log::info!("Downloading {} from {}", self.name, self.url);
        let mut pauses = [1, 3].into_iter();
        loop {
            let error = match self.request(part, watch) {
                Ok(()) => return Ok(()),
                Err(Stop::Final(error)) => return Err(error),
                Err(Stop::Broken(error)) => error,
            };
            let Some(pause) = pauses.next() else {
                return Err(error);
            };
            log::warn!("{error:#}; retrying");
            watch.wait(move || thread::sleep(Duration::from_secs(pause)))?;
        }
    }

    /// Never called: in a browser, the page downloads the models.
    #[cfg(target_arch = "wasm32")]
    fn request(&self, _: &Path, _: &Watch) -> Result<(), Stop> {
        Err(Stop::Final(anyhow!("beaker cannot download in a browser")))
    }

    /// Sends one request for the bytes that are missing from `part`.
    #[cfg(not(target_arch = "wasm32"))]
    fn request(&self, part: &Path, watch: &Watch) -> Result<(), Stop> {
        let writing = || format!("cannot write to {}", part.display());
        // Not opened for appending, because Windows would then refuse to truncate the file.
        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(false)
            .open(part)
            .with_context(writing)?;
        let mut have = file.seek(SeekFrom::End(0)).with_context(writing)?;
        // Without a checksum there is no way to tell whether the two parts come from the same file.
        if have > 0 && self.md5.is_none() {
            empty(&mut file).with_context(writing)?;
            have = 0;
        }
        let tell = |done, total| {
            let role = self.role;
            watch.tell(Event::Downloading { role, done, total });
        };
        // Reported before the request, since the server may take a while to respond.
        tell(have, None);

        let mut request = agent().get(&self.url);
        if have > 0 {
            request = request.header("Range", format!("bytes={have}-"));
        }
        let response = match watch.wait(move || request.call())? {
            Err(ureq::Error::StatusCode(416)) => {
                empty(&mut file).with_context(writing)?;
                let error = anyhow!("the server could not resume the partial download");
                return Err(Stop::Broken(error));
            }
            response => response?,
        };
        if have > 0 && response.status() != 206 {
            empty(&mut file).with_context(writing)?;
            have = 0;
        }
        let body = response.into_body();
        if body.mime_type() == Some("text/html") {
            let error = anyhow!("the URL points to a web page, not to a model file");
            return Err(Stop::Final(error));
        }

        let total = body.content_length().map(|rest| have + rest);
        let mut body = body.into_reader();
        loop {
            tell(have, total);
            let read = move || {
                let mut bytes = vec![0; 1 << 16];
                let count = body.read(&mut bytes)?;
                bytes.truncate(count);
                io::Result::Ok((bytes, body))
            };
            let (bytes, rest) = watch
                .wait(read)?
                .map_err(|error| Stop::Broken(anyhow!("the connection was lost ({error})")))?;
            if bytes.is_empty() {
                break;
            }
            file.write_all(&bytes).with_context(writing)?;
            have += bytes.len() as u64;
            body = rest;
        }
        Ok(file.sync_all().with_context(writing)?)
    }
}

/// Why a request failed.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
enum Stop {
    /// Worth retrying.
    Broken(anyhow::Error),
    Final(anyhow::Error),
}

impl From<anyhow::Error> for Stop {
    fn from(error: anyhow::Error) -> Self {
        Stop::Final(error)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl From<ureq::Error> for Stop {
    fn from(error: ureq::Error) -> Self {
        match error {
            ureq::Error::StatusCode(404) => {
                Stop::Final(anyhow!("there is no file at this URL (HTTP 404)"))
            }
            ureq::Error::StatusCode(code) if code == 429 || code >= 500 => Stop::Broken(anyhow!(
                "the server is overloaded or has a problem (HTTP {code})"
            )),
            ureq::Error::StatusCode(code) => {
                Stop::Final(anyhow!("the server refused the request (HTTP {code})"))
            }
            ureq::Error::Io(error)
                if matches!(
                    error.kind(),
                    ErrorKind::UnexpectedEof | ErrorKind::ConnectionReset
                ) =>
            {
                Stop::Broken(anyhow!("the server closed the connection ({error})"))
            }
            ureq::Error::Io(error) => Stop::Final(anyhow!(
                "cannot reach the server ({error}). Check your internet connection"
            )),
            ureq::Error::Timeout(_) => {
                Stop::Final(anyhow!("the server did not respond in time ({error})"))
            }
            error => Stop::Final(anyhow!(error)),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .user_agent(concat!("beaker/", env!("CARGO_PKG_VERSION")))
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_per_read(Some(Duration::from_secs(60)))
        .build()
        .into()
}

#[cfg(not(target_arch = "wasm32"))]
fn empty(file: &mut File) -> io::Result<()> {
    file.set_len(0)?;
    file.rewind()
}

/// The last part of a URL without `.onnx`, restricted to characters that are valid in file names everywhere.
fn url_stem(url: &str) -> String {
    let path = url.split(['?', '#']).next().unwrap_or(url);
    let last = path.rsplit('/').next().unwrap_or(path);
    let stem = last.strip_suffix(".onnx").unwrap_or(last);
    stem.chars()
        .map(|c| match c {
            'a'..='z' | 'A'..='Z' | '0'..='9' | '.' | '-' => c,
            _ => '_',
        })
        .take(100)
        .collect()
}

/// `model.onnx` → `model.onnx.part`
fn beside(path: &Path, extension: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".");
    name.push(extension);
    name.into()
}

fn md5_of(path: &Path) -> io::Result<String> {
    let mut hash = md5::Context::new();
    io::copy(&mut File::open(path)?, &mut hash)?;
    Ok(format!("{:x}", hash.finalize()))
}

/// The MD5 checksum of a file in the cache. It is stored next to the file, together with the size and modification
/// time, because hashing the largest model on every run would take too long.
fn remembered_md5(path: &Path) -> io::Result<String> {
    let file = fs::metadata(path)?;
    let time = file.modified()?.duration_since(UNIX_EPOCH);
    let stamp = format!("{} {}", file.len(), time.unwrap_or_default().as_nanos());

    let note = beside(path, "md5");
    let noted = fs::read_to_string(&note).unwrap_or_default();
    if let Some((md5, noted_stamp)) = noted.split_once(' ') {
        if noted_stamp == stamp {
            return Ok(md5.to_string());
        }
    }
    let md5 = md5_of(path)?;
    if let Err(error) = fs::write(&note, format!("{md5} {stamp}")) {
        log::debug!("cannot write to {}: {error}", note.display());
    }
    Ok(md5)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;
    use std::thread::JoinHandle;
    use std::time::Instant;

    const MODEL: &[u8] = b"not a real model, but long enough to break in two";

    fn choice(path: Option<&Path>, url: Option<&str>, md5: Option<&str>) -> Choice {
        Choice {
            path: path.map(PathBuf::from),
            url: url.map(String::from),
            md5: md5.map(String::from),
            cache: Some("cache".into()),
            ..Choice::default()
        }
    }

    fn md5_hex(bytes: &[u8]) -> String {
        format!("{:x}", md5::compute(bytes))
    }

    fn answer(status: &str, headers: &str, body: &[u8]) -> Vec<u8> {
        let head = format!("HTTP/1.1 {status}\r\n{headers}Connection: close\r\n\r\n");
        [head.as_bytes(), body].concat()
    }

    fn whole(body: &[u8]) -> Vec<u8> {
        let length = format!("Content-Length: {}\r\n", body.len());
        answer("200 OK", &length, body)
    }

    /// Starts a server that sends one answer per request and then exits. Returns its URL, and the requests it received.
    fn serve(answers: Vec<Vec<u8>>) -> (String, JoinHandle<Vec<String>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/model.onnx", listener.local_addr().unwrap());
        let server = thread::spawn(move || {
            let reply = |answer: Vec<u8>| {
                let (mut client, _) = listener.accept().unwrap();
                let mut request = Vec::new();
                while !request.ends_with(b"\r\n\r\n") {
                    let mut byte = [0];
                    client.read_exact(&mut byte).unwrap();
                    request.push(byte[0]);
                }
                client.write_all(&answer).unwrap();
                String::from_utf8(request).unwrap().to_lowercase()
            };
            answers.into_iter().map(reply).collect()
        });
        (url, server)
    }

    fn download(url: &str, md5: Option<&str>, cache: &Path) -> Choice {
        Choice {
            cache: Some(cache.into()),
            ..choice(None, Some(url), md5)
        }
    }

    fn get(url: &str, md5: Option<&str>, cache: &Path) -> Result<ModelFile> {
        locate(Role::Cutout, &download(url, md5, cache), &Watch::default())
    }

    /// The path of a download in the cache.
    fn place(url: &str, md5: Option<&str>, cache: &Path) -> PathBuf {
        Remote::new(Role::Cutout, url, md5.map(String::from), cache).path
    }

    fn files_ending(extension: &str, cache: &Path) -> usize {
        fs::read_dir(cache)
            .unwrap()
            .filter(|entry| entry.as_ref().unwrap().path().extension() == Some(extension.as_ref()))
            .count()
    }

    #[test]
    fn known_models_are_well_formed() {
        let roles = [Role::Detect, Role::Cutout, Role::Quality, Role::Identify];
        for role in roles.into_iter().chain([Role::Joints, Role::Surfaces]) {
            assert_eq!(default_model(role).role, role);
        }
        for known in known() {
            assert!(known.url.starts_with("https://"), "{}", known.name);
            // Names have to be valid file names, and checksums lowercase so that they compare equal.
            assert_eq!(url_stem(known.name), known.name);
            assert!(known.md5.len() == 32 && known.md5 == known.md5.to_lowercase());
            let twins = KNOWN.iter().filter(|other| other.md5 == known.md5);
            assert_eq!(twins.count(), 1, "{}", known.name);
        }
    }

    /// An add-on reads inner maps by their names, and has learned what is in them.
    #[test]
    fn add_ons_belong_to_this_detector() {
        let made_for = "d1cc7b1bdc85e076bbac56bada442759";
        assert_eq!(
            default_model(Role::Detect).md5,
            made_for,
            "the detector has changed: make the add-ons again with tools/add_on.py"
        );
    }

    #[test]
    fn existing_caches_stay_valid() {
        let file = Remote::known(default_model(Role::Quality), Path::new("cache")).path;
        let name = "quality-model-v2.1-c2f516ccc48d99a57268e27171f98bbc.onnx";
        assert_eq!(file, Path::new("cache").join(name));
    }

    #[test]
    fn models_that_came_with_the_program_are_not_downloaded() {
        let folder = tempfile::tempdir().unwrap();
        let [app, cache] = ["app", "cache"].map(|name| folder.path().join(name));
        let known = Known {
            name: "small",
            url: "http://127.0.0.1:1/no-server.onnx",
            md5: md5_hex(MODEL).leak(),
            bytes: MODEL.len() as u64,
            ..*default_model(Role::Cutout)
        };
        let choice = Choice {
            cache: Some(cache.clone()),
            bundled: Some(app.clone()),
            ..Choice::default()
        };
        let place = |folder: &Path| Remote::known(&known, folder).path;
        fs::create_dir(&app).unwrap();
        assert!(!is_here(&known, &choice));
        fs::write(place(&app), MODEL).unwrap();
        assert!(is_here(&known, &choice));
        let file = fetch(&known, &choice, &Watch::default()).unwrap();
        assert_eq!((file.path, file.md5.as_str()), (place(&app), known.md5));
        assert_eq!(files_ending("md5", &app), 0, "it would break a signature");

        // A corrupt file doesn't stop beaker.
        fs::write(place(&app), MODEL.to_ascii_uppercase()).unwrap();
        fs::create_dir(&cache).unwrap();
        fs::write(place(&cache), MODEL).unwrap();
        let file = fetch(&known, &choice, &Watch::default()).unwrap();
        assert_eq!(file.path, place(&cache));
    }

    #[test]
    fn models_are_beside_the_program_or_in_the_app() {
        let folder = tempfile::tempdir().unwrap();
        let (plain, app) = (folder.path(), folder.path().join("Beaker.app/Contents"));
        assert_eq!(models_of(&plain.join("beaker")), None);
        fs::create_dir(plain.join("models")).unwrap();
        fs::create_dir_all(app.join("Resources/models")).unwrap();
        let found = [plain.join("beaker"), app.join("MacOS/beaker-gui")].map(|p| models_of(&p));
        let expected = [plain.join("models"), app.join("Resources/models")].map(Some);
        assert_eq!(found, expected);
    }

    #[test]
    fn contradictions_are_explained_in_the_words_of_the_choice() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let url = Some("https://a/b.onnx");
        let explain = |choice: Choice| {
            let names = ["--file", "--url", "--checksum", ""].map(String::from);
            let choice = Choice { names, ..choice };
            choice.source(Role::Detect).err().unwrap().to_string()
        };
        let both = explain(choice(Some(file.path()), url, None));
        assert!(both.contains("--file and --url cannot"), "{both}");
        let lone_checksum = explain(choice(None, None, Some("00")));
        assert!(lone_checksum.contains("requires --url"), "{lone_checksum}");
        let bad_checksum = explain(choice(None, url, Some("sha256:00")));
        assert!(bad_checksum.contains("32 hexadecimal digits"));
        let not_a_url = explain(choice(None, Some("./b.onnx"), None));
        assert!(not_a_url.contains("use --file"), "{not_a_url}");
        let missing = explain(choice(Some(Path::new("/no/such.onnx")), None, None));
        assert!(missing.contains("--file") && missing.contains("/no/such.onnx"));
    }

    #[test]
    fn a_checksum_may_be_uppercase() {
        let md5 = Some(" F1E20FE90DA342A7529C89F4D39B7FF9\n");
        let asked = choice(None, Some("https://a/b"), md5);
        let Source::Web(remote) = asked.source(Role::Detect).unwrap() else {
            panic!("expected a download");
        };
        let md5 = "f1e20fe90da342a7529c89f4d39b7ff9";
        assert_eq!(remote.md5.as_deref(), Some(md5));
    }

    #[test]
    fn the_users_own_file_is_identified_by_its_content() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("my model.v2.onnx");
        fs::write(&path, MODEL).unwrap();
        let own = choice(Some(&path), None, None);
        let file = locate(Role::Detect, &own, &Watch::default()).unwrap();
        assert_eq!((file.name.as_str(), file.path), ("my model.v2", path));
        assert_eq!(file.md5, md5_hex(MODEL));
        assert_eq!(fs::read_dir(folder.path()).unwrap().count(), 1);
    }

    #[test]
    fn a_tilde_is_the_home_folder() {
        let home = dirs::home_dir().unwrap();
        assert_eq!(with_home("~/models".into()), home.join("models"));
        assert_eq!(with_home("/a/~/b".into()), Path::new("/a/~/b"));
    }

    #[test]
    fn a_download_happens_once() {
        let folder = tempfile::tempdir().unwrap();
        let cache = folder.path().join("made/on/demand");
        let (url, server) = serve(vec![whole(MODEL)]);
        let md5 = md5_hex(MODEL);
        let file = get(&url, Some(&md5), &cache).unwrap();
        assert_eq!((file.name.as_str(), &file.md5), ("model", &md5));
        assert_eq!(fs::read(&file.path).unwrap(), MODEL);
        assert_eq!(files_ending("part", &cache), 0);

        let request = server.join().unwrap().remove(0);
        let agent = concat!("user-agent: beaker/", env!("CARGO_PKG_VERSION"), "\r\n");
        assert!(request.contains(agent), "{request}");
        // The server has exited, so this can only come from the cache.
        assert_eq!(get(&url, Some(&md5), &cache).unwrap(), file);
    }

    #[test]
    fn two_beakers_share_one_download() {
        let cache = tempfile::tempdir().unwrap();
        let (url, server) = serve(vec![whole(MODEL)]);
        thread::scope(|scope| {
            let both = [(); 2].map(|_| scope.spawn(|| get(&url, None, cache.path()).unwrap()));
            for beaker in both {
                assert_eq!(beaker.join().unwrap().md5, md5_hex(MODEL));
            }
        });
        assert_eq!(server.join().unwrap().len(), 1);
    }

    #[test]
    fn a_download_tells_how_far_it_is() {
        let cache = tempfile::tempdir().unwrap();
        let (url, _) = serve(vec![whole(MODEL)]);
        let choice = download(&url, None, cache.path());
        fs::write(beside(&place(&url, None, cache.path()), "part"), "old").unwrap();
        let told = Mutex::new(Vec::new());
        let watch = Watch {
            tell: &|event| told.lock().unwrap().push(event),
            ..Watch::default()
        };
        locate(Role::Cutout, &choice, &watch).unwrap();
        let event = |done| Event::Downloading {
            role: Role::Cutout,
            done,
            total: Some(MODEL.len() as u64),
        };
        let told = told.into_inner().unwrap();
        assert_eq!(told[1], event(0));
        assert_eq!(told.last(), Some(&event(MODEL.len() as u64)));
    }

    /// Tests a server that accepts a request but never responds, and another process that holds the lock.
    #[test]
    fn a_download_and_the_wait_for_another_can_be_stopped() {
        let cache = tempfile::tempdir().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/model.onnx", listener.local_addr().unwrap());
        let choice = download(&url, None, cache.path());
        let stopped = || {
            let (stop, is_waiting) = (AtomicBool::new(false), AtomicBool::new(false));
            let tell = |event| {
                let role = Role::Cutout;
                is_waiting.fetch_or(event == Event::Waiting { role }, Ordering::Relaxed);
            };
            let watch = Watch {
                tell: &tell,
                stop: &stop,
            };
            let start = Instant::now();
            let error = thread::scope(|scope| {
                scope.spawn(|| {
                    thread::sleep(Duration::from_millis(400));
                    stop.store(true, Ordering::Relaxed);
                });
                locate(Role::Cutout, &choice, &watch).unwrap_err()
            });
            assert_eq!(error.to_string(), "stopped");
            assert!(start.elapsed() < Duration::from_secs(10));
            is_waiting.into_inner()
        };
        for _ in 0..2 {
            assert!(!stopped(), "nobody else is downloading");
        }
        let lock = beside(&place(&url, None, cache.path()), "lock");
        let lock = File::open(lock).unwrap();
        lock.try_lock().unwrap();
        assert!(stopped());
    }

    #[test]
    fn addresses_with_the_same_file_name_do_not_collide() {
        let cache = tempfile::tempdir().unwrap();
        let (first, _) = serve(vec![whole(b"one")]);
        let (second, _) = serve(vec![whole(b"two")]);
        let first = get(&first, None, cache.path()).unwrap();
        let second = get(&second, None, cache.path()).unwrap();
        assert_eq!(fs::read(first.path).unwrap(), b"one");
        assert_eq!(fs::read(second.path).unwrap(), b"two");
    }

    #[test]
    fn a_broken_download_goes_on_where_it_stopped() {
        let cache = tempfile::tempdir().unwrap();
        let (start, rest) = MODEL.split_at(20);
        let length = format!("Content-Length: {}\r\n", MODEL.len());
        let rest_length = format!("Content-Length: {}\r\n", rest.len());
        let (url, server) = serve(vec![
            answer("200 OK", &length, start),
            answer("206 Partial Content", &rest_length, rest),
        ]);
        let file = get(&url, Some(&md5_hex(MODEL)), cache.path()).unwrap();
        assert_eq!(fs::read(file.path).unwrap(), MODEL);
        assert!(server.join().unwrap()[1].contains("range: bytes=20-\r\n"));
    }

    #[test]
    fn a_download_stopped_at_its_very_end_is_not_repeated() {
        let cache = tempfile::tempdir().unwrap();
        // Nothing listens on this port.
        let url = "http://127.0.0.1:1/model.onnx";
        let md5 = md5_hex(MODEL);
        let path = place(url, Some(&md5), cache.path());
        fs::write(beside(&path, "part"), MODEL).unwrap();
        assert_eq!(get(url, Some(&md5), cache.path()).unwrap().path, path);
    }

    #[test]
    fn a_moment_of_trouble_at_the_server_is_survived() {
        let hangs_up = vec![];
        let busy = answer("503 Service Unavailable", "Content-Length: 0\r\n", b"");
        for trouble in [hangs_up, busy] {
            let cache = tempfile::tempdir().unwrap();
            let (url, _) = serve(vec![trouble, whole(MODEL)]);
            let file = get(&url, None, cache.path()).unwrap();
            assert_eq!(fs::read(file.path).unwrap(), MODEL);
        }
    }

    #[test]
    fn a_server_may_ignore_that_we_have_a_part() {
        let cache = tempfile::tempdir().unwrap();
        let (url, _) = serve(vec![whole(MODEL)]);
        let md5 = md5_hex(MODEL);
        let path = place(&url, Some(&md5), cache.path());
        fs::write(beside(&path, "part"), &MODEL[..20]).unwrap();
        let file = get(&url, Some(&md5), cache.path()).unwrap();
        assert_eq!(fs::read(file.path).unwrap(), MODEL);
    }

    #[test]
    fn a_damaged_file_is_replaced() {
        let cache = tempfile::tempdir().unwrap();
        let (url, _) = serve(vec![whole(MODEL), whole(MODEL)]);
        let md5 = md5_hex(MODEL);
        let file = get(&url, Some(&md5), cache.path()).unwrap();
        // The size stays the same, so only the modification time shows that the file was changed.
        fs::write(&file.path, MODEL.to_ascii_uppercase()).unwrap();
        let later = std::time::SystemTime::now() + Duration::from_secs(1);
        let damaged = File::options().append(true).open(&file.path).unwrap();
        damaged.set_modified(later).unwrap();
        assert_eq!(get(&url, Some(&md5), cache.path()).unwrap(), file);
        assert_eq!(fs::read(&file.path).unwrap(), MODEL);
    }

    #[test]
    fn a_wrong_file_is_refused() {
        let cache = tempfile::tempdir().unwrap();
        let (url, _) = serve(vec![whole(b"something else")]);
        let error = get(&url, Some(&md5_hex(MODEL)), cache.path()).unwrap_err();
        assert!(error.to_string().contains("wrong checksum"), "{error}");
        assert_eq!(files_ending("onnx", cache.path()), 0);
        assert_eq!(files_ending("part", cache.path()), 0);
    }

    #[test]
    fn failures_state_their_cause_and_a_way_out() {
        let cache = tempfile::tempdir().unwrap();
        let fail = |url: &str| get(url, None, cache.path()).unwrap_err().to_string();

        let (url, _) = serve(vec![answer("404 Not Found", "Content-Length: 0\r\n", b"")]);
        let missing = fail(&url);
        assert!(missing.contains("HTTP 404"), "{missing}");
        let place = place(&url, None, cache.path());
        assert!(missing.contains(place.to_str().unwrap()), "{missing}");
        let ways_out =
            "or set Choice::path to a local copy. Use Choice::cache to change the cache directory.";
        assert!(missing.ends_with(ways_out), "{missing}");

        let (url, _) = serve(vec![answer(
            "200 OK",
            "Content-Type: text/html\r\n",
            b"<p>",
        )]);
        assert!(fail(&url).contains("web page"));

        // The server has exited by now.
        let refused = fail(&url);
        assert!(refused.contains("cannot reach the server"), "{refused}");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_full_disk_is_not_blamed_on_the_network() {
        let cache = tempfile::tempdir().unwrap();
        let (url, _) = serve(vec![whole(MODEL)]);
        let part = beside(&place(&url, None, cache.path()), "part");
        std::os::unix::fs::symlink("/dev/full", part).unwrap();
        let error = get(&url, None, cache.path()).unwrap_err().to_string();
        assert!(error.contains("No space left on device"), "{error}");
        assert!(!error.contains("connection"), "{error}");
    }

    #[test]
    fn names_from_addresses_suit_any_file_system() {
        assert_eq!(url_stem("https://host/a/best.onnx?token=a/b"), "best");
        assert_eq!(url_stem("https://host/a%20b:c.onnx"), "a_20b_c");
        assert_eq!(url_stem("https://host/"), "");
    }
}
