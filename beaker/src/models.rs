//! Which model file to use, and how it gets onto this machine.

use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{self, ErrorKind, Read, Seek, SeekFrom, Write};
use std::panic::resume_unwind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::thread;
use std::time::{Duration, UNIX_EPOCH};

use anyhow::{anyhow, bail, ensure, Context, Result};

use crate::watch::{Event, Watch, WAKE};

/// Beaker's own models. The first one of a role is the one it uses by default.
const KNOWN: &[Known] = &[
    Known {
        role: Role::Detect,
        name: "bird-orientation-detector-v2.0.0",
        url: "https://github.com/ericphanson/beaker/releases/download/bird-orientation-detector-v2.0.0/bird-orientation-detector-v2.0.0.onnx",
        md5: "2584a6a18bbea49020e3568943784044",
        bytes: 31_360_052,
    },
    Known {
        role: Role::Cutout,
        name: "birefnet-lite-768-8-bit",
        url: "https://github.com/ericphanson/beaker/releases/download/beaker-cutout-model-v3/birefnet-lite-768-8-bit.onnx",
        md5: "466128ea8a8ad1c282b6338b65ef0d05",
        bytes: 46_401_051,
    },
    Known {
        role: Role::Quality,
        name: "quality-model-v1",
        url: "https://github.com/ericphanson/beaker/releases/download/quality-model-v1/quality-dynamic-int8.onnx",
        md5: "8691fda05ee55c8552c412e5e62551cb",
        bytes: 11_801_186,
    },
    Known {
        role: Role::Identify,
        name: "bird-species-model-v1.0.0",
        url: "https://github.com/ericphanson/beaker/releases/download/bird-species-model-v1.0.0/bird-species-model-v1.0.0.onnx",
        md5: "d21f1df4a77821702f722920355fee03",
        bytes: 29_795_770,
    },
];

#[cfg(all(test, target_os = "macos"))]
pub(crate) fn is_known(md5: &str) -> bool {
    KNOWN.iter().any(|known| known.md5 == md5)
}

/// What a model is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Role {
    Detect,
    Cutout,
    Quality,
    Identify,
}

impl Role {
    pub fn name(self) -> &'static str {
        match self {
            Role::Detect => "detect",
            Role::Cutout => "cutout",
            Role::Quality => "quality",
            Role::Identify => "identify",
        }
    }

    /// What to call its model.
    pub fn title(self) -> &'static str {
        match self {
            Role::Detect => "the bird detector",
            Role::Cutout => "the cutout model",
            Role::Quality => "the quality model",
            Role::Identify => "the species model",
        }
    }
}

/// A model beaker knows and can download.
#[derive(Debug, Clone, Copy)]
pub struct Known {
    pub role: Role,
    pub name: &'static str,
    pub url: &'static str,
    pub md5: &'static str,
    pub bytes: u64,
}

/// Which model to use, and where downloads are kept. By default it is beaker's own model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Choice {
    /// A file. Without one, the model is downloaded.
    pub path: Option<PathBuf>,
    pub url: Option<String>,
    pub md5: Option<String>,
    /// The folder for downloads; `None` is `onnx-models` in the user's cache folder.
    pub cache: Option<PathBuf>,
    /// What errors call `path`, `url` and `md5`.
    pub names: [String; 3],
}

impl Default for Choice {
    fn default() -> Self {
        Self {
            path: None,
            url: None,
            md5: None,
            cache: None,
            names: ["path", "url", "md5"].map(String::from),
        }
    }
}

impl Choice {
    /// What the environment says: `BEAKER_<ROLE>_MODEL_PATH`, `_URL` and `_CHECKSUM`, and
    /// `ONNX_MODEL_CACHE_DIR`. Nothing else in the library reads it.
    pub fn from_env(role: Role) -> Self {
        let variable = |name: &str| std::env::var_os(name).filter(|value| !value.is_empty());
        let names = ["PATH", "URL", "CHECKSUM"].map(|what| variable_name(role, what));
        let text = |name| variable(name).map(|value| value.to_string_lossy().into_owned());
        Self {
            path: variable(&names[0]).map(PathBuf::from),
            url: text(&names[1]),
            md5: text(&names[2]),
            cache: variable("ONNX_MODEL_CACHE_DIR").map(|folder| with_home(folder.into())),
            names,
        }
    }

    /// Where downloads are kept.
    pub fn folder(&self) -> Result<PathBuf> {
        match &self.cache {
            Some(folder) => Ok(folder.clone()),
            None => Ok(dirs::cache_dir()
                .context("this user has no cache folder; name one with ONNX_MODEL_CACHE_DIR")?
                .join("onnx-models")),
        }
    }

    fn source(&self, role: Role) -> Result<Source> {
        let [path_name, url_name, md5_name] = &self.names;
        match (&self.path, &self.url, &self.md5) {
            (None, None, None) => Ok(Source::Web(Remote::known(
                default_model(role),
                &self.folder()?,
            ))),
            (Some(_), Some(_), _) => {
                bail!("{path_name} and {url_name} both name a model: use one of them")
            }
            (_, None, Some(_)) => {
                bail!("{md5_name} is for checking a download: add {url_name}, or leave it out")
            }
            (Some(path), None, None) => {
                ensure!(
                    path.is_file(),
                    "{path_name}: there is no file at {}",
                    path.display()
                );
                Ok(Source::File(path.clone()))
            }
            (None, Some(url), md5) => {
                ensure!(
                    url.starts_with("https://") || url.starts_with("http://"),
                    "{url_name}: {url} is not a web address. For a file, use {path_name}"
                );
                let md5 = md5.as_ref().map(|md5| md5.trim().to_ascii_lowercase());
                if let Some(md5) = &md5 {
                    ensure!(
                        md5.len() == 32 && md5.chars().all(|c| c.is_ascii_hexdigit()),
                        "{md5_name}: {md5:?} is not an MD5 checksum, which has 32 hexadecimal digits"
                    );
                }
                Ok(Source::Web(Remote::new(role, url, md5, &self.folder()?)))
            }
        }
    }
}

enum Source {
    File(PathBuf),
    Web(Remote),
}

/// A model file on this machine, checked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelFile {
    pub role: Role,
    pub path: PathBuf,
    /// The known model's name, or the file's stem for the user's own.
    pub name: String,
    pub md5: String,
}

/// All models beaker can download.
pub fn known() -> &'static [Known] {
    KNOWN
}

/// The model beaker uses for `role` unless told otherwise.
pub fn default_model(role: Role) -> &'static Known {
    KNOWN
        .iter()
        .find(|known| known.role == role)
        .expect("every role has a model")
}

/// Finds the model file for `role`, downloading it if it is not here yet.
///
/// A download without a checksum is kept and used again, even if the file at its address changes.
pub fn locate(role: Role, choice: &Choice, watch: &Watch) -> Result<ModelFile> {
    match choice.source(role)? {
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
        Source::Web(remote) => remote.get(watch),
    }
}

/// Finds the file of a known model in `folder`, downloading it if it is not there yet.
pub fn fetch(known: &Known, folder: &Path, watch: &Watch) -> Result<ModelFile> {
    Remote::known(known, folder).get(watch)
}

/// Models in `folder` that beaker does not use by itself, with their sizes.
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

/// Whether a known model is in `folder` and needs no download. It looks at the size only.
pub fn is_here(known: &Known, folder: &Path) -> bool {
    let file = fs::metadata(Remote::known(known, folder).path);
    file.is_ok_and(|file| file.len() == known.bytes)
}

/// How many bytes of the model for `role` are here, and how many it has, if beaker has to download it
/// first. The user's own model does not count.
pub fn missing(role: Role, choice: &Choice) -> Option<(u64, u64)> {
    let (known, folder) = (default_model(role), choice.folder().ok()?);
    if choice.path.is_some() || choice.url.is_some() || is_here(known, &folder) {
        return None;
    }
    let part = beside(&Remote::known(known, &folder).path, "part");
    Some((fs::metadata(part).map_or(0, |part| part.len()), known.bytes))
}

/// Expands a leading `~`, which shells leave alone inside quotes.
fn with_home(path: PathBuf) -> PathBuf {
    match (path.strip_prefix("~"), dirs::home_dir()) {
        (Ok(rest), Some(home)) => home.join(rest),
        _ => path,
    }
}

fn variable_name(role: Role, what: &str) -> String {
    let role = match role {
        Role::Detect => "DETECT",
        Role::Cutout => "CUTOUT",
        Role::Quality => "QUALITY",
        Role::Identify => "IDENTIFY",
    };
    format!("BEAKER_{role}_MODEL_{what}")
}

/// A model on the web, and its place in the cache.
#[derive(Clone)]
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

    /// The user's own. Its file is named by a hash of the address and the checksum, because many
    /// addresses end in the same `model.onnx`.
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

    fn get(&self, watch: &Watch) -> Result<ModelFile> {
        if let Some(file) = self.cached()? {
            return Ok(file);
        }
        let file = self.download_until_stopped(watch);
        watch.check()?;
        file.map_err(|error| {
            anyhow!(
                "cannot download {} from {}: {error:#}\n\
                 To go on without the download, put a copy of the file at {}, \
                 or name a copy with {}.",
                self.name,
                self.url,
                self.path.display(),
                variable_name(self.role, "PATH"),
            )
        })
    }

    /// Downloads on a thread of its own, because nothing else can interrupt the wait for a server that is
    /// silent. When stopped, the thread goes on until its next piece of news, and keeps others from
    /// the file until then.
    fn download_until_stopped(&self, watch: &Watch) -> Result<ModelFile> {
        let (events, news) = channel();
        let remote = self.clone();
        let download = thread::spawn(move || {
            let stop = AtomicBool::new(false);
            let tell = |event| stop.store(events.send(event).is_err(), Ordering::Relaxed);
            remote.download(&Watch {
                tell: &tell,
                stop: &stop,
            })
        });
        loop {
            watch.check()?;
            match news.recv_timeout(WAKE) {
                Ok(event) => watch.tell(event),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    return download.join().unwrap_or_else(|panic| resume_unwind(panic))
                }
            }
        }
    }

    /// The file in the cache, if there is one and it is the right one.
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
        fs::create_dir_all(folder).with_context(|| {
            format!(
                "cannot make the folder {} (ONNX_MODEL_CACHE_DIR names another)",
                folder.display()
            )
        })?;

        // Held until the end of this function, so that two beakers do not download the same file.
        let lock_path = beside(&self.path, "lock");
        let lock = OpenOptions::new()
            .create(true)
            .read(true) // Windows locks no file that is open for appending only
            .append(true)
            .open(&lock_path)
            .with_context(|| format!("cannot write {}", lock_path.display()))?;
        loop {
            match lock.try_lock() {
                Ok(()) => break,
                Err(TryLockError::WouldBlock) => {
                    watch.tell(Event::Waiting { role: self.role });
                    watch.check()?;
                    thread::sleep(WAKE);
                }
                // Some network drives have no locks
                Err(TryLockError::Error(error)) => {
                    log::warn!("Downloading without a lock: {error}");
                    break;
                }
            }
        }
        if let Some(file) = self.cached()? {
            return Ok(file);
        }
        if self.path.exists() {
            log::warn!("{} is damaged: replacing it", self.path.display());
        }

        let part = beside(&self.path, "part");
        // It may have been stopped just before the end
        let right = |md5: &str| md5_of(&part).is_ok_and(|have| have == md5);
        if !self.md5.as_deref().is_some_and(right) {
            self.transfer(&part, watch)?;
        }
        if let Some(expected) = &self.md5 {
            let md5 = md5_of(&part)?;
            if md5 != *expected {
                fs::remove_file(&part)?;
                bail!(
                    "the file has the wrong checksum ({md5}, not {expected}). It was deleted; \
                     if this happens again, the file at this address is another one"
                );
            }
        }
        fs::rename(&part, &self.path)
            .with_context(|| format!("cannot write {}", self.path.display()))?;
        self.cached()?
            .context("the file changed after the download")
    }

    /// Downloads into `part`, asking again for the rest if the connection breaks.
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
            log::warn!("{error:#}; trying again");
            thread::sleep(Duration::from_secs(pause));
        }
    }

    /// Asks once for what is missing from `part`.
    fn request(&self, part: &Path, watch: &Watch) -> Result<(), Stop> {
        let writing = || format!("cannot write {}", part.display());
        // Not for appending, because Windows would refuse to empty it
        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(false)
            .open(part)
            .with_context(writing)?;
        let mut have = file.seek(SeekFrom::End(0)).with_context(writing)?;
        // Without a checksum, nobody would notice if the two halves came from different files.
        if have > 0 && self.md5.is_none() {
            empty(&mut file).with_context(writing)?;
            have = 0;
        }
        let tell = |done, total| {
            let role = self.role;
            watch.tell(Event::Downloading { role, done, total });
            watch.check()
        };
        // It may take the server a while to answer.
        tell(have, None)?;

        let mut request = agent().get(&self.url);
        if have > 0 {
            request = request.header("Range", format!("bytes={have}-"));
        }
        let response = match request.call() {
            Err(ureq::Error::StatusCode(416)) => {
                empty(&mut file).with_context(writing)?;
                let error = anyhow!("the server does not know the part that is here");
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
            let error = anyhow!("this is the address of a web page, not of a model file");
            return Err(Stop::Final(error));
        }

        let total = body.content_length().map(|rest| have + rest);
        let mut body = body.into_reader();
        let mut buffer = vec![0; 1 << 16];
        loop {
            tell(have, total)?;
            let count = body
                .read(&mut buffer)
                .map_err(|error| Stop::Broken(anyhow!("the connection broke ({error})")))?;
            if count == 0 {
                break;
            }
            file.write_all(&buffer[..count]).with_context(writing)?;
            have += count as u64;
        }
        Ok(file.sync_all().with_context(writing)?)
    }
}

/// Why a request failed.
enum Stop {
    /// Asking again for the rest may help.
    Broken(anyhow::Error),
    Final(anyhow::Error),
}

impl From<anyhow::Error> for Stop {
    fn from(error: anyhow::Error) -> Self {
        Stop::Final(error)
    }
}

impl From<ureq::Error> for Stop {
    fn from(error: ureq::Error) -> Self {
        match error {
            ureq::Error::StatusCode(404) => {
                Stop::Final(anyhow!("there is no file at this address (HTTP 404)"))
            }
            ureq::Error::StatusCode(code) if code == 429 || code >= 500 => {
                Stop::Broken(anyhow!("the server is too busy or broken (HTTP {code})"))
            }
            ureq::Error::StatusCode(code) => {
                Stop::Final(anyhow!("the server refuses (HTTP {code})"))
            }
            ureq::Error::Io(error)
                if matches!(
                    error.kind(),
                    ErrorKind::UnexpectedEof | ErrorKind::ConnectionReset
                ) =>
            {
                Stop::Broken(anyhow!("the server hung up ({error})"))
            }
            ureq::Error::Io(error) => Stop::Final(anyhow!(
                "cannot reach the server ({error}). Is this machine online?"
            )),
            ureq::Error::Timeout(_) => Stop::Final(anyhow!("the server does not answer ({error})")),
            error => Stop::Final(anyhow!(error)),
        }
    }
}

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .user_agent(concat!("beaker/", env!("CARGO_PKG_VERSION")))
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_per_read(Some(Duration::from_secs(60)))
        .build()
        .into()
}

fn empty(file: &mut File) -> io::Result<()> {
    file.set_len(0)?;
    file.rewind()
}

/// The last part of an address without `.onnx`, in characters that any file system takes.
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

/// The md5 of a file in the cache. It is written down beside the file, with the size and time of the
/// file, because hashing the largest model takes longer than most runs should wait.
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
        log::debug!("cannot write {}: {error}", note.display());
    }
    Ok(md5)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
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

    /// Gives one answer to each request, and then the requests it got. It is gone after the last.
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

    /// Where a download goes.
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
        for role in [Role::Detect, Role::Cutout, Role::Quality, Role::Identify] {
            assert_eq!(default_model(role).role, role);
        }
        for known in known() {
            assert!(known.url.starts_with("https://"), "{}", known.name);
            // These also have to be good names for files, and lowercase to compare equal
            assert_eq!(url_stem(known.name), known.name);
            assert!(known.md5.len() == 32 && known.md5 == known.md5.to_lowercase());
            let twins = KNOWN.iter().filter(|other| other.md5 == known.md5);
            assert_eq!(twins.count(), 1, "{}", known.name);
        }
    }

    #[test]
    fn existing_caches_stay_valid() {
        let file = Remote::known(default_model(Role::Quality), Path::new("cache")).path;
        let name = "quality-model-v1-8691fda05ee55c8552c412e5e62551cb.onnx";
        assert_eq!(file, Path::new("cache").join(name));
    }

    #[test]
    fn contradictions_are_explained_in_the_words_of_the_choice() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let url = Some("https://a/b.onnx");
        let explain = |choice: Choice| {
            let names = ["--file", "--url", "--checksum"].map(String::from);
            let choice = Choice { names, ..choice };
            choice.source(Role::Detect).err().unwrap().to_string()
        };
        let both = explain(choice(Some(file.path()), url, None));
        assert!(both.contains("--file and --url"), "{both}");
        let lone_checksum = explain(choice(None, None, Some("00")));
        assert!(lone_checksum.contains("add --url"), "{lone_checksum}");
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
            panic!("it is on the web");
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
        // The server is gone, so this can only come from the cache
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

    /// A server that takes a request and says nothing, and another beaker that has the lock.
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
        assert!(!stopped(), "nobody else is downloading");
        assert!(stopped(), "the first one still has the lock");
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
        // Nobody answers here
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
        // As long as before, so only the time gives it away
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
        assert!(missing.contains("BEAKER_CUTOUT_MODEL_PATH"), "{missing}");

        let (url, _) = serve(vec![answer(
            "200 OK",
            "Content-Type: text/html\r\n",
            b"<p>",
        )]);
        assert!(fail(&url).contains("web page"));

        // Nobody listens there any more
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
