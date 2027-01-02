//! What beaker is doing in the background, for the views to show.

use std::collections::HashSet;

use beaker::models::Role;
use beaker::session::Device;
use beaker::watch::{grouped, megabytes, Event, Pace, Stage};

use crate::collection::{Collection, Item, Photo};
use crate::save::Plan;
use crate::wait::{self, Rest, Step, Wait};
use crate::work::{Program, Saved};

/// How long no data may arrive before beaker says so.
const PATIENCE: f64 = 4.0;

/// The download of a smaller file shows tenths of a megabyte.
pub const SMALL_FILE: u64 = 10_000_000;

#[derive(Debug, Default, PartialEq)]
pub enum State {
    #[default]
    Idle,
    Working,
    /// beaker finishes the photos it has started.
    Stopping,
    Stopped,
    Failed(String),
}

/// A model that is being downloaded or opened.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Load {
    pub role: Role,
    /// In bytes, if it is being downloaded.
    pub done: u64,
    pub total: Option<u64>,
    /// When the last byte arrived.
    moved: f64,
}

impl Load {
    /// `24 of 52 MB`, or `0.3 of 0.8 MB`
    pub fn numbers(&self) -> String {
        match self.total {
            Some(all) if self.is_downloading() && all < SMALL_FILE => {
                let [done, all] = [self.done, all].map(|bytes| bytes as f64 / 1e6);
                format!("{done:.1} of {all:.1} MB")
            }
            Some(all) if self.is_downloading() => {
                format!("{} of {} MB", megabytes(self.done), megabytes(all))
            }
            _ => "Loading".into(),
        }
    }

    /// Nobody knows how long it takes to open a model, so that begins at 0 again, and something only moves.
    pub fn share(&self) -> f32 {
        let all = self.total.filter(|_| self.is_downloading());
        all.map_or(0.0, |all| self.done as f32 / all as f32)
    }

    /// Whether the connection seems to be gone.
    pub fn is_stuck(&self, now: f64) -> bool {
        self.is_downloading() && now - self.moved > PATIENCE
    }

    pub fn is_downloading(&self) -> bool {
        self.total.is_some_and(|all| self.done < all)
    }
}

#[derive(Default)]
pub struct Status {
    /// The time of this frame, in seconds.
    pub now: f64,
    pub state: State,
    /// The program that does the work, while the website still downloads it.
    pub program: Option<Program>,
    /// Finding photos, or downloading and opening models.
    pub stage: Stage,
    pub loads: Vec<Load>,
    /// The models that are being downloaded, also without photos that need them. If that did not work, this is why.
    pub fetching: Vec<Role>,
    pub unfetched: Option<String>,
    is_loading_detector: bool,
    /// When the analysis began.
    began: Option<f64>,
    /// How long the last one took, whether something was downloaded meanwhile, and where the bird detector ran.
    pub took: Option<f64>,
    pub has_downloaded: bool,
    pub device: Option<Device>,
    pace: Pace,
    /// How many photos per second beaker last searched for birds, once that is known.
    pub speed: Option<f64>,
    /// How many photos there are, how many are analyzed, and how many of them failed.
    pub all: usize,
    pub done: usize,
    pub failed: usize,
    /// How many of those that are analyzed have birds that nobody has tried to name. In a browser, names come later.
    pub unnamed: usize,
    /// Photos whose birds have names, but get other ones.
    pub outdated: HashSet<usize>,
    /// Why birds get no names.
    pub nameless: Option<String>,
    pub saving: Option<Stage>,
    pub saved: Option<Result<Saved, String>>,
    /// How the owner got the files that were made, for example "Downloaded". Until then, they are only prepared: a phone
    /// shares only files that exist already.
    pub handed: Option<&'static str>,
    /// What is being saved, or was saved last.
    pub saved_what: Option<(Plan, Vec<Item>)>,
    /// Something that could not be written.
    pub trouble: Option<String>,
    /// What was opened but has no photos, with the reasons.
    pub lost: Vec<String>,
    /// Whether the owner has seen what was saved and what failed since the work began.
    pub is_seen: bool,
    /// How far beaker is with everything that the page waits for.
    pub wait: Wait,
    /// Whether beaker only reads the photos, because it needs models that the owner has not agreed to download.
    pub needs_models: bool,
}

impl Status {
    /// Also while it stops.
    pub fn is_working(&self) -> bool {
        matches!(self.state, State::Working | State::Stopping)
    }

    /// Models can be loaded at the same time. The bird detector is shown first, because all new photos wait for it.
    pub fn hear(&mut self, event: Event) {
        self.note_load(event);
        match event {
            Event::Downloading { .. } => self.has_downloaded = true,
            Event::Opened {
                role: Role::Detect,
                device,
                ..
            } => self.device = Some(device),
            _ => {}
        }
        match event {
            Event::Waiting { role }
            | Event::Downloading { role, .. }
            | Event::Opening { role }
            | Event::Preparing { role }
            | Event::Opened { role, .. } => {
                if role == Role::Detect {
                    self.is_loading_detector = !matches!(event, Event::Opened { .. });
                } else if self.is_loading_detector {
                    return;
                }
            }
            _ => {}
        }
        self.stage.hear(event);
    }

    /// The same for cutouts, which open one model at a time. If they need another one first, nobody waits for the last one.
    pub fn hear_cutting(&mut self, event: Event) {
        if let Event::Waiting { role }
        | Event::Downloading { role, .. }
        | Event::Opening { role }
        | Event::Preparing { role } = event
        {
            self.end_cutting(Some(role));
        }
        self.hear(event);
    }

    /// Whether the connection seems to be gone.
    pub fn is_stuck(&self) -> bool {
        self.loads.iter().any(|load| load.is_stuck(self.now))
    }

    fn note_load(&mut self, event: Event) {
        let load = match event {
            Event::Opened { role, .. } => {
                self.loads.retain(|load| load.role != role);
                return;
            }
            Event::Downloading { role, done, total } => Load {
                role,
                done,
                total,
                moved: self.now,
            },
            Event::Waiting { role } | Event::Opening { role } | Event::Preparing { role } => Load {
                role,
                done: 0,
                total: None,
                moved: self.now,
            },
            _ => return,
        };
        match self.loads.iter_mut().find(|one| one.role == load.role) {
            Some(one) if (one.done, one.total) == (load.done, load.total) => {}
            Some(one) => *one = load,
            None => self.loads.push(load),
        }
    }

    /// What the photos wait for: the rest of beaker, or a model, `Models 24 of 52 MB`. Without photos, any model that is being
    /// downloaded.
    pub fn short(&self) -> Option<String> {
        if let Some(program) = &self.program {
            return Some(program.text());
        }
        let load = |role| self.loads.iter().find(|load| load.role == role);
        // Birds appear while the names are still on their way.
        let awaited = match self.done < self.all {
            true => load(Role::Detect),
            false if self.unnamed > 0 => load(Role::Identify),
            false => self.loads.first(),
        };
        awaited.map(|load| match load.is_downloading() {
            true if load.is_stuck(self.now) => "Waiting for data".into(),
            true => format!("Models {}", load.numbers()),
            false => "Loading the models".into(),
        })
    }

    /// Whether the last attempt to download the rest of beaker has failed.
    pub fn lacks_program(&self) -> bool {
        let program = self.program.as_ref();
        program.is_some_and(|program| program.problem.is_some())
    }

    /// Counts the photos after a change.
    pub fn count(&mut self, collection: &Collection, with_names: bool) {
        self.all = collection.photos.len();
        let is_unnamed = |(number, photo): &(usize, &Photo)| {
            let mut birds = photo.birds().iter();
            self.outdated.contains(number) || birds.any(|bird| bird.species.is_none())
        };
        let unnamed = collection.photos.iter().enumerate().filter(is_unnamed);
        self.unnamed = if with_names { unnamed.count() } else { 0 };
        self.failed = collection.failed().count();
        let done = self.all - collection.unanalyzed().len();
        if self.is_working() && done != self.done {
            self.pace.note(done as u64);
            self.speed = self.pace.speed().or(self.speed);
        }
        self.done = done;
    }

    pub fn is_fetching(&self) -> bool {
        !self.fetching.is_empty()
    }

    /// Nobody waits for the models of the cutouts any more, whether they were opened or not, apart from the one that comes next.
    pub fn end_cutting(&mut self, next: Option<Role>) {
        // Some of them also need the file of the detector, but the photos may be waiting for it.
        let is_analyzing = self.is_working();
        let fetching = &self.fetching;
        self.loads.retain(|load| {
            let is_own = match load.role {
                Role::Cutout | Role::Joints | Role::Surfaces => true,
                role => role == Role::Detect && !is_analyzing,
            };
            !is_own || next == Some(load.role) || fetching.contains(&load.role)
        });
        let is_loading = self.loads.iter().any(|load| load.role == Role::Detect);
        self.is_loading_detector &= is_loading;
    }

    /// The numbers restart when work begins.
    pub fn begin(&mut self) {
        self.state = State::Working;
        self.stage = Stage::default();
        if !self.is_fetching() {
            self.loads.clear();
        }
        self.is_loading_detector = false;
        self.pace = Pace::default();
        (self.began, self.took) = (Some(self.now), None);
        self.has_downloaded = false;
        self.is_seen = false;
        self.needs_models = false;
    }

    /// The analysis is complete.
    pub fn note_time(&mut self) {
        self.took = self.began.take().map(|began| self.now - began);
    }

    /// How long it usually takes to load the models that are on their way, and the program that runs them, in seconds.
    /// `missing` says how many bytes of a model are still to be downloaded.
    pub fn loading(&self, missing: impl Fn(Role) -> Option<u64>) -> f32 {
        let later = self.fetching.iter().filter(|role| {
            let is_it = |load: &Load| load.role == **role;
            !self.loads.iter().any(is_it)
        });
        let later = later.filter_map(|role| missing(*role));
        let loads = self.loads.iter();
        let loads = loads.map(|load| load.total.unwrap_or(load.done) - load.done);
        let loads = Vec::from_iter(loads.chain(later));
        let program = self.program.as_ref();
        let program = program.map_or(0, |program| program.total.saturating_sub(program.done));
        let bytes = loads.iter().sum::<u64>() + program;
        wait::PER_MEGABYTE * bytes as f32 / 1e6 + wait::TO_OPEN * loads.len() as f32
    }

    /// What is left to do for the photos, apart from that.
    pub fn rest(&self) -> Rest {
        if !self.is_working() {
            return Rest::default();
        }
        let left = self.all.saturating_sub(self.done);
        let seconds = wait::PER_PHOTO * left as f32 + wait::PER_NAME * (left + self.unnamed) as f32;
        let step = match self.short() {
            Some(text) => Some((Step::Load, text)),
            None if self.has_rest() => {
                let step = if left > 0 { Step::Find } else { Step::Name };
                Some((step, self.short_numbers()))
            }
            None => None,
        };
        // Photos are also read and scored.
        let seconds = seconds + wait::TO_OPEN;
        Rest { seconds, step }
    }

    /// `Birds in 412 of 1,204`, and once these are found, `Names in 30 of 1,204`
    pub fn short_numbers(&self) -> String {
        if self.done < self.all {
            return format!("Birds in {}", self.numbers());
        }
        if self.unnamed == 0 {
            return "Almost done".into();
        }
        let (done, all) = (self.all - self.unnamed, self.all);
        format!(
            "Names in {} of {}",
            grouped(done as u64),
            grouped(all as u64)
        )
    }

    /// Whether there is anything left to do for the photos.
    pub fn has_rest(&self) -> bool {
        self.done < self.all || self.unnamed > 0
    }

    /// `412 of 1,204`
    pub fn numbers(&self) -> String {
        format!(
            "{} of {}",
            grouped(self.done as u64),
            grouped(self.all as u64)
        )
    }

    /// `3 min left`, once that is known.
    pub fn left(&self) -> Option<String> {
        self.pace
            .left(self.all as u64)
            .filter(|_| self.state == State::Working && self.done < self.all)
    }

    /// Whether there are photos that nobody has asked beaker to look at yet, or not anymore.
    pub fn is_waiting(&self) -> bool {
        let is_idle = matches!(self.state, State::Idle | State::Stopped);
        (is_idle || self.needs_models) && self.done < self.all
    }

    /// `Saving: 2 of 8`, and how much of it is done.
    pub fn progress(&self) -> Option<(String, f32)> {
        let text = self.saving.as_ref()?.text();
        let (text, share) = text.unwrap_or(("Saving".into(), None));
        let text = match self.handed {
            Some(_) => text,
            None => text.replacen("Saving", "Preparing", 1),
        };
        Some((text, share.unwrap_or(0.0)))
    }

    /// `Downloaded 8 photos.`, once the owner has them.
    pub fn outcome(&self) -> Option<String> {
        let (saved, how) = (self.saved.as_ref()?.as_ref().ok()?, self.handed?);
        (!saved.text.is_empty()).then(|| match cfg!(target_arch = "wasm32") {
            true => format!("{how} {}.", saved.text),
            false => saved.text.clone(),
        })
    }

    /// Whether files were saved, or could not be saved.
    pub fn has_saved(&self) -> bool {
        match &self.saved {
            Some(Ok(saved)) => self.handed.is_some() || !saved.errors.is_empty(),
            saved => saved.is_some(),
        }
    }

    /// Whether there is anything to say about it.
    pub fn is_quiet(&self) -> bool {
        if self.lacks_program() {
            return false;
        }
        let is_idle = matches!(self.state, State::Idle) && self.wait.text().is_none();
        let is_fine = self.failed == 0
            && self.nameless.is_none()
            && self.trouble.is_none()
            && self.lost.is_empty()
            && !self.has_saved();
        is_idle && (is_fine || self.is_seen) && self.saving.is_none()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_time_is_known_at_the_end_and_whether_it_has_a_download() {
        let mut status = Status::default();
        status.begin();
        status.note_time();
        assert!(status.took.is_some() && !status.has_downloaded);
        status.begin();
        assert_eq!(status.took, None);
        status.hear(Event::Downloading {
            role: Role::Identify,
            done: 1,
            total: Some(2),
        });
        status.note_time();
        assert!(status.took.is_some() && status.has_downloaded);
    }

    #[test]
    fn less_is_left_with_every_photo_and_something_until_the_end() {
        let mut status = Status {
            all: 3,
            state: State::Working,
            ..Status::default()
        };
        let mut before = f32::MAX;
        // Birds and then names, in batches
        for (done, unnamed) in [(0, 0), (1, 1), (2, 2), (2, 1), (2, 0), (3, 1), (3, 0)] {
            (status.done, status.unnamed) = (done, unnamed);
            let left = status.rest().seconds;
            assert!(left > 0.0 && left < before, "{done}, {unnamed}");
            before = left;
        }
        status.state = State::Idle;
        assert_eq!(status.rest(), Rest::default());
    }

    #[test]
    fn less_is_left_with_every_megabyte_of_every_model() {
        let mut status = Status {
            fetching: vec![Role::Detect, Role::Cutout],
            ..Status::default()
        };
        let mut before = status.loading(|_| Some(30_000_000));
        assert!(before > 0.0);
        for done in [0, 10_000_000, 20_000_000] {
            let (role, total) = (Role::Detect, Some(30_000_000));
            status.hear(Event::Downloading { role, done, total });
            let left = status.loading(|_| Some(30_000_000));
            assert!(left < before || done == 0 && left == before, "{done}");
            before = left;
        }
    }

    #[test]
    fn the_detector_is_shown_while_other_models_are_loading() {
        let mut status = Status::default();
        let mut hear = |event| {
            status.hear(event);
            status.stage.text().map_or(String::new(), |(text, _)| text)
        };
        let loading = |role| Event::Opening { role };
        assert!(hear(loading(Role::Identify)).contains("species"));
        assert!(hear(loading(Role::Detect)).contains("detector"));
        assert!(hear(loading(Role::Identify)).contains("detector"));
        hear(Event::Opened {
            role: Role::Detect,
            device: Device::Cpu,
            seconds: 0.1,
        });
        assert!(hear(loading(Role::Identify)).contains("species"));
    }

    #[test]
    fn photos_wait_for_the_rest_of_beaker_first() {
        let program = |done, total, problem| Program {
            done,
            total,
            is_stuck: false,
            problem,
        };
        let mut status = Status {
            all: 3,
            program: Some(program(0, 0, None)),
            ..Status::default()
        };
        status.begin();
        status.hear(Event::Opening { role: Role::Detect });
        assert_eq!(status.short().unwrap(), "Loading beaker");
        status.program = Some(program(712_345, 1_494_000, None));
        assert_eq!(status.short().unwrap(), "Beaker 0.7 of 1.5 MB");
        status.program = None;
        assert_eq!(status.short().unwrap(), "Loading the models");
        status.state = State::Idle;
        assert!(status.is_quiet());
        // The button also shows this if there are no photos.
        status.program = Some(program(0, 0, Some("Failed to fetch".into())));
        assert!(!status.is_quiet());
    }

    #[test]
    fn a_button_says_how_much_of_the_models_is_there() {
        let mut status = Status::default();
        let download = |role, done| Event::Downloading {
            role,
            done,
            total: Some(30_000_000),
        };
        status.all = 3;
        status.hear(download(Role::Detect, 20_000_000));
        status.hear(download(Role::Identify, 5_000_000));
        assert_eq!(status.short().unwrap(), "Models 20 of 30 MB");
        status.hear(Event::Opening { role: Role::Detect });
        assert_eq!(status.short().unwrap(), "Loading the models");
        status.hear(Event::Opened {
            role: Role::Detect,
            device: Device::Cpu,
            seconds: 0.1,
        });
        // The numbers of the photos are what matters now.
        assert_eq!(status.short(), None);
        (status.done, status.unnamed) = (3, 2);
        assert_eq!(status.short().unwrap(), "Models 5 of 30 MB");
        status.hear(Event::Downloading {
            role: Role::Joints,
            done: 300_000,
            total: Some(785_399),
        });
        let joints = status.loads.iter().find(|load| load.role == Role::Joints);
        assert_eq!(joints.unwrap().numbers(), "0.3 of 0.8 MB");
        status.unnamed = 0;
        assert_eq!(status.short().unwrap(), "Models 5 of 30 MB");
        status.now += 2.0 * PATIENCE;
        assert_eq!(status.short().unwrap(), "Waiting for data");
        // The connection was gone when beaker looked for the bones, but it goes on with the other model.
        status.end_cutting(None);
        let left = |status: &Status| Vec::from_iter(status.loads.iter().map(|load| load.role));
        assert_eq!(left(&status), [Role::Identify]);
        // The joints of one bird wait while another one is cut out, and the other way round.
        for role in [Role::Joints, Role::Cutout, Role::Joints] {
            status.hear_cutting(download(role, 300_000));
            assert_eq!(left(&status), [Role::Identify, role]);
        }
        // The program for the desktop gets the detector on its own, and then the addition for the joints.
        status.hear_cutting(download(Role::Detect, 300_000));
        status.hear_cutting(download(Role::Joints, 300_000));
        assert_eq!(left(&status), [Role::Identify, Role::Joints]);
        // Whoever downloads the models for later still sees how far that is.
        status.fetching = vec![Role::Joints];
        status.end_cutting(None);
        assert_eq!(left(&status), [Role::Identify, Role::Joints]);
    }
}
