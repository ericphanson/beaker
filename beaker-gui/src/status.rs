//! What beaker is doing in the background, for the views to show.

use beaker::models::Role;
use beaker::watch::{grouped, Event, Pace, Stage};

use crate::collection::Collection;
use crate::work::Saved;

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

#[derive(Default)]
pub struct Status {
    pub state: State,
    /// Finding photos, or downloading and opening models.
    pub stage: Stage,
    is_loading_detector: bool,
    pace: Pace,
    /// How many photos there are, how many are analyzed, and how many of them failed.
    pub all: usize,
    pub done: usize,
    pub failed: usize,
    /// Why birds get no names.
    pub nameless: Option<String>,
    pub saving: Option<Stage>,
    pub saved: Option<Result<Saved, String>>,
    /// Something that could not be written.
    pub trouble: Option<String>,
    /// What was opened but has no photos, with the reasons.
    pub lost: Vec<String>,
}

impl Status {
    /// Also while it stops.
    pub fn is_working(&self) -> bool {
        matches!(self.state, State::Working | State::Stopping)
    }

    /// Models can be loaded at the same time. The bird detector is shown first, because all new photos wait for it.
    pub fn hear(&mut self, event: Event) {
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

    /// Counts the photos after a change.
    pub fn count(&mut self, collection: &Collection) {
        self.all = collection.photos.len();
        self.failed = collection.failed().count();
        let done = self.all - collection.unanalyzed().len();
        if self.is_working() && done != self.done {
            self.pace.note(done as u64);
        }
        self.done = done;
    }

    /// The numbers restart when work begins.
    pub fn begin(&mut self) {
        self.state = State::Working;
        self.stage = Stage::default();
        self.is_loading_detector = false;
        self.pace = Pace::default();
    }

    pub fn share(&self) -> f32 {
        self.done as f32 / self.all.max(1) as f32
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
            .filter(|_| self.state == State::Working)
    }

    /// Whether there is anything to say about it.
    pub fn is_quiet(&self) -> bool {
        let is_idle = matches!(self.state, State::Idle);
        let is_fine = self.failed == 0
            && self.nameless.is_none()
            && self.trouble.is_none()
            && self.lost.is_empty();
        is_idle && is_fine && self.saving.is_none() && self.saved.is_none()
    }
}

#[cfg(test)]
mod tests {
    use beaker::session::Device;

    use super::*;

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
}
