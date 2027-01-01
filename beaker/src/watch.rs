//! Progress events, and a way to cancel long-running operations.

use std::collections::VecDeque;
use std::panic::resume_unwind;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::thread;
use std::time::Duration;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use crate::models::Role;
use crate::session::Device;

/// Maximum time that beaker waits for anything before it checks `stop` again.
pub const WAKE: Duration = Duration::from_millis(100);

/// A progress event. Events can be sent from any thread, so events for different photos can arrive in any order.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Event {
    /// Searching for photos. Sent from time to time, with the number of photos found so far.
    Searching { photos: usize },
    /// Checking which of the photos were created by beaker. This opens every file, which can take minutes on a slow
    /// drive.
    Checking { done: usize, all: usize },
    /// Waiting for another process that is downloading the model.
    Waiting { role: Role },
    /// Downloading a model. The numbers are in bytes. Not all servers report the total size.
    Downloading {
        role: Role,
        done: u64,
        total: Option<u64>,
    },
    /// Loading a model, which takes up to a second.
    Opening { role: Role },
    /// The model is being compiled for the GPU of this Mac. This is only done once, and takes up to 15 seconds.
    Preparing { role: Role },
    Opened {
        role: Role,
        device: Device,
        seconds: f64,
    },
    /// Progress for one photo. The index starts at 0.
    Photo { index: usize, step: Step },
    /// Saving copies of the photos, or star ratings, with the number of photos that are done.
    Saving { done: usize, all: usize },
    /// Computing the layout of a collage, which takes a second or more.
    Arranging,
    /// Drawing an animation, with the number of frames that are done.
    Drawing { done: usize, all: usize },
}

/// The current step for a photo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Step {
    Reading,
    /// Running the models and saving the results.
    Looking,
    Done,
    Failed,
}

/// Receives progress events, and can cancel an operation. The default ignores all events and never cancels.
///
/// ```
/// use std::sync::atomic::AtomicBool;
/// use beaker::watch::Watch;
///
/// let stop = AtomicBool::new(false); // set this to true from another thread to cancel
/// let watch = Watch { tell: &|event| eprintln!("{event:?}"), stop: &stop };
/// ```
#[derive(Clone, Copy)]
pub struct Watch<'a> {
    pub tell: &'a (dyn Fn(Event) + Sync),
    pub stop: &'a AtomicBool,
}

impl Default for Watch<'_> {
    fn default() -> Self {
        static NEVER: AtomicBool = AtomicBool::new(false);
        Self {
            tell: &|_| (),
            stop: &NEVER,
        }
    }
}

impl Watch<'_> {
    pub fn tell(&self, event: Event) {
        (self.tell)(event);
    }

    pub fn is_stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }

    /// Returns an error if the operation has been canceled.
    pub fn check(&self) -> Result<()> {
        ensure!(!self.is_stopped(), "stopped");
        Ok(())
    }

    /// Runs `work` on a separate thread, because there is no other way to interrupt a read from a server or pipe that
    /// does not send anything. If the operation is canceled, this returns an error without waiting for `work`.
    pub(crate) fn wait<T: Send + 'static>(
        &self,
        work: impl FnOnce() -> T + Send + 'static,
    ) -> Result<T> {
        let (sender, result) = channel();
        let thread = thread::spawn(move || sender.send(work()));
        loop {
            self.check()?;
            match result.recv_timeout(WAKE) {
                Ok(result) => return Ok(result),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => resume_unwind(
                    thread
                        .join()
                        .expect_err("the thread only fails to send if it panics"),
                ),
            }
        }
    }
}

/// Turns events into a status text, which is shared by the command line and the GUI. It covers everything except the
/// processing of photos, since only the caller knows how many there are.
#[derive(Debug, Clone, Default)]
pub struct Stage {
    event: Option<Event>,
    pace: Pace,
}

impl Stage {
    pub fn hear(&mut self, event: Event) {
        match event {
            Event::Photo { .. } => return,
            // Sent once before the server has responded.
            Event::Downloading { total: None, .. } => self.pace = Pace::default(),
            Event::Downloading { done, .. } => self.pace.note(done),
            Event::Checking { done, .. }
            | Event::Saving { done, .. }
            | Event::Drawing { done, .. } => self.pace.note(done as u64),
            _ => {}
        }
        self.event = Some(event);
    }

    /// The status text, and the fraction that is done, if it is known. `None` once a model has been loaded.
    pub fn text(&self) -> Option<(String, Option<f32>)> {
        let text = match self.event? {
            Event::Opened { .. } | Event::Photo { .. } => return None,
            Event::Searching { photos: 0 } => "Looking for photos".into(),
            Event::Searching { photos } => {
                format!("Looking for photos: {} so far", grouped(photos as u64))
            }
            Event::Checking { done, all } => {
                let line = self.pace.line(all as u64);
                let text = format!("Checking the photos: {line}");
                return Some((text, Some(done as f32 / all as f32)));
            }
            Event::Waiting { role } => {
                format!(
                    "Waiting for another beaker process to download {}",
                    role.title()
                )
            }
            Event::Downloading {
                role,
                done,
                total: Some(total),
            } => {
                let (title, all) = (role.title(), megabytes(total).max(1));
                let mut text = format!("Downloading {title}: {} of {all} MB", megabytes(done));
                if let Some(left) = self.pace.left(total) {
                    text += &format!(", {left}");
                }
                return Some((text, Some(done as f32 / total as f32)));
            }
            Event::Downloading { role, done: 0, .. } => format!("Downloading {}", role.title()),
            Event::Downloading { role, done, .. } => {
                format!("Downloading {}: {} MB", role.title(), megabytes(done))
            }
            Event::Opening { role } => format!("Loading {}", role.title()),
            Event::Preparing { role } => format!(
                "Preparing {} for the GPU. This is only needed once and takes up to 15 s",
                role.title()
            ),
            Event::Arranging => "Arranging the birds".into(),
            Event::Drawing { done, all } => {
                let text = format!("Drawing the frames: {}", self.pace.line(all as u64));
                return Some((text, Some(done as f32 / all as f32)));
            }
            Event::Saving { done, all } => {
                let text = format!("Saving: {}", self.pace.line(all as u64));
                return Some((text, Some(done as f32 / all as f32)));
            }
        };
        Some((text, None))
    }
}

/// `Pace` drops counts that are older than this.
const RECENT: Duration = Duration::from_secs(60);
/// But it always keeps this many counts, and does not report a speed until it has them.
const FEW: usize = 4;

/// Measures the speed of an operation, and estimates the remaining time. This is based on the last minute, so that a
/// slow start does not matter for long. Time before the first count is ignored.
#[derive(Debug, Clone, Default)]
pub struct Pace {
    /// The counts with their times.
    counts: VecDeque<(Instant, u64)>,
}

impl Pace {
    /// Records the number of items that are done now.
    pub fn note(&mut self, done: u64) {
        self.note_at(Instant::now(), done);
    }

    fn note_at(&mut self, now: Instant, done: u64) {
        if done < self.done() {
            // For example, a download that starts again from the beginning.
            self.counts.clear();
        }
        self.counts.push_back((now, done));
        while self.counts.len() > FEW && now - self.counts[1].0 >= RECENT {
            self.counts.pop_front();
        }
    }

    fn done(&self) -> u64 {
        self.counts.back().map_or(0, |&(_, done)| done)
    }

    /// Items per second. This decreases while the next item takes longer than usual.
    pub fn speed(&self) -> Option<f64> {
        self.speed_at(Instant::now())
    }

    fn speed_at(&self, now: Instant) -> Option<f64> {
        let (&(start, before), &(end, done)) = self.counts.front().zip(self.counts.back())?;
        let usual = (end - start) / (self.counts.len() - 1).max(1) as u32;
        let seconds = (now - start).saturating_sub(usual).max(end - start);
        let seconds = seconds.as_secs_f64();
        let is_known = self.counts.len() >= FEW && seconds >= 1.0 && done > before;
        is_known.then(|| (done - before) as f64 / seconds)
    }

    /// The estimated time until `all` items are done, such as `17 min left`.
    pub fn left(&self, all: u64) -> Option<String> {
        let seconds = all.saturating_sub(self.done()) as f64 / self.speed()?;
        let minutes = (seconds / 60.0).round();
        Some(if seconds < 90.0 {
            format!("{seconds:.0} s left")
        } else if minutes < 90.0 {
            format!("{minutes} min left")
        } else {
            format!("{} h {} min left", (minutes / 60.0).floor(), minutes % 60.0)
        })
    }

    /// Progress with speed and remaining time, such as `35 of 1,240, 1.2 per second, 17 min left`.
    pub fn line(&self, all: u64) -> String {
        let mut line = format!("{} of {}", grouped(self.done()), grouped(all));
        if let Some((speed, left)) = self.speed().zip(self.left(all)) {
            line += &if speed < 1.0 {
                format!(", {:.1} s each, {left}", 1.0 / speed)
            } else {
                format!(", {speed:.1} per second, {left}")
            };
        }
        line
    }
}

pub fn megabytes(bytes: u64) -> u64 {
    (bytes as f64 / 1e6).round() as u64
}

/// Formats a number with thousands separators, such as `1,240`.
pub fn grouped(n: u64) -> String {
    if n < 1000 {
        n.to_string()
    } else {
        format!("{},{:03}", grouped(n / 1000), n % 1000)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `Pace` with these counts, each with its time in seconds.
    fn pace(counts: &[(f64, u64)]) -> Pace {
        let start = Instant::now();
        let mut pace = Pace::default();
        for &(seconds, done) in counts {
            pace.note_at(start + Duration::from_secs_f64(seconds), done);
        }
        pace
    }

    #[test]
    fn a_line_has_the_speed_and_time_left_once_they_are_known() {
        assert_eq!(Pace::default().line(1240), "0 of 1,240");
        let early = pace(&[(9.0, 1), (9.5, 2), (10.0, 3)]);
        assert_eq!(early.line(1240), "3 of 1,240");
        let burst = pace(&[(9.0, 1), (9.0, 2), (9.0, 3), (9.1, 4)]);
        assert_eq!(burst.line(5), "4 of 5");
        // The nine seconds before the first photo are ignored.
        let known = pace(&[(9.0, 1), (9.5, 2), (10.0, 3), (10.5, 4)]);
        assert_eq!(known.line(1240), "4 of 1,240, 2.0 per second, 10 min left");
        assert_eq!(known.line(10), "4 of 10, 2.0 per second, 3 s left");
        assert_eq!(known.left(20_000).unwrap(), "2 h 47 min left");
        let slow = pace(&[(0.0, 1), (4.0, 2), (8.0, 3), (12.0, 4)]);
        assert_eq!(slow.line(14), "4 of 14, 4.0 s each, 40 s left");
    }

    #[test]
    fn a_slow_beginning_is_forgotten() {
        let slow = (1..=10).map(|n| (n as f64 * 10.0, n));
        let fast = (1..=140).map(|n| (100.0 + n as f64 * 0.5, 10 + n));
        let pace = pace(&slow.chain(fast).collect::<Vec<_>>());
        assert_eq!(pace.speed(), Some(2.0));
    }

    #[test]
    fn a_long_wait_counts_as_slow() {
        let pace = pace(&[(0.0, 0), (1.0, 1), (2.0, 2), (3.0, 3), (4.0, 4)]);
        let after = |seconds| pace.speed_at(pace.counts[0].0 + Duration::from_secs(seconds));
        assert_eq!([4, 5, 9, 41].map(after), [1.0, 1.0, 0.5, 0.1].map(Some));
    }

    #[test]
    fn items_that_were_done_before_do_not_count() {
        let resumed = [(0.0, 500), (0.5, 510), (1.0, 520), (2.0, 540)];
        assert_eq!(pace(&resumed).speed(), Some(20.0));
        let anew = [(3.0, 0), (4.0, 1), (5.0, 2), (6.0, 3)];
        assert_eq!(pace(&[resumed, anew].concat()).speed(), Some(1.0));
    }

    #[test]
    fn a_stage_describes_the_current_operation() {
        let role = Role::Detect;
        let downloading = |total| Event::Downloading {
            role,
            done: 12_000_000,
            total,
        };
        for (event, told) in [
            (Event::Searching { photos: 0 }, "Looking for photos"),
            (
                Event::Searching { photos: 1240 },
                "Looking for photos: 1,240 so far",
            ),
            (
                Event::Checking { done: 1, all: 1240 },
                "Checking the photos: 1 of 1,240",
            ),
            (Event::Opening { role }, "Loading the bird detector"),
            (
                Event::Waiting { role },
                "Waiting for another beaker process to download the bird detector",
            ),
            (
                downloading(Some(31_360_052)),
                "Downloading the bird detector: 12 of 31 MB",
            ),
            (downloading(None), "Downloading the bird detector: 12 MB"),
        ] {
            let mut stage = Stage::default();
            stage.hear(event);
            assert_eq!(stage.text().unwrap().0, told);
            let (device, seconds) = (Device::Cpu, 0.3);
            stage.hear(Event::Opened {
                role,
                device,
                seconds,
            });
            assert_eq!(stage.text(), None);
        }
    }

    #[test]
    fn long_numbers_are_grouped() {
        let numbers = [0, 999, 1000, 1_234_567].map(grouped);
        assert_eq!(numbers, ["0", "999", "1,000", "1,234,567"]);
    }
}
