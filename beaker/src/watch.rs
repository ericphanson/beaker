//! What beaker is doing, told as it happens, and a way to stop it.

use std::collections::VecDeque;
use std::panic::resume_unwind;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::thread;
use std::time::Duration;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

use anyhow::{ensure, Result};
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use crate::models::Role;
use crate::session::Device;

/// How long beaker waits, for whatever it may be, before it looks at `stop` again.
pub const WAKE: Duration = Duration::from_millis(100);

/// Told from any thread, so what is told of two photos can come in any order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Event {
    /// Photos found so far, told now and then.
    Searching { photos: usize },
    /// Which of the photos found beaker made itself. To see that it opens each, which a slow drive takes
    /// minutes for.
    Checking { done: usize, all: usize },
    /// Another beaker is downloading the model.
    Waiting { role: Role },
    /// Bytes. Not all servers say how many there are.
    Downloading {
        role: Role,
        done: u64,
        total: Option<u64>,
    },
    /// Takes up to a second.
    Opening { role: Role },
    /// The model is made ready for this Mac's GPU, once, which takes up to 15 seconds.
    Preparing { role: Role },
    Opened {
        role: Role,
        device: Device,
        seconds: f64,
    },
    /// Photos are counted from 0.
    Photo { index: usize, step: Step },
    /// Copies of photos, and stars: for how many of the photos that is done.
    Saving { done: usize, all: usize },
    /// Finding a place for each bird of a collage. Takes a second or more.
    Arranging,
}

/// What happens to a photo now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    Reading,
    /// Models look at it, and what they say is saved.
    Looking,
    Done,
    Failed,
}

/// Who hears what beaker does, and can stop it. By default nobody does.
///
/// ```
/// use std::sync::atomic::AtomicBool;
/// use beaker::watch::Watch;
///
/// let stop = AtomicBool::new(false); // another thread may set it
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

    /// Fails once beaker is to stop.
    pub fn check(&self) -> Result<()> {
        ensure!(!self.is_stopped(), "stopped");
        Ok(())
    }

    /// Runs `work` on a thread of its own, because nothing else can interrupt the wait for a server or a pipe
    /// that is silent. Fails once beaker is to stop, and then nobody waits for `work`.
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
                        .expect_err("only a panic keeps it from sending"),
                ),
            }
        }
    }
}

/// In words, what beaker does beside going through the photos, which only the caller can count. The program
/// and the window show the same.
#[derive(Debug, Clone, Default)]
pub struct Stage {
    event: Option<Event>,
    pace: Pace,
}

impl Stage {
    pub fn hear(&mut self, event: Event) {
        match event {
            Event::Photo { .. } => return,
            // Told once before the server answers.
            Event::Downloading { total: None, .. } => self.pace = Pace::default(),
            Event::Downloading { done, .. } => self.pace.note(done),
            Event::Checking { done, .. } | Event::Saving { done, .. } => {
                self.pace.note(done as u64)
            }
            _ => {}
        }
        self.event = Some(event);
    }

    /// What to say, and which share of it is done, if that is known. Nothing once a model is open.
    pub fn text(&self) -> Option<(String, Option<f32>)> {
        let text = match self.event? {
            Event::Opened { .. } | Event::Photo { .. } => return None,
            Event::Searching { photos: 0 } => "Looking for photos".into(),
            Event::Searching { photos } => {
                format!("Looking for photos: {} so far", grouped(photos as u64))
            }
            Event::Checking { done, all } => {
                let line = self.pace.line(all as u64);
                let text = format!("Looking through the photos: {line}");
                return Some((text, Some(done as f32 / all as f32)));
            }
            Event::Waiting { role } => {
                format!("Waiting for another beaker to download {}", role.title())
            }
            Event::Downloading {
                role,
                done,
                total: Some(total),
            } => {
                let (title, all) = (role.title(), megabytes(total));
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
            Event::Opening { role } => format!("Opening {}", role.title()),
            Event::Preparing { role } => format!(
                "Preparing {} for this Mac's GPU, only this once: up to 15 s",
                role.title()
            ),
            Event::Arranging => "Arranging the birds".into(),
            Event::Saving { done, all } => {
                let text = format!("Saving: {}", self.pace.line(all as u64));
                return Some((text, Some(done as f32 / all as f32)));
            }
        };
        Some((text, None))
    }
}

/// `Pace` forgets what is older than this,
const RECENT: Duration = Duration::from_secs(60);
/// but keeps at least this many counts, and tells nothing before it has them.
const FEW: usize = 4;

/// How fast a count goes up, and how long the rest will take. It is about the last minute, so that a slow
/// beginning is forgotten, and starts at the first count, so that the time before does not matter.
#[derive(Debug, Clone, Default)]
pub struct Pace {
    /// What the count was when.
    counts: VecDeque<(Instant, u64)>,
}

impl Pace {
    /// Notes that so many are done now.
    pub fn note(&mut self, done: u64) {
        self.note_at(Instant::now(), done);
    }

    fn note_at(&mut self, now: Instant, done: u64) {
        if done < self.done() {
            // Such as a download that begins again.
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

    /// How many are done in a second. It falls while the next is longer in coming than usual.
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

    /// Such as `17 min left`, until `all` are done.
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

    /// Such as `35 of 1,240, 1.2 a second, 17 min left`.
    pub fn line(&self, all: u64) -> String {
        let mut line = format!("{} of {}", grouped(self.done()), grouped(all));
        if let Some((speed, left)) = self.speed().zip(self.left(all)) {
            line += &if speed < 1.0 {
                format!(", {:.1} s each, {left}", 1.0 / speed)
            } else {
                format!(", {speed:.1} a second, {left}")
            };
        }
        line
    }
}

pub fn megabytes(bytes: u64) -> u64 {
    (bytes as f64 / 1e6).round() as u64
}

/// `1,240`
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

    /// The pace after these counts, each with its time in seconds.
    fn pace(counts: &[(f64, u64)]) -> Pace {
        let start = Instant::now();
        let mut pace = Pace::default();
        for &(seconds, done) in counts {
            pace.note_at(start + Duration::from_secs_f64(seconds), done);
        }
        pace
    }

    #[test]
    fn a_line_tells_speed_and_time_left_once_they_are_known() {
        assert_eq!(Pace::default().line(1240), "0 of 1,240");
        let early = pace(&[(9.0, 1), (9.5, 2), (10.0, 3)]);
        assert_eq!(early.line(1240), "3 of 1,240");
        let burst = pace(&[(9.0, 1), (9.0, 2), (9.0, 3), (9.1, 4)]);
        assert_eq!(burst.line(5), "4 of 5");
        // The nine seconds before the first photo do not count.
        let known = pace(&[(9.0, 1), (9.5, 2), (10.0, 3), (10.5, 4)]);
        assert_eq!(known.line(1240), "4 of 1,240, 2.0 a second, 10 min left");
        assert_eq!(known.line(10), "4 of 10, 2.0 a second, 3 s left");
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
    fn what_was_here_before_is_no_speed() {
        let resumed = [(0.0, 500), (0.5, 510), (1.0, 520), (2.0, 540)];
        assert_eq!(pace(&resumed).speed(), Some(20.0));
        let anew = [(3.0, 0), (4.0, 1), (5.0, 2), (6.0, 3)];
        assert_eq!(pace(&[resumed, anew].concat()).speed(), Some(1.0));
    }

    #[test]
    fn a_stage_says_what_takes_time() {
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
                "Looking through the photos: 1 of 1,240",
            ),
            (Event::Opening { role }, "Opening the bird detector"),
            (
                Event::Waiting { role },
                "Waiting for another beaker to download the bird detector",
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
