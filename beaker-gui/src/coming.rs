//! What is still to come by itself, also if nobody touches anything. Tests wait until there is nothing, in the GUI as well as in a
//! browser, and never for a time.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Coming {
    /// A step that the open page waits for, in the words of `Missing`.
    Page(String),
    /// The program of the web workers.
    Program,
    /// Models that are downloaded ahead.
    Models,
    Analysis,
    /// Birds are cut out, or beaker looks for water and ground in a photo.
    Cutouts,
    /// A collage that waits until somebody has finished a word.
    Words,
    /// Small pictures of designs.
    Previews,
    Film,
    /// Files that somebody saves.
    Files,
    /// Pictures of photos, for tiles or for the page of a photo.
    Photos,
    Frame,
}

impl fmt::Display for Coming {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            Self::Page(step) => step,
            Self::Program => "program",
            Self::Models => "models",
            Self::Analysis => "analysis",
            Self::Cutouts => "cutouts",
            Self::Words => "words",
            Self::Previews => "previews",
            Self::Film => "film",
            Self::Files => "files",
            Self::Photos => "photos",
            Self::Frame => "frame",
        })
    }
}

/// A delay after which the page wants to draw the next frame by itself. Later ones only change a text or make a cursor blink.
const SOON: Duration = Duration::from_millis(100);

/// After how long the page wants its next frame if nobody touches anything, counted from the last one.
pub struct NextFrame(Arc<AtomicU64>);

impl NextFrame {
    pub fn new(ctx: &egui::Context) -> Self {
        let delay = Arc::new(AtomicU64::new(0));
        let own = delay.clone();
        ctx.set_repaint_observer(move |info| {
            own.fetch_min(in_micros(info.delay), Ordering::Relaxed);
        });
        Self(delay)
    }

    /// A frame begins, and has not asked for another one yet. But each time that somebody asks for one at once, egui draws two.
    pub fn begin(&self, ctx: &egui::Context) {
        let delay = match ctx.has_requested_repaint() {
            true => Duration::ZERO,
            false => Duration::MAX,
        };
        self.0.store(in_micros(delay), Ordering::Relaxed);
    }

    /// `None` if nobody has asked for one.
    pub fn delay(&self) -> Option<Duration> {
        let delay = self.0.load(Ordering::Relaxed);
        (delay < u64::MAX).then(|| Duration::from_micros(delay))
    }

    pub fn is_soon(&self) -> bool {
        self.delay().is_some_and(|delay| delay < SOON)
    }
}

fn in_micros(delay: Duration) -> u64 {
    delay.as_micros().try_into().unwrap_or(u64::MAX)
}
