//! A progress line in the terminal, shown below the rest of the output.

use std::io::{self, IsTerminal, Write};
use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use beaker::watch::{grouped, Event, Pace, Stage, Step, Watch, WAKE};
use indicatif::{MultiProgress, ProgressBar, ProgressDrawTarget, ProgressStyle};

/// How long the next program in a pipeline has to print its output before the progress line is drawn again.
const MOMENT: Duration = Duration::from_millis(25);
/// Width of the progress bar in characters.
const WIDTH: usize = 20;

/// Draws on stderr, if that is a terminal.
static BARS: LazyLock<MultiProgress> = LazyLock::new(MultiProgress::new);
static LINE: LazyLock<Mutex<Line>> = LazyLock::new(|| {
    if !BARS.is_hidden() {
        thread::spawn(|| loop {
            thread::sleep(MOMENT);
            change(|_| ());
        });
    }
    Mutex::default()
});

/// The `MultiProgress` that log messages are printed through, so that they appear above the progress line. Clones
/// share the same state.
pub fn global_mp() -> MultiProgress {
    BARS.clone()
}

/// Hides the progress line, for `--quiet`.
pub fn hide() {
    BARS.set_draw_target(ProgressDrawTarget::hidden());
}

/// A `Watch` that updates the progress line with events from the library.
pub fn watch() -> Watch<'static> {
    Watch {
        tell: &|event| change(|line| line.hear(event)),
        ..Watch::default()
    }
}

/// Starts counting processed photos, of which `done` are already finished.
pub fn begin(done: usize) {
    change(|line| line.begin(done));
}

/// Sets the total number of photos, which may only become known when most of them are done.
pub fn all(photos: usize) {
    change(|line| line.photos = photos);
}

/// Removes the progress line.
pub fn end() {
    change(|line| {
        line.photos = 0;
        line.begin(0);
    });
}

/// Removes the progress line while `print` writes to stdout.
pub fn suspend<T>(print: impl FnOnce() -> T) -> T {
    let mut line = line();
    line.clear();
    let printed = print();
    line.next = (!io::stdout().is_terminal()).then(|| Instant::now() + MOMENT);
    printed
}

fn change(change: impl FnOnce(&mut Line)) {
    let mut line = line();
    change(&mut line);
    line.draw();
}

fn line() -> MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Clears the current line before writing to `out`, since other commands in the pipeline may have drawn there.
pub fn wipe(out: &mut (impl Write + IsTerminal)) -> io::Result<()> {
    if out.is_terminal() {
        out.write_all(wiper().as_bytes())?;
    }
    Ok(())
}

/// The escape sequence that clears the current line of the terminal, if beaker is part of a pipeline.
fn wiper() -> &'static str {
    let is_alone = io::stdin().is_terminal() && io::stdout().is_terminal();
    if is_alone {
        ""
    } else {
        "\x1b[G\x1b[2K"
    }
}

/// Whether beaker is a background job of this terminal.
fn is_in_background() -> bool {
    #[cfg(unix)]
    {
        let front = rustix::termios::tcgetpgrp(io::stderr());
        front.is_ok_and(|front| front != rustix::process::getpgrp())
    }
    #[cfg(not(unix))]
    false
}

#[derive(Default)]
struct Line {
    bar: Option<ProgressBar>,
    /// The line is not redrawn before this time.
    next: Option<Instant>,
    /// Position of the spinner.
    turns: usize,
    /// Work other than processing photos, such as a download.
    stage: Stage,
    /// The current step, shown if there is only one photo.
    step: Option<Step>,
    /// Total number of photos, or 0 if it is not known.
    photos: usize,
    done: usize,
    failed: usize,
    pace: Pace,
}

impl Line {
    fn begin(&mut self, done: usize) {
        *self = Line {
            bar: self.bar.take(),
            photos: self.photos,
            done,
            ..Line::default()
        };
        if done > 0 {
            self.pace.note(done as u64);
        }
    }

    fn hear(&mut self, event: Event) {
        self.stage.hear(event);
        if let Event::Photo { step, .. } = event {
            self.step = Some(step);
            if let Step::Done | Step::Failed = step {
                self.done += 1;
                self.failed += usize::from(step == Step::Failed);
                self.pace.note(self.done as u64);
            }
        }
    }

    /// The current text, and the fraction of the work that is done.
    fn text(&self) -> Option<(String, Option<f32>)> {
        if let Some(stage) = self.stage.text() {
            return Some(stage);
        }
        match (self.photos, self.step) {
            // The previous command of the pipeline may still be running and showing its count on this line.
            (0, _) | (1, None | Some(Step::Done | Step::Failed)) => None,
            (1, Some(Step::Reading)) => Some(("Reading the photo".into(), None)),
            (1, Some(Step::Looking)) => Some(("Processing the photo".into(), None)),
            (photos, _) => {
                let mut text = self.pace.line(photos as u64);
                if self.failed > 0 {
                    text += &format!(", {} failed", grouped(self.failed as u64));
                }
                Some((text, Some(self.done as f32 / photos as f32)))
            }
        }
    }

    fn clear(&mut self) {
        if let Some(bar) = self.bar.take() {
            bar.finish_and_clear();
        }
    }

    fn draw(&mut self) {
        let Some((mut text, fraction)) = self.text() else {
            return self.clear();
        };
        let now = Instant::now();
        let is_early = self.next.is_some_and(|next| now < next);
        if is_early || BARS.is_hidden() || is_in_background() {
            return;
        }
        if let Some(fraction) = fraction {
            let full = ((WIDTH as f32 * fraction) as usize).min(WIDTH);
            text = format!("{}{} {text}", "█".repeat(full), "░".repeat(WIDTH - full));
        }
        // In a pipeline, only the first command has a spinner, so only that one keeps redrawing the line after
        // another command has cleared it. With several spinners the line would flicker.
        if io::stdin().is_terminal() {
            text = format!("{} {text}", ["|", "/", "-", "\\"][self.turns % 4]);
            self.turns += 1;
        } else {
            text = format!("  {text}");
        }
        self.next = Some(now + WAKE);
        let bar = self.bar.get_or_insert_with(|| {
            let template = wiper().to_string() + "{wide_msg}";
            let style = ProgressStyle::with_template(&template).expect("the template is valid");
            BARS.add(ProgressBar::no_length().with_style(style))
        });
        if bar.message() != text {
            bar.clone().with_message(text).force_draw();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use beaker::models::Role;

    /// The text of the progress line for this number of photos, after some events.
    fn text(photos: usize, events: &[Event]) -> String {
        let mut line = Line {
            photos,
            ..Line::default()
        };
        for &event in events {
            line.hear(event);
        }
        line.text().map_or(String::new(), |(text, _)| text)
    }

    fn photo(step: Step) -> Event {
        Event::Photo { index: 0, step }
    }

    #[test]
    fn photos_are_counted_when_their_number_is_known() {
        let opening = Event::Opening { role: Role::Detect };
        assert_eq!(text(3, &[opening]), "Loading the bird detector");
        assert_eq!(text(3, &[]), "0 of 3");
        let steps = [Step::Reading, Step::Done, Step::Looking, Step::Failed];
        assert_eq!(text(3, &steps.map(photo)), "2 of 3, 1 failed");
        assert_eq!(text(1, &[photo(Step::Looking)]), "Processing the photo");
        assert_eq!(text(0, &[photo(Step::Reading)]), "");
        let mut line = Line::default();
        line.begin(1);
        line.hear(photo(Step::Done));
        line.photos = 1240;
        assert_eq!(line.text().unwrap().0, "2 of 1,240");
    }
}
