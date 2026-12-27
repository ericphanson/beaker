//! Shows what beaker is doing on one line of the terminal, below all that it prints.

use std::io::{self, IsTerminal, Write};
use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use beaker::watch::{grouped, Event, Pace, Stage, Step, Watch, WAKE};
use indicatif::{MultiProgress, ProgressBar, ProgressDrawTarget, ProgressStyle};

/// How long the next program of a pipe has to print what beaker gave it, before the line is back.
const MOMENT: Duration = Duration::from_millis(25);
/// Characters of the bar.
const WIDTH: usize = 20;

/// It draws on standard error, if that is a terminal.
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

/// For messages, which go above the line. A clone is another handle to the same one.
pub fn global_mp() -> MultiProgress {
    BARS.clone()
}

/// For `--quiet`.
pub fn hide() {
    BARS.set_draw_target(ProgressDrawTarget::hidden());
}

/// Hears what the library does, and draws it.
pub fn watch() -> Watch<'static> {
    Watch {
        tell: &|event| change(|line| line.hear(event)),
        ..Watch::default()
    }
}

/// From now on, the line counts the photos that are done: so many already.
pub fn begin(done: usize) {
    change(|line| line.begin(done));
}

/// Tells how many photos there are, which may show only when most are done.
pub fn all(photos: usize) {
    change(|line| line.photos = photos);
}

/// Takes the line away.
pub fn end() {
    change(|line| {
        line.photos = 0;
        line.begin(0);
    });
}

/// Takes the line away while `print` writes to standard output.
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

/// Clears what the other commands of a pipe may have drawn where `out` goes on.
pub fn wipe(out: &mut (impl Write + IsTerminal)) -> io::Result<()> {
    if out.is_terminal() {
        out.write_all(wiper().as_bytes())?;
    }
    Ok(())
}

/// Clears the line of the terminal, if beaker is in a pipe.
fn wiper() -> &'static str {
    let is_alone = io::stdin().is_terminal() && io::stdout().is_terminal();
    if is_alone {
        ""
    } else {
        "\x1b[G\x1b[2K"
    }
}

/// Whether the user does something else in this terminal.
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
    /// It is not drawn again before this.
    next: Option<Instant>,
    /// Of the spinner.
    turns: usize,
    /// What beaker does beside the photos.
    stage: Stage,
    /// What happens to the photo, if there is only one.
    step: Option<Step>,
    /// How many photos there are, if that is known.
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

    /// What to say now, and which share of it is done.
    fn text(&self) -> Option<(String, Option<f32>)> {
        if let Some(stage) = self.stage.text() {
            return Some(stage);
        }
        match (self.photos, self.step) {
            // The command before this one in a pipe may still be there, and counts them on this line.
            (0, _) | (1, None | Some(Step::Done | Step::Failed)) => None,
            (1, Some(Step::Reading)) => Some(("Reading the photo".into(), None)),
            (1, Some(Step::Looking)) => Some(("Looking at the photo".into(), None)),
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
        let Some((mut text, share)) = self.text() else {
            return self.clear();
        };
        let now = Instant::now();
        let is_early = self.next.is_some_and(|next| now < next);
        if is_early || BARS.is_hidden() || is_in_background() {
            return;
        }
        if let Some(share) = share {
            let full = ((WIDTH as f32 * share) as usize).min(WIDTH);
            text = format!("{}{} {text}", "█".repeat(full), "░".repeat(WIDTH - full));
        }
        // Of the commands of a pipe, only the first moves, and so draws its line again when another has
        // wiped it. Two that did would flicker.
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

    /// What a line for so many photos says after some events.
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
        assert_eq!(text(3, &[opening]), "Opening the bird detector");
        assert_eq!(text(3, &[]), "0 of 3");
        let steps = [Step::Reading, Step::Done, Step::Looking, Step::Failed];
        assert_eq!(text(3, &steps.map(photo)), "2 of 3, 1 failed");
        assert_eq!(text(1, &[photo(Step::Looking)]), "Looking at the photo");
        assert_eq!(text(0, &[photo(Step::Reading)]), "");
        let mut line = Line::default();
        line.begin(1);
        line.hear(photo(Step::Done));
        line.photos = 1240;
        assert_eq!(line.text().unwrap().0, "2 of 1,240");
    }
}
