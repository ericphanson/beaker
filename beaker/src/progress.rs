//! Shows what beaker is doing on one line of the terminal, below all that it prints.

use std::io::{self, IsTerminal, Write};
use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use indicatif::{MultiProgress, ProgressBar, ProgressDrawTarget, ProgressStyle};

use crate::watch::{grouped, Event, Pace, Step, Watch, WAKE};

/// How long the next program of a pipe has to print what beaker gave it, before the line is back.
const MOMENT: Duration = Duration::from_millis(25);
/// Characters of the bar.
const WIDTH: u64 = 20;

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

/// From now on, the line counts the photos that are done.
pub fn begin(photos: usize) {
    change(|line| line.begin(photos));
}

/// Takes the line away.
pub fn end() {
    begin(0);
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
    /// What beaker does, except for steps of photos that are counted.
    stage: Option<Event>,
    /// Of what is counted: photos, or bytes.
    pace: Pace,
    /// How many there are, if that is known.
    photos: usize,
    done: usize,
    failed: usize,
}

impl Line {
    fn begin(&mut self, photos: usize) {
        *self = Line {
            bar: self.bar.take(),
            photos,
            ..Line::default()
        };
    }

    fn hear(&mut self, event: Event) {
        match event {
            Event::Opened { .. } => return,
            // Told once before the server answers.
            Event::Downloading { total: None, .. } => self.pace = Pace::default(),
            Event::Downloading { done, .. } => self.pace.note(done),
            Event::Saving { done, .. } => self.pace.note(done as u64),
            Event::Photo { step, .. } if self.photos > 1 => {
                if !matches!(step, Step::Done | Step::Failed) {
                    return;
                }
                self.done += 1;
                self.failed += usize::from(step == Step::Failed);
                self.pace.note(self.done as u64);
            }
            _ => {}
        }
        self.stage = Some(event);
    }

    /// What to say now, and how many of how many are done.
    fn text(&self) -> Option<(String, Option<(u64, u64)>)> {
        let photos = self.photos as u64;
        let text = match self.stage {
            None | Some(Event::Photo { .. }) if photos > 1 => {
                let mut text = self.pace.line(photos);
                if self.failed > 0 {
                    text += &format!(", {} failed", grouped(self.failed as u64));
                }
                return Some((text, Some((self.done as u64, photos))));
            }
            Some(Event::Photo { step, .. }) if photos == 1 => match step {
                Step::Reading => "Reading the photo".into(),
                Step::Looking => "Looking at the photo".into(),
                Step::Saving => "Saving".into(),
                Step::Done | Step::Failed => return None,
            },
            // The command before this one in a pipe may know their number, and counts them on this line.
            None | Some(Event::Photo { .. } | Event::Opened { .. }) => return None,
            Some(Event::Searching { photos: 0 }) => "Looking for photos".into(),
            Some(Event::Searching { photos }) => {
                format!("Looking for photos: {} so far", grouped(photos as u64))
            }
            Some(Event::Waiting { role }) => {
                format!("Waiting for another beaker to download {}", role.title())
            }
            Some(Event::Downloading { role, done, total }) => {
                let megabytes = |bytes: u64| (bytes as f64 / 1e6).round();
                let mut text = format!("Downloading {}", role.title());
                if let Some(total) = total {
                    text += &format!(": {} of {} MB", megabytes(done), megabytes(total));
                    if let Some(left) = self.pace.left(total) {
                        text += &format!(", {left}");
                    }
                } else if done > 0 {
                    text += &format!(": {} MB", megabytes(done));
                }
                return Some((text, total.map(|total| (done, total))));
            }
            Some(Event::Opening { role }) => format!("Opening {}", role.title()),
            Some(Event::Arranging) => "Arranging the birds".into(),
            Some(Event::Saving { done, all }) => {
                let (done, all) = (done as u64, all as u64);
                let text = format!("Saving: {}", self.pace.line(all));
                return Some((text, Some((done, all))));
            }
        };
        Some((text, None))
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
        if let Some((done, all)) = share {
            let full = (WIDTH * done / all.max(1)).min(WIDTH) as usize;
            let rest = WIDTH as usize - full;
            text = format!("{}{} {text}", "█".repeat(full), "░".repeat(rest));
        }
        // Of the commands of a pipe, only the first moves, and so draws its line again when another has
        // wiped it. Two that did would flicker.
        if io::stdin().is_terminal() {
            text = format!("{} {text}", ["|", "/", "-", "\\"][self.turns % 4]);
            self.turns += 1;
            self.next = Some(now + WAKE);
        } else {
            text = format!("  {text}");
            self.next = Some(now + Duration::from_secs(1));
        }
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
    use crate::models::Role;

    /// What a line for so many photos says after some events.
    fn text(photos: usize, events: &[Event]) -> String {
        let mut line = Line::default();
        line.begin(photos);
        for &event in events {
            line.hear(event);
        }
        line.text().map_or(String::new(), |(text, _)| text)
    }

    fn photo(step: Step) -> Event {
        Event::Photo { index: 0, step }
    }

    #[test]
    fn a_line_says_what_takes_time() {
        let role = Role::Detect;
        for (event, told) in [
            (Event::Searching { photos: 0 }, "Looking for photos"),
            (
                Event::Searching { photos: 1240 },
                "Looking for photos: 1,240 so far",
            ),
            (Event::Opening { role }, "Opening the bird detector"),
            (
                Event::Waiting { role },
                "Waiting for another beaker to download the bird detector",
            ),
            (
                Event::Downloading {
                    role,
                    done: 12_000_000,
                    total: Some(31_360_052),
                },
                "Downloading the bird detector: 12 of 31 MB",
            ),
            (
                Event::Downloading {
                    role,
                    done: 12_000_000,
                    total: None,
                },
                "Downloading the bird detector: 12 MB",
            ),
        ] {
            assert_eq!(text(0, &[event]), told);
        }
    }

    #[test]
    fn photos_are_counted_when_their_number_is_known() {
        let opening = Event::Opening { role: Role::Detect };
        assert_eq!(text(3, &[opening]), "Opening the bird detector");
        assert_eq!(text(3, &[]), "0 of 3");
        let steps = [Step::Reading, Step::Done, Step::Looking, Step::Failed];
        assert_eq!(text(3, &steps.map(photo)), "2 of 3, 1 failed");
        assert_eq!(text(1, &[photo(Step::Looking)]), "Looking at the photo");
        assert_eq!(text(0, &[opening, photo(Step::Reading)]), "");
    }
}
