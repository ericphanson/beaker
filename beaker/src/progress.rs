//! Shows what beaker is doing on one line of the terminal, below all that it prints.

use std::io::{self, IsTerminal, Write};
use std::sync::{LazyLock, Mutex, PoisonError};

use indicatif::{MultiProgress, ProgressBar, ProgressDrawTarget, ProgressStyle};

use crate::models::Role;
use crate::report::count;
use crate::watch::{grouped, Event, Pace, Step, Watch, WAKE};

/// It draws on standard error, if that is a terminal.
static BARS: LazyLock<MultiProgress> = LazyLock::new(MultiProgress::new);
static LINE: LazyLock<Mutex<Line>> = LazyLock::new(Mutex::default);

/// The line of the whole program. A clone is another handle to the same one.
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
        tell: &tell,
        ..Watch::default()
    }
}

fn tell(event: Event) {
    if !BARS.is_hidden() {
        change(|line| line.hear(event));
    }
}

/// From now on, the line counts the photos that are done.
pub fn begin(photos: usize) {
    change(|line| line.begin(photos));
}

/// Takes the line away.
pub fn end() {
    change(Line::clear);
}

fn change(change: impl FnOnce(&mut Line)) {
    change(&mut LINE.lock().unwrap_or_else(PoisonError::into_inner));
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

#[derive(Default)]
struct Line {
    bar: Option<ProgressBar>,
    pace: Pace,
    /// What `pace` is about, if not photos.
    download: Option<Role>,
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
        if photos > 1 {
            self.count_photos();
        }
    }

    fn hear(&mut self, event: Event) {
        match event {
            Event::Searching { photos: 0 } => self.say("Looking for photos"),
            Event::Searching { photos } => {
                let photos = grouped(photos as u64);
                self.say(&format!("Looking for photos: {photos} so far"));
            }
            Event::Waiting { role } => {
                let model = role.title();
                self.say(&format!("Waiting for another beaker to download {model}"));
            }
            Event::Downloading { role, done, total } => {
                if self.download.replace(role) != Some(role) {
                    self.pace = Pace::default();
                }
                let megabytes = |bytes: u64| (bytes as f64 / 1e6).round();
                let mut text = format!("Downloading {}", role.title());
                if let Some(total) = total {
                    text += &format!(": {} of {} MB", megabytes(done), megabytes(total));
                    self.pace.note(done);
                    if let Some(left) = self.pace.left(total) {
                        text += &format!(", {left}");
                    }
                } else if done > 0 {
                    text += &format!(": {} MB", megabytes(done));
                }
                self.show(&text, total.map(|total| (done, total)));
            }
            Event::Opening { role } => self.say(&format!("Opening {}", role.title())),
            Event::Opened { .. } => {}
            // The command before this one in a pipe may know their number, and counts them on this line.
            Event::Photo { .. } if self.photos == 0 => self.clear(),
            Event::Photo { step, .. } if self.photos == 1 => match step {
                Step::Reading => self.say("Reading the photo"),
                Step::Looking => self.say("Looking at the photo"),
                Step::Saving => self.say("Saving"),
                Step::Done | Step::Failed => {}
            },
            Event::Photo { step, .. } => {
                if matches!(step, Step::Done | Step::Failed) {
                    self.done += 1;
                    self.failed += usize::from(step == Step::Failed);
                    self.pace.note(self.done as u64);
                    self.count_photos();
                }
            }
            Event::Arranging { birds } => self.say(&format!("Arranging {}", count(birds, "bird"))),
            Event::Saving { done, all } => {
                let (done, all) = (done as u64, all as u64);
                self.pace.note(done);
                self.show(
                    &format!("Saving: {}", self.pace.line(all)),
                    Some((done, all)),
                );
            }
        }
    }

    fn count_photos(&mut self) {
        let mut text = self.pace.line(self.photos as u64);
        if self.failed > 0 {
            text += &format!(", {} failed", grouped(self.failed as u64));
        }
        self.show(&text, Some((self.done as u64, self.photos as u64)));
    }

    fn clear(&mut self) {
        if let Some(bar) = self.bar.take() {
            bar.finish_and_clear();
        }
    }

    fn say(&mut self, text: &str) {
        self.show(text, None);
    }

    /// Draws a text, and a bar that is full as far as so many of all are done.
    fn show(&mut self, text: &str, share: Option<(u64, u64)>) {
        // Of the commands of a pipe, only the first moves while nothing happens, and so draws its line
        // again when another has wiped it. Two that did would flicker.
        let moves = io::stdin().is_terminal();
        let template = match share {
            Some(_) => "{spinner} {bar:20} {wide_msg}",
            None => "{spinner} {wide_msg}",
        };
        let template = wiper().to_string() + template;
        let style = ProgressStyle::with_template(&template).expect("the template is valid");
        let style = style.tick_chars("|/-\\ ");
        let bar = self.bar.get_or_insert_with(|| {
            let bar = ProgressBar::no_length().with_style(style.clone());
            let bar = BARS.add(bar.with_message(text.to_string()));
            if moves {
                bar.enable_steady_tick(WAKE);
            }
            bar
        });
        bar.set_message(text.to_string());
        bar.set_style(style);
        if let Some((done, all)) = share {
            bar.set_length(all);
            bar.set_position(done);
        }
        // Changes that come too fast are not drawn, and this may be the last one for long.
        if !moves {
            bar.force_draw();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a line for so many photos says after some events.
    fn text(photos: usize, events: &[Event]) -> String {
        let mut line = Line::default();
        line.begin(photos);
        for &event in events {
            line.hear(event);
        }
        line.bar.map_or(String::new(), |bar| bar.message())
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
