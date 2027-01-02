//! Who does the work. The program has threads, and a test does it by itself, one step at a time and in an order that it decides.

use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread;
use std::time::Duration;

/// What a piece of work wants after a step.
pub enum Next {
    Again,
    /// Nothing to do until somebody wakes it. If nobody does for this long, it hears `rested`.
    Rest(Option<Duration>),
    Done,
}

/// Work that goes on in steps. A step never waits for anything, and returns `Rest` instead.
pub trait Work: Send {
    fn step(&mut self) -> Next;

    /// The time of the rest is over, and nobody has woken it. It goes on resting.
    fn rested(&mut self) {}
}

impl<F: FnMut() -> Next + Send> Work for F {
    fn step(&mut self) -> Next {
        self()
    }
}

/// Ends the rest of a piece of work. It never gets lost: work that is not at rest yet does another step instead of resting.
pub type Wake = Arc<dyn Fn() + Send + Sync>;

pub trait Hands: Send + Sync {
    /// The first step needs no wake.
    fn take(&self, name: &'static str, work: Box<dyn Work>) -> Wake;

    /// Whether somebody looks at the pictures that are made for the screen.
    fn need_pixels(&self) -> bool {
        true
    }
}

/// Work that is done in one step.
pub fn once(work: impl FnOnce() + Send + 'static) -> Box<dyn Work> {
    let mut work = Some(work);
    Box::new(move || {
        if let Some(work) = work.take() {
            work();
        }
        Next::Done
    })
}

/// Each piece of work has a thread of its own.
pub struct Threads;

impl Hands for Threads {
    fn take(&self, name: &'static str, mut work: Box<dyn Work>) -> Wake {
        let bell = Arc::new(Bell::default());
        let own = bell.clone();
        let thread = move || loop {
            match work.step() {
                Next::Again => {}
                Next::Rest(time) => {
                    if !own.wait(time) {
                        work.rested();
                        own.wait(None);
                    }
                }
                Next::Done => return,
            }
        };
        let thread = thread::Builder::new().name(name.into()).spawn(thread);
        thread.expect("the system has a thread for it");
        Arc::new(move || bell.ring())
    }
}

#[derive(Default)]
struct Bell {
    has_rung: Mutex<bool>,
    more: Condvar,
}

impl Bell {
    fn ring(&self) {
        *self.has_rung.lock().unwrap_or_else(PoisonError::into_inner) = true;
        self.more.notify_all();
    }

    /// Returns at once if it has rung since the last time, and `false` if it doesn't ring in this time.
    fn wait(&self, time: Option<Duration>) -> bool {
        let has_rung = self.has_rung.lock();
        let has_rung = has_rung.unwrap_or_else(PoisonError::into_inner);
        let is_silent = |has_rung: &mut bool| !*has_rung;
        let mut has_rung = match time {
            Some(time) => {
                let rung = self.more.wait_timeout_while(has_rung, time, is_silent);
                rung.unwrap_or_else(PoisonError::into_inner).0
            }
            None => {
                let rung = self.more.wait_while(has_rung, is_silent);
                rung.unwrap_or_else(PoisonError::into_inner)
            }
        };
        std::mem::take(&mut *has_rung)
    }
}

/// Whoever waits here waits for a message, so a test that hangs has found a mistake.
#[cfg(test)]
mod tests {
    use std::sync::mpsc::{channel, Sender};
    use std::sync::Barrier;

    use super::*;

    /// Says when it is gone.
    struct Last(Sender<&'static str>);

    impl Drop for Last {
        fn drop(&mut self) {
            let _ = self.0.send("gone");
        }
    }

    #[test]
    fn a_wake_during_a_step_is_not_lost() {
        let (said, heard) = channel();
        let gate = Arc::new(Barrier::new(2));
        let (own, mut steps) = (gate.clone(), 0);
        let wake = Threads.take(
            "test",
            Box::new(move || {
                steps += 1;
                let _ = said.send(steps);
                if steps == 1 {
                    // The wake comes between these two.
                    own.wait();
                    own.wait();
                }
                Next::Rest(None)
            }),
        );
        assert_eq!(heard.recv(), Ok(1));
        gate.wait();
        wake();
        gate.wait();
        assert_eq!(heard.recv(), Ok(2));
    }

    #[test]
    fn work_that_is_done_lets_go_of_everything() {
        let (said, heard) = channel();
        let (mut steps, last) = (0, Last(said.clone()));
        Threads.take(
            "test",
            Box::new(move || {
                steps += 1;
                let _ = last.0.send("a step");
                match steps {
                    1 => Next::Again,
                    _ => Next::Done,
                }
            }),
        );
        drop(said);
        assert_eq!(Vec::from_iter(heard), ["a step", "a step", "gone"]);
    }

    #[test]
    fn work_hears_once_that_its_rest_is_over() {
        struct Sleeper(Sender<&'static str>);
        impl Work for Sleeper {
            fn step(&mut self) -> Next {
                let _ = self.0.send("a step");
                Next::Rest(Some(Duration::from_millis(1)))
            }
            fn rested(&mut self) {
                let _ = self.0.send("rested");
            }
        }
        let (said, heard) = channel();
        let wake = Threads.take("test", Box::new(Sleeper(said)));
        for _ in 0..2 {
            assert_eq!(heard.recv(), Ok("a step"));
            assert_eq!(heard.recv(), Ok("rested"));
            wake();
        }
    }
}
