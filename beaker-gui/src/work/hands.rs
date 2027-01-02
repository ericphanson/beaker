//! Who does the work. The program has threads, and a test does it on its own thread, one step at a time.

use std::sync::Arc;
use std::thread;
use std::time::Duration;

/// What a piece of work wants after a step.
pub enum Next {
    Again,
    /// Nothing to do until somebody wakes it, or until this time is over.
    Rest(Option<Duration>),
    Done,
}

/// Work that goes on in steps. A step never waits for anything, and returns `Rest` instead.
pub trait Work: Send {
    fn step(&mut self) -> Next;
}

impl<F: FnMut() -> Next + Send> Work for F {
    fn step(&mut self) -> Next {
        self()
    }
}

/// Ends the rest of a piece of work. It never gets lost: if the work is not at rest yet, it does not begin to rest.
pub type Wake = Arc<dyn Fn() + Send + Sync>;

pub trait Hands: Send + Sync {
    fn take(&self, name: &'static str, work: Box<dyn Work>) -> Wake;
}

/// Each piece of work has a thread of its own.
pub struct Threads;

impl Hands for Threads {
    fn take(&self, name: &'static str, mut work: Box<dyn Work>) -> Wake {
        let thread = thread::Builder::new()
            .name(name.into())
            .spawn(move || loop {
                match work.step() {
                    Next::Again => {}
                    Next::Rest(None) => thread::park(),
                    Next::Rest(Some(time)) => thread::park_timeout(time),
                    Next::Done => return,
                }
            });
        let thread = thread.expect("the system has a thread").thread().clone();
        Arc::new(move || thread.unpark())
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
