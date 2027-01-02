//! Does all the work of the GUI on the thread of the test, one step at a time.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use crate::work::hands::{Hands, Next, Wake, Work};

thread_local! {
    /// The workbench of this test.
    static BENCH: Bench = Bench::default();
}

pub fn bench() -> Bench {
    BENCH.with(Clone::clone)
}

#[derive(Clone, Default)]
pub struct Bench(Arc<Mutex<Inner>>);

#[derive(Default)]
struct Inner {
    /// In the order in which they were woken.
    all: VecDeque<Piece>,
    count: usize,
}

struct Piece {
    number: usize,
    name: &'static str,
    /// Not there while it does a step.
    work: Option<Box<dyn Work>>,
    is_awake: bool,
}

impl Hands for Bench {
    fn take(&self, name: &'static str, work: Box<dyn Work>) -> Wake {
        let mut inner = self.0.lock().unwrap();
        inner.count += 1;
        let number = inner.count;
        inner.all.push_back(Piece {
            number,
            name,
            work: Some(work),
            is_awake: true,
        });
        let bench = self.clone();
        Arc::new(move || {
            let mut inner = bench.0.lock().unwrap();
            let mut all = inner.all.iter_mut();
            if let Some(piece) = all.find(|piece| piece.number == number) {
                piece.is_awake = true;
            }
        })
    }
}

impl Bench {
    /// Does a step of the first work that is awake and whose name is wanted. Returns its name.
    pub fn step(&self, is_wanted: impl Fn(&str) -> bool) -> Option<&'static str> {
        let (number, name, mut work) = {
            let mut inner = self.0.lock().unwrap();
            let mut all = inner.all.iter_mut();
            let piece = all.find(|piece| piece.is_awake && is_wanted(piece.name))?;
            piece.is_awake = false;
            (piece.number, piece.name, piece.work.take()?)
        };
        // The work can wake others, or itself.
        let next = work.step();
        let mut inner = self.0.lock().unwrap();
        let at = inner.all.iter().position(|piece| piece.number == number);
        let mut piece = at.and_then(|at| inner.all.remove(at))?;
        if !matches!(next, Next::Done) {
            piece.is_awake |= matches!(next, Next::Again);
            piece.work = Some(work);
            inner.all.push_back(piece);
        }
        Some(name)
    }

    /// What is not at rest.
    pub fn open(&self) -> Vec<&'static str> {
        let inner = self.0.lock().unwrap();
        let awake = inner.all.iter().filter(|piece| piece.is_awake);
        awake.map(|piece| piece.name).collect()
    }
}
