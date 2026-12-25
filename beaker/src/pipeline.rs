//! Runs photos through read, infer and write steps at the same time, in order.

use std::sync::atomic::AtomicBool;

use anyhow::Result;

/// How much to do at once.
#[derive(Debug, Clone, Copy)]
pub struct Workers {
    pub readers: usize,
    pub writers: usize,
}

/// Takes every item through `read` (several at a time), `infer` (one at a time, in order, on the
/// calling thread) and `write` (several at a time), and hands each result to `done` on the calling
/// thread, in the order of `items`. An error in one step skips the later steps of that item only.
/// At most a few items are between the steps, so memory does not grow with the number of items.
/// Setting `cancel` stops it before the next item; items already read are dropped.
pub fn run<I, A, B, C>(
    items: &[I],
    workers: Workers,
    cancel: &AtomicBool,
    read: impl Fn(&I) -> Result<A> + Sync,
    infer: impl FnMut(&I, A) -> Result<B>,
    write: impl Fn(&I, B) -> Result<C> + Sync,
    done: impl FnMut(usize, &I, Result<C>),
) where
    I: Sync,
    A: Send,
    B: Send,
    C: Send,
{
    let _ = (items, workers, cancel, read, infer, write, done);
    todo!()
}
