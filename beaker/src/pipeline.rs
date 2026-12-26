//! Runs photos through read, infer and write steps at the same time, in order.

use std::any::Any;
use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver};
use std::sync::Mutex;
use std::thread;

use anyhow::{anyhow, Result};

/// Enough for ten photos of 45 megapixels.
const MOST_MEMORY: f64 = 1.5e9;

/// What goes through the steps.
pub trait Item: Sync {
    /// About how many bytes of memory it takes.
    fn memory(&self) -> f64;
}

/// How much to do at once.
#[derive(Debug, Clone, Copy)]
pub struct Workers {
    pub readers: usize,
    pub writers: usize,
}

impl Workers {
    /// As many as go well with models that run on this many threads.
    pub fn new(threads: Option<usize>) -> Self {
        let each = (threads.unwrap_or_else(cores) / 3).clamp(1, 4);
        Self {
            readers: each,
            writers: each,
        }
    }
}

pub fn cores() -> usize {
    thread::available_parallelism().map_or(1, usize::from)
}

/// Takes every item through `read` (several at a time), `infer` (one at a time, in order, on the
/// calling thread) and `write` (several at a time), and hands each result to `done` on the calling
/// thread, in the order of `items`. An error or a panic in one step skips the later steps of that
/// item only. At most `readers + writers + 2` items are under way at any time, and none is begun
/// while the others take `MOST_MEMORY`, so memory does not grow with their number or size. Setting
/// `cancel` stops it before the next `infer`: items already inferred are written and handed over,
/// items only read are dropped.
pub fn run<I: Item, A, B, C>(
    items: &[I],
    workers: Workers,
    cancel: &AtomicBool,
    read: impl Fn(&I) -> Result<A> + Sync,
    mut infer: impl FnMut(&I, A) -> Result<B>,
    write: impl Fn(&I, B) -> Result<C> + Sync,
    mut done: impl FnMut(usize, &I, Result<C>),
) where
    A: Send,
    B: Send,
    C: Send,
{
    let readers = workers.readers.max(1);
    let writers = workers.writers.max(1);
    // Enough to keep every thread busy, with one item more waiting for `infer`. This also bounds
    // the channels.
    let most_open = readers + writers + 2;

    // The threads answer every job with exactly one event, so the loop below never waits in vain.
    let (read_jobs, to_read) = channel::<usize>();
    let (write_jobs, to_write) = channel::<(usize, B)>();
    let (events, news) = channel::<(usize, Stage<A, C>)>();
    let (to_read, to_write) = (Mutex::new(to_read), Mutex::new(to_write));

    thread::scope(|scope| {
        for _ in 0..readers.min(items.len()) {
            let events = events.clone();
            scope.spawn(|| {
                let events = events;
                while let Some(index) = next_job(&to_read) {
                    let input = if cancel.load(Ordering::Relaxed) {
                        Err(anyhow!("cancelled"))
                    } else {
                        attempt(|| read(&items[index]))
                    };
                    let _ = events.send((index, Stage::Read(input)));
                }
            });
        }
        for _ in 0..writers.min(items.len()) {
            let events = events.clone();
            scope.spawn(|| {
                let events = events;
                while let Some((index, output)) = next_job(&to_write) {
                    let result = attempt(|| write(&items[index], output));
                    let _ = events.send((index, Stage::Finished(result)));
                }
            });
        }
        drop(events);
        // Moved here so that they close, and the threads end, even when `done` panics.
        let (read_jobs, write_jobs) = (read_jobs, write_jobs);

        let mut open = VecDeque::new(); // items under way, in order
        let mut memory = Vec::new(); // of each item begun so far
        let mut first = 0; // index in `items` of the front of `open`
        let mut turn = 0; // index of the next item for `infer`
        let mut end = items.len();
        let mut woken_by = None;
        while first < end {
            for (index, stage) in woken_by.take().into_iter().chain(news.try_iter()) {
                // An item that `cancel` dropped is no longer open.
                if let Some(open) = open.get_mut(index - first) {
                    *open = stage;
                }
            }
            while let Some(Stage::Finished(result)) =
                open.pop_front_if(|stage| matches!(stage, Stage::Finished(_)))
            {
                done(first, &items[first], result);
                first += 1;
            }
            if cancel.load(Ordering::Relaxed) {
                end = turn;
                open.truncate(end - first);
            }
            while open.len() < most_open.min(end - first)
                && memory[first..].iter().sum::<f64>() < MOST_MEMORY
            {
                let next = first + open.len();
                memory.push(items[next].memory());
                let _ = read_jobs.send(next);
                open.push_back(Stage::Reading);
            }
            if let Some(input) = open.get_mut(turn - first).and_then(Stage::start_writing) {
                match input.and_then(|input| attempt(|| infer(&items[turn], input))) {
                    Ok(output) => drop(write_jobs.send((turn, output))),
                    Err(error) => open[turn - first] = Stage::Finished(Err(error)),
                }
                turn += 1;
            } else if first < end {
                woken_by = Some(news.recv().expect("every job is answered"));
            }
        }
    });
}

/// How far an item is.
enum Stage<A, C> {
    Reading,
    Read(Result<A>),
    Writing,
    Finished(Result<C>),
}

impl<A, C> Stage<A, C> {
    /// Hands out what was read, once.
    fn start_writing(&mut self) -> Option<Result<A>> {
        match std::mem::replace(self, Stage::Writing) {
            Stage::Read(input) => Some(input),
            other => {
                *self = other;
                None
            }
        }
    }
}

/// `None` when there will be no more.
fn next_job<T>(jobs: &Mutex<Receiver<T>>) -> Option<T> {
    jobs.lock().ok()?.recv().ok()
}

/// Turns a panic into an error.
fn attempt<T>(step: impl FnOnce() -> Result<T>) -> Result<T> {
    catch_unwind(AssertUnwindSafe(step))
        .unwrap_or_else(|panic| Err(anyhow!("internal error: {}", panic_message(&*panic))))
}

fn panic_message(panic: &(dyn Any + Send)) -> &str {
    let text = panic.downcast_ref::<&str>().copied();
    text.or_else(|| panic.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("unknown")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::time::{Duration, Instant};

    const WORKERS: Workers = Workers {
        readers: 3,
        writers: 2,
    };

    impl Item for usize {
        fn memory(&self) -> f64 {
            0.0
        }
    }

    #[derive(Clone, Copy)]
    struct Large;

    impl Item for Large {
        fn memory(&self) -> f64 {
            MOST_MEMORY
        }
    }

    /// Runs 0..`count` and returns what `done` saw, with errors as text.
    fn collect<A: Send, B: Send>(
        count: usize,
        workers: Workers,
        read: impl Fn(&usize) -> Result<A> + Sync,
        infer: impl FnMut(&usize, A) -> Result<B>,
        write: impl Fn(&usize, B) -> Result<usize> + Sync,
    ) -> Vec<Result<usize, String>> {
        let items: Vec<usize> = (0..count).collect();
        let mut seen = Vec::new();
        run(
            &items,
            workers,
            &AtomicBool::new(false),
            read,
            infer,
            write,
            |index, item, result| {
                assert_eq!((index, index), (*item, seen.len()));
                seen.push(result.map_err(|error| error.to_string()));
            },
        );
        seen
    }

    fn nap(milliseconds: usize) -> Result<()> {
        thread::sleep(Duration::from_millis(milliseconds as u64));
        Ok(())
    }

    #[test]
    fn results_come_in_order_whatever_the_speed() {
        for (readers, writers) in [(3, 2), (1, 1), (0, 0), (8, 8)] {
            let mut inferred = Vec::new();
            let seen = collect(
                40,
                Workers { readers, writers },
                |&i| nap(i * 7 % 5).map(|()| i),
                |_, i| {
                    inferred.push(i);
                    Ok(i * 10)
                },
                |&i, value| {
                    nap(i * 3 % 4)?;
                    Ok(value)
                },
            );
            assert_eq!(inferred, (0..40).collect::<Vec<_>>());
            assert_eq!(seen, (0..40).map(|i| Ok(i * 10)).collect::<Vec<_>>());
        }
    }

    #[test]
    fn nothing_to_do() {
        assert!(collect(0, WORKERS, |_| Ok(()), |_, _| Ok(()), |_, _| Ok(0)).is_empty());
    }

    #[test]
    fn an_error_or_panic_is_that_items_result_alone() {
        let seen = collect(
            20,
            WORKERS,
            |&i| match i {
                2 => Err(anyhow!("read {i}")),
                3 => panic!("read {i}"),
                _ => Ok(i),
            },
            |_, i| match i {
                5 => Err(anyhow!("infer {i}")),
                6 => panic!("infer {i}"),
                _ => Ok(i),
            },
            |_, i| match i {
                8 => Err(anyhow!("write {i}")),
                9 => panic!("write"),
                _ => Ok(i),
            },
        );
        for (i, result) in seen.iter().enumerate() {
            let expected = match i {
                2 => Err("read 2"),
                3 => Err("internal error: read 3"),
                5 => Err("infer 5"),
                6 => Err("internal error: infer 6"),
                8 => Err("write 8"),
                9 => Err("internal error: write"),
                _ => Ok(i),
            };
            assert_eq!(result.clone(), expected.map_err(String::from));
        }
        assert_eq!(seen.len(), 20);
    }

    /// Counts how many copies are alive, and the most there ever were.
    struct Counted<'a>(&'a AtomicUsize);

    impl<'a> Counted<'a> {
        fn new(alive: &'a AtomicUsize, most: &AtomicUsize) -> Self {
            let now = alive.fetch_add(1, Ordering::SeqCst) + 1;
            most.fetch_max(now, Ordering::SeqCst);
            Counted(alive)
        }
    }

    impl Drop for Counted<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn few_items_are_in_memory_whichever_step_is_slow() {
        for slow in ["first read", "infer", "write"] {
            let (alive, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
            let seen = collect(
                60,
                WORKERS,
                |&i| {
                    nap(if slow == "first read" && i == 0 {
                        60
                    } else {
                        0
                    })?;
                    Ok(Counted::new(&alive, &most))
                },
                |_, input| {
                    nap(if slow == "infer" { 1 } else { 0 })?;
                    Ok(input)
                },
                |&i, input| {
                    nap(if slow == "write" { 2 } else { 0 })?;
                    drop(input);
                    Ok(i)
                },
            );
            assert_eq!(seen.len(), 60);
            assert_eq!(alive.load(Ordering::SeqCst), 0);
            let most = most.load(Ordering::SeqCst);
            assert!(most <= 7, "{most} items alive with a slow {slow}");
        }
    }

    #[test]
    fn large_items_are_in_memory_one_at_a_time() {
        let (alive, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let mut finished = 0;
        run(
            &[Large; 20],
            WORKERS,
            &AtomicBool::new(false),
            |_| Ok(Counted::new(&alive, &most)),
            |_, input| Ok(input),
            |_, input| {
                drop(input);
                Ok(())
            },
            |_, _, _| finished += 1,
        );
        assert_eq!((finished, most.load(Ordering::SeqCst)), (20, 1));
    }

    #[test]
    fn cancelling_finishes_what_was_inferred_and_drops_the_rest() {
        let items: Vec<usize> = (0..1000).collect();
        let cancel = AtomicBool::new(false);
        let (alive, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let written = AtomicUsize::new(0);
        let mut handed_over = Vec::new();
        run(
            &items,
            WORKERS,
            &cancel,
            |_| Ok(Counted::new(&alive, &most)),
            |&i, input| {
                cancel.store(i == 10, Ordering::Relaxed);
                Ok(input)
            },
            |_, _| {
                nap(1)?;
                written.fetch_add(1, Ordering::SeqCst);
                Ok(())
            },
            |index, _, result| handed_over.push((index, result.is_ok())),
        );
        assert_eq!(handed_over, (0..=10).map(|i| (i, true)).collect::<Vec<_>>());
        assert_eq!(written.load(Ordering::SeqCst), 11);
        assert_eq!(alive.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn cancelling_from_outside_ends_a_run_that_waits_for_reads() {
        let cancel = AtomicBool::new(false);
        let mut finished = 0;
        thread::scope(|scope| {
            scope.spawn(|| {
                thread::sleep(Duration::from_millis(30));
                cancel.store(true, Ordering::Relaxed);
            });
            let read = |_: &usize| nap(20);
            let items: Vec<usize> = (0..10_000).collect();
            run(
                &items,
                WORKERS,
                &cancel,
                read,
                |_, ()| Ok(()),
                |_, ()| Ok(()),
                |_, _, _| finished += 1,
            );
        });
        assert!(finished < 100, "{finished}");
    }

    #[test]
    fn steps_overlap() {
        let (read, inferred) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let add = |count: &AtomicUsize| count.fetch_add(1, Ordering::SeqCst);
        // Each step waits until the step before it is at work on the next item.
        let wait_for_two = |count: &AtomicUsize| {
            let start = Instant::now();
            while count.load(Ordering::SeqCst) < 2 {
                anyhow::ensure!(start.elapsed() < Duration::from_secs(10), "no overlap");
                thread::yield_now();
            }
            Ok(())
        };
        let seen = collect(
            2,
            WORKERS,
            |_| {
                add(&read);
                Ok(())
            },
            |_, ()| {
                add(&inferred);
                wait_for_two(&read)
            },
            |&i, ()| wait_for_two(&inferred).map(|()| i),
        );
        assert_eq!(seen, [Ok(0), Ok(1)]);
    }

    #[test]
    fn results_are_handed_over_while_infer_is_busy() {
        let inferred = AtomicUsize::new(0);
        let mut first_seen_after = None;
        run(
            &[0; 10],
            WORKERS,
            &AtomicBool::new(false),
            |_| Ok(()),
            |_, ()| {
                nap(10)?;
                inferred.fetch_add(1, Ordering::SeqCst);
                Ok(())
            },
            |_, ()| Ok(()),
            |index, _, _| {
                if index == 0 {
                    first_seen_after = Some(inferred.load(Ordering::SeqCst));
                }
            },
        );
        let after = first_seen_after.unwrap();
        assert!(after <= 5, "after {after} items");
    }

    #[test]
    fn a_panic_in_done_reaches_the_caller_and_leaves_no_thread_waiting() {
        let items = [0; 50];
        let caught = catch_unwind(AssertUnwindSafe(|| {
            run(
                &items,
                WORKERS,
                &AtomicBool::new(false),
                |_| Ok(()),
                |_, ()| Ok(()),
                |_, ()| Ok(()),
                |index, _, _| assert!(index < 5, "stop"),
            )
        }));
        assert_eq!(panic_message(&*caught.unwrap_err()), "stop");
    }
}
