//! Runs photos through read, infer and write steps at the same time, in order.

use std::any::Any;
use std::collections::VecDeque;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex, Weak};
use std::thread;

use anyhow::{anyhow, Result};

use crate::watch::{Event, Step, Watch, WAKE};

/// Enough for ten photos of 45 megapixels.
const MOST_MEMORY: f64 = 1.5e9;

/// What goes through the steps.
pub trait Item: Send + 'static {
    /// About how many bytes of memory it takes.
    fn memory(&self) -> Result<f64>;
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
/// calling thread) and `write` (several at a time), and hands each to `done` on the calling thread, in
/// order, with its number and its result. An error or a panic in one step skips the later steps of that
/// item only.
///
/// `items` has a thread of its own, so results do not wait for an item that is long in coming, as from a
/// pipe. At most `readers + writers + 2` items are under way at any time, and none is begun while the
/// others take `MOST_MEMORY`, so together they take no more than that and one item.
///
/// Told to stop, it does so before the next `infer`: items already inferred are written and handed over,
/// items only read are dropped, and nobody waits for `items`.
pub fn run<I: Item, A, B, C>(
    items: impl Iterator<Item = I> + Send + 'static,
    workers: Workers,
    watch: &Watch,
    read: impl Fn(&I) -> Result<A> + Sync,
    mut infer: impl FnMut(&I, A) -> Result<B>,
    write: impl Fn(&I, B) -> Result<C> + Sync,
    mut done: impl FnMut(usize, I, Result<C>),
) where
    A: Send + 'static,
    B: Send,
    C: Send + 'static,
{
    let readers = workers.readers.max(1);
    let writers = workers.writers.max(1);
    // Enough to keep every thread busy, with one item more waiting for `infer`. This also bounds
    // the channels.
    let most_open = readers + writers + 2;

    let (room, freed) = channel();
    let (read_jobs, to_read) = channel::<(usize, I)>();
    let (write_jobs, to_write) = channel::<(usize, I, B)>();
    let (events, news) = channel::<News<I, A, C>>();
    let (to_read, to_write) = (Mutex::new(to_read), Mutex::new(to_write));
    let tell = |index, step| watch.tell(Event::Photo { index, step });

    // It is not in the scope below and has only a weak handle to the readers, because nobody is to wait
    // for an item that may never come.
    let read_jobs = Arc::new(read_jobs);
    thread::spawn({
        let (events, read_jobs) = (events.clone(), Arc::downgrade(&read_jobs));
        move || {
            let feed = || feed(items, most_open, &freed, &read_jobs);
            let _ = events.send(News::End(catch_unwind(AssertUnwindSafe(feed))));
        }
    });
    thread::scope(|scope| {
        for _ in 0..readers {
            let events = events.clone();
            scope.spawn(|| {
                let events = events;
                while let Some((index, item)) = next_job(&to_read) {
                    let input = watch.check().and_then(|()| {
                        attempt(|| {
                            tell(index, Step::Reading);
                            read(&item)
                        })
                    });
                    let _ = events.send(News::Stage(index, Stage::Read(item, input)));
                }
            });
        }
        for _ in 0..writers {
            let events = events.clone();
            scope.spawn(|| {
                let events = events;
                while let Some((index, item, output)) = next_job(&to_write) {
                    let result = attempt(|| {
                        tell(index, Step::Saving);
                        write(&item, output)
                    });
                    let _ = events.send(News::Stage(index, Stage::Finished(item, result)));
                }
            });
        }
        // Moved here so that they close, and the threads end, even when `done` panics.
        let (_read_jobs, write_jobs, room) = (read_jobs, write_jobs, room);

        let mut open = VecDeque::new(); // items under way of which there was news, in order
        let mut first = 0; // number of the front of `open`
        let mut turn = 0; // number of the next item for `infer`
        let mut end = None; // how many items there are, once that is known
        let mut woken_by = None;
        while end.is_none_or(|end| first < end) {
            for news in woken_by.take().into_iter().chain(news.try_iter()) {
                match news {
                    News::End(Ok(items)) => end = end.or(Some(items)),
                    News::End(Err(panic)) => resume_unwind(panic),
                    // Those after the end were dropped.
                    News::Stage(index, stage) if end.is_none_or(|end| index < end) => {
                        let place = index - first;
                        open.resize_with(open.len().max(place + 1), || Stage::Busy);
                        open[place] = stage;
                    }
                    News::Stage(..) => {}
                }
            }
            while let Some(Stage::Finished(item, result)) =
                open.pop_front_if(|stage| matches!(stage, Stage::Finished(..)))
            {
                let step = match result {
                    Ok(_) => Step::Done,
                    Err(_) => Step::Failed,
                };
                done(first, item, result);
                tell(first, step);
                let _ = room.send(());
                first += 1;
            }
            if watch.is_stopped() {
                end = Some(turn);
                open.truncate(turn - first);
            }
            let next = open.get_mut(turn - first);
            if let Some((item, input)) = next.and_then(Stage::take_input) {
                let output = input.and_then(|input| {
                    tell(turn, Step::Looking);
                    attempt(|| infer(&item, input))
                });
                match output {
                    Ok(output) => drop(write_jobs.send((turn, item, output))),
                    Err(error) => open[turn - first] = Stage::Finished(item, Err(error)),
                }
                turn += 1;
            } else if end.is_none_or(|end| first < end) {
                woken_by = news.recv_timeout(WAKE).ok();
            }
        }
    });
}

/// Gives the items to the readers, each when the bounds allow it, and returns how many there were.
fn feed<I: Item>(
    items: impl Iterator<Item = I>,
    most_open: usize,
    freed: &Receiver<()>,
    read_jobs: &Weak<Sender<(usize, I)>>,
) -> usize {
    let mut memory = VecDeque::new(); // of the items under way, in order
    let mut count = 0;
    for item in items {
        // What is wrong with the item is for `read` to say.
        memory.push_back(attempt(|| item.memory()).unwrap_or(0.0));
        match read_jobs.upgrade() {
            Some(read_jobs) => drop(read_jobs.send((count, item))),
            None => return count, // The run is over.
        }
        count += 1;
        while memory.len() == most_open || memory.iter().sum::<f64>() >= MOST_MEMORY {
            if freed.recv().is_err() {
                return count;
            }
            memory.pop_front();
        }
    }
    count
}

/// What the threads tell the calling one.
enum News<I, A, C> {
    /// How many items there were, or why their source broke.
    End(thread::Result<usize>),
    Stage(usize, Stage<I, A, C>),
}

/// How far an item is.
enum Stage<I, A, C> {
    /// A thread has it.
    Busy,
    Read(I, Result<A>),
    Finished(I, Result<C>),
}

impl<I, A, C> Stage<I, A, C> {
    /// Hands out what was read, once.
    fn take_input(&mut self) -> Option<(I, Result<A>)> {
        match std::mem::replace(self, Stage::Busy) {
            Stage::Read(item, input) => Some((item, input)),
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
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    const WORKERS: Workers = Workers {
        readers: 3,
        writers: 2,
    };

    impl Item for usize {
        fn memory(&self) -> Result<f64> {
            Ok(0.0)
        }
    }

    struct Large;

    impl Item for Large {
        fn memory(&self) -> Result<f64> {
            Ok(MOST_MEMORY)
        }
    }

    /// Runs 0..`count` and returns what `done` saw, with errors as text.
    fn collect<A: Send + 'static, B: Send>(
        count: usize,
        workers: Workers,
        read: impl Fn(&usize) -> Result<A> + Sync,
        infer: impl FnMut(&usize, A) -> Result<B>,
        write: impl Fn(&usize, B) -> Result<usize> + Sync,
    ) -> Vec<Result<usize, String>> {
        let mut seen = Vec::new();
        run(
            0..count,
            workers,
            &Watch::default(),
            read,
            infer,
            write,
            |index, item, result| {
                assert_eq!((index, index), (item, seen.len()));
                seen.push(result.map_err(|error| error.to_string()));
            },
        );
        seen
    }

    fn stopped_by(stop: &AtomicBool) -> Watch<'_> {
        Watch {
            stop,
            ..Watch::default()
        }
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

    fn counter() -> &'static AtomicUsize {
        Box::leak(Box::default())
    }

    /// Counts how many copies are alive, and the most there ever were.
    struct Counted(&'static AtomicUsize);

    impl Counted {
        fn new(alive: &'static AtomicUsize, most: &AtomicUsize) -> Self {
            let now = alive.fetch_add(1, Ordering::SeqCst) + 1;
            most.fetch_max(now, Ordering::SeqCst);
            Counted(alive)
        }
    }

    impl Drop for Counted {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn few_items_are_in_memory_whichever_step_is_slow() {
        for slow in ["first read", "infer", "write"] {
            let (alive, most) = (counter(), counter());
            let seen = collect(
                60,
                WORKERS,
                |&i| {
                    nap(if slow == "first read" && i == 0 {
                        60
                    } else {
                        0
                    })?;
                    Ok(Counted::new(alive, most))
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
        let (alive, most) = (counter(), counter());
        let mut finished = 0;
        run(
            (0..20).map(|_| Large),
            WORKERS,
            &Watch::default(),
            |_| Ok(Counted::new(alive, most)),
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
    fn stopping_finishes_what_was_inferred_and_drops_the_rest() {
        let stop = AtomicBool::new(false);
        let (alive, most) = (counter(), counter());
        let written = AtomicUsize::new(0);
        let mut handed_over = Vec::new();
        run(
            0..1000,
            WORKERS,
            &stopped_by(&stop),
            |_| Ok(Counted::new(alive, most)),
            |&i, input| {
                stop.store(i == 10, Ordering::Relaxed);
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

    /// Hands over what `items` gives until it is stopped after `milliseconds`, and returns how much.
    fn stopped_after(
        milliseconds: usize,
        items: impl Iterator<Item = usize> + Send + 'static,
    ) -> usize {
        let stop = AtomicBool::new(false);
        let mut finished = 0;
        thread::scope(|scope| {
            scope.spawn(|| {
                nap(milliseconds).unwrap();
                stop.store(true, Ordering::Relaxed);
            });
            run(
                items,
                WORKERS,
                &stopped_by(&stop),
                |_| nap(20),
                |_, ()| Ok(()),
                |_, ()| Ok(()),
                |_, _, _| finished += 1,
            );
        });
        finished
    }

    #[test]
    fn stopping_from_outside_ends_a_run_that_waits_for_reads() {
        let finished = stopped_after(30, 0..10_000);
        assert!(finished < 100, "{finished}");
    }

    #[test]
    fn a_silent_source_holds_up_neither_results_nor_the_end() {
        let (silent, silence) = channel();
        let items = (0..5).chain(std::iter::from_fn(move || silence.recv().ok()));
        let start = Instant::now();
        assert_eq!(stopped_after(500, items), 5);
        assert!(start.elapsed() < Duration::from_secs(10));
        drop(silent);
    }

    #[test]
    fn no_more_is_asked_of_an_endless_source_than_is_needed() {
        let pulled = counter();
        let items = (0..).inspect(move |_| {
            pulled.fetch_add(1, Ordering::SeqCst);
        });
        let finished = stopped_after(200, items);
        let pulled = pulled.load(Ordering::SeqCst);
        assert!(pulled <= finished + 8, "{pulled} for {finished}");
    }

    #[test]
    fn nothing_is_asked_of_the_source_once_the_run_is_over() {
        let pulled = counter();
        let items = (0..).inspect(move |_| {
            pulled.fetch_add(1, Ordering::SeqCst);
            nap(50).unwrap();
        });
        stopped_after(20, items);
        let before = pulled.load(Ordering::SeqCst);
        nap(300).unwrap();
        let after = pulled.load(Ordering::SeqCst);
        assert!(after <= before + 1, "{before}, then {after}");
    }

    #[test]
    fn a_panic_of_the_source_reaches_the_caller() {
        let items = (0..5).inspect(|&i| assert!(i < 3, "broken"));
        let caught = catch_unwind(AssertUnwindSafe(|| {
            run(
                items,
                WORKERS,
                &Watch::default(),
                |_| Ok(()),
                |_, ()| Ok(()),
                |_, ()| Ok(()),
                |_, _, _| (),
            )
        }));
        assert_eq!(panic_message(&*caught.unwrap_err()), "broken");
    }

    #[test]
    fn each_step_of_an_item_is_told() {
        use Step::*;
        let told = Mutex::new(vec![vec![]; 3]);
        run(
            0..3,
            WORKERS,
            &Watch {
                tell: &|event| {
                    if let Event::Photo { index, step } = event {
                        told.lock().unwrap()[index].push(step);
                    }
                },
                ..Watch::default()
            },
            |&i| if i == 1 { Err(anyhow!("no")) } else { Ok(()) },
            |&i, ()| if i == 2 { Err(anyhow!("no")) } else { Ok(()) },
            |_, ()| Ok(()),
            |_, _, _| (),
        );
        let steps = [
            vec![Reading, Looking, Saving, Done],
            vec![Reading, Failed],
            vec![Reading, Looking, Failed],
        ];
        assert_eq!(told.into_inner().unwrap(), steps);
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
            0..10,
            WORKERS,
            &Watch::default(),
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
        let caught = catch_unwind(AssertUnwindSafe(|| {
            run(
                0..50,
                WORKERS,
                &Watch::default(),
                |_| Ok(()),
                |_, ()| Ok(()),
                |_, ()| Ok(()),
                |index, _, _| assert!(index < 5, "stop"),
            )
        }));
        assert_eq!(panic_message(&*caught.unwrap_err()), "stop");
    }
}
