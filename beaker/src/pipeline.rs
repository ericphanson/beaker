//! Processing several photos in parallel, and returning the results in order.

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

/// An item to process, such as a photo.
pub trait Item: Send + 'static {
    /// Approximate memory use in bytes.
    fn memory(&self) -> Result<f64>;
}

/// The number of photos to process in parallel, given the number of threads for the models. Using more than 8 only
/// increases the memory use, see evaluation/speed/RESULTS.md.
pub fn workers(threads: Option<usize>) -> usize {
    threads.unwrap_or_else(cores).clamp(2, 8)
}

pub fn cores() -> usize {
    thread::available_parallelism().map_or(1, usize::from)
}

/// Runs `read` and `finish` for every item on `workers` threads, and calls `done` on the calling thread with the index
/// and the result of each item, in the original order. If an item fails or panics, this only affects its own result.
///
/// `items` is read on a separate thread, so that finished results do not have to wait for an iterator that blocks, for
/// example on a pipe. At most `2 * workers` items are in progress at any time, and at most `workers` of them are in
/// memory. No new item is started while the others use more than `MOST_MEMORY`, so together they use at most that much
/// plus one item. This does not include additional memory that `finish` needs, such as a mask, for up to `workers` items
/// at once.
///
/// If `watch` stops the run, items that have not reached `finish` yet are dropped, and the others are completed. These
/// are at most `workers` items. The function does not wait for `items` in that case.
pub fn run<I: Item, A, B>(
    items: impl Iterator<Item = I> + Send + 'static,
    workers: usize,
    watch: &Watch,
    read: impl Fn(&I) -> Result<A> + Sync,
    finish: impl Fn(&I, A) -> Result<B> + Sync,
    mut done: impl FnMut(usize, I, Result<B>),
) where
    B: Send + 'static,
{
    let workers = workers.max(1);
    // Results that are waiting for an earlier item do not occupy a thread.
    let most_open = 2 * workers;
    let tell = |index, step| watch.tell(Event::Photo { index, step });
    let handle = |index, item: &I| {
        watch.check().ok()?;
        let input = attempt(|| {
            tell(index, Step::Reading);
            read(item)
        });
        watch.check().ok()?;
        Some(input.and_then(|input| {
            attempt(|| {
                tell(index, Step::Looking);
                finish(item, input)
            })
        }))
    };

    let (room, freed) = channel();
    let (jobs, to_do) = channel::<(usize, I)>();
    let (events, news) = channel::<News<I, B>>();
    let to_do = Mutex::new(to_do);

    // This thread is not part of the scope below and only has a weak reference to the queue, so that the function does
    // not wait for an item that may never arrive.
    let jobs = Arc::new(jobs);
    thread::spawn({
        let (events, jobs) = (events.clone(), Arc::downgrade(&jobs));
        move || {
            let feed = || feed(items, most_open, &freed, &jobs);
            let _ = events.send(News::End(catch_unwind(AssertUnwindSafe(feed))));
        }
    });
    thread::scope(|scope| {
        for _ in 0..workers {
            let events = events.clone();
            scope.spawn(|| {
                let events = events;
                while let Some((index, item)) = next_job(&to_do) {
                    let result = handle(index, &item);
                    let _ = events.send(News::Item(index, result.map(|result| (item, result))));
                }
                let _ = events.send(News::Idle);
            });
        }
        // Moved into the scope so that the channels are closed and the threads exit even if `done` panics.
        let (mut jobs, room) = (Some(jobs), room);

        let mut open = VecDeque::new(); // results of the items in progress, in order
        let mut first = 0; // index of the front of `open`
        let mut end = None; // total number of items, once it is known
        let mut idle = 0; // number of threads that are finished
        while end.is_none_or(|end| first < end) && idle < workers {
            match news.recv_timeout(WAKE) {
                Ok(News::End(Ok(items))) => end = Some(items),
                Ok(News::End(Err(panic))) => resume_unwind(panic),
                Ok(News::Item(index, result)) => {
                    let place = index - first;
                    open.resize_with(open.len().max(place + 1), || None);
                    open[place] = Some(result);
                }
                Ok(News::Idle) => idle += 1,
                Err(_) => {}
            }
            while let Some(Some(result)) = open.pop_front_if(|result| result.is_some()) {
                if let Some((item, result)) = result {
                    let step = match result {
                        Ok(_) => Step::Done,
                        Err(_) => Step::Failed,
                    };
                    done(first, item, result);
                    tell(first, step);
                    // Dropped items do not free a slot, because no more items should be started.
                    let _ = room.send(());
                }
                first += 1;
            }
            if watch.is_stopped() {
                // The threads finish the items they have already received, and then exit.
                jobs = None;
            }
        }
        drop(jobs);
    });
}

/// Sends the items to the workers as soon as the limits allow it, and returns the number of items.
fn feed<I: Item>(
    items: impl Iterator<Item = I>,
    most_open: usize,
    freed: &Receiver<()>,
    jobs: &Weak<Sender<(usize, I)>>,
) -> usize {
    let mut memory = VecDeque::new(); // memory use of the items in progress, in order
    let mut count = 0;
    for item in items {
        // If this fails, `read` will report the error.
        memory.push_back(attempt(|| item.memory()).unwrap_or(0.0));
        match jobs.upgrade() {
            Some(jobs) => drop(jobs.send((count, item))),
            None => return count, // The run has ended.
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

/// Messages from the worker threads to the calling thread.
enum News<I, B> {
    /// The total number of items, or the panic of their iterator.
    End(thread::Result<usize>),
    /// The result of an item. `None` if it was dropped.
    Item(usize, Option<(I, Result<B>)>),
    /// A thread has finished.
    Idle,
}

/// The next job. `None` if there are no more jobs.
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

    const WORKERS: usize = 4;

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

    /// Runs the items 0..`count` and returns the arguments of `done`, with errors as text.
    fn collect<A>(
        count: usize,
        workers: usize,
        read: impl Fn(&usize) -> Result<A> + Sync,
        finish: impl Fn(&usize, A) -> Result<usize> + Sync,
    ) -> Vec<Result<usize, String>> {
        let mut seen = Vec::new();
        run(
            0..count,
            workers,
            &Watch::default(),
            read,
            finish,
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
        for workers in [0, 1, 3, 8] {
            let seen = collect(
                40,
                workers,
                |&i| nap(i * 7 % 5).map(|()| i),
                |&i, value| nap(i * 3 % 4).map(|()| value * 10),
            );
            assert_eq!(seen, (0..40).map(|i| Ok(i * 10)).collect::<Vec<_>>());
        }
    }

    #[test]
    fn nothing_to_do() {
        assert!(collect(0, WORKERS, |_| Ok(()), |_, ()| Ok(0)).is_empty());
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
                8 => Err(anyhow!("finish {i}")),
                9 => panic!("finish"),
                _ => Ok(i),
            },
        );
        for (i, result) in seen.iter().enumerate() {
            let expected = match i {
                2 => Err("read 2"),
                3 => Err("internal error: read 3"),
                8 => Err("finish 8"),
                9 => Err("internal error: finish"),
                _ => Ok(i),
            };
            assert_eq!(result.clone(), expected.map_err(String::from));
        }
        assert_eq!(seen.len(), 20);
    }

    fn counter() -> &'static AtomicUsize {
        Box::leak(Box::default())
    }

    /// Counts the number of live instances, and its maximum.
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
        for slow in ["first read", "finish"] {
            let (alive, most) = (counter(), counter());
            let started = AtomicUsize::new(0);
            let seen = collect(
                60,
                WORKERS,
                |&i| {
                    started.fetch_add(1, Ordering::SeqCst);
                    if slow == "first read" && i == 0 {
                        nap(60)?;
                        // The results of the other items wait for this one.
                        assert!(started.load(Ordering::SeqCst) <= 2 * WORKERS);
                    }
                    Ok(Counted::new(alive, most))
                },
                |&i, input| {
                    nap(if slow == "finish" { 2 } else { 0 })?;
                    drop(input);
                    Ok(i)
                },
            );
            assert!(seen.iter().all(Result::is_ok), "{seen:?}");
            assert_eq!((seen.len(), alive.load(Ordering::SeqCst)), (60, 0));
            let most = most.load(Ordering::SeqCst);
            assert!(most <= WORKERS, "{most} items alive with a slow {slow}");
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
            |_, input| {
                drop(input);
                Ok(())
            },
            |_, _, _| finished += 1,
        );
        assert_eq!((finished, most.load(Ordering::SeqCst)), (20, 1));
    }

    #[test]
    fn stopping_hands_over_what_was_begun_and_drops_the_rest() {
        let stop = AtomicBool::new(false);
        let (alive, most) = (counter(), counter());
        let written = AtomicUsize::new(0);
        let mut handed_over = Vec::new();
        run(
            0..1000,
            WORKERS,
            &stopped_by(&stop),
            |_| Ok(Counted::new(alive, most)),
            |&i, _| {
                if i == 10 {
                    stop.store(true, Ordering::Relaxed);
                }
                nap(1)?;
                written.fetch_add(1, Ordering::SeqCst);
                Ok(())
            },
            |index, _, result| handed_over.push((index, result.is_ok())),
        );
        assert!(handed_over.is_sorted() && handed_over.contains(&(10, true)));
        assert_eq!(written.load(Ordering::SeqCst), handed_over.len());
        assert!(handed_over.len() <= 10 + 2 * WORKERS, "{handed_over:?}");
        assert_eq!(alive.load(Ordering::SeqCst), 0);
    }

    /// Processes `items` until the run is stopped after `milliseconds`, and returns the number of results.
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
            |_, _, _| (),
        );
        let steps = [
            vec![Reading, Looking, Done],
            vec![Reading, Failed],
            vec![Reading, Looking, Failed],
        ];
        assert_eq!(told.into_inner().unwrap(), steps);
    }

    #[test]
    fn items_overlap() {
        let (read, finished) = (AtomicUsize::new(0), AtomicUsize::new(0));
        // Each step waits until the other item has also reached it.
        let wait_for_two = |count: &AtomicUsize| {
            count.fetch_add(1, Ordering::SeqCst);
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
            |_| wait_for_two(&read),
            |&i, ()| wait_for_two(&finished).map(|()| i),
        );
        assert_eq!(seen, [Ok(0), Ok(1)]);
    }

    #[test]
    fn results_are_handed_over_while_others_are_under_way() {
        let read = AtomicUsize::new(0);
        let mut first_seen_after = None;
        run(
            0..100,
            WORKERS,
            &Watch::default(),
            |_| {
                read.fetch_add(1, Ordering::SeqCst);
                nap(5)
            },
            |_, ()| Ok(()),
            |index, _, _| {
                if index == 0 {
                    first_seen_after = Some(read.load(Ordering::SeqCst));
                }
            },
        );
        let after = first_seen_after.unwrap();
        assert!(after <= 2 * WORKERS, "after {after} items");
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
                |index, _, _| assert!(index < 5, "stop"),
            )
        }));
        assert_eq!(panic_message(&*caught.unwrap_err()), "stop");
    }
}
