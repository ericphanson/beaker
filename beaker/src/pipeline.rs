//! Takes photos through a command, several at the same time, and hands over the results in order.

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
    fn memory(&self) -> Result<f64>;
}

/// Takes every item through `read` and `finish`, on `workers` threads that each see an item through, and
/// hands each result to `done` on the calling thread, in the order of `items`. An error or a panic is the
/// result of that item only. At most `workers` items are in memory between the two steps, and none is
/// begun while the others take `MOST_MEMORY`, so together they take no more than that and one item. At most
/// twice as many results as `workers` wait for that of an earlier item. Setting `cancel` drops the items
/// that have not got to `finish`; `done` still gets the others.
pub fn run<I: Item, A, B>(
    items: &[I],
    workers: usize,
    cancel: &AtomicBool,
    read: impl Fn(&I) -> Result<A> + Sync,
    finish: impl Fn(&I, A) -> Result<B> + Sync,
    mut done: impl FnMut(usize, &I, Result<B>),
) where
    B: Send,
{
    let workers = workers.max(1);
    let most_open = 2 * workers;
    let handle = |item| {
        let is_cancelled = || cancel.load(Ordering::Relaxed);
        if is_cancelled() {
            return None;
        }
        let input = attempt(|| read(item));
        (!is_cancelled()).then(|| input.and_then(|input| attempt(|| finish(item, input))))
    };
    let in_memory = |open: &VecDeque<(f64, Option<_>)>| -> f64 {
        let under_way = open.iter().filter(|(_, result)| result.is_none());
        under_way.map(|(memory, _)| memory).sum()
    };
    // Every job is answered with exactly one event, so the loop below never waits in vain.
    let (jobs, to_do) = channel::<usize>();
    let (events, news) = channel();
    let to_do = Mutex::new(to_do);

    thread::scope(|scope| {
        for _ in 0..workers.min(items.len()) {
            let events = events.clone();
            scope.spawn(|| {
                let events = events;
                while let Some(index) = next_job(&to_do) {
                    let _ = events.send((index, handle(&items[index])));
                }
            });
        }
        drop(events);
        // Moved here so that it closes, and the threads end, even when `done` panics.
        let jobs = jobs;

        let mut open = VecDeque::new(); // items under way, in order: their memory, and what came of them
        let mut first = 0; // index in `items` of the front of `open`
        while first < items.len() {
            while open.len() < most_open.min(items.len() - first) && in_memory(&open) < MOST_MEMORY
            {
                let next = first + open.len();
                // What is wrong with the item is for `read` to say.
                let memory = attempt(|| items[next].memory()).unwrap_or(0.0);
                let _ = jobs.send(next);
                open.push_back((memory, None));
            }
            let (index, result) = news.recv().expect("every job is answered");
            open[index - first].1 = Some(result);
            while let Some((_, Some(result))) = open.pop_front_if(|(_, result)| result.is_some()) {
                if let Some(result) = result {
                    done(first, &items[first], result);
                }
                first += 1;
            }
        }
    });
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

    const WORKERS: usize = 4;

    impl Item for usize {
        fn memory(&self) -> Result<f64> {
            Ok(0.0)
        }
    }

    #[derive(Clone, Copy)]
    struct Large;

    impl Item for Large {
        fn memory(&self) -> Result<f64> {
            Ok(MOST_MEMORY)
        }
    }

    /// Runs 0..`count` and returns what `done` saw, with errors as text.
    fn collect<A>(
        count: usize,
        workers: usize,
        read: impl Fn(&usize) -> Result<A> + Sync,
        finish: impl Fn(&usize, A) -> Result<usize> + Sync,
    ) -> Vec<Result<usize, String>> {
        let items: Vec<usize> = (0..count).collect();
        let mut seen = Vec::new();
        run(
            &items,
            workers,
            &AtomicBool::new(false),
            read,
            finish,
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
        for slow in ["first read", "finish"] {
            let (alive, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
            let started = AtomicUsize::new(0);
            let seen = collect(
                60,
                WORKERS,
                |&i| {
                    started.fetch_add(1, Ordering::SeqCst);
                    if slow == "first read" && i == 0 {
                        nap(60)?;
                        // The results of the others wait for this one
                        assert!(started.load(Ordering::SeqCst) <= 2 * WORKERS);
                    }
                    Ok(Counted::new(&alive, &most))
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
        let (alive, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let mut finished = 0;
        run(
            &[Large; 20],
            WORKERS,
            &AtomicBool::new(false),
            |_| Ok(Counted::new(&alive, &most)),
            |_, input| {
                drop(input);
                Ok(())
            },
            |_, _, _| finished += 1,
        );
        assert_eq!((finished, most.load(Ordering::SeqCst)), (20, 1));
    }

    #[test]
    fn cancelling_hands_over_what_was_begun_and_drops_the_rest() {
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
            |&i, _| {
                if i == 10 {
                    cancel.store(true, Ordering::Relaxed);
                }
                nap(1)?;
                written.fetch_add(1, Ordering::SeqCst);
                Ok(())
            },
            |index, _, result| handed_over.push((index, result.is_ok())),
        );
        assert!(handed_over.is_sorted() && handed_over.contains(&(10, true)));
        assert_eq!(written.load(Ordering::SeqCst), handed_over.len());
        assert!(handed_over.len() <= 10 + WORKERS, "{handed_over:?}");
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
                |_, _, _| finished += 1,
            );
        });
        assert!(finished < 100, "{finished}");
    }

    #[test]
    fn items_overlap() {
        let (read, finished) = (AtomicUsize::new(0), AtomicUsize::new(0));
        // Each step waits until the other item is there too.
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
            &[0; 100],
            WORKERS,
            &AtomicBool::new(false),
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
        let items = [0; 50];
        let caught = catch_unwind(AssertUnwindSafe(|| {
            run(
                &items,
                WORKERS,
                &AtomicBool::new(false),
                |_| Ok(()),
                |_, ()| Ok(()),
                |index, _, _| assert!(index < 5, "stop"),
            )
        }));
        assert_eq!(panic_message(&*caught.unwrap_err()), "stop");
    }
}
