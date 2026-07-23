//! A persistent worker pool for static-partition parallel passes ([`Table::get_all`],
//! [`Table::encircle`], [`Table::encircle_floor`]).
//!
//! The reduce is **schedule-free** — `Web.preduceAt_schedule_free` proves the answer is invariant
//! under any bijection relabeling which unit handles which task — so an equal partition needs no
//! work-stealing scheduler. The pool's only job is to *amortize thread creation*: `std::thread::scope`
//! spawns and joins fresh OS threads on every call (the measured ~4× CPU burn vs a warm pool), so we
//! park a fixed set of workers once and hand them a batch of task indices per dispatch.
//!
//! [`Pool::dispatch`] runs `f(i)` for every `i in 0..tasks` across the workers **and the calling
//! thread**, and blocks until all complete. That barrier is what makes the lifetime erasure sound:
//! `f` and everything it borrows are alive for the whole call, so a worker holding a lifetime-erased
//! pointer to `f` never outlives it. An atomic-free-of-the-hot-path task counter (claimed under the
//! batch mutex, but tasks run with the lock released) self-balances uneven task cost — a fast worker
//! simply claims the next index.
//!
//! [`Table::get_each`] is the single-core pipeline and does NOT use this pool (it already wins by
//! spawning nothing); the pool is only for the multi-core faces.
//!
//! **Panic safety.** A task panic is caught at the task boundary, stashed, and re-raised out of
//! [`Pool::dispatch`] only after the barrier — never unwound through a worker or the dispatcher while
//! the batch is live. So a panicking task can neither deadlock the barrier (a worker that unwound
//! past `done += 1` would leave `done < tasks` forever) nor free the borrowed closure under the other
//! executors (the dispatcher unwinding out early is a use-after-free). The workers survive the panic
//! and park for the next batch; the caller of `dispatch` sees the first panic, and the pool stays
//! usable. This is the "unrecoverable panic across the shared address space" hazard, closed.

use std::any::Any;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;

/// A raw `*mut T` made shareable across the pool's tasks. The caller is responsible for handing each
/// task a **disjoint** window (distinct task indices ⇒ non-overlapping writes), so the aliasing rules
/// are upheld by the partition, and [`Pool::dispatch`]'s barrier orders every write before the buffer
/// is read.
pub(crate) struct SendPtr<T>(pub(crate) *mut T);
// Manual Copy/Clone with no `T: Copy` bound (`*mut T` is always Copy, whatever T is).
impl<T> Copy for SendPtr<T> {}
impl<T> Clone for SendPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
// SAFETY: soundness rests on the caller's disjoint-window discipline (see the type doc), not on T.
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

impl<T> SendPtr<T> {
    /// Offset the wrapped pointer by `i` elements. Written as a method so a task closure captures the
    /// whole (`Sync`) `SendPtr` rather than the raw field.
    ///
    /// # Safety
    /// `i` must index the buffer, and the disjointness contract of [`SendPtr`] must hold.
    #[inline]
    pub(crate) unsafe fn add(self, i: usize) -> *mut T {
        self.0.add(i)
    }
}

/// The active batch. `job` is the two halves of a lifetime-erased `*const (dyn Fn(usize) + Sync)`
/// pointing at the dispatcher's closure; it is valid only while a batch is live, which the dispatcher
/// guarantees by blocking until `done == tasks`.
struct Batch {
    epoch: u64,      // bumped per dispatch; workers compare against their last-seen epoch
    tasks: usize,    // number of task indices in this batch
    claimed: usize,  // next unclaimed task index
    done: usize,     // completed task count; batch is over when done == tasks
    job: [usize; 2], // erased fat pointer to the closure (data, vtable); [0,0] between batches
    shutdown: bool,  // set on Drop to release the workers
    // First task panic of the batch, stashed by whichever executor caught it and re-raised by the
    // dispatcher AFTER the barrier. A task panic is never unwound through a worker/dispatch frame:
    // out of a worker it would skip `done += 1` and deadlock the barrier; out of `dispatch` it would
    // free `f` while workers still hold `job` (a use-after-free). Catching keeps the pool intact —
    // the worker parks for the next batch instead of dying — and surfaces the panic to the caller.
    panic: Option<Box<dyn Any + Send>>,
}

struct Shared {
    batch: Mutex<Batch>,
    work_ready: Condvar, // workers wait here for a new epoch (or shutdown)
    batch_done: Condvar, // the dispatcher waits here for done == tasks
    // Serializes DISPATCHERS: only one batch is ever live. Two threads calling `dispatch` at once
    // (e.g. parallel tasks each reducing via the global pool) would otherwise clobber each other's
    // `epoch`/`tasks`/`job` and corrupt both results. Held for the whole dispatch, so concurrent
    // callers queue. (The pool is flat data-parallel; a task must not itself call `dispatch` — that
    // would self-deadlock here, and is not a supported pattern.)
    dispatching: Mutex<()>,
}

/// A fixed pool of parked worker threads plus the calling thread as one more executor. `shared` is an
/// `Arc` so workers hold clones and `drop` reclaims it once they join — no leak, no unsafe free.
pub(crate) struct Pool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    width: usize, // total executors = spawned workers + 1 (the dispatcher)
}

/// Reconstruct and invoke the erased closure for task `i`.
///
/// # Safety
/// `job` must be the two halves of a live `*const (dyn Fn(usize) + Sync)` — i.e. called only inside a
/// batch whose dispatcher is still blocked in [`Pool::dispatch`]. The `+ Sync` bound on the original
/// closure is what makes sharing `&f` across threads sound.
#[inline]
unsafe fn run_task(job: [usize; 2], i: usize) {
    let ptr: *const (dyn Fn(usize) + Sync) = std::mem::transmute(job);
    (*ptr)(i);
}

/// Run task `i`, catching a panic so it can be re-raised out of `dispatch` after the barrier instead
/// of unwound through this executor's frame (which would deadlock the barrier or free the shared
/// closure). `AssertUnwindSafe` is sound here: the pool's own state is behind the mutex and the panic
/// is faithfully propagated, so no observer sees a broken invariant across the unwind.
///
/// # Safety
/// Same contract as [`run_task`]: `job` must be a live erased `Fn(usize) + Sync`.
#[inline]
unsafe fn run_task_caught(job: [usize; 2], i: usize) -> Result<(), Box<dyn Any + Send>> {
    catch_unwind(AssertUnwindSafe(|| unsafe { run_task(job, i) }))
}

/// One worker: park until a new batch, then claim and run task indices until the batch is drained.
fn worker(shared: &Shared) {
    let mut seen_epoch = 0u64;
    loop {
        let mut b = shared.batch.lock().unwrap();
        while b.epoch == seen_epoch && !b.shutdown {
            b = shared.work_ready.wait(b).unwrap();
        }
        if b.shutdown {
            return;
        }
        seen_epoch = b.epoch;
        let job = b.job;
        // Claim-and-run loop for this batch; the lock is released while the task runs.
        loop {
            if b.claimed >= b.tasks {
                break;
            }
            let i = b.claimed;
            b.claimed += 1;
            drop(b);
            // SAFETY: the dispatcher blocks until done == tasks, so `job` is live here. A task panic
            // is caught and stashed (not unwound through this frame — that would skip `done += 1` and
            // deadlock the barrier); the panic is stored before the increment so that when `done`
            // reaches `tasks` every panic is already visible to the dispatcher.
            let r = unsafe { run_task_caught(job, i) };
            b = shared.batch.lock().unwrap();
            if let Err(p) = r {
                if b.panic.is_none() {
                    b.panic = Some(p);
                }
            }
            b.done += 1;
            if b.done == b.tasks {
                shared.batch_done.notify_one();
            }
        }
    }
}

impl Pool {
    /// The process-wide pool, sized to `available_parallelism`.
    pub(crate) fn global() -> &'static Pool {
        static POOL: OnceLock<Pool> = OnceLock::new();
        POOL.get_or_init(Pool::new)
    }

    fn new() -> Pool {
        let width = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        let shared = Arc::new(Shared {
            batch: Mutex::new(Batch {
                epoch: 0,
                tasks: 0,
                claimed: 0,
                done: 0,
                job: [0, 0],
                shutdown: false,
                panic: None,
            }),
            work_ready: Condvar::new(),
            batch_done: Condvar::new(),
            dispatching: Mutex::new(()),
        });
        // width-1 spawned workers; the dispatching (calling) thread is the width-th executor.
        let workers = (0..width.saturating_sub(1))
            .map(|_| {
                let s = Arc::clone(&shared);
                std::thread::spawn(move || worker(&s))
            })
            .collect();
        Pool {
            shared,
            workers,
            width,
        }
    }

    /// The number of executors (spawned workers + the calling thread).
    #[inline]
    pub(crate) fn width(&self) -> usize {
        self.width
    }

    /// Run `f(i)` for every `i in 0..tasks` across the pool and the calling thread; block until all
    /// complete. `f` may borrow freely — it only has to outlive this call, which the barrier enforces.
    pub(crate) fn dispatch<F: Fn(usize) + Sync>(&self, tasks: usize, f: F) {
        if tasks == 0 {
            return;
        }
        if self.width <= 1 || tasks == 1 {
            for i in 0..tasks {
                f(i);
            }
            return;
        }
        // Only one dispatcher at a time: concurrent callers of the global pool queue here so a single
        // batch is ever live (else their epoch/tasks/job clobber each other and both results corrupt).
        // Poison-tolerant: it guards mutual exclusion, not data, and a task panic re-raised out of a
        // *previous* dispatch must not brick the pool. Released (below) before any re-raise, so it is
        // not held across an unwind — but we tolerate poison defensively either way.
        let dispatching_guard = self
            .shared
            .dispatching
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Erase the closure to a lifetime-free fat-pointer pair. Sound because we block below until
        // done == tasks, so no worker observes `f` after this call returns.
        let ptr: *const (dyn Fn(usize) + Sync) = &f;
        let job: [usize; 2] = unsafe { std::mem::transmute(ptr) };

        {
            let mut b = self.shared.batch.lock().unwrap();
            b.epoch += 1;
            b.tasks = tasks;
            b.claimed = 0;
            b.done = 0;
            b.job = job;
            b.panic = None;
            self.shared.work_ready.notify_all();
        }
        // The dispatcher is one executor too: claim and run tasks alongside the workers.
        let mut b = self.shared.batch.lock().unwrap();
        loop {
            if b.claimed < b.tasks {
                let i = b.claimed;
                b.claimed += 1;
                drop(b);
                // SAFETY: `job` points at `f` on this stack; we are still inside this call. A task
                // panic is caught and stashed (re-raised only after the barrier below) so this frame
                // never unwinds while workers still hold `job` — which would free `f` under them.
                let r = unsafe { run_task_caught(job, i) };
                b = self.shared.batch.lock().unwrap();
                if let Err(p) = r {
                    if b.panic.is_none() {
                        b.panic = Some(p);
                    }
                }
                b.done += 1;
                if b.done == b.tasks {
                    self.shared.batch_done.notify_one();
                }
                continue;
            }
            // No tasks left to claim; wait for the stragglers to finish before releasing `f`.
            while b.done < b.tasks {
                b = self.shared.batch_done.wait(b).unwrap();
            }
            b.job = [0, 0];
            // Every task has completed and no worker still touches `f`; only now is it sound to
            // re-raise a stashed task panic out of this call. The caller sees the panic; the pool is
            // intact (workers parked, not dead), so a caught dispatch can be retried.
            let panic = b.panic.take();
            drop(b);
            // Release dispatcher exclusion BEFORE re-raising: the batch is done, a queued dispatcher
            // may proceed, and the lock is not held across the unwind (so it cannot be poisoned).
            drop(dispatching_guard);
            if let Some(p) = panic {
                resume_unwind(p);
            }
            return;
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        {
            let mut b = self.shared.batch.lock().unwrap();
            b.shutdown = true;
            self.shared.work_ready.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
        // Workers joined ⇒ their `Arc<Shared>` clones are gone; the pool's own `Arc` drops with the
        // struct, freeing `Shared`. The global pool lives in a `OnceLock` static and is never dropped
        // (process-lived); only explicitly-dropped pools (e.g. tests) reach here.
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Every task index runs exactly once, results land in the right (disjoint) slots, and repeated
    /// dispatches on the same pool reuse the workers. Small enough for Miri (real threads).
    #[test]
    fn dispatch_runs_each_task_once_into_disjoint_slots() {
        let pool = Pool::new();
        for &tasks in &[0usize, 1, 2, 7, 32] {
            // count total invocations
            let hits = AtomicUsize::new(0);
            // per-task output written through a raw pointer, one slot each (disjoint)
            let mut out = vec![0usize; tasks.max(1)];
            let p = SendPtr(out.as_mut_ptr());
            pool.dispatch(tasks, |t| {
                hits.fetch_add(1, Ordering::Relaxed);
                // SAFETY: task t writes only slot t; disjoint; barrier orders before the read below.
                unsafe { *p.add(t) = t * t };
            });
            assert_eq!(
                hits.load(Ordering::Relaxed),
                tasks,
                "each task once (tasks={tasks})"
            );
            for (t, &v) in out.iter().enumerate().take(tasks) {
                assert_eq!(v, t * t, "task {t} wrote its own slot");
            }
        }
        // a second batch on the same (warm) pool still works
        let hits = AtomicUsize::new(0);
        pool.dispatch(16, |_| {
            hits.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(hits.load(Ordering::Relaxed), 16, "warm pool reused");
    }

    /// Concurrent dispatchers on ONE pool do not corrupt each other's batch. Many threads each run a
    /// dispatch that sums 0..100 through disjoint per-task slots and checks the total; without the
    /// dispatching lock the epoch/job clobber gives wrong sums (the latent race the encircle test
    /// caught intermittently).
    #[test]
    fn concurrent_dispatchers_do_not_clobber() {
        let pool = Pool::new();
        if pool.width() <= 1 {
            return;
        }
        let pool = &pool;
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(move || {
                    for _ in 0..50 {
                        let n = 100usize;
                        let mut out = vec![0usize; n];
                        let p = SendPtr(out.as_mut_ptr());
                        pool.dispatch(n, |t| {
                            // SAFETY: task t writes only slot t; disjoint.
                            unsafe { *p.add(t) = t };
                        });
                        assert_eq!(out.iter().sum::<usize>(), n * (n - 1) / 2, "batch not clobbered");
                    }
                });
            }
        });
    }

    /// A panicking task neither deadlocks the barrier nor frees the shared closure: the panic
    /// propagates out of `dispatch`, and the pool is still usable afterward. Repeated so the panicking
    /// index is claimed by a worker in some runs and by the dispatcher in others (both the
    /// deadlock and the use-after-free paths). Runs under Miri.
    #[test]
    fn task_panic_propagates_and_pool_survives() {
        let pool = Pool::new();
        if pool.width() <= 1 {
            return; // the panic paths only exist on the pooled (multi-executor) route
        }
        // Silence the default panic hook: we deliberately provoke caught panics.
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        for round in 0..8 {
            let n = 64;
            let victim = (round * 7 + 3) % n; // vary which task panics across rounds
            let ran = AtomicUsize::new(0);
            let r = std::panic::catch_unwind(AssertUnwindSafe(|| {
                pool.dispatch(n, |t| {
                    ran.fetch_add(1, Ordering::Relaxed);
                    assert_ne!(t, victim, "boom");
                });
            }));
            assert!(r.is_err(), "the task panic propagates out of dispatch (round {round})");
            // The barrier still completed — otherwise dispatch would have hung, not returned Err.
            // The pool survived: a subsequent normal dispatch runs every task.
            let hits = AtomicUsize::new(0);
            pool.dispatch(48, |_| {
                hits.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(
                hits.load(Ordering::Relaxed),
                48,
                "pool usable after a task panic (round {round})"
            );
        }
        std::panic::set_hook(prev);
    }
}
