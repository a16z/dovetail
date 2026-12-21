//! Scoped worker state and disjoint writes using the caller's Rayon pool.
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

/// A worker is slow when the shortest index it has folded took more than this many times the
/// shortest index of any worker.
const SLOW_RATIO: u64 = 2;

/// The shortest index of a worker that has not finished one, and of a pass in which no worker
/// has.
const UNTIMED: u64 = u64::MAX;

/// Whether a worker makes no further claim: fewer indices are unclaimed than there are workers,
/// and it is slow. `own` and `best` are the shortest index of this worker and of any worker.
///
/// Near the end of a pass every worker that claims an index delays the end by the time it takes
/// to fold it, so an index is better left to a worker that folds it in half the time. A worker
/// that has not finished an index is not known to be slow and claims.
fn leaves_the_rest(own: u64, best: u64, unclaimed: usize, workers: usize) -> bool {
    unclaimed < workers && own != UNTIMED && own > best.saturating_mul(SLOW_RATIO)
}

/// Fold every index of `0..n` once into some accumulator and combine the accumulators.
///
/// One worker per thread is created, or one per index if those are fewer, each with one state
/// and one accumulator; at most one runs on a thread at a time, and each claims one index at a
/// time from a shared counter, so a worker that is slower or descheduled holds a single index
/// while the others claim the rest. An index of a layer pass is a whole block or a pair of
/// table rows, and a claim costs one atomic addition and one reading of the clock.
///
/// A slow worker stops claiming near the end (`leaves_the_rest`). Every index is still
/// folded: a worker stops only before a claim, never between a claim and its fold, and a
/// worker whose shortest index is the final value of the shared shortest never stops, since
/// from the moment it stores that value every comparison it makes reads its own time on both
/// sides. That worker claims until the counter has passed `n`, and the counter hands out each
/// index once. While no worker has finished an index none is timed, and none stops.
///
/// Which worker folds an index, and after which other indices, depends on scheduling and on
/// the clock. The result does not when `combine` is associative and commutative with
/// `init_acc()` as its identity, an index adds the same contribution to any accumulator, and
/// `fold` reads nothing an earlier index left in the state.
///
/// Associativity alone is not enough: the accumulators do not hold contiguous ranges and are
/// not combined in index order, so an order-preserving combine such as concatenation is not
/// allowed here.
pub fn map_reduce_with_state<S: Send, A: Send>(
    n: usize,
    init_state: impl Fn() -> S + Sync + Send,
    init_acc: impl Fn() -> A + Sync + Send,
    fold: impl Fn(&mut S, &mut A, usize) + Sync + Send,
    combine: impl Fn(A, A) -> A + Sync + Send,
) -> A {
    let workers = rayon::current_num_threads().min(n).max(1);
    let next = AtomicUsize::new(0);
    let best = AtomicU64::new(UNTIMED);
    (0..workers)
        .into_par_iter()
        .map(|_| {
            let (mut s, mut a) = (init_state(), init_acc());
            let mut own = UNTIMED;
            let mut clock = Instant::now();
            loop {
                let unclaimed = n.saturating_sub(next.load(Ordering::Relaxed));
                if leaves_the_rest(own, best.load(Ordering::Relaxed), unclaimed, workers) {
                    break;
                }
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= n {
                    break;
                }
                fold(&mut s, &mut a, i);
                let now = Instant::now();
                // A time too long for the counter reads as untimed, which never stops a worker.
                own = own.min(u64::try_from((now - clock).as_nanos()).unwrap_or(UNTIMED));
                clock = now;
                best.fetch_min(own, Ordering::Relaxed);
            }
            a
        })
        // Each worker already has an accumulator. Avoid allocating and merging another
        // zero-filled accumulator for each partition of the Rayon reduction.
        .reduce_with(combine)
        .expect("at least one worker, even for an empty pass")
}
// Pointer-backed witness storage assigns disjoint blocks to worker tasks.
#[derive(Clone, Copy)]
pub(crate) struct SendPtr<T>(pub(crate) *mut T);
// SAFETY: transferring the pointer does not access T. Dereferencing requires the
// unsafe methods' allocation-lifetime and exclusive-region contracts.
unsafe impl<T: Send> Send for SendPtr<T> {}
// SAFETY: sharing this wrapper does not provide shared access to T; callers of
// its unsafe methods must assign disjoint, bounded regions to workers.
unsafe impl<T: Send> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    /// # Safety
    /// The offset must be within the owned allocation.
    pub unsafe fn add(self, n: usize) -> *mut T {
        // SAFETY: the caller guarantees that n is within the live allocation.
        unsafe { self.0.add(n) }
    }
    /// # Safety
    /// The caller must own this region exclusively for the returned lifetime.
    pub unsafe fn slice<'a>(self, start: usize, len: usize) -> &'a mut [T] {
        // SAFETY: the caller guarantees an exclusively owned, initialized region
        // within the live allocation for the entire returned lifetime.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(start), len) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::test_rng::Rng;
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    /// At most this many yields a worker spends on its first index while not every worker
    /// holds one.
    const FIRST_INDEX_YIELDS: usize = 1 << 14;

    fn value(i: usize) -> u64 {
        Rng::new(i as u64).next_u64()
    }

    #[test]
    fn only_a_timed_slow_worker_leaves_and_only_the_last_indices() {
        // Fewer indices unclaimed than workers, and over twice the shortest time.
        assert!(leaves_the_rest(201, 100, 13, 14));
        assert!(leaves_the_rest(201, 100, 0, 1));
        assert!(leaves_the_rest(1, 0, 13, 14));
        // Not slow: at twice the shortest time, at it, and below it.
        assert!(!leaves_the_rest(200, 100, 13, 14));
        assert!(!leaves_the_rest(100, 100, 1, 14));
        assert!(!leaves_the_rest(0, 0, 1, 14));
        // As many indices unclaimed as workers, or more.
        assert!(!leaves_the_rest(1, 0, 14, 14));
        assert!(!leaves_the_rest(1000, 100, 14, 14));
        assert!(!leaves_the_rest(1000, 100, 448, 14));
        // No index finished by this worker, or by any.
        assert!(!leaves_the_rest(UNTIMED, 100, 1, 14));
        assert!(!leaves_the_rest(UNTIMED, UNTIMED, 1, 14));
        // The worker that holds the shortest time never leaves, nor does the doubling wrap.
        for time in [0, 1, 100, u64::MAX / 2, u64::MAX / 2 + 1, UNTIMED - 1] {
            assert!(!leaves_the_rest(time, time, 0, 14), "{time}");
            assert!(!leaves_the_rest(time, time, 13, 14), "{time}");
        }
        assert!(!leaves_the_rest(UNTIMED - 1, u64::MAX / 2 + 1, 1, 14));
    }

    /// One worker sleeps two milliseconds an index and the others do not, so the slow one
    /// meets the rule that stops it whenever it finishes an index near the end; with one
    /// thread the only worker is the slow one and must fold everything. No index may be lost
    /// or folded twice in either case, whichever worker the rule stops.
    #[test]
    fn a_slow_worker_among_fast_ones_loses_no_index() {
        for threads in [1, 2, 3, 14] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            for n in [0, 1, 2, 13, 14, 15, 40] {
                let slow_taken = AtomicBool::new(false);
                let (sum, visits) = pool.install(|| {
                    map_reduce_with_state(
                        n,
                        || None,
                        || (0u64, vec![0u8; n]),
                        |slow: &mut Option<bool>, (sum, visits), i| {
                            let slow = *slow
                                .get_or_insert_with(|| !slow_taken.swap(true, Ordering::SeqCst));
                            if slow {
                                std::thread::sleep(Duration::from_millis(2));
                            }
                            *sum ^= value(i);
                            visits[i] += 1;
                        },
                        |(a, mut visits), (b, other)| {
                            for (x, y) in visits.iter_mut().zip(other) {
                                *x += y;
                            }
                            (a ^ b, visits)
                        },
                    )
                });
                let case = format!("{n} indices, {threads} threads");
                assert_eq!(sum, (0..n).fold(0, |acc, i| acc ^ value(i)), "{case}");
                assert!(visits.iter().all(|&count| count == 1), "{case}");
            }
        }
    }

    /// The sum is compared with the serial fold over `0..n`, which no partition of the indices
    /// can change for an exclusive-or; the count of visits is what shows that every index is
    /// folded once and none twice. Both hold however the claims fall among the workers, so the
    /// verdict depends neither on scheduling nor on time.
    ///
    /// So that claims are made concurrently, a worker holds its first index, for a bounded
    /// number of yields, until every worker holds one. A worker that starts later, or after
    /// the last index is claimed, or that the rule for slow workers stops, changes neither
    /// assertion: how many workers held an index is only bounded.
    ///
    /// The test counts both states and accumulators: one per thread, or one per index if those are
    /// fewer, and one when there is no index. A worker initializes both before its first claim,
    /// whether or not an index is left for it, so this count does not depend on scheduling
    /// either. It shows how many workers there are and verifies that the reduction creates
    /// no extra accumulators. It does not show that the workers ran on different threads.
    ///
    /// The state here is the worker's own flag: that a caller's scratch is overwritten before
    /// it is read is a property of each caller, which this test does not cover.
    #[test]
    fn claimed_indices_fold_every_index_once_and_sum_as_the_serial_fold() {
        for threads in [1, 2, 3, 14] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            for n in [0, 1, 2, 13, 14, 15, 111, 112, 113, 448, 449, 1000] {
                let workers = threads.min(n);
                let holding = AtomicUsize::new(0);
                let states = AtomicUsize::new(0);
                let accumulators = AtomicUsize::new(0);
                let (sum, visits) = pool.install(|| {
                    map_reduce_with_state(
                        n,
                        || {
                            states.fetch_add(1, Ordering::SeqCst);
                            false
                        },
                        || {
                            accumulators.fetch_add(1, Ordering::SeqCst);
                            (0u64, vec![0u8; n])
                        },
                        |claimed, (sum, visits), i| {
                            if !std::mem::replace(claimed, true) {
                                holding.fetch_add(1, Ordering::SeqCst);
                                for _ in 0..FIRST_INDEX_YIELDS {
                                    if holding.load(Ordering::SeqCst) >= workers {
                                        break;
                                    }
                                    std::thread::yield_now();
                                }
                            }
                            *sum ^= value(i);
                            visits[i] += 1;
                        },
                        |(a, mut visits), (b, other)| {
                            for (x, y) in visits.iter_mut().zip(other) {
                                *x += y;
                            }
                            (a ^ b, visits)
                        },
                    )
                });
                let case = format!("{n} indices, {threads} threads");
                let held = holding.load(Ordering::SeqCst);
                assert!(held <= workers, "{case}");
                assert_eq!(held == 0, n == 0, "{case}");
                assert_eq!(states.load(Ordering::SeqCst), workers.max(1), "{case}");
                assert_eq!(
                    accumulators.load(Ordering::SeqCst),
                    workers.max(1),
                    "{case}"
                );
                assert_eq!(sum, (0..n).fold(0, |acc, i| acc ^ value(i)), "{case}");
                assert!(visits.iter().all(|&count| count == 1), "{case}");
            }
        }
    }
}
