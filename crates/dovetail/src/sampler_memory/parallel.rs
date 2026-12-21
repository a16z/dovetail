pub(crate) use dovetail_prover::sampler::{tile_size_for, worker_count};
pub(crate) use dovetail_prover::sampler_memory::for_each_tile_with_scratches;
#[cfg(all(test, feature = "parallel"))]
use dovetail_prover::sampler_memory::test_support::{leaves_the_rest, UNTIMED};
#[cfg(test)]
use dovetail_prover::sampler_memory::test_support::{map_reduce_with_scratches, map_tiles_ordered};
#[cfg(all(test, feature = "parallel"))]
use rayon::prelude::*;
#[cfg(all(test, feature = "parallel"))]
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
#[cfg(all(test, feature = "parallel"))]
use std::sync::{atomic::AtomicBool, Mutex};
#[cfg(all(test, feature = "parallel"))]
use std::time::Instant;

#[cfg(test)]
/// Process every owned tile item dynamically across workers, stopping early on
/// the first `Err`.
///
/// Uses a `Mutex<Vec<T>>` work queue so workers can claim owned disjoint
/// mutable slices dynamically without `unsafe` under `unsafe_code = "forbid"`.
/// Each worker acquires the lock once per 256-record tile.
pub(crate) fn try_for_each_tile_owned<T: Send, E: Send>(
    items: Vec<T>,
    work: impl Fn(T) -> Result<(), E> + Sync + Send,
) -> Result<(), E> {
    let n = items.len();
    if n == 0 {
        return Ok(());
    }
    #[cfg(feature = "parallel")]
    {
        let workers = worker_count().min(n).max(1);
        if workers == 1 {
            for item in items {
                work(item)?;
            }
            return Ok(());
        }
        // Shared work queue for dynamic claiming of owned disjoint mutable
        // slices without unsafe indexing; locked once per tile.
        let queue = Mutex::new(items);
        let remaining = AtomicUsize::new(n);
        let best = AtomicU64::new(UNTIMED);
        let failed = AtomicBool::new(false);
        // Stores the first worker error so the pass can propagate it after join.
        let first_err: Mutex<Option<E>> = Mutex::new(None);
        (0..workers).into_par_iter().for_each(|_| {
            let mut own = UNTIMED;
            let mut clock = Instant::now();
            loop {
                if failed.load(Ordering::Relaxed) {
                    break;
                }
                let unclaimed = remaining.load(Ordering::Relaxed);
                if leaves_the_rest(own, best.load(Ordering::Relaxed), unclaimed, workers) {
                    break;
                }
                let next_item = {
                    let mut guard = queue.lock().expect("tile queue mutex not poisoned");
                    let item = guard.pop();
                    if item.is_some() {
                        remaining.fetch_sub(1, Ordering::Relaxed);
                    }
                    item
                };
                let Some(item) = next_item else {
                    break;
                };
                if let Err(err) = work(item) {
                    failed.store(true, Ordering::Relaxed);
                    let mut err_guard = first_err.lock().expect("error slot mutex not poisoned");
                    if err_guard.is_none() {
                        *err_guard = Some(err);
                    }
                    break;
                }
                let now = Instant::now();
                own = own.min(u64::try_from((now - clock).as_nanos()).unwrap_or(UNTIMED));
                clock = now;
                best.fetch_min(own, Ordering::Relaxed);
            }
        });
        if let Some(err) = first_err
            .into_inner()
            .expect("error slot mutex not poisoned")
        {
            return Err(err);
        }
        Ok(())
    }
    #[cfg(not(feature = "parallel"))]
    {
        for item in items {
            work(item)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(
        clippy::redundant_closure_for_method_calls,
        reason = "the closure keeps the receiver visible"
    )]
    fn tile_helpers_cover_every_index_once() {
        for n in [0_usize, 1, 3, 17, 128] {
            let mut scratches = vec![Vec::<usize>::new(); worker_count().max(1)];
            let active = for_each_tile_with_scratches(
                n,
                &mut scratches,
                |s| s.clear(),
                |s, tile| s.push(tile),
            );
            let mut seen: Vec<usize> = scratches[..active]
                .iter()
                .flat_map(|s| s.iter().copied())
                .collect();
            seen.sort_unstable();
            assert_eq!(seen, (0..n).collect::<Vec<_>>());

            let mut scratch_counts = vec![0_usize; worker_count().max(1)];
            let sum = map_reduce_with_scratches(
                n,
                &mut scratch_counts,
                || 0_usize,
                |s, acc, tile| {
                    *s += 1;
                    *acc += tile + 1;
                },
                |a, b| a + b,
            );
            assert_eq!(sum, n * (n + 1) / 2);
            assert_eq!(scratch_counts.iter().sum::<usize>(), n);

            let ordered = map_tiles_ordered(n, |tile| tile * 3 + 7);
            let expected: Vec<usize> = (0..n).map(|tile| tile * 3 + 7).collect();
            assert_eq!(ordered, expected);

            let mut out = vec![0_usize; n];
            let items: Vec<(usize, &mut usize)> = out.iter_mut().enumerate().collect();
            try_for_each_tile_owned::<_, ()>(items, |(idx, slot)| {
                *slot = idx + 11;
                Ok(())
            })
            .expect("owned tiles succeed");
            assert_eq!(out, (0..n).map(|i| i + 11).collect::<Vec<_>>());
        }
    }

    #[test]
    fn owned_tiles_propagate_error() {
        let items: Vec<usize> = (0..64).collect();
        let res = try_for_each_tile_owned(items, |i| if i == 19 { Err(19_usize) } else { Ok(()) });
        assert_eq!(res, Err(19));
    }

    #[test]
    fn tile_size_scales_down_for_small_batches() {
        let threads = worker_count();
        assert_eq!(tile_size_for(0), 1);
        assert_eq!(tile_size_for(1), 1);
        assert_eq!(
            tile_size_for(256),
            256_usize.min(256_usize.div_ceil(threads)).max(1)
        );
        assert_eq!(
            tile_size_for(1024),
            256_usize.min(1024_usize.div_ceil(threads)).max(1)
        );
        assert_eq!(
            tile_size_for(32_768),
            256_usize.min(32_768_usize.div_ceil(threads)).max(1)
        );
    }
}
