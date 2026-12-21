//! Dynamic record-tile scheduling for the sampler memory check.
//!
//! Splits record passes into fixed-size tiles claimed via an atomic counter so
//! workers reuse per-worker scratch buffers across tiles without static
//! one-chunk-per-thread barriers. Slow workers stop claiming trailing tiles
//! once fewer than `workers` tiles remain (`leaves_the_rest`), following the
//! same rule as `dovetail-keccak-gkr/src/parallel.rs`.

#[cfg(feature = "parallel")]
use rayon::prelude::*;
#[cfg(feature = "parallel")]
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
#[cfg(feature = "parallel")]
use std::time::Instant;

#[cfg(feature = "parallel")]
pub(crate) use crate::sampler::RECORD_TILE;
pub(crate) use crate::sampler::{tile_size_for, worker_count};

/// A worker is considered slow when its shortest completed tile took more than
/// this many times the shortest tile of any worker.
#[cfg(feature = "parallel")]
const SLOW_RATIO: u64 = 2;

/// Sentinel duration for a worker (or pass) that has not yet completed a tile.
#[cfg(feature = "parallel")]
pub const UNTIMED: u64 = u64::MAX;

/// Whether a worker stops claiming trailing tiles: fewer tiles remain than
/// active workers, and this worker's shortest tile exceeds `SLOW_RATIO` times
/// the fastest recorded tile.
#[cfg(feature = "parallel")]
#[inline]
pub fn leaves_the_rest(own: u64, best: u64, unclaimed: usize, workers: usize) -> bool {
    unclaimed < workers && own != UNTIMED && own > best.saturating_mul(SLOW_RATIO)
}

/// Run `fold` over every tile `0..n` using pre-allocated per-worker `scratches`.
///
/// Calls `prepare` once per active worker before it claims any tile, then
/// claims tiles dynamically from an atomic counter until all `n` tiles are
/// processed. Returns the number of active workers (`<= scratches.len()`).
pub fn for_each_tile_with_scratches<S: Send>(
    n: usize,
    scratches: &mut [S],
    prepare: impl Fn(&mut S) + Sync + Send,
    fold: impl Fn(&mut S, usize) + Sync + Send,
) -> usize {
    if n == 0 {
        return 0;
    }
    debug_assert!(!scratches.is_empty());
    #[cfg(feature = "parallel")]
    {
        let workers = scratches.len().min(n).max(1);
        if workers == 1 {
            prepare(&mut scratches[0]);
            for tile in 0..n {
                fold(&mut scratches[0], tile);
            }
            return 1;
        }
        let next = AtomicUsize::new(0);
        let best = AtomicU64::new(UNTIMED);
        scratches[..workers].par_iter_mut().for_each(|scratch| {
            prepare(scratch);
            let mut own = UNTIMED;
            let mut clock = Instant::now();
            loop {
                let unclaimed = n.saturating_sub(next.load(Ordering::Relaxed));
                if leaves_the_rest(own, best.load(Ordering::Relaxed), unclaimed, workers) {
                    break;
                }
                let tile = next.fetch_add(1, Ordering::Relaxed);
                if tile >= n {
                    break;
                }
                fold(scratch, tile);
                let now = Instant::now();
                own = own.min(u64::try_from((now - clock).as_nanos()).unwrap_or(UNTIMED));
                clock = now;
                best.fetch_min(own, Ordering::Relaxed);
            }
        });
        workers
    }
    #[cfg(not(feature = "parallel"))]
    {
        prepare(&mut scratches[0]);
        for tile in 0..n {
            fold(&mut scratches[0], tile);
        }
        1
    }
}

/// Fold every tile `0..n` into per-worker accumulators using pre-allocated
/// `scratches` and combine the accumulators with associative, commutative
/// `combine`.
pub fn map_reduce_with_scratches<S: Send, A: Send>(
    n: usize,
    scratches: &mut [S],
    init_acc: impl Fn() -> A + Sync + Send,
    fold: impl Fn(&mut S, &mut A, usize) + Sync + Send,
    combine: impl Fn(A, A) -> A + Sync + Send,
) -> A {
    if n == 0 {
        return init_acc();
    }
    debug_assert!(!scratches.is_empty());
    #[cfg(feature = "parallel")]
    {
        let workers = scratches.len().min(n).max(1);
        if workers == 1 {
            let mut acc = init_acc();
            for tile in 0..n {
                fold(&mut scratches[0], &mut acc, tile);
            }
            return acc;
        }
        let next = AtomicUsize::new(0);
        let best = AtomicU64::new(UNTIMED);
        scratches[..workers]
            .par_iter_mut()
            .map(|scratch| {
                let mut acc = init_acc();
                let mut own = UNTIMED;
                let mut clock = Instant::now();
                loop {
                    let unclaimed = n.saturating_sub(next.load(Ordering::Relaxed));
                    if leaves_the_rest(own, best.load(Ordering::Relaxed), unclaimed, workers) {
                        break;
                    }
                    let tile = next.fetch_add(1, Ordering::Relaxed);
                    if tile >= n {
                        break;
                    }
                    fold(scratch, &mut acc, tile);
                    let now = Instant::now();
                    own = own.min(u64::try_from((now - clock).as_nanos()).unwrap_or(UNTIMED));
                    clock = now;
                    best.fetch_min(own, Ordering::Relaxed);
                }
                acc
            })
            .reduce(&init_acc, combine)
    }
    #[cfg(not(feature = "parallel"))]
    {
        let _ = combine;
        let mut acc = init_acc();
        for tile in 0..n {
            fold(&mut scratches[0], &mut acc, tile);
        }
        acc
    }
}

/// Evaluate `map(tile)` for every `tile in 0..n` dynamically across workers
/// and return the results in exact `0..n` order.
pub fn map_tiles_ordered<T: Send>(n: usize, map: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    if n == 0 {
        return Vec::new();
    }
    #[cfg(feature = "parallel")]
    {
        let workers = worker_count().min(n).max(1);
        if workers == 1 {
            return (0..n).map(map).collect();
        }
        let next = AtomicUsize::new(0);
        let best = AtomicU64::new(UNTIMED);
        let pairs: Vec<(usize, T)> = (0..workers)
            .into_par_iter()
            .map(|_| {
                let mut local = Vec::new();
                let mut own = UNTIMED;
                let mut clock = Instant::now();
                loop {
                    let unclaimed = n.saturating_sub(next.load(Ordering::Relaxed));
                    if leaves_the_rest(own, best.load(Ordering::Relaxed), unclaimed, workers) {
                        break;
                    }
                    let tile = next.fetch_add(1, Ordering::Relaxed);
                    if tile >= n {
                        break;
                    }
                    local.push((tile, map(tile)));
                    let now = Instant::now();
                    own = own.min(u64::try_from((now - clock).as_nanos()).unwrap_or(UNTIMED));
                    clock = now;
                    best.fetch_min(own, Ordering::Relaxed);
                }
                local
            })
            .reduce(Vec::new, |mut a, mut b| {
                if a.len() < b.len() {
                    core::mem::swap(&mut a, &mut b);
                }
                a.extend(b);
                a
            });
        let mut slots: Vec<Option<T>> = (0..n).map(|_| None).collect();
        for (tile, val) in pairs {
            slots[tile] = Some(val);
        }
        slots
            .into_iter()
            .map(|v| v.expect("every tile produced exactly one output"))
            .collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        (0..n).map(map).collect()
    }
}
