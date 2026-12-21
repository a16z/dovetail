//! Bounded independent preparation, without proof-channel ownership.

/// Run independent jobs on the current pool, or in order in a scalar build.
/// Both jobs finish before returning; callers choose error precedence afterward.
pub fn join<A: Send, B: Send>(
    left: impl FnOnce() -> A + Send,
    right: impl FnOnce() -> B + Send,
) -> (A, B) {
    #[cfg(feature = "parallel")]
    {
        rayon::join(left, right)
    }
    #[cfg(not(feature = "parallel"))]
    {
        (left(), right())
    }
}

/// Whether verifier work can use more than one worker in the current pool.
#[must_use]
pub fn has_parallel_verifier_workers() -> bool {
    #[cfg(feature = "parallel-verifier")]
    {
        rayon::current_num_threads() > 1
    }
    #[cfg(not(feature = "parallel-verifier"))]
    {
        false
    }
}

/// Run independent jobs on the current pool under the verifier gate, which
/// the prover gate implies, or in order in a build without it. Both jobs
/// finish before returning; callers choose error precedence afterward.
pub fn join_verifier<A: Send, B: Send>(
    left: impl FnOnce() -> A + Send,
    right: impl FnOnce() -> B + Send,
) -> (A, B) {
    #[cfg(feature = "parallel-verifier")]
    {
        rayon::join(left, right)
    }
    #[cfg(not(feature = "parallel-verifier"))]
    {
        (left(), right())
    }
}

/// Prepare a channel-free value while the caller retains thread-affine state.
/// The worker is joined even if the caller returns an error or unwinds.
pub fn prepare_while<A: Send, B>(
    prepare: impl FnOnce() -> A + Send,
    caller: impl FnOnce() -> B,
) -> (A, B) {
    #[cfg(feature = "parallel")]
    {
        let mut prepared = None;
        let result = rayon::in_place_scope(|scope| {
            scope.spawn(|_| prepared = Some(prepare()));
            caller()
        });
        (prepared.expect("preparation joined"), result)
    }
    #[cfg(not(feature = "parallel"))]
    {
        (prepare(), caller())
    }
}

/// Prepare verifier work while retaining thread-affine caller state.
/// This uses only the verifier gate; the older helper uses the prover gate.
/// The serial fallback preserves caller-before-preparation order.
pub fn prepare_verifier_while<A: Send, B>(
    prepare: impl FnOnce() -> A + Send,
    caller: impl FnOnce() -> B,
) -> (A, B) {
    #[cfg(feature = "parallel-verifier")]
    {
        let mut prepared = None;
        let result = rayon::in_place_scope(|scope| {
            scope.spawn(|_| prepared = Some(prepare()));
            caller()
        });
        (prepared.expect("verifier preparation joined"), result)
    }
    #[cfg(not(feature = "parallel-verifier"))]
    {
        let result = caller();
        (prepare(), result)
    }
}

#[cfg(test)]
mod tests {
    use super::{join, join_verifier, prepare_verifier_while, prepare_while};
    use std::cell::Cell;
    use std::rc::Rc;
    use std::sync::atomic::{AtomicBool, Ordering};

    fn serial_verifier_steps(
        public: impl FnOnce() -> Result<(), &'static str>,
        component: impl FnOnce() -> Result<(), &'static str>,
        matrix: impl FnOnce() -> Result<usize, &'static str>,
    ) -> Result<usize, &'static str> {
        public()?;
        component()?;
        matrix()
    }

    fn verifier_precedence() {
        for public in [Ok(()), Err("public")] {
            for component in [Ok(()), Err("component")] {
                for matrix in [Ok(7), Err("matrix")] {
                    // Original sequence: public, intervening components, setup.
                    let expected = serial_verifier_steps(|| public, || component, || matrix);
                    let done = AtomicBool::new(false);
                    let local = Rc::new(Cell::new(0));
                    let (prepared, result) = prepare_verifier_while(
                        || {
                            done.store(true, Ordering::SeqCst);
                            matrix
                        },
                        || {
                            local.set(1);
                            public
                        },
                    );
                    let actual = result.and(component).and(prepared);
                    assert_eq!(actual, expected);
                    assert!(done.load(Ordering::SeqCst));
                    assert_eq!(local.get(), 1);
                }
            }
        }
    }

    #[test]
    fn verifier_preparation_preserves_serial_error_precedence() {
        verifier_precedence();
        #[cfg(feature = "parallel-verifier")]
        for workers in [1, 2, 32] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(verifier_precedence);
        }
    }

    fn verifier_panics() {
        let done = AtomicBool::new(false);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            prepare_verifier_while(
                || panic!("worker unwind"),
                || done.store(true, Ordering::SeqCst),
            );
        }));
        assert!(result.is_err());
        assert!(done.load(Ordering::SeqCst));

        done.store(false, Ordering::SeqCst);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            prepare_verifier_while(
                || done.store(true, Ordering::SeqCst),
                || panic!("caller unwind"),
            );
        }));
        assert!(result.is_err());
        // The scalar fallback calls the caller before starting preparation.
        assert_eq!(
            done.load(Ordering::SeqCst),
            cfg!(feature = "parallel-verifier")
        );
    }

    #[test]
    fn verifier_preparation_propagates_panics_and_joins() {
        verifier_panics();
        #[cfg(feature = "parallel-verifier")]
        for workers in [1, 2, 32] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(verifier_panics);
        }
    }

    #[test]
    fn ordered_results_match_scalar_and_both_jobs_finish_on_error() {
        let done = AtomicBool::new(false);
        let (left, right) = join(
            || Err::<usize, _>("first"),
            || {
                done.store(true, Ordering::SeqCst);
                (0..1025).map(|x| x * x).sum::<usize>()
            },
        );
        assert_eq!(left, Err("first"));
        assert_eq!(right, (0..1025).map(|x| x * x).sum::<usize>());
        assert!(done.load(Ordering::SeqCst));
    }

    fn verifier_join() {
        let done = AtomicBool::new(false);
        let (left, right) = join_verifier(
            || Err::<usize, _>("first"),
            || {
                done.store(true, Ordering::SeqCst);
                (0..1025).map(|x| x * x).sum::<usize>()
            },
        );
        assert_eq!(left, Err("first"));
        assert_eq!(right, (0..1025).map(|x| x * x).sum::<usize>());
        assert!(done.load(Ordering::SeqCst));
    }

    #[test]
    fn verifier_join_returns_both_results_in_order_and_finishes_both_jobs() {
        verifier_join();
        #[cfg(feature = "parallel-verifier")]
        for workers in [1, 2, 32] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(verifier_join);
        }
    }

    fn thread_affine_caller() {
        let local = Rc::new(Cell::new(0));
        let done = AtomicBool::new(false);
        let (value, result) = prepare_while(
            || {
                done.store(true, Ordering::SeqCst);
                (0..1025).sum::<usize>()
            },
            || {
                local.set(local.get() + 1);
                Err::<(), _>("caller error")
            },
        );
        assert_eq!(value, (0..1025).sum::<usize>());
        assert_eq!(result, Err("caller error"));
        assert_eq!(local.get(), 1);
        assert!(done.load(Ordering::SeqCst));

        done.store(false, Ordering::SeqCst);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            prepare_while(
                || done.store(true, Ordering::SeqCst),
                || panic!("caller unwind"),
            );
        }));
        assert!(result.is_err());
        assert!(done.load(Ordering::SeqCst));
    }

    #[test]
    fn preparation_joins_without_moving_caller_state() {
        thread_affine_caller();
        #[cfg(feature = "parallel")]
        for workers in [1, 2, 4] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(thread_affine_caller);
        }
    }
}
