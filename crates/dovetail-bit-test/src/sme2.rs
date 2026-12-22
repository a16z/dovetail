//! Dispatch for the fixed-width macOS BMOPA kernels.

use std::ffi::{c_char, c_int, c_void, CStr};
use std::sync::OnceLock;

unsafe extern "C" {
    fn sysctlbyname(
        name: *const c_char,
        old: *mut c_void,
        old_len: *mut usize,
        new: *mut c_void,
        new_len: usize,
    ) -> c_int;
}

fn sysctl_u32(name: &CStr) -> Option<u32> {
    let mut value = 0_u32;
    let mut len = size_of::<u32>();
    // SAFETY: The name is NUL-terminated. Both output pointers are aligned
    // and writable for the stated sizes. A null new value requests a read.
    let status = unsafe {
        sysctlbyname(
            name.as_ptr(),
            (&raw mut value).cast(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (status == 0 && len == size_of::<u32>()).then_some(value)
}

fn supports_bmopa(read: impl Fn(&CStr) -> Option<u32>) -> bool {
    // SME2 alone does not guarantee binary outer products. Check the OS
    // maximum here and let the kernel verify the executing thread's SVL.
    read(c"hw.optional.arm.FEAT_SME2") == Some(1)
        && read(c"hw.optional.arm.SME_BI32I32") == Some(1)
        && read(c"hw.optional.arm.sme_max_svl_b") == Some(64)
}

fn worker_limit(setting: Option<&str>) -> usize {
    // The pool also packs input and reduces partial counts. Shared matrix
    // engines alone do not determine the number of useful workers.
    match setting {
        Some("all") | None => usize::MAX,
        Some(value) => value.parse().unwrap_or(1),
    }
}

/// Return the number of BMOPA workers, or fall back if unavailable or disabled.
/// By default, use up to one worker per task, limited by the pool size.
/// `DOVETAIL_SME_WORKERS` can lower this cap or disable BMOPA with zero.
pub(crate) fn bmopa_workers(tasks: usize) -> Option<usize> {
    static LIMIT: OnceLock<Option<usize>> = OnceLock::new();
    let limit = (*LIMIT.get_or_init(|| {
        supports_bmopa(sysctl_u32)
            .then(|| worker_limit(std::env::var("DOVETAIL_SME_WORKERS").ok().as_deref()))
    }))?;
    #[cfg(test)]
    let limit = TEST_LIMIT.get().unwrap_or(limit);
    capped_workers(limit, tasks)
}

// Dispatch chooses the worker count on the calling thread before spawning
// any jobs. Tests may override that count, but never the hardware check.
#[cfg(test)]
std::thread_local! {
    static TEST_LIMIT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_worker_limit<T>(limit: usize, run: impl FnOnce() -> T) -> T {
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_LIMIT.set(self.0);
        }
    }
    let _restore = Restore(TEST_LIMIT.replace(Some(limit)));
    run()
}

/// Whether a test can run the BMOPA kernels on this machine. The skip message
/// goes straight to stderr, because libtest hides `eprintln!` output of tests
/// that pass. `DOVETAIL_REQUIRE_SME2=1` turns a skip into a failure.
#[cfg(test)]
pub(crate) fn available_or_skip(test: &str) -> bool {
    use std::io::Write as _;
    let available = supports_bmopa(sysctl_u32);
    match std::env::var("DOVETAIL_REQUIRE_SME2").as_deref() {
        Ok("1") => assert!(available, "{test}: this Mac lacks the SME2 BMOPA kernels"),
        Ok("0") | Err(std::env::VarError::NotPresent) => {}
        _ => panic!("DOVETAIL_REQUIRE_SME2 must be 0, 1 or unset"),
    }
    if !available {
        writeln!(std::io::stderr(), "skipped {test}: no SME2 BMOPA kernels").unwrap();
    }
    available
}

fn capped_workers(limit: usize, tasks: usize) -> Option<usize> {
    if limit == 0 || tasks == 0 {
        return None;
    }
    // Pools can change between calls, even within one process.
    #[cfg(feature = "parallel")]
    let pool = rayon::current_num_threads();
    #[cfg(not(feature = "parallel"))]
    let pool = 1;
    Some(limit.min(tasks).min(pool))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requires_binary_outer_products_and_exact_vector_length() {
        let supported = |features: [Option<u32>; 3]| {
            supports_bmopa(|name| match name.to_bytes() {
                b"hw.optional.arm.FEAT_SME2" => features[0],
                b"hw.optional.arm.SME_BI32I32" => features[1],
                b"hw.optional.arm.sme_max_svl_b" => features[2],
                _ => None,
            })
        };
        let valid = [Some(1), Some(1), Some(64)];
        assert!(supported(valid));
        for i in 0..3 {
            for missing in [None, Some(0)] {
                let mut features = valid;
                features[i] = missing;
                assert!(!supported(features));
            }
        }
        for width in [32, 128] {
            assert!(!supported([Some(1), Some(1), Some(width)]));
        }
        assert_eq!(bmopa_workers(0), None);
    }

    #[test]
    fn benchmark_limits_respect_tasks_and_pool() {
        assert_eq!(worker_limit(None), worker_limit(Some("all")));
        assert_eq!(worker_limit(Some("bad")), 1);
        assert_eq!(capped_workers(worker_limit(Some("0")), 4), None);
        let all = worker_limit(Some("all"));
        #[cfg(not(feature = "parallel"))]
        assert_eq!(capped_workers(all, 4), Some(1));
        #[cfg(feature = "parallel")]
        for workers in [1, 3] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            pool.install(|| {
                assert_eq!(capped_workers(all, 4), Some(workers));
                assert_eq!(capped_workers(all, 2), Some(workers.min(2)));
                assert_eq!(
                    capped_workers(worker_limit(Some("2")), 4),
                    Some(workers.min(2))
                );
            });
        }
    }
}
