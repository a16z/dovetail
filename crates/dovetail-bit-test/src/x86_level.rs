//! Choice of `x86_64` kernels for the dispatchers in this crate.
//!
//! Each dispatcher reads one environment variable at first use and keeps the
//! result for the process. The accepted names are `portable`, `avx2` and
//! `avx512`. Any other value, including non-Unicode text and a level this CPU
//! lacks, selects the default. In this crate's unit tests such a value panics,
//! so a comparison cannot silently run the wrong kernels.

use std::ffi::OsStr;
use std::sync::OnceLock;

/// Instruction sets a dispatcher can use, from slowest to fastest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum X86Level {
    Portable,
    Avx2,
    Avx512,
}

impl X86Level {
    const ALL: [Self; 3] = [Self::Portable, Self::Avx2, Self::Avx512];

    fn name(self) -> &'static str {
        match self {
            Self::Portable => "portable",
            Self::Avx2 => "avx2",
            Self::Avx512 => "avx512",
        }
    }
}

/// Support predicate of the kernels that transpose bits with AVX2, or with
/// GFNI and AVX-512F/BW/VL/VBMI.
pub(crate) fn gfni_kernels_support(level: X86Level) -> bool {
    match level {
        X86Level::Portable => true,
        X86Level::Avx2 => std::arch::is_x86_feature_detected!("avx2"),
        X86Level::Avx512 => {
            std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl")
                && std::arch::is_x86_feature_detected!("avx512vbmi")
                && std::arch::is_x86_feature_detected!("gfni")
        }
    }
}

/// One runtime dispatcher and its override variable.
pub(crate) struct Dispatch {
    variable: &'static str,
    supported: fn(X86Level) -> bool,
    chosen: OnceLock<X86Level>,
}

impl Dispatch {
    /// `supported` must accept `Portable` and must accept another level only
    /// after detecting every CPU feature its kernels use.
    pub(crate) const fn new(variable: &'static str, supported: fn(X86Level) -> bool) -> Self {
        Self {
            variable,
            supported,
            chosen: OnceLock::new(),
        }
    }

    /// The level to run. `supported` accepted it on this CPU, so the caller
    /// may enter the kernels of that level.
    pub(crate) fn level(&self) -> X86Level {
        #[cfg(test)]
        if let Some(level) = tests::forced(self) {
            return level;
        }
        *self.chosen.get_or_init(|| {
            let value = std::env::var_os(self.variable);
            let forced = value.as_deref().map(OsStr::to_string_lossy);
            self.level_for(forced.as_deref(), cfg!(test))
        })
    }

    fn select(&self, forced: Option<&str>) -> Result<X86Level, String> {
        let Some(name) = forced else {
            return Ok(X86Level::ALL
                .into_iter()
                .rev()
                .find(|&level| (self.supported)(level))
                .unwrap_or(X86Level::Portable));
        };
        let variable = self.variable;
        let Some(level) = X86Level::ALL.into_iter().find(|level| level.name() == name) else {
            return Err(format!(
                "{variable}={name}: expected portable, avx2 or avx512"
            ));
        };
        if !(self.supported)(level) {
            return Err(format!("{variable}={name}: unsupported on this CPU"));
        }
        Ok(level)
    }

    fn level_for(&self, forced: Option<&str>, strict: bool) -> X86Level {
        match self.select(forced) {
            Ok(level) => level,
            Err(error) if strict => panic!("{error}"),
            Err(_) => self.select(None).unwrap_or(X86Level::Portable),
        }
    }
}

#[cfg(test)]
pub(crate) use tests::check_required;

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    std::thread_local! {
        static FORCED: Cell<Option<(&'static str, X86Level)>> = const { Cell::new(None) };
    }

    pub(super) fn forced(dispatch: &Dispatch) -> Option<X86Level> {
        FORCED
            .get()
            .and_then(|(variable, level)| (variable == dispatch.variable).then_some(level))
    }

    struct Restore(Option<(&'static str, X86Level)>);

    impl Drop for Restore {
        fn drop(&mut self) {
            FORCED.set(self.0);
        }
    }

    impl Dispatch {
        /// Run `check` once at each level this CPU supports, whatever the
        /// override variable says. The level applies to this thread only, so
        /// `check` must call the dispatcher directly and not from a pool.
        /// Missing levels go through [`check_required`].
        pub(crate) fn for_each_level(&self, mut check: impl FnMut(X86Level)) {
            check_required(&X86Level::ALL.map(|level| (level.name(), (self.supported)(level))));
            for level in X86Level::ALL {
                if (self.supported)(level) {
                    let _restore = Restore(FORCED.replace(Some((self.variable, level))));
                    assert_eq!(self.level(), level);
                    check(level);
                }
            }
        }
    }

    /// Report the kernels a test cannot run on this CPU. The message goes
    /// straight to stderr, because libtest hides `eprintln!` output of tests
    /// that pass. With `DOVETAIL_REQUIRE_X86_LEVELS=1`, a missing kernel fails
    /// the test.
    pub(crate) fn check_required(kernels: &[(&str, bool)]) {
        use std::io::Write as _;
        let missing: Vec<_> = kernels.iter().filter(|(_, runs)| !runs).collect();
        for (name, _) in &missing {
            writeln!(
                std::io::stderr(),
                "skipped: this CPU lacks the {name} kernels"
            )
            .unwrap();
        }
        match std::env::var("DOVETAIL_REQUIRE_X86_LEVELS").as_deref() {
            Ok("1") => assert!(missing.is_empty(), "required kernels missing: {missing:?}"),
            Ok("0") | Err(std::env::VarError::NotPresent) => {}
            _ => panic!("DOVETAIL_REQUIRE_X86_LEVELS must be 0, 1 or unset"),
        }
    }

    const VARIABLE: &str = "DOVETAIL_BIT_TEST_EXAMPLE";

    fn no_avx512(level: X86Level) -> bool {
        level != X86Level::Avx512
    }

    #[test]
    fn selection_takes_the_best_supported_level_or_the_named_one() {
        fn portable_only(level: X86Level) -> bool {
            level == X86Level::Portable
        }
        for (supported, best) in [
            (portable_only as fn(X86Level) -> bool, X86Level::Portable),
            (no_avx512, X86Level::Avx2),
            (|_| true, X86Level::Avx512),
        ] {
            let dispatch = Dispatch::new(VARIABLE, supported);
            assert_eq!(dispatch.select(None), Ok(best));
            for level in X86Level::ALL {
                let result = dispatch.select(Some(level.name()));
                if supported(level) {
                    assert_eq!(result, Ok(level));
                } else {
                    let error = result.unwrap_err();
                    assert!(error.contains(VARIABLE) && error.contains("unsupported"));
                }
            }
        }
    }

    #[test]
    fn bad_overrides_use_the_default_outside_tests_and_panic_inside() {
        use std::os::unix::ffi::OsStrExt;
        let non_unicode = OsStr::from_bytes(b"avx2\xff").to_string_lossy();
        let dispatch = Dispatch::new(VARIABLE, no_avx512);
        for bad in ["avx512", "AVX2", "auto", "", &non_unicode] {
            assert_eq!(dispatch.level_for(Some(bad), false), X86Level::Avx2);
            let caught = std::panic::catch_unwind(|| {
                Dispatch::new(VARIABLE, no_avx512).level_for(Some(bad), true)
            });
            assert!(caught.is_err(), "{bad:?} must panic in unit tests");
        }
    }

    #[test]
    fn dispatchers_follow_their_variables() {
        for dispatch in [
            &crate::simd_contract::X86_DISPATCH,
            &crate::simd_hamming::X86_DISPATCH,
            &crate::simd_materialize::X86_DISPATCH,
        ] {
            let forced = std::env::var(dispatch.variable).ok();
            assert_eq!(Ok(dispatch.level()), dispatch.select(forced.as_deref()));
        }
    }
}
