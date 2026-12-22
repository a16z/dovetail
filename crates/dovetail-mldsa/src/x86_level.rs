//! The instruction-set level of an `x86_64` kernel family, chosen when the
//! program runs.
//!
//! Every family of kernels has a [`Dispatcher`]: its environment variable and
//! the CPU features of each level. The names of the levels and the treatment of
//! the variable are the same for all of them. The levels of one family compute
//! identical results, so the variable selects speed only.

use std::ffi::OsStr;
use std::sync::OnceLock;

/// A set of kernels, in increasing order of what it asks of the CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    /// No CPU feature beyond the build's own.
    Portable,
    /// AVX2.
    Avx2,
    /// AVX-512, with the extensions that the family names.
    Avx512,
}

impl Level {
    const ALL: [Self; 3] = [Self::Portable, Self::Avx2, Self::Avx512];

    /// The value of a family's variable that names the level.
    const fn name(self) -> &'static str {
        match self {
            Self::Portable => "portable",
            Self::Avx2 => "avx2",
            Self::Avx512 => "avx512",
        }
    }
}

/// The level of one family of kernels, read once per process.
pub struct Dispatcher {
    variable: &'static str,
    avx2: fn() -> bool,
    avx512: fn() -> bool,
    level: OnceLock<Level>,
}

impl Dispatcher {
    /// A family whose level `variable` can force. `avx2` and `avx512` report
    /// whether this CPU has every feature that the kernels of the level enable.
    pub const fn new(variable: &'static str, avx2: fn() -> bool, avx512: fn() -> bool) -> Self {
        Self {
            variable,
            avx2,
            avx512,
            level: OnceLock::new(),
        }
    }

    /// Whether this CPU has every feature of the level's kernels.
    fn supports(&self, level: Level) -> bool {
        match level {
            Level::Portable => true,
            Level::Avx2 => (self.avx2)(),
            Level::Avx512 => (self.avx512)(),
        }
    }

    /// The level of the process: the supported one that the variable names,
    /// else the most demanding supported one. This CPU supports the result.
    ///
    /// # Panics
    /// In the unit tests of this crate only, if the variable holds a value that
    /// names no level or a level that this CPU does not support.
    #[inline]
    pub fn level(&self) -> Level {
        *self
            .level
            .get_or_init(|| self.resolve(std::env::var_os(self.variable).as_deref(), cfg!(test)))
    }

    /// The level for the value `forced` of the variable. A refused value is a
    /// panic when `strict` holds and has no effect otherwise.
    fn resolve(&self, forced: Option<&OsStr>, strict: bool) -> Level {
        let best = Level::ALL
            .into_iter()
            .rev()
            .find(|&level| self.supports(level))
            .unwrap_or(Level::Portable);
        let Some(forced) = forced else {
            return best;
        };
        let named = Level::ALL.into_iter().find(|level| forced == level.name());
        match named {
            Some(level) if self.supports(level) => level,
            _ if !strict => best,
            Some(level) => panic!(
                "{}={}: this CPU lacks a feature the level needs",
                self.variable,
                level.name()
            ),
            None => panic!(
                "{}={}: not one of portable, avx2, avx512",
                self.variable,
                forced.display()
            ),
        }
    }

    /// Every level that this CPU supports, for tests that call each one. With
    /// `DOVETAIL_REQUIRE_X86_LEVELS=1` an unsupported level is a failure and
    /// not a skip.
    #[cfg(test)]
    pub fn supported_levels(&self) -> Vec<Level> {
        let found: Vec<Level> = Level::ALL
            .into_iter()
            .filter(|&level| self.supports(level))
            .collect();
        match std::env::var("DOVETAIL_REQUIRE_X86_LEVELS").as_deref() {
            Ok("1") => assert_eq!(found, Level::ALL, "a required x86 level cannot run"),
            Ok("0") | Err(std::env::VarError::NotPresent) => {}
            _ => panic!("DOVETAIL_REQUIRE_X86_LEVELS must be 0, 1 or unset"),
        }
        found
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const YES: fn() -> bool = || true;
    const NO: fn() -> bool = || false;

    fn refused() -> Vec<&'static OsStr> {
        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut names = ["", "scalar", "AVX2", "avx-512", "avx512 ", "auto"]
            .map(OsStr::new)
            .to_vec();
        #[cfg(unix)]
        names.push(std::os::unix::ffi::OsStrExt::from_bytes(b"avx2\xff"));
        names
    }

    #[test]
    fn a_supported_name_is_followed_and_no_name_is_the_best_level() {
        let all = Dispatcher::new("UNUSED", YES, YES);
        let no_avx512 = Dispatcher::new("UNUSED", YES, NO);
        let none = Dispatcher::new("UNUSED", NO, NO);
        for strict in [false, true] {
            for (name, level) in [
                ("portable", Level::Portable),
                ("avx2", Level::Avx2),
                ("avx512", Level::Avx512),
            ] {
                assert_eq!(all.resolve(Some(OsStr::new(name)), strict), level);
            }
            assert_eq!(all.resolve(None, strict), Level::Avx512);
            assert_eq!(no_avx512.resolve(None, strict), Level::Avx2);
            assert_eq!(none.resolve(None, strict), Level::Portable);
        }
    }

    #[test]
    fn a_refused_value_panics_in_tests_and_is_ignored_elsewhere() {
        let panics = |family: &Dispatcher, name: &OsStr| {
            let run = std::panic::AssertUnwindSafe(|| family.resolve(Some(name), true));
            std::panic::catch_unwind(run).is_err()
        };
        let no_avx512 = Dispatcher::new("UNUSED", YES, NO);
        for name in refused() {
            assert_eq!(no_avx512.resolve(Some(name), false), Level::Avx2);
            assert!(panics(&no_avx512, name), "{}", name.display());
        }
        let unsupported = OsStr::new("avx512");
        assert_eq!(no_avx512.resolve(Some(unsupported), false), Level::Avx2);
        assert!(panics(&no_avx512, unsupported));
    }
}
