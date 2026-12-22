// SPDX-License-Identifier: MIT OR Apache-2.0
//! The level of the layer prover's x86-64 kernels that this process runs.
//!
//! Two dispatchers read it: the bit-level passes in `kernels::x86_rt`, which a build with
//! AVX-512BW, VPCLMULQDQ and GFNI enabled at compile time does not contain, and the row kernels in
//! `prover::std_gf128`, which every x86-64 build chooses when it runs. [`level`] reads the choice
//! once: the best level the CPU supports, or the one [`LEVEL_VARIABLE`] names.

use std::sync::OnceLock;

/// Optional level for tests and same-machine comparisons. See [`level`].
pub const LEVEL_VARIABLE: &str = "DOVETAIL_KECCAK_GKR_KERNELS";

/// A set of kernels, in increasing order of what it asks of the CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    /// No CPU feature beyond the build's own.
    Portable,
    /// PCLMULQDQ.
    Pclmul,
    /// AVX2 and PCLMULQDQ. Kernels with a form for VPCLMULQDQ run it when the CPU has that too:
    /// see [`Level::multiplies_on_ymm`].
    Avx2,
    /// AVX-512F, AVX-512BW, AVX-512VL, VPCLMULQDQ, GFNI and PCLMULQDQ.
    Avx512,
}

impl Level {
    /// Every level, the least demanding first.
    pub const ALL: [Self; 4] = [Self::Portable, Self::Pclmul, Self::Avx2, Self::Avx512];

    /// The value of [`LEVEL_VARIABLE`] that names the level.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Portable => "portable",
            Self::Pclmul => "pclmul",
            Self::Avx2 => "avx2",
            Self::Avx512 => "avx512",
        }
    }

    /// The CPU features the level requires.
    pub const fn features(self) -> &'static str {
        match self {
            Self::Portable => "none",
            Self::Pclmul => "pclmulqdq",
            Self::Avx2 => "avx2, pclmulqdq",
            Self::Avx512 => "avx512f, avx512bw, avx512vl, vpclmulqdq, gfni, pclmulqdq",
        }
    }

    /// Whether this CPU, under this operating system, has every feature of the level.
    pub fn supported(self) -> bool {
        let pclmul = std::arch::is_x86_feature_detected!("pclmulqdq");
        match self {
            Self::Portable => true,
            Self::Pclmul => pclmul,
            Self::Avx2 => pclmul && std::arch::is_x86_feature_detected!("avx2"),
            Self::Avx512 => {
                pclmul
                    && std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512bw")
                    && std::arch::is_x86_feature_detected!("avx512vl")
                    && std::arch::is_x86_feature_detected!("vpclmulqdq")
                    && std::arch::is_x86_feature_detected!("gfni")
            }
        }
    }

    /// Whether the level is [`Level::Avx2`] and this CPU also has VPCLMULQDQ, so that products
    /// run on 256-bit registers. AVX2 alone multiplies on 128-bit ones.
    pub fn multiplies_on_ymm(self) -> bool {
        self == Self::Avx2 && std::arch::is_x86_feature_detected!("vpclmulqdq")
    }
}

/// The level a process runs: the one `forced` names when it is given, else the most demanding
/// one that `supported` admits.
///
/// # Errors
/// A forced value that names no level, or names one that `supported` does not admit.
pub fn select(forced: Option<&str>, supported: impl Fn(Level) -> bool) -> Result<Level, String> {
    let Some(name) = forced else {
        return Ok(Level::ALL
            .into_iter()
            .rev()
            .find(|&level| supported(level))
            .unwrap_or(Level::Portable));
    };
    let Some(level) = Level::ALL.into_iter().find(|level| level.name() == name) else {
        return Err(format!(
            "{LEVEL_VARIABLE}={name}: not one of portable, pclmul, avx2, avx512"
        ));
    };
    if supported(level) {
        Ok(level)
    } else {
        Err(format!(
            "{LEVEL_VARIABLE}={name}: this CPU lacks a feature the level needs ({})",
            level.features()
        ))
    }
}

fn level_for(forced: Option<&str>, strict: bool) -> Level {
    kernel_level(
        LEVEL_VARIABLE,
        forced,
        strict,
        |name| select(name, Level::supported),
        Level::Portable,
    )
}

/// The process caches the detected level unless a supported override is set.
///
/// # Panics
/// In unit tests only, an invalid or unsupported override panics.
pub fn level() -> Level {
    static LEVEL: OnceLock<Level> = OnceLock::new();
    *LEVEL.get_or_init(|| level_for(None, cfg!(test)))
}

/// The level that `select` gives for `forced`, or for the value of `variable` when `forced` is
/// `None`. A value that `select` refuses panics when `strict`, and otherwise counts as unset.
pub(crate) fn kernel_level<L>(
    variable: &str,
    forced: Option<&str>,
    strict: bool,
    select: impl Fn(Option<&str>) -> Result<L, String>,
    portable: L,
) -> L {
    // Tests supply names directly without changing the process environment.
    let value = forced
        .map(std::ffi::OsString::from)
        .or_else(|| std::env::var_os(variable));
    let name = value.as_deref().map(std::ffi::OsStr::to_string_lossy);
    match select(name.as_deref()) {
        Ok(level) => level,
        Err(error) if strict => panic!("{error}"),
        Err(_) => select(None).unwrap_or(portable),
    }
}

#[cfg(test)]
pub(crate) fn check_level_count(checked: usize, expected: usize) {
    match std::env::var("DOVETAIL_REQUIRE_X86_LEVELS").as_deref() {
        Ok("1") => assert_eq!(checked, expected, "a required x86 level did not run"),
        Ok("0") | Err(std::env::VarError::NotPresent) => {}
        _ => panic!("DOVETAIL_REQUIRE_X86_LEVELS must be 0, 1 or unset"),
    }
}

#[cfg(test)]
mod tests {
    use super::{select, Level, LEVEL_VARIABLE};

    #[test]
    #[should_panic(expected = "DOVETAIL_KECCAK_GKR_KERNELS=nonsense")]
    fn unknown_override_panics_in_tests() {
        super::level_for(Some("nonsense"), true);
    }

    #[test]
    fn selection_takes_the_best_supported_level_and_refuses_a_forced_one_it_lacks() {
        let up_to = |top: Level| move |level: Level| (level as usize) <= (top as usize);
        for top in Level::ALL {
            assert_eq!(select(None, up_to(top)), Ok(top));
            for forced in Level::ALL {
                let got = select(Some(forced.name()), up_to(top));
                if (forced as usize) <= (top as usize) {
                    assert_eq!(got, Ok(forced));
                } else {
                    let error = got.unwrap_err();
                    assert!(error.contains(LEVEL_VARIABLE) && error.contains(forced.name()));
                }
            }
        }
        // A CPU with AVX-512 but without GFNI or VPCLMULQDQ does not reach the wide level.
        assert_eq!(
            select(None, |level| level != Level::Avx512),
            Ok(Level::Avx2)
        );
        // AVX2 without a carry-less multiply leaves the portable level only.
        assert_eq!(
            select(None, |level| level == Level::Portable),
            Ok(Level::Portable)
        );
        for name in ["", "AVX2", "avx-512", "native", "auto", "portable "] {
            let fallback = super::level_for(Some(name), false);
            assert_eq!(Ok(fallback), select(None, Level::supported));
            assert!(select(Some(name), |_| true).is_err(), "{name:?}");
        }
        assert!(Level::Portable.supported());
        assert!(select(None, Level::supported).is_ok());
    }
}
