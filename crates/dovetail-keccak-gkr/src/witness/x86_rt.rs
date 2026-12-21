// SPDX-License-Identifier: MIT OR Apache-2.0
//! The transpose of a 64 by 64 bit matrix, its form chosen when the program runs.
//!
//! An `x86_64` build that does not enable AVX-512F, AVX-512VBMI and GFNI at compile time holds
//! this module in place of the compile-time `x86` one of the parent. It carries the transpose at
//! three levels:
//!
//! * `portable`: the portable form of the parent module;
//! * `avx2`: the portable form's swaps on AVX2, four rows to a register;
//! * `avx512`: the form of the compile-time module, on AVX-512F, AVX-512VBMI and GFNI.
//!
//! All levels agree bit for bit. [`level`] reads the choice once: the best level the CPU
//! supports, or the one [`LEVEL_VARIABLE`] names. A transpose asks the CPU nothing: it reads
//! the stored level.

use core::arch::x86_64::{
    __m256i, __m512i, _mm256_and_si256, _mm256_loadu_si256, _mm256_permute2x128_si256,
    _mm256_permute4x64_epi64, _mm256_set1_epi64x, _mm256_setzero_si256, _mm256_shuffle_epi32,
    _mm256_slli_epi64, _mm256_srli_epi64, _mm256_storeu_si256, _mm256_unpacklo_epi64,
    _mm256_xor_si256, _mm512_gf2p8affine_epi64_epi8, _mm512_loadu_si512, _mm512_permutexvar_epi8,
    _mm512_set1_epi64, _mm512_setzero_si512, _mm512_shuffle_i64x2, _mm512_storeu_si512,
    _mm512_unpackhi_epi64, _mm512_unpacklo_epi64,
};
use std::sync::OnceLock;

use super::transpose64_portable;

/// Optional level for tests and same-machine comparisons. See [`level`].
pub(crate) const LEVEL_VARIABLE: &str = "DOVETAIL_TRANSPOSE_KERNELS";

/// A form of the transpose, in increasing order of what it asks of the CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Level {
    /// No CPU feature beyond the build's own.
    Portable,
    /// AVX2.
    Avx2,
    /// AVX-512F, AVX-512VBMI and GFNI.
    Avx512,
}

impl Level {
    /// Every level, the least demanding first.
    pub(crate) const ALL: [Self; 3] = [Self::Portable, Self::Avx2, Self::Avx512];

    /// The value of [`LEVEL_VARIABLE`] that names the level.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Portable => "portable",
            Self::Avx2 => "avx2",
            Self::Avx512 => "avx512",
        }
    }

    /// The CPU features the level's transpose is compiled for.
    pub(crate) const fn features(self) -> &'static str {
        match self {
            Self::Portable => "none",
            Self::Avx2 => "avx2",
            Self::Avx512 => "avx512f, avx512vbmi, gfni",
        }
    }

    /// Whether this CPU, under this operating system, has every feature of the level.
    pub(crate) fn supported(self) -> bool {
        match self {
            Self::Portable => true,
            Self::Avx2 => std::arch::is_x86_feature_detected!("avx2"),
            Self::Avx512 => {
                std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512vbmi")
                    && std::arch::is_x86_feature_detected!("gfni")
            }
        }
    }
}

/// The level a process runs: the one `forced` names when it is given, else the most demanding
/// one that `supported` admits.
///
/// # Errors
/// A forced value that names no level, or names one that `supported` does not admit.
pub(crate) fn select(
    forced: Option<&str>,
    supported: impl Fn(Level) -> bool,
) -> Result<Level, String> {
    let Some(name) = forced else {
        return Ok(Level::ALL
            .into_iter()
            .rev()
            .find(|&level| supported(level))
            .unwrap_or(Level::Portable));
    };
    let Some(level) = Level::ALL.into_iter().find(|level| level.name() == name) else {
        return Err(format!(
            "{LEVEL_VARIABLE}={name}: not one of portable, avx2, avx512"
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
    crate::kernel_level(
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
pub(crate) fn level() -> Level {
    static LEVEL: OnceLock<Level> = OnceLock::new();
    *LEVEL.get_or_init(|| level_for(None, cfg!(test)))
}

/// Transpose a 64 by 64 bit matrix at the level of this process: bit `c` of row `r` becomes
/// bit `r` of row `c`.
pub(crate) fn transpose64(a: &mut [u64; 64]) {
    // `level` admits only a level whose features this CPU has.
    match level() {
        Level::Portable => transpose64_portable(a),
        // SAFETY: the level of the process is one this CPU supports, so it has AVX2.
        Level::Avx2 => unsafe { transpose64_avx2(a) },
        // SAFETY: the level of the process is one this CPU supports, so it has AVX-512F,
        // AVX-512VBMI and GFNI.
        Level::Avx512 => unsafe { transpose64_avx512(a) },
    }
}

/// The portable form's swaps, four rows to a register: rows `k` and `k + j` exchange the
/// `j`-bit halves of each `2j`-bit field. For `j` of 4 and more the two rows lie in two
/// registers; for `j` of 2 they are the two halves of one register and for `j` of 1 the two
/// words of a half.
#[target_feature(enable = "avx2")]
unsafe fn transpose64_avx2(a: &mut [u64; 64]) {
    // SAFETY: the caller has AVX2. Every 32-byte load and store covers four of the 64 rows of
    // `a`; the unaligned intrinsics are used.
    unsafe {
        let mut v: [__m256i; 16] = [_mm256_setzero_si256(); 16];
        for (i, x) in v.iter_mut().enumerate() {
            *x = _mm256_loadu_si256(a.as_ptr().add(4 * i).cast());
        }
        // Registers `i` and `i + d` hold rows `4i ..` and `4i + 4d ..`.
        macro_rules! across {
            ($d:expr, $j:expr, $mask:expr) => {
                let mask = _mm256_set1_epi64x($mask);
                let mut i = 0;
                while i < 16 {
                    if i & $d == 0 {
                        let t = _mm256_and_si256(
                            _mm256_xor_si256(_mm256_srli_epi64::<$j>(v[i]), v[i + $d]),
                            mask,
                        );
                        v[i + $d] = _mm256_xor_si256(v[i + $d], t);
                        v[i] = _mm256_xor_si256(v[i], _mm256_slli_epi64::<$j>(t));
                    }
                    i += 1;
                }
            };
        }
        across!(8, 32, 0x0000_0000_ffff_ffff);
        across!(4, 16, 0x0000_ffff_0000_ffff);
        across!(2, 8, 0x00ff_00ff_00ff_00ff);
        across!(1, 4, 0x0f0f_0f0f_0f0f_0f0f);
        let mask2 = _mm256_set1_epi64x(0x3333_3333_3333_3333);
        let mask1 = _mm256_set1_epi64x(0x5555_5555_5555_5555);
        for x in &mut v {
            // Rows `k, k + 1` are the low half and rows `k + 2, k + 3` the high half: bring
            // the high half under the low one. The words of `t` that count are its low half.
            let partner = _mm256_permute4x64_epi64::<0b01_00_11_10>(*x);
            let t = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi64::<2>(*x), partner), mask2);
            // The low half takes `t << 2`, the high half `t`.
            let t = _mm256_permute2x128_si256::<0x20>(_mm256_slli_epi64::<2>(t), t);
            *x = _mm256_xor_si256(*x, t);
            // Rows `k` and `k + 1` are the two words of a half: swap the words of each half.
            // The words of `t` that count are the low word of each half.
            let partner = _mm256_shuffle_epi32::<0b01_00_11_10>(*x);
            let t = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi64::<1>(*x), partner), mask1);
            // The low word of a half takes `t << 1`, the high word `t`.
            let t = _mm256_unpacklo_epi64(_mm256_slli_epi64::<1>(t), t);
            *x = _mm256_xor_si256(*x, t);
        }
        for (i, x) in v.iter().enumerate() {
            _mm256_storeu_si256(a.as_mut_ptr().add(4 * i).cast(), *x);
        }
    }
}

/// Byte `8 * b + j` of a group of eight rows gathered: byte `b` of row `7 - j`, so that a word
/// holds an 8 by 8 block, rows reversed as the affine map reads its matrix.
const GATHER: [u8; 64] = {
    let mut idx = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        idx[i] = ((7 - i % 8) * 8 + i / 8) as u8;
        i += 1;
    }
    idx
};

/// The register of group `g` after the word transpose: groups 0, 1, 4, 5, 2, 3, 6, 7.
const ORDER: [usize; 8] = [0, 1, 4, 5, 2, 3, 6, 7];

/// Byte `8 * c + g` of eight output rows: byte `c` of group `g`'s word.
const SCATTER: [u8; 64] = {
    let mut idx = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        idx[i] = (8 * ORDER[i % 8] + i / 8) as u8;
        i += 1;
    }
    idx
};

/// The form of the parent's compile-time module: an 8 by 8 grid of 8 by 8 blocks: a block's
/// bytes gathered into a word, its bits transposed there by an affine map, then the grid
/// transposed, words across registers and bytes within them.
#[allow(
    clippy::needless_range_loop,
    reason = "The loops move words between registers with distinct index roles."
)]
#[target_feature(enable = "avx512f,avx512vbmi,gfni")]
unsafe fn transpose64_avx512(a: &mut [u64; 64]) {
    // SAFETY: the caller has AVX-512F, AVX-512VBMI and GFNI. Every 64-byte access lies in `a`,
    // GATHER or SCATTER; the unaligned intrinsics are used.
    unsafe {
        let unit = _mm512_set1_epi64(0x8040_2010_0804_0201_u64.cast_signed());
        let gather = _mm512_loadu_si512(GATHER.as_ptr().cast());
        // Word `b` of register `g`: the transposed block of rows `8 * g ..` and byte `b`.
        let mut w: [__m512i; 8] = [_mm512_setzero_si512(); 8];
        for (g, x) in w.iter_mut().enumerate() {
            let rows = _mm512_loadu_si512(a.as_ptr().add(8 * g).cast());
            *x = _mm512_gf2p8affine_epi64_epi8::<0>(unit, _mm512_permutexvar_epi8(gather, rows));
        }
        // Word `b` of every register into register `b`: halves, quarters, then words.
        let mut r = w;
        for g in 0..4 {
            r[g] = _mm512_shuffle_i64x2::<0b01_00_01_00>(w[g], w[g + 4]);
            r[g + 4] = _mm512_shuffle_i64x2::<0b11_10_11_10>(w[g], w[g + 4]);
        }
        let mut q = r;
        for g in [0, 1, 4, 5] {
            q[g] = _mm512_shuffle_i64x2::<0b10_00_10_00>(r[g], r[g + 2]);
            q[g + 2] = _mm512_shuffle_i64x2::<0b11_01_11_01>(r[g], r[g + 2]);
        }
        let scatter = _mm512_loadu_si512(SCATTER.as_ptr().cast());
        for b in (0..8).step_by(2) {
            let (lo, hi) = (
                _mm512_unpacklo_epi64(q[b], q[b + 1]),
                _mm512_unpackhi_epi64(q[b], q[b + 1]),
            );
            _mm512_storeu_si512(
                a.as_mut_ptr().add(8 * b).cast(),
                _mm512_permutexvar_epi8(scatter, lo),
            );
            _mm512_storeu_si512(
                a.as_mut_ptr().add(8 * b + 8).cast(),
                _mm512_permutexvar_epi8(scatter, hi),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        select, transpose64, transpose64_avx2, transpose64_avx512, transpose64_portable, Level,
        LEVEL_VARIABLE,
    };
    use crate::primitives::test_rng::Rng;

    type Transpose = unsafe fn(&mut [u64; 64]);

    /// The transposes of the levels but the portable one.
    fn kernels() -> [(Level, Transpose); 2] {
        [
            (Level::Avx2, transpose64_avx2),
            (Level::Avx512, transpose64_avx512),
        ]
    }

    fn check_level_count(checked: usize, expected: usize) {
        match std::env::var("DOVETAIL_REQUIRE_X86_LEVELS").as_deref() {
            Ok("1") => assert_eq!(checked, expected, "a required x86 level did not run"),
            Ok("0") | Err(std::env::VarError::NotPresent) => {}
            _ => panic!("DOVETAIL_REQUIRE_X86_LEVELS must be 0, 1 or unset"),
        }
    }

    /// Zero, all ones, the identity and its mirror, one full row, one full column, the two
    /// alternating patterns by row and by column, every single bit, then random matrices.
    fn matrices(seed: u64) -> Vec<[u64; 64]> {
        let mut rng = Rng::new(seed);
        let mut cases = vec![
            [0u64; 64],
            [u64::MAX; 64],
            std::array::from_fn(|r| 1 << r),
            std::array::from_fn(|r| 1 << (63 - r)),
            [0x5555_5555_5555_5555; 64],
            [0xaaaa_aaaa_aaaa_aaaa; 64],
            std::array::from_fn(|r| if r % 2 == 0 { u64::MAX } else { 0 }),
            std::array::from_fn(|r| if r % 2 == 0 { 0 } else { u64::MAX }),
        ];
        for line in [0, 1, 31, 32, 62, 63] {
            let mut row = [0u64; 64];
            row[line] = u64::MAX;
            cases.push(row);
            cases.push([1 << line; 64]);
        }
        for bit in 0..64 * 64 {
            let mut one = [0u64; 64];
            one[bit / 64] = 1 << (bit % 64);
            cases.push(one);
        }
        for _ in 0..256 {
            cases.push(std::array::from_fn(|_| rng.next_u64()));
        }
        cases
    }

    /// Whether `transpose` agrees with the portable transpose on every case.
    fn agrees(transpose: Transpose) -> bool {
        matrices(2941).iter().all(|a| {
            let (mut got, mut want) = (*a, *a);
            // SAFETY: the callers pass transposes of levels this CPU supports.
            unsafe { transpose(&mut got) };
            transpose64_portable(&mut want);
            got == want
        })
    }

    #[test]
    fn every_supported_level_matches_the_portable_transpose() {
        let mut checked = 0;
        for (level, transpose) in kernels() {
            if !level.supported() {
                println!("x86_rt: transpose: level {} not on this CPU", level.name());
                continue;
            }
            assert!(agrees(transpose), "level {}", level.name());
            checked += 1;
        }
        println!("x86_rt: transpose: {checked} levels checked of 2");
        check_level_count(checked, 2);
    }

    /// The portable transpose is the transpose: the comparison above stands on it.
    #[test]
    fn the_portable_transpose_moves_bit_c_of_row_r_to_bit_r_of_row_c() {
        let mut rng = Rng::new(77);
        for _ in 0..8 {
            let a: [u64; 64] = std::array::from_fn(|_| rng.next_u64());
            let mut t = a;
            transpose64_portable(&mut t);
            for (r, &row) in a.iter().enumerate() {
                for (c, &column) in t.iter().enumerate() {
                    assert_eq!(column >> r & 1, row >> c & 1);
                }
            }
        }
    }

    /// A transpose that is wrong in one bit: the top bit of the last row, flipped.
    unsafe fn wrong_last_bit(a: &mut [u64; 64]) {
        transpose64_portable(a);
        a[63] ^= 1 << 63;
    }

    /// A transpose that is wrong in one bit, and only for one matrix: the single bit that the
    /// transpose moves to bit 0 of row 1.
    unsafe fn wrong_for_one_matrix(a: &mut [u64; 64]) {
        let only = a[0] == 2 && a[1..].iter().all(|&row| row == 0);
        transpose64_portable(a);
        if only {
            a[1] ^= 1;
        }
    }

    /// The controls of the comparison: it fails for a transpose wrong in one bit, also when
    /// only one case shows it, and it passes for the portable transpose itself.
    #[test]
    fn a_transpose_wrong_in_one_bit_fails_the_comparison() {
        unsafe fn right(a: &mut [u64; 64]) {
            transpose64_portable(a);
        }
        assert!(agrees(right));
        assert!(!agrees(wrong_last_bit));
        assert!(!agrees(wrong_for_one_matrix));
    }

    /// The transpose of the process is the portable one at whatever level the process runs.
    #[test]
    fn the_transpose_of_the_process_matches_the_portable_one() {
        for a in matrices(5519) {
            let (mut got, mut want) = (a, a);
            transpose64(&mut got);
            transpose64_portable(&mut want);
            assert_eq!(got, want);
        }
    }

    #[test]
    #[should_panic(expected = "DOVETAIL_TRANSPOSE_KERNELS=nonsense")]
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
        // A CPU with AVX-512F but without AVX-512VBMI or GFNI does not reach the wide level.
        assert_eq!(
            select(None, |level| level != Level::Avx512),
            Ok(Level::Avx2)
        );
        assert_eq!(
            select(None, |level| level == Level::Portable),
            Ok(Level::Portable)
        );
        for name in [
            "",
            "AVX2",
            "avx-512",
            "pclmul",
            "native",
            "auto",
            "portable ",
        ] {
            let fallback = super::level_for(Some(name), false);
            assert_eq!(Ok(fallback), select(None, Level::supported));
            assert!(select(Some(name), |_| true).is_err(), "{name:?}");
        }
        assert!(Level::Portable.supported());
        assert!(select(None, Level::supported).is_ok());
    }
}
