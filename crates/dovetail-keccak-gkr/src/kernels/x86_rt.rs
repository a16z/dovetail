// SPDX-License-Identifier: MIT OR Apache-2.0
//! The kernels of the layer prover's two bit-level passes, chosen when the program runs.
//!
//! An `x86_64` build that does not enable AVX-512BW, VPCLMULQDQ and GFNI at compile time holds
//! this module in place of the compile-time `x86` one. It carries the kernels at four levels:
//!
//! * `portable`: the portable kernels of the parent module, the only ones a CPU without a
//!   carry-less multiply can run;
//! * `pclmul`: the products and the weighted sums on PCLMULQDQ, two packs to a 128-bit register;
//! * `avx2`: the same kernels compiled for AVX2 and PCLMULQDQ. AVX2 has no carry-less multiply of
//!   its own, so the products stay on 128-bit registers and AVX2 serves the loops around them;
//! * `avx512`: the wide kernels of the compile-time module, on AVX-512F, AVX-512BW, VPCLMULQDQ
//!   and GFNI, eight packs to a register.
//!
//! All levels agree bit for bit. [`level`] reads the choice once: the best level the CPU
//! supports, or the one [`LEVEL_VARIABLE`] names. The callers take it once per pass and enter
//! one kernel per block, so no product asks the CPU anything.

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
    /// AVX2 and PCLMULQDQ.
    Avx2,
    /// AVX-512F, AVX-512BW, VPCLMULQDQ, GFNI and PCLMULQDQ.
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

    /// The CPU features the level's kernels are compiled for.
    pub const fn features(self) -> &'static str {
        match self {
            Self::Portable => "none",
            Self::Pclmul => "pclmulqdq",
            Self::Avx2 => "avx2, pclmulqdq",
            Self::Avx512 => "avx512f, avx512bw, vpclmulqdq, gfni, pclmulqdq",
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
                    && std::arch::is_x86_feature_detected!("vpclmulqdq")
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
pub fn level() -> Level {
    static LEVEL: OnceLock<Level> = OnceLock::new();
    *LEVEL.get_or_init(|| level_for(None, cfg!(test)))
}

/// The kernels on 128-bit registers, compiled for one feature set.
macro_rules! narrow_kernels {
    ($module:ident, $features:literal) => {
        pub mod $module {
            use core::arch::x86_64::{
                __m128i, _mm_clmulepi64_si128, _mm_loadl_epi64, _mm_loadu_si128, _mm_set1_epi64x,
                _mm_setzero_si128, _mm_storeu_si128, _mm_unpacklo_epi32, _mm_unpacklo_epi64,
                _mm_xor_si128,
            };

            use super::super::{
                embed_portable, SkipAcc, BLOCK_WORDS, FIELD_WORDS, MIXED_PADDED, PACKS, RMFE,
            };

            /// The 32 packs of a block position, embedded by the byte tables.
            #[inline]
            #[target_feature(enable = $features)]
            pub unsafe fn embed(words: &[u64; BLOCK_WORDS]) -> [u32; PACKS] {
                embed_portable(words)
            }

            /// Two packs, a word each.
            #[inline]
            #[target_feature(enable = $features)]
            unsafe fn load(p: *const u32) -> __m128i {
                // SAFETY: the caller provides two readable u32s at p; the load is unaligned.
                unsafe { _mm_unpacklo_epi32(_mm_loadl_epi64(p.cast()), _mm_setzero_si128()) }
            }

            /// The unprojected `chi` of 32 packs: `ones * (a + c) + b * c`.
            #[inline]
            #[target_feature(enable = $features)]
            pub unsafe fn products(
                a: &[u32; PACKS],
                b: &[u32; PACKS],
                c: &[u32; PACKS],
            ) -> [u64; PACKS] {
                // SAFETY: each pair reads two of PACKS elements and writes two outputs.
                unsafe {
                    let ones = _mm_set1_epi64x(i64::from(RMFE.ones));
                    let mut out = [0u64; PACKS];
                    for pair in 0..PACKS / 2 {
                        let (za, zb, zc) = (
                            load(a.as_ptr().add(2 * pair)),
                            load(b.as_ptr().add(2 * pair)),
                            load(c.as_ptr().add(2 * pair)),
                        );
                        let linear = _mm_xor_si128(za, zc);
                        let even = _mm_xor_si128(
                            _mm_clmulepi64_si128(zb, zc, 0x00),
                            _mm_clmulepi64_si128(linear, ones, 0x00),
                        );
                        let odd = _mm_xor_si128(
                            _mm_clmulepi64_si128(zb, zc, 0x11),
                            _mm_clmulepi64_si128(linear, ones, 0x01),
                        );
                        _mm_storeu_si128(
                            out.as_mut_ptr().add(2 * pair).cast(),
                            _mm_unpacklo_epi64(even, odd),
                        );
                    }
                    out
                }
            }

            /// One row of five positions: for every pattern,
            /// `acc[p] += sum over x of weights[x] * e[x + 1][p] * e[x + 2][p]`.
            ///
            /// A pair of patterns is one register: entry `2 * lane` of a run of eight goes to
            /// lane `lane` of the run's first accumulator and entry `2 * lane + 1` to that lane
            /// of its second, as [`SkipAcc::get`] reads them.
            #[inline]
            #[target_feature(enable = $features)]
            pub unsafe fn skip_row(
                acc: &mut SkipAcc,
                e: &[[u32; MIXED_PADDED]; 5],
                weights: [&[u64; FIELD_WORDS]; 5],
            ) {
                // SAFETY: MIXED_PADDED is a multiple of eight, so each load covers one pair of
                // a run; each accumulator access is one u128 of a Lanes value, through the
                // exclusive reference.
                unsafe {
                    let mut w = [[_mm_setzero_si128(); FIELD_WORDS]; 5];
                    for (wide, weight) in w.iter_mut().zip(weights) {
                        for (lane, &word) in wide.iter_mut().zip(weight) {
                            *lane = _mm_set1_epi64x(word.cast_signed());
                        }
                    }
                    for run in 0..MIXED_PADDED / 8 {
                        for lane in 0..4 {
                            let mut z = [_mm_setzero_si128(); 5];
                            for (packs, position) in z.iter_mut().zip(e) {
                                *packs = load(position.as_ptr().add(8 * run + 2 * lane));
                            }
                            let mut sums = [[_mm_setzero_si128(); 2]; FIELD_WORDS];
                            for x in 0..5 {
                                let (zb, zc) = (z[(x + 1) % 5], z[(x + 2) % 5]);
                                let even = _mm_clmulepi64_si128(zb, zc, 0x00);
                                let odd = _mm_clmulepi64_si128(zb, zc, 0x11);
                                for (sum, &weight) in sums.iter_mut().zip(&w[x]) {
                                    sum[0] = _mm_xor_si128(
                                        sum[0],
                                        _mm_clmulepi64_si128(even, weight, 0x00),
                                    );
                                    sum[1] = _mm_xor_si128(
                                        sum[1],
                                        _mm_clmulepi64_si128(odd, weight, 0x00),
                                    );
                                }
                            }
                            for (half, sum) in acc.0.iter_mut().zip(&sums) {
                                for (lanes, &value) in half[2 * run..][..2].iter_mut().zip(sum) {
                                    let p = lanes.0.as_mut_ptr().add(lane).cast::<__m128i>();
                                    _mm_storeu_si128(p, _mm_xor_si128(_mm_loadu_si128(p), value));
                                }
                            }
                        }
                    }
                }
            }
        }
    };
}

narrow_kernels!(pclmul, "pclmulqdq");

/// AVX2 kernels: 256-bit `vpshufb` nibble `embed`, plus 128-bit `pclmulqdq` and optional
/// 256-bit `vpclmulqdq` fast paths for `products` and `skip_row`.
pub mod avx2 {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm256_and_si256, _mm256_broadcastsi128_si256, _mm256_clmulepi64_epi128,
        _mm256_cvtepu32_epi64, _mm256_loadu_si256, _mm256_permute2x128_si256,
        _mm256_permute4x64_epi64, _mm256_set1_epi64x, _mm256_set1_epi8, _mm256_setr_epi8,
        _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_srli_epi16, _mm256_storeu_si256,
        _mm256_unpackhi_epi16, _mm256_unpackhi_epi64, _mm256_unpackhi_epi8, _mm256_unpacklo_epi16,
        _mm256_unpacklo_epi64, _mm256_unpacklo_epi8, _mm256_xor_si256, _mm_clmulepi64_si128,
        _mm_loadl_epi64, _mm_loadu_si128, _mm_set1_epi64x, _mm_setzero_si128, _mm_storeu_si128,
        _mm_unpacklo_epi32, _mm_unpacklo_epi64, _mm_xor_si128,
    };

    use super::super::{SkipAcc, BLOCK_WORDS, FIELD_WORDS, MIXED_PADDED, PACKS, RMFE};

    /// Byte `k` of the embedding of each nibble of a pack: table `4 * k + n` is nibble `n`.
    static NIBBLES: [[u8; 16]; 12] = {
        let mut tables = [[0u8; 16]; 12];
        let mut i = 0;
        while i < 12 {
            let (k, n) = (i / 4, i % 4);
            let mut v = 0;
            while v < 16 {
                let mut e = 0;
                let mut b = 0;
                while b < 4 {
                    if v >> b & 1 == 1 {
                        e ^= RMFE.emb[4 * n + b];
                    }
                    b += 1;
                }
                tables[i][v] = (e >> (8 * k)) as u8;
                v += 1;
            }
            i += 1;
        }
        tables
    };

    /// The 32 packs of a block position, embedded with AVX2 `vpshufb` nibble lookups.
    #[inline]
    #[target_feature(enable = "avx2,pclmulqdq")]
    pub unsafe fn embed(words: &[u64; BLOCK_WORDS]) -> [u32; PACKS] {
        // SAFETY: `words` is 64 bytes (`2 * 32`); `out` is 128 bytes (`4 * 32`); `NIBBLES` has 12x16 bytes.
        unsafe {
            let v0 = _mm256_loadu_si256(words.as_ptr().cast());
            let v1 = _mm256_loadu_si256(words.as_ptr().add(4).cast());
            let deint = _mm256_setr_epi8(
                0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4, 6, 8, 10, 12, 14, 1,
                3, 5, 7, 9, 11, 13, 15,
            );
            let s0 = _mm256_shuffle_epi8(v0, deint);
            let s1 = _mm256_shuffle_epi8(v1, deint);
            // Order inside each register: packs [0..8, 16..24, 8..16, 24..32].
            let lo_b = _mm256_unpacklo_epi64(s0, s1);
            let hi_b = _mm256_unpackhi_epi64(s0, s1);
            let mask = _mm256_set1_epi8(0x0f);
            let n0 = _mm256_and_si256(lo_b, mask);
            let n1 = _mm256_and_si256(_mm256_srli_epi16::<4>(lo_b), mask);
            let n2 = _mm256_and_si256(hi_b, mask);
            let n3 = _mm256_and_si256(_mm256_srli_epi16::<4>(hi_b), mask);

            let lut = |idx: usize| {
                _mm256_broadcastsi128_si256(_mm_loadu_si128(NIBBLES[idx].as_ptr().cast()))
            };
            let byte = |k: usize| {
                let p0 = _mm256_xor_si256(
                    _mm256_shuffle_epi8(lut(4 * k), n0),
                    _mm256_shuffle_epi8(lut(4 * k + 1), n1),
                );
                let p1 = _mm256_xor_si256(
                    _mm256_shuffle_epi8(lut(4 * k + 2), n2),
                    _mm256_shuffle_epi8(lut(4 * k + 3), n3),
                );
                // Reorder [0..8, 16..24, 8..16, 24..32] -> linear [0..32].
                _mm256_permute4x64_epi64::<0xd8>(_mm256_xor_si256(p0, p1))
            };
            let b0 = byte(0);
            let b1 = byte(1);
            let b2 = byte(2);
            let z = _mm256_setzero_si256();

            // Interleave 32 bytes (b0, b1, b2, 0) into 32 u32s in order 0..32.
            let lo16_a = _mm256_unpacklo_epi8(b0, b1); // lanes: [0..8 | 16..24]
            let lo16_b = _mm256_unpackhi_epi8(b0, b1); // lanes: [8..16 | 24..32]
            let hi16_a = _mm256_unpacklo_epi8(b2, z);
            let hi16_b = _mm256_unpackhi_epi8(b2, z);

            let q0 = _mm256_unpacklo_epi16(lo16_a, hi16_a); // [0..4 | 16..20]
            let q1 = _mm256_unpackhi_epi16(lo16_a, hi16_a); // [4..8 | 20..24]
            let q2 = _mm256_unpacklo_epi16(lo16_b, hi16_b); // [8..12 | 24..28]
            let q3 = _mm256_unpackhi_epi16(lo16_b, hi16_b); // [12..16 | 28..32]

            let mut out = [0u32; PACKS];
            let p = out.as_mut_ptr();
            _mm256_storeu_si256(p.cast(), _mm256_permute2x128_si256::<0x20>(q0, q1));
            _mm256_storeu_si256(p.add(8).cast(), _mm256_permute2x128_si256::<0x20>(q2, q3));
            _mm256_storeu_si256(p.add(16).cast(), _mm256_permute2x128_si256::<0x31>(q0, q1));
            _mm256_storeu_si256(p.add(24).cast(), _mm256_permute2x128_si256::<0x31>(q2, q3));
            out
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,pclmulqdq")]
    unsafe fn load128(p: *const u32) -> __m128i {
        // SAFETY: caller provides two readable u32s at p.
        unsafe { _mm_unpacklo_epi32(_mm_loadl_epi64(p.cast()), _mm_setzero_si128()) }
    }

    /// The unprojected `chi` of 32 packs using 128-bit `pclmulqdq`.
    #[inline]
    #[target_feature(enable = "avx2,pclmulqdq")]
    pub unsafe fn products(a: &[u32; PACKS], b: &[u32; PACKS], c: &[u32; PACKS]) -> [u64; PACKS] {
        // SAFETY: each pair reads 2 of PACKS elements and writes 2 outputs.
        unsafe {
            let ones = _mm_set1_epi64x(i64::from(RMFE.ones));
            let mut out = [0u64; PACKS];
            for pair in 0..PACKS / 2 {
                let (za, zb, zc) = (
                    load128(a.as_ptr().add(2 * pair)),
                    load128(b.as_ptr().add(2 * pair)),
                    load128(c.as_ptr().add(2 * pair)),
                );
                let linear = _mm_xor_si128(za, zc);
                let even = _mm_xor_si128(
                    _mm_clmulepi64_si128::<0x00>(zb, zc),
                    _mm_clmulepi64_si128::<0x00>(linear, ones),
                );
                let odd = _mm_xor_si128(
                    _mm_clmulepi64_si128::<0x11>(zb, zc),
                    _mm_clmulepi64_si128::<0x01>(linear, ones),
                );
                _mm_storeu_si128(
                    out.as_mut_ptr().add(2 * pair).cast(),
                    _mm_unpacklo_epi64(even, odd),
                );
            }
            out
        }
    }

    /// The unprojected `chi` of 32 packs using 256-bit `vpclmulqdq` (4 packs/iter).
    #[inline]
    #[target_feature(enable = "avx2,vpclmulqdq")]
    pub unsafe fn products_vpclmul(
        a: &[u32; PACKS],
        b: &[u32; PACKS],
        c: &[u32; PACKS],
    ) -> [u64; PACKS] {
        // SAFETY: each group reads 4 of PACKS elements and writes 4 outputs.
        unsafe {
            let ones = _mm256_set1_epi64x(i64::from(RMFE.ones));
            let mut out = [0u64; PACKS];
            for g in 0..PACKS / 4 {
                let za = _mm256_cvtepu32_epi64(_mm_loadu_si128(a.as_ptr().add(4 * g).cast()));
                let zb = _mm256_cvtepu32_epi64(_mm_loadu_si128(b.as_ptr().add(4 * g).cast()));
                let zc = _mm256_cvtepu32_epi64(_mm_loadu_si128(c.as_ptr().add(4 * g).cast()));
                let linear = _mm256_xor_si256(za, zc);
                let even = _mm256_xor_si256(
                    _mm256_clmulepi64_epi128::<0x00>(zb, zc),
                    _mm256_clmulepi64_epi128::<0x00>(linear, ones),
                );
                let odd = _mm256_xor_si256(
                    _mm256_clmulepi64_epi128::<0x11>(zb, zc),
                    _mm256_clmulepi64_epi128::<0x01>(linear, ones),
                );
                _mm256_storeu_si256(
                    out.as_mut_ptr().add(4 * g).cast(),
                    _mm256_unpacklo_epi64(even, odd),
                );
            }
            out
        }
    }

    /// One row of five positions using 128-bit `pclmulqdq`.
    #[inline]
    #[target_feature(enable = "avx2,pclmulqdq")]
    pub unsafe fn skip_row(
        acc: &mut SkipAcc,
        e: &[[u32; MIXED_PADDED]; 5],
        weights: [&[u64; FIELD_WORDS]; 5],
    ) {
        // SAFETY: MIXED_PADDED is a multiple of eight; each load covers one pair of a run.
        unsafe {
            let mut w = [[_mm_setzero_si128(); FIELD_WORDS]; 5];
            for (wide, weight) in w.iter_mut().zip(weights) {
                for (lane, &word) in wide.iter_mut().zip(weight) {
                    *lane = _mm_set1_epi64x(word.cast_signed());
                }
            }
            for run in 0..MIXED_PADDED / 8 {
                for lane in 0..4 {
                    let mut z = [_mm_setzero_si128(); 5];
                    for (packs, position) in z.iter_mut().zip(e) {
                        *packs = load128(position.as_ptr().add(8 * run + 2 * lane));
                    }
                    let mut sums = [[_mm_setzero_si128(); 2]; FIELD_WORDS];
                    for x in 0..5 {
                        let (zb, zc) = (z[(x + 1) % 5], z[(x + 2) % 5]);
                        let even = _mm_clmulepi64_si128::<0x00>(zb, zc);
                        let odd = _mm_clmulepi64_si128::<0x11>(zb, zc);
                        for (sum, &weight) in sums.iter_mut().zip(&w[x]) {
                            sum[0] = _mm_xor_si128(sum[0], _mm_clmulepi64_si128::<0x00>(even, weight));
                            sum[1] = _mm_xor_si128(sum[1], _mm_clmulepi64_si128::<0x00>(odd, weight));
                        }
                    }
                    for (half, sum) in acc.0.iter_mut().zip(&sums) {
                        for (lanes, &value) in half[2 * run..][..2].iter_mut().zip(sum) {
                            let p = lanes.0.as_mut_ptr().add(lane).cast::<__m128i>();
                            _mm_storeu_si128(p, _mm_xor_si128(_mm_loadu_si128(p), value));
                        }
                    }
                }
            }
        }
    }

    /// One row of five positions using 256-bit `vpclmulqdq` (4 packs/iter).
    #[inline]
    #[target_feature(enable = "avx2,vpclmulqdq")]
    pub unsafe fn skip_row_vpclmul(
        acc: &mut SkipAcc,
        e: &[[u32; MIXED_PADDED]; 5],
        weights: [&[u64; FIELD_WORDS]; 5],
    ) {
        // SAFETY: MIXED_PADDED is a multiple of eight; each sub covers 4 u32s (2 u128s per lane).
        unsafe {
            let mut w = [[_mm256_setzero_si256(); FIELD_WORDS]; 5];
            for (wide, weight) in w.iter_mut().zip(weights) {
                for (lane, &word) in wide.iter_mut().zip(weight) {
                    *lane = _mm256_set1_epi64x(word.cast_signed());
                }
            }
            for run in 0..MIXED_PADDED / 8 {
                for sub in 0..2 {
                    let mut z = [_mm256_setzero_si256(); 5];
                    for (packs, position) in z.iter_mut().zip(e) {
                        *packs = _mm256_cvtepu32_epi64(_mm_loadu_si128(
                            position.as_ptr().add(8 * run + 4 * sub).cast(),
                        ));
                    }
                    let mut sums = [[_mm256_setzero_si256(); 2]; FIELD_WORDS];
                    for x in 0..5 {
                        let (zb, zc) = (z[(x + 1) % 5], z[(x + 2) % 5]);
                        let even = _mm256_clmulepi64_epi128::<0x00>(zb, zc);
                        let odd = _mm256_clmulepi64_epi128::<0x11>(zb, zc);
                        for (sum, &weight) in sums.iter_mut().zip(&w[x]) {
                            sum[0] = _mm256_xor_si256(
                                sum[0],
                                _mm256_clmulepi64_epi128::<0x00>(even, weight),
                            );
                            sum[1] = _mm256_xor_si256(
                                sum[1],
                                _mm256_clmulepi64_epi128::<0x00>(odd, weight),
                            );
                        }
                    }
                    for (half, sum) in acc.0.iter_mut().zip(&sums) {
                        for (lanes, &value) in half[2 * run..][..2].iter_mut().zip(sum) {
                            #[allow(clippy::cast_ptr_alignment)]
                            let p = lanes.0.as_mut_ptr().add(2 * sub).cast::<__m256i>();
                            _mm256_storeu_si256(p, _mm256_xor_si256(_mm256_loadu_si256(p), value));
                        }
                    }
                }
            }
        }
    }
}

/// The kernels on 512-bit registers: those of the compile-time `x86` module of the parent, with
/// their features enabled on each function in place of the whole build.
pub mod avx512 {
    use core::arch::x86_64::{
        __m512i, _mm256_loadu_si256, _mm512_and_si512, _mm512_clmulepi64_epi128,
        _mm512_cvtepu32_epi64, _mm512_gf2p8affine_epi64_epi8, _mm512_load_si512,
        _mm512_loadu_si512, _mm512_or_si512, _mm512_permutex2var_epi64, _mm512_set1_epi16,
        _mm512_set1_epi64, _mm512_setr_epi64, _mm512_setzero_si512, _mm512_slli_epi16,
        _mm512_srli_epi16, _mm512_store_si512, _mm512_storeu_si512, _mm512_ternarylogic_epi64,
        _mm512_unpackhi_epi16, _mm512_unpacklo_epi16, _mm512_unpacklo_epi64, _mm512_xor_si512,
    };

    use super::super::{Lanes, SkipAcc, BLOCK_WORDS, FIELD_WORDS, MIXED_PADDED, PACKS, RMFE};

    /// The matrices sending a pack's low and high byte to each byte of its embedding. An affine
    /// byte map reads output bit `t` off matrix byte `7 - t`.
    const MATRICES: [[i64; 3]; 2] = {
        let mut out = [[0; 3]; 2];
        let mut half = 0;
        while half < 2 {
            let mut k = 0;
            while k < 3 {
                let mut matrix = 0u64;
                let mut t = 0;
                while t < 8 {
                    let mut row = 0u64;
                    let mut i = 0;
                    while i < 8 {
                        row |= ((RMFE.emb[8 * half + i] >> (8 * k + t) & 1) as u64) << i;
                        i += 1;
                    }
                    matrix |= row << (8 * (7 - t));
                    t += 1;
                }
                out[half][k] = matrix.cast_signed();
                k += 1;
            }
            half += 1;
        }
        out
    };

    /// The 32 packs of a block position, embedded.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,vpclmulqdq,gfni,pclmulqdq")]
    pub unsafe fn embed(words: &[u64; BLOCK_WORDS]) -> [u32; PACKS] {
        // SAFETY: the input is 64 bytes and the two unaligned output stores each cover 16 of
        // PACKS u32s.
        unsafe {
            let m = &MATRICES;
            let v = _mm512_loadu_si512(words.as_ptr().cast());
            // Byte `k` of the embedding, in the low byte of each pack's 16 bits.
            let byte = |k: usize| {
                let lo = _mm512_gf2p8affine_epi64_epi8(v, _mm512_set1_epi64(m[0][k]), 0);
                let hi = _mm512_gf2p8affine_epi64_epi8(v, _mm512_set1_epi64(m[1][k]), 0);
                _mm512_and_si512(
                    _mm512_xor_si512(lo, _mm512_srli_epi16(hi, 8)),
                    _mm512_set1_epi16(0x00ff),
                )
            };
            let low = _mm512_or_si512(byte(0), _mm512_slli_epi16(byte(1), 8));
            let high = byte(2);
            // Interleaving the halves leaves each lane's four low packs, then its four high ones.
            let (first, second) = (
                _mm512_unpacklo_epi16(low, high),
                _mm512_unpackhi_epi16(low, high),
            );
            let mut out = [0u32; PACKS];
            let order = |from: i64| {
                _mm512_setr_epi64(
                    from,
                    from + 1,
                    8 + from,
                    9 + from,
                    from + 2,
                    from + 3,
                    10 + from,
                    11 + from,
                )
            };
            _mm512_storeu_si512(
                out.as_mut_ptr().cast(),
                _mm512_permutex2var_epi64(first, order(0), second),
            );
            _mm512_storeu_si512(
                out.as_mut_ptr().add(16).cast(),
                _mm512_permutex2var_epi64(first, order(4), second),
            );
            out
        }
    }

    /// Eight packs, a word each.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,vpclmulqdq,gfni,pclmulqdq")]
    unsafe fn load(p: *const u32) -> __m512i {
        // SAFETY: the caller provides eight readable u32s at p; the load is unaligned.
        unsafe { _mm512_cvtepu32_epi64(_mm256_loadu_si256(p.cast())) }
    }

    /// The unprojected `chi` of 32 packs: `ones * (a + c) + b * c`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,vpclmulqdq,gfni,pclmulqdq")]
    pub unsafe fn products(a: &[u32; PACKS], b: &[u32; PACKS], c: &[u32; PACKS]) -> [u64; PACKS] {
        // SAFETY: each group reads eight of PACKS elements and writes eight outputs.
        unsafe {
            let ones = _mm512_set1_epi64(i64::from(RMFE.ones));
            let mut out = [0u64; PACKS];
            for g in 0..4 {
                let (za, zb, zc) = (
                    load(a.as_ptr().add(8 * g)),
                    load(b.as_ptr().add(8 * g)),
                    load(c.as_ptr().add(8 * g)),
                );
                let linear = _mm512_xor_si512(za, zc);
                let even = _mm512_xor_si512(
                    _mm512_clmulepi64_epi128(zb, zc, 0x00),
                    _mm512_clmulepi64_epi128(linear, ones, 0x00),
                );
                let odd = _mm512_xor_si512(
                    _mm512_clmulepi64_epi128(zb, zc, 0x11),
                    _mm512_clmulepi64_epi128(linear, ones, 0x01),
                );
                _mm512_storeu_si512(
                    out.as_mut_ptr().add(8 * g).cast(),
                    _mm512_unpacklo_epi64(even, odd),
                );
            }
            out
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,vpclmulqdq,gfni,pclmulqdq")]
    unsafe fn add(acc: &mut Lanes, x: __m512i) {
        // SAFETY: Lanes is 64-byte aligned and contains exactly 64 bytes; the load and store
        // use its exclusive reference.
        unsafe {
            let p = std::ptr::from_mut::<Lanes>(acc).cast();
            _mm512_store_si512(p, _mm512_xor_si512(_mm512_load_si512(p), x));
        }
    }

    /// One row of five positions: for every pattern,
    /// `acc[p] += sum over x of weights[x] * e[x + 1][p] * e[x + 2][p]`. The accumulators of a
    /// run of patterns stay in registers across the row.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,vpclmulqdq,gfni,pclmulqdq")]
    pub unsafe fn skip_row(
        acc: &mut SkipAcc,
        e: &[[u32; MIXED_PADDED]; 5],
        weights: [&[u64; FIELD_WORDS]; 5],
    ) {
        // SAFETY: MIXED_PADDED is a multiple of eight; each load covers one run, and each
        // aligned accumulator is a complete Lanes value.
        unsafe {
            let mut w = [[_mm512_setzero_si512(); FIELD_WORDS]; 5];
            for (wide, weight) in w.iter_mut().zip(weights) {
                for (lane, &word) in wide.iter_mut().zip(weight) {
                    *lane = _mm512_set1_epi64(word.cast_signed());
                }
            }
            for run in 0..MIXED_PADDED / 8 {
                let mut z = [_mm512_setzero_si512(); 5];
                for (packs, position) in z.iter_mut().zip(e) {
                    *packs = load(position.as_ptr().add(8 * run));
                }
                let mut sums = [[_mm512_setzero_si512(); 2]; FIELD_WORDS];
                let e0 = _mm512_clmulepi64_epi128::<0x00>(z[1], z[2]);
                let o0 = _mm512_clmulepi64_epi128::<0x11>(z[1], z[2]);
                let e1 = _mm512_clmulepi64_epi128::<0x00>(z[2], z[3]);
                let o1 = _mm512_clmulepi64_epi128::<0x11>(z[2], z[3]);
                let e2 = _mm512_clmulepi64_epi128::<0x00>(z[3], z[4]);
                let o2 = _mm512_clmulepi64_epi128::<0x11>(z[3], z[4]);
                let e3 = _mm512_clmulepi64_epi128::<0x00>(z[4], z[0]);
                let o3 = _mm512_clmulepi64_epi128::<0x11>(z[4], z[0]);
                let e4 = _mm512_clmulepi64_epi128::<0x00>(z[0], z[1]);
                let o4 = _mm512_clmulepi64_epi128::<0x11>(z[0], z[1]);
                for (k, sum) in sums.iter_mut().enumerate() {
                    let se0 = _mm512_ternarylogic_epi64::<0x96>(
                        _mm512_clmulepi64_epi128::<0x00>(e0, w[0][k]),
                        _mm512_clmulepi64_epi128::<0x00>(e1, w[1][k]),
                        _mm512_clmulepi64_epi128::<0x00>(e2, w[2][k]),
                    );
                    sum[0] = _mm512_ternarylogic_epi64::<0x96>(
                        se0,
                        _mm512_clmulepi64_epi128::<0x00>(e3, w[3][k]),
                        _mm512_clmulepi64_epi128::<0x00>(e4, w[4][k]),
                    );
                    let so0 = _mm512_ternarylogic_epi64::<0x96>(
                        _mm512_clmulepi64_epi128::<0x00>(o0, w[0][k]),
                        _mm512_clmulepi64_epi128::<0x00>(o1, w[1][k]),
                        _mm512_clmulepi64_epi128::<0x00>(o2, w[2][k]),
                    );
                    sum[1] = _mm512_ternarylogic_epi64::<0x96>(
                        so0,
                        _mm512_clmulepi64_epi128::<0x00>(o3, w[3][k]),
                        _mm512_clmulepi64_epi128::<0x00>(o4, w[4][k]),
                    );
                }
                for (half, sum) in acc.0.iter_mut().zip(&sums) {
                    add(&mut half[2 * run], sum[0]);
                    add(&mut half[2 * run + 1], sum[1]);
                }
            }
        }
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
    use super::super::{
        embed_portable, extend, mixed_slot, products_portable, skip_row_portable, SkipAcc,
        BLOCK_WORDS, FIELD_WORDS, MIXED, MIXED_PADDED, PACKS,
    };
    use super::{avx2, avx512, pclmul, select, Level, LEVEL_VARIABLE};
    use crate::primitives::test_rng::Rng;

    type Embed = unsafe fn(&[u64; BLOCK_WORDS]) -> [u32; PACKS];
    type Products = unsafe fn(&[u32; PACKS], &[u32; PACKS], &[u32; PACKS]) -> [u64; PACKS];
    type SkipRow = unsafe fn(&mut SkipAcc, &[[u32; MIXED_PADDED]; 5], [&[u64; FIELD_WORDS]; 5]);

    /// The kernels of each level but the portable one.
    fn kernels() -> [(Level, Embed, Products, SkipRow); 3] {
        [
            (
                Level::Pclmul,
                pclmul::embed,
                pclmul::products,
                pclmul::skip_row,
            ),
            (Level::Avx2, avx2::embed, avx2::products, avx2::skip_row),
            (
                Level::Avx512,
                avx512::embed,
                avx512::products,
                avx512::skip_row,
            ),
        ]
    }

    /// Zero, all ones, every single bit of a block position, two alternating patterns, then
    /// random words.
    fn word_cases(seed: u64) -> Vec<[u64; BLOCK_WORDS]> {
        let mut rng = Rng::new(seed);
        let mut cases = vec![
            [0u64; BLOCK_WORDS],
            [u64::MAX; BLOCK_WORDS],
            [1u64; BLOCK_WORDS],
            [0x5555_5555_5555_5555; BLOCK_WORDS],
            [0xaaaa_aaaa_aaaa_aaaa; BLOCK_WORDS],
        ];
        for bit in 0..64 * BLOCK_WORDS {
            let mut words = [0u64; BLOCK_WORDS];
            words[bit / 64] = 1 << (bit % 64);
            cases.push(words);
        }
        for _ in 0..64 {
            cases.push(std::array::from_fn(|_| rng.next_u64()));
        }
        cases
    }

    /// Whether `embed` agrees with the portable embedding on every case.
    fn embed_agrees(embed: Embed) -> bool {
        word_cases(7741).iter().all(|words| {
            // SAFETY: the callers pass kernels of levels this CPU supports.
            let got = unsafe { embed(words) };
            got == embed_portable(words)
        })
    }

    /// Packs that are no embedding: every bit of a `u32` in use. The first case is all ones.
    fn raw_packs<const N: usize>(rng: &mut Rng, case: usize) -> [u32; N] {
        if case == 0 {
            [u32::MAX; N]
        } else {
            std::array::from_fn(|_| rng.next_u64() as u32)
        }
    }

    /// Report agreement separately for embedded and raw packs, in that order.
    fn products_agree(products: Products) -> [bool; 2] {
        let cases = word_cases(7742);
        let mut rng = Rng::new(7745);
        let embedded = (0..cases.len()).all(|i| {
            let [a, b, c] = [0, 1, 2].map(|k| embed_portable(&cases[(i + 7 * k) % cases.len()]));
            // SAFETY: the callers pass kernels of levels this CPU supports.
            let got = unsafe { products(&a, &b, &c) };
            got == products_portable(&a, &b, &c)
        });
        let raw = (0..128).all(|case| {
            let [a, b, c]: [[u32; PACKS]; 3] = std::array::from_fn(|_| raw_packs(&mut rng, case));
            // SAFETY: the callers pass kernels of levels this CPU supports.
            let got = unsafe { products(&a, &b, &c) };
            got == products_portable(&a, &b, &c)
        });
        [embedded, raw]
    }

    /// The weights of one row, by class: zero, all ones, each of the four edge bits alone (the
    /// low and the top bit of the first and of the second word), five different edge weights
    /// in one row, and random ones.
    fn weight_cases(rng: &mut Rng, class: usize) -> [[u64; FIELD_WORDS]; 5] {
        match class % 8 {
            0 => [[0; FIELD_WORDS]; 5],
            1 => [[u64::MAX; FIELD_WORDS]; 5],
            2 => [[1, 0]; 5],
            3 => [[0, 1 << 63]; 5],
            4 => [[1 << 63, 0]; 5],
            5 => [[0, 1]; 5],
            6 => [
                [0, 0],
                [u64::MAX, u64::MAX],
                [1, 0],
                [0, 1 << 63],
                [1 << 63, 1],
            ],
            _ => std::array::from_fn(|_| std::array::from_fn(|_| rng.next_u64())),
        }
    }

    /// Whether `skip_row` leaves what the portable one leaves in both words of every padded
    /// slot, over two different rows added to the same accumulator, for every class of
    /// [`weight_cases`]. Report embedded and raw rows separately, in that order.
    fn skip_rows_agree(skip_row: SkipRow) -> [bool; 2] {
        let mut rng = Rng::new(7743);
        let cases = word_cases(7744);
        let agree = |pair: &[[[u32; MIXED_PADDED]; 5]; 2], class: usize, rng: &mut Rng| {
            let (mut fast, mut slow) = (SkipAcc::new(), SkipAcc::new());
            pair.iter().enumerate().all(|(pass, row)| {
                let weights = weight_cases(rng, class + pass);
                let row_weights = std::array::from_fn(|x| &weights[x]);
                // SAFETY: the callers pass kernels of levels this CPU supports.
                unsafe { skip_row(&mut fast, row, row_weights) };
                skip_row_portable(&mut slow, row, row_weights);
                (0..MIXED_PADDED).all(|slot| fast.get(slot) == slow.get(slot))
            })
        };
        let embedded = (0..cases.len()).step_by(3).all(|i| {
            let pair: [[[u32; MIXED_PADDED]; 5]; 2] = std::array::from_fn(|pass| {
                std::array::from_fn(|k| {
                    let mut out = [0u32; MIXED_PADDED];
                    extend(
                        &embed_portable(&cases[(i + 5 * pass + 11 * k) % cases.len()]),
                        &mut out,
                    );
                    out
                })
            });
            agree(&pair, i / 3, &mut rng)
        });
        let raw = (0..64).all(|case| {
            let pair: [[[u32; MIXED_PADDED]; 5]; 2] = std::array::from_fn(|pass| {
                std::array::from_fn(|_| raw_packs(&mut rng, case + pass))
            });
            agree(&pair, case + 1, &mut rng)
        });
        [embedded, raw]
    }

    #[test]
    fn kernels_of_every_supported_level_match_the_portable_ones() {
        let mut checked = 0;
        for (level, embed, products, skip_row) in kernels() {
            if !level.supported() {
                eprintln!("x86_rt: level {} not supported by this CPU", level.name());
                continue;
            }
            let name = level.name();
            assert!(embed_agrees(embed), "embed at {name}");
            assert_eq!(products_agree(products), [true; 2], "products at {name}");
            assert_eq!(skip_rows_agree(skip_row), [true; 2], "skip_row at {name}");
            checked += 1;
        }
        eprintln!("x86_rt: {checked} levels checked against the portable kernels");
        super::check_level_count(checked, 3);
    }

    /// The portable skip row is not vacuous on the cases: some slot is nonzero.
    #[test]
    fn the_skip_row_cases_reach_nonzero_sums() {
        let cases = word_cases(7744);
        let row: [[u32; MIXED_PADDED]; 5] = std::array::from_fn(|k| {
            let mut out = [0u32; MIXED_PADDED];
            extend(&embed_portable(&cases[100 + k]), &mut out);
            out
        });
        let weights = [[3u64, 5]; 5];
        let mut acc = SkipAcc::new();
        skip_row_portable(&mut acc, &row, std::array::from_fn(|x| &weights[x]));
        assert!((0..MIXED_PADDED).any(|slot| acc.get(slot) != [0; FIELD_WORDS]));
    }

    /// A kernel that is wrong in one bit: the last embedding of a block position.
    unsafe fn wrong_embed(words: &[u64; BLOCK_WORDS]) -> [u32; PACKS] {
        let mut out = embed_portable(words);
        out[PACKS - 1] ^= 1 << 23;
        out
    }

    /// A kernel that is wrong in one bit: the last product, and only when it is not zero.
    unsafe fn wrong_products(a: &[u32; PACKS], b: &[u32; PACKS], c: &[u32; PACKS]) -> [u64; PACKS] {
        let mut out = products_portable(a, b, c);
        if out[PACKS - 1] != 0 {
            out[PACKS - 1] ^= 1 << 46;
        }
        out
    }

    /// The last slot the prover reads: the last output of a block position's second group.
    const LAST_READ: usize = mixed_slot(1, MIXED - 1);
    const _: () = assert!(LAST_READ < MIXED_PADDED - 1);

    /// Flip the top bit of the second word of `slot`, where [`SkipAcc::get`] reads it.
    fn flip(acc: &mut SkipAcc, slot: usize) {
        acc.0[FIELD_WORDS - 1][2 * (slot / 8) + slot % 2].0[(slot % 8) / 2] ^= 1 << 127;
    }

    /// A kernel that is wrong in one bit: the top bit of the second word of the last slot the
    /// prover reads.
    unsafe fn wrong_skip_row(
        acc: &mut SkipAcc,
        e: &[[u32; MIXED_PADDED]; 5],
        weights: [&[u64; FIELD_WORDS]; 5],
    ) {
        skip_row_portable(acc, e, weights);
        flip(acc, LAST_READ);
    }

    /// A kernel that is wrong in one bit: the top bit of the second word of the last padded
    /// slot, which the prover does not read.
    unsafe fn wrong_skip_row_padding(
        acc: &mut SkipAcc,
        e: &[[u32; MIXED_PADDED]; 5],
        weights: [&[u64; FIELD_WORDS]; 5],
    ) {
        skip_row_portable(acc, e, weights);
        flip(acc, MIXED_PADDED - 1);
    }

    /// The controls of the comparison above: it fails for a kernel wrong in one bit, and it
    /// passes for the portable kernels themselves.
    #[test]
    fn a_kernel_wrong_in_one_bit_fails_the_comparison() {
        unsafe fn right_embed(words: &[u64; BLOCK_WORDS]) -> [u32; PACKS] {
            embed_portable(words)
        }
        unsafe fn right_products(
            a: &[u32; PACKS],
            b: &[u32; PACKS],
            c: &[u32; PACKS],
        ) -> [u64; PACKS] {
            products_portable(a, b, c)
        }
        unsafe fn right_skip_row(
            acc: &mut SkipAcc,
            e: &[[u32; MIXED_PADDED]; 5],
            weights: [&[u64; FIELD_WORDS]; 5],
        ) {
            skip_row_portable(acc, e, weights);
        }
        assert!(embed_agrees(right_embed));
        assert_eq!(products_agree(right_products), [true; 2]);
        assert_eq!(skip_rows_agree(right_skip_row), [true; 2]);
        assert!(!embed_agrees(wrong_embed));
        // Each half must detect the fault even when the other half already failed.
        assert_eq!(products_agree(wrong_products), [false; 2]);
        assert_eq!(skip_rows_agree(wrong_skip_row), [false; 2]);
        assert_eq!(skip_rows_agree(wrong_skip_row_padding), [false; 2]);
        // Each wrong kernel differs from the portable one in the slot it names and in no other:
        // the first in a slot the prover reads, the second in a padding slot.
        let row = [[u32::MAX; MIXED_PADDED]; 5];
        let weights = [[3u64, 5]; 5];
        let row_weights = std::array::from_fn(|x| &weights[x]);
        let mut right = SkipAcc::new();
        skip_row_portable(&mut right, &row, row_weights);
        for (wrong, at) in [
            (wrong_skip_row as SkipRow, LAST_READ),
            (wrong_skip_row_padding as SkipRow, MIXED_PADDED - 1),
        ] {
            let mut acc = SkipAcc::new();
            // SAFETY: both functions are the portable kernel and a flip of one bit.
            unsafe { wrong(&mut acc, &row, row_weights) };
            let differing: Vec<usize> = (0..MIXED_PADDED)
                .filter(|&slot| acc.get(slot) != right.get(slot))
                .collect();
            assert_eq!(differing, [at]);
        }
    }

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
