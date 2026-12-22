use super::{
    keccak_f1600_x2_absorb34_interleaved_sha3,
    keccak_f1600_x2_expand_5blocks_dot_prev_and_t1_inreg_sha3,
    keccak_f1600_x2_expand_5blocks_dot_prev_inreg_sha3, keccak_f1600_x2_expand_5blocks_inreg_sha3,
    keccak_f1600_x2_interleaved_sha3, keccak_f1600_x2_sha3,
    shake256_x2_absorb_blocks_squeeze64_sha3, ExpandDotPrevCtx, ExpandDotPrevT1Ctx,
    EXPAND_INREG_TABLES, ROUND_CONSTANTS,
};

/// Two `Keccak-f[1600]` states stored one after the other: lanes `0..25` are
/// the first state and lanes `25..50` the second.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub struct StatePair(pub [u64; 50]);

/// Two `Keccak-f[1600]` states stored lane-interleaved: lane `i` of state 0 is
/// at `self.0[2 * i]` and lane `i` of state 1 is at `self.0[2 * i + 1]`.
///
/// This layout matches the 25 `uint64x2_t` registers of the two-state `SHA3`
/// permutation directly, avoiding entry and exit lane transposes and enabling
/// aligned 16-byte loads for in-register `vtrn1q_u64`/`vtrn2q_u64` parsing.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub struct InterleavedStatePair(pub [u64; 50]);

/// Witness that the running `AArch64` CPU supports the `sha3` extension.
#[derive(Clone, Copy, Debug)]
pub struct Sha3Token(());

impl Sha3Token {
    /// Detect `AArch64` `sha3` at run time; returns `Some` iff supported.
    #[inline]
    #[must_use]
    pub fn detect() -> Option<Self> {
        std::arch::is_aarch64_feature_detected!("sha3").then_some(Self(()))
    }

    /// [`Self::detect`] for a caller that takes the two-state kernels in place
    /// of [`crate::with_backend`]. `None` also when `DOVETAIL_KECCAK_BACKEND`
    /// pins a backend, so that the pinned backend runs. Only the `test-hooks`
    /// feature can pin one.
    #[inline]
    #[must_use]
    pub fn detect_unpinned() -> Option<Self> {
        #[cfg(feature = "test-hooks")]
        if crate::pinned::backend().is_some() {
            return None;
        }
        Self::detect()
    }

    /// Apply `Keccak-f[1600]` to both sequential states of `states` with the
    /// two-state Armv8.4-A `SHA3` assembly permutation.
    #[inline]
    pub fn permute_pair(self, states: &mut StatePair) {
        // SAFETY: `Sha3Token` is constructed only after
        // `is_aarch64_feature_detected!("sha3")` succeeds, baseline AArch64
        // guarantees NEON, and both pointers refer to live arrays of the exact
        // lengths expected by `keccak_f1600_x2_sha3`.
        unsafe {
            keccak_f1600_x2_sha3(&raw mut states.0, &raw const ROUND_CONSTANTS);
        }
    }

    /// Compute two independent 64-byte `SHAKE256` digests in parallel using the
    /// in-register two-state Armv8.4-A `SHA3` assembly kernel.
    ///
    /// Both inputs must carry the same number of full 136-byte rate blocks:
    /// `full.0.len() == full.1.len()` and `full.0.len().is_multiple_of(136)`.
    /// `last.0` and `last.1` must be the already-padded final 136-byte rate
    /// blocks (remainder bytes, `0x1f` domain suffix, and final `0x80` bit).
    /// All 25 vector state lanes stay in registers across blocks without
    /// intermediate spills, and only the 8 output lanes (64 bytes per state)
    /// are stored at the end.
    ///
    /// # Panics
    /// Panics if `full.0.len() != full.1.len()` or `full.0.len()` is not a
    /// multiple of 136 bytes.
    #[inline]
    pub fn shake256_pair_blocks_64(
        self,
        full: (&[u8], &[u8]),
        last: (
            &[u8; crate::SHAKE256_RATE_BYTES],
            &[u8; crate::SHAKE256_RATE_BYTES],
        ),
        out0: &mut [u8; crate::SHAKE256_OUTPUT_64_BYTES],
        out1: &mut [u8; crate::SHAKE256_OUTPUT_64_BYTES],
    ) {
        assert_eq!(
            full.0.len(),
            full.1.len(),
            "paired SHAKE256 full-block lengths must match"
        );
        assert!(
            full.0.len().is_multiple_of(crate::SHAKE256_RATE_BYTES),
            "paired SHAKE256 full-block slices must be multiples of 136 bytes"
        );
        let full_blocks = full.0.len() / crate::SHAKE256_RATE_BYTES;
        let ptr0 = if full_blocks == 0 {
            last.0.as_ptr()
        } else {
            full.0.as_ptr()
        };
        let ptr1 = if full_blocks == 0 {
            last.1.as_ptr()
        } else {
            full.1.as_ptr()
        };
        // SAFETY: `Sha3Token` is constructed only after
        // `is_aarch64_feature_detected!("sha3")` succeeds, baseline AArch64
        // guarantees NEON, `ptr0` and `ptr1` have `full_blocks * 136` readable
        // bytes (never dereferenced when `full_blocks == 0`), `last.0` and
        // `last.1` have 136 readable bytes, `out0` and `out1` have 64
        // writable bytes, and `ROUND_CONSTANTS` has 24 words.
        unsafe {
            shake256_x2_absorb_blocks_squeeze64_sha3(
                ptr0,
                ptr1,
                full_blocks,
                last.0,
                last.1,
                out0,
                out1,
                &raw const ROUND_CONSTANTS,
            );
        }
    }

    /// Apply `Keccak-f[1600]` to both lane-interleaved states of `states`
    /// without entry/exit lane transposes.
    #[inline]
    pub fn permute_pair_interleaved(self, states: &mut InterleavedStatePair) {
        // SAFETY: `Sha3Token` guarantees `AArch64` `neon` and `sha3`; `states.0`
        // is 16-byte aligned and 50 `u64` words long, and `ROUND_CONSTANTS` has
        // 24 `u64` words.
        unsafe {
            keccak_f1600_x2_interleaved_sha3(&raw mut states.0, &raw const ROUND_CONSTANTS);
        }
    }

    /// Absorb two 34-byte `SHAKE128` matrix-seed blocks (`seed || suffix`,
    /// padded at rate 168 with `0x80` at byte 167) directly into lane-interleaved
    /// registers with a sparse first round, run the remaining 23 rounds, and
    /// store the lane-interleaved output into `states`.
    #[inline]
    pub fn absorb_and_permute_pair_interleaved(
        self,
        states: &mut InterleavedStatePair,
        seed0: &[u64; 4],
        seed1: &[u64; 4],
        suffix0: u64,
        suffix1: u64,
    ) {
        // SAFETY: `Sha3Token` guarantees `AArch64` `neon` and `sha3`; all
        // pointers refer to live arrays of the exact sizes read/written by the
        // assembly routine.
        unsafe {
            keccak_f1600_x2_absorb34_interleaved_sha3(
                &raw mut states.0,
                seed0.as_ptr(),
                seed1.as_ptr(),
                suffix0,
                suffix1,
                &raw const ROUND_CONSTANTS,
            );
        }
    }

    /// Expand two FIPS 204 `RejNTTPoly` streams across five `SHAKE128` blocks
    /// keeping all 25 interleaved state registers resident in NEON registers
    /// across all five permutations, with sparse round-0 absorb and direct
    /// in-register rejection into `poly0` and `poly1`.
    ///
    /// Returns `[filled0, filled1]` (each in `0..=256`). If either stream has
    /// fewer than 256 coefficients after block 5, `overflow_state` receives the
    /// live interleaved Keccak state after block 5 so the caller can squeeze
    /// block 6 (and enforce any block budget). When both reach 256,
    /// `overflow_state` is untouched.
    #[inline]
    pub fn expand_pair_5blocks_inreg(
        self,
        seeds: [&[u64; 4]; 2],
        suffixes: [u64; 2],
        poly0: &mut [i32; 256],
        poly1: &mut [i32; 256],
        overflow_state: &mut InterleavedStatePair,
    ) -> [usize; 2] {
        // SAFETY: `Sha3Token` guarantees `AArch64` `neon` and `sha3`; `seeds`,
        // `poly0`, `poly1`, `overflow_state`, and `EXPAND_INREG_TABLES`
        // all satisfy the exact sizes and alignment expected by the assembly.
        let packed = unsafe {
            keccak_f1600_x2_expand_5blocks_inreg_sha3(
                seeds[0].as_ptr(),
                seeds[1].as_ptr(),
                suffixes[0],
                suffixes[1],
                poly0.as_mut_ptr(),
                poly1.as_mut_ptr(),
                &raw mut overflow_state.0,
                &raw const EXPAND_INREG_TABLES,
            )
        };
        [(packed & 0xffff_ffff) as usize, (packed >> 32) as usize]
    }
    /// Number of coefficients of `prev_polys` (out of 512) accumulated inside
    /// [`Self::expand_pair_5blocks_and_dot_prev_inreg`]: 119 full rounds times
    /// 4 coefficients per round (`prev_polys[0][0..256]` and
    /// `prev_polys[1][0..220]`).
    pub const PIPELINED_DOT_COEFFS: usize = 476;

    /// Expand two FIPS 204 `RejNTTPoly` streams across five `SHAKE128` blocks
    /// (identical to [`Self::expand_pair_5blocks_inreg`]) while interleaving
    /// the scalar 64-bit multiply-accumulate of the first 476 coefficients of
    /// `prev_polys` against `prev_weights` into `prev_sums` across the 119
    /// full `Keccak-f[1600]` rounds.
    ///
    /// Each element of `prev_polys` must be non-negative (a canonical residue
    /// in `[0, q)`). On return, `prev_sums[c]` is incremented by
    /// `sum_{i=0..476} (prev_polys[i] as u64) * (prev_weights[i][c] as u64)`
    /// for every `c in 0..6` (wrapping on `u64` overflow). The caller finishes
    /// the remaining 36 coefficients `prev_polys[1][220..256]`.
    ///
    /// Deferred-reduction overflow bound for `ML-DSA` (`q = 8_380_417`): each
    /// product is at most `(q - 1)^2 = 70_231_372_321_536 < 2^46`. This call
    /// adds at most `476 * (q - 1)^2 = 33_430_133_225_051_136 < 2^55`; across
    /// an entire `ML-DSA-87` key (56 entries = 14,336 coefficients) the running
    /// sum is at most `14_336 * (q - 1)^2 = 1_006_836_953_766_690_816 < 2^60`
    /// (`< 2^64`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn expand_pair_5blocks_and_dot_prev_inreg(
        self,
        seeds: [&[u64; 4]; 2],
        suffixes: [u64; 2],
        poly0: &mut [i32; 256],
        poly1: &mut [i32; 256],
        overflow_state: &mut InterleavedStatePair,
        prev_polys: &[[i32; 256]; 2],
        prev_weights: &[[[u32; 6]; 256]; 2],
        prev_sums: &mut [u64; 6],
    ) -> [usize; 2] {
        debug_assert!(
            prev_polys.iter().flatten().all(|&c| c >= 0),
            "prev_polys coefficients must be non-negative"
        );
        let ctx = ExpandDotPrevCtx {
            overflow_state: &raw mut overflow_state.0,
            prev_polys: prev_polys.as_ptr().cast::<i32>(),
            prev_weights: prev_weights.as_ptr().cast::<u32>(),
            prev_sums: prev_sums.as_mut_ptr(),
        };
        // SAFETY: `Sha3Token` guarantees `AArch64` `neon` and `sha3`.
        // `seeds`, `poly0`, `poly1`, `overflow_state`, `prev_polys` (512
        // contiguous `i32`s, of which 476 are read), `prev_weights` (512 * 6
        // contiguous `u32`s, of which 476 * 6 are read), `prev_sums` (6 `u64`s),
        // `ctx`, and `EXPAND_INREG_TABLES` all satisfy the sizes, disjointness
        // (enforced by Rust references), and alignments required by the
        // assembly routine.
        let packed = unsafe {
            keccak_f1600_x2_expand_5blocks_dot_prev_inreg_sha3(
                seeds[0].as_ptr(),
                seeds[1].as_ptr(),
                suffixes[0],
                suffixes[1],
                poly0.as_mut_ptr(),
                poly1.as_mut_ptr(),
                &raw const ctx,
                &raw const EXPAND_INREG_TABLES,
            )
        };
        [(packed & 0xffff_ffff) as usize, (packed >> 32) as usize]
    }

    /// Expand two FIPS 204 `RejNTTPoly` streams across five `SHAKE128` blocks
    /// (identical to [`Self::expand_pair_5blocks_inreg`]) while interleaving:
    ///
    /// - scalar 10-bit decode and 64-bit multiply-accumulate of all 128
    ///   coefficients of `t1_packed` (`160` bytes) against `t1_weights` into
    ///   `t1_sums` across Block 0 and Parse 0, and
    /// - scalar 64-bit multiply-accumulate of all 512 coefficients of
    ///   `prev_polys` against `prev_weights` into `prev_sums` across Blocks
    ///   1..4 and Parses 1..4 (before Block 4's early exit).
    ///
    /// Returns both fill counts. If either is short, `overflow_state`
    /// receives both fifth-block states. Shared inputs may alias.
    /// With canonical matrix coefficients and weights in `[0, q)` for
    /// `q = 8_380_417`, the sums from zero stay below `2^60` (matrix) and
    /// `2^44` (`t1`) across a whole `ML-DSA-87` key. Additions wrap on
    /// `u64` overflow for arbitrary starting sums.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn expand_pair_5blocks_dot_prev_and_t1_inreg(
        self,
        seeds: [&[u64; 4]; 2],
        suffixes: [u64; 2],
        poly0: &mut [i32; 256],
        poly1: &mut [i32; 256],
        overflow_state: &mut InterleavedStatePair,
        prev_polys: &[[i32; 256]; 2],
        prev_weights: &[[[u32; 6]; 256]; 2],
        prev_sums: &mut [u64; 6],
        t1_packed: &[u8; 160],
        t1_weights: &[[u32; 6]; 128],
        t1_sums: &mut [u64; 6],
    ) -> [usize; 2] {
        debug_assert!(
            prev_polys.iter().flatten().all(|&c| c >= 0),
            "prev_polys coefficients must be non-negative"
        );
        let ctx = ExpandDotPrevT1Ctx {
            overflow_state: &raw mut overflow_state.0,
            prev_polys: prev_polys.as_ptr().cast::<i32>(),
            prev_weights: prev_weights.as_ptr().cast::<u32>(),
            prev_sums: prev_sums.as_mut_ptr(),
            t1_packed: t1_packed.as_ptr(),
            t1_weights: t1_weights.as_ptr().cast::<u32>(),
            t1_sums: t1_sums.as_mut_ptr(),
        };
        // SAFETY: `Sha3Token` guarantees `AArch64` `neon` and `sha3`.
        // `seeds`, `poly0`, `poly1`, `overflow_state`, `prev_polys` (512
        // contiguous `i32`s), `prev_weights` (512 * 6 contiguous `u32`s),
        // `prev_sums` (6 `u64`s), `t1_packed` (160 `u8`s, with the last 5-byte
        // group read via `ldr w` + `ldrb` for zero over-read), `t1_weights`
        // (128 * 6 contiguous `u32`s), `t1_sums` (6 `u64`s), `ctx`, and
        // `EXPAND_INREG_TABLES` have the required sizes and alignment.
        // Each mutable reference makes its written region disjoint from
        // every other region. Shared inputs may alias, including the seeds.
        let packed = unsafe {
            keccak_f1600_x2_expand_5blocks_dot_prev_and_t1_inreg_sha3(
                seeds[0].as_ptr(),
                seeds[1].as_ptr(),
                suffixes[0],
                suffixes[1],
                poly0.as_mut_ptr(),
                poly1.as_mut_ptr(),
                &raw const ctx,
                &raw const EXPAND_INREG_TABLES,
            )
        };
        [(packed & 0xffff_ffff) as usize, (packed >> 32) as usize]
    }
}
