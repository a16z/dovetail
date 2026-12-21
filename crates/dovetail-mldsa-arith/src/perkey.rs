//! Streamed per-key verifier pass in dot form for linear quotient weights over
//! `F_{q^6}`.
//!
//! Given the shared vectors prepared once per proof from `(lambda, low)`:
//!
//! - `phi[a * l + b][c][s] = (lambda[a][s] * low[b][s])_c`,
//! - `psi[a][c][j] = (2^13 * NTT^T(lambda[a] * low[0])[j])_c`,
//!
//! every distinct key folds its accepted `SHAKE128` coefficients into six 64-bit
//! accumulators under the bounded `ExpandA` budget. The fused pair stages two
//! polynomials on the stack. Packed 10-bit `t1` values fold directly into six
//! accumulators with zero transforms. Reduction happens once per key.

use crate::extension::{Ext6, DEGREE};
use crate::quotient_bridge::transposed;
use dovetail_keccak::{
    Backend, BackendClosure, ParState1600, State1600, Unsigned, SHAKE128_RATE_BYTES, SHAKE_SUFFIX,
};
use dovetail_mldsa::bounded::MATRIX_BLOCKS_PER_ENTRY;
use dovetail_mldsa::hoisted::TransformedKey;
use dovetail_mldsa::params::{Params, D_DROPPED_BITS, Q, RING_DEGREE};
#[cfg(test)]
use dovetail_mldsa::primitives::expand_matrices_with_usage_on;
use dovetail_mldsa::primitives::{expand_matrices_with_usage, freeze, pk_split, Coefficients};
use dovetail_mldsa::{Error, ParameterSet, Result};

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[allow(unsafe_code)]
mod neon;

mod portable;

/// Legacy four-key batch width kept for compatibility and used by the
/// test two-pass reference. Streamed [`SharedVectors::eval_keys_batch`]
/// processes keys in stack-resident tiles of `STREAM_TILE` keys.
pub const BATCH_KEYS: usize = 4;

/// Number of keys processed per stack-resident tile in the streamed per-key
/// pass. Divisible by every Keccak backend width `1, 2, 4, 8` and keeps one
/// matrix entry's `phi` planes (6 KiB) hot in L1 across the tile with zero
/// heap allocation.
const STREAM_TILE: usize = 16;

/// SHA3 expansion schedules selectable on the verifier path after CPU feature
/// detection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VerifierKernel {
    /// Sparse absorb, interleaved permutation, and streamed coefficient dot.
    InterleavedPair,
    /// Keep a pair in registers for five blocks, then dot the two polynomials
    /// (baseline NEON matrix dots and scalar-unpack `t1` dots).
    FusedFiveBlock,
    /// Baseline NEON matrix dots paired with vectorized NEON `t1` decode and
    /// split accumulators.
    FusedFiveBlockVecT1,
    /// Overlap the previous matrix pair and a packed `t1` half-row with
    /// five blocks of `SHA3`. NEON handles the first half-row and drains the
    /// tile. Pairs beyond `t1` keep the 476-slot overlap and NEON tail.
    FusedFiveBlockPipelined,
}

/// Default `AArch64` `SHA3` expansion schedule for the per-key verifier pass.
const DEFAULT_VERIFIER_KERNEL: VerifierKernel = VerifierKernel::FusedFiveBlockPipelined;

/// Words of one `SHAKE128` rate block (`168 / 8 = 21`).
const RATE_WORDS: usize = SHAKE128_RATE_BYTES / 8;

/// Scaling factor `2^d = 2^13` folded into the shared `t1` vector `psi`.
const TWO_POW_D: u32 = 1 << D_DROPPED_BITS;

// One key's matrix dot product on the largest parameter set (ML-DSA-87:
// 8 * 7 = 56 entries of 256 words below q) fits in `u64` without intermediate
// reduction: 14,336 * (q - 1)^2 < 2^60 < 2^64.
const _: () = assert!(
    (56_u128 * RING_DEGREE as u128) * ((Q as u128 - 1) * (Q as u128 - 1)) < u64::MAX as u128
);
// One 168-byte rate block holds 7 groups of 8 candidates; each lane of an
// 8-lane block accumulator sums at most 7 products below (q - 1)^2 < 2^46.
const _: () = assert!(7_u128 * ((Q as u128 - 1) * (Q as u128 - 1)) < u64::MAX as u128);
// One key's `t1` dot product on the largest parameter set (ML-DSA-87:
// 8 * 256 = 2,048 10-bit values <= 1023, weights < q) fits in `u64` (< 2^44).
const _: () =
    assert!((8_u128 * RING_DEGREE as u128) * (1_023_u128 * (Q as u128 - 1)) < u64::MAX as u128);
const _: () = assert!(RATE_WORDS.is_multiple_of(3));

/// Shared per-proof dot-product vectors `phi` (for the squeezed matrix `A^`)
/// and `psi` (for unpacked coefficient-form `t1`), stored as six contiguous
/// word planes per polynomial for SIMD-friendly inner products.
#[derive(Clone, Debug)]
pub struct SharedVectors {
    params: &'static Params,
    /// `phi[a * l + b][c][s] = (lambda[a][s] * low[b][s])_c` in `[0, q)`.
    phi: Vec<[[u32; RING_DEGREE]; DEGREE]>,
    /// Contiguous six-word weights per slot for the scalar matrix and
    /// packed `t1` dots interleaved with the `AArch64` permutation.
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    aos: neon::DotWeights,
    /// `psi[a][c][j] = (2^13 * NTT^T(lambda[a] * low[0])[j])_c` in `[0, q)`.
    psi: Vec<[[u32; RING_DEGREE]; DEGREE]>,
}

impl SharedVectors {
    /// Build `(phi, psi)` once per proof from `lambda` (`k * 256` elements)
    /// and `low` (`l * 256` elements, equality weights of `r_low`).
    ///
    /// Panics if `lambda` does not have `k * 256` elements or `low` does not
    /// have `l * 256` elements.
    #[must_use]
    pub fn new(set: ParameterSet, lambda: &[Ext6], low: &[Ext6]) -> Self {
        let params = set.params();
        let (rows, cols) = (params.k(), params.l());
        assert_eq!(lambda.len(), rows * RING_DEGREE, "lambda length");
        assert_eq!(low.len(), cols * RING_DEGREE, "low length");

        let mut phi = vec![[[0_u32; RING_DEGREE]; DEGREE]; rows * cols];
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ))]
        let mut phi_aos = vec![[[0_u32; DEGREE]; RING_DEGREE]; rows * cols];
        let mut psi = vec![[[0_u32; RING_DEGREE]; DEGREE]; rows];

        for row in 0..rows {
            let lam_row = &lambda[row * RING_DEGREE..(row + 1) * RING_DEGREE];
            // The transposed t1 weights use the same products as column zero.
            let mut prod0 = [Ext6::ZERO; RING_DEGREE];
            for col in 0..cols {
                let low_col = &low[col * RING_DEGREE..(col + 1) * RING_DEGREE];
                let entry = row * cols + col;
                let dst = &mut phi[entry];
                for slot in 0..RING_DEGREE {
                    let product = lam_row[slot] * low_col[slot];
                    if col == 0 {
                        prod0[slot] = product;
                    }
                    let words = product.words();
                    for c in 0..DEGREE {
                        dst[c][slot] = words[c];
                    }
                    #[cfg(all(
                        target_arch = "aarch64",
                        target_feature = "neon",
                        target_endian = "little"
                    ))]
                    {
                        phi_aos[entry][slot] = words;
                    }
                }
            }
            let t_vec = transposed(&prod0);
            let dst_psi = &mut psi[row];
            for (j, &elem) in t_vec.iter().enumerate() {
                let words = elem.mul_base(TWO_POW_D).words();
                for c in 0..DEGREE {
                    dst_psi[c][j] = words[c];
                }
            }
        }

        Self {
            params,
            phi,
            #[cfg(all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_endian = "little"
            ))]
            aos: neon::DotWeights::new(phi_aos, &psi),
            psi,
        }
    }

    /// Parameter set of these shared vectors.
    #[must_use]
    pub const fn parameter_set(&self) -> ParameterSet {
        self.params.parameter_set()
    }

    /// Number of matrix entries (`k * l`).
    #[must_use]
    pub const fn matrix_entries(&self) -> usize {
        self.params.k() * self.params.l()
    }

    /// Matrix weight planes for entry `entry = a * l + b`.
    #[inline]
    #[must_use]
    pub fn phi_entry(&self, entry: usize) -> &[[u32; RING_DEGREE]; DEGREE] {
        &self.phi[entry]
    }

    /// Contiguous `AoS` weight pair for entries `entry` and `entry + 1`.
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    #[inline]
    pub(super) fn phi_aos_pair(&self, entry: usize) -> &[[[u32; DEGREE]; RING_DEGREE]; 2] {
        self.aos.phi[entry..entry + 2]
            .try_into()
            .expect("adjacent matrix entry pair")
    }

    /// Update one matrix weight in both `SoA` and `AoS` tables (tests only).
    #[cfg(test)]
    pub(super) fn set_phi_weight(&mut self, entry: usize, coord: usize, slot: usize, val: u32) {
        self.phi[entry][coord][slot] = val;
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ))]
        {
            self.aos.phi[entry][slot][coord] = val;
        }
    }

    /// `t1` coefficient weight planes for row `row = a`.
    #[inline]
    #[must_use]
    pub fn psi_row(&self, row: usize) -> &[[u32; RING_DEGREE]; DEGREE] {
        &self.psi[row]
    }

    /// Compute `(d_z, d_c)` for one key from its squeezed matrix entries
    /// (`k * l` polynomials with words in `[0, q)`) and packed `t1` bytes
    /// (`k * 320` bytes). Zero NTTs are performed.
    ///
    /// Designed as the consumption point for single-key or multi-key batched
    /// `ExpandA` implementations.
    #[must_use]
    pub fn dot_matrix_and_t1(&self, matrix: &[Coefficients], packed_t1: &[u8]) -> [Ext6; 2] {
        assert_eq!(matrix.len(), self.phi.len(), "matrix entry count");
        let poly_bytes = RING_DEGREE * 10 / 8;
        assert_eq!(
            packed_t1.len(),
            self.params.k() * poly_bytes,
            "packed t1 bytes"
        );

        let mut acc = KeyDotAcc::new();
        for (entry, poly) in matrix.iter().enumerate() {
            acc.add_entry(self, entry, poly);
        }
        let d_z = acc.finish_z();
        let d_c = self.dot_t1_packed(packed_t1);
        [d_z, d_c]
    }

    /// Compute `d_c` from packed `t1` bytes (`k * 320` bytes) without any NTT
    /// or intermediate polynomial buffer.
    #[must_use]
    pub fn dot_t1_packed(&self, packed_t1: &[u8]) -> Ext6 {
        let poly_bytes = RING_DEGREE * 10 / 8;
        assert_eq!(
            packed_t1.len(),
            self.params.k() * poly_bytes,
            "packed t1 bytes"
        );
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            neon::dot_t1_packed(packed_t1, &self.psi)
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        {
            dot_t1_packed_portable(packed_t1, &self.psi)
        }
    }

    /// Compute `d_z` from a matrix whose entries may hold arbitrary `i32`
    /// representatives modulo `q` (positive, negative, or shifted by multiples
    /// of `q`).
    #[must_use]
    pub fn dot_matrix_any_rep(&self, matrix: &[Coefficients]) -> Ext6 {
        assert_eq!(matrix.len(), self.phi.len(), "matrix entry count");
        let mut acc = KeyDotAcc::new();
        let mut canon = [0_i32; RING_DEGREE];
        let q_i32 = Q as i32;
        for (entry, poly) in matrix.iter().enumerate() {
            for (dst, &w) in canon.iter_mut().zip(poly) {
                *dst = w.rem_euclid(q_i32);
            }
            acc.add_entry(self, entry, &canon);
        }
        acc.finish_z()
    }

    /// Compute `(d_z, d_c)` for an already-expanded [`TransformedKey`].
    ///
    /// Returns an error if the key belongs to another parameter set.
    pub fn eval_transformed(&self, key: TransformedKey<'_>) -> Result<[Ext6; 2]> {
        if key.params().parameter_set() != self.params.parameter_set() {
            return Err(Error::BatchParameterMismatch);
        }
        let (matrix, vector) = key.transformed();
        let mut sums_z = [0_u64; DEGREE];
        let mut canon = [0_i32; RING_DEGREE];
        for (entry, poly) in matrix.iter().enumerate() {
            for (dst, &w) in canon.iter_mut().zip(poly) {
                *dst = freeze(w);
            }
            dot_poly_planes(&canon, &self.phi[entry], &mut sums_z);
        }
        let mut sums_c = [0_u64; DEGREE];
        for (row, poly) in vector.iter().enumerate() {
            for (dst, &w) in canon.iter_mut().zip(poly) {
                *dst = freeze(w);
            }
            // Transformed t1 uses column zero directly in NTT form.
            dot_poly_planes(&canon, &self.phi[row * self.params.l()], &mut sums_c);
        }
        Ok([Ext6::reduced(sums_z), Ext6::reduced(sums_c)])
    }

    /// Squeeze one public key (enforcing canonical length and the bounded
    /// `ExpandA` matrix budget) and evaluate `(d_z, d_c)` with zero NTTs.
    pub fn eval_key(&self, pk: &[u8]) -> Result<[Ext6; 2]> {
        let mut out = [[Ext6::ZERO; 2]; 1];
        self.eval_keys_batch(&[pk], &mut out)?;
        Ok(out[0])
    }

    /// Squeeze a slice of public keys, enforcing canonical length and the
    /// bounded `ExpandA` matrix budget on every key, and write `(d_z, d_c)`
    /// for each key into `out`.
    ///
    /// Canonical key lengths are validated per tile of 16 keys before matrix
    /// expansion on that tile, and any stream still short after block 6 is
    /// refused immediately with [`Error::MatrixCapacity`] (same accept set as
    /// `MatrixUsage::new`).
    ///
    #[cfg_attr(
        target_arch = "x86_64",
        doc = "On x86-64, `DOVETAIL_MLDSA_PERKEY_KERNELS` can force `portable`, `avx2` or `avx512`.",
        doc = "This pass ignores `DOVETAIL_KECCAK_BACKEND` and `portable` uses a single scalar lane."
    )]
    /// Little-endian `AArch64` with NEON and runtime-detected `SHA3` uses the
    /// compile-time `DEFAULT_VERIFIER_KERNEL` schedule. Elsewhere,
    /// [`Self::eval_keys_batch_portable`] streams through `dovetail_keccak`'s
    /// active backend.
    ///
    /// On `Err`, `out` can contain results from earlier tiles. The caller must
    /// discard the entire output.
    ///
    /// Panics if `pks.len() != out.len()`.
    pub fn eval_keys_batch(&self, pks: &[&[u8]], out: &mut [[Ext6; 2]]) -> Result<()> {
        if self.try_eval_keys_batch_sha3(DEFAULT_VERIFIER_KERNEL, pks, out)? {
            return Ok(());
        }
        #[cfg(target_arch = "x86_64")]
        {
            x86::evaluate(self, pks, out)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            self.eval_keys_batch_portable(pks, out)
        }
    }

    /// Evaluate with a specific verifier schedule. Returns `Ok(false)` with
    /// untouched output if the required CPU features are unavailable.
    #[inline]
    pub fn try_eval_keys_batch_sha3(
        &self,
        kernel: VerifierKernel,
        pks: &[&[u8]],
        out: &mut [[Ext6; 2]],
    ) -> Result<bool> {
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ))]
        if let Some(token) = dovetail_keccak::Sha3Token::detect() {
            neon::eval_verifier_batch(kernel, token, self, pks, out)?;
            return Ok(true);
        }
        let _ = (kernel, pks, out);
        Ok(false)
    }

    /// Evaluate a batch of public keys with an explicit [`ExpansionKernel`],
    /// returning `Ok(false)` when this CPU does not support the requested
    /// kernel.
    ///
    /// Panics if `pks.len() != out.len()`.
    pub fn eval_keys_batch_with_kernel(
        &self,
        kernel: ExpansionKernel,
        pks: &[&[u8]],
        out: &mut [[Ext6; 2]],
    ) -> Result<bool> {
        match kernel {
            ExpansionKernel::Portable => {
                self.eval_keys_batch_portable(pks, out)?;
                Ok(true)
            }
            #[cfg(all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_endian = "little"
            ))]
            ExpansionKernel::PresentPairedSha3 => {
                let Some(token) = dovetail_keccak::Sha3Token::detect() else {
                    return Ok(false);
                };
                neon::eval_keys_batch_paired_sha3_present(token, self, self.params, pks, out)?;
                Ok(true)
            }
            #[cfg(all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_endian = "little"
            ))]
            ExpansionKernel::PairedSha3InReg => {
                let Some(token) = dovetail_keccak::Sha3Token::detect() else {
                    return Ok(false);
                };
                self.eval_keys_batch_paired_sha3(token, pks, out)?;
                Ok(true)
            }
            #[cfg(not(all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_endian = "little"
            )))]
            ExpansionKernel::PresentPairedSha3 | ExpansionKernel::PairedSha3InReg => {
                let _ = (pks, out);
                Ok(false)
            }
        }
    }

    /// Streamed paired-`SHA3` path of [`Self::eval_keys_batch`]: pairs two keys
    /// per matrix entry through the two-state `SHA3` assembly permutation and
    /// folds every accepted coefficient directly into 64-bit accumulators with
    /// zero matrix storage and zero per-key heap allocation, enforcing the same
    /// tile-level length precedence and `5 + 1` matrix block budget as
    /// [`Self::eval_keys_batch_on`]. Discard all output on error.
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    pub(crate) fn eval_keys_batch_paired_sha3(
        &self,
        token: dovetail_keccak::Sha3Token,
        pks: &[&[u8]],
        out: &mut [[Ext6; 2]],
    ) -> Result<()> {
        neon::eval_keys_batch_paired_sha3(token, self, self.params, pks, out)
    }

    /// Independent test-only reference for `(d_z, d_c)`: accumulates the
    /// squeezed matrix with [`dot_poly_planes_portable`] and unpacks packed
    /// `t1` through [`dovetail_mldsa::primitives::unpack_t1`] before folding with
    /// [`dot_poly_planes_portable`], avoiding both streamed kernels.
    #[cfg(test)]
    fn dot_matrix_and_t1_reference(&self, matrix: &[Coefficients], packed_t1: &[u8]) -> [Ext6; 2] {
        let poly_bytes = RING_DEGREE * 10 / 8;
        assert_eq!(matrix.len(), self.phi.len(), "matrix entry count");
        assert_eq!(
            packed_t1.len(),
            self.params.k() * poly_bytes,
            "packed t1 bytes"
        );

        let mut sums_z = [0_u64; DEGREE];
        for (entry, poly) in matrix.iter().enumerate() {
            dot_poly_planes_portable(poly, &self.phi[entry], &mut sums_z);
        }

        let mut sums_c = [0_u64; DEGREE];
        let mut poly = [0_i32; RING_DEGREE];
        for (row, packed) in packed_t1.chunks_exact(poly_bytes).enumerate() {
            dovetail_mldsa::primitives::unpack_t1(packed, &mut poly);
            dot_poly_planes_portable(&poly, &self.psi[row], &mut sums_c);
        }

        [Ext6::reduced(sums_z), Ext6::reduced(sums_c)]
    }

    /// Reference two-pass implementation kept for tests only: expands each
    /// batch of [`BATCH_KEYS`] matrices into scratch and runs
    /// [`Self::dot_matrix_and_t1_reference`] (independent `unpack_t1` plus
    /// scalar `dot_poly_planes_portable`) in a second pass.
    #[cfg(test)]
    pub(crate) fn eval_keys_batch_on_two_pass<B: Backend>(
        &self,
        pks: &[&[u8]],
        out: &mut [[Ext6; 2]],
    ) -> Result<()> {
        assert_eq!(pks.len(), out.len(), "output length matches key count");
        let cells = self.params.k() * self.params.l();
        let mut scratch = vec![[0_i32; RING_DEGREE]; BATCH_KEYS * cells];
        let mut seeds = [[0_u8; 32]; BATCH_KEYS];

        for (pk_chunk, out_chunk) in pks.chunks(BATCH_KEYS).zip(out.chunks_mut(BATCH_KEYS)) {
            let count = pk_chunk.len();
            for (idx, &pk) in pk_chunk.iter().enumerate() {
                let (rho, _) = pk_split(self.params, pk)?;
                seeds[idx] = rho;
            }
            let used_polys = &mut scratch[..count * cells];
            let verdicts = {
                let mut refs: Vec<&mut Coefficients> = used_polys.iter_mut().collect();
                expand_matrices_with_usage_on::<B>(self.params, &seeds[..count], &mut refs)
            };
            for verdict in verdicts {
                let _ = verdict?;
            }
            for (idx, (&pk, dst)) in pk_chunk.iter().zip(out_chunk.iter_mut()).enumerate() {
                let matrix = &used_polys[idx * cells..(idx + 1) * cells];
                *dst = self.dot_matrix_and_t1_reference(matrix, &pk[32..]);
            }
        }
        Ok(())
    }

    /// Reference two-pass portable wrapper kept for tests only.
    #[cfg(test)]
    pub(crate) fn eval_keys_batch_portable_two_pass(
        &self,
        pks: &[&[u8]],
        out: &mut [[Ext6; 2]],
    ) -> Result<()> {
        struct Run<'a> {
            shared: &'a SharedVectors,
            pks: &'a [&'a [u8]],
            out: &'a mut [[Ext6; 2]],
            result: &'a mut Result<()>,
        }
        impl BackendClosure for Run<'_> {
            fn call_once<B: Backend>(self) {
                *self.result = self
                    .shared
                    .eval_keys_batch_on_two_pass::<B>(self.pks, self.out);
            }
        }
        let mut result = Ok(());
        dovetail_keccak::with_backend(Run {
            shared: self,
            pks,
            out,
            result: &mut result,
        });
        result
    }
}

/// Convert a 32-byte matrix seed `rho` into four little-endian `u64` words.
#[inline]
pub(super) fn rho_to_words(rho: &[u8; 32]) -> [u64; 4] {
    core::array::from_fn(|w| {
        u64::from_le_bytes(rho[8 * w..8 * w + 8].try_into().expect("8-byte seed word"))
    })
}

/// Initialize a single `SHAKE128` sponge state for `ExpandA` entry `(row, col)`
/// (`rho || byte(col) || byte(row) || 0x1f`, padded at rate 168).
#[inline]
fn init_matrix_entry_state(state: &mut State1600, seed: &[u64; 4], row: usize, col: usize) {
    *state = State1600::default();
    state[..4].copy_from_slice(seed);
    state[4] = u64::from(col as u8) | (u64::from(row as u8) << 8) | (u64::from(SHAKE_SUFFIX) << 16);
    state[RATE_WORDS - 1] = 1_u64 << 63;
}

/// Parse one 168-byte `SHAKE128` rate block in FIPS 204 `CoeffFromThreeBytes`
/// stream order and fold every accepted coefficient directly into `sums` using
/// `planes[0..6][*filled..]`, stopping at `*filled == RING_DEGREE`.
#[inline]
pub(crate) fn consume_and_dot_shake128_words(
    words: &[u64; RATE_WORDS],
    planes: &[[u32; RING_DEGREE]; DEGREE],
    sums: &mut [u64; DEGREE],
    filled: &mut usize,
) {
    const MASK: u64 = (1 << 23) - 1;
    let mut pos = *filled;
    let mut v0 = [0_u64; 8];
    let mut v1 = [0_u64; 8];
    let mut v2 = [0_u64; 8];
    let mut v3 = [0_u64; 8];
    let mut v4 = [0_u64; 8];
    let mut v5 = [0_u64; 8];
    let mut s0 = sums[0];
    let mut s1 = sums[1];
    let mut s2 = sums[2];
    let mut s3 = sums[3];
    let mut s4 = sums[4];
    let mut s5 = sums[5];
    let p0 = &planes[0];
    let p1 = &planes[1];
    let p2 = &planes[2];
    let p3 = &planes[3];
    let p4 = &planes[4];
    let p5 = &planes[5];

    for &[a, b, c] in words.as_chunks::<3>().0 {
        if pos == RING_DEGREE {
            break;
        }
        let candidates = [
            (a & MASK) as u32,
            ((a >> 24) & MASK) as u32,
            (((a >> 48) | (b << 16)) & MASK) as u32,
            ((b >> 8) & MASK) as u32,
            ((b >> 32) & MASK) as u32,
            (((b >> 56) | (c << 8)) & MASK) as u32,
            ((c >> 16) & MASK) as u32,
            ((c >> 40) & MASK) as u32,
        ];
        if pos + 8 <= RING_DEGREE && candidates.iter().all(|&val| val < Q) {
            let q0 = &p0[pos..pos + 8];
            let q1 = &p1[pos..pos + 8];
            let q2 = &p2[pos..pos + 8];
            let q3 = &p3[pos..pos + 8];
            let q4 = &p4[pos..pos + 8];
            let q5 = &p5[pos..pos + 8];
            for i in 0..8 {
                let w = u64::from(candidates[i]);
                v0[i] += w * u64::from(q0[i]);
                v1[i] += w * u64::from(q1[i]);
                v2[i] += w * u64::from(q2[i]);
                v3[i] += w * u64::from(q3[i]);
                v4[i] += w * u64::from(q4[i]);
                v5[i] += w * u64::from(q5[i]);
            }
            pos += 8;
        } else {
            for value in candidates {
                if value < Q {
                    let w = u64::from(value);
                    s0 += w * u64::from(p0[pos]);
                    s1 += w * u64::from(p1[pos]);
                    s2 += w * u64::from(p2[pos]);
                    s3 += w * u64::from(p3[pos]);
                    s4 += w * u64::from(p4[pos]);
                    s5 += w * u64::from(p5[pos]);
                    pos += 1;
                    if pos == RING_DEGREE {
                        break;
                    }
                }
            }
        }
    }

    sums[0] = s0 + v0.into_iter().sum::<u64>();
    sums[1] = s1 + v1.into_iter().sum::<u64>();
    sums[2] = s2 + v2.into_iter().sum::<u64>();
    sums[3] = s3 + v3.into_iter().sum::<u64>();
    sums[4] = s4 + v4.into_iter().sum::<u64>();
    sums[5] = s5 + v5.into_iter().sum::<u64>();
    *filled = pos;
}

/// Streamed portable `t1` dot product: unpacks 10-bit coefficients in groups
/// of eight from 10 packed bytes and folds directly into 64-bit accumulators.
#[cfg(any(
    test,
    not(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))
))]
#[inline]
fn dot_t1_packed_portable(packed_t1: &[u8], psi: &[[[u32; RING_DEGREE]; DEGREE]]) -> Ext6 {
    let poly_bytes = RING_DEGREE * 10 / 8;
    let mut sums_c = [0_u64; DEGREE];
    for (planes, packed) in psi.iter().zip(packed_t1.chunks_exact(poly_bytes)) {
        let mut v0 = [0_u64; 8];
        let mut v1 = [0_u64; 8];
        let mut v2 = [0_u64; 8];
        let mut v3 = [0_u64; 8];
        let mut v4 = [0_u64; 8];
        let mut v5 = [0_u64; 8];
        let p0 = &planes[0];
        let p1 = &planes[1];
        let p2 = &planes[2];
        let p3 = &planes[3];
        let p4 = &planes[4];
        let p5 = &planes[5];
        for (chunk_idx, &[b0, b1, b2, b3, b4, b5, b6, b7, b8, b9]) in
            packed.as_chunks::<10>().0.iter().enumerate()
        {
            let g0 = u64::from_le_bytes([b0, b1, b2, b3, b4, 0, 0, 0]);
            let g1 = u64::from_le_bytes([b5, b6, b7, b8, b9, 0, 0, 0]);
            let vals = [
                g0 & 0x3ff,
                (g0 >> 10) & 0x3ff,
                (g0 >> 20) & 0x3ff,
                (g0 >> 30) & 0x3ff,
                g1 & 0x3ff,
                (g1 >> 10) & 0x3ff,
                (g1 >> 20) & 0x3ff,
                (g1 >> 30) & 0x3ff,
            ];
            let off = 8 * chunk_idx;
            let q0 = &p0[off..off + 8];
            let q1 = &p1[off..off + 8];
            let q2 = &p2[off..off + 8];
            let q3 = &p3[off..off + 8];
            let q4 = &p4[off..off + 8];
            let q5 = &p5[off..off + 8];
            for i in 0..8 {
                let w = vals[i];
                v0[i] += w * u64::from(q0[i]);
                v1[i] += w * u64::from(q1[i]);
                v2[i] += w * u64::from(q2[i]);
                v3[i] += w * u64::from(q3[i]);
                v4[i] += w * u64::from(q4[i]);
                v5[i] += w * u64::from(q5[i]);
            }
        }
        sums_c[0] += v0.into_iter().sum::<u64>();
        sums_c[1] += v1.into_iter().sum::<u64>();
        sums_c[2] += v2.into_iter().sum::<u64>();
        sums_c[3] += v3.into_iter().sum::<u64>();
        sums_c[4] += v4.into_iter().sum::<u64>();
        sums_c[5] += v5.into_iter().sum::<u64>();
    }
    Ext6::reduced(sums_c)
}

/// Streaming per-key accumulator for the matrix dot product `d_z`.
///
/// Accepts matrix entries one polynomial at a time so a batched `ExpandA` can
/// feed each entry immediately upon completing its SHAKE128 squeeze without
/// keeping the full `k * l` matrix buffer.
#[derive(Clone, Copy, Debug, Default)]
pub struct KeyDotAcc {
    sums_z: [u64; DEGREE],
}

impl KeyDotAcc {
    /// Start an empty matrix accumulator.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sums_z: [0_u64; DEGREE],
        }
    }

    /// Accumulate one squeezed matrix entry `entry = a * l + b` with words in
    /// `[0, q)`.
    #[inline]
    pub fn add_entry(&mut self, shared: &SharedVectors, entry: usize, words: &Coefficients) {
        dot_poly_planes(words, &shared.phi[entry], &mut self.sums_z);
    }

    /// Reduce the six 64-bit accumulators modulo `q` into `d_z`.
    #[inline]
    #[must_use]
    pub fn finish_z(self) -> Ext6 {
        Ext6::reduced(self.sums_z)
    }
}

/// Accumulate `sums[c] += sum_{s<256} (words[s] as u32) * planes[c][s]` for
/// `c in 0..6`, dispatching to NEON on aarch64 and portable scalar elsewhere.
#[inline]
pub fn dot_poly_planes(
    words: &Coefficients,
    planes: &[[u32; RING_DEGREE]; DEGREE],
    sums: &mut [u64; DEGREE],
) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        neon::dot_poly_planes(words, planes, sums);
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        dot_poly_planes_portable(words, planes, sums);
    }
}

/// Portable scalar reference for [`dot_poly_planes`]: exact 64-bit integer
/// multiply-accumulate across all six coordinate planes.
#[inline]
pub fn dot_poly_planes_portable(
    words: &Coefficients,
    planes: &[[u32; RING_DEGREE]; DEGREE],
    sums: &mut [u64; DEGREE],
) {
    debug_assert!(words.iter().all(|&w| w >= 0 && (w as u32) < Q));
    for (sum, plane) in sums.iter_mut().zip(planes) {
        let mut acc = *sum;
        for (&w, &p) in words.iter().zip(plane) {
            acc += u64::from(w as u32) * u64::from(p);
        }
        *sum = acc;
    }
}

/// Selectable matrix-expansion and streamed-dot kernel for benchmarks and
/// equivalence tests.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExpansionKernel {
    /// Present two-state sequential `SHA3` permutation with NEON rejection parse.
    PresentPairedSha3,
    /// Persistent in-register 5-block two-state `SHA3` expansion (and
    /// lane-interleaved streamed dot) with sparse round-0 absorb.
    PairedSha3InReg,
    /// Portable backend through `dovetail_keccak`.
    Portable,
}

impl ExpansionKernel {
    /// Stable CLI and report identifier for this kernel.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::PresentPairedSha3 => "present-paired-sha3",
            Self::PairedSha3InReg => "paired-sha3-inreg",
            Self::Portable => "portable",
        }
    }
}

/// Expand the `k * l` NTT-domain matrices of `rhos` into `out` (length
/// `rhos.len() * k * l`) using `kernel`, enforcing the `5 + 1` matrix budget
/// on every seed.
///
/// Returns `Ok(false)` without modifying `out` when this CPU does not offer
/// `kernel`.
///
/// Panics if `out.len() != rhos.len() * set.params().k() * set.params().l()`.
pub fn try_expand_matrices_with_kernel(
    kernel: ExpansionKernel,
    set: ParameterSet,
    rhos: &[[u8; 32]],
    out: &mut [Coefficients],
) -> Result<bool> {
    let params = set.params();
    let cells = params.k() * params.l();
    assert_eq!(out.len(), rhos.len() * cells, "matrix output length");

    match kernel {
        ExpansionKernel::Portable => {
            let mut refs: Vec<&mut Coefficients> = out.iter_mut().collect();
            for verdict in expand_matrices_with_usage(params, rhos, &mut refs) {
                let _ = verdict?;
            }
            Ok(true)
        }
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ))]
        ExpansionKernel::PresentPairedSha3 => {
            let Some(token) = dovetail_keccak::Sha3Token::detect() else {
                return Ok(false);
            };
            neon::expand_matrices_present_paired_sha3(token, params, rhos, out)?;
            Ok(true)
        }
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ))]
        ExpansionKernel::PairedSha3InReg => {
            let Some(token) = dovetail_keccak::Sha3Token::detect() else {
                return Ok(false);
            };
            neon::expand_matrices_paired_sha3_inreg(token, params, rhos, out)?;
            Ok(true)
        }
        #[cfg(not(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        )))]
        ExpansionKernel::PresentPairedSha3 | ExpansionKernel::PairedSha3InReg => Ok(false),
    }
}

/// Run `logical_permutations` pure `Keccak-f[1600]` state permutations with
/// `kernel`'s underlying permutation primitive (no absorb, rejection, or dot),
/// returning a checksum word or `None` if `kernel` is unavailable on this CPU.
#[must_use]
pub fn bench_keccak_alone(kernel: ExpansionKernel, logical_permutations: usize) -> Option<u64> {
    match kernel {
        ExpansionKernel::Portable => {
            struct RunOut<'a> {
                perms: usize,
                out: &'a mut u64,
            }
            impl BackendClosure for RunOut<'_> {
                fn call_once<B: Backend>(self) {
                    let width = B::ParSize1600::USIZE;
                    let calls = self.perms.div_ceil(width);
                    let perm = B::get_par_f1600();
                    let mut st = ParState1600::<B>::default();
                    for lane in 0..width {
                        st[lane][0] = 0x1234_5678_9abc_def0_u64.wrapping_add(lane as u64);
                    }
                    for _ in 0..calls {
                        perm(&mut st);
                    }
                    *self.out = st.iter().fold(0_u64, |a, s| a ^ s[0]);
                }
            }
            let mut acc = 0_u64;
            dovetail_keccak::with_backend(RunOut {
                perms: logical_permutations,
                out: &mut acc,
            });
            Some(acc)
        }
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ))]
        ExpansionKernel::PresentPairedSha3 => {
            let token = dovetail_keccak::Sha3Token::detect()?;
            let calls = logical_permutations.div_ceil(2);
            let mut st = dovetail_keccak::StatePair([0_u64; 50]);
            st.0[0] = 0x1234_5678_9abc_def0;
            st.0[25] = 0xfedc_ba98_7654_3210;
            for _ in 0..calls {
                token.permute_pair(&mut st);
            }
            Some(st.0[0] ^ st.0[25])
        }
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ))]
        ExpansionKernel::PairedSha3InReg => {
            let token = dovetail_keccak::Sha3Token::detect()?;
            let calls = logical_permutations.div_ceil(2);
            let mut st = dovetail_keccak::InterleavedStatePair([0_u64; 50]);
            st.0[0] = 0x1234_5678_9abc_def0;
            st.0[1] = 0xfedc_ba98_7654_3210;
            for _ in 0..calls {
                token.permute_pair_interleaved(&mut st);
            }
            Some(st.0[0] ^ st.0[1])
        }
        #[cfg(not(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        )))]
        ExpansionKernel::PresentPairedSha3 | ExpansionKernel::PairedSha3InReg => None,
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod x86;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod low_prefix_tests;
