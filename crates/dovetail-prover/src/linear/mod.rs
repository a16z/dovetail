//! Linear sum-check over slices, records and coefficients.

mod records;
#[cfg(feature = "test-support")]
pub mod test_support;
mod weights;

pub use records::product_coefficients;
use records::RecordProver;
use weights::build_group_slice_weights;

use dovetail_bit_test::{engine, simd_contract};
use dovetail_proof::{binary_to_prime_lift::Weight as BridgeWeight, field::Ext2};
use dovetail_protocol::claims::{eq_table_lsb, LinearPoints};
use dovetail_types::{
    bit_table::layout::{TableLayout, RING_COEFFICIENTS},
    ParamSet,
};
use jolt_field::Zero;

/// Record-point groups for F1-F7: `0 = r_t`, `1 = r_{S,t}`, `2 = rho`.
const RECORD_GROUPS: usize = 3;

/// Reusable per-slice linear contractions computed via vectorized contraction kernels.
///
/// Independent of the batching scalars `beta`, so the prover computes this once
/// to derive all linear targets and then hands the summaries directly to
/// [`LinearProver::from_summaries`].
pub struct SliceSummaries<P: ParamSet> {
    marker: core::marker::PhantomData<P>,
    contracted: [Vec<Ext2>; RECORD_GROUPS],
    bridge_slice_c: Vec<Ext2>,
    record_eqs: [Vec<Ext2>; RECORD_GROUPS],
    bridge_e1: Vec<Ext2>,
    bridge_e2: Vec<Ext2>,
    bridge_e3: Vec<Ext2>,
}

impl<P: ParamSet> SliceSummaries<P> {
    /// Contract all live slices of `words` against the three record equality tables
    /// and the parity bridge factors using `dovetail-bit-test`'s vectorized contraction kernels.
    ///
    /// Absent padding slices (`live_slices..cube_slices`) are never read, and zero
    /// 8-record word octets inside live slices are skipped.
    fn compute(
        layout: &TableLayout<P>,
        records: usize,
        words: &[u64],
        points: &LinearPoints,
    ) -> Result<Self, String> {
        let log_records = records.ilog2() as usize;
        points.validate_padded_points::<P>(log_records)?;

        let record_eqs = [
            eq_table_lsb(&points.r_t),
            eq_table_lsb(&points.r_s_t),
            eq_table_lsb(&points.rho),
        ];

        let shape = LinearPoints::bridge_shape(layout, log_records)?;
        let bridge = BridgeWeight::new(shape, &points.r_h, points.xi)
            .map_err(|e| format!("bridge weight error: {e}"))?;
        let bridge_e1 = bridge.first().to_vec();
        let bridge_e2 = bridge.second().to_vec();
        let bridge_e3 = bridge.third().to_vec();

        let live_indices: Vec<usize> = (0..layout.live_slices).collect();
        let group_refs: [&[Ext2]; RECORD_GROUPS] = [&record_eqs[0], &record_eqs[1], &record_eqs[2]];
        let (group_results, bridge_results) = simd_contract::contract_slices_groups_and_bridge(
            words,
            records,
            &live_indices,
            &group_refs,
            &bridge_e1,
            &bridge_e2,
        )?;

        let total = layout.cube_slices * RING_COEFFICIENTS;
        let mut contracted = [
            vec![Ext2::zero(); total],
            vec![Ext2::zero(); total],
            vec![Ext2::zero(); total],
        ];
        for (slice, slice_groups) in group_results.into_iter().enumerate() {
            let off = slice * RING_COEFFICIENTS;
            for (g, vals) in slice_groups.into_iter().enumerate() {
                contracted[g][off..off + RING_COEFFICIENTS].copy_from_slice(&vals);
            }
        }
        let mut bridge_slice_c = vec![Ext2::zero(); layout.cube_slices];
        bridge_slice_c[..layout.live_slices].copy_from_slice(&bridge_results);

        Ok(Self {
            marker: core::marker::PhantomData,
            contracted,
            bridge_slice_c,
            record_eqs,
            bridge_e1,
            bridge_e2,
            bridge_e3,
        })
    }

    /// Full live-slice contraction with F8 weight masked strictly to the live `H`
    /// slices (`0..layout.h_slices`), zeroing weight `bridge_e3[h_slices..]`
    /// while retaining the full witness contractions across all live slices for
    /// sum-check folding rounds `0..slice_bits`.
    pub fn compute_h_masked(
        layout: &TableLayout<P>,
        records: usize,
        words: &[u64],
        points: &LinearPoints,
    ) -> Result<Self, String> {
        let mut summaries = Self::compute(layout, records, words, points)?;
        for slot in summaries.bridge_e3.iter_mut().skip(layout.h_slices) {
            *slot = Ext2::zero();
        }
        Ok(summaries)
    }
}

/// Constant and quadratic coefficients of `sum left[i] * right[i]` in the top bit,
/// skipping pairs where both `right[i]` and `right[i + half]` are zero.
#[must_use]
pub fn product_coefficients_sparse(left: &[Ext2], right: &[Ext2]) -> (Ext2, Ext2) {
    debug_assert_eq!(left.len(), right.len());
    let half = left.len() / 2;
    let zero = Ext2::zero();
    let (mut c0, mut c2) = (zero, zero);
    for idx in 0..half {
        let r0 = right[idx];
        let r1 = right[idx + half];
        if r0 == zero && r1 == zero {
            continue;
        }
        let l0 = left[idx];
        c0 += l0 * r0;
        c2 += (left[idx + half] - l0) * (r1 - r0);
    }
    (c0, c2)
}

/// Prover state for the linear term `Lambda_{F1..F8}` during the batched sum-check.
///
/// Folds the four structured components of `Lambda` as products of their factors
/// across every round range without ever materializing the `256 * N` `(t, i)`
/// weight table:
/// - slice rounds (`0..s`): `(M_p, W_p)` and `(c_8, beta[F8_INDEX] * E_3)`
/// - record-high rounds (`s..s+l-6`): `(A_p, eq_p)` (length `N`) and `(A_8, scaled E_2)` (length `N/64`)
/// - record-low rounds (`s+l-6..s+l`): `(A_p, eq_p)` (length `<= 64`) and `(U~, scaled E_1)` (length `2^14`)
/// - coefficient rounds (`s+l..d_U`): `(U~, combined tail weight)` (length `<= 256`)
pub struct LinearProver {
    remaining_slice_bits: usize,
    log_records: usize,
    records: Option<RecordProver>,
    /// Per-group slice weights `W_p(sigma, i)`, folded over bound slice bits.
    slice_weights: [Vec<Ext2>; RECORD_GROUPS],
    /// Per-group slice contractions `M_p(sigma, i)`, folded over bound slice bits.
    contracted: [Vec<Ext2>; RECORD_GROUPS],
    /// Bridge slice weight `beta[F8_INDEX] * E_3(sigma)` (zero outside H-cube).
    bridge_slice_w: Vec<Ext2>,
    /// Bridge slice contraction `c_8(sigma)`.
    bridge_slice_c: Vec<Ext2>,
    /// Record equality tables for `r_t`, `r_{S,t}`, `rho`.
    record_eqs: [Vec<Ext2>; RECORD_GROUPS],
    /// Bridge chunk factors `E_1` (`2^14`) and `E_2` (`2^(l-6)`).
    bridge_e1: Vec<Ext2>,
    bridge_e2: Vec<Ext2>,
}

impl LinearProver {
    /// Build linear prover state directly from precomputed [`SliceSummaries`].
    pub fn from_summaries<P: ParamSet>(
        layout: &TableLayout<P>,
        log_records: usize,
        summaries: SliceSummaries<P>,
        points: &LinearPoints,
        beta: &P::Linear<Ext2>,
    ) -> Self {
        let beta = beta.as_ref();
        let slice_weights = build_group_slice_weights(layout, points, beta);
        let mut bridge_slice_w = vec![Ext2::zero(); layout.cube_slices];
        for (dst, &e3) in bridge_slice_w.iter_mut().zip(&summaries.bridge_e3) {
            *dst = beta[P::F8_INDEX] * e3;
        }
        Self {
            remaining_slice_bits: layout.slice_bits,
            log_records,
            records: None,
            slice_weights,
            contracted: summaries.contracted,
            bridge_slice_w,
            bridge_slice_c: summaries.bridge_slice_c,
            record_eqs: summaries.record_eqs,
            bridge_e1: summaries.bridge_e1,
            bridge_e2: summaries.bridge_e2,
        }
    }

    /// Constant and quadratic round coefficients of the linear term.
    pub fn coefficients(&self, source: Option<&[Ext2]>) -> Result<(Ext2, Ext2), String> {
        if let Some(records) = &self.records {
            return records.coefficients(source);
        }
        let (mut c0, mut c2) = (Ext2::zero(), Ext2::zero());
        for g in 0..RECORD_GROUPS {
            let (a, b) = product_coefficients_sparse(&self.contracted[g], &self.slice_weights[g]);
            c0 += a;
            c2 += b;
        }
        let (a, b) = product_coefficients_sparse(&self.bridge_slice_c, &self.bridge_slice_w);
        Ok((c0 + a, c2 + b))
    }

    /// Bind the current top variable to `r`. At the final slice bit, `source`
    /// must hold the folded table immediately after `engine_prover.bind(r)`.
    pub fn bind(&mut self, r: Ext2, source: Option<&[Ext2]>) -> Result<(), String> {
        if let Some(records) = &mut self.records {
            records.bind(r);
            return Ok(());
        }
        for g in 0..RECORD_GROUPS {
            engine::fold(&mut self.slice_weights[g], r);
            engine::fold(&mut self.contracted[g], r);
        }
        engine::fold(&mut self.bridge_slice_w, r);
        engine::fold(&mut self.bridge_slice_c, r);
        if self.remaining_slice_bits == 1 {
            let src = source.ok_or("folded source missing at slice/record boundary")?;
            // Release the slice contractions before allocating record contractions.
            self.contracted = [Vec::new(), Vec::new(), Vec::new()];
            self.bridge_slice_c = Vec::new();
            self.records = Some(RecordProver::from_bound_slices(
                self.log_records,
                src,
                std::mem::take(&mut self.slice_weights),
                std::mem::take(&mut self.record_eqs),
                self.bridge_slice_w[0],
                std::mem::take(&mut self.bridge_e1),
                std::mem::take(&mut self.bridge_e2),
            )?);
            self.bridge_slice_w = Vec::new();
        }
        self.remaining_slice_bits -= 1;
        Ok(())
    }
}
