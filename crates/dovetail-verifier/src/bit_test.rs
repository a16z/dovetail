//! Bit-test admission, batched sum-check replay and terminal verification.

use dovetail_mldsa::params::Q;
use dovetail_mldsa_arith::{
    extension::{reduce46, Ext6, DEGREE, NON_RESIDUE},
    quotient_bridge::centred,
};
use dovetail_proof::field::{Ext2, Fp};
use dovetail_proof::parallel::{has_parallel_verifier_workers, join_verifier};
use dovetail_protocol::{
    bit_test::residue_targets_from_sums,
    claims::{eq_at_index_lsb, eq_table_lsb, split_binding_point},
    native::ClearQuotients,
};
use dovetail_types::{
    bit_table::layout::{TableLayout, V_RESIDUE_BITS},
    ParamSet,
};
use jolt_field::{ExtField, One, Ring, Zero};

mod replay;
pub use replay::{
    verify_bit_test_for, BitTest, Projection, ProjectionError, RejectedTerminal, SumcheckError,
    TRACE_TARGET,
};

mod weight;
pub use weight::{eval_linear_weight_at_point_h_masked, linear_weight_parts, LinearWeightParts};

/// Number of distinct diagonals in `factor_lifts(e)`: `6` lower-triangular
/// diagonals (`centred(w[d])` for `d = 0..6`, where `t >= u`) and `5`
/// upper-triangular diagonals (`centred((7 * w[d]) mod q)` for `d = 1..6`,
/// where `t < u`).
const FACTOR_DIAGONALS: usize = 2 * DEGREE - 1;

const HALF_Q: i32 = ((Q - 1) / 2).cast_signed();
const _: () = assert!(DEGREE == 6 && NON_RESIDUE == 7 && FACTOR_DIAGONALS == 11);

/// Compute the 6 unshifted targets `tau_{res, t} = T_t + q V_{2, t} + 2^22 * sum_{i,u} Omega_i^{(t,u)}`
/// from `(record_weights, target, clear)` using the 11 distinct diagonals of `factor_lifts`.
#[must_use]
pub fn compute_residue_tie_targets(
    record_weights: &[Ext6],
    target: Ext6,
    clear: ClearQuotients,
) -> [Ext2; DEGREE] {
    let mut diag_c0 = [0_i128; DEGREE];
    let mut diag_c7 = [0_i128; DEGREE - 1];
    for &e_i in record_weights {
        let w = e_i.words();
        diag_c0[0] += i128::from(centred(w[0]));
        for d in 1..DEGREE {
            diag_c0[d] += i128::from(centred(w[d]));
            let scaled = reduce46(u64::from(w[d]) * u64::from(NON_RESIDUE));
            diag_c7[d - 1] += i128::from(centred(scaled));
        }
    }
    let mut omega_sums = [0_i128; DEGREE];
    for t in 0..DEGREE {
        let mut row = 0_i128;
        for &v in &diag_c0[..=t] {
            row += v;
        }
        for &v in &diag_c7[t..] {
            row += v;
        }
        omega_sums[t] = row;
    }
    residue_targets_from_sums(&omega_sums, target, clear)
}

// Accumulate the 11 distinct diagonals of `factor_lifts(e_i) + half_q` in u128 limbs,
// flushing u64 block accumulators every 256 records (256 * 2^32 * 2^23 < 2^64):
// slots 0..6 hold `centred(w[d]) + half_q` (t >= u, d = t - u),
// slots 6..11 hold `centred((7 * w[d]) mod q) + half_q` (t < u, d = t - u + 6 in 1..6).
fn accum_chunk(eq_chunk: &[Ext2], rec_chunk: &[Ext6]) -> [[u64; 4]; FACTOR_DIAGONALS] {
    let mut blk = [[0_u64; 4]; FACTOR_DIAGONALS];
    for (&eq_val, &e_i) in eq_chunk.iter().zip(rec_chunk) {
        let c0 = eq_val.c0().to_canonical_u64();
        let c1 = eq_val.c1().to_canonical_u64();
        let l0 = u64::from(c0 as u32);
        let l1 = c0 >> 32;
        let l2 = u64::from(c1 as u32);
        let l3 = c1 >> 32;
        let w = e_i.words();
        let sh0 = u64::from((centred(w[0]) + HALF_Q) as u32);
        blk[0][0] += l0 * sh0;
        blk[0][1] += l1 * sh0;
        blk[0][2] += l2 * sh0;
        blk[0][3] += l3 * sh0;
        for d in 1..DEGREE {
            let sh_lo = u64::from((centred(w[d]) + HALF_Q) as u32);
            blk[d][0] += l0 * sh_lo;
            blk[d][1] += l1 * sh_lo;
            blk[d][2] += l2 * sh_lo;
            blk[d][3] += l3 * sh_lo;
            let scaled = reduce46(u64::from(w[d]) * u64::from(NON_RESIDUE));
            let sh_hi = u64::from((centred(scaled) + HALF_Q) as u32);
            let hi_slot = DEGREE + d - 1;
            blk[hi_slot][0] += l0 * sh_hi;
            blk[hi_slot][1] += l1 * sh_hi;
            blk[hi_slot][2] += l2 * sh_hi;
            blk[hi_slot][3] += l3 * sh_hi;
        }
    }
    blk
}

// Split only large tables. The proof crate owns the verifier parallelism
// gate, including its serial fallback. All partial sums are exact integers.
fn accumulate(eq: &[Ext2], records: &[Ext6]) -> [[u128; 4]; FACTOR_DIAGONALS] {
    if records.len() >= 2048 && has_parallel_verifier_workers() {
        let mid = records.len() / 2;
        let (a, b) = records.split_at(mid);
        let (x, y) = eq.split_at(mid.min(eq.len()));
        let (mut left, right) = join_verifier(|| accumulate(x, a), || accumulate(y, b));
        for slot in 0..FACTOR_DIAGONALS {
            for l in 0..4 {
                left[slot][l] += right[slot][l];
            }
        }
        return left;
    }
    let mut sums = [[0_u128; 4]; FACTOR_DIAGONALS];
    for (eq_chunk, rec_chunk) in eq.chunks(256).zip(records.chunks(256)) {
        let blk = accum_chunk(eq_chunk, rec_chunk);
        for slot in 0..FACTOR_DIAGONALS {
            for l in 0..4 {
                sums[slot][l] += u128::from(blk[slot][l]);
            }
        }
    }
    sums
}

/// Evaluate the batched second-reduction weight at `binding_point` on the verifier.
#[must_use]
pub fn eval_residue_tie_weight<P: ParamSet>(
    layout: &TableLayout<P>,
    log_records: usize,
    record_weights: &[Ext6],
    beta_res: &[Ext2; DEGREE],
    binding_point: &[Ext2],
) -> Ext2 {
    let (r_slice, r_t, r_i) = split_binding_point(layout, log_records, binding_point);
    let eq_s = eq_at_index_lsb(&r_slice, layout.v_res_slice());
    let eq_i = eq_table_lsb(&r_i);
    let mut b_u = [Ext2::zero(); DEGREE];
    for u in 0..DEGREE {
        let mut acc = Ext2::zero();
        for k in (0..V_RESIDUE_BITS).rev() {
            acc = acc + acc + eq_i[u * V_RESIDUE_BITS + k];
        }
        b_u[u] = eq_s * acc;
    }

    let eq_t = eq_table_lsb(&r_t);

    let half_q_ext = Ext2::lift_base(Fp::from_u64(HALF_Q as u64));

    let limb_sums = accumulate(&eq_t, record_weights);

    let diag_vals: [Ext2; FACTOR_DIAGONALS] = core::array::from_fn(|slot| {
        let ls = limb_sums[slot];
        Ext2::new(
            Fp::from_u128(ls[0] + (ls[1] << 32)),
            Fp::from_u128(ls[2] + (ls[3] << 32)),
        ) - half_q_ext
    });

    let mut total = Ext2::zero();
    for t in 0..DEGREE {
        let mut row_acc = Ext2::zero();
        for u in 0..DEGREE {
            let s_tu = if t >= u {
                diag_vals[t - u]
            } else {
                diag_vals[DEGREE + (t + DEGREE - u) - 1]
            };
            row_acc += b_u[u] * s_tu;
        }
        total += beta_res[t] * row_acc;
    }
    total
}

/// Multilinear extension of the indicator of `i >= first` at `coeff`, the
/// coefficient coordinates least significant bit first.
#[must_use]
pub fn at_least(coeff: &[Ext2], first: usize) -> Ext2 {
    let one = Ext2::one();
    let mut acc = one;
    for (bit, &x) in coeff.iter().enumerate() {
        acc = if (first >> bit) & 1 == 1 {
            x * acc
        } else {
            x + (one - x) * acc
        };
    }
    acc
}

/// The public selector of the filler cells at a slice point and a coefficient
/// point: `sum_k eq(slice, s_k) * [i >= payload_k]`, independent of the record.
#[must_use]
pub fn filler_weight(windows: &[(usize, usize)], slice: &[Ext2], coeff: &[Ext2]) -> Ext2 {
    let mut total = Ext2::zero();
    for &(index, payload) in windows {
        total += eq_at_index_lsb(slice, index) * at_least(coeff, payload);
    }
    total
}
