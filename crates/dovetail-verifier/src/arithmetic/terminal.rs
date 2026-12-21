use super::{ArithmeticStageOutput, ArithmeticTerminal, PendingArithmeticCheck};
use akita_error::AkitaError;
use dovetail_mldsa::params::Q;
use dovetail_mldsa_arith::quotient_bridge::{ColumnWeights, HALF};
use dovetail_proof::field::{Ext2, Fp};
use dovetail_protocol::{
    arithmetic::response_shift,
    claims::{eq_eval, eq_table_lsb},
};
use dovetail_types::{bit_table::layout::QUOTIENT_ROWS as LIVE_ROWS, ParamSet};
use jolt_field::{ExtField, One, Ring, Zero};

/// Evaluate the degree-4 combined summand. Wide callers center the response
/// with its live-prefix shift before passing it; ML-DSA-44 passes the shifted leaf.
///
/// Notice the `+` sign on `w_y * y_circ`: the first reduction identity is
/// `I = <w_z, z> + <w_y, y> + <w_c, c> = v + q V`.
#[inline]
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn eval_combined_summand<P: ParamSet, const H: usize>(
    z_shifted: Ext2,
    low: Ext2,
    s: Ext2,
    h: Ext2,
    e: Ext2,
    w_bits: [Ext2; H],
    w_z: Ext2,
    w_y: Ext2,
    eq_uh: Ext2,
    varsigma: Ext2,
    alpha_uh: Ext2,
) -> Ext2 {
    const {
        assert!(H == P::HIGH_PLANES && (H == 4 || H == 6));
    }
    let one = Ext2::one();
    let gamma2 = Ext2::lift_base(Fp::from_u64(P::GAMMA2));
    let alpha = gamma2 + gamma2;
    let z_shift = if H == 6 {
        Ext2::lift_base(Fp::from_i64(P::Z_SHIFT))
    } else {
        Ext2::zero()
    };
    let top = Ext2::lift_base(Fp::from_i64(P::TOP_HIGH_PART));

    let mut w1 = w_bits[0];
    for (bit, &value) in w_bits.iter().enumerate().skip(1) {
        w1 += value * Ext2::lift_base(Fp::from_u64(1 << bit));
    }

    let two_s_minus_1 = s + s - one;
    let delta = h * two_s_minus_1;
    let h_one_minus_s = h * (one - s);
    let wrap = e * (one - h_one_minus_s - h_one_minus_s);

    let y_circ = alpha * (w1 - delta) + gamma2 * s + low - wrap;
    let u1 = if H == 6 {
        w_bits[5] * (w_bits[4] + w_bits[3] * w_bits[2])
    } else {
        Ext2::zero()
    };
    let u2 = e * (w1 - top * h_one_minus_s);

    w_z * (z_shifted - z_shift) + w_y * y_circ + alpha_uh * eq_uh * (u1 + varsigma * u2)
}

/// Evaluate the terminal claim from the two row-weighted column projections.
#[must_use]
fn terminal_claim<P: ParamSet, const H: usize>(
    output: &ArithmeticStageOutput<H>,
    r_uh: &[Ext2],
    varsigma: Ext2,
    alpha_uh: Ext2,
    response_projection: Ext2,
    lifted_projection: Ext2,
) -> Ext2 {
    let eq_rho_t = eq_eval(&output.rho, &output.r_t);
    let response_weight = eq_rho_t * response_projection;
    let lifted_weight = eq_rho_t * lifted_projection;

    let mut r_c = Vec::with_capacity(output.r_i.len() + output.r_j.len() + output.r_t.len());
    r_c.extend_from_slice(&output.r_i);
    r_c.extend_from_slice(&output.r_j);
    r_c.extend_from_slice(&output.r_t);
    let eq_uh = eq_eval(r_uh, &r_c);
    let [mut shifted, low, sign, hint, wrap] = output.f1_leaves;
    if H == 4 {
        shifted -= response_shift::<P>(&output.r_j);
    }
    eval_combined_summand::<P, H>(
        shifted,
        low,
        sign,
        hint,
        wrap,
        output.f2_leaves,
        response_weight,
        lifted_weight,
        eq_uh,
        varsigma,
        alpha_uh,
    )
}

pub const PACKED_BLOCK: usize = 1 << 9;
const _: () = assert!(PACKED_BLOCK == 512);

// Each 512-term block in `PackedWeights::dot` accumulates products of a `u32`
// limb and a shifted centered weight in `[0, Q - 1]`, staying below `u64::MAX`.
const _: () =
    assert!((PACKED_BLOCK as u128) * (u32::MAX as u128) * ((Q - 1) as u128) <= u64::MAX as u128);

/// Limb tables shared by the centered column products at one evaluation point.
pub struct PackedWeights {
    limbs: [Vec<u32>; 4],
    bias: Ext2,
}

impl PackedWeights {
    #[must_use]
    pub fn new(weights: &[Ext2]) -> Self {
        let limb = |idx: usize| -> Vec<u32> {
            weights
                .iter()
                .map(|w| {
                    let coord = if idx < 2 { w.c0() } else { w.c1() };
                    (coord.to_canonical_u64() >> (32 * (idx % 2))) as u32
                })
                .collect()
        };
        let total: Ext2 = weights.iter().copied().sum();
        Self {
            limbs: core::array::from_fn(limb),
            bias: total * Ext2::lift_base(Fp::from_u64(u64::from(HALF.unsigned_abs()))),
        }
    }

    /// Values must be centered modulo Q and match the weight count.
    #[must_use]
    pub fn dot(&self, values: &[i32]) -> Ext2 {
        assert_eq!(
            values.len(),
            self.limbs[0].len(),
            "packed weight dot length"
        );
        debug_assert!(
            values.iter().all(|&v| v.abs() <= HALF),
            "PackedWeights::dot requires centered weights in [-(q-1)/2, (q-1)/2]"
        );
        let mut sums = [0_u128; 4];
        for (block, vals) in values.chunks(PACKED_BLOCK).enumerate() {
            let start = block * PACKED_BLOCK;
            for (sum, limbs) in sums.iter_mut().zip(&self.limbs) {
                let mut lane = 0_u64;
                for (&limb, &val) in limbs[start..start + vals.len()].iter().zip(vals) {
                    let sh = (val + HALF) as u32;
                    lane += u64::from(limb) * u64::from(sh);
                }
                *sum += u128::from(lane);
            }
        }
        let coord = |lo: u128, hi: u128| Fp::from_u128(lo + (hi << 32));
        Ext2::new(coord(sums[0], sums[1]), coord(sums[2], sums[3])) - self.bias
    }
}

/// Evaluate key-independent `W_c~(r_a, r_t)` for Sampler Stage 1c terminal check.
#[must_use]
pub fn eval_sampler_w_c(
    col_weights: &ColumnWeights,
    rho: &[Ext2],
    rho_r: &[Ext2; LIVE_ROWS],
    r_a: &[Ext2],
    r_sam_t: &[Ext2],
) -> Ext2 {
    let eq_rho_t = eq_eval(rho, r_sam_t);
    let cell_pw = PackedWeights::new(&eq_table_lsb(r_a));
    let mut inner = Ext2::zero();
    for (r, &scale) in rho_r.iter().enumerate() {
        inner += scale * cell_pw.dot(col_weights.sampled(r));
    }
    eq_rho_t * inner
}

/// Complete the verifier's terminal check of the combined first-reduction +
/// `UseHint` sum-check using the key-independent `ColumnWeights`.
pub fn finish_verify_arithmetic_for<P: ParamSet, const H: usize>(
    pending: &PendingArithmeticCheck<H>,
    col_weights: &ColumnWeights,
) -> Result<(), AkitaError> {
    pending.terminal.check::<P, H>(&pending.output, col_weights)
}

impl ArithmeticTerminal {
    /// Compare the final quartic claim with the weighted leaves at the sum-check point.
    pub fn check<P: ParamSet, const H: usize>(
        &self,
        output: &ArithmeticStageOutput<H>,
        col_weights: &ColumnWeights,
    ) -> Result<(), AkitaError> {
        let mut r_c_ij = Vec::with_capacity(output.r_i.len() + output.r_j.len());
        r_c_ij.extend_from_slice(&output.r_i);
        r_c_ij.extend_from_slice(&output.r_j);

        let low_pw = PackedWeights::new(&eq_table_lsb(&r_c_ij));
        let mut response_projection = Ext2::zero();
        let mut lifted_projection = Ext2::zero();
        for r in 0..LIVE_ROWS {
            response_projection += output.rho_r[r] * low_pw.dot(col_weights.response(r));
            lifted_projection += output.rho_r[r] * low_pw.dot(col_weights.lifted(r));
        }
        let expected = terminal_claim::<P, H>(
            output,
            &self.r_uh,
            self.varsigma,
            self.alpha_uh,
            response_projection,
            lifted_projection,
        );
        if expected != self.running_claim {
            return Err(AkitaError::InvalidProof);
        }
        Ok(())
    }
}
