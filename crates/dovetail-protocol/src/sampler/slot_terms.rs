//! Both roles combine the same six slot weights with the opened columns.

use super::{
    field_ops::{eq_point, ext_i64, lt_point},
    layout::{
        self, COL_ACCEPT, COL_BYTE, COL_COUNTER, COL_PRODUCTS, COL_SIGN, COL_SLACK, COL_V_MINUS,
        COL_V_PLUS, COUNTER_BITS,
    },
    live_weights::{live_eq_weight, live_strict_prefix},
    NUM_PRODUCTS, TOTAL_STAGE2_COLS,
};
use dovetail_proof::field::Ext2;
use dovetail_types::ParamSet;
use jolt_field::{One, Zero};

/// Layout-dependent products and residual for the slot summand.
/// The first 24 leaves have the same meaning in every piece layout.
pub struct Products {
    pub inactive: Ext2,
    pub high_byte: Ext2,
    pub byte: Ext2,
    pub target: Ext2,
    pub label: Ext2,
    pub residual: Ext2,
}

impl Products {
    /// Combine the products with the first 24 columns of `x` and the address,
    /// memory, cell, prefix, sign and read weights, in that order.
    #[must_use]
    pub fn weighted_value<P: ParamSet>(
        &self,
        x: &[Ext2],
        weights: &[Ext2; 6],
        alpha_c1: Ext2,
        alpha_c2: Ext2,
    ) -> Ext2 {
        let six = |first: usize| {
            x[first..first + COUNTER_BITS]
                .iter()
                .rev()
                .fold(Ext2::zero(), |v, &bit| v + v + bit)
        };
        let [address, memory, cell, prefix, sign, read] = *weights;
        let active = Ext2::one() - self.inactive;
        let accept = x[COL_ACCEPT];
        let value = x[COL_V_PLUS] - x[COL_V_MINUS];
        let signed = Ext2::one() - x[COL_SIGN] - x[COL_SIGN];
        let counter = six(COL_COUNTER);
        let last = i64::try_from(P::TAU - 1).expect("active counter below 63");
        let c1 = counter - ext_i64(64) * self.inactive - ext_i64(last);
        let margin = ext_i64(63) - six(COL_BYTE) - counter;
        let c2 =
            six(COL_SLACK) - self.high_byte * active * margin - ext_i64(64) * (active - accept);
        cell * (alpha_c1 * c1 + alpha_c2 * c2 + self.residual)
            + prefix * accept
            + read * value
            + accept
                * (address * self.byte
                    + memory * (self.target * value + self.byte * (signed - value))
                    + sign * signed * self.label)
    }
}

// For pair (a,b,p), the four multilinear one-hot coordinates are
// (1-a-b+p, a-p, b-p, p). Complementing a label reverses its four weights.
fn pair_product(bits: &[Ext2], products: &[Ext2], point: &[Ext2], complement: bool) -> Ext2 {
    let one = Ext2::one();
    bits.as_chunks::<2>()
        .0
        .iter()
        .zip(products)
        .zip(point.as_chunks::<2>().0)
        .fold(one, |outer, ((pair, &p), r)| {
            let (a, b) = (pair[0], pair[1]);
            let (u, v) = if complement {
                (one - r[0], one - r[1])
            } else {
                (r[0], r[1])
            };
            outer
                * ((one - v) * ((one - u) * (one - a - b + p) + u * (a - p))
                    + v * ((one - u) * (b - p) + u * p))
        })
}

/// Evaluate the fixed two-bit layout at the slot and record points `y` and `z`.
/// The caller supplies eight address coordinates, six sign coordinates,
/// `P::SAMPLER_SLOT_BITS` coordinates per slot point and equal-width record points.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn fixed_slot_terminal<P: ParamSet>(
    x: &[Ext2; TOTAL_STAGE2_COLS],
    r_a: &[Ext2],
    r_prime_slot: &[Ext2],
    r_t: &[Ext2],
    r_read_slot: &[Ext2],
    r_read_record: &[Ext2],
    rho: &[Ext2],
    r_e: &[Ext2],
    r_c_slot: &[Ext2],
    r_c_record: &[Ext2],
    alpha_addr: Ext2,
    alpha_c1: Ext2,
    alpha_c2: Ext2,
    alpha_sign: Ext2,
    alpha_read: Ext2,
    beta_val: Ext2,
    beta_final: Ext2,
    gamma_prod: &[Ext2; NUM_PRODUCTS],
    y: &[Ext2],
    z: &[Ext2],
) -> Ext2 {
    let rt = eq_point(r_t, z);
    let ct = eq_point(r_c_record, z);
    // Only the counter and product destinations exclude padded slots.
    // On a full cube their weights reduce to ordinary equality and order.
    let (cell, prefix) = if layout::has_padding::<P>() {
        (
            live_eq_weight(P::LIVE_DRAWS, r_c_slot, y),
            live_strict_prefix(P::LIVE_DRAWS, y, r_c_slot),
        )
    } else {
        (eq_point(r_c_slot, y), lt_point(y, r_c_slot))
    };
    let weights = [
        alpha_addr * rt * eq_point(r_prime_slot, y),
        rt * (beta_val * lt_point(y, r_prime_slot) + beta_final),
        ct * cell,
        alpha_c1 * ct * prefix,
        alpha_sign * eq_point(rho, z),
        alpha_read * eq_point(r_read_record, z) * eq_point(r_read_slot, y),
    ];
    let mut residual = Ext2::zero();
    let first_bits = [16_usize, 18, 20, 22, 0, 2, 4];
    for (k, first) in first_bits.into_iter().enumerate() {
        residual += gamma_prod[k] * (x[COL_PRODUCTS + k] - x[first] * x[first + 1]);
    }
    Products {
        inactive: x[28] * x[29] * x[30],
        high_byte: x[27],
        byte: pair_product(&x[COL_BYTE..COL_PRODUCTS], &x[COL_PRODUCTS..28], r_a, false),
        target: r_a[6] * r_a[7] * pair_product(&x[..COUNTER_BITS], &x[28..], r_a, true),
        label: pair_product(&x[..COUNTER_BITS], &x[28..], r_e, false),
        residual,
    }
    .weighted_value::<P>(x, &weights, alpha_c1, alpha_c2)
}
