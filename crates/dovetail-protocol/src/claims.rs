//! LSB-first linear claim geometry and sampler projections.

use dovetail_proof::{
    binary_to_prime_lift::Shape as BridgeShape,
    field::{Ext2, Gf128},
};
use dovetail_types::bit_table::layout::{TableLayout, COEFF_BITS, QUOTIENT_ROWS};
use dovetail_types::{params::FIRST_DRAW_COUNT, ParamSet};
use jolt_field::{One, Zero};

pub const F1_OFFSET: usize = 0;
pub use dovetail_types::bit_table::F2_OFFSET;
/// Sign-index point coordinates (`r_e in E^6`, covering all selected challenge weights).
pub const SIGN_INDEX_BITS: usize = 6;
/// Bridge first-chunk variables (`i: 8` and `t_0..t_5: 6`).
pub const BRIDGE_FIRST_BITS: usize = 14;
/// Low record bits belonging to the bridge's first chunk.
pub const BRIDGE_LOW_RECORD_BITS: usize = BRIDGE_FIRST_BITS - COEFF_BITS;
/// Challenge points of families F1-F8, every coordinate block LSB-first.
#[derive(Clone, Debug)]
pub struct LinearPoints {
    pub r_i: Vec<Ext2>,
    pub r_j: Vec<Ext2>,
    pub r_t: Vec<Ext2>,
    pub r_s_tau: Vec<Ext2>,
    pub r_s_t: Vec<Ext2>,
    pub rho: Vec<Ext2>,
    pub rho_r: [Ext2; QUOTIENT_ROWS],
    pub r_e: Vec<Ext2>,
    pub r_h: Vec<Gf128>,
    pub xi: Ext2,
}

impl LinearPoints {
    pub fn validate_padded_points<P: ParamSet>(&self, log_records: usize) -> Result<(), String> {
        // The square layout uses its entire module basis. The padded layouts
        // require exact point dimensions before slicing out their live prefixes.
        if P::K == P::BLOCKS && P::L == P::BLOCKS {
            return Ok(());
        }
        if self.r_i.len() != COEFF_BITS
            || self.r_j.len() != P::BLOCKS.ilog2() as usize
            || self.r_t.len() != log_records
            || self.r_s_tau.len() != P::SAMPLER_SLOT_BITS
            || self.r_s_t.len() != log_records
            || self.rho.len() != log_records
            || self.r_e.len() != SIGN_INDEX_BITS
            || self.r_h.len()
                != P::ROSTER.hash_bits.next_power_of_two().ilog2() as usize + log_records
        {
            return Err("wrong point dimensions for the selected bit table".into());
        }
        Ok(())
    }

    /// Bridge shape `(14, log_records - 6, h_cube_slice_bits)`.
    pub fn bridge_shape<P: ParamSet>(
        layout: &TableLayout<P>,
        log_records: usize,
    ) -> Result<BridgeShape, String> {
        if log_records < BRIDGE_LOW_RECORD_BITS {
            return Err(format!("log_records {log_records} below 6"));
        }
        BridgeShape::new(
            BRIDGE_FIRST_BITS,
            log_records - BRIDGE_LOW_RECORD_BITS,
            layout.h_cube_slice_bits,
        )
        .map_err(|e| format!("bridge shape error: {e}"))
    }
}

/// LSB-first multilinear equality table: entry `x` is `prod_k eq1(point[k], (x >> k) & 1)`.
#[must_use]
pub fn eq_table_lsb(point: &[Ext2]) -> Vec<Ext2> {
    let mut table = vec![Ext2::zero(); 1_usize << point.len()];
    table[0] = Ext2::one();
    for (bit, &coord) in point.iter().enumerate() {
        let span = 1_usize << bit;
        let (low, high) = table.split_at_mut(span);
        for (l, h) in low.iter_mut().zip(&mut high[..span]) {
            let v = *l * coord;
            *h = v;
            *l -= v;
        }
    }
    table
}

/// Multilinear equality evaluation `prod_k (a[k]*b[k] + (1-a[k])*(1-b[k]))`.
#[must_use]
pub fn eq_eval(a: &[Ext2], b: &[Ext2]) -> Ext2 {
    debug_assert_eq!(a.len(), b.len());
    let one = Ext2::one();
    a.iter()
        .zip(b)
        .fold(one, |acc, (&x, &y)| acc * (x * y + (one - x) * (one - y)))
}

/// Equality weight of a Boolean index `index` at LSB-first point `point`.
#[must_use]
pub fn eq_at_index_lsb(point: &[Ext2], index: usize) -> Ext2 {
    let one = Ext2::one();
    point.iter().enumerate().fold(one, |acc, (bit, &r)| {
        if (index >> bit) & 1 == 1 {
            acc * r
        } else {
            acc * (one - r)
        }
    })
}

/// Split a `BitTest` binding-order point (MSB-first: `slice`, then `t`, then `i`)
/// into LSB-first `(r_slice, r_t, r_i)`.
#[must_use]
pub fn split_binding_point<P: ParamSet>(
    layout: &TableLayout<P>,
    log_records: usize,
    binding_point: &[Ext2],
) -> (Vec<Ext2>, Vec<Ext2>, Vec<Ext2>) {
    let s = layout.slice_bits;
    debug_assert_eq!(binding_point.len(), s + log_records + COEFF_BITS);
    let r_slice: Vec<Ext2> = binding_point[..s].iter().rev().copied().collect();
    let r_t: Vec<Ext2> = binding_point[s..s + log_records]
        .iter()
        .rev()
        .copied()
        .collect();
    let r_i: Vec<Ext2> = binding_point[s + log_records..]
        .iter()
        .rev()
        .copied()
        .collect();
    (r_slice, r_t, r_i)
}

// Wide module points cover eight physical blocks. Only the live prefix
// contributes, with a different boundary for responses and for rows.
#[must_use]
pub fn module_bases<P: ParamSet>(basis: &[Ext2]) -> (&[Ext2], &[Ext2]) {
    if P::K == P::BLOCKS && P::L == P::BLOCKS {
        (basis, basis)
    } else {
        (&basis[..P::L], &basis[..P::K])
    }
}

pub mod projection {
    use super::{Ext2, ParamSet};
    use dovetail_types::bit_table::layout::{RING_COEFFICIENTS, SAMPLER_COLUMNS};
    use jolt_field::Zero;

    // Entries are (family ordinal, flat physical cell, unbatched logical weight).
    pub fn visit_f3_weights_for<P: ParamSet>(
        slot_basis: &[Ext2],
    ) -> impl Iterator<Item = (usize, usize, Ext2)> + '_ {
        let (prefix, tail) =
            slot_basis[..P::LIVE_DRAWS].split_at(P::LIVE_DRAWS.min(RING_COEFFICIENTS));
        (0..SAMPLER_COLUMNS).flat_map(move |column| {
            [(0, prefix), (RING_COEFFICIENTS, tail)]
                .into_iter()
                .filter(|(_, weights)| !weights.is_empty())
                .flat_map(move |(draw, weights)| {
                    let (slice, bit) = P::ROSTER.sampler_cell(column, draw);
                    let start = slice * RING_COEFFICIENTS + bit;
                    weights
                        .iter()
                        .enumerate()
                        .map(move |(i, &weight)| (column, start + i, weight))
                })
        })
    }

    pub fn eval_projected_weight(
        entries: impl Iterator<Item = (usize, usize, Ext2)>,
        offset: usize,
        beta: &[Ext2],
        slice_basis: &[Ext2],
        coeff_basis: &[Ext2],
        record_eq: Ext2,
    ) -> Ext2 {
        let mut sum = Ext2::zero();
        for (column, cell, weight) in entries {
            let slice = cell / RING_COEFFICIENTS;
            let coeff = cell % RING_COEFFICIENTS;
            sum += beta[offset + column] * weight * slice_basis[slice] * coeff_basis[coeff];
        }
        sum * record_eq
    }

    pub fn visit_f4_weights_for<P: ParamSet>(
        slot_basis: &[Ext2],
    ) -> impl Iterator<Item = (usize, usize, Ext2)> + '_ {
        let (first, second) = slot_basis[..P::LIVE_DRAWS].split_at(super::FIRST_DRAW_COUNT);
        let runs = [
            (P::DRAW_BYTES_OFFSET, first),
            (P::SECOND_DRAW_OFFSET, second),
        ];
        runs.into_iter().flat_map(|(start, weights)| {
            weights.iter().enumerate().flat_map(move |(i, &weight)| {
                let base = start + 8 * i;
                (0..8).map(move |h| (h, base + h, weight))
            })
        })
    }

    pub fn visit_f5_weights_for<P: ParamSet>(
        label_basis: &[Ext2],
    ) -> impl Iterator<Item = (usize, usize, Ext2)> + '_ {
        use jolt_field::One;
        // Sign bits are chronological and labels descend from tau - 1.
        debug_assert!(label_basis.len() >= P::TAU);
        let live = P::TAU;
        let neg_two = -(Ext2::one() + Ext2::one());
        (0..live).map(move |u| {
            let cell = P::SIGN_BITS_OFFSET + u;
            (0, cell, neg_two * label_basis[live - 1 - u])
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{eq_at_index_lsb, eq_table_lsb, Ext2};
    use dovetail_proof::field::Fp;
    use jolt_field::{ExtField, Ring};

    #[test]
    fn equality_weights_use_the_first_coordinate_as_the_low_bit() {
        let lift = |x| Ext2::lift_base(Fp::from_i64(x));
        let point = [2, 3].map(lift);
        // At indices 0 through 3 the factors are (-1 or 2) times (-2 or 3).
        let expected = [2, -4, -3, 6].map(lift);

        assert_eq!(eq_table_lsb(&point), expected);
        for (index, weight) in expected.into_iter().enumerate() {
            assert_eq!(eq_at_index_lsb(&point, index), weight);
        }
    }
}
