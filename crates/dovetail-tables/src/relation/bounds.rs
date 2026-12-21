//! Integer bounds shared by statement planning and witness construction.

use dovetail_mldsa::{
    params::{Q, RING_DEGREE},
    Params,
};

/// Proof-field modulus `2^64-59`, distinct from the product NTT prime.
pub const P64: u128 = (1u128 << 64) - 59;

/// Conservative proved quotient window: `v_lo + 2^15*v_hi`, where
/// `0 <= v_lo < 2^15` and `-2^17 <= v_hi < 2^17`.
/// Consequently `|v| < 2^15 + 2^15*2^17`. This is a range-proof bound,
/// not merely the smaller magnitude observed for honest signatures.
pub const PROVEN_QUOTIENT_WINDOW: u128 = (1 << 15) + (1 << 15) * (1 << 17);

/// No-wrap bound `2B + q*max(ceil(B/q), PROVEN_QUOTIENT_WINDOW)`.
/// Here `B=l*RING_DEGREE*(q/2)*gamma1 + tau*1023*8192 + q` bounds the
/// integer product and canonical subtraction. At the largest profile,
/// `B < 2^52` and the total is below `2^56 < P64/2`.
#[must_use]
pub fn no_wrap_bound(p: &Params) -> u128 {
    let b = product_bound(p);
    2 * b + u128::from(Q) * b.div_ceil(u128::from(Q)).max(PROVEN_QUOTIENT_WINDOW)
}

/// Bound on the lifted integer product and canonical subtraction.
#[must_use]
pub fn product_bound(p: &Params) -> u128 {
    p.l() as u128 * RING_DEGREE as u128 * u128::from(Q / 2) * u128::from(p.gamma1())
        + u128::from(p.tau()) * u128::from(Q - 1)
        + u128::from(Q)
}

#[cfg(test)]
mod tests {
    use super::product_bound;
    use dovetail_mldsa::params::{D_DROPPED_BITS, Q};
    use dovetail_mldsa::public;
    use dovetail_mldsa::ParameterSet;

    /// Pins `product_bound` for ML-DSA-44, 65, and 87 to hand-evaluated values
    /// of this crate's own bound formula at the FIPS 204 Table 1 parameters
    /// (pins the formula; not tied to a standard literal or to the native
    /// crate), and ties the `q - 1` term (`1023 << 13`) to the maximum
    /// coefficient decoded by native `public::shifted_t1`.
    ///
    /// Not covered: `no_wrap_bound`, `PROVEN_QUOTIENT_WINDOW`, and `P64` (all
    /// statement-local range-proof constants with no `dovetail-mldsa` or
    /// FIPS 204 counterpart), independent derivation of `product_bound`'s
    /// formula beyond `shifted_t1`, witness construction, and proof soundness.
    #[test]
    fn product_bound_ties_to_native_shifted_t1_and_fips_204() {
        // This crate's `product_bound` formula evaluated by hand at the FIPS 204
        // Table 1 parameters (`q = 8_380_417`, `n = 256`, `d = 13`, and per-set
        // `l, tau, gamma1`); pins the formula, not tied to FIPS 204 or native.
        let cases = [
            (ParameterSet::MlDsa44, 562_400_532_824_065_u128),
            (ParameterSet::MlDsa65, 2_812_001_407_057_921_u128),
            (ParameterSet::MlDsa87, 3_936_801_894_457_345_u128),
        ];
        assert_eq!(cases.map(|(set, _)| set), ParameterSet::ALL);

        for (set, expected_product) in cases {
            let p = set.params();
            let name = set.name();
            let all_ones_pk = vec![0xff_u8; p.public_key_bytes()];
            let shifted = public::shifted_t1(set, &all_ones_pk).unwrap();
            assert_eq!(shifted.polys().len(), p.k(), "{name}");
            let max_shifted = shifted
                .polys()
                .iter()
                .flat_map(|poly| poly.coeffs().iter().copied())
                .max()
                .unwrap();
            let max_shifted_u32 = u32::try_from(max_shifted).unwrap();
            // FIPS 204 Table 1 (`q`, `d`) & Algorithm 22 (`t1` is 10 bits): `1023 * 2^13 = q - 1`.
            assert_eq!(max_shifted_u32, 8_380_416_u32, "{name}");
            assert_eq!(max_shifted_u32, 1023_u32 << D_DROPPED_BITS, "{name}");
            assert_eq!(max_shifted_u32, Q - 1, "{name}");
            assert_eq!(product_bound(p), expected_product, "{name}");
        }
    }
}
