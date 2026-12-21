//! ML-DSA lane profile and supported record counts.
use crate::relation::descriptor::RepeatedDescriptor;
use dovetail_commitment::mldsa::aggregate::AggregateSize;
use dovetail_mldsa::ParameterSet;

// The three parameters from which the configuration crate derives the ranges
// of the response and of the shifted low part are those of ML-DSA-44.
const _: () = {
    use dovetail_commitment::mldsa::aggregate::range_bits::{BETA, GAMMA1, GAMMA2};
    let set = ParameterSet::MlDsa44.params();
    assert!(GAMMA1 == set.gamma1() as i64);
    assert!(BETA == set.beta() as i64);
    assert!(GAMMA2 == set.gamma2() as i64);
};

/// Selected lane shape with a fixed supported batch capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaneProfile {
    batch_size: usize,
    descriptor: RepeatedDescriptor,
}

/// Unsupported batch capacity for the lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProfileError {
    /// The batch size is not one of the supported lane capacities.
    BatchSize,
}

impl std::fmt::Display for ProfileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BatchSize => f.write_str("unsupported ML-DSA lane batch size"),
        }
    }
}

impl std::error::Error for ProfileError {}

impl LaneProfile {
    pub const BATCH_SIZES: [usize; AggregateSize::ALL.len()] = AggregateSize::RECORD_ARRAY;
    pub fn new(set: ParameterSet, batch_size: usize) -> Result<Self, ProfileError> {
        if !Self::BATCH_SIZES.contains(&batch_size) {
            return Err(ProfileError::BatchSize);
        }
        let descriptor = RepeatedDescriptor::for_batch(set, batch_size.ilog2())
            .map_err(|_| ProfileError::BatchSize)?;
        Ok(Self {
            batch_size,
            descriptor,
        })
    }
    #[must_use]
    pub fn batch_size(self) -> usize {
        self.batch_size
    }

    #[inline]
    pub(crate) fn parameter_set(&self) -> ParameterSet {
        self.descriptor.parameter_set()
    }

    /// Conservative coefficient no-wrap bound from the accepted S2 windows.
    ///
    /// Bounds the centered negacyclic A*z-c*t1 coefficient, q times the
    /// split quotient, and the virtual r1*2*gamma2+r0+e*q independently.
    /// A04's three `(r0, e, s)` windows have union `[-gamma2, gamma2]`,
    /// so the r0 contribution is exactly gamma2 (95232 for ML-DSA-44).
    /// This uses the full accepted quotient limbs, never an honest estimate.
    #[must_use]
    pub fn integer_no_wrap_bound(self) -> u128 {
        let p = self.descriptor.parameter_set().params();
        let q = u128::from(dovetail_mldsa::params::Q);
        let z = u128::from(p.gamma1() - p.beta() - 1);
        let y =
            p.l() as u128 * 256 * (q / 2) * z + u128::from(p.tau()) * u128::from(1023_u32 << 13);
        let v = (1_u128 << 30) - 1;
        let w = u128::from(p.high_bits_modulus() - 1) * 2 * u128::from(p.gamma2())
            + u128::from(p.gamma2())
            + q;
        y + q * v + w
    }
    #[must_use]
    pub fn descriptor(self) -> RepeatedDescriptor {
        self.descriptor
    }
}

/// Maximum magnitude of the 30-bit split per-coefficient quotient
/// `v_lo + 2^15 v_hi` used by [`LaneProfile::integer_no_wrap_bound`].
pub const SPLIT_QUOTIENT_BOUND: u128 = (1_u128 << 30) - 1;

/// Bit width of each unsigned public-key coefficient `t1`:
/// `bitlen(Q - 1) - D_DROPPED_BITS = 23 - 13 = 10`, shared by all three
/// FIPS 204 parameter sets.
#[inline]
#[must_use]
pub const fn t1_bits() -> u32 {
    let q_bits = (dovetail_mldsa::params::Q - 1).bit_width();
    q_bits - dovetail_mldsa::params::D_DROPPED_BITS
}

/// Largest unsigned `t1` coefficient, `2^t1_bits() - 1 = 1023`.
#[inline]
#[must_use]
pub const fn t1_max() -> u32 {
    (1_u32 << t1_bits()) - 1
}

/// Largest shifted public-key coefficient `t1 * 2^d`:
/// `((1 << t1_bits()) - 1) << D_DROPPED_BITS = 1023 << 13 = Q - 1 = 8_380_416`.
#[inline]
#[must_use]
pub const fn t1_shifted_max() -> u32 {
    t1_max() << dovetail_mldsa::params::D_DROPPED_BITS
}

/// Inclusive magnitude bound on each centered response coefficient `z`:
/// FIPS 204 requires `||z||_inf < gamma1 - beta`, so `|z| <= gamma1 - beta - 1`
/// (`130_993`, `524_091`, and `524_167` for `MlDsa44`, `MlDsa65`, and `MlDsa87`).
#[inline]
#[must_use]
pub const fn response_bound(set: ParameterSet) -> u32 {
    let p = set.params();
    p.gamma1() - p.beta() - 1
}

/// Hamming weight `tau` of the challenge polynomial `c` (`39`, `49`, `60`).
#[inline]
#[must_use]
pub const fn challenge_weight(set: ParameterSet) -> u32 {
    set.params().tau()
}

/// Coefficient infinity-norm bound `beta = tau * eta` on `c * s1` and `c * s2`
/// (`78`, `196`, `120`).
///
/// Each coefficient of `c * s` is a sum of at most `tau` terms of magnitude at
/// most `eta`. In verification the secret `s` is absent and `c * s` enters the
/// lane only through `beta` in [`response_bound`].
#[inline]
#[must_use]
pub const fn challenge_secret_bound(set: ParameterSet) -> u32 {
    let p = set.params();
    p.tau() * p.eta()
}

/// Exact worst-case magnitude of one coefficient of `c * t1 * 2^d`:
/// `tau * t1_shifted_max()` (`326_836_224`, `410_640_384`, `502_824_960`).
///
/// Since `c` has at most `tau` nonzero entries in `{-1, 1}` and each `t1 * 2^d`
/// coefficient lies in `[0, t1_shifted_max()]`, each negacyclic product
/// coefficient sums at most `tau` terms of magnitude at most `1023 << 13`.
#[inline]
#[must_use]
pub const fn challenge_t1_shifted_bound(set: ParameterSet) -> u128 {
    (set.params().tau() as u128) * (t1_shifted_max() as u128)
}

/// Exact worst-case magnitude of one coefficient of `A * z` over the integers:
/// `l * RING_DEGREE * ((Q - 1) / 2) * (gamma1 - beta - 1)`.
///
/// Each row of `A` holds `l` polynomials of degree below 256 with centered
/// coefficients in `[-(Q - 1) / 2, (Q - 1) / 2]`, and each `z` entry satisfies
/// `|z| <= gamma1 - beta - 1`.
#[inline]
#[must_use]
pub const fn az_coefficient_bound(set: ParameterSet) -> u128 {
    let p = set.params();
    let half_q = (dovetail_mldsa::params::Q / 2) as u128;
    (p.l() as u128)
        * (dovetail_mldsa::params::RING_DEGREE as u128)
        * half_q
        * (response_bound(set) as u128)
}

/// Exact worst-case magnitude of one centered negacyclic coefficient of
/// `A * z - c * t1 * 2^d` over the integers:
/// `az_coefficient_bound(set) + challenge_t1_shifted_bound(set)`.
#[inline]
#[must_use]
pub const fn module_coefficient_bound(set: ParameterSet) -> u128 {
    az_coefficient_bound(set) + challenge_t1_shifted_bound(set)
}

/// Conservative magnitude bound on the virtual commitment term
/// `r1 * 2 * gamma2 + r0 + e * q` of [`LaneProfile::integer_no_wrap_bound`]:
/// `(high_bits_modulus - 1) * 2 * gamma2 + gamma2 + Q`.
#[inline]
#[must_use]
pub const fn profile_remainder_bound(set: ParameterSet) -> u128 {
    let p = set.params();
    let q = dovetail_mldsa::params::Q as u128;
    let g2 = p.gamma2() as u128;
    ((p.high_bits_modulus() - 1) as u128) * 2 * g2 + g2 + q
}

/// Exact upper bound on the integer per-coefficient quotient
/// `floor((|A * z - c * t1 * 2^d| + w) / Q)` (`67_068_448`, `335_418_250`,
/// `469_653_637` for `MlDsa44`, `MlDsa65`, `MlDsa87`; all below `2^30 - 1`).
#[inline]
#[must_use]
pub const fn coefficient_quotient_bound(set: ParameterSet) -> u128 {
    let q = dovetail_mldsa::params::Q as u128;
    (module_coefficient_bound(set) + profile_remainder_bound(set)) / q
}

/// Parameter-generic counterpart of [`LaneProfile::integer_no_wrap_bound`].
///
/// Computes `y + Q * SPLIT_QUOTIENT_BOUND + w` for `set`, where `y` is
/// [`module_coefficient_bound`] and `w` is [`profile_remainder_bound`].
///
/// This mirrors the coefficient-level bound with the split 30-bit quotient.
/// It is not the no-wrap bound of the row-quotient relation (Q1), which is
/// `crate::quotient::QuotientBounds::no_wrap_bound_for_digits`.
#[inline]
#[must_use]
pub const fn integer_no_wrap_bound_for(set: ParameterSet) -> u128 {
    let q = dovetail_mldsa::params::Q as u128;
    module_coefficient_bound(set) + q * SPLIT_QUOTIENT_BOUND + profile_remainder_bound(set)
}

/// First Fisher-Yates target index of `SampleInBall`, `RING_DEGREE - tau`
/// (`217`, `207`, `196`).
#[inline]
#[must_use]
pub const fn sampler_first_index(set: ParameterSet) -> usize {
    dovetail_mldsa::params::RING_DEGREE - set.params().tau() as usize
}

/// Total degree bound of the cleared memory test polynomial in the sampler
/// challenge pair `(alpha, epsilon)`: `2 * (3 * tau + 256) + (256 - tau) - 2`
/// with degrees `961`, `1011`, `1066` and corresponding sampler work
/// exponents `10`, `10`, `11`.
#[inline]
#[must_use]
pub const fn sampler_memory_degree(set: ParameterSet) -> usize {
    let tau = set.params().tau() as usize;
    let memory_slots = 3 * tau + dovetail_mldsa::params::RING_DEGREE;
    2 * memory_slots + sampler_first_index(set) - 2
}

const _: () = {
    assert!(t1_bits() == 10);
    assert!(t1_max() == 1023);
    assert!(t1_shifted_max() == (1023_u32 << 13));
    assert!(t1_shifted_max() == dovetail_mldsa::params::Q - 1);
    assert!(
        response_bound(ParameterSet::MlDsa44) as i64
            == dovetail_commitment::mldsa::aggregate::range_bits::RESPONSE_BOUND
    );

    let mut i = 0;
    while i < ParameterSet::ALL.len() {
        let set = ParameterSet::ALL[i];
        assert!(challenge_secret_bound(set) == set.params().beta());
        assert!(coefficient_quotient_bound(set) <= SPLIT_QUOTIENT_BOUND);
        assert!(integer_no_wrap_bound_for(set) < crate::relation::P64 / 2);
        i += 1;
    }
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admission() {
        use crate::batch_layout::BatchLayout;
        assert_eq!(
            LaneProfile::BATCH_SIZES.as_slice(),
            AggregateSize::RECORD_COUNTS
        );
        assert_eq!(
            LaneProfile::BATCH_SIZES.last(),
            Some(&dovetail_mldsa::bounded::MAX_BATCH)
        );
        for set in ParameterSet::ALL {
            for n in LaneProfile::BATCH_SIZES {
                let p = LaneProfile::new(set, n).unwrap();
                assert_eq!(p.batch_size(), n);
                let layout = BatchLayout::new(p);
                let d = layout.dimension();
                assert_eq!(layout.index(n - 1, d - 1, 255), Some(layout.cells() - 1));
                assert_eq!(
                    layout.matrix_index(n - 1, d - 1, d - 1, 255),
                    Some(layout.cells() * d - 1)
                );
                assert_eq!(layout.index(n, 0, 0), None);
                assert_eq!(layout.matrix_index(n, 0, 0, 0), None);
                assert_eq!(integer_no_wrap_bound_for(set), p.integer_no_wrap_bound());
                assert_eq!(p.descriptor().parameter_set(), set);
                assert!(p.integer_no_wrap_bound() < crate::relation::P64 / 2);
                assert!(
                    p.integer_no_wrap_bound()
                        > u128::from(dovetail_mldsa::params::Q) * ((1_u128 << 30) - 1)
                );
            }
            for n in [
                0,
                1,
                4,
                255,
                257,
                1023,
                1025,
                32767,
                32769,
                65_535,
                65_537,
                131_072,
                usize::MAX,
            ] {
                assert_eq!(LaneProfile::new(set, n), Err(ProfileError::BatchSize));
            }
        }
    }

    #[test]
    fn coefficient_and_challenge_bounds_match_independent_fips_204_derivation() {
        const Q: u128 = 8_380_417;
        const HALF_Q: u128 = (Q - 1) / 2;
        const T1_SHIFTED: u128 = 1023 << 13;
        // (set, l, eta, tau, gamma1, gamma2_div, expected_mem_deg)
        let cases = [
            (
                ParameterSet::MlDsa44,
                4_u128,
                2_u32,
                39_u32,
                1_u32 << 17,
                88_u128,
                961_usize,
            ),
            (ParameterSet::MlDsa65, 5, 4, 49, 1 << 19, 32, 1011),
            (ParameterSet::MlDsa87, 7, 2, 60, 1 << 19, 32, 1066),
        ];
        assert_eq!(cases.len(), ParameterSet::ALL.len());
        for (set, l, eta, tau, gamma1, g2_div, mem_deg) in cases {
            let beta = tau * eta;
            let z = u128::from(gamma1 - beta - 1);
            let g2 = (Q - 1) / g2_div;
            let m = (Q - 1) / (2 * g2);
            let az = l * 256 * HALF_Q * z;
            let ct1 = u128::from(tau) * T1_SHIFTED;
            let y = az + ct1;
            let w = (m - 1) * 2 * g2 + g2 + Q;
            let no_wrap = y + Q * ((1_u128 << 30) - 1) + w;

            assert_eq!(response_bound(set), gamma1 - beta - 1, "{}", set.name());
            assert_eq!(challenge_weight(set), tau, "{}", set.name());
            assert_eq!(challenge_secret_bound(set), beta, "{}", set.name());
            assert_eq!(challenge_t1_shifted_bound(set), ct1, "{}", set.name());
            assert_eq!(az_coefficient_bound(set), az, "{}", set.name());
            assert_eq!(module_coefficient_bound(set), y, "{}", set.name());
            assert_eq!(profile_remainder_bound(set), w, "{}", set.name());
            assert_eq!(
                coefficient_quotient_bound(set),
                (y + w) / Q,
                "{}",
                set.name()
            );
            assert_eq!(integer_no_wrap_bound_for(set), no_wrap, "{}", set.name());
            assert!(no_wrap < crate::relation::P64 / 2, "{}", set.name());
            assert_eq!(
                sampler_first_index(set),
                256 - tau as usize,
                "{}",
                set.name()
            );
            assert_eq!(sampler_memory_degree(set), mem_deg, "{}", set.name());
        }
    }

    #[test]
    fn extreme_witness_achieves_module_and_challenge_bounds_exactly() {
        const HALF_Q: i128 = (dovetail_mldsa::params::Q as i128 - 1) / 2;
        const T1_SHIFTED: i128 = (1023_i128) << 13;
        for set in ParameterSet::ALL {
            let p = set.params();
            let z_max = i128::from(response_bound(set));
            let tau = p.tau() as usize;
            let eta = i128::from(p.eta());

            // Coefficient 0 of negacyclic A * z - c * t1 * 2^d at worst signs:
            // index 0 adds a[0] * z[0]; indices j = 1..256 subtract a[256 - j] * z[j]
            // (so set a[0] = +HALF_Q and a[1..256] = -HALF_Q, z = +z_max).
            let mut az_coeff = 0_i128;
            for _ in 0..p.l() {
                az_coeff += HALF_Q * z_max;
                for _ in 1..256 {
                    az_coeff -= (-HALF_Q) * z_max;
                }
            }
            // For -c * (t1 * 2^d) at coefficient 0: c[0] = -1, c[1..tau] = +1, t1 = 1023.
            let c0 = -1_i128;
            let c_rest = 1_i128;
            let mut ct1_coeff = -(c0 * T1_SHIFTED);
            for _ in 1..tau {
                ct1_coeff -= -(c_rest * T1_SHIFTED);
            }
            // For c * s at coefficient 0: c[0] = 1, s[0] = eta; c[1..tau] = 1, s[256-j] = -eta.
            let mut cs_coeff = c_rest * eta;
            for _ in 1..tau {
                cs_coeff -= c_rest * (-eta);
            }

            assert_eq!(
                az_coeff as u128,
                az_coefficient_bound(set),
                "{}",
                set.name()
            );
            assert_eq!(
                ct1_coeff as u128,
                challenge_t1_shifted_bound(set),
                "{}",
                set.name()
            );
            assert_eq!(
                (az_coeff + ct1_coeff) as u128,
                module_coefficient_bound(set),
                "{}",
                set.name()
            );
            assert_eq!(
                cs_coeff as u32,
                challenge_secret_bound(set),
                "{}",
                set.name()
            );
        }
    }

    #[test]
    fn ml_dsa_44_sampler_degree_and_indices_match_derive_layout_and_work_step() {
        use crate::challenge::derive::layout::{SamplerLayout, FIRST, TAU};
        use dovetail_mldsa::params::RING_DEGREE;

        assert_eq!(challenge_weight(ParameterSet::MlDsa44) as usize, TAU);
        assert_eq!(
            sampler_first_index(ParameterSet::MlDsa44),
            usize::try_from(FIRST).unwrap()
        );
        let memory_slots = 3 * TAU + RING_DEGREE;
        let degree = 2 * memory_slots + usize::try_from(FIRST).unwrap() - 2;
        assert_eq!(sampler_memory_degree(ParameterSet::MlDsa44), degree);
        assert!(
            degree
                <= (1_usize
                    << SamplerLayout::for_set(ParameterSet::MlDsa44)
                        .work()
                        .sampler_pair_bits())
        );
    }

    impl LaneProfile {
        pub(crate) const TEST_SETS: &[ParameterSet] = &ParameterSet::ALL;

        /// Use the smallest production batch capacity for set-specific helper tests.
        pub(crate) fn for_set_test(set: ParameterSet) -> Self {
            Self::new(set, 256).expect("supported batch size")
        }
    }
}
